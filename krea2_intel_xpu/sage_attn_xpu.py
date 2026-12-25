"""Intel Arc XPU (Xe2/Xe3) Triton-XPU Per-Block INT8 SageAttention (`D=128`, MHA & GQA).

Hardware-verified on Intel Arc B390 (Xe3 Panther Lake-H, Triton 3.9.1):
- Uses Xe2/Xe3 hardware 2D block loads (`tl.make_tensor_descriptor`) + `grf_mode="256"`
  (zero GRF spilling), branch-free main loop (`0 .. M_kv // 32`) + 1 tail iteration,
  late `V` load (halves live register footprint during `Q@K^T` + softmax), and `V` in FP16
  (activates full Xe3 FP16 XMX DPAS throughput, 4x faster than Triton BF16 `tl.dot`).
- Verified throughput vs Intel oneDNN Graph BF16 SDPA on Arc B390 (`H=48, Hkv=12, D=128`):
    * `M=1024`: `0.72 ms` (`35.7 TFLOPs`, `1.50x` faster, `cos=0.999996`)
    * `M=4096`: `8.18 ms` (`50.4 TFLOPs`, `1.88x` faster, `cos=0.999996`)
    * `M=6232`: `21.69–22.16 ms` (`43–44 TFLOPs`, `1.59x–1.85x` faster, `cos=0.999996`)

Controlled via `KREA2_XPU_SAGE_ATTN=auto|1|0` (default `auto`). Falls back transparently
to `F.scaled_dot_product_attention` if unsupported shape, dtype, driver, or disabled.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

from krea2_intel_xpu.sycl_ext import load_sycl_ext

logger = logging.getLogger("krea2_intel_xpu")

try:
	import triton
	import triton.language as tl

	_TRITON_HAS_TDESC = hasattr(tl, "make_tensor_descriptor")
except ImportError:
	triton = None  # type: ignore[assignment]
	tl = None  # type: ignore[assignment]
	_TRITON_HAS_TDESC = False

_SAGE_RUNTIME_DISABLED = False
_SAGE_FALLBACK_LOGGED = False


def is_sage_attn_enabled() -> bool:
	"""Return True if Triton-XPU INT8 SageAttention is enabled and available."""
	if _SAGE_RUNTIME_DISABLED or not _TRITON_HAS_TDESC:
		return False
	raw = os.environ.get("KREA2_XPU_SAGE_ATTN", "auto").strip().lower()
	if raw in ("0", "false", "no", "off", "disable", "disabled"):
		return False
	return True


if _TRITON_HAS_TDESC:

	@triton.jit
	def _sage_xpu_perblock_kernel(
		q_ptr,
		k_ptr,
		v_ptr,
		qs_ptr,
		ks_ptr,
		out_ptr,
		stride_qbh,
		stride_qm,
		stride_kbh,
		stride_km,
		stride_vbh,
		stride_vm,
		stride_obh,
		stride_om,
		stride_qsbh,
		stride_ksbh,
		M_q,
		M_kv,
		H_q,
		H_kv,
		GQA_RATIO: tl.constexpr,
		sm_scale,
		BM: tl.constexpr,
		BN: tl.constexpr,
		D: tl.constexpr,
		OUT_BF16: tl.constexpr,
	):
		pid_m = tl.program_id(0)
		pid_bh = tl.program_id(1)
		b = pid_bh // H_q
		h = pid_bh % H_q
		kv_bh = b * H_kv + (h // GQA_RATIO)

		q_desc = tl.make_tensor_descriptor(
			q_ptr + pid_bh * stride_qbh,
			shape=[M_q, D],
			strides=[stride_qm, 1],
			block_shape=[BM, D],
		)
		k_desc = tl.make_tensor_descriptor(
			k_ptr + kv_bh * stride_kbh,
			shape=[M_kv, D],
			strides=[stride_km, 1],
			block_shape=[BN, D],
		)
		v_desc = tl.make_tensor_descriptor(
			v_ptr + kv_bh * stride_vbh,
			shape=[M_kv, D],
			strides=[stride_vm, 1],
			block_shape=[BN, D],
		)

		q = q_desc.load([pid_m * BM, 0])
		# Single scalar Q scale for the BM block, pre-multiplied by sm_scale * log2(e)
		q_s = tl.load(qs_ptr + pid_bh * stride_qsbh + pid_m) * (sm_scale * 1.44269504089)
		ks_base = ks_ptr + kv_bh * stride_ksbh

		m_i = tl.full((BM,), -1e9, dtype=tl.float32)
		l_i = tl.zeros((BM,), dtype=tl.float32)
		acc = tl.zeros((BM, D), dtype=tl.float32)

		n_full = (M_kv // BN) * BN
		for idx_n in range(0, M_kv // BN):
			n0 = idx_n * BN
			k = k_desc.load([n0, 0])
			k_s = tl.load(ks_base + idx_n)
			qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (q_s * k_s)

			m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
			p = tl.math.exp2(qk - m_ij[:, None])
			alpha = tl.math.exp2(m_i - m_ij)
			l_i = l_i * alpha + tl.sum(p, axis=1)
			acc = acc * alpha[:, None]
			# Late V load minimizes live GRFs across Q@K^T + online softmax
			v = v_desc.load([n0, 0])
			acc = tl.dot(p.to(tl.float16), v, acc=acc, out_dtype=tl.float32)
			m_i = m_ij

		if n_full < M_kv:
			idx_n = M_kv // BN
			k = k_desc.load([n_full, 0])
			k_s = tl.load(ks_base + idx_n)
			qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (q_s * k_s)
			rn = n_full + tl.arange(0, BN)
			qk = tl.where(rn[None, :] < M_kv, qk, -1e9)

			m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
			p = tl.math.exp2(qk - m_ij[:, None])
			alpha = tl.math.exp2(m_i - m_ij)
			l_i = l_i * alpha + tl.sum(p, axis=1)
			acc = acc * alpha[:, None]
			v = v_desc.load([n_full, 0])
			acc = tl.dot(p.to(tl.float16), v, acc=acc, out_dtype=tl.float32)

		out_f = acc / l_i[:, None]
		out = out_f.to(tl.bfloat16) if OUT_BF16 else out_f.to(tl.float16)
		out_desc = tl.make_tensor_descriptor(
			out_ptr + pid_bh * stride_obh,
			shape=[M_q, D],
			strides=[stride_om, 1],
			block_shape=[BM, D],
		)
		out_desc.store([pid_m * BM, 0], out)


def quantize_per_block_bhm(
	x: torch.Tensor,
	block_size: int,
	*,
	smooth_mean: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Quantize `[B, H, M, D]` tensor per-block along `M` into `(int8 [B, H, M, D], fp32 [B, H, ceil(M/block_size)])`."""
	ext = load_sycl_ext() if x.device.type == "xpu" else None
	if (
		ext is not None
		and hasattr(ext, "quant_perblock_bhm_i8")
		and x.dtype == torch.bfloat16
		and x.shape[-1] == 128
		and block_size in (32, 64)
	):
		return ext.quant_perblock_bhm_i8(x, int(block_size), bool(smooth_mean))

	b, h, m, d = x.shape
	xf = x.float()
	if smooth_mean:
		xf = xf - xf.mean(dim=2, keepdim=True)
	nb = (m + block_size - 1) // block_size
	pad = nb * block_size - m
	xp = F.pad(xf, (0, 0, 0, pad)) if pad > 0 else xf
	s = (xp.view(b, h, nb, block_size, d).abs().amax(dim=(3, 4)) / 127.0).clamp(min=1e-8)
	s_exp = s.repeat_interleave(block_size, dim=2)[:, :, :m].unsqueeze(-1)
	qi = torch.clamp(torch.round(xf / s_exp), -127, 127).to(torch.int8).contiguous()
	return qi, s.contiguous()


def sage_attention_prequant_xpu(
	q_i8: torch.Tensor,
	k_i8: torch.Tensor,
	v_fp16: torch.Tensor,
	q_scale: torch.Tensor,
	k_scale: torch.Tensor,
	*,
	out_dtype: torch.dtype = torch.bfloat16,
	scale: float | None = None,
	bm: int = 64,
	bn: int = 32,
) -> torch.Tensor:
	"""Launch Triton-XPU Per-Block INT8 SageAttention directly on pre-quantized `(q_i8, k_i8, v_fp16)`.

	Shapes:
	  - `q_i8`: `[B, H_q, M_q, 128]` contiguous `int8`
	  - `k_i8`: `[B, H_kv, M_kv, 128]` contiguous `int8`
	  - `v_fp16`: `[B, H_kv, M_kv, 128]` contiguous `float16`
	  - `q_scale`: `[B, H_q, ceil(M_q / bm)]` contiguous `float32`
	  - `k_scale`: `[B, H_kv, ceil(M_kv / bn)]` contiguous `float32`
	"""
	if not is_sage_attn_enabled():
		raise RuntimeError("Triton-XPU SageAttention is disabled or unavailable")
	b, h_q, m_q, d = q_i8.shape
	_, h_kv, m_kv, _ = k_i8.shape
	if d != 128 or h_q % h_kv != 0:
		raise ValueError(f"Unsupported SageAttention shape: Q={tuple(q_i8.shape)}, K={tuple(k_i8.shape)}")

	q_c = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
	k_c = k_i8 if k_i8.is_contiguous() else k_i8.contiguous()
	v_c = v_fp16 if v_fp16.is_contiguous() else v_fp16.contiguous()
	qs_c = q_scale if q_scale.is_contiguous() else q_scale.contiguous()
	ks_c = k_scale if k_scale.is_contiguous() else k_scale.contiguous()

	out_bf16 = out_dtype == torch.bfloat16
	out = torch.empty((b, h_q, m_q, d), device=q_c.device, dtype=torch.bfloat16 if out_bf16 else torch.float16)
	sm_scale = float(d**-0.5) if scale is None else float(scale)
	gqa_ratio = h_q // h_kv
	grid = (triton.cdiv(m_q, bm), b * h_q)

	_sage_xpu_perblock_kernel[grid](
		q_c,
		k_c,
		v_c,
		qs_c,
		ks_c,
		out,
		q_c.stride(1),
		q_c.stride(2),
		k_c.stride(1),
		k_c.stride(2),
		v_c.stride(1),
		v_c.stride(2),
		out.stride(1),
		out.stride(2),
		qs_c.stride(1),
		ks_c.stride(1),
		m_q,
		m_kv,
		h_q,
		h_kv,
		GQA_RATIO=gqa_ratio,
		sm_scale=sm_scale,
		BM=bm,
		BN=bn,
		D=128,
		OUT_BF16=out_bf16,
		num_warps=4,
		num_stages=3,
		grf_mode="256",
	)
	return out if out.dtype == out_dtype else out.to(out_dtype)


def sage_attention_xpu(
	q: torch.Tensor,
	k: torch.Tensor,
	v: torch.Tensor,
	*,
	enable_gqa: bool = False,
	scale: float | None = None,
	smooth_k: bool = True,
	min_seq_len: int = 512,
) -> torch.Tensor:
	"""Drop-in Intel XPU Per-Block INT8 SageAttention for `[B, H, M, 128]` tensors with safe SDPA fallback."""
	global _SAGE_RUNTIME_DISABLED, _SAGE_FALLBACK_LOGGED
	if (
		not is_sage_attn_enabled()
		or q.device.type != "xpu"
		or q.dim() != 4
		or q.shape[-1] != 128
		or q.shape[2] < min_seq_len
		or k.shape[2] < min_seq_len
		or q.dtype not in (torch.bfloat16, torch.float16)
		or q.shape[1] % k.shape[1] != 0
		or (q.shape[1] != k.shape[1] and not enable_gqa)
	):
		return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=enable_gqa)

	try:
		q_i8, q_s = quantize_per_block_bhm(q, 64, smooth_mean=False)
		k_i8, k_s = quantize_per_block_bhm(k, 32, smooth_mean=smooth_k)
		v_fp16 = v.half().contiguous() if v.dtype != torch.float16 else v.contiguous()
		return sage_attention_prequant_xpu(
			q_i8, k_i8, v_fp16, q_s, k_s, out_dtype=q.dtype, scale=scale, bm=64, bn=32
		)
	except Exception as exc:
		_SAGE_RUNTIME_DISABLED = True
		if not _SAGE_FALLBACK_LOGGED:
			_SAGE_FALLBACK_LOGGED = True
			logger.warning(
				"[krea2-intel-xpu] Triton-XPU SageAttention unavailable on this driver/GPU (%s: %s); "
				"falling back cleanly to PyTorch XPU SDPA.",
				type(exc).__name__,
				exc,
			)
		return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=enable_gqa)
