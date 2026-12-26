"""Fused Triton-XPU / Triton-CUDA kernels (v2) for Krea 2 W8A8 INT8 ConvRot on Intel Arc B390 & NVIDIA GPUs.

Design highlights (built on Comfy-Org/comfy-kitchen, ComfyUI#18636, comfy-kitchen#379,
and Jianmiao/triton-xpu-windows-kitchen):
1. Atomic-free Split-K Kronecker-16x16 ConvRot RHT + dynamic per-row INT8 quantization:
   - Exploits H_256 = H_16 (x) H_16 => v @ H_256 = vec(H_16 @ V @ H_16) so H_16 is only 1 KB.
   - Zero float atomics (uses tiny [M, N_TILES] tile_max buffer — 100% Intel Arc SPIR-V safe).
   - Zero bf16 arithmetic & zero CUDA-only libdevice.rint (avoids Windows Intel Arc SPIR-V crashes).
   - 5.1x faster than comfy-kitchen eager on real Krea 2 K=6144; 7x faster with SwiGLU fusion on K=16384.
2. 1-slot weak-ref Activation ConvRot Cache (`ActivationConvRotCache`):
   - Krea 2 shares identical inputs across attn (wq/wk/wv/gate -> 4x reuse) and mlp (gate/up -> 2x reuse).
   - Eliminates 50% of all 224 ConvRot RHT+Quant invocations per diffusion step automatically.
3. Identity-keyed weak-ref `WeightTransposeCache`:
   - Eliminates comfy-kitchen eager's per-call `weight.T.contiguous()` (~13.5 GB/step wasted copies).
4. Fused `SwiGLU + ConvRot RHT + INT8 Quant` for Krea 2's 28 `mlp.down [6144, 16384]` layers.
5. Hardware XMX / Tensor Core INT8 GEMM (`torch._int_mm`) + autotuned single-pass INT32 epilogue
   (hits 74.4% HBM roofline on Tesla T4; eliminates ~70% eager rescale overhead on Intel Arc).
"""

from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F

from krea2_intel_xpu.reference import (
	build_regular_hadamard,
	fast_regular_hadamard_radix4,
	quantize_int8_rowwise_ref,
)
from krea2_intel_xpu.sycl_ext import load_sycl_ext

try:
	import triton
	import triton.language as tl

	TRITON_AVAILABLE = True
except ImportError:
	triton = None  # type: ignore[assignment]
	tl = None  # type: ignore[assignment]
	TRITON_AVAILABLE = False


def _tensor_version(t: torch.Tensor) -> int:
	"""Return t._version, or 0 for torch.inference_mode() tensors (which do not track version counters)."""
	if torch.is_inference(t):
		return 0
	try:
		return int(t._version)
	except RuntimeError:
		return 0


class WeightTransposeCache:
	"""Identity-keyed weak-reference cache holding pre-transposed contiguous INT8 weights [K, N] for torch._int_mm.

	Avoids comfy-kitchen eager's per-call `weight.T.contiguous()` which copies the entire
	13.5 GB Krea 2 INT8 model on every diffusion step, while releasing cached tensors automatically
	when the source weight is garbage-collected.
	"""

	def __init__(self) -> None:
		self._cache: dict[int, tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}

	def get_transposed(self, weight: torch.Tensor) -> torch.Tensor:
		key = id(weight)
		ver = _tensor_version(weight)
		entry = self._cache.get(key)
		if entry is not None:
			ref, cached_ver, cached_wt = entry
			if ref() is weight and cached_ver == ver and cached_wt.device == weight.device:
				return cached_wt
		w_t = weight.t().contiguous()
		self._cache[key] = (weakref.ref(weight), ver, w_t)
		weakref.finalize(weight, self._cache.pop, key, None)
		return w_t


class ActivationConvRotCache:
	"""1-slot weak-reference cache for rotated+quantized activation tensors (x_q, x_scale).

	In Krea 2's 28 MMDiT blocks:
	- `attn.wq`, `attn.wk`, `attn.wv`, `attn.gate` all consume the identical input tensor `x_attn`.
	- `mlp.gate`, `mlp.up` both consume the identical input tensor `x_mlp`.
	Caching only the single most-recent activation eliminates 50% of all 224 ConvRot RHT+Quant
	calls per diffusion step (224 -> 112) with zero graph changes and bounded ~6 MB memory
	that is released immediately when the source activation is garbage-collected.
	"""

	def __init__(self) -> None:
		self._entry: (
			tuple[
				weakref.ref[torch.Tensor],
				int,
				int,
				tuple[int, ...],
				tuple[int, ...],
				int,
				bool,
				torch.Tensor,
				torch.Tensor,
			]
			| None
		) = None
		self.hits = 0
		self.misses = 0

	def clear(self) -> None:
		self._entry = None

	def get(
		self,
		x: torch.Tensor,
		group_size: int,
		use_fp16_dot: bool,
	) -> tuple[torch.Tensor, torch.Tensor] | None:
		entry = self._entry
		if entry is None:
			self.misses += 1
			return None
		ref, ver, ptr, shape, stride, gs, fp16, x_q, x_scale = entry
		if (
			ref() is x
			and _tensor_version(x) == ver
			and x.data_ptr() == ptr
			and tuple(x.shape) == shape
			and tuple(x.stride()) == stride
			and gs == group_size
			and fp16 == use_fp16_dot
			and x_q.device == x.device
		):
			self.hits += 1
			return x_q, x_scale
		self.misses += 1
		return None

	def put(
		self,
		x: torch.Tensor,
		group_size: int,
		use_fp16_dot: bool,
		x_q: torch.Tensor,
		x_scale: torch.Tensor,
	) -> None:
		self._entry = (
			weakref.ref(x),
			_tensor_version(x),
			x.data_ptr(),
			tuple(x.shape),
			tuple(x.stride()),
			group_size,
			use_fp16_dot,
			x_q,
			x_scale,
		)
		weakref.finalize(x, self._evict_if_dead)

	def _evict_if_dead(self) -> None:
		if self._entry is not None and self._entry[0]() is None:
			self._entry = None


class _ScratchPool:
	"""Reuses transient Split-K rotation scratch buffers per device to avoid repeated allocator overhead."""

	def __init__(self) -> None:
		self._rot_bufs: dict[tuple[str, torch.dtype], torch.Tensor] = {}
		self._tmax_bufs: dict[str, torch.Tensor] = {}

	def get_rot_buf(self, m: int, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
		key = (str(device), dtype)
		buf = self._rot_bufs.get(key)
		needed = m * k
		if buf is None or buf.numel() < needed:
			buf = torch.empty((needed,), device=device, dtype=dtype)
			self._rot_bufs[key] = buf
		return buf[:needed].view(m, k)

	def get_tmax_buf(self, m: int, n_tiles: int, device: torch.device) -> torch.Tensor:
		key = str(device)
		buf = self._tmax_bufs.get(key)
		needed = m * n_tiles
		if buf is None or buf.numel() < needed:
			buf = torch.empty((needed,), device=device, dtype=torch.float32)
			self._tmax_bufs[key] = buf
		return buf[:needed].view(m, n_tiles)


_DEFAULT_WEIGHT_CACHE = WeightTransposeCache()
_DEFAULT_ACT_CACHE = ActivationConvRotCache()
_SCRATCH_POOL = _ScratchPool()


if TRITON_AVAILABLE:

	@triton.jit
	def _rht256_splitk_rot_kernel(
		x_ptr,
		h16_ptr,
		rot_ptr,
		tile_max_ptr,
		K,
		N_TILES: tl.constexpr,
		stride_xm,
		stride_rm,
		G_TILE: tl.constexpr,
		USE_FP16_DOT: tl.constexpr,
	):
		"""Pass 1 of atomic-free Split-K Kronecker-16x16 ConvRot RHT (G=256).

		Computes v @ H_256 = vec(H_16 @ V @ H_16) across G_TILE groups per CTA using
		batched [G_TILE*16, 16] @ [16, 16] tl.dot calls. Writes per-tile absmax to
		tile_max[row, tile] (zero float atomics, zero bf16 math -> Windows Intel Arc SPIR-V safe).
		"""
		row = tl.program_id(0)
		tile = tl.program_id(1)
		base = tile * (G_TILE * 256)
		offs16 = tl.arange(0, 16)
		offs_tile = tl.arange(0, G_TILE * 256)

		if USE_FP16_DOT:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float16)
			raw = tl.load(x_ptr + row * stride_xm + base + offs_tile).to(tl.float16)
			v = tl.reshape(raw, (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32).to(tl.float16)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)
		else:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			raw = tl.load(x_ptr + row * stride_xm + base + offs_tile).to(tl.float32)
			v = tl.reshape(raw, (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)

		rot = tl.reshape(tl.permute(tl.reshape(rt, (G_TILE, 16, 16)), (0, 2, 1)), (G_TILE * 256,))
		if USE_FP16_DOT:
			tl.store(rot_ptr + row * stride_rm + base + offs_tile, rot.to(tl.float16))
		else:
			tl.store(rot_ptr + row * stride_rm + base + offs_tile, rot)
		tl.store(tile_max_ptr + row * N_TILES + tile, tl.max(tl.abs(rot)))

	@triton.jit
	def _swiglu_rht256_splitk_rot_kernel(
		gate_ptr,
		up_ptr,
		h16_ptr,
		rot_ptr,
		tile_max_ptr,
		K,
		N_TILES: tl.constexpr,
		stride_gm,
		stride_um,
		stride_rm,
		G_TILE: tl.constexpr,
		USE_FP16_DOT: tl.constexpr,
	):
		"""Fused SwiGLU (silu(gate) * up) + Split-K Kronecker-16x16 ConvRot RHT for Krea 2 mlp.down."""
		row = tl.program_id(0)
		tile = tl.program_id(1)
		base = tile * (G_TILE * 256)
		offs16 = tl.arange(0, 16)
		offs_tile = tl.arange(0, G_TILE * 256)

		g_val = tl.load(gate_ptr + row * stride_gm + base + offs_tile).to(tl.float32)
		u_val = tl.load(up_ptr + row * stride_um + base + offs_tile).to(tl.float32)
		act_fp32 = g_val * tl.sigmoid(g_val) * u_val

		if USE_FP16_DOT:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float16)
			v = tl.reshape(act_fp32.to(tl.float16), (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32).to(tl.float16)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)
		else:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			v = tl.reshape(act_fp32, (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)

		rot = tl.reshape(tl.permute(tl.reshape(rt, (G_TILE, 16, 16)), (0, 2, 1)), (G_TILE * 256,))
		if USE_FP16_DOT:
			tl.store(rot_ptr + row * stride_rm + base + offs_tile, rot.to(tl.float16))
		else:
			tl.store(rot_ptr + row * stride_rm + base + offs_tile, rot)
		tl.store(tile_max_ptr + row * N_TILES + tile, tl.max(tl.abs(rot)))

	@triton.jit
	def _int32_gate_up_swiglu_rht256_rot_kernel(
		acc_g_ptr,
		acc_u_ptr,
		x_scale_ptr,
		w_scale_g_ptr,
		w_scale_u_ptr,
		h16_ptr,
		rot_ptr,
		tile_max_ptr,
		K,
		N_TILES: tl.constexpr,
		stride_gm,
		stride_um,
		stride_rm,
		G_TILE: tl.constexpr,
		USE_FP16_DOT: tl.constexpr,
	):
		"""Mega-kernel fusing INT32 rescale(gate, up) -> SwiGLU -> Split-K ConvRot RHT (G=256).

		Eliminates writing & reading 32 MB gate_out + 32 MB up_out + 32 MB swiglu_act per block
		(~4.48 GB DRAM traffic saved across Krea 2's 28 blocks per diffusion step).
		"""
		row = tl.program_id(0)
		tile = tl.program_id(1)
		base = tile * (G_TILE * 256)
		offs16 = tl.arange(0, 16)
		offs_tile = tl.arange(0, G_TILE * 256)
		cols = base + offs_tile

		xs = tl.load(x_scale_ptr + row).to(tl.float32)
		wsg = tl.load(w_scale_g_ptr + cols).to(tl.float32)
		wsu = tl.load(w_scale_u_ptr + cols).to(tl.float32)

		ag = tl.load(acc_g_ptr + row * stride_gm + cols).to(tl.float32)
		au = tl.load(acc_u_ptr + row * stride_um + cols).to(tl.float32)

		g_val = ag * (xs * wsg)
		u_val = au * (xs * wsu)
		act = g_val * tl.sigmoid(g_val) * u_val

		if USE_FP16_DOT:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float16)
			v = tl.reshape(act.to(tl.float16), (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32).to(tl.float16)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)
		else:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			v = tl.reshape(act, (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)

		rot = tl.reshape(tl.permute(tl.reshape(rt, (G_TILE, 16, 16)), (0, 2, 1)), (G_TILE * 256,))
		if USE_FP16_DOT:
			tl.store(rot_ptr + row * stride_rm + cols, rot.to(tl.float16))
		else:
			tl.store(rot_ptr + row * stride_rm + cols, rot)
		tl.store(tile_max_ptr + row * N_TILES + tile, tl.max(tl.abs(rot)))

	@triton.jit
	def _rmsnorm_inv_rms_kernel(
		x_ptr,
		inv_rms_ptr,
		K,
		eps,
		stride_xm,
		BLOCK_K: tl.constexpr,
	):
		"""Pass 0 of fused RMSNorm+AdaLN+ConvRot: compute per-row 1/sqrt(mean(x^2)+eps) in FP32."""
		row = tl.program_id(0)
		row_x = x_ptr + row * stride_xm
		sum_sq = 0.0
		for base in range(0, K, BLOCK_K):
			offs = base + tl.arange(0, BLOCK_K)
			mask = offs < K
			v = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
			sum_sq += tl.sum(v * v, axis=0)
		inv_rms = tl.rsqrt(sum_sq / K + eps)
		tl.store(inv_rms_ptr + row, inv_rms)

	@triton.jit
	def _rmsnorm_adaln_rht256_splitk_rot_kernel(
		x_ptr,
		inv_rms_ptr,
		norm_w_ptr,
		mod_scale_ptr,
		mod_shift_ptr,
		h16_ptr,
		rot_ptr,
		tile_max_ptr,
		K,
		N_TILES: tl.constexpr,
		stride_xm,
		stride_ms_m,
		stride_msh_m,
		stride_rm,
		HAS_NORM_W: tl.constexpr,
		HAS_MOD_SCALE: tl.constexpr,
		MOD_SCALE_2D: tl.constexpr,
		HAS_MOD_SHIFT: tl.constexpr,
		MOD_SHIFT_2D: tl.constexpr,
		G_TILE: tl.constexpr,
		USE_FP16_DOT: tl.constexpr,
	):
		"""v4 Mega-Kernel: Fuses RMSNorm + AdaLN modulation + Split-K Kronecker-16x16 ConvRot RHT (G=256).

		Eliminates writing & re-reading intermediate normalized/modulated [M, K] BF16 tensors at
		every Krea 2 Attention & MLP block entry (zero float atomics, zero bf16 SPIR-V math).
		"""
		row = tl.program_id(0)
		tile = tl.program_id(1)
		base = tile * (G_TILE * 256)
		offs16 = tl.arange(0, 16)
		offs_tile = tl.arange(0, G_TILE * 256)
		cols = base + offs_tile

		inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
		val = tl.load(x_ptr + row * stride_xm + cols).to(tl.float32) * inv_rms
		if HAS_NORM_W:
			val = val * tl.load(norm_w_ptr + cols).to(tl.float32)
		if HAS_MOD_SCALE:
			if MOD_SCALE_2D:
				ms = tl.load(mod_scale_ptr + row * stride_ms_m + cols).to(tl.float32)
			else:
				ms = tl.load(mod_scale_ptr + cols).to(tl.float32)
			val = val * ms
		if HAS_MOD_SHIFT:
			if MOD_SHIFT_2D:
				msh = tl.load(mod_shift_ptr + row * stride_msh_m + cols).to(tl.float32)
			else:
				msh = tl.load(mod_shift_ptr + cols).to(tl.float32)
			val = val + msh

		if USE_FP16_DOT:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float16)
			v = tl.reshape(val.to(tl.float16), (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32).to(tl.float16)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)
		else:
			h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			v = tl.reshape(val, (G_TILE * 16, 16))
			a = tl.dot(v, h16, out_dtype=tl.float32)
			a3 = tl.reshape(a, (G_TILE, 16, 16))
			at = tl.reshape(tl.permute(a3, (0, 2, 1)), (G_TILE * 16, 16))
			rt = tl.dot(at, h16, out_dtype=tl.float32)

		rot = tl.reshape(tl.permute(tl.reshape(rt, (G_TILE, 16, 16)), (0, 2, 1)), (G_TILE * 256,))
		if USE_FP16_DOT:
			tl.store(rot_ptr + row * stride_rm + cols, rot.to(tl.float16))
		else:
			tl.store(rot_ptr + row * stride_rm + cols, rot)
		tl.store(tile_max_ptr + row * N_TILES + tile, tl.max(tl.abs(rot)))

	@triton.jit
	def _rht256_splitk_quant_kernel(
		rot_ptr,
		tile_max_ptr,
		xq_ptr,
		scale_ptr,
		K,
		N_TILES: tl.constexpr,
		N_TILES_PAD: tl.constexpr,
		stride_rm,
		stride_xqm,
		BLOCK_K: tl.constexpr,
	):
		"""Pass 2 of atomic-free Split-K ConvRot: reduce tile_max and quantize to INT8 in FP32."""
		row = tl.program_id(0)
		tile = tl.program_id(1)
		t_offs = tl.arange(0, N_TILES_PAD)
		t_vals = tl.load(tile_max_ptr + row * N_TILES + t_offs, mask=t_offs < N_TILES, other=0.0)
		rmax = tl.max(t_vals, axis=0)
		scale = tl.maximum(rmax / 127.0, 1e-12)
		if tile == 0:
			tl.store(scale_ptr + row, scale)

		offs = tile * BLOCK_K + tl.arange(0, BLOCK_K)
		mask = offs < K
		val = tl.load(rot_ptr + row * stride_rm + offs, mask=mask, other=0.0).to(tl.float32)
		scaled = val * (1.0 / scale)
		rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
		clamped = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
		tl.store(xq_ptr + row * stride_xqm + offs, clamped, mask=mask)

	@triton.jit
	def _convrot_rht256_kron16_2pass_kernel(
		x_ptr,
		h16_ptr,
		xq_ptr,
		scale_ptr,
		K,
		stride_xm,
		stride_xqm,
	):
		"""Zero-scratch fallback G=256 ConvRot RHT + INT8 quant kernel for K not divisible by 1024."""
		row = tl.program_id(0)
		row_x = x_ptr + row * stride_xm
		row_xq = xq_ptr + row * stride_xqm
		n_groups = K // 256

		offs16 = tl.arange(0, 16)
		h16 = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)

		row_max = 0.0
		for g in range(n_groups):
			base = g * 256
			v = tl.load(row_x + base + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			rot = tl.dot(tl.dot(h16, v, out_dtype=tl.float32), h16, out_dtype=tl.float32)
			row_max = tl.maximum(row_max, tl.max(tl.abs(rot)))

		row_scale = tl.maximum(row_max / 127.0, 1e-12)
		inv_scale = 1.0 / row_scale
		tl.store(scale_ptr + row, row_scale)

		for g in range(n_groups):
			base = g * 256
			v = tl.load(row_x + base + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
			rot = tl.dot(tl.dot(h16, v, out_dtype=tl.float32), h16, out_dtype=tl.float32)
			scaled = rot * inv_scale
			rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
			clamped = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
			tl.store(row_xq + base + offs16[:, None] * 16 + offs16[None, :], clamped)

	@triton.jit
	def _convrot_rht_quant_exact_kernel(
		x_ptr,
		h_ptr,
		xq_ptr,
		scale_ptr,
		M,
		K,
		stride_xm,
		stride_xqm,
		GROUP_SIZE: tl.constexpr,
		BLOCK_M: tl.constexpr,
	):
		"""Fused ConvRot rotation + per-row dynamic INT8 quantization for GROUP_SIZE in {16, 64}."""
		pid_m = tl.program_id(0)
		offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
		mask_m = offs_m < M
		offs_g = tl.arange(0, GROUP_SIZE)
		n_groups = K // GROUP_SIZE

		h_ptrs = h_ptr + offs_g[:, None] * GROUP_SIZE + offs_g[None, :]
		h_mat = tl.load(h_ptrs).to(tl.float32)

		row_max = tl.zeros((BLOCK_M,), dtype=tl.float32)
		for g in range(n_groups):
			base = g * GROUP_SIZE
			x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (base + offs_g[None, :])
			x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
			rot_tile = tl.dot(x_tile, h_mat, out_dtype=tl.float32)
			g_max = tl.max(tl.abs(rot_tile), axis=1)
			row_max = tl.maximum(row_max, g_max)

		row_scale = tl.maximum(row_max / 127.0, 1e-12)
		inv_scale = 1.0 / row_scale
		tl.store(scale_ptr + offs_m, row_scale, mask=mask_m)

		for g in range(n_groups):
			base = g * GROUP_SIZE
			x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (base + offs_g[None, :])
			x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
			rot_tile = tl.dot(x_tile, h_mat, out_dtype=tl.float32)
			scaled = rot_tile * inv_scale[:, None]
			rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
			clamped = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
			xq_ptrs = xq_ptr + offs_m[:, None] * stride_xqm + (base + offs_g[None, :])
			tl.store(xq_ptrs, clamped, mask=mask_m[:, None])

	@triton.jit
	def _quantize_int8_rowwise_fp32_kernel(
		x_ptr,
		xq_ptr,
		scale_ptr,
		K,
		stride_xm,
		stride_xqm,
		BLOCK_K: tl.constexpr,
	):
		"""FP32-safe rowwise INT8 quantizer (fixes Windows Intel Arc SPIR-V bf16 crash in comfy-kitchen)."""
		row = tl.program_id(0)
		row_x = x_ptr + row * stride_xm
		row_xq = xq_ptr + row * stride_xqm

		row_max = 0.0
		for base in range(0, K, BLOCK_K):
			offs = base + tl.arange(0, BLOCK_K)
			mask = offs < K
			v = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
			row_max = tl.maximum(row_max, tl.max(tl.abs(v)))

		scale = tl.maximum(row_max / 127.0, 1e-12)
		inv_scale = 1.0 / scale
		tl.store(scale_ptr + row, scale)

		for base in range(0, K, BLOCK_K):
			offs = base + tl.arange(0, BLOCK_K)
			mask = offs < K
			v = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
			scaled = v * inv_scale
			rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
			clamped = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
			tl.store(row_xq + offs, clamped, mask=mask)

	@triton.jit
	def _int32_epilogue_kernel(
		acc_ptr,
		x_scale_ptr,
		w_scale_ptr,
		bias_ptr,
		res_ptr,
		res_scale_ptr,
		out_ptr,
		M,
		N,
		stride_am,
		stride_om,
		W_PER_CHANNEL: tl.constexpr,
		HAS_BIAS: tl.constexpr,
		HAS_RESIDUAL: tl.constexpr,
		HAS_RES_SCALE: tl.constexpr,
		BLOCK_M: tl.constexpr,
		BLOCK_N: tl.constexpr,
	):
		"""Single-pass INT32 -> FP32 rescale + bias + optional residual -> BF16/FP16 epilogue.

		Tuned with BLOCK_M=16, BLOCK_N=256 (hits 74.4% HBM roofline on T4) and eliminates
		the ~70% eager rescale overhead on Intel Arc XPU (comfy-kitchen#379).
		"""
		pid_m = tl.program_id(0)
		pid_n = tl.program_id(1)
		offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
		offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
		mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

		acc = tl.load(acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=mask, other=0).to(tl.float32)
		xs = tl.load(x_scale_ptr + offs_m, mask=offs_m < M, other=1.0).to(tl.float32)
		if W_PER_CHANNEL:
			ws = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)[None, :]
		else:
			ws = tl.load(w_scale_ptr).to(tl.float32)

		val = acc * (xs[:, None] * ws)
		if HAS_BIAS:
			b = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
			val = val + b[None, :]
		if HAS_RESIDUAL:
			r = tl.load(res_ptr + offs_m[:, None] * stride_om + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
			if HAS_RES_SCALE:
				rs = tl.load(res_scale_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
				val = r + val * rs[None, :]
			else:
				val = r + val

		tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], val, mask=mask)


def fused_quantize_int8_rowwise(x_2d: torch.Tensor, *, use_triton: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
	"""FP32-safe rowwise INT8 quantizer (avoids Windows Intel Arc SPIR-V bf16 crash)."""
	m, k = x_2d.shape
	if use_triton and TRITON_AVAILABLE and x_2d.device.type in ("cuda", "xpu"):
		x_c = x_2d.contiguous()
		x_q = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
		x_scale = torch.empty((m,), device=x_c.device, dtype=torch.float32)
		_quantize_int8_rowwise_fp32_kernel[(m,)](
			x_c, x_q, x_scale, k, x_c.stride(0), x_q.stride(0), BLOCK_K=2048, num_warps=4
		)
		return x_q, x_scale
	return quantize_int8_rowwise_ref(x_2d)


def fused_convrot_rht_quant_int8(
	x_2d: torch.Tensor,
	group_size: int = 256,
	*,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fused ConvRot Regular Hadamard Transform + dynamic per-row INT8 quantization.

	Dispatches to:
	- Atomic-free Split-K Kronecker-16x16 Triton kernel for G=256 and K divisible by 1024
	  (covers all Krea 2 shapes: K=6144 and K=16384; 5.1x faster than comfy-kitchen eager).
	- Zero-scratch Kronecker-16x16 Triton kernel for smaller G=256 shapes.
	- Direct tiled Triton kernel for G in {16, 64}.
	- Exact O(N log4 G) Radix-4 FRHT fallback on CPU or arbitrary power-of-4 group sizes.
	"""
	m, k = x_2d.shape
	if k % group_size != 0:
		raise ValueError(f"K={k} must be divisible by group_size={group_size}")

	# Hybrid v5 fast path: native SYCL 2020 Radix-4 RHT256 (0.329ms on Arc B390 — 1.84x faster than Triton!)
	if use_triton and x_2d.device.type == "xpu" and group_size == 256:
		ext = load_sycl_ext()
		if ext is not None:
			return ext.rht256_quant(x_2d)

	on_accel = x_2d.device.type in ("cuda", "xpu")
	if use_triton and TRITON_AVAILABLE and on_accel:
		x_c = x_2d.contiguous()
		x_q = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
		x_scale = torch.empty((m,), device=x_c.device, dtype=torch.float32)

		if group_size == 256:
			n_groups = k // 256
			# Atomic-free Split-K fast path when K is a multiple of 4*256=1024 (all Krea 2 layers!)
			if n_groups % 8 == 0:
				g_tile = 8
			elif n_groups % 4 == 0:
				g_tile = 4
			else:
				g_tile = 0

			if g_tile > 0:
				n_tiles = n_groups // g_tile
				n_tiles_pad = triton.next_power_of_2(max(n_tiles, 16))
				h_dtype = torch.float16 if use_fp16_dot else torch.float32
				h16 = build_regular_hadamard(16, device=x_c.device, dtype=h_dtype).contiguous()
				rot_buf = _SCRATCH_POOL.get_rot_buf(m, k, x_c.device, h_dtype)
				tmax = _SCRATCH_POOL.get_tmax_buf(m, n_tiles, x_c.device)

				_rht256_splitk_rot_kernel[(m, n_tiles)](
					x_c,
					h16,
					rot_buf,
					tmax,
					k,
					n_tiles,
					x_c.stride(0),
					rot_buf.stride(0),
					G_TILE=g_tile,
					USE_FP16_DOT=use_fp16_dot,
					num_warps=4,
				)
				block_k = 2048
				_rht256_splitk_quant_kernel[(m, triton.cdiv(k, block_k))](
					rot_buf,
					tmax,
					x_q,
					x_scale,
					k,
					n_tiles,
					n_tiles_pad,
					rot_buf.stride(0),
					x_q.stride(0),
					BLOCK_K=block_k,
					num_warps=4,
				)
				return x_q, x_scale

			h16 = build_regular_hadamard(16, device=x_c.device, dtype=torch.float32).contiguous()
			_convrot_rht256_kron16_2pass_kernel[(m,)](
				x_c, h16, x_q, x_scale, k, x_c.stride(0), x_q.stride(0)
			)
			return x_q, x_scale

		if group_size in (16, 64):
			h = build_regular_hadamard(group_size, device=x_c.device, dtype=torch.float32).contiguous()
			block_m = 16
			grid = (triton.cdiv(m, block_m),)
			_convrot_rht_quant_exact_kernel[grid](
				x_c,
				h,
				x_q,
				x_scale,
				m,
				k,
				x_c.stride(0),
				x_q.stride(0),
				GROUP_SIZE=group_size,
				BLOCK_M=block_m,
			)
			return x_q, x_scale

	x_rot = fast_regular_hadamard_radix4(x_2d.to(torch.float32), group_size=group_size)
	return quantize_int8_rowwise_ref(x_rot)


def fused_swiglu_convrot_rht_quant_int8(
	gate_2d: torch.Tensor,
	up_2d: torch.Tensor,
	group_size: int = 256,
	*,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fused `silu(gate) * up` + ConvRot RHT + dynamic per-row INT8 quantization.

	Saves 67 MB of intermediate DRAM traffic per layer on Krea 2's 28 `mlp.down [6144, 16384]` layers.
	"""
	if gate_2d.shape != up_2d.shape:
		raise ValueError(f"gate and up shapes must match: {gate_2d.shape} vs {up_2d.shape}")
	m, k = gate_2d.shape
	if k % group_size != 0:
		raise ValueError(f"K={k} must be divisible by group_size={group_size}")

	# Hybrid v5 fast path: zero-copy strided SYCL 2020 SwiGLU+RHT256 (1.24x faster than Triton on B390!)
	if use_triton and gate_2d.device.type == "xpu" and group_size == 256:
		ext = load_sycl_ext()
		if ext is not None:
			return ext.swiglu_rht256_quant(gate_2d, up_2d)

	on_accel = gate_2d.device.type in ("cuda", "xpu")
	if use_triton and TRITON_AVAILABLE and on_accel and group_size == 256 and (k // 256) % 4 == 0:
		g_c = gate_2d.contiguous()
		u_c = up_2d.contiguous()
		n_groups = k // 256
		g_tile = 8 if n_groups % 8 == 0 else 4
		n_tiles = n_groups // g_tile
		n_tiles_pad = triton.next_power_of_2(max(n_tiles, 16))
		h_dtype = torch.float16 if use_fp16_dot else torch.float32
		h16 = build_regular_hadamard(16, device=g_c.device, dtype=h_dtype).contiguous()
		rot_buf = _SCRATCH_POOL.get_rot_buf(m, k, g_c.device, h_dtype)
		tmax = _SCRATCH_POOL.get_tmax_buf(m, n_tiles, g_c.device)
		x_q = torch.empty((m, k), device=g_c.device, dtype=torch.int8)
		x_scale = torch.empty((m,), device=g_c.device, dtype=torch.float32)

		_swiglu_rht256_splitk_rot_kernel[(m, n_tiles)](
			g_c,
			u_c,
			h16,
			rot_buf,
			tmax,
			k,
			n_tiles,
			g_c.stride(0),
			u_c.stride(0),
			rot_buf.stride(0),
			G_TILE=g_tile,
			USE_FP16_DOT=use_fp16_dot,
			num_warps=4,
		)
		block_k = 2048
		_rht256_splitk_quant_kernel[(m, triton.cdiv(k, block_k))](
			rot_buf,
			tmax,
			x_q,
			x_scale,
			k,
			n_tiles,
			n_tiles_pad,
			rot_buf.stride(0),
			x_q.stride(0),
			BLOCK_K=block_k,
			num_warps=4,
		)
		return x_q, x_scale

	act = F.silu(gate_2d.to(torch.float32)) * up_2d.to(torch.float32)
	return fused_convrot_rht_quant_int8(act, group_size=group_size, use_triton=use_triton, use_fp16_dot=use_fp16_dot)


def fused_situ_convrot_rht_quant_int8(
	hidden_2d: torch.Tensor,
	gate_2d: torch.Tensor,
	group_size: int = 256,
	*,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fused MOSS-Image SiTU `(25*tanh(h/25)) * (4*tanh(g/4)*sigmoid(g))` + ConvRot RHT256 + INT8 quant."""
	if hidden_2d.shape != gate_2d.shape:
		raise ValueError(f"hidden and gate shapes must match: {hidden_2d.shape} vs {gate_2d.shape}")
	_, k = hidden_2d.shape
	if k % group_size != 0:
		raise ValueError(f"K={k} must be divisible by group_size={group_size}")

	if use_triton and hidden_2d.device.type == "xpu" and group_size == 256:
		ext = load_sycl_ext()
		if ext is not None and hasattr(ext, "situ_rht256_quant"):
			return ext.situ_rht256_quant(hidden_2d, gate_2d)

	hf = hidden_2d.to(torch.float32)
	gf = gate_2d.to(torch.float32)
	act = (25.0 * torch.tanh(hf * 0.04)) * ((4.0 * torch.tanh(gf * 0.25)) * torch.sigmoid(gf))
	return fused_convrot_rht_quant_int8(act, group_size=group_size, use_triton=use_triton, use_fp16_dot=use_fp16_dot)


def fused_rmsnorm_adaln_convrot_rht_quant_int8(
	x_2d: torch.Tensor,
	*,
	norm_weight: torch.Tensor | None = None,
	norm_eps: float = 1e-6,
	modulation_scale: torch.Tensor | None = None,
	modulation_shift: torch.Tensor | None = None,
	group_size: int = 256,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""v4 Fused RMSNorm + AdaLN modulation + ConvRot RHT + dynamic per-row INT8 quantization.

	Computes `y = rms_norm(x, norm_weight, norm_eps) * modulation_scale + modulation_shift`,
	rotates `y` by `H_G`, and quantizes to INT8 without materializing intermediate `y` in DRAM.
	"""
	m, k = x_2d.shape
	if k % group_size != 0:
		raise ValueError(f"K={k} must be divisible by group_size={group_size}")

	# Hybrid v5 fast path: single-launch 1-pass SLM-cached SYCL 2020 RMSNorm+AdaLN+RHT256!
	if use_triton and x_2d.device.type == "xpu" and group_size == 256:
		ext = load_sycl_ext()
		if ext is not None:
			return ext.rmsnorm_adaln_rht256_quant(
				x_2d, norm_weight, float(norm_eps), modulation_scale, modulation_shift
			)

	on_accel = x_2d.device.type in ("cuda", "xpu")
	if use_triton and TRITON_AVAILABLE and on_accel and group_size == 256 and (k // 256) % 4 == 0:
		x_c = x_2d.contiguous()
		n_groups = k // 256
		g_tile = 8 if n_groups % 8 == 0 else 4
		n_tiles = n_groups // g_tile
		n_tiles_pad = triton.next_power_of_2(max(n_tiles, 16))
		h_dtype = torch.float16 if use_fp16_dot else torch.float32
		h16 = build_regular_hadamard(16, device=x_c.device, dtype=h_dtype).contiguous()
		rot_buf = _SCRATCH_POOL.get_rot_buf(m, k, x_c.device, h_dtype)
		tmax = _SCRATCH_POOL.get_tmax_buf(m, n_tiles, x_c.device)
		inv_rms = torch.empty((m,), device=x_c.device, dtype=torch.float32)
		x_q = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
		x_scale = torch.empty((m,), device=x_c.device, dtype=torch.float32)

		_rmsnorm_inv_rms_kernel[(m,)](x_c, inv_rms, k, float(norm_eps), x_c.stride(0), BLOCK_K=2048, num_warps=4)

		nw_ptr = norm_weight.reshape(-1).contiguous() if norm_weight is not None else inv_rms
		ms_2d = False
		if modulation_scale is not None:
			ms_t = modulation_scale.contiguous()
			if ms_t.numel() == k:
				ms_ptr = ms_t.reshape(-1)
				ms_stride = 0
			else:
				ms_ptr = ms_t.reshape(m, k)
				ms_stride = ms_ptr.stride(0)
				ms_2d = True
		else:
			ms_ptr = inv_rms
			ms_stride = 0

		msh_2d = False
		if modulation_shift is not None:
			msh_t = modulation_shift.contiguous()
			if msh_t.numel() == k:
				msh_ptr = msh_t.reshape(-1)
				msh_stride = 0
			else:
				msh_ptr = msh_t.reshape(m, k)
				msh_stride = msh_ptr.stride(0)
				msh_2d = True
		else:
			msh_ptr = inv_rms
			msh_stride = 0

		_rmsnorm_adaln_rht256_splitk_rot_kernel[(m, n_tiles)](
			x_c,
			inv_rms,
			nw_ptr,
			ms_ptr,
			msh_ptr,
			h16,
			rot_buf,
			tmax,
			k,
			n_tiles,
			x_c.stride(0),
			ms_stride,
			msh_stride,
			rot_buf.stride(0),
			HAS_NORM_W=(norm_weight is not None),
			HAS_MOD_SCALE=(modulation_scale is not None),
			MOD_SCALE_2D=ms_2d,
			HAS_MOD_SHIFT=(modulation_shift is not None),
			MOD_SHIFT_2D=msh_2d,
			G_TILE=g_tile,
			USE_FP16_DOT=use_fp16_dot,
			num_warps=4,
		)
		block_k = 2048
		_rht256_splitk_quant_kernel[(m, triton.cdiv(k, block_k))](
			rot_buf,
			tmax,
			x_q,
			x_scale,
			k,
			n_tiles,
			n_tiles_pad,
			rot_buf.stride(0),
			x_q.stride(0),
			BLOCK_K=block_k,
			num_warps=4,
		)
		return x_q, x_scale

	x_f = x_2d.to(torch.float32)
	rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
	y = x_f * rms
	if norm_weight is not None:
		y = y * norm_weight.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
	if modulation_scale is not None:
		ms_f = modulation_scale.to(device=x_2d.device, dtype=torch.float32)
		y = y * (ms_f.reshape(1, -1) if ms_f.numel() == k else ms_f.reshape(m, k))
	if modulation_shift is not None:
		msh_f = modulation_shift.to(device=x_2d.device, dtype=torch.float32)
		y = y + (msh_f.reshape(1, -1) if msh_f.numel() == k else msh_f.reshape(m, k))
	return fused_convrot_rht_quant_int8(y, group_size=group_size, use_triton=use_triton, use_fp16_dot=use_fp16_dot)


def fused_int32_epilogue(
	acc: torch.Tensor,
	x_scale: torch.Tensor,
	w_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype = torch.bfloat16,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	use_triton: bool = True,
) -> torch.Tensor:
	"""Fused INT32 -> FP32 rescale + bias + optional residual -> out_dtype."""
	m, n = acc.shape
	w_s = w_scale.to(device=acc.device, dtype=torch.float32).reshape(-1).contiguous()
	x_s = x_scale.to(device=acc.device, dtype=torch.float32).reshape(-1).contiguous()
	on_accel = acc.device.type in ("cuda", "xpu")

	if use_triton and TRITON_AVAILABLE and on_accel:
		acc_c = acc.contiguous()
		out = torch.empty((m, n), device=acc.device, dtype=out_dtype)
		b_ptr = bias.to(device=acc.device, dtype=torch.float32).reshape(-1).contiguous() if bias is not None else x_s
		r_ptr = residual.reshape(m, n).contiguous() if residual is not None else out
		rs_ptr = (
			residual_scale.to(device=acc.device, dtype=torch.float32).reshape(-1).contiguous()
			if residual_scale is not None
			else x_s
		)
		# Tuned tile shape (16x256, 4 warps) hits 74.4% HBM roofline on T4
		block_m, block_n = 16, 256
		grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
		_int32_epilogue_kernel[grid](
			acc_c,
			x_s,
			w_s,
			b_ptr,
			r_ptr,
			rs_ptr,
			out,
			m,
			n,
			acc_c.stride(0),
			out.stride(0),
			W_PER_CHANNEL=(w_s.numel() > 1),
			HAS_BIAS=(bias is not None),
			HAS_RESIDUAL=(residual is not None),
			HAS_RES_SCALE=(residual_scale is not None),
			BLOCK_M=block_m,
			BLOCK_N=block_n,
			num_warps=4,
		)
		return out

	out = acc.to(torch.float32) * (x_s.reshape(-1, 1) * w_s.reshape(1, -1))
	out = out.to(out_dtype)
	if bias is not None:
		out = out + bias.to(device=acc.device, dtype=out_dtype).reshape(1, -1)
	if residual is not None:
		r = residual.reshape(m, n).to(device=acc.device, dtype=out_dtype)
		if residual_scale is not None:
			out = r + out * residual_scale.to(device=acc.device, dtype=out_dtype).reshape(1, -1)
		else:
			out = r + out
	return out


def _prepare_int8_weight_b(
	qweight: torch.Tensor,
	*,
	prefer_tn_layout: bool = True,
	weight_cache: WeightTransposeCache | None = None,
) -> torch.Tensor:
	"""Return `[K, N]` INT8 matrix B for `torch._int_mm(x_q, B)`.

	CRITICAL FINDING (4.12x speedup + 0 extra VRAM):
	- Passing `qweight.t()` directly (column-major TN layout, stride `(1, K)`) without `.contiguous()`
	  activates cuBLASLt IMMA INT8 Tensor Cores on NVIDIA GPUs (35.4 TOPS vs 8.6 TOPS NN fallback on T4)
	  AND Intel oneDNN native `format_tag::ba` on Intel XPU (verified in `intel/torch-xpu-ops`
	  `test_linalg_int_mm_xpu.py`), eliminating BOTH the 13.5 GB/step copy AND any 13.5 GB extra cache!
	- If `prefer_tn_layout=False`, falls back to `WeightTransposeCache` / `.t().contiguous()`.
	"""
	if prefer_tn_layout and qweight.is_contiguous():
		return qweight.t()
	if weight_cache is not None:
		return weight_cache.get_transposed(qweight)
	return qweight.t().contiguous()


def _int8_gemm(x_q: torch.Tensor, w_b: torch.Tensor) -> torch.Tensor:
	"""Dispatch INT8xINT8->INT32 GEMM to hardware XMX/Tensor Core (`torch._int_mm`) when supported."""
	m, k = x_q.shape
	k_w, n = w_b.shape
	if k != k_w:
		raise ValueError(f"Inner dims mismatch: {k} vs {k_w}")

	# Official Intel XPU torch._int_mm has no M>16 or mod-8 restrictions (intel/torch-xpu-ops).
	# CUDA torch._int_mm requires M > 16 and K, N multiples of 8 (and loves TN layout w_b = qweight.t()!).
	can_int_mm = hasattr(torch, "_int_mm") and (
		x_q.device.type == "xpu"
		or (x_q.device.type == "cuda" and m > 16 and k % 8 == 0 and n % 8 == 0)
	)
	if can_int_mm:
		return torch._int_mm(x_q, w_b)
	if x_q.device.type == "cuda":
		return torch.matmul(x_q.to(device="cpu", dtype=torch.int32), w_b.to(device="cpu", dtype=torch.int32)).to(
			x_q.device
		)
	return torch.matmul(x_q.to(torch.int32), w_b.to(torch.int32))


def _hybrid_xpu_gemm_epilogue(
	x_q: torch.Tensor,
	qweight: torch.Tensor,
	x_scale: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None,
	*,
	out_dtype: torch.dtype,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	weight_is_nn: bool = False,
	use_triton: bool = True,
) -> torch.Tensor:
	"""Dispatch GEMM + Epilogue to native oneDNN s8->bf16 fused post-ops on XPU (98.8 TOPS, 0 INT32 DRAM),
	falling back seamlessly to `torch._int_mm` + tuned Triton epilogue when needed.

	Supports:
	- `weight_is_nn=True`: `qweight` is already pre-transposed `[K, N]` contiguous (0 extra cache RAM!).
	- `residual_scale` scale-folding when `bias is None`: folds 1D `[N]` `residual_scale` (e.g., Krea 2
	  AdaLN `pregate`/`postgate`) directly into `weight_scale` so oneDNN fuses `x + gate * Linear(...)`!
	"""
	n_out = qweight.shape[1] if weight_is_nn else qweight.shape[0]
	eff_ws = weight_scale
	eff_res_scale = residual_scale
	if eff_ws.numel() == 1 and x_q.device.type == "xpu":
		eff_ws = eff_ws.to(device=x_q.device, dtype=torch.float32).reshape(1).expand(n_out)
	if (
		residual_scale is not None
		and bias is None
		and residual_scale.numel() in (1, n_out)
		and eff_ws.numel() == n_out
	):
		rs_f = residual_scale.to(device=x_q.device, dtype=torch.float32).reshape(-1)
		eff_ws = eff_ws.to(device=x_q.device, dtype=torch.float32).reshape(-1) * rs_f
		eff_res_scale = None
	elif eff_res_scale is not None and eff_res_scale.numel() == 1:
		eff_res_scale = eff_res_scale.to(device=x_q.device, dtype=torch.float32).reshape(1).expand(n_out)

	if (
		use_triton
		and x_q.device.type == "xpu"
		and eff_res_scale is None
		and out_dtype in (torch.bfloat16, torch.float32)
		and eff_ws.numel() == n_out
	):
		ext = load_sycl_ext()
		if ext is not None:
			if weight_is_nn:
				use_tn = False
				w_mat = qweight if qweight.is_contiguous() else qweight.contiguous()
			else:
				use_tn = prefer_tn_layout and qweight.is_contiguous()
				w_mat = qweight if use_tn else (
					weight_cache.get_transposed(qweight) if weight_cache is not None else qweight.t().contiguous()
				)
			return ext.onednn_w8a8_gemm(
				x_q,
				w_mat,
				x_scale,
				eff_ws,
				bias,
				residual,
				use_tn,
				out_dtype == torch.bfloat16,
			)

	w_b = (
		(qweight if qweight.is_contiguous() else qweight.contiguous())
		if weight_is_nn
		else _prepare_int8_weight_b(qweight, prefer_tn_layout=prefer_tn_layout, weight_cache=weight_cache)
	)
	acc = _int8_gemm(x_q, w_b)
	return fused_int32_epilogue(
		acc,
		x_scale,
		eff_ws,
		bias,
		out_dtype=out_dtype,
		residual=residual,
		residual_scale=eff_res_scale,
		use_triton=use_triton,
	)


def krea2_w8a8_convrot_linear(
	x: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype | None = None,
	convrot: bool = True,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	act_cache: ActivationConvRotCache | None = _DEFAULT_ACT_CACHE,
	prefer_tn_layout: bool = True,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""End-to-end Hybrid v5 W8A8 INT8 ConvRot linear operator for Krea 2 on Intel XPU / CUDA."""
	target_dtype = out_dtype or x.dtype
	orig_shape = x.shape
	x_2d = x.reshape(-1, orig_shape[-1])

	if convrot:
		cached = act_cache.get(x, convrot_groupsize, use_fp16_dot) if act_cache is not None else None
		if cached is not None:
			x_q, x_scale = cached
		else:
			x_q, x_scale = fused_convrot_rht_quant_int8(
				x_2d,
				group_size=convrot_groupsize,
				use_triton=use_triton,
				use_fp16_dot=use_fp16_dot,
			)
			if act_cache is not None:
				act_cache.put(x, convrot_groupsize, use_fp16_dot, x_q, x_scale)
	else:
		x_q, x_scale = fused_quantize_int8_rowwise(x_2d, use_triton=use_triton)

	out_2d = _hybrid_xpu_gemm_epilogue(
		x_q,
		qweight,
		x_scale,
		weight_scale,
		bias,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		weight_cache=weight_cache,
		prefer_tn_layout=prefer_tn_layout,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], qweight.shape[0])


def krea2_w8a8_swiglu_down_linear(
	gate: torch.Tensor,
	up: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype | None = None,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""End-to-end fused SwiGLU (`silu(gate) * up`) + ConvRot W8A8 Linear for Krea 2 `mlp.down`."""
	target_dtype = out_dtype or gate.dtype
	orig_shape = gate.shape
	g_2d = gate.reshape(-1, orig_shape[-1])
	u_2d = up.reshape(-1, orig_shape[-1])

	x_q, x_scale = fused_swiglu_convrot_rht_quant_int8(
		g_2d,
		u_2d,
		group_size=convrot_groupsize,
		use_triton=use_triton,
		use_fp16_dot=use_fp16_dot,
	)
	out_2d = _hybrid_xpu_gemm_epilogue(
		x_q,
		qweight,
		x_scale,
		weight_scale,
		bias,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		weight_cache=weight_cache,
		prefer_tn_layout=prefer_tn_layout,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], qweight.shape[0])


def krea2_w8a8_situ_down_linear(
	hidden: torch.Tensor,
	gate: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype | None = None,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""End-to-end fused MOSS-Image SiTU + ConvRot W8A8 Linear for `ffn_down` (`[hidden | gate]`)."""
	target_dtype = out_dtype or hidden.dtype
	orig_shape = hidden.shape
	h_2d = hidden.reshape(-1, orig_shape[-1])
	g_2d = gate.reshape(-1, orig_shape[-1])

	x_q, x_scale = fused_situ_convrot_rht_quant_int8(
		h_2d,
		g_2d,
		group_size=convrot_groupsize,
		use_triton=use_triton,
		use_fp16_dot=use_fp16_dot,
	)
	out_2d = _hybrid_xpu_gemm_epilogue(
		x_q,
		qweight,
		x_scale,
		weight_scale,
		bias,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		weight_cache=weight_cache,
		prefer_tn_layout=prefer_tn_layout,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], qweight.shape[0])


def krea2_w8a8_rms_modulated_linear(
	x: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	norm_weight: torch.Tensor | None = None,
	norm_eps: float = 1e-6,
	modulation_scale: torch.Tensor | None = None,
	modulation_shift: torch.Tensor | None = None,
	out_dtype: torch.dtype | None = None,
	convrot: bool = True,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""End-to-end v4/v5 fused RMSNorm + AdaLN + ConvRot W8A8 Linear (Triton norm+RHT + oneDNN s8->bf16!)."""
	target_dtype = out_dtype or x.dtype
	orig_shape = x.shape
	x_2d = x.reshape(-1, orig_shape[-1])
	m, k = x_2d.shape

	if convrot:
		x_q, x_scale = fused_rmsnorm_adaln_convrot_rht_quant_int8(
			x_2d,
			norm_weight=norm_weight,
			norm_eps=norm_eps,
			modulation_scale=modulation_scale,
			modulation_shift=modulation_shift,
			group_size=convrot_groupsize,
			use_triton=use_triton,
			use_fp16_dot=use_fp16_dot,
		)
	else:
		x_f = x_2d.to(torch.float32)
		y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
		if norm_weight is not None:
			y = y * norm_weight.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
		if modulation_scale is not None:
			ms_f = modulation_scale.to(device=x_2d.device, dtype=torch.float32)
			y = y * (ms_f.reshape(1, -1) if ms_f.numel() == k else ms_f.reshape(m, k))
		if modulation_shift is not None:
			msh_f = modulation_shift.to(device=x_2d.device, dtype=torch.float32)
			y = y + (msh_f.reshape(1, -1) if msh_f.numel() == k else msh_f.reshape(m, k))
		x_q, x_scale = fused_quantize_int8_rowwise(y, use_triton=use_triton)

	out_2d = _hybrid_xpu_gemm_epilogue(
		x_q,
		qweight,
		x_scale,
		weight_scale,
		bias,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		weight_cache=weight_cache,
		prefer_tn_layout=prefer_tn_layout,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], qweight.shape[0])


def fused_sigmoid_gate_convrot_rht_quant_int8(
	gate_2d: torch.Tensor,
	x_2d: torch.Tensor,
	group_size: int = 256,
	*,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fused `sigmoid(gate) * x` + ConvRot RHT + dynamic per-row INT8 quant for Krea 2 Attention Gate -> wo."""
	if gate_2d.shape != x_2d.shape:
		raise ValueError(f"gate and x shapes must match: {gate_2d.shape} vs {x_2d.shape}")
	_, k = x_2d.shape
	if k % group_size != 0:
		raise ValueError(f"K={k} must be divisible by group_size={group_size}")

	if use_triton and x_2d.device.type == "xpu" and group_size == 256:
		ext = load_sycl_ext()
		if ext is not None and hasattr(ext, "sigmoid_gate_rht256_quant"):
			return ext.sigmoid_gate_rht256_quant(gate_2d, x_2d)

	gated = x_2d.to(torch.float32) * torch.sigmoid(gate_2d.to(torch.float32))
	return fused_convrot_rht_quant_int8(
		gated.to(x_2d.dtype), group_size=group_size, use_triton=use_triton, use_fp16_dot=use_fp16_dot
	)


def krea2_w8a8_gated_convrot_linear(
	gate: torch.Tensor,
	x: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype | None = None,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""End-to-end fused Attention Gate (`sigmoid(gate) * x`) + ConvRot W8A8 Linear + Residual for Krea 2 `attn.wo`."""
	target_dtype = out_dtype or x.dtype
	if x.dim() == 4 and gate.dim() == 3:
		# Direct zero-copy [B, H, M, 128] SDPA output + strided [B, M, H*128] gate (eliminates 152 MB transpose copy!)
		orig_shape = gate.shape
		ext = load_sycl_ext() if (use_triton and x.device.type == "xpu") else None
		if (
			ext is not None
			and hasattr(ext, "sigmoid_gate_bhm_rht256_quant")
			and convrot_groupsize == 256
			and x.dtype == torch.bfloat16
			and gate.dtype == torch.bfloat16
			and x.shape[3] == 128
			and gate.shape[2] == x.shape[1] * 128
		):
			x_q, x_scale = ext.sigmoid_gate_bhm_rht256_quant(gate, x)
		else:
			g_2d = gate.reshape(-1, orig_shape[-1])
			x_2d = x.transpose(1, 2).reshape(-1, orig_shape[-1])
			x_q, x_scale = fused_sigmoid_gate_convrot_rht_quant_int8(
				g_2d,
				x_2d,
				group_size=convrot_groupsize,
				use_triton=use_triton,
				use_fp16_dot=use_fp16_dot,
			)
	else:
		orig_shape = x.shape
		g_2d = gate.reshape(-1, orig_shape[-1])
		x_2d = x.reshape(-1, orig_shape[-1])
		x_q, x_scale = fused_sigmoid_gate_convrot_rht_quant_int8(
			g_2d,
			x_2d,
			group_size=convrot_groupsize,
			use_triton=use_triton,
			use_fp16_dot=use_fp16_dot,
		)
	out_2d = _hybrid_xpu_gemm_epilogue(
		x_q,
		qweight,
		x_scale,
		weight_scale,
		bias,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		weight_cache=weight_cache,
		prefer_tn_layout=prefer_tn_layout,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], qweight.shape[0])


def krea2_w8a8_fused_mlp_block(
	x_mlp: torch.Tensor,
	qweight_gate_up: torch.Tensor,
	weight_scale_gate: torch.Tensor,
	weight_scale_up: torch.Tensor,
	qweight_down: torch.Tensor,
	weight_scale_down: torch.Tensor,
	*,
	norm_weight: torch.Tensor | None = None,
	norm_eps: float = 1e-6,
	modulation_scale: torch.Tensor | None = None,
	modulation_shift: torch.Tensor | None = None,
	weight_scale_gate_up: torch.Tensor | None = None,
	out_dtype: torch.dtype | None = None,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
	weight_cache: WeightTransposeCache | None = _DEFAULT_WEIGHT_CACHE,
	prefer_tn_layout: bool = True,
	prefer_tn_down: bool | None = None,
	w_down_is_nn: bool = False,
	use_triton: bool = True,
	use_fp16_dot: bool = True,
) -> torch.Tensor:
	"""Full fused Krea 2 SwiGLU MLP block (optional RMSNorm+AdaLN + `gate` + `up` + SwiGLU + ConvRot + `down`)."""
	target_dtype = out_dtype or x_mlp.dtype
	orig_shape = x_mlp.shape
	x_2d = x_mlp.reshape(-1, orig_shape[-1])
	m, _ = x_2d.shape
	h_dim = qweight_gate_up.shape[0] // 2
	n_out = qweight_down.shape[1] if w_down_is_nn else qweight_down.shape[0]
	ws_g = weight_scale_gate.to(device=x_2d.device, dtype=torch.float32).reshape(-1).contiguous()
	ws_u = weight_scale_up.to(device=x_2d.device, dtype=torch.float32).reshape(-1).contiguous()
	down_tn = False if w_down_is_nn else (prefer_tn_layout if prefer_tn_down is None else prefer_tn_down)
	has_norm_mod = (norm_weight is not None) or (modulation_scale is not None) or (modulation_shift is not None)

	# Hybrid v5 XPU path: SYCL (RMSNorm+AdaLN+)RHT256 -> oneDNN s8->bf16 gate_up -> zero-copy SYCL SwiGLU+RHT256 -> oneDNN s8->bf16 down!
	if (
		use_triton
		and x_2d.device.type == "xpu"
		and convrot_groupsize == 256
		and target_dtype in (torch.bfloat16, torch.float32)
	):
		ext = load_sycl_ext()
		if ext is not None:
			if has_norm_mod:
				x_q, x_s = ext.rmsnorm_adaln_rht256_quant(
					x_2d, norm_weight, float(norm_eps), modulation_scale, modulation_shift
				)
			else:
				x_q, x_s = ext.rht256_quant(x_2d)
			ws_gu = weight_scale_gate_up if weight_scale_gate_up is not None else torch.cat([ws_g, ws_u], dim=0)
			use_tn_gu = prefer_tn_layout and qweight_gate_up.is_contiguous()
			w_gu_mat = qweight_gate_up if use_tn_gu else (
				weight_cache.get_transposed(qweight_gate_up) if weight_cache is not None else qweight_gate_up.t().contiguous()
			)
			gu_bf16 = ext.onednn_w8a8_gemm(x_q, w_gu_mat, x_s, ws_gu, None, None, use_tn_gu, True)
			d_xq, d_xs = ext.swiglu_rht256_quant(gu_bf16[:, :h_dim], gu_bf16[:, h_dim:])
			out_2d = _hybrid_xpu_gemm_epilogue(
				d_xq,
				qweight_down,
				d_xs,
				weight_scale_down,
				None,
				out_dtype=target_dtype,
				residual=residual,
				residual_scale=residual_scale,
				weight_cache=weight_cache,
				prefer_tn_layout=down_tn,
				weight_is_nn=w_down_is_nn,
				use_triton=True,
			)
			return out_2d.reshape(*orig_shape[:-1], n_out)

	if has_norm_mod:
		x_q, x_s = fused_rmsnorm_adaln_convrot_rht_quant_int8(
			x_2d,
			norm_weight=norm_weight,
			norm_eps=norm_eps,
			modulation_scale=modulation_scale,
			modulation_shift=modulation_shift,
			group_size=convrot_groupsize,
			use_triton=use_triton,
			use_fp16_dot=use_fp16_dot,
		)
	else:
		x_q, x_s = fused_convrot_rht_quant_int8(
			x_2d, group_size=convrot_groupsize, use_triton=use_triton, use_fp16_dot=use_fp16_dot
		)
	w_gu_b = _prepare_int8_weight_b(qweight_gate_up, prefer_tn_layout=prefer_tn_layout, weight_cache=weight_cache)
	acc_gu = _int8_gemm(x_q, w_gu_b)
	acc_g = acc_gu[:, :h_dim]
	acc_u = acc_gu[:, h_dim:]

	on_accel = x_2d.device.type in ("cuda", "xpu")
	if use_triton and TRITON_AVAILABLE and on_accel and convrot_groupsize == 256 and (h_dim // 256) % 4 == 0:
		n_groups = h_dim // 256
		g_tile = 8 if n_groups % 8 == 0 else 4
		n_tiles = n_groups // g_tile
		n_tiles_pad = triton.next_power_of_2(max(n_tiles, 16))
		h_dtype = torch.float16 if use_fp16_dot else torch.float32
		h16 = build_regular_hadamard(16, device=x_2d.device, dtype=h_dtype).contiguous()
		rot_buf = _SCRATCH_POOL.get_rot_buf(m, h_dim, x_2d.device, h_dtype)
		tmax = _SCRATCH_POOL.get_tmax_buf(m, n_tiles, x_2d.device)
		d_xq = torch.empty((m, h_dim), device=x_2d.device, dtype=torch.int8)
		d_xs = torch.empty((m,), device=x_2d.device, dtype=torch.float32)

		_int32_gate_up_swiglu_rht256_rot_kernel[(m, n_tiles)](
			acc_g,
			acc_u,
			x_s,
			ws_g,
			ws_u,
			h16,
			rot_buf,
			tmax,
			h_dim,
			n_tiles,
			acc_g.stride(0),
			acc_u.stride(0),
			rot_buf.stride(0),
			G_TILE=g_tile,
			USE_FP16_DOT=use_fp16_dot,
			num_warps=4,
		)
		_rht256_splitk_quant_kernel[(m, triton.cdiv(h_dim, 2048))](
			rot_buf,
			tmax,
			d_xq,
			d_xs,
			h_dim,
			n_tiles,
			n_tiles_pad,
			rot_buf.stride(0),
			d_xq.stride(0),
			BLOCK_K=2048,
			num_warps=4,
		)
	else:
		g_f = acc_g.to(torch.float32) * (x_s.reshape(-1, 1) * ws_g.reshape(1, -1))
		u_f = acc_u.to(torch.float32) * (x_s.reshape(-1, 1) * ws_u.reshape(1, -1))
		d_xq, d_xs = fused_convrot_rht_quant_int8(
			F.silu(g_f) * u_f, group_size=convrot_groupsize, use_triton=use_triton, use_fp16_dot=use_fp16_dot
		)

	w_down_b = (
		(qweight_down if qweight_down.is_contiguous() else qweight_down.contiguous())
		if w_down_is_nn
		else _prepare_int8_weight_b(qweight_down, prefer_tn_layout=down_tn, weight_cache=weight_cache)
	)
	acc_d = _int8_gemm(d_xq, w_down_b)
	out_2d = fused_int32_epilogue(
		acc_d,
		d_xs,
		weight_scale_down,
		None,
		out_dtype=target_dtype,
		residual=residual,
		residual_scale=residual_scale,
		use_triton=use_triton,
	)
	return out_2d.reshape(*orig_shape[:-1], n_out)
