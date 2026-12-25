"""High-level PyTorch nn.Module acceleration framework for Krea 2 on Intel Arc XPU & CUDA.

Provides drop-in quantized modules with zero-copy TN INT8 layout, fused RMSNorm+AdaLN+ConvRot
entry, horizontal Q/K/V/Gate projection packing, and zero-BF16-intermediate SwiGLU MLP blocks.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from krea2_intel_xpu.reference import quantize_int8_convrot_weight_ref
from krea2_intel_xpu.runtime import prefer_tn_for_shape, probe_device
from krea2_intel_xpu.sage_attn_xpu import is_sage_attn_enabled, sage_attention_prequant_xpu, sage_attention_xpu
from krea2_intel_xpu.sycl_ext import load_sycl_ext
from krea2_intel_xpu.triton_kernels import (
	ActivationConvRotCache,
	krea2_w8a8_convrot_linear,
	krea2_w8a8_fused_mlp_block,
	krea2_w8a8_gated_convrot_linear,
	krea2_w8a8_rms_modulated_linear,
)


class Krea2INT8ConvRotLinear(nn.Module):
	"""Drop-in W8A8 INT8 ConvRot Linear layer using zero-copy TN layout (`qweight.t()`)."""

	def __init__(
		self,
		qweight: torch.Tensor,
		weight_scale: torch.Tensor,
		bias: torch.Tensor | None = None,
		*,
		convrot: bool = True,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> None:
		super().__init__()
		if qweight.dtype != torch.int8 or qweight.dim() != 2:
			raise ValueError(f"qweight must be 2D int8 [N, K], got {qweight.dtype} {tuple(qweight.shape)}")
		self.register_buffer("weight", qweight.contiguous())
		self.register_buffer("weight_scale", weight_scale.to(torch.float32).reshape(-1).contiguous())
		if bias is not None:
			self.register_buffer("bias", bias.contiguous())
		else:
			self.register_buffer("bias", None)
		self.out_features, self.in_features = qweight.shape
		self.convrot = convrot
		self.convrot_groupsize = convrot_groupsize
		self.out_dtype = out_dtype

	@classmethod
	def from_float(
		cls,
		linear: nn.Linear,
		*,
		convrot: bool = True,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> Krea2INT8ConvRotLinear:
		"""Offline ConvRot rotate & quantize a standard `nn.Linear` into `Krea2INT8ConvRotLinear`."""
		with torch.no_grad():
			w = linear.weight.detach()
			if convrot:
				qw, ws = quantize_int8_convrot_weight_ref(w, group_size=convrot_groupsize)
			else:
				w_f = w.to(torch.float32)
				ws = (w_f.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
				qw = torch.clamp(torch.round(w_f / ws.unsqueeze(-1)), -127, 127).to(torch.int8)
			bias = linear.bias.detach().clone() if linear.bias is not None else None
		return cls(
			qw,
			ws,
			bias,
			convrot=convrot,
			convrot_groupsize=convrot_groupsize,
			out_dtype=out_dtype,
		)

	def forward(
		self,
		x: torch.Tensor,
		*,
		norm_weight: torch.Tensor | None = None,
		norm_eps: float = 1e-6,
		modulation_scale: torch.Tensor | None = None,
		modulation_shift: torch.Tensor | None = None,
		sigmoid_gate: torch.Tensor | None = None,
		residual: torch.Tensor | None = None,
		residual_scale: torch.Tensor | None = None,
		act_cache: ActivationConvRotCache | None = None,
	) -> torch.Tensor:
		use_tn = prefer_tn_for_shape(x.device, self.in_features, self.out_features)
		if sigmoid_gate is not None:
			return krea2_w8a8_gated_convrot_linear(
				sigmoid_gate,
				x,
				self.weight,
				self.weight_scale,
				self.bias,
				out_dtype=self.out_dtype,
				convrot_groupsize=self.convrot_groupsize,
				residual=residual,
				residual_scale=residual_scale,
				prefer_tn_layout=use_tn,
			)
		if norm_weight is not None or modulation_scale is not None or modulation_shift is not None:
			return krea2_w8a8_rms_modulated_linear(
				x,
				self.weight,
				self.weight_scale,
				self.bias,
				norm_weight=norm_weight,
				norm_eps=norm_eps,
				modulation_scale=modulation_scale,
				modulation_shift=modulation_shift,
				out_dtype=self.out_dtype,
				convrot=self.convrot,
				convrot_groupsize=self.convrot_groupsize,
				residual=residual,
				residual_scale=residual_scale,
				prefer_tn_layout=use_tn,
			)
		return krea2_w8a8_convrot_linear(
			x,
			self.weight,
			self.weight_scale,
			self.bias,
			out_dtype=self.out_dtype,
			convrot=self.convrot,
			convrot_groupsize=self.convrot_groupsize,
			residual=residual,
			residual_scale=residual_scale,
			act_cache=act_cache,
			prefer_tn_layout=use_tn,
		)


class Krea2FusedQKVGateProj(nn.Module):
	"""Horizontally fused Krea 2 Attention input projection (`wq`, `wk`, `wv`, `gate`) in 1 GEMM.

	Combines `[6144, 6144] + [1536, 6144] + [1536, 6144] + [6144, 6144]` into a single
	`[15360, 6144]` zero-copy TN INT8 projection with optional fused `RMSNorm + AdaLN + ConvRot`.
	"""

	def __init__(
		self,
		wq: torch.Tensor,
		wsq: torch.Tensor,
		wk: torch.Tensor,
		wsk: torch.Tensor,
		wv: torch.Tensor,
		wsv: torch.Tensor,
		wgate: torch.Tensor,
		wsgate: torch.Tensor,
		*,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> None:
		super().__init__()
		self.split_sizes = (wq.shape[0], wk.shape[0], wv.shape[0], wgate.shape[0])
		w_cat = torch.cat([wq, wk, wv, wgate], dim=0).contiguous()
		ws_cat = torch.cat(
			[wsq.reshape(-1), wsk.reshape(-1), wsv.reshape(-1), wsgate.reshape(-1)], dim=0
		).to(torch.float32).contiguous()
		self.proj = Krea2INT8ConvRotLinear(
			w_cat, ws_cat, None, convrot=True, convrot_groupsize=convrot_groupsize, out_dtype=out_dtype
		)

	@classmethod
	def from_packed(
		cls,
		w_cat: torch.Tensor,
		ws_cat: torch.Tensor,
		split_sizes: tuple[int, int, int, int],
		*,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> Krea2FusedQKVGateProj:
		"""Zero-double-allocation constructor taking an already-packed `[15360, 6144]` tensor directly."""
		inst = cls.__new__(cls)
		nn.Module.__init__(inst)
		inst.split_sizes = split_sizes
		inst.proj = Krea2INT8ConvRotLinear(
			w_cat, ws_cat, None, convrot=True, convrot_groupsize=convrot_groupsize, out_dtype=out_dtype
		)
		return inst

	def forward(
		self,
		x: torch.Tensor,
		*,
		norm_weight: torch.Tensor | None = None,
		norm_eps: float = 1e-6,
		modulation_scale: torch.Tensor | None = None,
		modulation_shift: torch.Tensor | None = None,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		out = self.proj(
			x,
			norm_weight=norm_weight,
			norm_eps=norm_eps,
			modulation_scale=modulation_scale,
			modulation_shift=modulation_shift,
		)
		return tuple(out.split(self.split_sizes, dim=-1))  # type: ignore[return-value]


class Krea2FusedSwiGLUMLP(nn.Module):
	"""Full Krea 2 SwiGLU MLP block (`gate + up -> SwiGLU -> ConvRot -> down`) with ZERO intermediate BF16 DRAM."""

	def __init__(
		self,
		w_gate: torch.Tensor,
		ws_gate: torch.Tensor,
		w_up: torch.Tensor,
		ws_up: torch.Tensor,
		w_down: torch.Tensor,
		ws_down: torch.Tensor,
		*,
		w_down_is_nn: bool = False,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> None:
		super().__init__()
		self.register_buffer("w_gate_up", torch.cat([w_gate, w_up], dim=0).contiguous())
		ws_g = ws_gate.to(torch.float32).reshape(-1).contiguous()
		ws_u = ws_up.to(torch.float32).reshape(-1).contiguous()
		self.register_buffer("ws_gate", ws_g)
		self.register_buffer("ws_up", ws_u)
		self.register_buffer("ws_gate_up", torch.cat([ws_g, ws_u], dim=0).contiguous())
		self.register_buffer("w_down", w_down.contiguous())
		self.register_buffer("ws_down", ws_down.to(torch.float32).reshape(-1).contiguous())
		self.w_down_is_nn = w_down_is_nn
		self.convrot_groupsize = convrot_groupsize
		self.out_dtype = out_dtype

	@classmethod
	def from_packed(
		cls,
		w_gate_up: torch.Tensor,
		ws_gate_up: torch.Tensor,
		w_down: torch.Tensor,
		ws_down: torch.Tensor,
		*,
		w_down_is_nn: bool = True,
		convrot_groupsize: int = 256,
		out_dtype: torch.dtype = torch.bfloat16,
	) -> Krea2FusedSwiGLUMLP:
		"""Zero-double-allocation constructor taking pre-packed `[2H, K]` gate_up and in-place NN `[H, D]` w_down."""
		inst = cls.__new__(cls)
		nn.Module.__init__(inst)
		h_dim = w_gate_up.shape[0] // 2
		ws_gu = ws_gate_up.to(torch.float32).reshape(-1).contiguous()
		inst.register_buffer("w_gate_up", w_gate_up)
		inst.register_buffer("ws_gate", ws_gu[:h_dim])
		inst.register_buffer("ws_up", ws_gu[h_dim:])
		inst.register_buffer("ws_gate_up", ws_gu)
		inst.register_buffer("w_down", w_down)
		inst.register_buffer("ws_down", ws_down.to(torch.float32).reshape(-1).contiguous())
		inst.w_down_is_nn = w_down_is_nn
		inst.convrot_groupsize = convrot_groupsize
		inst.out_dtype = out_dtype
		return inst

	def forward(
		self,
		x: torch.Tensor,
		*,
		norm_weight: torch.Tensor | None = None,
		norm_eps: float = 1e-6,
		modulation_scale: torch.Tensor | None = None,
		modulation_shift: torch.Tensor | None = None,
		residual: torch.Tensor | None = None,
		residual_scale: torch.Tensor | None = None,
	) -> torch.Tensor:
		use_tn_gu = prefer_tn_for_shape(x.device, self.w_gate_up.shape[1], self.w_gate_up.shape[0])
		if self.w_down_is_nn:
			use_tn_down = False
		else:
			use_tn_down = prefer_tn_for_shape(x.device, self.w_down.shape[1], self.w_down.shape[0])
		return krea2_w8a8_fused_mlp_block(
			x,
			self.w_gate_up,
			self.ws_gate,
			self.ws_up,
			self.w_down,
			self.ws_down,
			norm_weight=norm_weight,
			norm_eps=norm_eps,
			modulation_scale=modulation_scale,
			modulation_shift=modulation_shift,
			weight_scale_gate_up=self.ws_gate_up,
			out_dtype=self.out_dtype,
			convrot_groupsize=self.convrot_groupsize,
			residual=residual,
			residual_scale=residual_scale,
			prefer_tn_layout=use_tn_gu,
			prefer_tn_down=use_tn_down,
			w_down_is_nn=self.w_down_is_nn,
		)


def _apply_krea2_rope(q: torch.Tensor, k: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
	"""Exact Flux/Krea 2 rotary embedding application (`freqs`: [B, 1, L, D/2, 2, 2])."""
	q_f = q.float().reshape(*q.shape[:-1], -1, 1, 2)
	k_f = k.float().reshape(*k.shape[:-1], -1, 1, 2)
	q_out = freqs[..., 0] * q_f[..., 0] + freqs[..., 1] * q_f[..., 1]
	k_out = freqs[..., 0] * k_f[..., 0] + freqs[..., 1] * k_f[..., 1]
	return q_out.reshape(*q.shape).to(q.dtype), k_out.reshape(*k.shape).to(k.dtype)


class Krea2FusedMMDiTBlock(nn.Module):
	"""Complete Krea 2 12B SingleStream MMDiT Block using Hybrid v5 (SYCL+oneDNN + FlashAttention GQA).

	Matches `Comfy-Org/ComfyUI` `comfy/ldm/krea2/model.py::SingleStreamBlock` exactly:
	  1. Optional `DoubleSharedModulation` (`tvec + mod_lin -> 6 chunks`)
	  2. Fused RMSNorm (`1+scale`, `eps=1e-5`) + AdaLN + ConvRot -> Horizontal QKVGate `[15360, 6144]`
	  3. Optional per-head QK RMSNorm + 3-axis RoPE + 4:1 GQA FlashAttention (`enable_gqa=True`)
	  4. Fused Attention Gate (`sigmoid(gate) * attn_out` + RHT256) -> `wo` + scale-folded `pregate` + Residual
	  5. Fused RMSNorm + AdaLN -> SwiGLU MLP (in-place NN `mlp_down`, 0 transpose RAM!) + scale-folded `postgate` + Residual
	"""

	def __init__(
		self,
		qkvg: Krea2FusedQKVGateProj,
		wo: Krea2INT8ConvRotLinear,
		mlp: Krea2FusedSwiGLUMLP,
		*,
		num_heads: int = 48,
		num_kv_heads: int = 12,
		head_dim: int = 128,
		norm_eps: float = 1e-5,
		mod_lin: torch.Tensor | None = None,
		prenorm_w: torch.Tensor | None = None,
		postnorm_w: torch.Tensor | None = None,
		qnorm_w: torch.Tensor | None = None,
		knorm_w: torch.Tensor | None = None,
	) -> None:
		super().__init__()
		self.qkvg = qkvg
		self.wo = wo
		self.mlp = mlp
		self.num_heads = num_heads
		self.num_kv_heads = num_kv_heads
		self.head_dim = head_dim
		self.norm_eps = norm_eps
		self.register_buffer("mod_lin", mod_lin)
		self.register_buffer("prenorm_w", prenorm_w)
		self.register_buffer("postnorm_w", postnorm_w)
		self.register_buffer("qnorm_w", qnorm_w)
		self.register_buffer("knorm_w", knorm_w)
		self._sage_safe = True
		if qnorm_w is not None and qnorm_w.device.type == "cpu":
			if float(qnorm_w.abs().max().item()) > 12.0:
				self._sage_safe = False
		if knorm_w is not None and knorm_w.device.type == "cpu":
			if float(knorm_w.abs().max().item()) > 12.0:
				self._sage_safe = False

	def forward(
		self,
		x: torch.Tensor,
		*,
		tvec: torch.Tensor | None = None,
		freqs: torch.Tensor | None = None,
		attn_norm_w: torch.Tensor | None = None,
		attn_mod_scale: torch.Tensor | None = None,
		attn_mod_shift: torch.Tensor | None = None,
		attn_gate_scale: torch.Tensor | None = None,
		mlp_norm_w: torch.Tensor | None = None,
		mlp_mod_scale: torch.Tensor | None = None,
		mlp_mod_shift: torch.Tensor | None = None,
		mlp_gate_scale: torch.Tensor | None = None,
	) -> torch.Tensor:
		# x: [B, M, D]
		bsz, seq_len, dim = x.shape

		# If tvec + mod_lin are provided (exact Krea 2 production mode!), unpack all 6 AdaLN tensors
		if tvec is not None and self.mod_lin is not None:
			mod_out = tvec.to(dtype=self.mod_lin.dtype) + self.mod_lin
			prescale, preshift, pregate, postscale, postshift, postgate = mod_out.chunk(6, dim=-1)
			attn_mod_scale = (1.0 + prescale).reshape(-1)
			attn_mod_shift = preshift.reshape(-1)
			attn_gate_scale = pregate.reshape(-1)
			mlp_mod_scale = (1.0 + postscale).reshape(-1)
			mlp_mod_shift = postshift.reshape(-1)
			mlp_gate_scale = postgate.reshape(-1)

		eff_attn_nw = attn_norm_w if attn_norm_w is not None else self.prenorm_w
		eff_mlp_nw = mlp_norm_w if mlp_norm_w is not None else self.postnorm_w

		q, k, v, gate = self.qkvg(
			x,
			norm_weight=eff_attn_nw,
			norm_eps=self.norm_eps,
			modulation_scale=attn_mod_scale,
			modulation_shift=attn_mod_shift,
		)
		q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
		k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
		v_4d = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

		# Fast path: Fused SYCL QK-Norm + 3-Axis RoPE + Exact FP32 K-Mean Smooth + Per-Block INT8 -> Triton-XPU SageAttention!
		ext = load_sycl_ext() if q.device.type == "xpu" else None
		use_sage_fused = (
			is_sage_attn_enabled()
			and self._sage_safe
			and q.device.type == "xpu"
			and q.dtype == torch.bfloat16
			and self.head_dim == 128
			and seq_len >= 512
			and self.qnorm_w is not None
			and self.knorm_w is not None
			and ext is not None
			and hasattr(ext, "head_rmsnorm_rope_quant_perblock_i8")
			and hasattr(ext, "transpose_bmd_bf16_to_bhm_fp16")
		)
		attn_out = None
		if use_sage_fused:
			try:
				q_i8, q_s = ext.head_rmsnorm_rope_quant_perblock_i8(
					q, self.qnorm_w, float(self.norm_eps), 64, False, freqs
				)
				k_i8, k_s = ext.head_rmsnorm_rope_quant_perblock_i8(
					k, self.knorm_w, float(self.norm_eps), 32, True, freqs
				)
				v_fp16 = ext.transpose_bmd_bf16_to_bhm_fp16(v_4d)
				attn_out = sage_attention_prequant_xpu(
					q_i8, k_i8, v_fp16, q_s, k_s, out_dtype=q.dtype, bm=64, bn=32
				)
				del q_i8, k_i8, v_fp16, q_s, k_s
			except Exception:
				attn_out = None

		if attn_out is None:
			# Zero-copy strided FP32-accurate SYCL QK-Norm + 3-Axis RoPE + [B,M,H,D]->[B,H,M,D] transpose!
			if ext is not None and hasattr(ext, "transpose_bmd_to_bhm_bf16") and v_4d.dtype == torch.bfloat16:
				v = ext.transpose_bmd_to_bhm_bf16(v_4d)
			else:
				v = v_4d.transpose(1, 2).contiguous() if v_4d.device.type == "xpu" else v_4d.transpose(1, 2)
			fused_rope_done = False
			if self.qnorm_w is not None and self.knorm_w is not None and ext is not None and hasattr(ext, "head_rmsnorm_transpose_bf16") and q.dtype == torch.bfloat16:
				q = ext.head_rmsnorm_transpose_bf16(q, self.qnorm_w, float(self.norm_eps), freqs)
				k = ext.head_rmsnorm_transpose_bf16(k, self.knorm_w, float(self.norm_eps), freqs)
				fused_rope_done = True
			else:
				if self.qnorm_w is not None:
					q = F.rms_norm(q.float(), (self.head_dim,), weight=self.qnorm_w.float(), eps=self.norm_eps).to(q.dtype).transpose(1, 2)
				else:
					q = q.transpose(1, 2)
				if self.knorm_w is not None:
					k = F.rms_norm(k.float(), (self.head_dim,), weight=self.knorm_w.float(), eps=self.norm_eps).to(k.dtype).transpose(1, 2)
				else:
					k = k.transpose(1, 2)
			if freqs is not None and not fused_rope_done:
				q, k = _apply_krea2_rope(q, k, freqs)

			if self._sage_safe:
				attn_out = sage_attention_xpu(q, k, v, enable_gqa=(self.num_heads != self.num_kv_heads), smooth_k=True)
			else:
				attn_out = F.scaled_dot_product_attention(q, k, v, enable_gqa=(self.num_heads != self.num_kv_heads))
			del v
		# Pass 4D [B, H, M, 128] SDPA output directly into fused SYCL Attention Gate + RHT256 (0 transpose copy!)
		if attn_out.dtype == torch.bfloat16 and self.head_dim == 128 and dim % 256 == 0:
			h = self.wo(attn_out, sigmoid_gate=gate, residual=x, residual_scale=attn_gate_scale)
		else:
			attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
			h = self.wo(attn_out, sigmoid_gate=gate, residual=x, residual_scale=attn_gate_scale)

		# Fused RMSNorm + AdaLN + ConvRot RHT256 -> SwiGLU MLP + postgate-folded Residual (0 extra DRAM!)
		del attn_out, q, k, v_4d, gate
		# Only the position-wise MLP is tiled by default when seq_len > 4096 (bounds transient gu_bf16
		# workspace to ~201 MB on 32 GB UMA laptops, preventing WDDM memory-pressure throttling).
		# Set KREA2_XPU_TILE_MLP=0 on >32 GB machines to run unsplit.
		def mlp_part(part):
			return self.mlp(
				part, norm_weight=eff_mlp_nw, norm_eps=self.norm_eps,
				modulation_scale=mlp_mod_scale, modulation_shift=mlp_mod_shift,
				residual=part, residual_scale=mlp_gate_scale,
			)

		tile_env = os.environ.get("KREA2_XPU_TILE_MLP", "auto").strip().lower()
		should_tile = (
			h.device.type == "xpu"
			and bsz == 1
			and dim == 6144
			and seq_len > 4096
			and tile_env not in ("0", "false", "no", "off")
		)

		if should_tile:
			parts = []
			while h.shape[1] > 4096:
				parts.append(mlp_part(h[:, :3072]))
				h = h[:, 3072:]
			parts.append(mlp_part(h))
			return torch.cat(parts, dim=1)
		return mlp_part(h)
