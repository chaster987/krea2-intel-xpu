"""Complete Standalone Krea 2 (K2) 12B Single-Stream MMDiT + Turbo FlowMatch Sampler on Intel Arc XPU.

Matches `Comfy-Org/ComfyUI` (`comfy/ldm/krea2/model.py`, `comfy/supported_models.py::Krea2`,
`comfy/latent_formats.py::Wan21`) with ZERO ComfyUI dependency, powered by our Hybrid v5
(`SYCL 2020 + Intel oneDNN s8->bf16 + 4:1 GQA FlashAttention + Krea2UMAEngine`) backend.
"""

from __future__ import annotations

import math
import time

from einops import rearrange
from krea2_intel_xpu.loader import FastPinnedSafetensorsReader
import torch
import torch.nn as nn
import torch.nn.functional as F

from krea2_intel_xpu.loader import Krea2UMAEngine
from krea2_intel_xpu.modules import _apply_krea2_rope


WAN21_LATENTS_MEAN = (
	-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
	0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN21_LATENTS_STD = (
	2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
	3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


def wan21_unnormalize_latent(latent: torch.Tensor) -> torch.Tensor:
	"""Exact `Wan21.process_out` (`latent * std + mean`) before feeding into `QwenImageVAEDecoder2D`."""
	mean = torch.tensor(WAN21_LATENTS_MEAN, device=latent.device, dtype=latent.dtype).view(1, 16, 1, 1)
	std = torch.tensor(WAN21_LATENTS_STD, device=latent.device, dtype=latent.dtype).view(1, 16, 1, 1)
	return latent * std + mean


def krea2_rope_1d(pos: torch.Tensor, dim: int, theta: int = 1000) -> torch.Tensor:
	"""Exact Flux/Krea 2 1D rotary matrix computed in FP64 on CPU for numerical fidelity."""
	scale = torch.linspace(0.0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device="cpu")
	omega = 1.0 / (theta**scale)
	out = torch.einsum("...n,d->...nd", pos.to(device="cpu", dtype=torch.float32), omega)
	out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
	out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
	return out.to(device=pos.device, dtype=torch.float32)


def krea2_embed_nd(ids: torch.Tensor, headdim: int = 128, theta: int = 1000) -> torch.Tensor:
	"""Exact 3-axis Krea 2 RoPE (`axes = [32, 48, 48]` for `headdim=128`, `theta=1000`)."""
	axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
	emb = torch.cat([krea2_rope_1d(ids[..., i], axes[i], theta) for i in range(3)], dim=-3)
	return emb.unsqueeze(1)


def krea2_timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: int = 10000, time_factor: float = 1000.0) -> torch.Tensor:
	t_scaled = time_factor * t.float()
	half = dim // 2
	freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
	args = t_scaled[:, None] * freqs[None]
	emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
	return emb


class _KreaRMSNorm(nn.Module):
	def __init__(self, features: int, eps: float = 1e-5) -> None:
		super().__init__()
		self.eps = eps
		self.register_buffer("weight", torch.ones(features, dtype=torch.bfloat16))

	def load_scale(self, scale: torch.Tensor, device: torch.device, dtype: torch.dtype) -> None:
		self.weight = (scale.to(torch.float32) + 1.0).to(device=device, dtype=dtype)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return F.rms_norm(x, (x.shape[-1],), weight=self.weight.to(x.dtype), eps=self.eps)


class _TextFusionBlock(nn.Module):
	def __init__(self, dim: int = 2560, heads: int = 20, mlp_dim: int = 6912) -> None:
		super().__init__()
		self.heads = heads
		self.headdim = dim // heads
		self.prenorm = _KreaRMSNorm(dim)
		self.postnorm = _KreaRMSNorm(dim)
		self.wq = nn.Linear(dim, dim, bias=False)
		self.wk = nn.Linear(dim, dim, bias=False)
		self.wv = nn.Linear(dim, dim, bias=False)
		self.gate = nn.Linear(dim, dim, bias=False)
		self.wo = nn.Linear(dim, dim, bias=False)
		self.qnorm = _KreaRMSNorm(self.headdim)
		self.knorm = _KreaRMSNorm(self.headdim)
		self.mlp_gate = nn.Linear(dim, mlp_dim, bias=False)
		self.mlp_up = nn.Linear(dim, mlp_dim, bias=False)
		self.mlp_down = nn.Linear(mlp_dim, dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		b, l, d = x.shape
		xn = self.prenorm(x)
		q = self.qnorm(self.wq(xn).view(b, l, self.heads, self.headdim)).transpose(1, 2)
		k = self.knorm(self.wk(xn).view(b, l, self.heads, self.headdim)).transpose(1, 2)
		v = self.wv(xn).view(b, l, self.heads, self.headdim).transpose(1, 2)
		g = self.gate(xn)
		ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, d)
		x = x + self.wo(ao * torch.sigmoid(g))
		mn = self.postnorm(x)
		x = x + self.mlp_down(F.silu(self.mlp_gate(mn)) * self.mlp_up(mn))
		return x


class Krea2SingleStreamDiT(nn.Module):
	"""Exact 12B Krea 2 SingleStreamDiT combining BF16 non-block adapters + 28 Hybrid v5 INT8 ConvRot blocks."""

	def __init__(
		self,
		safetensors_path: str,
		device: str | torch.device,
		*,
		max_resident_blocks: int | None = None,
		safety_headroom_gb: float = 4.5,
		lazy: bool = False,
		dtype: torch.dtype = torch.bfloat16,
	) -> None:
		super().__init__()
		self.device = torch.device(device)
		self.dtype = dtype
		self.features = 6144
		self.patch = 2
		self.channels = 16
		self.tdim = 256
		self.txtdim = 2560
		self.txtlayers = 12

		# Non-block adapters (~1.33 GB BF16 total)
		# Avoid initializing ~2.6 GB of FP32 parameters that are immediately replaced.
		with torch.device("meta"):
			self.first = nn.Linear(64, 6144, bias=True)
			self.tmlp = nn.Sequential(nn.Linear(256, 6144, bias=True), nn.GELU(approximate="tanh"), nn.Linear(6144, 6144, bias=True))
			self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), nn.Linear(6144, 36864, bias=True))
			self.layerwise_blocks = nn.ModuleList([_TextFusionBlock() for _ in range(2)])
			self.txt_projector = nn.Linear(12, 1, bias=False)
			self.refiner_blocks = nn.ModuleList([_TextFusionBlock() for _ in range(2)])
			self.txtmlp_norm = _KreaRMSNorm(2560)
			self.txtmlp_l1 = nn.Linear(2560, 6144, bias=True)
			self.txtmlp_l2 = nn.Linear(6144, 6144, bias=True)
			self.last_norm = _KreaRMSNorm(6144)
			self.last_linear = nn.Linear(6144, 64, bias=True)
			self.register_buffer("last_mod_lin", torch.zeros(2, 6144, dtype=dtype))

		self._load_non_block_weights(safetensors_path)

		# 28 Real Hybrid v5 INT8 ConvRot Blocks via Zero-Swap UMA Engine!
		self.uma_engine = Krea2UMAEngine(
			safetensors_path,
			self.device,
			num_blocks=28,
			max_resident_blocks=max_resident_blocks,
			safety_headroom_gb=safety_headroom_gb,
			lazy=lazy,
			out_dtype=dtype,
		)

	def _load_non_block_weights(self, path: str) -> None:
		dev, dt = self.device, self.dtype

		def _cp_lin(sf, pref: str, mod: nn.Linear) -> None:
			mod.weight = nn.Parameter(sf.read_to_device(f"{pref}.weight", dev).to(dt), requires_grad=False)
			if mod.bias is not None:
				mod.bias = nn.Parameter(sf.read_to_device(f"{pref}.bias", dev).to(dt), requires_grad=False)

		def _cp_tf(sf, pref: str, blk: _TextFusionBlock) -> None:
			blk.prenorm.load_scale(sf.read_cpu_small(f"{pref}.prenorm.scale"), dev, dt)
			blk.postnorm.load_scale(sf.read_cpu_small(f"{pref}.postnorm.scale"), dev, dt)
			blk.qnorm.load_scale(sf.read_cpu_small(f"{pref}.attn.qknorm.qnorm.scale"), dev, dt)
			blk.knorm.load_scale(sf.read_cpu_small(f"{pref}.attn.qknorm.knorm.scale"), dev, dt)
			for sub, m in [
				("attn.wq", blk.wq),
				("attn.wk", blk.wk),
				("attn.wv", blk.wv),
				("attn.gate", blk.gate),
				("attn.wo", blk.wo),
				("mlp.gate", blk.mlp_gate),
				("mlp.up", blk.mlp_up),
				("mlp.down", blk.mlp_down),
			]:
				_cp_lin(sf, f"{pref}.{sub}", m)

		with FastPinnedSafetensorsReader(path, use_pin_memory=dev.type != "cpu") as sf:
			_cp_lin(sf, "first", self.first)
			_cp_lin(sf, "tmlp.0", self.tmlp[0])  # type: ignore[arg-type]
			_cp_lin(sf, "tmlp.2", self.tmlp[2])  # type: ignore[arg-type]
			_cp_lin(sf, "tproj.1", self.tproj[1])  # type: ignore[arg-type]
			for i, b in enumerate(self.layerwise_blocks):
				_cp_tf(sf, f"txtfusion.layerwise_blocks.{i}", b)  # type: ignore[arg-type]
			_cp_lin(sf, "txtfusion.projector", self.txt_projector)
			for i, b in enumerate(self.refiner_blocks):
				_cp_tf(sf, f"txtfusion.refiner_blocks.{i}", b)  # type: ignore[arg-type]
			self.txtmlp_norm.load_scale(sf.read_cpu_small("txtmlp.0.scale"), dev, dt)
			_cp_lin(sf, "txtmlp.1", self.txtmlp_l1)
			_cp_lin(sf, "txtmlp.3", self.txtmlp_l2)
			self.last_norm.load_scale(sf.read_cpu_small("last.norm.scale"), dev, dt)
			_cp_lin(sf, "last.linear", self.last_linear)
			self.last_mod_lin = sf.read_cpu_small("last.modulation.lin").to(device=dev, dtype=dt)

	@torch.no_grad()
	def encode_context(self, context_12l: torch.Tensor) -> torch.Tensor:
		"""Run `txtfusion` + `txtmlp` once per prompt (reused across all 4 denoising steps!)."""
		b, l, n, d = context_12l.shape
		x = context_12l.to(device=self.device, dtype=self.dtype).reshape(b * l, n, d)
		for blk in self.layerwise_blocks:
			x = blk(x.contiguous())
		x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
		x = self.txt_projector(x).squeeze(-1)
		for blk in self.refiner_blocks:
			x = blk(x)
		x = self.txtmlp_norm(x)
		x = F.gelu(self.txtmlp_l1(x), approximate="tanh")
		return self.txtmlp_l2(x)

	@torch.no_grad()
	def forward_step(
		self,
		latent: torch.Tensor,
		timestep: torch.Tensor,
		ctx_emb: torch.Tensor,
		freqs: torch.Tensor,
	) -> tuple[torch.Tensor, dict[str, float]]:
		"""Execute one full 12B Krea 2 diffusion step (`first` + 28 Hybrid v5 blocks + `last`)."""
		bs, c, h_orig, w_orig = latent.shape
		h_, w_ = h_orig // self.patch, w_orig // self.patch
		img = rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=self.patch, pw=self.patch)
		img_tokens = img.shape[1]
		img = self.first(img.to(self.dtype))

		t_emb = self.tmlp(krea2_timestep_embedding(timestep, self.tdim).unsqueeze(1).to(self.dtype))
		tvec = self.tproj(t_emb)

		txtlen = ctx_emb.shape[1]
		combined = torch.cat((ctx_emb, img), dim=1)
		del img

		combined, stats = self.uma_engine.run_all_blocks(combined, tvec=tvec, freqs=freqs)

		# LastLayer
		mod_out = t_emb + self.last_mod_lin.unsqueeze(0)
		scale, shift = mod_out.chunk(2, dim=1)
		final = self.last_linear((1.0 + scale) * self.last_norm(combined) + shift)
		out = final[:, txtlen : txtlen + img_tokens, :]
		out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_, w=w_, ph=self.patch, pw=self.patch, c=c)
		return out, stats

	@torch.no_grad()
	def sample_turbo_4step(
		self,
		height: int,
		width: int,
		context_12l: torch.Tensor,
		*,
		steps: int = 4,
		shift: float = 1.15,
		seed: int = 42,
	) -> tuple[torch.Tensor, list[dict[str, float]]]:
		"""Run Krea 2 Turbo FlowMatch Euler denoising (`shift=1.15`, 4 steps) returning `Wan21` latent."""
		gen = torch.Generator(device="cpu").manual_seed(seed)
		h_lat, w_lat = height // 8, width // 8
		latent = torch.randn((1, 16, h_lat, w_lat), generator=gen, dtype=torch.float32).to(self.device)

		ctx_emb = self.encode_context(context_12l)
		txtlen = ctx_emb.shape[1]
		h_p, w_p = h_lat // 2, w_lat // 2
		img_ids = torch.zeros(h_p, w_p, 3, device=self.device, dtype=torch.float32)
		img_ids[..., 1] = torch.arange(h_p, device=self.device, dtype=torch.float32)[:, None]
		img_ids[..., 2] = torch.arange(w_p, device=self.device, dtype=torch.float32)[None, :]
		pos = torch.cat([torch.zeros(1, txtlen, 3, device=self.device), img_ids.reshape(1, h_p * w_p, 3)], dim=1)
		freqs = krea2_embed_nd(pos, headdim=128, theta=1000)

		# FlowMatch shifted sigma schedule: 1.0 -> 0.0
		t_lin = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
		sigmas = (shift * t_lin) / (1.0 + (shift - 1.0) * t_lin)

		step_logs: list[dict[str, float]] = []
		for i in range(steps):
			sigma = float(sigmas[i])
			sigma_next = float(sigmas[i + 1])
			t_tensor = torch.tensor([sigma], device=self.device, dtype=torch.float32)
			v_pred, st = self.forward_step(latent, t_tensor, ctx_emb, freqs)
			# Flow-matching Euler step: x_{t_next} = x_t + (sigma_next - sigma) * v_pred
			latent = latent + (sigma_next - sigma) * v_pred.float()
			step_logs.append({"step": i + 1, "sigma": round(sigma, 4), **st})

		return wan21_unnormalize_latent(latent.to(self.dtype)), step_logs

	def close(self) -> None:
		self.uma_engine.close()
