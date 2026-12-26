"""Exact T=1 2D `channels_last` BF16 Decoder for Real `qwen_image_vae.safetensors` (Wan2.1/Qwen Image VAE).

Mathematical identity for still images (`T = 1`, `cache_x = None`):
In `CausalConv3d(kernel=(3,3,3))`, causal padding prepends 2 zero frames `[0, 0, x_0]`, so the 3D
convolution is mathematically identical to 2D `F.conv2d(x_0, weight[:, :, -1, :, :])` — eliminating
3D tensor overhead and activating Intel oneDNN `channels_last` NHWC BF16 2D XMX convolutions directly!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from krea2_intel_xpu.sycl_ext import load_sycl_ext

_BF16_SILU_LUTS: dict[str, torch.Tensor] = {}


def _get_bf16_silu_lut(device: torch.device) -> torch.Tensor:
	key = str(device)
	lut = _BF16_SILU_LUTS.get(key)
	if lut is None:
		lut = F.silu(torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).to(device))
		_BF16_SILU_LUTS[key] = lut
	return lut


class _RMSNorm2d(nn.Module):
	def __init__(self, dim: int) -> None:
		super().__init__()
		self.scale = dim**0.5
		self.register_buffer("gamma", torch.ones(1, dim, 1, 1))

	def forward(self, x: torch.Tensor, *, apply_silu: bool = False) -> torch.Tensor:
		# Fast bit-exact SYCL NHWC BF16 RMSNorm (+ optional SiLU LUT) for Intel XPU!
		if (
			x.device.type == "xpu"
			and x.dtype == torch.bfloat16
			and x.dim() == 4
			and x.shape[1] in (96, 192, 384)
			and x.is_contiguous(memory_format=torch.channels_last)
			and not torch.is_grad_enabled()
		):
			ext = load_sycl_ext()
			if ext is not None and hasattr(ext, "vae_rmsnorm_silu_nhwc_bf16"):
				b, _, h, w = x.shape
				if x.numel() > 32 * 1024**2:
					norm = torch.empty((b, 1, h, w), device=x.device, dtype=torch.float32)
					for part, dst in zip(x.split(64, dim=2), norm.split(64, dim=2)):
						dst.copy_(torch.linalg.vector_norm(part.float(), dim=1, keepdim=True))
				else:
					norm = torch.linalg.vector_norm(x.float(), dim=1, keepdim=True)
				scale = (self.scale * self.gamma.to(x.dtype)).reshape(-1)
				lut = _get_bf16_silu_lut(x.device) if apply_silu else None
				return ext.vae_rmsnorm_silu_nhwc_bf16(x, scale, norm, lut)

		# Channel-only normalization has no spatial dependencies. Bound temporary
		# FP32 allocations so a full-size decode does not evict cached DiT layers.
		if x.device.type == "xpu" and x.numel() > 32*1024**2 and not torch.is_grad_enabled():
			out = torch.empty_like(x)
			scale = self.scale * self.gamma.to(x.dtype)
			for part, dest in zip(x.split(64, dim=2), out.split(64, dim=2)):
				val = F.normalize(part.float(), dim=1).to(x.dtype) * scale
				dest.copy_(F.silu(val) if apply_silu else val)
			return out
		out = F.normalize(x.float(), dim=1).to(x.dtype) * (self.scale * self.gamma.to(x.dtype))
		return F.silu(out) if apply_silu else out


class _ResBlock2d(nn.Module):
	def __init__(self, in_dim: int, out_dim: int) -> None:
		super().__init__()
		self.n0 = _RMSNorm2d(in_dim)
		self.c0 = nn.Conv2d(in_dim, out_dim, 3, padding=1)
		self.n1 = _RMSNorm2d(out_dim)
		self.c1 = nn.Conv2d(out_dim, out_dim, 3, padding=1)
		self.shortcut = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = self.c0(self.n0(x, apply_silu=True))
		h = self.c1(self.n1(h, apply_silu=True))
		return h + self.shortcut(x)


class _AttnBlock2d(nn.Module):
	def __init__(self, dim: int) -> None:
		super().__init__()
		self.norm = _RMSNorm2d(dim)
		self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
		self.proj = nn.Conv2d(dim, dim, 1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		b, c, h, w = x.shape
		q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=1)
		q = q.reshape(b, 1, c, h * w).transpose(-2, -1)
		k = k.reshape(b, 1, c, h * w).transpose(-2, -1)
		v = v.reshape(b, 1, c, h * w).transpose(-2, -1)
		out = F.scaled_dot_product_attention(q, k, v)
		out = out.transpose(-2, -1).reshape(b, c, h, w)
		return x + self.proj(out)


class _Upsample2d(nn.Module):
	def __init__(self, dim: int) -> None:
		super().__init__()
		self.conv = nn.Conv2d(dim, dim // 2, 3, padding=1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest-exact"))


class QwenImageVAEDecoder2D(nn.Module):
	"""Exact T=1 still-image decoder matching `Comfy-Org/Krea-2` `vae/qwen_image_vae.safetensors`."""

	def __init__(self, dim: int = 96, z_dim: int = 16) -> None:
		super().__init__()
		self.conv2 = nn.Conv2d(z_dim, z_dim, 1)
		self.conv1 = nn.Conv2d(z_dim, dim * 4, 3, padding=1)
		self.middle = nn.Sequential(
			_ResBlock2d(dim * 4, dim * 4),
			_AttnBlock2d(dim * 4),
			_ResBlock2d(dim * 4, dim * 4),
		)
		dims = [dim * u for u in (4, 4, 4, 2, 1)]
		ups: list[nn.Module] = []
		for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
			if i in (1, 2, 3):
				in_d = in_d // 2
			for _ in range(3):
				ups.append(_ResBlock2d(in_d, out_d))
				in_d = out_d
			if i != 3:
				ups.append(_Upsample2d(out_d))
		self.upsamples = nn.Sequential(*ups)
		self.head_norm = _RMSNorm2d(dim)
		self.head_conv = nn.Conv2d(dim, 3, 3, padding=1)

	@classmethod
	def from_safetensors(
		cls,
		path: str,
		device: str | torch.device,
		dtype: torch.dtype = torch.bfloat16,
	) -> QwenImageVAEDecoder2D:
		"""Load real `qwen_image_vae.safetensors` directly into `channels_last` 2D XPU modules."""
		dev = torch.device(device)
		model = cls(dim=96, z_dim=16)

		def _load_conv(sf, key_prefix: str, conv: nn.Conv2d) -> None:
			w = sf.get_tensor(f"{key_prefix}.weight")
			if w.ndim == 5:
				# Exact T=1 causal Conv3d equivalence: slice final temporal tap t=-1
				w = w[:, :, -1, :, :].contiguous()
			conv.weight.data.copy_(w)
			conv.bias.data.copy_(sf.get_tensor(f"{key_prefix}.bias"))

		def _load_gamma(sf, key: str, norm: _RMSNorm2d) -> None:
			g = sf.get_tensor(key).reshape(1, -1, 1, 1)
			norm.gamma.data.copy_(g)

		def _load_res(sf, prefix: str, blk: _ResBlock2d) -> None:
			_load_gamma(sf, f"{prefix}.residual.0.gamma", blk.n0)
			_load_conv(sf, f"{prefix}.residual.2", blk.c0)
			_load_gamma(sf, f"{prefix}.residual.3.gamma", blk.n1)
			_load_conv(sf, f"{prefix}.residual.6", blk.c1)
			if isinstance(blk.shortcut, nn.Conv2d):
				_load_conv(sf, f"{prefix}.shortcut", blk.shortcut)

		with safe_open(path, framework="pt", device="cpu") as sf:
			_load_conv(sf, "conv2", model.conv2)
			_load_conv(sf, "decoder.conv1", model.conv1)
			_load_res(sf, "decoder.middle.0", model.middle[0])  # type: ignore[arg-type]
			_load_gamma(sf, "decoder.middle.1.norm.gamma", model.middle[1].norm)  # type: ignore[attr-defined]
			_load_conv(sf, "decoder.middle.1.to_qkv", model.middle[1].to_qkv)  # type: ignore[attr-defined]
			_load_conv(sf, "decoder.middle.1.proj", model.middle[1].proj)  # type: ignore[attr-defined]
			_load_res(sf, "decoder.middle.2", model.middle[2])  # type: ignore[arg-type]

			for idx, mod in enumerate(model.upsamples):
				if isinstance(mod, _ResBlock2d):
					_load_res(sf, f"decoder.upsamples.{idx}", mod)
				elif isinstance(mod, _Upsample2d):
					_load_conv(sf, f"decoder.upsamples.{idx}.resample.1", mod.conv)

			_load_gamma(sf, "decoder.head.0.gamma", model.head_norm)
			_load_conv(sf, "decoder.head.2", model.head_conv)

		return model.to(device=dev, dtype=dtype, memory_format=torch.channels_last).eval()

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		x = self.conv2(z)
		x = self.conv1(x)
		x = self.middle(x)
		x = self.upsamples(x)
		return self.head_conv(self.head_norm(x, apply_silu=True))
