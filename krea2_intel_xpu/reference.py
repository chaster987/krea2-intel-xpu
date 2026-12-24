"""Exact comfy-kitchen ConvRot Regular Hadamard Transform and W8A8 INT8 reference math."""

from __future__ import annotations

import math

import torch

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def build_regular_hadamard(
	size: int,
	device: str | torch.device = "cpu",
	dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
	"""Build normalized Regular Hadamard matrix matching comfy_kitchen.tensor.int8_utils._build_hadamard.

	Base 4x4 matrix:
	    [[ 1,  1,  1, -1],
	     [ 1,  1, -1,  1],
	     [ 1, -1,  1,  1],
	     [-1,  1,  1,  1]]
	"""
	key = (size, str(device), dtype)
	if key in _HADAMARD_CACHE:
		return _HADAMARD_CACHE[key]

	if size < 4 or (size & (size - 1)) != 0 or int(round(math.log(size, 4))) ** 0 != 1:
		raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
	# Exact power-of-4 check: bit_length is odd (4=100, 16=10000, 64=1000000, 256=100000000)
	if (size.bit_length() - 1) % 2 != 0:
		raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")

	h4 = torch.tensor(
		[[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
		dtype=dtype,
		device=device,
	)
	h = h4
	current = 4
	while current < size:
		h = torch.kron(h, h4)
		current *= 4

	h_norm = h / math.sqrt(size)
	_HADAMARD_CACHE[key] = h_norm
	return h_norm


def fast_regular_hadamard_radix4(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
	"""O(N log4 G) Radix-4 Fast Regular Hadamard Transform — exact algebraic match to x_grouped @ H_G.

	For a 4-tuple (a, b, c, d) with s = a + b + c + d:
	    [a, b, c, d] @ H4 = [s - 2*d, s - 2*c, s - 2*b, s - 2*a]
	Notice H4 is symmetric and orthogonal (H4 @ H4^T = 4*I), and Kronecker power H_{4^k}
	factors into k stages of stride-4^stage radix-4 butterflies with zero matrix loads.
	"""
	if group_size < 4 or (group_size & (group_size - 1)) != 0 or ((group_size.bit_length() - 1) % 2 != 0):
		raise ValueError(f"group_size must be a power of 4 (4, 16, 64, 256, ...), got {group_size}")
	orig_shape = x.shape
	k_dim = orig_shape[-1]
	if k_dim % group_size != 0:
		raise ValueError(f"Last dim {k_dim} is not divisible by group_size {group_size}")

	stages = (group_size.bit_length() - 1) // 2
	n_groups = k_dim // group_size
	y = x.to(torch.float32).reshape(-1, n_groups, group_size)

	# Stage s operates on blocks of stride 4^s: reshape to (..., 4, stride) and apply H4 along the 4-axis
	for stage in range(stages):
		stride = 1 << (2 * stage)
		outer = group_size // (4 * stride)
		view = y.reshape(-1, n_groups, outer, 4, stride)
		a = view[:, :, :, 0, :]
		b = view[:, :, :, 1, :]
		c = view[:, :, :, 2, :]
		d = view[:, :, :, 3, :]
		s = a + b + c + d
		# y0 = s - 2*d, y1 = s - 2*c, y2 = s - 2*b, y3 = s - 2*a
		y = torch.stack((s - 2.0 * d, s - 2.0 * c, s - 2.0 * b, s - 2.0 * a), dim=3).reshape(
			-1, n_groups, group_size
		)

	y = y * (1.0 / math.sqrt(group_size))
	return y.reshape(orig_shape).to(x.dtype)


def quantize_int8_rowwise_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
	"""Symmetric dynamic per-row INT8 quantization matching comfy-kitchen."""
	x_fp32 = x.to(torch.float32)
	absmax = x_fp32.abs().amax(dim=-1, keepdim=True)
	scale = (absmax / 127.0).clamp(min=1e-12)
	q = torch.clamp(torch.round(x_fp32 / scale), -127.0, 127.0).to(torch.int8)
	return q, scale.squeeze(-1)


def quantize_int8_convrot_weight_ref(
	weight: torch.Tensor,
	group_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Offline ConvRot weight rotation + per-channel INT8 quantization."""
	w_rot = fast_regular_hadamard_radix4(weight.to(torch.float32), group_size=group_size)
	return quantize_int8_rowwise_ref(w_rot)


def w8a8_convrot_linear_ref(
	x: torch.Tensor,
	qweight: torch.Tensor,
	weight_scale: torch.Tensor,
	bias: torch.Tensor | None = None,
	*,
	out_dtype: torch.dtype = torch.bfloat16,
	convrot: bool = True,
	convrot_groupsize: int = 256,
	residual: torch.Tensor | None = None,
	residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
	"""Exact reference W8A8 ConvRot linear matching comfy-kitchen eager semantics."""
	orig_shape = x.shape
	x_2d = x.reshape(-1, orig_shape[-1])
	if convrot:
		h = build_regular_hadamard(convrot_groupsize, device=x.device, dtype=torch.float32)
		n_groups = x_2d.shape[-1] // convrot_groupsize
		x_rot = torch.matmul(x_2d.to(torch.float32).reshape(-1, n_groups, convrot_groupsize), h).reshape_as(x_2d)
	else:
		x_rot = x_2d.to(torch.float32)

	x_q, x_scale = quantize_int8_rowwise_ref(x_rot)
	# Exact INT32 accumulation:
	# - Intel XPU torch._int_mm supports arbitrary shapes via oneDNN (while matmul(int32, int32) is unsupported).
	# - CUDA torch._int_mm requires M > 16 and K, N multiples of 8 (else fallback to CPU int32 matmul).
	if x_q.device.type == "xpu" and hasattr(torch, "_int_mm"):
		acc = torch._int_mm(x_q.contiguous(), qweight.t())
	elif (
		x_q.device.type == "cuda"
		and hasattr(torch, "_int_mm")
		and x_q.shape[0] > 16
		and x_q.shape[1] % 8 == 0
		and qweight.shape[0] % 8 == 0
	):
		acc = torch._int_mm(x_q.contiguous(), qweight.t())
	elif x_q.device.type in ("cuda", "xpu"):
		acc = torch.matmul(x_q.to(device="cpu", dtype=torch.int32), qweight.t().to(device="cpu", dtype=torch.int32)).to(
			x_q.device
		)
	else:
		acc = torch.matmul(x_q.to(torch.int32), qweight.t().to(torch.int32))
	w_scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(1, -1)
	out = acc.to(torch.float32) * (x_scale.reshape(-1, 1) * w_scale)
	out = out.to(out_dtype)
	if bias is not None:
		out = out + bias.to(device=x.device, dtype=out_dtype).reshape(1, -1)
	out = out.reshape(*orig_shape[:-1], qweight.shape[0])
	if residual is not None:
		r = residual.to(device=x.device, dtype=out_dtype)
		if residual_scale is not None:
			out = r + out * residual_scale.to(device=x.device, dtype=out_dtype)
		else:
			out = r + out
	return out
