"""Drop-in ComfyUI & comfy-kitchen Intel XPU integration for Krea 2 INT8 ConvRot.

Plugs directly into the verified 2026 ComfyUI / comfy-kitchen interfaces:
1. `comfy.model_management.supports_int8_compute()` — removes the Intel XPU exclusion (ComfyUI#18636).
2. `comfy_kitchen.tensor.int8.TensorWiseINT8Layout.supports_fast_matmul()` — enables fast INT8 on `torch.xpu`.
3. `comfy_kitchen.registry.BackendRegistry` — registers backend `"xpu_krea2"` with the exact
   `(name, module, capabilities: dict[str, FunctionConstraints])` contract AND prepends `"xpu_krea2"`
   into `registry.set_priority(...)` so `get_capable_backend()` dispatches `int8_linear`,
   `quantize_and_rotate_rowwise`, and `quantize_int8_rowwise` to our fused XPU/CUDA kernels.
"""

from __future__ import annotations

import logging
import types
from typing import Any

import torch

from krea2_intel_xpu.triton_kernels import (
	fused_convrot_rht_quant_int8,
	fused_quantize_int8_rowwise,
	krea2_w8a8_convrot_linear,
	krea2_w8a8_rms_modulated_linear,
)

logger = logging.getLogger("krea2_intel_xpu")


def is_xpu_available() -> bool:
	return hasattr(torch, "xpu") and torch.xpu.is_available()


def _build_kitchen_backend_module() -> types.ModuleType:
	"""Construct a backend module compatible with `comfy_kitchen.registry.BackendRegistry`."""
	mod = types.ModuleType("krea2_intel_xpu._kitchen_backend")

	def int8_linear(
		x: torch.Tensor,
		weight: torch.Tensor,
		weight_scale: torch.Tensor,
		bias: torch.Tensor | None = None,
		out_dtype: torch.dtype = torch.bfloat16,
		convrot: bool = False,
		convrot_groupsize: int = 256,
		input_act: str | None = None,
		input_act_weight: torch.Tensor | None = None,
		input_act_eps: float = 0.0,
		residual: torch.Tensor | None = None,
		residual_scale: torch.Tensor | None = None,
		**_extra: Any,
	) -> torch.Tensor:
		if input_act is not None:
			from comfy_kitchen.backends.eager.quantization import _apply_input_act  # type: ignore[import-not-found]

			x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
		return krea2_w8a8_convrot_linear(
			x,
			weight,
			weight_scale,
			bias,
			out_dtype=out_dtype,
			convrot=convrot,
			convrot_groupsize=convrot_groupsize,
			residual=residual,
			residual_scale=residual_scale,
		)

	def quantize_and_rotate_rowwise(
		x: torch.Tensor,
		h: torch.Tensor,
		group_size: int,
		stochastic_rounding: int | None = 0,
	) -> tuple[torch.Tensor, torch.Tensor]:
		if stochastic_rounding is not None and stochastic_rounding > 0:
			from comfy_kitchen.backends.eager.quantization import (  # type: ignore[import-not-found]
				quantize_and_rotate_rowwise as _eager_qrr,
			)

			return _eager_qrr(x, h, group_size, stochastic_rounding=stochastic_rounding)
		x_q, x_scale = fused_convrot_rht_quant_int8(x.reshape(-1, x.shape[-1]), group_size=group_size)
		return x_q.reshape_as(x), x_scale.reshape(*x.shape[:-1], 1)

	def quantize_int8_rowwise(
		x: torch.Tensor,
		stochastic_rounding: int | None = 0,
	) -> tuple[torch.Tensor, torch.Tensor]:
		if stochastic_rounding is not None and stochastic_rounding > 0:
			from comfy_kitchen.backends.eager.quantization import (  # type: ignore[import-not-found]
				quantize_int8_rowwise as _eager_qr,
			)

			return _eager_qr(x, stochastic_rounding=stochastic_rounding)
		x_q, x_scale = fused_quantize_int8_rowwise(x.reshape(-1, x.shape[-1]))
		return x_q.reshape_as(x), x_scale.reshape(*x.shape[:-1], 1)

	def int8_linear_rms_modulated(
		x: torch.Tensor,
		norm_weight: torch.Tensor,
		norm_eps: float,
		modulation_scale: torch.Tensor,
		weight: torch.Tensor,
		weight_scale: torch.Tensor,
		bias: torch.Tensor | None = None,
		out_dtype: torch.dtype = torch.bfloat16,
		convrot: bool = False,
		convrot_groupsize: int = 256,
		**_extra: Any,
	) -> torch.Tensor:
		return krea2_w8a8_rms_modulated_linear(
			x,
			weight,
			weight_scale,
			bias,
			norm_weight=norm_weight,
			norm_eps=norm_eps,
			modulation_scale=modulation_scale,
			out_dtype=out_dtype,
			convrot=convrot,
			convrot_groupsize=convrot_groupsize,
		)

	mod.int8_linear = int8_linear  # type: ignore[attr-defined]
	mod.int8_linear_rms_modulated = int8_linear_rms_modulated  # type: ignore[attr-defined]
	mod.quantize_and_rotate_rowwise = quantize_and_rotate_rowwise  # type: ignore[attr-defined]
	mod.quantize_int8_rowwise = quantize_int8_rowwise  # type: ignore[attr-defined]
	return mod


def patch_comfyui_xpu_int8(*, enable_cuda: bool = False) -> dict[str, bool]:
	"""Enable native Intel XPU (and optionally CUDA/Turing) INT8 ConvRot fast path in ComfyUI & comfy-kitchen."""
	status = {"model_management": False, "int8_layout": False, "kitchen_registry": False}

	# 1. Unblock comfy.model_management.supports_int8_compute() for Intel XPU
	try:
		import comfy.model_management as mm  # type: ignore[import-not-found]

		orig_supports = getattr(mm, "supports_int8_compute", None)
		if orig_supports is not None and not getattr(orig_supports, "_krea2_xpu_patched", False):

			def _supports_int8_compute(device: Any = None) -> bool:
				dev = device if device is not None else mm.get_torch_device()
				if getattr(dev, "type", None) == "xpu":
					return True
				return bool(orig_supports(device))

			_supports_int8_compute._krea2_xpu_patched = True  # type: ignore[attr-defined]
			mm.supports_int8_compute = _supports_int8_compute
			status["model_management"] = True
	except ImportError:
		pass

	# 2. Enable TensorWiseINT8Layout.supports_fast_matmul() on Intel XPU
	try:
		from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout  # type: ignore[import-not-found]

		orig_fast = TensorWiseINT8Layout.supports_fast_matmul
		if not getattr(orig_fast, "_krea2_xpu_patched", False):

			@classmethod  # type: ignore[misc]
			def _supports_fast_matmul(cls: type) -> bool:
				if is_xpu_available():
					return True
				return bool(orig_fast())

			_supports_fast_matmul._krea2_xpu_patched = True  # type: ignore[attr-defined]
			TensorWiseINT8Layout.supports_fast_matmul = _supports_fast_matmul  # type: ignore[assignment]
			status["int8_layout"] = True
	except ImportError:
		pass

	# 3. Register fused XPU backend with comfy_kitchen.registry using the real BackendRegistry contract
	try:
		from comfy_kitchen.registry import registry  # type: ignore[import-not-found]

		backend_mod = _build_kitchen_backend_module()
		devices = frozenset({"xpu", "cuda"}) if enable_cuda else frozenset({"xpu"})

		try:
			from comfy_kitchen.constraints import (  # type: ignore[import-not-found]
				FunctionConstraints,
				ParamConstraint,
			)

			std_floats = frozenset({torch.float16, torch.bfloat16, torch.float32})
			capabilities: dict[str, Any] = {
				"int8_linear": FunctionConstraints(
					params={
						"x": ParamConstraint(dtypes=std_floats),
						"weight": ParamConstraint(dtypes=frozenset({torch.int8})),
						"weight_scale": ParamConstraint(dtypes=std_floats),
						"out_dtype": ParamConstraint(dtypes=std_floats),
						"convrot": ParamConstraint(dtypes=frozenset({bool})),
						"convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
						"input_act": ParamConstraint(dtypes=frozenset({str, type(None)})),
					},
					default_devices=devices,
				),
				"int8_linear_rms_modulated": FunctionConstraints(
					params={
						"x": ParamConstraint(dtypes=std_floats),
						"norm_weight": ParamConstraint(dtypes=std_floats),
						"modulation_scale": ParamConstraint(dtypes=std_floats),
						"weight": ParamConstraint(dtypes=frozenset({torch.int8})),
						"weight_scale": ParamConstraint(dtypes=std_floats),
						"out_dtype": ParamConstraint(dtypes=std_floats),
						"convrot": ParamConstraint(dtypes=frozenset({bool})),
						"convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
					},
					default_devices=devices,
				),
				"quantize_and_rotate_rowwise": FunctionConstraints(
					params={
						"x": ParamConstraint(dtypes=std_floats),
						"h": ParamConstraint(dtypes=std_floats),
						"group_size": ParamConstraint(dtypes=frozenset({int})),
					},
					default_devices=devices,
				),
				"quantize_int8_rowwise": FunctionConstraints(
					params={"x": ParamConstraint(dtypes=std_floats)},
					default_devices=devices,
				),
			}
		except ImportError:
			capabilities = {
				"int8_linear": None,
				"quantize_and_rotate_rowwise": None,
				"quantize_int8_rowwise": None,
			}

		if hasattr(registry, "register"):
			registry.register("xpu_krea2", backend_mod, capabilities)
			# Crucial: BackendRegistry.get_capable_backend() only iterates registry._priority!
			current_prio = list(getattr(registry, "_priority", []))
			if "xpu_krea2" not in current_prio:
				new_prio = ["xpu_krea2", *current_prio]
				if hasattr(registry, "set_priority"):
					registry.set_priority(new_prio)
				elif hasattr(registry, "_priority"):
					registry._priority = new_prio
			status["kitchen_registry"] = True
	except Exception as exc:
		logger.debug("Skipped comfy_kitchen.registry registration: %s", exc)

	return status
