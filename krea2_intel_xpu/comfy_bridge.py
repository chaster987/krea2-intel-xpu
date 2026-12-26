"""Low-coupling ComfyUI & comfy-kitchen Intel XPU INT8/ConvRot integration.

Design principles (addressing real-world ComfyUI 0.50 + Arc B580/B390 feedback):
1. **General Intel XPU INT8 / ConvRot backend by default (`KREA2_XPU_SCOPE=all`)**:
   Accelerates all compatible `comfy_kitchen` `int8_linear`, `int8_linear_rms_modulated`,
   `quantize_and_rotate_rowwise`, and `quantize_int8_rowwise` calls on Intel XPU (with optional
   `KREA2_XPU_SCOPE=krea2` to restrict dispatch strictly to Krea 2 / Qwen3-VL ConvRot shapes).
2. **Version-resilient, low-coupling registration**:
   - Uses `comfy_kitchen.registry` public registration + dynamic `FunctionConstraints.call_rules`
     probing so unsupported activations, unknown upstream kwargs, odd group sizes, or scope
     mismatches fall through cleanly to the next backend (OmniXPU / Triton / Eager) with zero
     private `comfy_kitchen` imports.
   - Probes `comfy.model_management.supports_int8_compute()` and
     `TensorWiseINT8Layout.supports_fast_matmul()` *before* patching: if upstream ComfyUI or
     another plugin (e.g., `ComfyUI-OmniXPU`) already returns `True` on XPU, leaves them untouched!
   - Full runtime controls via environment variables:
     * `KREA2_XPU_ENABLE=0|1` (default `1`): master switch for ComfyUI / comfy-kitchen integration.
     * `KREA2_XPU_SCOPE=all|krea2` (default `all`): global XPU INT8 acceleration vs Krea 2 shapes only.
     * `KREA2_XPU_BACKEND=auto|sycl|triton` (default `auto`): native SYCL+oneDNN vs Triton-XPU.
     * `KREA2_XPU_PATCH_COMFY_CORE=auto|0|1` (default `auto`): probe-only core unlock vs pure registry.
3. **Standalone library entrypoint (zero custom_nodes hijacking required)**:
   External projects (or `pip install` users) can call `register_comfy_kitchen_backend()` /
   `unregister_comfy_kitchen_backend()` directly without installing into `ComfyUI/custom_nodes/`.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import logging
import os
import types
from typing import Any

import torch
import torch.nn.functional as F

from krea2_intel_xpu.sage_attn_xpu import is_sage_attn_enabled
from krea2_intel_xpu.sycl_ext import is_sycl_ext_available
from krea2_intel_xpu.triton_kernels import (
	fused_convrot_rht_quant_int8,
	fused_quantize_int8_rowwise,
	krea2_w8a8_convrot_linear,
	krea2_w8a8_rms_modulated_linear,
	krea2_w8a8_situ_down_linear,
	krea2_w8a8_swiglu_down_linear,
)

logger = logging.getLogger("krea2_intel_xpu")

BACKEND_NAME = "xpu_krea2"
_SUPPORTED_INPUT_ACTS = frozenset({None, "none", "swiglu", "situ", "rms_norm", "gelu_tanh"})
# Canonical Krea 2 12B DiT & Qwen3-VL-4B INT8 ConvRot dimensions for `KREA2_XPU_SCOPE=krea2`.
_KREA2_SCOPE_DIMS = frozenset({1536, 2560, 6144, 9728, 16384})
_KNOWN_INT8_LINEAR_KWARGS = frozenset({
	"x",
	"weight",
	"weight_scale",
	"bias",
	"out_dtype",
	"convrot",
	"convrot_groupsize",
	"input_act",
	"input_act_weight",
	"input_act_eps",
	"residual",
	"residual_scale",
})
_KNOWN_RMS_MOD_KWARGS = frozenset({
	"x",
	"norm_weight",
	"norm_eps",
	"modulation_scale",
	"weight",
	"weight_scale",
	"bias",
	"out_dtype",
	"convrot",
	"convrot_groupsize",
})
_LOGGED_FALLBACKS: set[str] = set()


def _env_flag(name: str, default: bool = True) -> bool:
	raw = os.environ.get(name)
	if raw is None or not raw.strip():
		return default
	return raw.strip().lower() not in ("0", "false", "no", "off", "disable", "disabled")


def get_xpu_bridge_config() -> dict[str, Any]:
	"""Return effective runtime configuration parsed from `KREA2_XPU_*` environment variables."""
	scope = os.environ.get("KREA2_XPU_SCOPE", "all").strip().lower()
	if scope not in ("all", "krea2"):
		scope = "all"
	patch_core = os.environ.get("KREA2_XPU_PATCH_COMFY_CORE", "auto").strip().lower()
	if patch_core not in ("auto", "0", "1", "false", "true", "off", "on"):
		patch_core = "auto"
	backend = os.environ.get("KREA2_XPU_BACKEND", "auto").strip().lower()
	return {
		"enabled": _env_flag("KREA2_XPU_ENABLE", True),
		"scope": scope,
		"backend": backend,
		"patch_comfy_core": patch_core,
		"sycl_ext_available": is_sycl_ext_available(),
		"sage_attn_enabled": is_sage_attn_enabled(),
	}


def is_xpu_available() -> bool:
	return hasattr(torch, "xpu") and torch.xpu.is_available()


def _log_fallback_once(key: str, msg: str, *args: Any) -> None:
	if key not in _LOGGED_FALLBACKS:
		_LOGGED_FALLBACKS.add(key)
		logger.warning(msg, *args)


def _matches_scope(
	x: torch.Tensor | None,
	weight: torch.Tensor | None,
	convrot: bool,
	input_act: str | None = None,
) -> bool:
	if get_xpu_bridge_config()["scope"] != "krea2":
		return True
	if not convrot:
		return False
	if weight is not None and weight.dim() == 2:
		n, k = int(weight.shape[0]), int(weight.shape[1])
		return (k % 256 == 0) and (k in _KREA2_SCOPE_DIMS or n in _KREA2_SCOPE_DIMS)
	if x is not None and x.dim() >= 1:
		k = int(x.shape[-1]) // (2 if input_act in ("swiglu", "situ") else 1)
		return (k % 256 == 0) and (k in _KREA2_SCOPE_DIMS)
	return False


def _sycl_only_blocked() -> bool:
	return os.environ.get("KREA2_XPU_BACKEND", "auto").strip().lower() == "sycl_only" and not is_sycl_ext_available()


def _check_int8_linear_supported(kwargs: Mapping[str, Any]) -> tuple[bool, str, str]:
	"""Validate whether our XPU backend supports this `int8_linear` call cleanly."""
	if not _env_flag("KREA2_XPU_ENABLE", True):
		return False, "__backend__", "disabled via KREA2_XPU_ENABLE=0"
	if _sycl_only_blocked():
		return False, "__backend__", "KREA2_XPU_BACKEND=sycl_only but _krea2_xpu_sycl is unavailable"

	for k, v in kwargs.items():
		if k not in _KNOWN_INT8_LINEAR_KWARGS and v is not None and v is not False:
			return False, k, f"unsupported extra kwarg {k}={v!r}"

	input_act = kwargs.get("input_act")
	if input_act not in _SUPPORTED_INPUT_ACTS:
		return False, "input_act", f"unsupported input_act {input_act!r}"

	if input_act == "rms_norm" and kwargs.get("input_act_weight") is None:
		return False, "input_act_weight", "rms_norm requires input_act_weight"

	x = kwargs.get("x")
	weight = kwargs.get("weight")
	convrot = bool(kwargs.get("convrot", False))
	groupsize = int(kwargs.get("convrot_groupsize", 256))

	if convrot and groupsize != 256:
		return False, "convrot_groupsize", f"only convrot_groupsize=256 supported, got {groupsize}"

	if isinstance(x, torch.Tensor) and isinstance(weight, torch.Tensor):
		if x.numel() == 0 or weight.dim() != 2:
			return False, "x", "empty input or non-2D weight"
		k_eff = int(x.shape[-1]) // 2 if input_act in ("swiglu", "situ") else int(x.shape[-1])
		if input_act in ("swiglu", "situ") and (int(x.shape[-1]) % 2 != 0):
			return False, "x", f"{input_act} requires even inner dimension"
		if k_eff != int(weight.shape[-1]):
			return False, "x", f"inner dim mismatch: {k_eff} vs {int(weight.shape[-1])}"
		if convrot and (k_eff % groupsize != 0):
			return False, "x", f"K={k_eff} not divisible by convrot_groupsize={groupsize}"
		residual = kwargs.get("residual")
		residual_scale = kwargs.get("residual_scale")
		if residual is not None:
			if not isinstance(residual_scale, torch.Tensor) or residual_scale.numel() not in (1, int(weight.shape[0])):
				return False, "residual_scale", "residual requires scalar or [N] residual_scale"

	if not _matches_scope(
		x if isinstance(x, torch.Tensor) else None,
		weight if isinstance(weight, torch.Tensor) else None,
		convrot=convrot,
		input_act=input_act,
	):
		return False, "__scope__", "outside KREA2_XPU_SCOPE=krea2"

	return True, "", ""


def _check_rms_modulated_supported(kwargs: Mapping[str, Any]) -> tuple[bool, str, str]:
	if not _env_flag("KREA2_XPU_ENABLE", True):
		return False, "__backend__", "disabled via KREA2_XPU_ENABLE=0"
	if _sycl_only_blocked():
		return False, "__backend__", "KREA2_XPU_BACKEND=sycl_only but _krea2_xpu_sycl is unavailable"

	for k, v in kwargs.items():
		if k not in _KNOWN_RMS_MOD_KWARGS and v is not None and v is not False:
			return False, k, f"unsupported extra kwarg {k}={v!r}"

	x = kwargs.get("x")
	weight = kwargs.get("weight")
	mod = kwargs.get("modulation_scale")
	convrot = bool(kwargs.get("convrot", False))
	groupsize = int(kwargs.get("convrot_groupsize", 256))

	if convrot and groupsize != 256:
		return False, "convrot_groupsize", f"only convrot_groupsize=256 supported, got {groupsize}"
	if isinstance(x, torch.Tensor):
		if x.numel() == 0:
			return False, "x", "empty input"
		k = int(x.shape[-1])
		if isinstance(mod, torch.Tensor) and mod.numel() != k:
			return False, "modulation_scale", f"expected batch-one modulation of {k} elements, got {mod.numel()}"
		if convrot and (k % groupsize != 0):
			return False, "x", f"K={k} not divisible by convrot_groupsize={groupsize}"

	if not _matches_scope(
		x if isinstance(x, torch.Tensor) else None,
		weight if isinstance(weight, torch.Tensor) else None,
		convrot=convrot,
	):
		return False, "__scope__", "outside KREA2_XPU_SCOPE=krea2"

	return True, "", ""


def _check_quant_supported(kwargs: Mapping[str, Any], *, require_group_256: bool = False) -> tuple[bool, str, str]:
	if not _env_flag("KREA2_XPU_ENABLE", True):
		return False, "__backend__", "disabled via KREA2_XPU_ENABLE=0"
	if _sycl_only_blocked():
		return False, "__backend__", "KREA2_XPU_BACKEND=sycl_only but _krea2_xpu_sycl is unavailable"
	sr = kwargs.get("stochastic_rounding", 0)
	if sr is not None and sr > 0:
		return False, "stochastic_rounding", "stochastic rounding handled by fallback backend"
	x = kwargs.get("x")
	if isinstance(x, torch.Tensor) and x.numel() == 0:
		return False, "x", "empty input"
	if require_group_256:
		gs = int(kwargs.get("group_size", 256))
		if gs != 256:
			return False, "group_size", f"only group_size=256 supported, got {gs}"
		if isinstance(x, torch.Tensor) and x.shape[-1] % 256 != 0:
			return False, "x", f"K={x.shape[-1]} not divisible by 256"
	return True, "", ""


def _fallback_to_next_backend(func_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
	"""Delegate cleanly to the next capable `comfy_kitchen` backend without importing private helpers."""
	from comfy_kitchen.registry import registry  # type: ignore[import-not-found]

	prio = list(getattr(registry, "_priority", []))
	candidates = [name for name in prio if name != BACKEND_NAME]
	if "eager" not in candidates:
		candidates.append("eager")

	last_exc: Exception | None = None
	for cand in candidates:
		if not registry.is_available(cand):
			continue
		try:
			impl = registry.get_implementation(func_name, backend=cand)
		except Exception as exc:
			last_exc = exc
			continue
		return impl(*args, **kwargs)

	if last_exc is not None:
		raise last_exc
	raise RuntimeError(f"No fallback backend available in comfy_kitchen.registry for {func_name}")


def _build_kitchen_backend_module() -> types.ModuleType:
	"""Construct a version-resilient backend module for `comfy_kitchen.registry.BackendRegistry`."""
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
		call_kwargs: dict[str, Any] = {
			"x": x,
			"weight": weight,
			"weight_scale": weight_scale,
			"bias": bias,
			"out_dtype": out_dtype,
			"convrot": convrot,
			"convrot_groupsize": convrot_groupsize,
			"input_act": input_act,
			"input_act_weight": input_act_weight,
			"input_act_eps": input_act_eps,
			"residual": residual,
			"residual_scale": residual_scale,
			**_extra,
		}
		ok, param, reason = _check_int8_linear_supported(call_kwargs)
		if not ok:
			return _fallback_to_next_backend("int8_linear", (), call_kwargs)

		try:
			# Fused zero-copy strided SwiGLU + ConvRot RHT256 + oneDNN s8->bf16!
			if input_act == "swiglu":
				orig_shape = x.shape
				x_2d = x.reshape(-1, orig_shape[-1])
				gate_2d, up_2d = x_2d.chunk(2, dim=-1)
				if convrot:
					out_2d = krea2_w8a8_swiglu_down_linear(
						gate_2d,
						up_2d,
						weight,
						weight_scale,
						bias,
						out_dtype=out_dtype,
						convrot_groupsize=convrot_groupsize,
						residual=residual,
						residual_scale=residual_scale,
					)
					return out_2d.reshape(*orig_shape[:-1], weight.shape[0])
				x = F.silu(gate_2d).mul(up_2d).reshape(*orig_shape[:-1], gate_2d.shape[-1])

			# Fused zero-copy strided MOSS-Image SiTU ([hidden | gate]) + ConvRot RHT256 + oneDNN s8->bf16!
			elif input_act == "situ":
				orig_shape = x.shape
				x_2d = x.reshape(-1, orig_shape[-1])
				hidden_2d, gate_2d = x_2d.chunk(2, dim=-1)
				if convrot:
					out_2d = krea2_w8a8_situ_down_linear(
						hidden_2d,
						gate_2d,
						weight,
						weight_scale,
						bias,
						out_dtype=out_dtype,
						convrot_groupsize=convrot_groupsize,
						residual=residual,
						residual_scale=residual_scale,
					)
					return out_2d.reshape(*orig_shape[:-1], weight.shape[0])
				hf = hidden_2d.to(torch.float32)
				gf = gate_2d.to(torch.float32)
				x = ((25.0 * torch.tanh(hf * 0.04)) * ((4.0 * torch.tanh(gf * 0.25)) * torch.sigmoid(gf))).to(x.dtype).reshape(
					*orig_shape[:-1], hidden_2d.shape[-1]
				)

			# Fused single-launch RMSNorm + ConvRot RHT256 + oneDNN s8->bf16!
			elif input_act == "rms_norm":
				if convrot:
					return krea2_w8a8_rms_modulated_linear(
						x,
						weight,
						weight_scale,
						bias,
						norm_weight=input_act_weight,
						norm_eps=float(input_act_eps),
						modulation_scale=None,
						out_dtype=out_dtype,
						convrot=True,
						convrot_groupsize=convrot_groupsize,
						residual=residual,
						residual_scale=residual_scale,
					)
				w_norm = input_act_weight.to(device=x.device, dtype=x.dtype) if input_act_weight is not None else None
				x = F.rms_norm(x, (x.shape[-1],), weight=w_norm, eps=float(input_act_eps))

			elif input_act == "gelu_tanh":
				x = F.gelu(x, approximate="tanh")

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
		except Exception as exc:
			_log_fallback_once(
				f"int8_linear:{type(exc).__name__}",
				"[krea2-intel-xpu] int8_linear fell back to next comfy_kitchen backend due to %s: %s",
				type(exc).__name__,
				exc,
			)
			return _fallback_to_next_backend("int8_linear", (), call_kwargs)

	def quantize_and_rotate_rowwise(
		x: torch.Tensor,
		h: torch.Tensor,
		group_size: int,
		stochastic_rounding: int | None = 0,
	) -> tuple[torch.Tensor, torch.Tensor]:
		call_kwargs = {
			"x": x,
			"h": h,
			"group_size": group_size,
			"stochastic_rounding": stochastic_rounding,
		}
		ok, _, _ = _check_quant_supported(call_kwargs, require_group_256=True)
		if not ok:
			return _fallback_to_next_backend("quantize_and_rotate_rowwise", (), call_kwargs)
		try:
			x_q, x_scale = fused_convrot_rht_quant_int8(x.reshape(-1, x.shape[-1]), group_size=group_size)
			return x_q.reshape_as(x), x_scale.reshape(*x.shape[:-1], 1)
		except Exception as exc:
			_log_fallback_once(
				f"quantize_and_rotate_rowwise:{type(exc).__name__}",
				"[krea2-intel-xpu] quantize_and_rotate_rowwise fell back due to %s: %s",
				type(exc).__name__,
				exc,
			)
			return _fallback_to_next_backend("quantize_and_rotate_rowwise", (), call_kwargs)

	def quantize_int8_rowwise(
		x: torch.Tensor,
		stochastic_rounding: int | None = 0,
	) -> tuple[torch.Tensor, torch.Tensor]:
		call_kwargs = {"x": x, "stochastic_rounding": stochastic_rounding}
		ok, _, _ = _check_quant_supported(call_kwargs, require_group_256=False)
		if not ok:
			return _fallback_to_next_backend("quantize_int8_rowwise", (), call_kwargs)
		try:
			x_q, x_scale = fused_quantize_int8_rowwise(x.reshape(-1, x.shape[-1]))
			return x_q.reshape_as(x), x_scale.reshape(*x.shape[:-1], 1)
		except Exception as exc:
			_log_fallback_once(
				f"quantize_int8_rowwise:{type(exc).__name__}",
				"[krea2-intel-xpu] quantize_int8_rowwise fell back due to %s: %s",
				type(exc).__name__,
				exc,
			)
			return _fallback_to_next_backend("quantize_int8_rowwise", (), call_kwargs)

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
		call_kwargs: dict[str, Any] = {
			"x": x,
			"norm_weight": norm_weight,
			"norm_eps": norm_eps,
			"modulation_scale": modulation_scale,
			"weight": weight,
			"weight_scale": weight_scale,
			"bias": bias,
			"out_dtype": out_dtype,
			"convrot": convrot,
			"convrot_groupsize": convrot_groupsize,
			**_extra,
		}
		ok, _, _ = _check_rms_modulated_supported(call_kwargs)
		if not ok:
			return _fallback_to_next_backend("int8_linear_rms_modulated", (), call_kwargs)
		try:
			# Match comfy_kitchen contract: rms_norm(x, norm_weight, norm_eps) * (1.0 + modulation_scale)
			eff_mod = (1.0 + modulation_scale.to(device=x.device, dtype=torch.float32)).reshape(-1)
			return krea2_w8a8_rms_modulated_linear(
				x,
				weight,
				weight_scale,
				bias,
				norm_weight=norm_weight,
				norm_eps=float(norm_eps),
				modulation_scale=eff_mod,
				out_dtype=out_dtype,
				convrot=convrot,
				convrot_groupsize=convrot_groupsize,
			)
		except Exception as exc:
			_log_fallback_once(
				f"int8_linear_rms_modulated:{type(exc).__name__}",
				"[krea2-intel-xpu] int8_linear_rms_modulated fell back due to %s: %s",
				type(exc).__name__,
				exc,
			)
			return _fallback_to_next_backend("int8_linear_rms_modulated", (), call_kwargs)

	mod.int8_linear = int8_linear  # type: ignore[attr-defined]
	mod.int8_linear_rms_modulated = int8_linear_rms_modulated  # type: ignore[attr-defined]
	mod.quantize_and_rotate_rowwise = quantize_and_rotate_rowwise  # type: ignore[attr-defined]
	mod.quantize_int8_rowwise = quantize_int8_rowwise  # type: ignore[attr-defined]
	return mod


def _build_capabilities(devices: frozenset[str]) -> dict[str, Any]:
	"""Build version-resilient `FunctionConstraints` (probing `call_rules` support dynamically)."""
	try:
		from comfy_kitchen.constraints import (  # type: ignore[import-not-found]
			FunctionConstraints,
			ParamConstraint,
			ValidationResult,
		)
	except ImportError:
		return {
			"int8_linear": None,
			"int8_linear_rms_modulated": None,
			"quantize_and_rotate_rowwise": None,
			"quantize_int8_rowwise": None,
		}

	supports_call_rules = "call_rules" in inspect.signature(FunctionConstraints).parameters

	def _make_fc(params: dict[str, Any], rule: Any = None) -> Any:
		fc_kwargs: dict[str, Any] = {"params": params, "default_devices": devices}
		if supports_call_rules and rule is not None:
			fc_kwargs["call_rules"] = (rule,)
		return FunctionConstraints(**fc_kwargs)

	def _int8_linear_rule(kwargs: Mapping[str, Any]) -> Any:
		ok, param, reason = _check_int8_linear_supported(kwargs)
		return ValidationResult.ok() if ok else ValidationResult.fail(param, reason)

	def _rms_mod_rule(kwargs: Mapping[str, Any]) -> Any:
		ok, param, reason = _check_rms_modulated_supported(kwargs)
		return ValidationResult.ok() if ok else ValidationResult.fail(param, reason)

	def _qrr_rule(kwargs: Mapping[str, Any]) -> Any:
		ok, param, reason = _check_quant_supported(kwargs, require_group_256=True)
		return ValidationResult.ok() if ok else ValidationResult.fail(param, reason)

	def _qr_rule(kwargs: Mapping[str, Any]) -> Any:
		ok, param, reason = _check_quant_supported(kwargs, require_group_256=False)
		return ValidationResult.ok() if ok else ValidationResult.fail(param, reason)

	std_floats = frozenset({torch.float16, torch.bfloat16, torch.float32})
	return {
		"int8_linear": _make_fc(
			{
				"x": ParamConstraint(dtypes=std_floats),
				"weight": ParamConstraint(dtypes=frozenset({torch.int8})),
				"weight_scale": ParamConstraint(dtypes=std_floats),
				"out_dtype": ParamConstraint(dtypes=std_floats),
				"convrot": ParamConstraint(dtypes=frozenset({bool})),
				"convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
				"input_act": ParamConstraint(dtypes=frozenset({str, type(None)})),
			},
			_int8_linear_rule,
		),
		"int8_linear_rms_modulated": _make_fc(
			{
				"x": ParamConstraint(dtypes=std_floats),
				"norm_weight": ParamConstraint(dtypes=std_floats),
				"modulation_scale": ParamConstraint(dtypes=std_floats),
				"weight": ParamConstraint(dtypes=frozenset({torch.int8})),
				"weight_scale": ParamConstraint(dtypes=std_floats),
				"out_dtype": ParamConstraint(dtypes=std_floats),
				"convrot": ParamConstraint(dtypes=frozenset({bool})),
				"convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
			},
			_rms_mod_rule,
		),
		"quantize_and_rotate_rowwise": _make_fc(
			{
				"x": ParamConstraint(dtypes=std_floats),
				"h": ParamConstraint(dtypes=std_floats),
				"group_size": ParamConstraint(dtypes=frozenset({int})),
			},
			_qrr_rule,
		),
		"quantize_int8_rowwise": _make_fc(
			{"x": ParamConstraint(dtypes=std_floats)},
			_qr_rule,
		),
	}


def register_comfy_kitchen_backend(*, enable_cuda: bool = False, prepend_priority: bool = True) -> bool:
	"""Pure low-coupling registration into `comfy_kitchen.registry` (zero ComfyUI core monkeypatching).

	Can be called directly by standalone applications or companion plugins (e.g. `ComfyUI-OmniXPU`).
	"""
	if not _env_flag("KREA2_XPU_ENABLE", True):
		return False
	if _sycl_only_blocked():
		logger.warning(
			"[krea2-intel-xpu] KREA2_XPU_BACKEND=sycl_only: `_krea2_xpu_sycl` not available; "
			"skipping comfy_kitchen.registry registration so ComfyUI keeps its baseline backend."
		)
		return False
	try:
		from comfy_kitchen.registry import registry  # type: ignore[import-not-found]
	except ImportError:
		return False

	backend_mod = _build_kitchen_backend_module()
	devices = frozenset({"xpu", "cuda"}) if enable_cuda else frozenset({"xpu"})
	capabilities = _build_capabilities(devices)

	if not hasattr(registry, "register"):
		return False

	registry.register(BACKEND_NAME, backend_mod, capabilities)
	if hasattr(registry, "enable"):
		registry.enable(BACKEND_NAME)

	current_prio = list(getattr(registry, "_priority", []))
	if prepend_priority:
		new_prio = [BACKEND_NAME, *(name for name in current_prio if name != BACKEND_NAME)]
	elif BACKEND_NAME not in current_prio:
		new_prio = [*current_prio, BACKEND_NAME]
	else:
		new_prio = current_prio

	if hasattr(registry, "set_priority"):
		registry.set_priority(new_prio)
	elif hasattr(registry, "_priority"):
		registry._priority = new_prio
	return True


def unregister_comfy_kitchen_backend() -> bool:
	"""Disable and remove `xpu_krea2` from `comfy_kitchen.registry` cleanly."""
	try:
		from comfy_kitchen.registry import registry  # type: ignore[import-not-found]
	except ImportError:
		return False

	if hasattr(registry, "disable"):
		registry.disable(BACKEND_NAME)
	current_prio = list(getattr(registry, "_priority", []))
	if BACKEND_NAME in current_prio:
		new_prio = [name for name in current_prio if name != BACKEND_NAME]
		if hasattr(registry, "set_priority"):
			registry.set_priority(new_prio)
		elif hasattr(registry, "_priority"):
			registry._priority = new_prio
	return True


def patch_comfyui_xpu_int8(*, enable_cuda: bool = False) -> dict[str, bool]:
	"""Enable Intel XPU INT8/ConvRot acceleration in ComfyUI & comfy-kitchen with minimal coupling.

	- Honors `KREA2_XPU_ENABLE=0` (clean no-op).
	- Honors `KREA2_XPU_PATCH_COMFY_CORE=0` (skips ComfyUI core / layout patches, uses registry only).
	- In default `KREA2_XPU_PATCH_COMFY_CORE=auto` mode, probes whether ComfyUI / `comfy_kitchen`
	  already allow XPU INT8 before touching them, avoiding duplicate monkeypatches with newer
	  ComfyUI releases or `ComfyUI-OmniXPU`.
	"""
	cfg = get_xpu_bridge_config()
	status: dict[str, bool] = {
		"model_management": False,
		"int8_layout": False,
		"kitchen_registry": False,
	}
	if not cfg["enabled"]:
		logger.info("[krea2-intel-xpu] Disabled via KREA2_XPU_ENABLE=0; skipping all patches.")
		return status

	patch_mode = cfg["patch_comfy_core"]
	allow_core_patch = patch_mode not in ("0", "false", "off")
	force_core_patch = patch_mode in ("1", "true", "on")

	# 1. Probe & conditionally unblock comfy.model_management.supports_int8_compute() on XPU
	if allow_core_patch:
		try:
			import comfy.model_management as mm  # type: ignore[import-not-found]

			orig_supports = getattr(mm, "supports_int8_compute", None)
			if orig_supports is not None and not getattr(orig_supports, "_krea2_xpu_patched", False):
				already_ok = False
				if not force_core_patch and is_xpu_available():
					try:
						already_ok = bool(orig_supports(torch.device("xpu")))
					except Exception:
						already_ok = False
				if not already_ok:

					def _supports_int8_compute(device: Any = None) -> bool:
						if _env_flag("KREA2_XPU_ENABLE", True):
							dev = device if device is not None else mm.get_torch_device()
							if getattr(dev, "type", None) == "xpu":
								return True
						return bool(orig_supports(device))

					_supports_int8_compute._krea2_xpu_patched = True  # type: ignore[attr-defined]
					mm.supports_int8_compute = _supports_int8_compute
					status["model_management"] = True
		except Exception as exc:
			logger.debug("Skipped comfy.model_management probe/patch: %s", exc)

	# 2. Probe & conditionally enable TensorWiseINT8Layout.supports_fast_matmul() on XPU
	if allow_core_patch:
		try:
			from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout  # type: ignore[import-not-found]

			orig_fast = getattr(TensorWiseINT8Layout, "supports_fast_matmul", None)
			if orig_fast is not None and not getattr(orig_fast, "_krea2_xpu_patched", False):
				already_fast = False
				if not force_core_patch and is_xpu_available():
					try:
						already_fast = bool(orig_fast())
					except Exception:
						already_fast = False
				if not already_fast:

					@classmethod  # type: ignore[misc]
					def _supports_fast_matmul(cls: type) -> bool:
						if _env_flag("KREA2_XPU_ENABLE", True) and is_xpu_available():
							return True
						return bool(orig_fast())

					_supports_fast_matmul._krea2_xpu_patched = True  # type: ignore[attr-defined]
					TensorWiseINT8Layout.supports_fast_matmul = _supports_fast_matmul  # type: ignore[assignment]
					status["int8_layout"] = True
		except Exception as exc:
			logger.debug("Skipped TensorWiseINT8Layout probe/patch: %s", exc)

	# 3. Register low-coupling backend via comfy_kitchen.registry public API
	try:
		status["kitchen_registry"] = register_comfy_kitchen_backend(enable_cuda=enable_cuda)
	except Exception as exc:
		logger.debug("Skipped comfy_kitchen.registry registration: %s", exc)

	return status
