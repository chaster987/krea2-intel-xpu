"""ComfyUI custom_nodes entry point for Krea 2 Intel XPU W8A8 INT8 ConvRot acceleration.

Drop this folder into `ComfyUI/custom_nodes/krea2-intel-xpu` to automatically unlock:
- `comfy.model_management.supports_int8_compute()` on Intel Arc XPU
- `comfy_kitchen.tensor.int8.TensorWiseINT8Layout.supports_fast_matmul()` on Intel Arc XPU
- Fused Triton-XPU Kronecker-16x16 ConvRot RHT + cached weight transpose + XMX `torch._int_mm`
  + fused INT32 rescale/bias/residual epilogue.
"""

from __future__ import annotations

import logging

from krea2_intel_xpu.comfy_bridge import is_xpu_available, patch_comfyui_xpu_int8

logger = logging.getLogger("krea2_intel_xpu")

_PATCH_STATUS = patch_comfyui_xpu_int8()
if any(_PATCH_STATUS.values()):
	logger.info(
		"[krea2-intel-xpu] Patched ComfyUI/comfy-kitchen for Intel XPU (xpu_available=%s): %s",
		is_xpu_available(),
		_PATCH_STATUS,
	)

NODE_CLASS_MAPPINGS: dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "patch_comfyui_xpu_int8"]
