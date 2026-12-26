"""Krea 2 W8A8 INT8 ConvRot Acceleration Framework for Intel Arc XPU (Xe3/Xe2) & NVIDIA CUDA."""

from krea2_intel_xpu.comfy_bridge import (
	get_xpu_bridge_config,
	is_xpu_available,
	patch_comfyui_xpu_int8,
	register_comfy_kitchen_backend,
	unregister_comfy_kitchen_backend,
)
from krea2_intel_xpu.krea2_model import Krea2SingleStreamDiT, krea2_embed_nd, wan21_unnormalize_latent
from krea2_intel_xpu.loader import (
	FastPinnedSafetensorsReader,
	HostMemorySnapshot,
	Krea2UMAEngine,
	load_real_krea2_block_from_handle,
	load_real_krea2_block_pinned,
	query_host_memory,
)
from krea2_intel_xpu.vae_fast import QwenImageVAEDecoder2D
from krea2_intel_xpu.modules import (
	Krea2FusedMMDiTBlock,
	Krea2FusedQKVGateProj,
	Krea2FusedSwiGLUMLP,
	Krea2INT8ConvRotLinear,
)
from krea2_intel_xpu.sycl_ext import is_sycl_ext_available, load_sycl_ext, reset_sycl_ext_cache
from krea2_intel_xpu.reference import (
	build_regular_hadamard,
	fast_regular_hadamard_radix4,
	quantize_int8_convrot_weight_ref,
	quantize_int8_rowwise_ref,
	w8a8_convrot_linear_ref,
)
from krea2_intel_xpu.roofline import HARDWARE_SPECS, HardwareSpec, KREA2_INT8_LAYERS, krea2_step_roofline
from krea2_intel_xpu.runtime import DeviceProfile, best_available_device, prefer_tn_for_shape, probe_device
from krea2_intel_xpu.sage_attn_xpu import (
	is_sage_attn_enabled,
	quantize_per_block_bhm,
	sage_attention_prequant_xpu,
	sage_attention_xpu,
)
from krea2_intel_xpu.triton_kernels import (
	ActivationConvRotCache,
	WeightTransposeCache,
	fused_convrot_rht_quant_int8,
	fused_int32_epilogue,
	fused_quantize_int8_rowwise,
	fused_rmsnorm_adaln_convrot_rht_quant_int8,
	fused_situ_convrot_rht_quant_int8,
	fused_swiglu_convrot_rht_quant_int8,
	krea2_w8a8_convrot_linear,
	krea2_w8a8_fused_mlp_block,
	krea2_w8a8_rms_modulated_linear,
	krea2_w8a8_situ_down_linear,
	krea2_w8a8_swiglu_down_linear,
)

__all__ = [
	"ActivationConvRotCache",
	"DeviceProfile",
	"FastPinnedSafetensorsReader",
	"HARDWARE_SPECS",
	"HardwareSpec",
	"HostMemorySnapshot",
	"KREA2_INT8_LAYERS",
	"Krea2FusedMMDiTBlock",
	"Krea2FusedQKVGateProj",
	"Krea2FusedSwiGLUMLP",
	"Krea2INT8ConvRotLinear",
	"Krea2SingleStreamDiT",
	"Krea2UMAEngine",
	"QwenImageVAEDecoder2D",
	"WeightTransposeCache",
	"best_available_device",
	"build_regular_hadamard",
	"fast_regular_hadamard_radix4",
	"fused_convrot_rht_quant_int8",
	"fused_int32_epilogue",
	"fused_quantize_int8_rowwise",
	"fused_rmsnorm_adaln_convrot_rht_quant_int8",
	"fused_situ_convrot_rht_quant_int8",
	"fused_swiglu_convrot_rht_quant_int8",
	"get_xpu_bridge_config",
	"is_sage_attn_enabled",
	"is_sycl_ext_available",
	"is_xpu_available",
	"krea2_step_roofline",
	"krea2_w8a8_convrot_linear",
	"krea2_w8a8_fused_mlp_block",
	"krea2_w8a8_rms_modulated_linear",
	"krea2_w8a8_situ_down_linear",
	"krea2_w8a8_swiglu_down_linear",
	"load_real_krea2_block_from_handle",
	"load_sycl_ext",
	"patch_comfyui_xpu_int8",
	"prefer_tn_for_shape",
	"probe_device",
	"quantize_int8_convrot_weight_ref",
	"quantize_int8_rowwise_ref",
	"quantize_per_block_bhm",
	"query_host_memory",
	"register_comfy_kitchen_backend",
	"reset_sycl_ext_cache",
	"sage_attention_prequant_xpu",
	"sage_attention_xpu",
	"unregister_comfy_kitchen_backend",
	"w8a8_convrot_linear_ref",
]
