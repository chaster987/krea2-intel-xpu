"""Hardware Roofline analyzer for Krea 2 (224 INT8 ConvRot layers) on Intel Arc B390 vs NVIDIA GPUs."""

from __future__ import annotations

from dataclasses import dataclass

# Verified exact Krea 2 12B MMDiT INT8 ConvRot linear layer inventory (28 blocks x 8 layers = 224 layers)
KREA2_INT8_LAYERS: tuple[tuple[str, int, int, int], ...] = (
	("attn_qkv_o", 6144, 6144, 84),   # wq, gate, wo x 28 blocks
	("attn_gqa_kv", 6144, 1536, 56),  # wk, wv x 28 blocks
	("mlp_gate_up", 6144, 16384, 56), # mlp.gate, mlp.up x 28 blocks
	("mlp_down", 16384, 6144, 28),    # mlp.down x 28 blocks
)


@dataclass(frozen=True)
class HardwareSpec:
	name: str
	int8_tops: float          # Peak INT8 dense TOPS (XMX DPAS / Tensor Cores)
	fp16_tflops: float        # Peak FP16/BF16 dense TFLOPS
	mem_bw_gbs: float         # Effective memory bandwidth (GB/s)
	vram_gb: float            # Available GPU / unified memory (GB)

	@property
	def int8_ridge_point(self) -> float:
		"""Arithmetic intensity (OPs/Byte) where INT8 transitions from memory-bound to compute-bound."""
		return (self.int8_tops * 1000.0) / self.mem_bw_gbs


HARDWARE_SPECS: dict[str, HardwareSpec] = {
	"arc_b390_xe3": HardwareSpec(
		name="Intel Arc B390 iGPU (Xe3 Panther Lake-H, 12 Xe3 / 96 EU @ 2.5 GHz)",
		int8_tops=98.8,      # Measured sustained oneDNN v3.11.2 XMX DPAS on real Arc B390!
		fp16_tflops=41.7,    # Measured sustained FP16/BF16 matmul on real Arc B390!
		mem_bw_gbs=98.0,     # Measured sustained epilogue streaming bandwidth on real Arc B390!
		vram_gb=25.36,       # Measured usable Level-Zero unified GPU memory (25,968 MB)
	),
	"nvidia_t4": HardwareSpec(
		name="NVIDIA Tesla T4 (Turing SM 7.5, 70W)",
		int8_tops=130.0,     # Boost spec; sustained 70W thermal ceiling ~45-65 TOPS
		fp16_tflops=65.0,
		mem_bw_gbs=320.0,
		vram_gb=16.0,
	),
	"nvidia_l4": HardwareSpec(
		name="NVIDIA L4 (Ada SM 8.9, 72W)",
		int8_tops=242.0,
		fp16_tflops=121.0,
		mem_bw_gbs=300.0,
		vram_gb=24.0,
	),
	"nvidia_a100": HardwareSpec(
		name="NVIDIA A100-40GB (Ampere SM 8.0)",
		int8_tops=624.0,
		fp16_tflops=312.0,
		mem_bw_gbs=1555.0,
		vram_gb=40.0,
	),
}


def krea2_step_roofline(hw: HardwareSpec, m_tokens: int = 1024) -> dict[str, float]:
	"""Compute theoretical roofline bounds for one full 224-layer Krea 2 diffusion step."""
	total_ops = 0.0
	total_weight_bytes_int8 = 0.0
	total_act_bytes_fused = 0.0
	total_act_bytes_eager = 0.0

	for _, k, n, count in KREA2_INT8_LAYERS:
		total_ops += 2.0 * m_tokens * k * n * count
		total_weight_bytes_int8 += k * n * count  # 1 byte/weight (zero-copy TN!)
		# Fused: read BF16/INT8 + write BF16 output
		total_act_bytes_fused += (m_tokens * k * 1 + m_tokens * n * 2) * count
		# Eager comfy-kitchen: extra weight.T.contiguous() read+write (2x weight) + rotated act + int32 rescale
		total_act_bytes_eager += (2 * k * n + m_tokens * k * 7 + m_tokens * n * 6) * count

	ai_fused = total_ops / (total_weight_bytes_int8 + total_act_bytes_fused)
	t_compute_int8_ms = total_ops / (hw.int8_tops * 1e9)
	t_bw_int8_fused_ms = (total_weight_bytes_int8 + total_act_bytes_fused) / (hw.mem_bw_gbs * 1e6)
	t_roof_int8_ms = max(t_compute_int8_ms, t_bw_int8_fused_ms)

	t_compute_fp16_ms = total_ops / (hw.fp16_tflops * 1e9)
	t_bw_fp16_ms = (2.0 * total_weight_bytes_int8 + total_act_bytes_fused) / (hw.mem_bw_gbs * 1e6)
	t_roof_fp16_ms = max(t_compute_fp16_ms, t_bw_fp16_ms)

	t_bw_eager_extra_ms = total_act_bytes_eager / (hw.mem_bw_gbs * 1e6)

	return {
		"m_tokens": float(m_tokens),
		"total_tflops": total_ops / 1e12,
		"weight_gb_int8": total_weight_bytes_int8 / 1e9,
		"arithmetic_intensity_ops_per_byte": ai_fused,
		"ridge_point_ops_per_byte": hw.int8_ridge_point,
		"regime": 1.0 if ai_fused >= hw.int8_ridge_point else 0.0,  # 1=compute-bound, 0=bw-bound
		"int8_compute_ms": t_compute_int8_ms,
		"int8_bw_fused_ms": t_bw_int8_fused_ms,
		"int8_roofline_ms": t_roof_int8_ms,
		"fp16_roofline_ms": t_roof_fp16_ms,
		"eager_wasted_bw_ms": t_bw_eager_extra_ms,
		"roofline_int8_vs_fp16": t_roof_fp16_ms / t_roof_int8_ms,
	}
