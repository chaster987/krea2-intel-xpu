"""End-to-end Krea 2 12B MMDiT v4 Acceleration Framework Benchmark on Intel Arc XPU / NVIDIA CUDA.

Uses high-level framework modules (`Krea2FusedQKVGateProj`, `Krea2INT8ConvRotLinear`,
`Krea2FusedSwiGLUMLP`) with automatic per-shape TN/NN layout selection and v4 fused
`RMSNorm + AdaLN + ConvRot` block entry.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from krea2_intel_xpu import (
	Krea2FusedQKVGateProj,
	Krea2FusedSwiGLUMLP,
	Krea2INT8ConvRotLinear,
	best_available_device,
	prefer_tn_for_shape,
	probe_device,
	quantize_int8_convrot_weight_ref,
)


def _sync(dev: torch.device) -> None:
	if dev.type == "cuda":
		torch.cuda.synchronize(dev)
	elif dev.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.synchronize(dev)


def bench(fn, dev: torch.device, warmup: int = 5, iters: int = 15) -> float:
	for _ in range(warmup):
		fn()
	_sync(dev)
	times = []
	for _ in range(iters):
		t0 = time.perf_counter()
		fn()
		_sync(dev)
		times.append((time.perf_counter() - t0) * 1000.0)
	times.sort()
	return times[len(times) // 2]


def main() -> None:
	parser = argparse.ArgumentParser(description="Benchmark Krea 2 v4 Framework on XPU/CUDA.")
	parser.add_argument("--device", default=None, help="Target device (default: auto xpu/cuda/cpu)")
	parser.add_argument("--tokens", default="256,512,1024,2048", help="Comma-separated M token counts")
	parser.add_argument("--out-json", default=None, help="Optional JSON output path")
	args = parser.parse_args()

	dev = torch.device(args.device) if args.device else best_available_device()
	prof = probe_device(dev)
	print("=== Device Profile ===")
	print(prof.summary())

	# Probe all 4 real Krea 2 shapes once
	print("\n=== Per-Shape Auto-Layout Selection (TN zero-copy vs NN) ===")
	shape_layouts = {}
	for name, k, n in [
		("attn_qkv_gate_cat", 6144, 15360),
		("attn_wo", 6144, 6144),
		("mlp_gate_up_cat", 6144, 32768),
		("mlp_down", 16384, 6144),
	]:
		use_tn = prefer_tn_for_shape(dev, k, n)
		shape_layouts[name] = "TN" if use_tn else "NN"
		print(f"  {name:20s} [{n:5d}, {k:5d}] -> {shape_layouts[name]}")

	torch.manual_seed(42)
	wq, wsq = quantize_int8_convrot_weight_ref(torch.randn(6144, 6144, device=dev) * 0.02, group_size=256)
	wk, wsk = quantize_int8_convrot_weight_ref(torch.randn(1536, 6144, device=dev) * 0.02, group_size=256)
	wv, wsv = quantize_int8_convrot_weight_ref(torch.randn(1536, 6144, device=dev) * 0.02, group_size=256)
	wga, wsga = quantize_int8_convrot_weight_ref(torch.randn(6144, 6144, device=dev) * 0.02, group_size=256)
	wo, wso = quantize_int8_convrot_weight_ref(torch.randn(6144, 6144, device=dev) * 0.02, group_size=256)
	wmg, wsmg = quantize_int8_convrot_weight_ref(torch.randn(16384, 6144, device=dev) * 0.02, group_size=256)
	wmu, wsmu = quantize_int8_convrot_weight_ref(torch.randn(16384, 6144, device=dev) * 0.02, group_size=256)
	wmd, wsmd = quantize_int8_convrot_weight_ref(torch.randn(6144, 16384, device=dev) * 0.02, group_size=256)

	qkvg_mod = Krea2FusedQKVGateProj(wq, wsq, wk, wsk, wv, wsv, wga, wsga, out_dtype=torch.bfloat16)
	wo_mod = Krea2INT8ConvRotLinear(wo, wso, out_dtype=torch.bfloat16)
	mlp_mod = Krea2FusedSwiGLUMLP(wmg, wsmg, wmu, wsmu, wmd, wsmd, out_dtype=torch.bfloat16)

	# BF16 reference weights (for BF16 native comparison on the exact same device)
	bf_qkvg_t = torch.randn(6144, 15360, device=dev, dtype=torch.bfloat16) * 0.02
	bf_wo_t = torch.randn(6144, 6144, device=dev, dtype=torch.bfloat16) * 0.02
	bf_gu_t = torch.randn(6144, 32768, device=dev, dtype=torch.bfloat16) * 0.02
	bf_d_t = torch.randn(16384, 6144, device=dev, dtype=torch.bfloat16) * 0.02

	nw_a = torch.ones(6144, device=dev, dtype=torch.bfloat16)
	ms_a = torch.ones(6144, device=dev, dtype=torch.bfloat16)

	print(f"\n{'M':>5s} | {'BF16/blk':>9s} | {'v5/blk':>8s} | {'BF16/28b':>9s} | {'v5/28b':>9s} | {'vs BF16':>7s} | {'Eff TOPS':>8s}")
	print("-" * 74)

	rows = {}
	for m_str in args.tokens.split(","):
		m = int(m_str.strip())
		x_a = torch.randn(m, 6144, device=dev, dtype=torch.bfloat16)
		x_o = torch.randn(m, 6144, device=dev, dtype=torch.bfloat16)
		x_m = torch.randn(m, 6144, device=dev, dtype=torch.bfloat16)

		def run_bf16():
			xf = x_a.float()
			xa_n = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw_a.float() * ms_a.float()).to(torch.bfloat16)
			_ = torch.mm(xa_n, bf_qkvg_t)
			_ = torch.mm(x_o, bf_wo_t)
			gu = torch.mm(x_m, bf_gu_t)
			return torch.mm(F.silu(gu[:, :16384]) * gu[:, 16384:], bf_d_t)

		def run_v4():
			_ = qkvg_mod(x_a, norm_weight=nw_a, norm_eps=1e-6, modulation_scale=ms_a)
			_ = wo_mod(x_o)
			return mlp_mod(x_m)

		iters = 15 if m <= 1024 else 7
		t_bf = bench(run_bf16, dev, warmup=4, iters=iters)
		t_v4 = bench(run_v4, dev, warmup=4, iters=iters)
		flops_blk = 2.0 * m * (6144 * 15360 + 6144 * 6144 + 6144 * 32768 + 16384 * 6144)
		eff_tops = flops_blk / (t_v4 * 1e9)
		print(f"{m:5d} | {t_bf:7.2f}ms | {t_v4:6.2f}ms | {t_bf*28:7.1f}ms | {t_v4*28:7.1f}ms | {t_bf/t_v4:6.2f}x | {eff_tops:7.1f}")
		rows[f"M={m}"] = {
			"bf16_blk_ms": round(t_bf, 3),
			"v4_blk_ms": round(t_v4, 3),
			"bf16_28blks_ms": round(t_bf * 28, 1),
			"v4_28blks_ms": round(t_v4 * 28, 1),
			"speedup_vs_bf16": round(t_bf / t_v4, 3),
			"eff_tops": round(eff_tops, 2),
		}

	if args.out_json:
		payload = {"device_profile": prof.summary(), "shape_layouts": shape_layouts, "scaling": rows}
		with open(args.out_json, "w", encoding="utf-8") as f:
			json.dump(payload, f, indent=2)
		print(f"\n[SAVED] {args.out_json}")


if __name__ == "__main__":
	main()
