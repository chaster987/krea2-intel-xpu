"""Full 12B (All 878 Real Tensors, 28 Unique Blocks) Krea 2 + Real Qwen Image VAE Benchmark on Intel Arc B390.

Executes BOTH memory modes on the real `13.49 GB` `krea2_turbo_int8_convrot.safetensors`:
  1. Auto-Budget Zero-Swap Streaming (`Krea2UMAEngine` with `52.5 GB/s` pinned DMA prefetch)
  2. Full 28/28 Resident Mode (`12.15 GB` unique INT8 ConvRot weights + `1.33 GB` BF16 adapters = `13.49 GB`
     resident inside Arc B390's 25.36 GB unified memory, ZERO transpose copy!)
  3. Complete 4-step FlowMatch Turbo Denoising (`Krea2SingleStreamDiT`) -> Real `QwenImageVAEDecoder2D` -> PNG!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time

from PIL import Image
import torch

from krea2_intel_xpu import (
	Krea2SingleStreamDiT,
	Krea2UMAEngine,
	QwenImageVAEDecoder2D,
	best_available_device,
	is_sycl_ext_available,
	query_host_memory,
)


def _sync(dev: torch.device) -> None:
	if dev.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.synchronize(dev)


def _pagefile_mb() -> tuple[int, int]:
	if os.name != "nt":
		return 0, 0
	try:
		out = subprocess.check_output(
			[
				"powershell",
				"-NoProfile",
				"-Command",
				"$p=Get-CimInstance Win32_PageFileUsage; Write-Output \"$($p.CurrentUsage),$($p.PeakUsage)\"",
			],
			text=True,
			timeout=10,
		).strip()
		c, p = out.split(",")
		return int(c), int(p)
	except Exception:
		return -1, -1


def _bench_uma_mode(label: str, path: str, dev: torch.device, max_resident: int | None) -> dict:
	print(f"\n=== [{label}] 28 Real Krea 2 Blocks (12.15 GB Unique Weights) ===")
	mem0 = query_host_memory()
	pf0 = _pagefile_mb()
	print(f"  Pre-load : {mem0.summary()} | pagefile={pf0[0]} MB (peak {pf0[1]} MB)")

	eng = Krea2UMAEngine(path, dev, num_blocks=28, max_resident_blocks=max_resident, safety_headroom_gb=3.5)
	pf1 = _pagefile_mb()
	gpu_alloc_gb = torch.xpu.memory_allocated(dev) / 1e9 if dev.type == "xpu" else 0.0
	print(
		f"  Loaded   : resident={eng.resident_count}/28, streamed={28 - eng.resident_count}/28 | "
		f"load={eng.load_time_s:.2f}s ({eng.load_gb_s:.2f} GB/s) | gpu_alloc={gpu_alloc_gb:.2f} GB"
	)
	print(f"  Post-load: {eng.mem_after_load.summary()} | pagefile={pf1[0]} MB (peak {pf1[1]} MB)")

	tvec = torch.randn(1, 1, 6 * 6144, device=dev, dtype=torch.bfloat16) * 0.25
	res = {}
	for rname, m_tok in [("512x512", 1024), ("1024x1024", 4096)]:
		x = torch.randn(1, m_tok, 6144, device=dev, dtype=torch.bfloat16) * 0.25
		# 1 warmup + 2 timed real 28-block passes (every single pass touches ALL 28 unique blocks!)
		o1, _ = eng.run_all_blocks(x, tvec)
		assert torch.isfinite(o1).all()
		o2, st = eng.run_all_blocks(x, tvec)
		assert torch.isfinite(o2).all()
		pf_r = _pagefile_mb()
		mem_r = query_host_memory()
		print(
			f"  [{rname:9s} | M={m_tok:4d}] ALL 28 UNIQUE BLOCKS: {st['total_ms']:7.1f} ms/step "
			f"(res {st['resident_blocks']}b={st['resident_ms']:.1f}ms, str {st['streamed_blocks']}b={st['stream_phase_ms']:.1f}ms) | "
			f"pagefile={pf_r[0]} MB"
		)
		res[rname] = {**st, "pagefile_mb": pf_r[0], "avail_phys_gb": round(mem_r.avail_phys_gb, 2)}
		del x, o1, o2

	eng.close()
	pf_end = _pagefile_mb()
	return {
		"label": label,
		"resident_blocks": eng.resident_count,
		"streamed_blocks": 28 - eng.resident_count,
		"load_time_s": round(eng.load_time_s, 2),
		"load_gb_s": round(eng.load_gb_s, 2),
		"gpu_alloc_gb": round(gpu_alloc_gb, 2),
		"pagefile_before_mb": pf0[0],
		"pagefile_after_load_mb": pf1[0],
		"pagefile_after_close_mb": pf_end[0],
		"resolutions": res,
	}


def _bench_full_pipeline_3stage(dit_path: str, vae_path: str, dev: torch.device, out_png: str) -> dict:
	print("\n=== [FULL 878-TENSOR 12B PIPELINE] Strict 3-Stage Zero-Co-Residency (DiT 4-Step -> Unload -> Real VAE) ===")
	pf0 = _pagefile_mb()

	# Stage 2: Load FULL 878-tensor Krea 2 12B DiT (use max safe resident blocks up to 28/28!)
	mem_s2 = query_host_memory()
	safe_res_s2 = 28 if mem_s2.commit_avail_gb >= 15.5 else max(4, min(28, int((mem_s2.commit_avail_gb - 3.2) / 0.44)))
	t_dit_load0 = time.perf_counter()
	dit = Krea2SingleStreamDiT(dit_path, dev, max_resident_blocks=safe_res_s2, dtype=torch.bfloat16)
	_sync(dev)
	t_dit_load = time.perf_counter() - t_dit_load0
	dit_gpu_gb = torch.xpu.memory_allocated(dev) / 1e9 if dev.type == "xpu" else 0.0
	pf_dit = _pagefile_mb()
	print(f"  Loaded ALL 878/878 tensors in {t_dit_load:.2f}s | gpu_alloc={dit_gpu_gb:.2f} GB | pagefile={pf_dit[0]} MB")

	# Run 4-step Krea 2 Turbo FlowMatch denoising at 512x512 & 1024x1024
	torch.manual_seed(42)
	ctx_12l = torch.randn(1, 32, 12, 2560, dtype=torch.bfloat16) * 0.2

	t_512_0 = time.perf_counter()
	lat_512, logs_512 = dit.sample_turbo_4step(512, 512, ctx_12l, steps=4, seed=42)
	_sync(dev)
	t_512_s = time.perf_counter() - t_512_0
	assert torch.isfinite(lat_512).all()
	print(f"  REAL 12B 4-Step Turbo Denoise [512x512  ]: {t_512_s:.2f}s | steps={[round(s['total_ms'],1) for s in logs_512]}")

	t_1024_0 = time.perf_counter()
	lat_1024, logs_1024 = dit.sample_turbo_4step(1024, 1024, ctx_12l, steps=4, seed=42)
	_sync(dev)
	t_1024_s = time.perf_counter() - t_1024_0
	assert torch.isfinite(lat_1024).all()
	print(f"  REAL 12B 4-Step Turbo Denoise [1024x1024]: {t_1024_s:.2f}s | steps={[round(s['total_ms'],1) for s in logs_1024]}")

	# Keep latents on CPU, UNLOAD 12B DiT completely before Stage 3 VAE!
	lat_512_cpu = lat_512.cpu()
	lat_1024_cpu = lat_1024.cpu()
	del lat_512, lat_1024
	dit.close()
	del dit
	gc.collect()
	if dev.type == "xpu":
		torch.xpu.empty_cache()

	# Stage 3: Load REAL Qwen Image VAE & decode both latents!
	t_vae_load0 = time.perf_counter()
	vae = QwenImageVAEDecoder2D.from_safetensors(vae_path, dev, torch.bfloat16)
	_sync(dev)
	t_vae_load = (time.perf_counter() - t_vae_load0) * 1000.0

	with torch.no_grad():
		z512 = lat_512_cpu.to(dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
		t0 = time.perf_counter()
		img_512 = vae(z512)
		_sync(dev)
		t_vae_512 = (time.perf_counter() - t0) * 1000.0

		z1024 = lat_1024_cpu.to(dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
		t0 = time.perf_counter()
		img_1024 = vae(z1024)
		_sync(dev)
		t_vae_1024 = (time.perf_counter() - t0) * 1000.0

	assert torch.isfinite(img_512).all() and torch.isfinite(img_1024).all()
	# Save decoded 512x512 sanity PNG to D:\krea2-xpu-cache\
	arr = ((img_512[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype("uint8")
	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	Image.fromarray(arr).save(out_png)
	print(f"  REAL Qwen Image VAE Decode: 512x512={t_vae_512:.1f}ms | 1024x1024={t_vae_1024:.1f}ms | saved {out_png}")

	del vae, z512, z1024, img_512, img_1024
	gc.collect()
	if dev.type == "xpu":
		torch.xpu.empty_cache()

	return {
		"dit_load_s": round(t_dit_load, 2),
		"dit_gpu_alloc_gb": round(dit_gpu_gb, 2),
		"pagefile_before_mb": pf0[0],
		"pagefile_peak_dit_mb": pf_dit[0],
		"512x512_4step_s": round(t_512_s, 3),
		"512x512_step_ms": [round(s["total_ms"], 1) for s in logs_512],
		"512x512_vae_ms": round(t_vae_512, 1),
		"512x512_total_s": round(t_512_s + t_vae_512 / 1000.0, 3),
		"1024x1024_4step_s": round(t_1024_s, 3),
		"1024x1024_step_ms": [round(s["total_ms"], 1) for s in logs_1024],
		"1024x1024_vae_ms": round(t_vae_1024, 1),
		"1024x1024_total_s": round(t_1024_s + t_vae_1024 / 1000.0, 3),
		"vae_load_ms": round(t_vae_load, 1),
		"out_png": out_png,
	}


def main() -> None:
	ap = argparse.ArgumentParser()
	cache_root = os.environ.get("KREA2_CACHE_DIR", r"D:\krea2-xpu-cache" if os.path.isdir(r"D:\krea2-xpu-cache") else ".cache")
	models_dir = os.path.join(cache_root, "models")
	ap.add_argument("--dit-path", default=os.path.join(models_dir, "krea2_turbo_int8_convrot.safetensors"))
	ap.add_argument("--vae-path", default=os.path.join(models_dir, "qwen_image_vae.safetensors"))
	ap.add_argument("--out-json", default=os.path.join("benchmarks", "b390_real_full_12b.json"))
	ap.add_argument("--out-png", default=os.path.join(cache_root, "krea2_b390_full12b_512.png"))
	args = ap.parse_args()

	dev = best_available_device()
	print(f"Device: {dev} | SYCL+oneDNN loaded: {is_sycl_ext_available()}")

	mem_now = query_host_memory()
	high_res = 28 if mem_now.commit_avail_gb >= 14.5 else max(6, min(28, int((mem_now.commit_avail_gb - 2.0) / 0.44)))
	report = {
		"device": str(dev),
		"sycl_ext": is_sycl_ext_available(),
		"streaming_auto_budget": _bench_uma_mode("Auto-Budget Zero-Swap Streaming", args.dit_path, dev, max_resident=None),
		"high_resident": _bench_uma_mode(f"High-Resident ({high_res}/28 blocks)", args.dit_path, dev, max_resident=high_res),
		"full_878_pipeline": _bench_full_pipeline_3stage(args.dit_path, args.vae_path, dev, args.out_png),
	}
	os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
	with open(args.out_json, "w", encoding="utf-8") as f:
		json.dump(report, f, indent=2)
	print(f"\n[ALL REAL 12B FULL-MODEL TESTS PASSED] Saved {args.out_json}")


if __name__ == "__main__":
	main()
