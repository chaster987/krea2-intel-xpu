"""Turnkey 3-Stage Real Text-to-Image Generator for Krea 2 12B Turbo on Intel Arc B390 (32 GB UMA).

Strict 3-stage zero-co-residency lifecycle (never triggers swap storms):
  Stage 1: Qwen3-VL-4B INT8 ConvRot (streaming, <0.5 GB VRAM) -> encode prompt -> unload completely.
  Stage 2: Krea 2 12B INT8 ConvRot DiT (Hybrid v5 SYCL+oneDNN + Krea2UMAEngine) -> 4-step denoise -> unload.
  Stage 3: Qwen Image VAE (exact T=1 2D channels_last BF16, 0.36-1.28 GB VRAM) -> decode -> save PNG!

Usage:
  python scripts/generate_krea2_b390.py --prompt "A cinematic photo of a cyberpunk cat in neon Tokyo rain" --width 512 --height 512
"""

from __future__ import annotations

import argparse
import gc
import os
import time

from PIL import Image
import torch

from krea2_intel_xpu import (
	Krea2SingleStreamDiT,
	QwenImageVAEDecoder2D,
	best_available_device,
	is_sycl_ext_available,
	query_host_memory,
)
from krea2_intel_xpu.text_encoder import encode_krea2_prompt


def _sync(dev: torch.device) -> None:
	if dev.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.synchronize(dev)


def main() -> None:
	ap = argparse.ArgumentParser(description="Generate a real Krea 2 image on Intel Arc B390 (Hybrid v5).")
	ap.add_argument("--prompt", required=True, help="Text prompt (English or Chinese)")
	ap.add_argument("--width", type=int, default=512)
	ap.add_argument("--height", type=int, default=512)
	ap.add_argument("--steps", type=int, default=4)
	ap.add_argument("--count", type=int, default=1, help="Reuse models for consecutive seeds, decode after sampling")
	ap.add_argument("--seed", type=int, default=42)
	ap.add_argument("--shift", type=float, default=1.15)
	ap.add_argument("--max-resident", type=int, default=None, help="Override resident DiT blocks (default: auto safe)")
	cache_root = os.environ.get("KREA2_CACHE_DIR", r"D:\krea2-xpu-cache" if os.path.isdir(r"D:\krea2-xpu-cache") else ".cache")
	models_dir = os.path.join(cache_root, "models")
	ap.add_argument("--out", default=os.path.join(cache_root, "krea2_generated.png"))
	ap.add_argument("--te-path", default=os.path.join(models_dir, "qwen3vl_4b_int8_convrot.safetensors"))
	ap.add_argument("--tok-path", default=os.path.join(models_dir, "qwen3vl_tokenizer", "tokenizer.json"))
	ap.add_argument("--dit-path", default=os.path.join(models_dir, "krea2_turbo_int8_convrot.safetensors"))
	ap.add_argument("--vae-path", default=os.path.join(models_dir, "qwen_image_vae.safetensors"))
	args = ap.parse_args()

	if args.count < 1:
		ap.error("--count must be positive")
	dev = best_available_device()
	print(f"[krea2-gen] Device: {dev} | SYCL+oneDNN={is_sycl_ext_available()} | {query_host_memory().summary()}")
	print(f"[krea2-gen] Prompt: {args.prompt!r} ({args.width}x{args.height}, {args.steps} steps, seed={args.seed})")

	# Stage 1: Qwen3-VL-4B INT8 ConvRot Text Encoder
	print("\n[Stage 1/3] Encoding prompt with Qwen3-VL-4B INT8 ConvRot (streaming <0.5 GB VRAM)...")
	ctx_12l, te_stats = encode_krea2_prompt(args.prompt, args.te_path, args.tok_path, dev)
	print(f"  Done in {te_stats['encode_s']:.2f}s | cond_tokens={te_stats['cond_tokens']} (stripped {te_stats['stripped_prefix_tokens']} prefix tokens)")

	# Stage 2: Krea 2 12B INT8 ConvRot DiT (Hybrid v5)
	print("\n[Stage 2/3] Loading Krea 2 12B DiT (Hybrid v5 SYCL+oneDNN + Krea2UMAEngine)...")
	t_dit0 = time.perf_counter()
	dit = Krea2SingleStreamDiT(args.dit_path, dev, max_resident_blocks=args.max_resident, dtype=torch.bfloat16)
	_sync(dev)
	t_dit_load = time.perf_counter() - t_dit0
	print(
		f"  Loaded in {t_dit_load:.2f}s | resident={dit.uma_engine.resident_count}/28, "
		f"streamed={28 - dit.uma_engine.resident_count}/28 | {query_host_memory().summary()}"
	)

	latents = []
	for seed in range(args.seed, args.seed + args.count):
		print(f"Sampling seed={seed}")
		t_den0 = time.perf_counter()
		latent, step_logs = dit.sample_turbo_4step(
			args.height, args.width, ctx_12l, steps=args.steps, shift=args.shift, seed=seed
		)
		_sync(dev)
		t_den = time.perf_counter() - t_den0
		print(f"  Denoised {args.steps} steps in {t_den:.2f}s | per-step ms={[round(s['total_ms'], 1) for s in step_logs]}")
		latents.append((seed, latent.cpu(), t_den))
	del latent, ctx_12l
	dit.close()
	del dit
	gc.collect()
	if dev.type == "xpu":
		torch.xpu.empty_cache()

	# Stage 3: Real Qwen Image VAE Decode
	print("\n[Stage 3/3] Decoding latent with real Qwen Image VAE (T=1 2D channels_last BF16)...")
	t_vae0 = time.perf_counter()
	vae = QwenImageVAEDecoder2D.from_safetensors(args.vae_path, dev, torch.bfloat16)
	for seed, latent_cpu, t_den in latents:
		root, ext = os.path.splitext(args.out)
		path = args.out if seed == args.seed else f"{root}_seed{seed}{ext}"
		z = latent_cpu.to(dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
		with torch.no_grad():
			img = vae(z)
		_sync(dev)
		t_vae = time.perf_counter() - t_vae0
		assert torch.isfinite(img).all(), "Non-finite pixel output from VAE!"

		arr = ((img[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype("uint8")
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		Image.fromarray(arr).save(path)
		print(f"  Decoded in {t_vae*1000:.1f} ms -> SAVED: {path}")
		print(
			f"\n[SUMMARY] TE={te_stats['encode_s']:.2f}s | DiT_load={t_dit_load:.2f}s | "
			f"DiT_{args.steps}step={t_den:.2f}s | VAE={t_vae:.2f}s"
		)
		t_vae0 = time.perf_counter()


if __name__ == "__main__":
	main()
