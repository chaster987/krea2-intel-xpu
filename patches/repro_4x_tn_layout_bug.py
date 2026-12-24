"""Minimal 30-line reproducer for the 4.12x `weight.T.contiguous()` INT8 regression in comfy-kitchen.

Run on any CUDA (T4/L4/RTX/A100) or Intel XPU (Arc B-series/A-series) GPU:
    python patches/repro_4x_tn_layout_bug.py
"""

from __future__ import annotations

import time
import torch


def _sync(dev: torch.device) -> None:
	if dev.type == "cuda":
		torch.cuda.synchronize(dev)
	elif dev.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.synchronize(dev)


def bench(fn, dev: torch.device, warmup: int = 5, iters: int = 30) -> tuple[float, torch.Tensor]:
	for _ in range(warmup):
		out = fn()
	_sync(dev)
	t0 = time.perf_counter()
	for _ in range(iters):
		out = fn()
	_sync(dev)
	return (time.perf_counter() - t0) * 1000.0 / iters, out


def main() -> None:
	if hasattr(torch, "xpu") and torch.xpu.is_available():
		dev = torch.device("xpu")
	elif torch.cuda.is_available():
		dev = torch.device("cuda")
	else:
		raise SystemExit("Requires CUDA or Intel XPU GPU")

	M, K, N = 1024, 6144, 16384  # Real Krea 2 12B MMDiT SwiGLU layer (56 layers)
	flops = 2.0 * M * K * N
	a = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
	w = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)

	t_nn_copy, out_nn = bench(lambda: torch._int_mm(a, w.t().contiguous()), dev)
	w_t_contig = w.t().contiguous()
	t_nn_cached, _ = bench(lambda: torch._int_mm(a, w_t_contig), dev)
	t_tn, out_tn = bench(lambda: torch._int_mm(a, w.t()), dev)

	assert torch.equal(out_nn, out_tn), "Outputs differ!"
	print(f"Device: {dev} | Shape: [{M}, {K}] @ [{K}, {N}]")
	print(f"  current comfy-kitchen (w.t().contiguous() per call): {t_nn_copy:6.3f} ms ({flops/(t_nn_copy*1e9):5.1f} TOPS)")
	print(f"  NN cached (w.t().contiguous() pre-allocated)       : {t_nn_cached:6.3f} ms ({flops/(t_nn_cached*1e9):5.1f} TOPS)")
	print(f"  FIXED zero-copy TN (w.t(), 0 extra VRAM)           : {t_tn:6.3f} ms ({flops/(t_tn*1e9):5.1f} TOPS)  [{t_nn_copy/t_tn:.2f}x faster!]")


if __name__ == "__main__":
	main()
