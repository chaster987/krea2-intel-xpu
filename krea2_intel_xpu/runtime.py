"""Runtime auto-probing & backend telemetry for krea2-intel-xpu (Intel Arc XPU, NVIDIA CUDA, CPU).

Automatically probes on first use per device:
- Whether `torch._int_mm(A, W.t())` (zero-copy TN layout) succeeds AND beats `W.t().contiguous()` (NN).
- Whether `triton` is available and functional on the target accelerator.
- Whether an optional native SYCL/oneDNN C++ extension (`_krea2_xpu_sycl`) is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from krea2_intel_xpu.sycl_ext import is_sycl_ext_available, load_sycl_ext
from krea2_intel_xpu.triton_kernels import TRITON_AVAILABLE


@dataclass(frozen=True)
class DeviceProfile:
	device_str: str
	device_type: str
	device_name: str
	triton_available: bool
	has_int_mm: bool
	prefer_tn_layout: bool
	tn_ms: float | None = None
	nn_ms: float | None = None
	sycl_ext_available: bool = False

	def summary(self) -> str:
		layout = "TN (zero-copy w.t())" if self.prefer_tn_layout else "NN (cached w.t().contiguous())"
		ratio = f" [{self.nn_ms / self.tn_ms:.2f}x faster]" if (self.tn_ms and self.nn_ms and self.tn_ms > 0) else ""
		return (
			f"[{self.device_str}] {self.device_name} | triton={self.triton_available} | "
			f"_int_mm={self.has_int_mm} | layout={layout}{ratio} | sycl_ext={self.sycl_ext_available}"
		)


_PROFILES: dict[str, DeviceProfile] = {}
_SHAPE_TN_CACHE: dict[tuple[str, int, int], bool] = {}


def _sync(device: torch.device) -> None:
	if device.type == "cuda":
		torch.cuda.synchronize(device)
	elif device.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.synchronize(device)


def _device_name(device: torch.device) -> str:
	if device.type == "cuda" and torch.cuda.is_available():
		return torch.cuda.get_device_name(device)
	if device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
		return torch.xpu.get_device_name(device)
	return "CPU"


def _has_sycl_extension() -> bool:
	return is_sycl_ext_available()


def probe_device(device: str | torch.device, *, force: bool = False) -> DeviceProfile:
	"""Probe accelerator capabilities and optimal INT8 GEMM layout (TN vs NN) once per device."""
	dev = torch.device(device)
	key = str(dev)
	if not force and key in _PROFILES:
		return _PROFILES[key]

	has_int_mm = hasattr(torch, "_int_mm") and dev.type in ("cuda", "xpu")
	prefer_tn = True
	tn_ms: float | None = None
	nn_ms: float | None = None

	if has_int_mm:
		try:
			a = torch.randint(-64, 64, (256, 1024), device=dev, dtype=torch.int8)
			w = torch.randint(-64, 64, (1024, 1024), device=dev, dtype=torch.int8)
			w_tn = w.t()
			w_nn = w.t().contiguous()

			# Warmup + time TN
			for _ in range(3):
				_ = torch._int_mm(a, w_tn)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(10):
				_ = torch._int_mm(a, w_tn)
			_sync(dev)
			tn_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

			# Warmup + time NN
			for _ in range(3):
				_ = torch._int_mm(a, w_nn)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(10):
				_ = torch._int_mm(a, w_nn)
			_sync(dev)
			nn_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

			# Prefer TN whenever within 10% (saves 13.5 GB extra RAM even if equal!)
			prefer_tn = tn_ms <= nn_ms * 1.10
		except Exception:
			prefer_tn = False

	profile = DeviceProfile(
		device_str=key,
		device_type=dev.type,
		device_name=_device_name(dev),
		triton_available=TRITON_AVAILABLE and dev.type in ("cuda", "xpu"),
		has_int_mm=has_int_mm,
		prefer_tn_layout=prefer_tn,
		tn_ms=tn_ms,
		nn_ms=nn_ms,
		sycl_ext_available=_has_sycl_extension(),
	)
	_PROFILES[key] = profile
	return profile


def prefer_tn_for_shape(device: str | torch.device, k: int, n: int) -> bool:
	"""Shape-aware TN vs NN layout selector verified on real Intel Arc B390 & NVIDIA CUDA.

	Real-hardware finding:
	- On NVIDIA CUDA: zero-copy TN (`qweight.t()`) beats NN by ~4.12x on all shapes.
	- On Intel Arc B390 (Xe3): zero-copy TN wins on wide-N/square shapes (`mlp_gate_up` 98.8 TOPS),
	  while deep-K shapes (`K > N`, e.g., `mlp_down [6144, 16384]`) run 1.28x-1.34x faster in NN!
	Probes once per `(device, K, N)` tuple and caches the result.
	"""
	dev = torch.device(device)
	if dev.type == "cpu":
		return True
	if dev.type == "cuda":
		return probe_device(dev).prefer_tn_layout

	key = (str(dev), k, n)
	if key in _SHAPE_TN_CACHE:
		return _SHAPE_TN_CACHE[key]

	# B390: avoid probing a different token count on first use. The NN trial
	# excludes per-layer transpose cost; use original contiguous [N,K] storage.
	if dev.type == "xpu" and k == 6144 and n in (6144,15360,32768) and "B390" in torch.xpu.get_device_name(dev):
		_SHAPE_TN_CACHE[key] = True
		return True

	if not hasattr(torch, "_int_mm"):
		_SHAPE_TN_CACHE[key] = True
		return True

	try:
		m_probe = 1024
		a = torch.randint(-64, 64, (m_probe, k), device=dev, dtype=torch.int8)
		w = torch.randint(-64, 64, (n, k), device=dev, dtype=torch.int8)
		w_tn = w.t()
		w_nn = w.t().contiguous()
		ext = load_sycl_ext() if dev.type == "xpu" else None

		if ext is not None:
			xs = torch.full((m_probe,), 0.01, device=dev, dtype=torch.float32)
			ws = torch.full((n,), 0.01, device=dev, dtype=torch.float32)
			for _ in range(3):
				_ = ext.onednn_w8a8_gemm(a, w, xs, ws, None, None, True, True)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(8):
				_ = ext.onednn_w8a8_gemm(a, w, xs, ws, None, None, True, True)
			_sync(dev)
			tn_ms = (time.perf_counter() - t0) / 8.0

			for _ in range(3):
				_ = ext.onednn_w8a8_gemm(a, w_nn, xs, ws, None, None, False, True)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(8):
				_ = ext.onednn_w8a8_gemm(a, w_nn, xs, ws, None, None, False, True)
			_sync(dev)
			nn_ms = (time.perf_counter() - t0) / 8.0
			use_tn = tn_ms <= nn_ms * 1.08
		else:
			for _ in range(3):
				_ = torch._int_mm(a, w_tn)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(8):
				_ = torch._int_mm(a, w_tn)
			_sync(dev)
			tn_ms = (time.perf_counter() - t0) / 8.0

			for _ in range(3):
				_ = torch._int_mm(a, w_nn)
			_sync(dev)
			t0 = time.perf_counter()
			for _ in range(8):
				_ = torch._int_mm(a, w_nn)
			_sync(dev)
			nn_ms = (time.perf_counter() - t0) / 8.0

			# Prefer zero-copy TN unless NN is meaningfully (>12%) faster (e.g. deep-K mlp_down on B390)
			use_tn = tn_ms <= nn_ms * 1.12
	except Exception:
		use_tn = True

	_SHAPE_TN_CACHE[key] = use_tn
	return use_tn


def best_available_device() -> torch.device:
	if hasattr(torch, "xpu") and torch.xpu.is_available():
		return torch.device("xpu")
	if torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")
