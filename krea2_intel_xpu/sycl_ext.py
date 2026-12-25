"""Optional loader for the native SYCL 2020 + Intel oneDNN v3.11.2 (`_krea2_xpu_sycl`) PyTorch XPU extension.

Handles Windows DLL directory resolution cleanly: adds ONLY Intel oneDNN's `bin` folder
(`os.add_dll_directory`) without putting oneAPI 2026.1's `compiler/bin` on PATH, so PyTorch XPU
keeps using its own bundled `sycl9.dll` cleanly with zero runtime conflicts!
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger("krea2_intel_xpu.sycl_ext")

_EXT: Any = None
_TRIED = False
_DLL_HANDLES: list[Any] = []


def _register_onednn_dll_dirs() -> None:
	if os.name != "nt" or not hasattr(os, "add_dll_directory"):
		return
	candidates = [
		os.environ.get("KREA2_XPU_ONEDNN_DIR", ""),
		os.environ.get("DNNLROOT", ""),
		r"C:\Program Files (x86)\Intel\oneAPI\dnnl\latest",
	]
	for root in candidates:
		if not root:
			continue
		for d in (os.path.join(root, "bin"), root):
			if os.path.isdir(d):
				try:
					_DLL_HANDLES.append(os.add_dll_directory(d))
				except OSError:
					pass
				break


def reset_sycl_ext_cache() -> None:
	"""Reset cached extension state (useful when changing KREA2_XPU_BACKEND dynamically or in tests)."""
	global _EXT, _TRIED
	_EXT = None
	_TRIED = False


def load_sycl_ext() -> Any | None:
	"""Load `_krea2_xpu_sycl` if built and on an Intel XPU machine; returns None otherwise.

	Honors `KREA2_XPU_BACKEND`:
	- `auto` (default): use native SYCL+oneDNN extension if available, else Triton-XPU fallback.
	- `triton` / `0` / `none`: skip loading `.pyd` and force Triton-XPU / PyTorch XPU fallback.
	- `sycl`: prefer native SYCL+oneDNN (logs a warning if unavailable, falls back to Triton-XPU).
	- `sycl_only`: require native SYCL+oneDNN; if unavailable, `comfy_bridge` declines dispatch so
	  ComfyUI never silently regresses to Triton-XPU over another backend (e.g. OmniXPU).
	"""
	global _EXT, _TRIED
	backend_pref = os.environ.get("KREA2_XPU_BACKEND", "auto").strip().lower()
	if backend_pref in ("triton", "0", "false", "none", "off"):
		return None
	if _TRIED:
		return _EXT
	_TRIED = True
	if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
		return None
	_register_onednn_dll_dirs()
	try:
		from krea2_intel_xpu import _krea2_xpu_sycl  # type: ignore[attr-defined]

		_EXT = _krea2_xpu_sycl
		logger.info("[krea2-intel-xpu] Loaded native SYCL 2020 + Intel oneDNN XPU extension!")
	except Exception as exc:
		if backend_pref in ("sycl", "sycl_only"):
			logger.warning(
				"[krea2-intel-xpu] KREA2_XPU_BACKEND=%s requested, but `_krea2_xpu_sycl` failed to load (%s).",
				backend_pref,
				exc,
			)
		else:
			logger.debug("Native SYCL+oneDNN extension unavailable (%s); using Triton-XPU backend.", exc)
		_EXT = None
	return _EXT


def is_sycl_ext_available() -> bool:
	return load_sycl_ext() is not None
