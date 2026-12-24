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
		os.environ.get("DNNLROOT", ""),
		r"C:\Program Files (x86)\Intel\oneAPI\dnnl\latest",
	]
	for root in candidates:
		if not root:
			continue
		bin_dir = os.path.join(root, "bin")
		if os.path.isdir(bin_dir):
			try:
				_DLL_HANDLES.append(os.add_dll_directory(bin_dir))
			except OSError:
				pass


def load_sycl_ext() -> Any | None:
	"""Load `_krea2_xpu_sycl` if built and on an Intel XPU machine; returns None otherwise."""
	global _EXT, _TRIED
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
		logger.debug("Native SYCL+oneDNN extension unavailable (%s); using Triton-XPU backend.", exc)
		_EXT = None
	return _EXT


def is_sycl_ext_available() -> bool:
	return load_sycl_ext() is not None
