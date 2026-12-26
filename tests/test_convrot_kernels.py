"""Unit and numerical parity tests for Krea 2 W8A8 INT8 ConvRot Intel XPU / Triton v2 kernels."""

from __future__ import annotations

import gc
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from krea2_intel_xpu.comfy_bridge import patch_comfyui_xpu_int8
from krea2_intel_xpu.modules import (
	Krea2FusedMMDiTBlock,
	Krea2FusedQKVGateProj,
	Krea2FusedSwiGLUMLP,
	Krea2INT8ConvRotLinear,
)
from krea2_intel_xpu.sycl_ext import load_sycl_ext
from krea2_intel_xpu.reference import (
	build_regular_hadamard,
	fast_regular_hadamard_radix4,
	quantize_int8_convrot_weight_ref,
	w8a8_convrot_linear_ref,
)
from krea2_intel_xpu.roofline import HARDWARE_SPECS, krea2_step_roofline
from krea2_intel_xpu.runtime import probe_device
from krea2_intel_xpu.triton_kernels import (
	TRITON_AVAILABLE,
	ActivationConvRotCache,
	WeightTransposeCache,
	fused_convrot_rht_quant_int8,
	fused_rmsnorm_adaln_convrot_rht_quant_int8,
	fused_swiglu_convrot_rht_quant_int8,
	krea2_w8a8_convrot_linear,
	krea2_w8a8_fused_mlp_block,
	krea2_w8a8_rms_modulated_linear,
	krea2_w8a8_swiglu_down_linear,
)


@pytest.mark.parametrize("group_size", [4, 16, 64, 256])
def test_radix4_frht_matches_kronecker_matrix(group_size: int) -> None:
	torch.manual_seed(0)
	x = torch.randn(13, group_size * 3, dtype=torch.float32)
	h = build_regular_hadamard(group_size, dtype=torch.float32)
	ref = torch.matmul(x.reshape(13, 3, group_size), h).reshape_as(x)
	got = fast_regular_hadamard_radix4(x, group_size=group_size)
	torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_kronecker_16x16_identity_matches_h256() -> None:
	"""Verify v @ H_256 == flatten(H_16 @ V @ H_16)."""
	torch.manual_seed(1)
	v = torch.randn(7, 256, dtype=torch.float32)
	h256 = build_regular_hadamard(256, dtype=torch.float32)
	h16 = build_regular_hadamard(16, dtype=torch.float32)

	ref = v @ h256
	v_mat = v.reshape(7, 16, 16)
	got = torch.matmul(torch.matmul(h16, v_mat), h16).reshape(7, 256)
	torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
	"shape,n_out,group_size,convrot,per_channel,with_bias,with_residual",
	[
		((2, 16, 512), 256, 256, True, True, True, False),
		((1, 17, 768), 512, 256, True, False, False, True),
		((4, 8, 512), 256, 64, True, True, True, True),
		((3, 5, 256), 128, 256, False, True, True, False),
	],
)
def test_krea2_w8a8_convrot_linear_parity_cpu(
	shape: tuple[int, ...],
	n_out: int,
	group_size: int,
	convrot: bool,
	per_channel: bool,
	with_bias: bool,
	with_residual: bool,
) -> None:
	torch.manual_seed(42)
	k = shape[-1]
	x = torch.randn(*shape, dtype=torch.float32)
	w_fp = torch.randn(n_out, k, dtype=torch.float32) * 0.05
	if convrot:
		qw, w_scale = quantize_int8_convrot_weight_ref(w_fp, group_size=group_size)
	else:
		absmax = w_fp.abs().amax(dim=-1, keepdim=True)
		w_scale = (absmax / 127.0).clamp(min=1e-12).squeeze(-1)
		qw = torch.clamp(torch.round(w_fp / w_scale.unsqueeze(-1)), -127, 127).to(torch.int8)

	if not per_channel:
		w_scale = w_scale.mean().reshape(1)

	bias = torch.randn(n_out, dtype=torch.float32) * 0.1 if with_bias else None
	residual = torch.randn(*shape[:-1], n_out, dtype=torch.float32) if with_residual else None
	residual_scale = torch.randn(n_out, dtype=torch.float32) * 0.5 if with_residual else None

	ref = w8a8_convrot_linear_ref(
		x,
		qw,
		w_scale,
		bias,
		out_dtype=torch.float32,
		convrot=convrot,
		convrot_groupsize=group_size,
		residual=residual,
		residual_scale=residual_scale,
	)
	got = krea2_w8a8_convrot_linear(
		x,
		qw,
		w_scale,
		bias,
		out_dtype=torch.float32,
		convrot=convrot,
		convrot_groupsize=group_size,
		residual=residual,
		residual_scale=residual_scale,
		act_cache=None,
		use_triton=False,
	)
	torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_fused_swiglu_convrot_down_linear_cpu() -> None:
	torch.manual_seed(9)
	gate = torch.randn(2, 8, 1024, dtype=torch.float32)
	up = torch.randn(2, 8, 1024, dtype=torch.float32)
	w_fp = torch.randn(256, 1024, dtype=torch.float32) * 0.05
	qw, w_scale = quantize_int8_convrot_weight_ref(w_fp, group_size=256)

	ref_act = F.silu(gate) * up
	ref = w8a8_convrot_linear_ref(ref_act, qw, w_scale, out_dtype=torch.float32, convrot=True, convrot_groupsize=256)
	got = krea2_w8a8_swiglu_down_linear(gate, up, qw, w_scale, out_dtype=torch.float32, use_triton=False)
	torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_weight_transpose_cache_hit_and_invalidation() -> None:
	cache = WeightTransposeCache()
	w = torch.randint(-127, 127, (64, 128), dtype=torch.int8)
	t1 = cache.get_transposed(w)
	t2 = cache.get_transposed(w)
	assert t1 is t2
	assert t1.is_contiguous()
	torch.testing.assert_close(t1, w.t())

	w[0, 0] = 0 if w[0, 0].item() != 0 else 1
	t3 = cache.get_transposed(w)
	assert t3 is not t1
	torch.testing.assert_close(t3, w.t())


def test_activation_convrot_cache_shared_input_invalidation_and_gc() -> None:
	act_cache = ActivationConvRotCache()
	x = torch.randn(8, 256, dtype=torch.float32)
	w1, ws1 = quantize_int8_convrot_weight_ref(torch.randn(64, 256) * 0.05, group_size=256)
	w2, ws2 = quantize_int8_convrot_weight_ref(torch.randn(64, 256) * 0.05, group_size=256)

	# First call populates cache; second call with identical x (e.g. wq -> wk -> wv -> gate) hits!
	_ = krea2_w8a8_convrot_linear(x, w1, ws1, act_cache=act_cache, use_triton=False)
	assert act_cache.misses == 1 and act_cache.hits == 0
	_ = krea2_w8a8_convrot_linear(x, w2, ws2, act_cache=act_cache, use_triton=False)
	assert act_cache.misses == 1 and act_cache.hits == 1

	# In-place mutation bumps _version and misses
	x.add_(1.0)
	_ = krea2_w8a8_convrot_linear(x, w2, ws2, act_cache=act_cache, use_triton=False)
	assert act_cache.misses == 2 and act_cache.hits == 1

	# Dropping x triggers weakref.finalize eviction
	del x
	gc.collect()
	assert act_cache._entry is None


def test_comfy_bridge_patches_real_registry_contract(monkeypatch: pytest.MonkeyPatch) -> None:
	comfy_pkg = types.ModuleType("comfy")
	mm_mod = types.ModuleType("comfy.model_management")
	mm_mod.get_torch_device = lambda: types.SimpleNamespace(type="xpu")  # type: ignore[attr-defined]
	mm_mod.supports_int8_compute = lambda device=None: False  # type: ignore[attr-defined]

	ck_pkg = types.ModuleType("comfy_kitchen")
	ck_tensor_pkg = types.ModuleType("comfy_kitchen.tensor")
	ck_int8_mod = types.ModuleType("comfy_kitchen.tensor.int8")

	class _FakeLayout:
		@classmethod
		def supports_fast_matmul(cls) -> bool:
			return False

	ck_int8_mod.TensorWiseINT8Layout = _FakeLayout  # type: ignore[attr-defined]

	class _FakeRegistry:
		def __init__(self) -> None:
			self._priority = ["cuda", "triton", "eager"]
			self.backends: dict[str, tuple[object, dict]] = {}

		def register(self, name: str, module: object, capabilities: dict) -> None:
			self.backends[name] = (module, capabilities)

		def set_priority(self, prio: list[str]) -> None:
			self._priority = list(prio)

	fake_reg = _FakeRegistry()
	ck_reg_mod = types.ModuleType("comfy_kitchen.registry")
	ck_reg_mod.registry = fake_reg  # type: ignore[attr-defined]

	for name, mod in [
		("comfy", comfy_pkg),
		("comfy.model_management", mm_mod),
		("comfy_kitchen", ck_pkg),
		("comfy_kitchen.tensor", ck_tensor_pkg),
		("comfy_kitchen.tensor.int8", ck_int8_mod),
		("comfy_kitchen.registry", ck_reg_mod),
	]:
		monkeypatch.setitem(sys.modules, name, mod)

	status = patch_comfyui_xpu_int8()
	assert status == {"model_management": True, "int8_layout": True, "kitchen_registry": True}
	assert mm_mod.supports_int8_compute() is True
	assert "xpu_krea2" in fake_reg.backends
	assert fake_reg._priority[0] == "xpu_krea2"
	mod_obj, caps = fake_reg.backends["xpu_krea2"]
	assert hasattr(mod_obj, "int8_linear")
	assert set(caps.keys()) >= {"int8_linear", "quantize_and_rotate_rowwise", "quantize_int8_rowwise"}


def _detect_accel_device() -> str | None:
	if hasattr(torch, "xpu") and torch.xpu.is_available():
		return "xpu"
	if torch.cuda.is_available():
		return "cuda"
	return None


@pytest.mark.skipif(not TRITON_AVAILABLE or _detect_accel_device() is None, reason="Requires Triton + CUDA/XPU")
@pytest.mark.parametrize("group_size,k_dim", [(64, 1024), (256, 1024), (256, 6144)])
def test_triton_fused_convrot_on_accelerator(group_size: int, k_dim: int) -> None:
	dev = _detect_accel_device()
	assert dev is not None
	torch.manual_seed(7)
	x = torch.randn(32, k_dim, device=dev, dtype=torch.bfloat16)
	w_fp = torch.randn(512, k_dim, device=dev, dtype=torch.float32) * 0.05
	qw, w_scale = quantize_int8_convrot_weight_ref(w_fp, group_size=group_size)
	bias = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.1

	xq_ref, xs_ref = fused_convrot_rht_quant_int8(x, group_size=group_size, use_triton=False)
	xq_tri, xs_tri = fused_convrot_rht_quant_int8(x, group_size=group_size, use_triton=True)
	torch.testing.assert_close(xs_tri, xs_ref, rtol=1e-3, atol=1e-3)
	assert (xq_tri.to(torch.int16) - xq_ref.to(torch.int16)).abs().max().item() <= 1

	ref = w8a8_convrot_linear_ref(
		x, qw, w_scale, bias, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=group_size
	)
	got = krea2_w8a8_convrot_linear(
		x, qw, w_scale, bias, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=group_size, use_triton=True
	)
	cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
	assert cos > 0.999


def test_fused_mlp_block_parity_cpu() -> None:
	torch.manual_seed(13)
	x = torch.randn(2, 8, 512, dtype=torch.float32)
	wg, wsg = quantize_int8_convrot_weight_ref(torch.randn(1024, 512) * 0.05, group_size=256)
	wu, wsu = quantize_int8_convrot_weight_ref(torch.randn(1024, 512) * 0.05, group_size=256)
	wd, wsd = quantize_int8_convrot_weight_ref(torch.randn(512, 1024) * 0.05, group_size=256)

	g_ref = w8a8_convrot_linear_ref(x, wg, wsg, out_dtype=torch.float32, convrot=True, convrot_groupsize=256)
	u_ref = w8a8_convrot_linear_ref(x, wu, wsu, out_dtype=torch.float32, convrot=True, convrot_groupsize=256)
	d_ref = w8a8_convrot_linear_ref(F.silu(g_ref) * u_ref, wd, wsd, out_dtype=torch.float32, convrot=True, convrot_groupsize=256)

	w_gu = torch.cat([wg, wu], dim=0).contiguous()
	d_got = krea2_w8a8_fused_mlp_block(x, w_gu, wsg, wsu, wd, wsd, out_dtype=torch.float32, use_triton=False)
	torch.testing.assert_close(d_got, d_ref, rtol=1e-4, atol=1e-4)


def test_v4_rmsnorm_adaln_convrot_linear_cpu() -> None:
	torch.manual_seed(21)
	x = torch.randn(2, 8, 512, dtype=torch.float32)
	norm_w = torch.randn(512, dtype=torch.float32) * 0.5 + 1.0
	mod_scale = torch.randn(16, 512, dtype=torch.float32) * 0.2 + 1.0
	mod_shift = torch.randn(512, dtype=torch.float32) * 0.1
	qw, ws = quantize_int8_convrot_weight_ref(torch.randn(256, 512) * 0.05, group_size=256)

	x2 = x.reshape(16, 512)
	rms = torch.rsqrt(x2.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
	y_ref_in = (x2 * rms * norm_w.unsqueeze(0) * mod_scale + mod_shift.unsqueeze(0)).reshape(2, 8, 512)
	ref = w8a8_convrot_linear_ref(y_ref_in, qw, ws, out_dtype=torch.float32, convrot=True, convrot_groupsize=256)
	got = krea2_w8a8_rms_modulated_linear(
		x,
		qw,
		ws,
		norm_weight=norm_w,
		norm_eps=1e-6,
		modulation_scale=mod_scale,
		modulation_shift=mod_shift,
		out_dtype=torch.float32,
		use_triton=False,
	)
	torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_high_level_framework_modules_and_roofline_cpu() -> None:
	torch.manual_seed(23)
	lin = torch.nn.Linear(512, 256, bias=True)
	q_lin = Krea2INT8ConvRotLinear.from_float(lin, convrot=True, convrot_groupsize=256, out_dtype=torch.float32)
	x = torch.randn(2, 8, 512, dtype=torch.float32)
	y_fp = lin(x)
	y_q = q_lin(x)
	cos = F.cosine_similarity(y_q.flatten(), y_fp.flatten(), dim=0).item()
	assert cos > 0.995

	# Horizontally fused QKVGate module
	wq, wsq = quantize_int8_convrot_weight_ref(torch.randn(256, 512) * 0.05, group_size=256)
	wk, wsk = quantize_int8_convrot_weight_ref(torch.randn(128, 512) * 0.05, group_size=256)
	wv, wsv = quantize_int8_convrot_weight_ref(torch.randn(128, 512) * 0.05, group_size=256)
	wg, wsg = quantize_int8_convrot_weight_ref(torch.randn(256, 512) * 0.05, group_size=256)
	qkvg_mod = Krea2FusedQKVGateProj(wq, wsq, wk, wsk, wv, wsv, wg, wsg, out_dtype=torch.float32)
	q, k, v, g = qkvg_mod(x)
	assert q.shape == (2, 8, 256) and k.shape == (2, 8, 128) and v.shape == (2, 8, 128) and g.shape == (2, 8, 256)

	# Fused SwiGLU MLP module
	wmg, wsmg = quantize_int8_convrot_weight_ref(torch.randn(1024, 512) * 0.05, group_size=256)
	wmu, wsmu = quantize_int8_convrot_weight_ref(torch.randn(1024, 512) * 0.05, group_size=256)
	wmd, wsmd = quantize_int8_convrot_weight_ref(torch.randn(512, 1024) * 0.05, group_size=256)
	mlp_mod = Krea2FusedSwiGLUMLP(wmg, wsmg, wmu, wsmu, wmd, wsmd, out_dtype=torch.float32)
	assert mlp_mod(x).shape == (2, 8, 512)

	# Runtime prober & Roofline analyzer
	prof = probe_device("cpu")
	assert prof.device_type == "cpu" and "CPU" in prof.summary()
	rf = krea2_step_roofline(HARDWARE_SPECS["arc_b390_xe3"], m_tokens=1024)
	assert rf["weight_gb_int8"] > 10.0 and rf["int8_roofline_ms"] > 0.0


@pytest.mark.skipif(not TRITON_AVAILABLE or _detect_accel_device() is None, reason="Requires Triton + CUDA/XPU")
def test_triton_v4_rmsnorm_adaln_convrot_on_accelerator() -> None:
	dev = _detect_accel_device()
	assert dev is not None
	torch.manual_seed(29)
	x = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)
	norm_w = torch.randn(2048, device=dev, dtype=torch.bfloat16) * 0.3 + 1.0
	mod_scale = torch.randn(2048, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
	mod_shift = torch.randn(2048, device=dev, dtype=torch.bfloat16) * 0.1
	qw, ws = quantize_int8_convrot_weight_ref(torch.randn(512, 2048, device=dev) * 0.05, group_size=256)

	x_f = x.float()
	rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
	y_ref_in = (x_f * rms * norm_w.float() * mod_scale.float() + mod_shift.float()).to(torch.bfloat16)
	ref = w8a8_convrot_linear_ref(y_ref_in, qw, ws, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
	got = krea2_w8a8_rms_modulated_linear(
		x,
		qw,
		ws,
		norm_weight=norm_w,
		norm_eps=1e-6,
		modulation_scale=mod_scale,
		modulation_shift=mod_shift,
		out_dtype=torch.bfloat16,
		use_triton=True,
	)
	cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
	assert cos > 0.999


@pytest.mark.skipif(not TRITON_AVAILABLE or _detect_accel_device() is None, reason="Requires Triton + CUDA/XPU")
def test_triton_fused_mlp_block_on_accelerator() -> None:
	dev = _detect_accel_device()
	assert dev is not None
	torch.manual_seed(15)
	x = torch.randn(32, 1024, device=dev, dtype=torch.bfloat16)
	wg, wsg = quantize_int8_convrot_weight_ref(torch.randn(2048, 1024, device=dev) * 0.05, group_size=256)
	wu, wsu = quantize_int8_convrot_weight_ref(torch.randn(2048, 1024, device=dev) * 0.05, group_size=256)
	wd, wsd = quantize_int8_convrot_weight_ref(torch.randn(1024, 2048, device=dev) * 0.05, group_size=256)

	g_ref = w8a8_convrot_linear_ref(x, wg, wsg, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
	u_ref = w8a8_convrot_linear_ref(x, wu, wsu, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
	d_ref = w8a8_convrot_linear_ref(
		(F.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16),
		wd,
		wsd,
		out_dtype=torch.bfloat16,
		convrot=True,
		convrot_groupsize=256,
	)

	w_gu = torch.cat([wg, wu], dim=0).contiguous()
	d_got = krea2_w8a8_fused_mlp_block(x, w_gu, wsg, wsu, wd, wsd, out_dtype=torch.bfloat16, use_triton=True)
	cos = F.cosine_similarity(d_got.float().flatten(), d_ref.float().flatten(), dim=0).item()
	assert cos > 0.999


@pytest.mark.skipif(not TRITON_AVAILABLE or _detect_accel_device() is None, reason="Requires Triton + CUDA/XPU")
def test_triton_fused_swiglu_down_on_accelerator() -> None:
	dev = _detect_accel_device()
	assert dev is not None
	torch.manual_seed(11)
	gate = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)
	up = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)
	w_fp = torch.randn(512, 2048, device=dev, dtype=torch.float32) * 0.05
	qw, w_scale = quantize_int8_convrot_weight_ref(w_fp, group_size=256)

	ref_act = F.silu(gate.float()) * up.float()
	ref = w8a8_convrot_linear_ref(
		ref_act.to(torch.bfloat16), qw, w_scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
	)
	got = krea2_w8a8_swiglu_down_linear(gate, up, qw, w_scale, out_dtype=torch.bfloat16, use_triton=True)
	cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
	assert cos > 0.999


def test_krea2_fused_mmdit_block_parity_cpu() -> None:
	torch.manual_seed(31)
	bsz, seq, dim, h_dim = 1, 8, 512, 1024
	x = torch.randn(bsz, seq, dim, dtype=torch.float32)
	nw = torch.randn(dim, dtype=torch.float32) * 0.2 + 1.0
	ms = torch.randn(dim, dtype=torch.float32) * 0.2 + 1.0
	msh = torch.randn(dim, dtype=torch.float32) * 0.1

	wq, wsq = quantize_int8_convrot_weight_ref(torch.randn(dim, dim) * 0.03, group_size=256)
	wk, wsk = quantize_int8_convrot_weight_ref(torch.randn(dim // 4, dim) * 0.03, group_size=256)
	wv, wsv = quantize_int8_convrot_weight_ref(torch.randn(dim // 4, dim) * 0.03, group_size=256)
	wga, wsga = quantize_int8_convrot_weight_ref(torch.randn(dim, dim) * 0.03, group_size=256)
	wo, wso = quantize_int8_convrot_weight_ref(torch.randn(dim, dim) * 0.03, group_size=256)
	wmg, wsmg = quantize_int8_convrot_weight_ref(torch.randn(h_dim, dim) * 0.03, group_size=256)
	wmu, wsmu = quantize_int8_convrot_weight_ref(torch.randn(h_dim, dim) * 0.03, group_size=256)
	wmd, wsmd = quantize_int8_convrot_weight_ref(torch.randn(dim, h_dim) * 0.03, group_size=256)

	block = Krea2FusedMMDiTBlock(
		Krea2FusedQKVGateProj(wq, wsq, wk, wsk, wv, wsv, wga, wsga, out_dtype=torch.float32),
		Krea2INT8ConvRotLinear(wo, wso, out_dtype=torch.float32),
		Krea2FusedSwiGLUMLP(wmg, wsmg, wmu, wsmu, wmd, wsmd, out_dtype=torch.float32),
		num_heads=8,
		num_kv_heads=2,
		head_dim=64,
	)
	got = block(x, attn_norm_w=nw, attn_mod_scale=ms, attn_mod_shift=msh, mlp_norm_w=nw, mlp_mod_scale=ms)

	# Reference path
	xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw * ms + msh
	q_r = w8a8_convrot_linear_ref(xn, wq, wsq, out_dtype=torch.float32).view(bsz, seq, 8, 64).transpose(1, 2)
	k_r = w8a8_convrot_linear_ref(xn, wk, wsk, out_dtype=torch.float32).view(bsz, seq, 2, 64).transpose(1, 2)
	v_r = w8a8_convrot_linear_ref(xn, wv, wsv, out_dtype=torch.float32).view(bsz, seq, 2, 64).transpose(1, 2)
	g_r = w8a8_convrot_linear_ref(xn, wga, wsga, out_dtype=torch.float32)
	ao = F.scaled_dot_product_attention(q_r, k_r, v_r, enable_gqa=True).transpose(1, 2).reshape(bsz, seq, dim)
	h_r = w8a8_convrot_linear_ref(ao * torch.sigmoid(g_r), wo, wso, out_dtype=torch.float32, residual=x)
	mn = h_r * torch.rsqrt(h_r.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw * ms
	mg = w8a8_convrot_linear_ref(mn, wmg, wsmg, out_dtype=torch.float32)
	mu = w8a8_convrot_linear_ref(mn, wmu, wsmu, out_dtype=torch.float32)
	ref = w8a8_convrot_linear_ref(F.silu(mg) * mu, wmd, wsmd, out_dtype=torch.float32, residual=h_r)
	torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(_detect_accel_device() != "xpu" or load_sycl_ext() is None, reason="Requires Intel XPU + SYCL ext")
def test_hybrid_v5_sycl_ext_and_mmdit_block_on_xpu() -> None:
	dev = torch.device("xpu")
	ext = load_sycl_ext()
	assert ext is not None
	torch.manual_seed(37)

	# 1. Verify 1-pass SLM SYCL kernels at BOTH K=6144 (FP32 SLM) and K=16384 (BF16-RNE SLM + strided view)
	x6 = torch.randn(32, 6144, device=dev, dtype=torch.bfloat16)
	xq_s, xs_s = ext.rht256_quant(x6)
	xq_r, xs_r = fused_convrot_rht_quant_int8(x6, group_size=256, use_triton=False)
	torch.testing.assert_close(xs_s, xs_r, rtol=1e-3, atol=1e-3)
	assert (xq_s.to(torch.int16) - xq_r.to(torch.int16)).abs().max().item() <= 1

	gu16 = torch.randn(16, 32768, device=dev, dtype=torch.bfloat16)
	sq_s, ss_s = ext.swiglu_rht256_quant(gu16[:, :16384], gu16[:, 16384:])
	sq_r, ss_r = fused_swiglu_convrot_rht_quant_int8(gu16[:, :16384], gu16[:, 16384:], group_size=256, use_triton=False)
	torch.testing.assert_close(ss_s, ss_r, rtol=2e-2, atol=1e-2)
	assert (sq_s.to(torch.int16) - sq_r.to(torch.int16)).abs().max().item() <= 2

	if hasattr(ext, "sigmoid_gate_rht256_quant"):
		g6 = torch.randn(32, 6144, device=dev, dtype=torch.bfloat16)
		gq_s, gs_s = ext.sigmoid_gate_rht256_quant(g6, x6)
		gq_r, gs_r = fused_convrot_rht_quant_int8(
			(x6.float() * torch.sigmoid(g6.float())).to(torch.bfloat16), group_size=256, use_triton=False
		)
		torch.testing.assert_close(gs_s, gs_r, rtol=2e-3, atol=2e-3)
		assert (gq_s.to(torch.int16) - gq_r.to(torch.int16)).abs().max().item() <= 1

	# 2. Verify full Krea2FusedMMDiTBlock end-to-end on real Arc XPU with Hybrid v5!
	bsz, seq, dim, h_dim = 1, 32, 1024, 2048
	xb = torch.randn(bsz, seq, dim, device=dev, dtype=torch.bfloat16)
	nw = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
	ms = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
	msh = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.1
	wq, wsq = quantize_int8_convrot_weight_ref(torch.randn(dim, dim, device=dev) * 0.03, group_size=256)
	wk, wsk = quantize_int8_convrot_weight_ref(torch.randn(dim // 4, dim, device=dev) * 0.03, group_size=256)
	wv, wsv = quantize_int8_convrot_weight_ref(torch.randn(dim // 4, dim, device=dev) * 0.03, group_size=256)
	wga, wsga = quantize_int8_convrot_weight_ref(torch.randn(dim, dim, device=dev) * 0.03, group_size=256)
	wo, wso = quantize_int8_convrot_weight_ref(torch.randn(dim, dim, device=dev) * 0.03, group_size=256)
	wmg, wsmg = quantize_int8_convrot_weight_ref(torch.randn(h_dim, dim, device=dev) * 0.03, group_size=256)
	wmu, wsmu = quantize_int8_convrot_weight_ref(torch.randn(h_dim, dim, device=dev) * 0.03, group_size=256)
	wmd, wsmd = quantize_int8_convrot_weight_ref(torch.randn(dim, h_dim, device=dev) * 0.03, group_size=256)

	block = Krea2FusedMMDiTBlock(
		Krea2FusedQKVGateProj(wq, wsq, wk, wsk, wv, wsv, wga, wsga, out_dtype=torch.bfloat16),
		Krea2INT8ConvRotLinear(wo, wso, out_dtype=torch.bfloat16),
		Krea2FusedSwiGLUMLP(wmg, wsmg, wmu, wsmu, wmd, wsmd, out_dtype=torch.bfloat16),
		num_heads=8,
		num_kv_heads=2,
		head_dim=128,
	)
	got = block(xb, attn_norm_w=nw, attn_mod_scale=ms, attn_mod_shift=msh, mlp_norm_w=nw, mlp_mod_scale=ms)
	assert torch.isfinite(got).all()

	xf = xb.float()
	xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw.float() * ms.float() + msh.float()).to(torch.bfloat16)
	q_r = w8a8_convrot_linear_ref(xn, wq, wsq, out_dtype=torch.bfloat16).view(bsz, seq, 8, 128).transpose(1, 2)
	k_r = w8a8_convrot_linear_ref(xn, wk, wsk, out_dtype=torch.bfloat16).view(bsz, seq, 2, 128).transpose(1, 2)
	v_r = w8a8_convrot_linear_ref(xn, wv, wsv, out_dtype=torch.bfloat16).view(bsz, seq, 2, 128).transpose(1, 2)
	g_r = w8a8_convrot_linear_ref(xn, wga, wsga, out_dtype=torch.bfloat16)
	ao = F.scaled_dot_product_attention(q_r, k_r, v_r, enable_gqa=True).transpose(1, 2).reshape(bsz, seq, dim)
	h_r = w8a8_convrot_linear_ref((ao.float() * torch.sigmoid(g_r.float())).to(torch.bfloat16), wo, wso, out_dtype=torch.bfloat16, residual=xb)
	hf = h_r.float()
	mn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw.float() * ms.float()).to(torch.bfloat16)
	mg = w8a8_convrot_linear_ref(mn, wmg, wsmg, out_dtype=torch.bfloat16)
	mu = w8a8_convrot_linear_ref(mn, wmu, wsmu, out_dtype=torch.bfloat16)
	ref = w8a8_convrot_linear_ref((F.silu(mg.float()) * mu.float()).to(torch.bfloat16), wmd, wsmd, out_dtype=torch.bfloat16, residual=h_r)
	cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
	assert cos > 0.998, f"Hybrid v5 MMDiTBlock parity cos={cos}"

	# 3. Verify negative pregate/postgate scale-folding + in-place NN w_down + DoubleSharedModulation + QK-Norm!
	mod_lin = torch.randn(6 * dim, device=dev, dtype=torch.bfloat16) * 0.5  # includes negative gates!
	tvec = torch.randn(1, 1, 6 * dim, device=dev, dtype=torch.bfloat16) * 0.5
	prenw = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
	postnw = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
	qnw = torch.randn(128, device=dev, dtype=torch.float32) * 0.2 + 1.0
	knw = torch.randn(128, device=dev, dtype=torch.float32) * 0.2 + 1.0

	w_cat = torch.cat([wq, wk, wv, wga], dim=0).contiguous()
	ws_cat = torch.cat([wsq, wsk, wsv, wsga], dim=0).contiguous()
	w_gu = torch.cat([wmg, wmu], dim=0).contiguous()
	ws_gu = torch.cat([wsmg, wsmu], dim=0).contiguous()
	w_down_nn = wmd.t().contiguous()

	blk_real = Krea2FusedMMDiTBlock(
		Krea2FusedQKVGateProj.from_packed(w_cat, ws_cat, (dim, dim // 4, dim // 4, dim), out_dtype=torch.bfloat16),
		Krea2INT8ConvRotLinear(wo, wso, out_dtype=torch.bfloat16),
		Krea2FusedSwiGLUMLP.from_packed(w_gu, ws_gu, w_down_nn, wsmd, w_down_is_nn=True, out_dtype=torch.bfloat16),
		num_heads=8,
		num_kv_heads=2,
		head_dim=128,
		norm_eps=1e-5,
		mod_lin=mod_lin,
		prenorm_w=prenw,
		postnorm_w=postnw,
		qnorm_w=qnw,
		knorm_w=knw,
	)
	got2 = blk_real(xb, tvec=tvec)
	assert torch.isfinite(got2).all()

	# Exact ComfyUI SingleStreamBlock reference with negative pregate/postgate + QK-Norm
	prescale, preshift, pregate, postscale, postshift, postgate = (tvec + mod_lin).chunk(6, dim=-1)
	xn2 = (F.rms_norm(xb.float(), (dim,), weight=prenw.float(), eps=1e-5) * (1.0 + prescale.float()) + preshift.float()).to(torch.bfloat16)
	q2 = F.rms_norm(w8a8_convrot_linear_ref(xn2, wq, wsq, out_dtype=torch.bfloat16).view(bsz, seq, 8, 128).transpose(1, 2).float(), (128,), weight=qnw, eps=1e-5).to(torch.bfloat16)
	k2 = F.rms_norm(w8a8_convrot_linear_ref(xn2, wk, wsk, out_dtype=torch.bfloat16).view(bsz, seq, 2, 128).transpose(1, 2).float(), (128,), weight=knw, eps=1e-5).to(torch.bfloat16)
	v2 = w8a8_convrot_linear_ref(xn2, wv, wsv, out_dtype=torch.bfloat16).view(bsz, seq, 2, 128).transpose(1, 2)
	g2 = w8a8_convrot_linear_ref(xn2, wga, wsga, out_dtype=torch.bfloat16)
	ao2 = F.scaled_dot_product_attention(q2, k2, v2, enable_gqa=True).transpose(1, 2).reshape(bsz, seq, dim)
	h2 = (xb.float() + pregate.float() * w8a8_convrot_linear_ref((ao2.float() * torch.sigmoid(g2.float())).to(torch.bfloat16), wo, wso, out_dtype=torch.bfloat16).float()).to(torch.bfloat16)
	mn2 = (F.rms_norm(h2.float(), (dim,), weight=postnw.float(), eps=1e-5) * (1.0 + postscale.float()) + postshift.float()).to(torch.bfloat16)
	mg2 = w8a8_convrot_linear_ref(mn2, wmg, wsmg, out_dtype=torch.bfloat16)
	mu2 = w8a8_convrot_linear_ref(mn2, wmu, wsmu, out_dtype=torch.bfloat16)
	ref2 = (h2.float() + postgate.float() * w8a8_convrot_linear_ref((F.silu(mg2.float()) * mu2.float()).to(torch.bfloat16), wmd, wsmd, out_dtype=torch.bfloat16).float()).to(torch.bfloat16)
	cos2 = F.cosine_similarity(got2.float().flatten(), ref2.float().flatten(), dim=0).item()
	assert cos2 > 0.998, f"Hybrid v5 negative-gate + in-place NN parity cos={cos2}"

	# 4. Verify fused SYCL Strided QK-Norm + 3-Axis RoPE + Transpose matches PyTorch exact math!
	if hasattr(ext, "head_rmsnorm_transpose_bf16"):
		from krea2_intel_xpu.krea2_model import krea2_embed_nd
		from krea2_intel_xpu.modules import _apply_krea2_rope

		ids = torch.zeros(1, 32, 3, device=dev, dtype=torch.float32)
		ids[0, :, 1] = torch.arange(32, device=dev) // 8
		ids[0, :, 2] = torch.arange(32, device=dev) % 8
		freqs = krea2_embed_nd(ids, headdim=128, theta=1000)
		qkv_buf = torch.randn(1, 32, 15360, device=dev, dtype=torch.bfloat16)
		q_strided = qkv_buf[:, :, :6144].view(1, 32, 48, 128)
		k_strided = qkv_buf[:, :, 6144:7680].view(1, 32, 12, 128)

		q_sy = ext.head_rmsnorm_transpose_bf16(q_strided, qnw, 1e-5, freqs)
		k_sy = ext.head_rmsnorm_transpose_bf16(k_strided, knw, 1e-5, freqs)
		q_ref_n = F.rms_norm(q_strided.float(), (128,), weight=qnw, eps=1e-5).to(torch.bfloat16).transpose(1, 2)
		k_ref_n = F.rms_norm(k_strided.float(), (128,), weight=knw, eps=1e-5).to(torch.bfloat16).transpose(1, 2)
		q_ref_r, k_ref_r = _apply_krea2_rope(q_ref_n, k_ref_n, freqs)
		assert F.cosine_similarity(q_sy.float().flatten(), q_ref_r.float().flatten(), dim=0).item() > 0.9999
		assert F.cosine_similarity(k_sy.float().flatten(), k_ref_r.float().flatten(), dim=0).item() > 0.9999


@pytest.mark.parametrize("lazy", [False, True])
def test_fast_pinned_reader_and_uma_engine_streaming(tmp_path, lazy, monkeypatch) -> None:
	"""Verify FastPinnedSafetensorsReader & Krea2UMAEngine async double-buffer streaming on a tiny 4-block safetensors."""
	from safetensors.torch import save_file
	from krea2_intel_xpu.loader import FastPinnedSafetensorsReader, Krea2UMAEngine

	dev = _detect_accel_device() or "cpu"
	dim, kv_dim, h_dim = 256, 256, 512
	tensors: dict[str, torch.Tensor] = {}
	torch.manual_seed(55)
	for b in range(4):
		p = f"blocks.{b}"
		for name, shape in [
			("attn.wq", (dim, dim)),
			("attn.wk", (kv_dim, dim)),
			("attn.wv", (kv_dim, dim)),
			("attn.gate", (dim, dim)),
			("attn.wo", (dim, dim)),
			("mlp.gate", (h_dim, dim)),
			("mlp.up", (h_dim, dim)),
			("mlp.down", (dim, h_dim)),
		]:
			qw, ws = quantize_int8_convrot_weight_ref(torch.randn(*shape) * 0.03, group_size=256)
			tensors[f"{p}.{name}.weight"] = qw
			tensors[f"{p}.{name}.weight_scale"] = ws.reshape(-1, 1)
		tensors[f"{p}.mod.lin"] = torch.randn(6 * dim, dtype=torch.bfloat16) * 0.1
		tensors[f"{p}.prenorm.scale"] = torch.zeros(dim, dtype=torch.float32)
		tensors[f"{p}.postnorm.scale"] = torch.zeros(dim, dtype=torch.float32)
		tensors[f"{p}.attn.qknorm.qnorm.scale"] = torch.zeros(128, dtype=torch.float32)
		tensors[f"{p}.attn.qknorm.knorm.scale"] = torch.zeros(128, dtype=torch.float32)

	sf_file = str(tmp_path / "mini_2blk.safetensors")
	save_file(tensors, sf_file)

	with FastPinnedSafetensorsReader(sf_file, use_pin_memory=(dev != "cpu")) as rdr:
		assert rdr.shape_of("blocks.0.mlp.down.weight") == [dim, h_dim]

	eng = Krea2UMAEngine(sf_file, dev, num_blocks=4, max_resident_blocks=2, lazy=lazy, out_dtype=torch.bfloat16)
	# Override heads for mini dim=256 (2 heads x 128)
	for blk in eng.resident_blocks + ([eng._stream_slot] if eng._stream_slot is not None else []):
		blk.num_heads = 2
		blk.num_kv_heads = 2
	x = torch.randn(1, 8, dim, device=dev, dtype=torch.bfloat16)
	tvec = torch.zeros(1, 1, 6 * dim, device=dev, dtype=torch.bfloat16)
	out, st = eng.run_all_blocks(x, tvec)
	assert out.shape == (1, 8, dim) and torch.isfinite(out).all()
	assert st["resident_blocks"] == 2 and st["streamed_blocks"] == 2
	assert not eng._pending
	from krea2_intel_xpu import loader
	for available, expected in [(1,1), (12,4 if lazy else 3), (1,1)]:
		monkeypatch.setattr(loader, "query_host_memory", lambda: loader.HostMemorySnapshot(32, available, available, 50))
		assert eng.rebalance(3,3) == expected
		for blk in eng.resident_blocks:
			blk.num_heads = blk.num_kv_heads = 2
		again, _ = eng.run_all_blocks(x, tvec)
		torch.testing.assert_close(again, out, rtol=0, atol=0)
		assert not eng._pending

	eng.close()


def test_inference_mode_tensor_cache_no_runtime_error() -> None:
	"""Regression test for Issue #2: torch.inference_mode() tensors must not raise on _version access."""
	dev = _detect_accel_device() or "cpu"
	act_cache = ActivationConvRotCache()
	w_cache = WeightTransposeCache()
	with torch.inference_mode():
		x = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
		w1, ws1 = quantize_int8_convrot_weight_ref(torch.randn(128, 256, device=dev) * 0.05, group_size=256)
		w2, ws2 = quantize_int8_convrot_weight_ref(torch.randn(128, 256, device=dev) * 0.05, group_size=256)
		_ = w_cache.get_transposed(w1)
		out1 = krea2_w8a8_convrot_linear(x, w1, ws1, act_cache=act_cache, use_triton=False)
		out2 = krea2_w8a8_convrot_linear(x, w2, ws2, act_cache=act_cache, use_triton=False)
	assert out1.shape == (8, 128) and out2.shape == (8, 128)
	assert act_cache.misses == 1 and act_cache.hits == 1


def test_root_init_spec_from_file_location_without_sys_path(monkeypatch) -> None:
	"""Regression test for Issue #1: ComfyUI spec_from_file_location loading without repo root on sys.path."""
	import importlib.util
	import os
	import sys

	repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	init_py = os.path.join(repo_root, "__init__.py")
	filtered_path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.abspath(repo_root)]
	monkeypatch.setattr(sys, "path", filtered_path)
	spec = importlib.util.spec_from_file_location("comfy_custom_node_krea2_test", init_py)
	assert spec is not None and spec.loader is not None
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	assert repo_root in sys.path
	assert hasattr(mod, "NODE_CLASS_MAPPINGS")


def test_comfy_bridge_env_controls_scope_and_probe_no_duplicate_patch(monkeypatch) -> None:
	"""Verify low-coupling controls: KREA2_XPU_ENABLE, KREA2_XPU_SCOPE, KREA2_XPU_BACKEND, and probe-before-patch."""
	import sys
	import types

	from krea2_intel_xpu.comfy_bridge import (
		_check_int8_linear_supported,
		_check_rms_modulated_supported,
		get_xpu_bridge_config,
		patch_comfyui_xpu_int8,
	)
	from krea2_intel_xpu.sycl_ext import is_sycl_ext_available, load_sycl_ext

	# 1. KREA2_XPU_BACKEND=triton forces load_sycl_ext() -> None cleanly; sycl_only declines when ext absent
	monkeypatch.setenv("KREA2_XPU_BACKEND", "triton")
	assert load_sycl_ext() is None
	assert not is_sycl_ext_available()
	monkeypatch.setenv("KREA2_XPU_BACKEND", "sycl_only")
	monkeypatch.setattr("krea2_intel_xpu.comfy_bridge.is_sycl_ext_available", lambda: False)
	assert not _check_int8_linear_supported({"x": torch.randn(4, 256), "weight": torch.zeros(256, 256, dtype=torch.int8)})[0]
	monkeypatch.delenv("KREA2_XPU_BACKEND", raising=False)

	# 2. KREA2_XPU_ENABLE=0 disables everything cleanly
	monkeypatch.setenv("KREA2_XPU_ENABLE", "0")
	assert get_xpu_bridge_config()["enabled"] is False
	st = patch_comfyui_xpu_int8()
	assert st == {"model_management": False, "int8_layout": False, "kitchen_registry": False}
	ok, _, _ = _check_int8_linear_supported({"x": torch.randn(4, 256), "weight": torch.zeros(256, 256, dtype=torch.int8)})
	assert not ok
	monkeypatch.setenv("KREA2_XPU_ENABLE", "1")

	# 3. KREA2_XPU_SCOPE=all vs krea2 + unsupported input_act/extra kwargs rejection
	x_small = torch.randn(4, 512, dtype=torch.bfloat16)
	w_small = torch.zeros(512, 512, dtype=torch.int8)
	x_krea = torch.randn(4, 6144, dtype=torch.bfloat16)
	w_krea = torch.zeros(1536, 6144, dtype=torch.int8)

	monkeypatch.setenv("KREA2_XPU_SCOPE", "all")
	assert _check_int8_linear_supported({"x": x_small, "weight": w_small, "convrot": False})[0]
	assert _check_int8_linear_supported({"x": torch.randn(4, 1024, dtype=torch.bfloat16), "weight": w_small, "input_act": "situ"})[0]
	assert not _check_int8_linear_supported({"x": x_small, "weight": w_small, "input_act": "relu2_unknown"})[0]
	assert not _check_int8_linear_supported({"x": x_small, "weight": w_small, "weight_tiled": True})[0]
	assert not _check_int8_linear_supported({"x": x_small, "weight": w_small, "convrot": True, "convrot_groupsize": 128})[0]
	assert not _check_rms_modulated_supported(
		{"x": x_small, "weight": w_small, "modulation_scale": torch.zeros(2, 512)}
	)[0]

	monkeypatch.setenv("KREA2_XPU_SCOPE", "krea2")
	assert not _check_int8_linear_supported({"x": x_small, "weight": w_small, "convrot": True})[0]
	assert not _check_int8_linear_supported({"x": x_krea, "weight": w_krea, "convrot": False})[0]
	assert _check_int8_linear_supported({"x": x_krea, "weight": w_krea, "convrot": True, "convrot_groupsize": 256})[0]
	monkeypatch.delenv("KREA2_XPU_SCOPE", raising=False)

	# 4. Probe-before-patch: if comfy.model_management already returns True on XPU, do NOT monkeypatch it
	fake_comfy = types.ModuleType("comfy")
	fake_mm = types.ModuleType("comfy.model_management")
	orig_fn = lambda device=None: True
	fake_mm.supports_int8_compute = orig_fn
	fake_comfy.model_management = fake_mm
	monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
	monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
	monkeypatch.setenv("KREA2_XPU_PATCH_COMFY_CORE", "auto")
	st_probe = patch_comfyui_xpu_int8()
	if _detect_accel_device() == "xpu":
		assert st_probe["model_management"] is False
		assert fake_mm.supports_int8_compute is orig_fn


def test_comfy_bridge_fused_swiglu_rms_norm_and_rms_modulated_parity() -> None:
	"""Verify comfy_bridge int8_linear (swiglu, rms_norm, scalar scale, residual) and int8_linear_rms_modulated (+1 contract)."""
	from krea2_intel_xpu.comfy_bridge import _build_kitchen_backend_module

	dev = _detect_accel_device() or "cpu"
	mod = _build_kitchen_backend_module()
	torch.manual_seed(77)

	# 1. int8_linear with input_act="swiglu" + convrot=True + residual/residual_scale
	m, k, n = 16, 256, 128
	gu = torch.randn(1, m, 2 * k, device=dev, dtype=torch.bfloat16) * 0.4
	w_fp = torch.randn(n, k, device=dev, dtype=torch.float32) * 0.05
	qw, ws = quantize_int8_convrot_weight_ref(w_fp, group_size=256)
	res = torch.randn(1, m, n, device=dev, dtype=torch.bfloat16) * 0.2
	res_scale = torch.randn(n, device=dev, dtype=torch.float32) * 0.3

	out_swiglu = mod.int8_linear(
		gu, qw, ws, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256,
		input_act="swiglu", residual=res, residual_scale=res_scale,
	)
	g, u = gu.chunk(2, dim=-1)
	act_ref = torch.nn.functional.silu(g.float()) * u.float()
	ref_swiglu = res.float() + res_scale.view(1, 1, -1) * w8a8_convrot_linear_ref(
		act_ref, qw, ws, convrot_groupsize=256, out_dtype=torch.float32
	)
	cos_swiglu = torch.nn.functional.cosine_similarity(out_swiglu.float().flatten(), ref_swiglu.flatten(), dim=0).item()
	assert cos_swiglu > 0.999, f"swiglu parity too low: {cos_swiglu}"

	# 2. int8_linear with input_act="rms_norm" + scalar weight_scale
	x = torch.randn(1, m, k, device=dev, dtype=torch.bfloat16) * 0.5
	nw = (1.0 + torch.randn(k, device=dev, dtype=torch.bfloat16) * 0.1)
	w_scale_scalar = torch.tensor(0.002, device=dev, dtype=torch.float32)
	out_rms = mod.int8_linear(
		x, qw, w_scale_scalar, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256,
		input_act="rms_norm", input_act_weight=nw, input_act_eps=1e-6,
	)
	x_norm = torch.nn.functional.rms_norm(x.float(), (k,), weight=nw.float(), eps=1e-6)
	ref_rms = w8a8_convrot_linear_ref(x_norm, qw, w_scale_scalar, convrot_groupsize=256, out_dtype=torch.float32)
	cos_rms = torch.nn.functional.cosine_similarity(out_rms.float().flatten(), ref_rms.flatten(), dim=0).item()
	assert cos_rms > 0.999, f"rms_norm parity too low: {cos_rms}"

	# 3. int8_linear_rms_modulated matches comfy_kitchen contract: rms_norm(x, nw, eps) * (1.0 + mod_scale)
	mod_scale = torch.randn(k, device=dev, dtype=torch.bfloat16) * 0.25
	out_mod = mod.int8_linear_rms_modulated(
		x, nw, 1e-6, mod_scale, qw, ws, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
	)
	x_mod_ref = x_norm * (1.0 + mod_scale.float().view(1, 1, -1))
	ref_mod = w8a8_convrot_linear_ref(x_mod_ref, qw, ws, convrot_groupsize=256, out_dtype=torch.float32)
	cos_mod = torch.nn.functional.cosine_similarity(out_mod.float().flatten(), ref_mod.flatten(), dim=0).item()
	assert cos_mod > 0.999, f"int8_linear_rms_modulated (+1.0) parity too low: {cos_mod}"


def test_sage_attention_cpu_fallback_and_env_toggle(monkeypatch) -> None:
	"""Verify KREA2_XPU_SAGE_ATTN env toggle, CPU SDPA fallback, and Block-0 QK-Norm outlier guard."""
	from krea2_intel_xpu.sage_attn_xpu import is_sage_attn_enabled, sage_attention_xpu

	monkeypatch.setenv("KREA2_XPU_SAGE_ATTN", "0")
	assert not is_sage_attn_enabled()
	monkeypatch.delenv("KREA2_XPU_SAGE_ATTN", raising=False)

	torch.manual_seed(91)
	q = torch.randn(1, 8, 64, 128, dtype=torch.bfloat16)
	k = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
	v = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
	ref = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
	got = sage_attention_xpu(q, k, v, enable_gqa=True)
	torch.testing.assert_close(got, ref)

	# Verify Block-0 QK-Norm outlier guard (>12.0 disables Sage on that block only)
	wq, wsq = quantize_int8_convrot_weight_ref(torch.randn(256, 256) * 0.03, group_size=256)
	blk_safe = Krea2FusedMMDiTBlock(
		Krea2FusedQKVGateProj(wq, wsq, wq, wsq, wq, wsq, wq, wsq),
		Krea2INT8ConvRotLinear(wq, wsq),
		Krea2FusedSwiGLUMLP(wq, wsq, wq, wsq, wq, wsq),
		num_heads=2, num_kv_heads=2, head_dim=128,
		qnorm_w=torch.ones(128) * 1.8, knorm_w=torch.ones(128) * 1.8,
	)
	blk_outlier = Krea2FusedMMDiTBlock(
		Krea2FusedQKVGateProj(wq, wsq, wq, wsq, wq, wsq, wq, wsq),
		Krea2INT8ConvRotLinear(wq, wsq),
		Krea2FusedSwiGLUMLP(wq, wsq, wq, wsq, wq, wsq),
		num_heads=2, num_kv_heads=2, head_dim=128,
		qnorm_w=torch.ones(128) * 52.84, knorm_w=torch.ones(128) * 52.84,
	)
	assert blk_safe._sage_safe is True
	assert blk_outlier._sage_safe is False


@pytest.mark.skipif(_detect_accel_device() != "xpu" or load_sycl_ext() is None, reason="Requires Intel XPU + SYCL ext")
def test_v7_sycl_kernels_and_sage_attention_on_xpu() -> None:
	"""Verify v6/v7 SYCL kernels (transpose_2d_i8, bmd->bhm bf16/fp16, sigmoid_gate_bhm,
	head_rmsnorm_rope_quant_perblock_i8, quant_perblock_bhm_i8) and Triton-XPU SageAttention parity."""
	from krea2_intel_xpu.krea2_model import krea2_embed_nd
	from krea2_intel_xpu.modules import _apply_krea2_rope
	from krea2_intel_xpu.sage_attn_xpu import is_sage_attn_enabled, sage_attention_prequant_xpu, sage_attention_xpu

	dev = torch.device("xpu")
	ext = load_sycl_ext()
	assert ext is not None
	torch.manual_seed(101)

	# 1. 64x64 SLM & odd-shape 2D INT8 transpose (both allocating & in-place dst)
	for shape in [(512, 1024), (137, 259)]:
		a = torch.randint(-127, 127, shape, device=dev, dtype=torch.int8)
		ref_t = a.t().contiguous()
		assert torch.equal(ext.transpose_2d_i8(a), ref_t)
		dst = torch.empty_like(ref_t)
		ext.transpose_2d_i8(a, dst)
		assert torch.equal(dst, ref_t)

	# 2. Vectorized strided [B,M,H,128] -> [B,H,M,128] BF16 & FP16 transposes
	buf = torch.randn(1, 64, 15360, device=dev, dtype=torch.bfloat16) * 0.5
	v4 = buf[:, :, 7680:9216].view(1, 64, 12, 128)
	assert torch.equal(ext.transpose_bmd_to_bhm_bf16(v4), v4.transpose(1, 2).contiguous())
	assert torch.equal(ext.transpose_bmd_bf16_to_bhm_fp16(v4), v4.transpose(1, 2).half().contiguous())

	# 3. Zero-copy 4D [B,H,M,128] Attention Gate + RHT256 & non-gated rht256_bhm_quant match 2D reference bit-exact
	attn_bhm = torch.randn(1, 16, 48, 128, device=dev, dtype=torch.bfloat16) * 0.5
	gate_bmd = buf[:, :48, :2048]
	xq_bhm, xs_bhm = ext.sigmoid_gate_bhm_rht256_quant(gate_bmd, attn_bhm)
	xq_2d, xs_2d = ext.sigmoid_gate_rht256_quant(gate_bmd.reshape(48, 2048), attn_bhm.transpose(1, 2).reshape(48, 2048))
	torch.testing.assert_close(xs_bhm, xs_2d, rtol=1e-5, atol=1e-5)
	assert (xq_bhm.to(torch.int16) - xq_2d.to(torch.int16)).abs().max().item() == 0
	xq_nb, xs_nb = ext.rht256_bhm_quant(attn_bhm)
	xq_nb2, xs_nb2 = ext.rht256_quant(attn_bhm.transpose(1, 2).reshape(48, 2048).contiguous())
	torch.testing.assert_close(xs_nb, xs_nb2, rtol=1e-5, atol=1e-5)
	assert (xq_nb.to(torch.int16) - xq_nb2.to(torch.int16)).abs().max().item() == 0

	# 4. Fused SYCL QK-Norm + 3-Axis RoPE + Exact FP32 K-Mean Smooth + Per-Block INT8 Quant + SageAttention!
	M = 537  # deliberate non-multiple of 32 & 64 to exercise tail path!
	qkv = torch.randn(1, M, 15360, device=dev, dtype=torch.bfloat16) * 0.4
	q4 = qkv[:, :, :6144].view(1, M, 48, 128)
	k4 = qkv[:, :, 6144:7680].view(1, M, 12, 128)
	v4_m = qkv[:, :, 7680:9216].view(1, M, 12, 128)
	qnw = torch.ones(128, device=dev, dtype=torch.float32) * 1.3
	knw = torch.ones(128, device=dev, dtype=torch.float32) * 1.1
	ids = torch.zeros(1, M, 3, device=dev, dtype=torch.float32)
	ids[0, :, 1] = torch.arange(M, device=dev) // 32
	ids[0, :, 2] = torch.arange(M, device=dev) % 32
	freqs = krea2_embed_nd(ids, headdim=128, theta=1000)

	q_i8, q_s = ext.head_rmsnorm_rope_quant_perblock_i8(q4, qnw, 1e-5, 64, False, freqs)
	k_i8, k_s = ext.head_rmsnorm_rope_quant_perblock_i8(k4, knw, 1e-5, 32, True, freqs)
	v_fp16 = ext.transpose_bmd_bf16_to_bhm_fp16(v4_m)

	qf = F.rms_norm(q4.float(), (128,), weight=qnw, eps=1e-5).transpose(1, 2)
	kf = F.rms_norm(k4.float(), (128,), weight=knw, eps=1e-5).transpose(1, 2)
	qf, kf = _apply_krea2_rope(qf, kf, freqs)
	ref_sdpa = F.scaled_dot_product_attention(qf.bfloat16(), kf.bfloat16(), v4_m.transpose(1, 2).contiguous(), enable_gqa=True)

	# Also verify standalone quant_perblock_bhm_i8
	qb_i8, qb_s = ext.quant_perblock_bhm_i8(qf.bfloat16().contiguous(), 64, False)
	assert qb_i8.shape == q_i8.shape and qb_s.shape == q_s.shape
	assert (qb_i8.to(torch.int16) - q_i8.to(torch.int16)).abs().max().item() <= 2

	if is_sage_attn_enabled():
		out_preq = sage_attention_prequant_xpu(q_i8, k_i8, v_fp16, q_s, k_s, out_dtype=torch.bfloat16)
		cos_preq = F.cosine_similarity(out_preq.float().flatten(), ref_sdpa.float().flatten(), dim=0).item()
		assert cos_preq > 0.999, f"Fused SYCL + SageAttention GQA parity cos={cos_preq}"

		# Batched MHA (B=2, M=512, H=8, Hkv=8) via drop-in sage_attention_xpu
		qm = torch.randn(2, 8, 512, 128, device=dev, dtype=torch.bfloat16) * 0.4
		km = torch.randn(2, 8, 512, 128, device=dev, dtype=torch.bfloat16) * 0.4
		vm = torch.randn(2, 8, 512, 128, device=dev, dtype=torch.bfloat16) * 0.4
		ref_mha = F.scaled_dot_product_attention(qm, km, vm)
		got_mha = sage_attention_xpu(qm, km, vm, smooth_k=True)
		cos_mha = F.cosine_similarity(got_mha.float().flatten(), ref_mha.float().flatten(), dim=0).item()
		assert cos_mha > 0.999, f"Batched MHA sage_attention_xpu parity cos={cos_mha}"

	# 5. Bit-exact SYCL NHWC BF16 VAE RMSNorm + SiLU LUT (C in {96, 192, 384})
	if hasattr(ext, "vae_rmsnorm_silu_nhwc_bf16"):
		from krea2_intel_xpu.vae_fast import _RMSNorm2d

		with torch.no_grad():
			for c in (96, 192, 384):
				xv = torch.randn((1, 17, 23, c), device=dev, dtype=torch.bfloat16).permute(0, 3, 1, 2)
				xv[:, :, 0, 0] = 0.0
				xv[:, :, 1, 1] *= 1e-16
				xv[:, :, 1, 2] *= 1e4
				norm_mod = _RMSNorm2d(c).to(device=dev, dtype=torch.bfloat16)
				norm_mod.gamma.copy_(torch.randn_like(norm_mod.gamma))
				ref_plain = F.normalize(xv.float(), dim=1).to(torch.bfloat16) * (norm_mod.scale * norm_mod.gamma)
				ref_silu = F.silu(ref_plain)
				assert torch.equal(norm_mod(xv, apply_silu=False), ref_plain), f"VAE RMSNorm mismatch C={c}"
				assert torch.equal(norm_mod(xv, apply_silu=True), ref_silu), f"VAE RMSNorm+SiLU mismatch C={c}"

	# 6. MOSS-Image SiTU + RHT256 (including +-1e4 extremes!) + ComfyUI input_act="situ" + Half-Split RoPE!
	if hasattr(ext, "situ_rht256_quant") and hasattr(ext, "head_rmsnorm_halfrope_quant_perblock_i8"):
		from krea2_intel_xpu.comfy_bridge import _build_kitchen_backend_module

		hg = torch.randn(16, 16384, device=dev, dtype=torch.bfloat16) * 2.0
		hg[0, 0] = 1e4
		hg[0, 8192] = -1e4
		hg[1, 8192] = 1e4
		sq_i8, sq_s = ext.situ_rht256_quant(hg[:, :8192], hg[:, 8192:])
		h_f, g_f = hg[:, :8192].float(), hg[:, 8192:].float()
		ref_act = (25.0 * torch.tanh(h_f / 25.0)) * (4.0 * torch.tanh(g_f / 4.0) * torch.sigmoid(g_f))
		ref_i8, ref_s = fused_convrot_rht_quant_int8(ref_act, group_size=256, use_triton=False)
		assert torch.isfinite(sq_s).all()
		torch.testing.assert_close(sq_s, ref_s, rtol=2e-3, atol=2e-3)
		assert (sq_i8.to(torch.int16) - ref_i8.to(torch.int16)).abs().max().item() <= 1

		# ComfyUI input_act="situ" end-to-end parity
		mod = _build_kitchen_backend_module()
		w_fp = torch.randn(256, 512, device=dev, dtype=torch.float32) * 0.05
		qw_s, ws_s = quantize_int8_convrot_weight_ref(w_fp, group_size=256)
		hg_s = torch.randn(1, 16, 1024, device=dev, dtype=torch.bfloat16) * 1.5
		got_situ = mod.int8_linear(hg_s, qw_s, ws_s, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256, input_act="situ")
		hs_f, gs_f = hg_s.float().chunk(2, dim=-1)
		ref_situ = w8a8_convrot_linear_ref(
			(25.0 * torch.tanh(hs_f / 25.0)) * (4.0 * torch.tanh(gs_f / 4.0) * torch.sigmoid(gs_f)),
			qw_s, ws_s, convrot_groupsize=256, out_dtype=torch.float32,
		)
		assert F.cosine_similarity(got_situ.float().flatten(), ref_situ.flatten(), dim=0).item() > 0.999

		# MOSS-Image Half-Split RoPE (both BF16 and fused Per-Block INT8 + K-Smooth -> SageAttention!)
		M_m = 537
		qkv_m = torch.randn(1, M_m, 9216, device=dev, dtype=torch.bfloat16) * 0.4
		qm4 = qkv_m[:, :, :3072].view(1, M_m, 24, 128)
		km4 = qkv_m[:, :, 3072:6144].view(1, M_m, 24, 128)
		vm4 = qkv_m[:, :, 6144:9216].view(1, M_m, 24, 128)
		rope_m = torch.randn(1, M_m, 128, device=dev, dtype=torch.float32)
		sin_m, cos_m = torch.sin(rope_m[..., :64]), torch.cos(rope_m[..., :64])
		rope_cat = torch.cat([sin_m, cos_m], dim=-1).contiguous()
		qw_n = torch.ones(128, device=dev, dtype=torch.float32) * 1.2
		kw_n = torch.ones(128, device=dev, dtype=torch.float32) * 1.1

		q_bf_sy = ext.head_rmsnorm_halfrope_transpose_bf16(qm4, qw_n, 1e-6, rope_cat)
		q_rn = F.rms_norm(qm4.float(), (128,), weight=qw_n, eps=1e-6)
		qa, qb = q_rn.chunk(2, dim=-1)
		q_rot_ref = torch.cat([qa * cos_m.unsqueeze(-2) - qb * sin_m.unsqueeze(-2),
		                       qb * cos_m.unsqueeze(-2) + qa * sin_m.unsqueeze(-2)], dim=-1).transpose(1, 2)
		assert F.cosine_similarity(q_bf_sy.float().flatten(), q_rot_ref.flatten(), dim=0).item() > 0.9999

		if is_sage_attn_enabled():
			qi_m, qs_m = ext.head_rmsnorm_halfrope_quant_perblock_i8(qm4, qw_n, 1e-6, 64, False, rope_cat)
			ki_m, ks_m = ext.head_rmsnorm_halfrope_quant_perblock_i8(km4, kw_n, 1e-6, 32, True, rope_cat)
			vf_m = ext.transpose_bmd_bf16_to_bhm_fp16(vm4)
			out_m = sage_attention_prequant_xpu(qi_m, ki_m, vf_m, qs_m, ks_m, out_dtype=torch.bfloat16)
			k_rn = F.rms_norm(km4.float(), (128,), weight=kw_n, eps=1e-6)
			ka, kb = k_rn.chunk(2, dim=-1)
			k_rot_ref = torch.cat([ka * cos_m.unsqueeze(-2) - kb * sin_m.unsqueeze(-2),
			                       kb * cos_m.unsqueeze(-2) + ka * sin_m.unsqueeze(-2)], dim=-1).transpose(1, 2)
			ref_m = F.scaled_dot_product_attention(q_rot_ref.bfloat16(), k_rot_ref.bfloat16(), vm4.transpose(1, 2).contiguous())
			assert F.cosine_similarity(out_m.float().flatten(), ref_m.float().flatten(), dim=0).item() > 0.999
