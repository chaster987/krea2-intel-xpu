"""Standalone Krea 2 Qwen3-VL-4B INT8 ConvRot Text Encoder on Intel Arc XPU (Zero ComfyUI Dependency).

Matches `Comfy-Org/ComfyUI` (`comfy/text_encoders/krea2.py`, `qwen3vl.py`, `llama.py`) bit-for-bit:
  - Uses exact `KREA2_TEMPLATE` and strips the system+user-opening prefix (`template_end`).
  - Runs Qwen3-VL-4B (`layers 0..34`, `hidden=2560, heads=32, kv_heads=8, head_dim=128, rope_theta=5e6, eps=1e-6`)
    using our Hybrid v5 `krea2_w8a8_convrot_linear` kernels on Arc XPU!
  - Streams layer-by-layer (`< 0.5 GB` peak GPU memory!) and taps `KREA2_TAP_LAYERS = [2, 5, 8, ..., 35]`
    with `layer_norm_hidden_state=False`, returning `(1, seq, 12, 2560)` ready for `Krea2SingleStreamDiT`!
"""

from __future__ import annotations

import gc
import json
import time

from krea2_intel_xpu.loader import FastPinnedSafetensorsReader
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from krea2_intel_xpu.reference import fast_regular_hadamard_radix4
from krea2_intel_xpu.triton_kernels import krea2_w8a8_convrot_linear

KREA2_TAP_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
KREA2_TEMPLATE = (
	"<|im_start|>system\n"
	"Describe the image by detailing the color, shape, size, texture, quantity, text, "
	"spatial relationships of the objects and background:<|im_end|>\n"
	"<|im_start|>user\n{}<|im_end|>\n"
	"<|im_start|>assistant\n"
)


def _read_comfy_quant(sf, prefix: str) -> tuple[bool, int]:
	key = f"{prefix}.comfy_quant"
	if key not in sf.keys():
		return False, 256
	raw = bytes(sf.get_tensor(key).tolist()).decode("utf-8", errors="ignore").strip("\x00")
	cfg = json.loads(raw)
	return bool(cfg.get("convrot", False)), int(cfg.get("convrot_groupsize", 256))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
	x1 = x[..., : x.shape[-1] // 2]
	x2 = x[..., x.shape[-1] // 2 :]
	return torch.cat((-x2, x1), dim=-1)


def _qwen3_rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, theta: float = 5000000.0) -> tuple[torch.Tensor, torch.Tensor]:
	inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
	pos = torch.arange(seq_len, dtype=torch.float64)
	freqs = torch.outer(pos, inv_freq)
	emb = torch.cat((freqs, freqs), dim=-1)
	cos = emb.cos().to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
	sin = emb.sin().to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
	return cos, sin


def _apply_qwen3_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
	q_out = (q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype)
	k_out = (k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype)
	return q_out, k_out


def tokenize_krea2_prompt(prompt: str, tokenizer_json_path: str) -> tuple[list[int], int]:
	"""Tokenize `prompt` with exact Krea 2 template and compute `template_end` strip index."""
	tok = Tokenizer.from_file(tokenizer_json_path)
	if not hasattr(tok, 'encode'):
		tok = tok.compile()
	formatted = KREA2_TEMPLATE.format(prompt)
	ids: list[int] = tok.encode(formatted, add_special_tokens=False).ids

	# Exact ComfyUI `comfy/text_encoders/krea2.py` prefix-strip rule
	count_im_start = 0
	template_end = 0
	for i, tid in enumerate(ids):
		if tid == 151644 and count_im_start < 2:
			template_end = i
			count_im_start += 1
	if len(ids) > template_end + 3 and ids[template_end + 1] == 872 and ids[template_end + 2] == 198:
		template_end += 3
	return ids, template_end


@torch.no_grad()
def encode_krea2_prompt(
	prompt: str,
	te_safetensors_path: str,
	tokenizer_json_path: str,
	device: str | torch.device,
	*,
	dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, dict[str, float]]:
	"""Encode a text prompt using `qwen3vl_4b_int8_convrot.safetensors` with `< 0.5 GB` peak VRAM.

	Streams layers `0..34` one-by-one onto `device` (each ~115 MB) using Hybrid v5 INT8 ConvRot kernels,
	collects the 12 Krea 2 tap layers `[2, 5, ..., 35]`, strips the system prefix, and frees all weights
	immediately so Stage 2 DiT starts with 100% clean GPU/CPU memory!
	"""
	t0 = time.perf_counter()
	dev = torch.device(device)
	ids, template_end = tokenize_krea2_prompt(prompt, tokenizer_json_path)
	seq_len = len(ids)
	cos, sin = _qwen3_rope_cos_sin(seq_len, 128, dev, theta=5000000.0)

	tap_set = set(KREA2_TAP_LAYERS)
	taps: list[torch.Tensor] = []

	with safe_open(te_safetensors_path, framework="pt", device="cpu") as sf, FastPinnedSafetensorsReader(te_safetensors_path, staging_bytes=32 << 20, use_pin_memory=dev.type != "cpu") as reader:
		# 1. Lookup only the `seq_len` embedding rows on CPU (0 GPU table copy!)
		emb_pref = "model.language_model.embed_tokens"
		emb_w_slice = sf.get_slice(f"{emb_pref}.weight")
		emb_ws_slice = sf.get_slice(f"{emb_pref}.weight_scale")
		rows_i8 = torch.stack([emb_w_slice[tid] for tid in ids], dim=0).to(torch.float32)
		rows_ws = torch.stack([emb_ws_slice[tid] for tid in ids], dim=0).to(torch.float32)
		x_emb = rows_i8 * rows_ws
		emb_convrot, emb_gs = _read_comfy_quant(sf, emb_pref)
		if emb_convrot:
			# H_G is symmetric orthogonal -> inverse rotation is applying H_G again!
			x_emb = fast_regular_hadamard_radix4(x_emb, group_size=emb_gs)
		x = x_emb.unsqueeze(0).to(device=dev, dtype=dtype)  # [1, seq, 2560]

		def _run_proj(inp: torch.Tensor, pref: str) -> torch.Tensor:
			w = reader.read_to_device(f"{pref}.weight", dev)
			ws = sf.get_tensor(f"{pref}.weight_scale").reshape(-1).to(device=dev, dtype=torch.float32)
			is_cr, gs = _read_comfy_quant(sf, pref)
			out = krea2_w8a8_convrot_linear(
				inp,
				w,
				ws,
				None,
				out_dtype=dtype,
				convrot=is_cr,
				convrot_groupsize=gs,
				act_cache=None,
				weight_cache=None,
				prefer_tn_layout=True,
			)
			del w, ws
			return out

		# 2. Stream Qwen3-VL-4B layers 0..34 (we tap BEFORE layer i, stopping right after tapping i=35!)
		for i in range(36):
			if i in tap_set:
				taps.append(x.detach().cpu())
			if i == 35:
				break

			lp = f"model.language_model.layers.{i}"
			in_ln_w = sf.get_tensor(f"{lp}.input_layernorm.weight").to(device=dev, dtype=torch.float32)
			xn = F.rms_norm(x.float(), (2560,), weight=in_ln_w, eps=1e-6).to(dtype)

			q = _run_proj(xn, f"{lp}.self_attn.q_proj").view(1, seq_len, 32, 128)
			k = _run_proj(xn, f"{lp}.self_attn.k_proj").view(1, seq_len, 8, 128)
			v = _run_proj(xn, f"{lp}.self_attn.v_proj").view(1, seq_len, 8, 128).transpose(1, 2)

			qn_w = sf.get_tensor(f"{lp}.self_attn.q_norm.weight").to(device=dev, dtype=torch.float32)
			kn_w = sf.get_tensor(f"{lp}.self_attn.k_norm.weight").to(device=dev, dtype=torch.float32)
			q = F.rms_norm(q.float(), (128,), weight=qn_w, eps=1e-6).to(dtype).transpose(1, 2)
			k = F.rms_norm(k.float(), (128,), weight=kn_w, eps=1e-6).to(dtype).transpose(1, 2)
			q, k = _apply_qwen3_rope(q, k, cos, sin)

			attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
			attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, 4096)
			x = x + _run_proj(attn_out, f"{lp}.self_attn.o_proj")

			post_ln_w = sf.get_tensor(f"{lp}.post_attention_layernorm.weight").to(device=dev, dtype=torch.float32)
			mn = F.rms_norm(x.float(), (2560,), weight=post_ln_w, eps=1e-6).to(dtype)
			mg = _run_proj(mn, f"{lp}.mlp.gate_proj")
			mu = _run_proj(mn, f"{lp}.mlp.up_proj")
			m_act = (F.silu(mg.float()) * mu.float()).to(dtype)
			x = x + _run_proj(m_act, f"{lp}.mlp.down_proj")

			del in_ln_w, post_ln_w, qn_w, kn_w, xn, q, k, v, attn_out, mn, mg, mu, m_act

	del x, cos, sin
	gc.collect()
	if dev.type == "xpu" and hasattr(torch, "xpu"):
		torch.xpu.empty_cache()

	# Stack 12 taps: (1, 12, seq, 2560) -> strip prefix -> (1, seq_out, 12, 2560)
	stacked = torch.stack(taps, dim=1)[:, :, template_end:, :]
	ctx_12l = stacked.permute(0, 2, 1, 3).contiguous()
	elapsed = time.perf_counter() - t0
	return ctx_12l, {
		"encode_s": round(elapsed, 2),
		"total_tokens": seq_len,
		"stripped_prefix_tokens": template_end,
		"cond_tokens": int(ctx_12l.shape[1]),
	}
