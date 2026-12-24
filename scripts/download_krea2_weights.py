"""Resumable Multi-Connection Downloader for Real Comfy-Org/Krea-2 Weights.

Bounded RAM (~64 MB), automatic resume per 8 MB chunk. Set `KREA2_CACHE_DIR` (or `--model-dir`) to choose target storage:
  - `--mode quick`: Downloads real `vae/qwen_image_vae.safetensors` (250 MB) + extracts real
    `blocks.0` (434 MB, all 29 real tensors via HTTP Range!) into `krea2_block0_real.safetensors`.
  - `--mode full`: Downloads the complete 13.49 GB `krea2_turbo_int8_convrot.safetensors` (resumable, 20 threads).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import struct
import sys
import time
import urllib.request

HF_BASE = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main"
_DEFAULT_CACHE = os.environ.get("KREA2_CACHE_DIR", r"D:\krea2-xpu-cache" if os.path.isdir(r"D:\krea2-xpu-cache") else ".cache")
MODEL_DIR = os.path.join(_DEFAULT_CACHE, "models")
UA = "krea2-intel-xpu/0.5"


def _fetch_range(url: str, start: int, end: int, retries: int = 5, timeout: int = 45) -> bytes:
	for attempt in range(retries):
		try:
			req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": UA})
			with urllib.request.urlopen(req, timeout=timeout) as resp:
				data = resp.read()
			expected = end - start + 1
			if len(data) == expected:
				return data
		except Exception as exc:
			if attempt == retries - 1:
				raise RuntimeError(f"Range {start}-{end} failed after {retries} retries: {exc}") from exc
			time.sleep(1.5 * (attempt + 1))
	raise RuntimeError(f"Short read on {start}-{end}")


def _content_length(url: str) -> int:
	req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
	with urllib.request.urlopen(req, timeout=20) as resp:
		cl = resp.headers.get("Content-Length")
		if cl:
			return int(cl)
	# Fallback: 1-byte Range request -> Content-Range: bytes 0-0/TOTAL
	req2 = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": UA})
	with urllib.request.urlopen(req2, timeout=20) as resp:
		cr = resp.headers.get("Content-Range", "")
		return int(cr.split("/")[-1])


def download_file_parallel(
	url: str,
	dest_path: str,
	*,
	workers: int = 20,
	chunk_mb: int = 8,
) -> str:
	os.makedirs(os.path.dirname(dest_path), exist_ok=True)
	total = _content_length(url)
	part_path = dest_path + ".part"
	state_path = dest_path + ".state.json"

	if os.path.exists(dest_path) and os.path.getsize(dest_path) == total:
		print(f"[download] Already complete: {dest_path} ({total / 1e9:.2f} GB)")
		return dest_path

	chunk_size = chunk_mb * 1024 * 1024
	num_chunks = (total + chunk_size - 1) // chunk_size
	done_chunks: set[int] = set()
	if os.path.exists(part_path) and os.path.exists(state_path):
		try:
			st = json.load(open(state_path, "r", encoding="utf-8"))
			if st.get("total") == total and st.get("chunk_size") == chunk_size:
				done_chunks = set(st.get("done", []))
		except Exception:
			done_chunks = set()

	if not os.path.exists(part_path) or os.path.getsize(part_path) != total:
		with open(part_path, "wb") as f:
			f.seek(total - 1)
			f.write(b"\x00")
		done_chunks = set()

	remaining = [i for i in range(num_chunks) if i not in done_chunks]
	print(
		f"[download] {os.path.basename(dest_path)}: {total / 1e9:.2f} GB "
		f"({len(done_chunks)}/{num_chunks} chunks already cached, {len(remaining)} left, {workers} threads)"
	)

	t0 = time.perf_counter()
	bytes_new = 0
	last_log = t0

	with open(part_path, "r+b") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
		futs = {}
		for cid in remaining:
			s = cid * chunk_size
			e = min(total - 1, s + chunk_size - 1)
			futs[pool.submit(_fetch_range, url, s, e)] = (cid, s, e)

		for fut in as_completed(futs):
			cid, s, e = futs[fut]
			buf = fut.result()
			fh.seek(s)
			fh.write(buf)
			done_chunks.add(cid)
			bytes_new += len(buf)

			now = time.perf_counter()
			if len(done_chunks) % 10 == 0 or (now - last_log) >= 15.0 or len(done_chunks) == num_chunks:
				fh.flush()
				with open(state_path, "w", encoding="utf-8") as sf:
					json.dump({"total": total, "chunk_size": chunk_size, "done": sorted(done_chunks)}, sf)
				pct = 100.0 * len(done_chunks) / num_chunks
				mb_s = (bytes_new / 1e6) / max(now - t0, 1e-3)
				rem_mb = ((num_chunks - len(done_chunks)) * chunk_size) / 1e6
				eta_m = (rem_mb / max(mb_s, 0.1)) / 60.0
				print(
					f"  [{os.path.basename(dest_path)}] {pct:5.1f}% ({len(done_chunks)}/{num_chunks}) | "
					f"{mb_s:5.2f} MB/s | ETA {eta_m:4.1f} min",
					flush=True,
				)
				last_log = now

	if os.path.exists(dest_path):
		os.remove(dest_path)
	os.replace(part_path, dest_path)
	if os.path.exists(state_path):
		os.remove(state_path)
	print(f"[download] COMPLETE: {dest_path} ({total / 1e9:.2f} GB) in {(time.perf_counter() - t0)/60:.2f} min")
	return dest_path


def download_real_block_subset(
	block_indices: list[int],
	dest_path: str,
	*,
	workers: int = 16,
) -> str:
	"""Fetch exact real trained tensors for `block_indices` via HTTP Range (~434 MB/block) and save a valid `.safetensors`."""
	os.makedirs(os.path.dirname(dest_path), exist_ok=True)
	if os.path.exists(dest_path) and os.path.getsize(dest_path) > len(block_indices) * 400_000_000:
		print(f"[subset] Already present: {dest_path} ({os.path.getsize(dest_path)/1e6:.1f} MB)")
		return dest_path

	url = f"{HF_BASE}/diffusion_models/krea2_turbo_int8_convrot.safetensors"
	hdr_len = struct.unpack("<Q", _fetch_range(url, 0, 7))[0]
	hdr = json.loads(_fetch_range(url, 8, 8 + hdr_len - 1).decode("utf-8"))
	data_base = 8 + hdr_len

	prefixes = tuple(f"blocks.{i}." for i in block_indices)
	selected = [(k, v) for k, v in hdr.items() if k != "__metadata__" and k.startswith(prefixes)]
	selected.sort(key=lambda kv: kv[1]["data_offsets"][0])

	total_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in selected)
	print(f"[subset] Fetching {len(selected)} real Krea 2 tensors for blocks {block_indices} ({total_bytes/1e6:.1f} MB)...")

	# Build contiguous remote spans (coalesce adjacent tensors up to 8 MB chunks)
	new_hdr: dict[str, object] = {"__metadata__": {"source": url, "blocks": ",".join(map(str, block_indices))}}
	cur_off = 0
	tasks: list[tuple[str, int, int, int]] = []  # (key, remote_s, remote_e, local_off)
	for k, v in selected:
		rs, re_ = v["data_offsets"]
		sz = re_ - rs
		new_hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [cur_off, cur_off + sz]}
		tasks.append((k, data_base + rs, data_base + re_ - 1, cur_off))
		cur_off += sz

	hdr_json = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
	pad = (8 - (len(hdr_json) % 8)) % 8
	hdr_json += b" " * pad
	local_data_start = 8 + len(hdr_json)

	tmp_path = dest_path + ".part"
	with open(tmp_path, "wb") as fh:
		fh.write(struct.pack("<Q", len(hdr_json)))
		fh.write(hdr_json)
		fh.seek(local_data_start + total_bytes - 1)
		fh.write(b"\x00")

	# Split large tensors into 8 MB slices so all 16 threads stay saturated!
	sub_jobs: list[tuple[int, int, int]] = []
	slice_sz = 8 * 1024 * 1024
	for _, rs, re_, loff in tasks:
		pos = rs
		lpos = local_data_start + loff
		while pos <= re_:
			end = min(re_, pos + slice_sz - 1)
			sub_jobs.append((pos, end, lpos))
			lpos += end - pos + 1
			pos = end + 1

	t0 = time.perf_counter()
	done_bytes = 0
	with open(tmp_path, "r+b") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
		futs = {pool.submit(_fetch_range, url, rs, re_): lpos for rs, re_, lpos in sub_jobs}
		for fut in as_completed(futs):
			lpos = futs[fut]
			buf = fut.result()
			fh.seek(lpos)
			fh.write(buf)
			done_bytes += len(buf)
			if done_bytes == total_bytes or done_bytes % (64 * 1024 * 1024) < slice_sz:
				dt = time.perf_counter() - t0
				print(f"  [subset] {done_bytes/1e6:6.1f}/{total_bytes/1e6:.1f} MB ({done_bytes/dt/1e6:4.2f} MB/s)", flush=True)

	if os.path.exists(dest_path):
		os.remove(dest_path)
	os.replace(tmp_path, dest_path)
	print(f"[subset] COMPLETE: {dest_path} ({os.path.getsize(dest_path)/1e6:.1f} MB)")
	return dest_path


def main() -> None:
	ap = argparse.ArgumentParser(description="Download real Comfy-Org/Krea-2 weights.")
	ap.add_argument("--mode", choices=["quick", "full", "vae", "block0", "te"], default="quick")
	ap.add_argument("--model-dir", default=MODEL_DIR, help="Destination directory for model weights")
	ap.add_argument("--workers", type=int, default=20)
	args = ap.parse_args()
	model_dir = args.model_dir

	if args.mode in ("quick", "vae"):
		download_file_parallel(
			f"{HF_BASE}/vae/qwen_image_vae.safetensors",
			os.path.join(model_dir, "qwen_image_vae.safetensors"),
			workers=min(args.workers, 16),
			chunk_mb=4,
		)
	if args.mode in ("quick", "block0"):
		download_real_block_subset(
			[0],
			os.path.join(model_dir, "krea2_block0_real.safetensors"),
			workers=min(args.workers, 16),
		)
	if args.mode == "te":
		download_file_parallel(
			f"{HF_BASE}/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
			os.path.join(model_dir, "qwen3vl_4b_int8_convrot.safetensors"),
			workers=args.workers,
			chunk_mb=8,
		)
		tok_dir = os.path.join(model_dir, "qwen3vl_tokenizer")
		os.makedirs(tok_dir, exist_ok=True)
		tok_base = "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/resolve/main"
		for fname in ("tokenizer.json", "tokenizer_config.json", "config.json"):
			dest = os.path.join(tok_dir, fname)
			if not os.path.exists(dest):
				req = urllib.request.Request(f"{tok_base}/{fname}", headers={"User-Agent": UA})
				with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as out_f:
					out_f.write(resp.read())
				print(f"[download] Saved tokenizer file: {dest}")
	if args.mode == "full":
		download_file_parallel(
			f"{HF_BASE}/diffusion_models/krea2_turbo_int8_convrot.safetensors",
			os.path.join(model_dir, "krea2_turbo_int8_convrot.safetensors"),
			workers=args.workers,
			chunk_mb=8,
		)


if __name__ == "__main__":
	main()
