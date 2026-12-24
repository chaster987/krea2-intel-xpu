"""Lightweight HTTP Range reader for Comfy-Org/Krea-2 safetensors metadata (~50 KB, never downloads 13.5 GB).

Extracts real tensor shapes, dtypes, and `comfy_quant` layer configs directly from Hugging Face
so our benchmarks and SYCL/Triton tests target the exact production Krea 2 INT8 ConvRot shapes.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import urllib.request

DEFAULT_URL = (
	"https://huggingface.co/Comfy-Org/Krea-2/resolve/main/"
	"diffusion_models/krea2_turbo_int8_convrot.safetensors"
)


def fetch_safetensors_header(url: str = DEFAULT_URL, timeout: int = 30) -> dict:
	"""Fetch only the 8-byte length prefix + JSON header via HTTP Range requests."""
	req0 = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "krea2-intel-xpu/0.1"})
	with urllib.request.urlopen(req0, timeout=timeout) as resp:
		header_len = struct.unpack("<Q", resp.read(8))[0]

	req1 = urllib.request.Request(
		url,
		headers={"Range": f"bytes=8-{8 + header_len - 1}", "User-Agent": "krea2-intel-xpu/0.1"},
	)
	with urllib.request.urlopen(req1, timeout=timeout) as resp:
		raw = resp.read()
	return json.loads(raw.decode("utf-8"))


def summarize_header(header: dict) -> dict:
	meta = header.get("__metadata__", {})
	dtype_counts: collections.Counter[str] = collections.Counter()
	int8_weight_shapes: collections.Counter[tuple[int, ...]] = collections.Counter()
	comfy_quant_keys: list[str] = []

	for name, info in header.items():
		if name == "__metadata__":
			continue
		dt = info.get("dtype", "?")
		shape = tuple(info.get("shape", ()))
		dtype_counts[dt] += 1
		if dt == "I8" and name.endswith(".weight"):
			int8_weight_shapes[shape] += 1
		if name.endswith(".comfy_quant"):
			comfy_quant_keys.append(name)

	return {
		"metadata_keys": list(meta.keys()),
		"total_tensors": sum(dtype_counts.values()),
		"dtype_counts": dict(dtype_counts),
		"comfy_quant_tensor_count": len(comfy_quant_keys),
		"top_int8_weight_shapes": [
			{"shape": list(shape), "count": count} for shape, count in int8_weight_shapes.most_common(15)
		],
	}


def main() -> None:
	parser = argparse.ArgumentParser(description="Inspect Krea 2 INT8 ConvRot safetensors header via HTTP Range.")
	parser.add_argument("--url", default=DEFAULT_URL, help="Hugging Face safetensors resolve URL")
	parser.add_argument("--json", action="store_true", help="Print full JSON summary")
	args = parser.parse_args()

	header = fetch_safetensors_header(args.url)
	summary = summarize_header(header)
	if args.json:
		print(json.dumps(summary, indent=2))
		return

	print(f"Total tensors: {summary['total_tensors']}")
	print(f"Dtype counts : {summary['dtype_counts']}")
	print(f"comfy_quant  : {summary['comfy_quant_tensor_count']} tensors")
	print(f"Metadata keys: {summary['metadata_keys']}")
	print("\nTop INT8 linear weight shapes [N, K]:")
	for item in summary["top_int8_weight_shapes"]:
		print(f"  {item['shape']} x {item['count']} layers")


if __name__ == "__main__":
	main()
