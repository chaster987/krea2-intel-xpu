# xpu-fast-ops

Run quantized image models on Intel Arc GPUs with PyTorch XPU. Use the operators inside **ComfyUI** or run **Krea 2 12B** on a laptop where the CPU and GPU share 32 GB of memory.

[Quick start](#quick-start) · [Reproduce this image](#reproduce-the-rainy-city-run) · [Performance data](#performance-data) · [Report a result](#report-a-result) · [Apache 2.0](LICENSE)

![A woman with a transparent umbrella overlooking a hillside city lit by lanterns in the rain](benchmarks/rainy-city-682.png)

*Rainy city · Intel Arc B390 integrated GPU · 1536 × 1024 · 6 steps · seed 682*
**48.29 s** from process launch to PNG and **27.04 s** for the same request in a warm session. [Original PNG](benchmarks/rainy-city-682.png) · [Run log and SHA-256](P1-B390.md)

## Where it fits

| If you use… | What the project provides |
| --- | --- |
| ComfyUI with `comfy-kitchen` | An [XPU backend](krea2_intel_xpu/comfy_bridge.py) for INT8 linear layers and fused activations. ComfyUI keeps control of model placement and offloading. |
| A laptop with shared memory | A [standalone session](scripts/krea2_session.py) that keeps a subset of transformer blocks resident and streams the rest as memory pressure changes. |
| PyTorch XPU kernels | SYCL operators, oneDNN matrix multiplication and Triton attention with [correctness tests](tests/test_convrot_kernels.py). MOSS-Image uses SiTU and half-split rotary embeddings. |

Formerly `krea2-intel-xpu`. Existing `krea2_intel_xpu` imports and `KREA2_XPU_*` settings remain available.

## Performance at a glance

Windows 11 · Intel Arc B390 (Xe3) · 32 GB shared memory · 1536 × 1024

| Workload | Reference | Optimized | What was measured |
| --- | ---: | ---: | --- |
| Krea 2, 4 steps | 17.42 s | **16.46 s** | Warm mean in alternating runs, BF16 attention vs guarded SageAttention. Best optimized run 15.37 s. |
| Krea 2, 6 steps | 34.86 s | **27.04 s** | Same prompt and seed, cached text, one warm run per version. Both PNGs have the same SHA-256. |
| MOSS-Image 5B | 1.992 s | **1.737 s** | One transformer step across 42 layers. Full image generation also requires encoding, multiple steps and decoding. |

The four-step comparison measured 34.74 dB PSNR against BF16 attention. The first block uses BF16 to handle outliers. The six-step experiment tested memory scheduling separately. Filling all 28 slots left only 2.52 GiB free before the second request and triggered a memory guard. The successful run kept 23 blocks resident on the first request and 19 on the second.

**Experimental results** · The [Xe3 companion lab](https://github.com/chaster987/krea2-xe3-esimd/blob/main/RESULTS.md) reports a 12.924 s four-step run with selected memory allocations. Fresh-worker warm repeats took 14.201 and 13.919 s in the separate Studio build. Use the table above for this repository.

**Upstream work** · [comfy-kitchen PR #443](https://github.com/Comfy-Org/comfy-kitchen/pull/443) proposes passing a transposed weight view directly to INT8 matrix multiplication. The [standalone reproducer](patches/repro_4x_tn_layout_bug.py) shows how a copy changes the layout and which kernel runs.

## Quick start

### On Windows 11 + Intel Arc XPU
Set `KREA2_VENV` (your PyTorch XPU venv) and `KREA2_CACHE_DIR` (model weights + cache directory, defaults to `D:\krea2-xpu-cache` if present or `./.cache`), then:
```cmd
scripts\build_sycl_ext_win.cmd
scripts\activate_xpu_env.cmd
python -m pytest -v tests\test_convrot_kernels.py
python scripts\smoke_krea2_b390.py
python scripts\bench_krea2_xpu.py --tokens 64,256,512,1024,2048,4096
```

> **Windows 11 Tip**: Load VS 2022 `vcvars64.bat` (`cl.exe` for Triton-XPU) and do **not** run Intel oneAPI `setvars.bat` in the same PyTorch shell (avoids SYCL runtime DLL version clashes between oneAPI and PyTorch's bundled SYCL runtime). `scripts/activate_xpu_env.cmd` handles this automatically.

### Optional ComfyUI / `comfy-kitchen` Integration (General XPU INT8 Backend)
Copy or symlink this repo into `ComfyUI/custom_nodes/xpu-fast-ops` (no `COMFY_KITCHEN_ENABLE_TRITON_WINDOWS=1` needed), **or** install as a standalone library (`pip install -e . --no-build-isolation`) and call `register_comfy_kitchen_backend()` / `unregister_comfy_kitchen_backend()` directly with zero `custom_nodes` hijacking.

- **Version-resilient & low-coupling**: registers `"xpu_krea2"` via `comfy_kitchen.registry` with dynamic `FunctionConstraints.call_rules` and automatic fallback to the next backend (`OmniXPU` / `triton` / `eager`) on unsupported activations, unknown kwargs, or runtime errors. In default `auto` mode, probes `supports_int8_compute()` / `supports_fast_matmul()` before patching and skips core hooks if ComfyUI or `ComfyUI-OmniXPU` already enabled XPU INT8.
- **Native fused activations in ComfyUI**: accelerates `int8_linear` (per-channel & scalar tensor-wise scales), `input_act="swiglu"` (Krea 2 zero-copy strided SYCL `swiglu_rht256_quant`), `input_act="situ"` (MOSS-Image zero-copy strided SYCL `situ_rht256_quant`, overflow-safe at `±1e4`), `input_act="rms_norm"` (single-launch SYCL `rmsnorm_adaln_rht256_quant`), `input_act="gelu_tanh"`, `residual + residual_scale`, and `int8_linear_rms_modulated`.

#### Runtime Environment Switches (`KREA2_XPU_*`)

| Variable | Values (Default) | Effect |
| :--- | :---: | :--- |
| `KREA2_XPU_ENABLE` | `1` / `0` (`1`) | Master kill-switch to disable all ComfyUI / `comfy_kitchen` integration without removing the folder |
| `KREA2_XPU_SCOPE` | `all` / `krea2` (`all`) | `all`: general Intel XPU INT8/ConvRot acceleration across ComfyUI; `krea2`: restrict to Krea 2 / Qwen3-VL ConvRot shapes |
| `KREA2_XPU_BACKEND` | `auto` / `sycl` / `sycl_only` / `triton` (`auto`) | `sycl_only` declines dispatch if `.pyd` fails to load (prevents silent fallback to slower Triton over OmniXPU); `triton` forces Triton-XPU for A/B benchmarking |
| `KREA2_XPU_PATCH_COMFY_CORE` | `auto` / `0` / `1` (`auto`) | `auto`: probe-first (no duplicate monkeypatches); `0`: pure `comfy_kitchen.registry` only |
| `KREA2_XPU_ONEDNN_DIR` | path (optional) | Custom Intel oneDNN DLL directory (auto-detects `DNNLROOT` & oneAPI `dnnl\latest`) |
| `KREA2_XPU_SAGE_ATTN` | `auto` / `1` / `0` (`auto`) | Enable/disable Triton-XPU Per-Block INT8 `SageAttention` (auto-protects extreme QK-Norm outlier layers such as Krea 2 Block 0; `PSNR = 34.74 dB`) |
| `KREA2_XPU_TILE_MLP` | `auto` / `1` / `0` (`auto`) | Tile position-wise MLP when `seq_len > 4096` to bound transient VRAM on 32 GB UMA laptops; set `0` on `>32 GB` systems |

> **Discrete Intel Arc GPUs (e.g., Arc B580 12 GB) + `ComfyUI-OmniXPU` Coexistence**:
> In ComfyUI plugin mode, `comfy_bridge.py` only accelerates INT8 compute ops and does **not** replace ComfyUI's VRAM/offload manager (our `Krea2UMAEngine` is for standalone UMA sessions). Because Krea 2 Turbo INT8 is `12.57 GB`, do **not** set `OMNIXPU_ENABLE=0` on 12 GB cards (that disables `aimdo xpu` and falls back to slow native `lowvram`). Instead, keep `OMNIXPU_ENABLE=1` for `aimdo xpu` memory management and only toggle off overlapping OmniXPU operator flags when benchmarking/testing `krea2-intel-xpu`:
> ```cmd
> set OMNIXPU_ENABLE=1
> set OMNIXPU_ATTENTION=0
> set OMNIXPU_NORM=0
> set OMNIXPU_ROTARY=0
> set OMNIXPU_FP8_GEMM=0
> set OMNIXPU_INT8_FFN=0
> set OMNIXPU_KREA2_RMSNORM=0
> set OMNIXPU_KREA2_SWIGLU=0
> ```
> *(For non-Xe3 cards such as Arc B580, rebuild the native SYCL extension with `set KREA2_AOT_DEVICE=bmg-g21` and `scripts\build_sycl_ext_win.cmd`, or run without `_krea2_xpu_sycl.pyd` to use the built-in Triton-XPU v4 fallback.)*

### Real Text-to-Image CLI (`scripts/generate_krea2_b390.py`)
Activate the environment first so `KREA2_CACHE_DIR` is consistent across downloads and inference, download the weights (`--mode te` also fetches `qwen3vl_tokenizer/{tokenizer.json,tokenizer_config.json,config.json}`), then run:
```cmd
call scripts\activate_xpu_env.cmd
python scripts\download_krea2_weights.py --mode full
python scripts\download_krea2_weights.py --mode vae
python scripts\download_krea2_weights.py --mode te
python scripts\generate_krea2_b390.py --prompt "a red fox in snow, photo" --width 1536 --height 1024 --seed 42 --count 2 --out pair.png
```
- Default `--count 1`. Consecutive seeds share one prompt encoding and DiT load; VAE decode starts after all sampling. Later files use `_seed43`, etc.
- Observed on Arc B390 (single invocation through PNG save including activation, OS file cache uncontrolled): `55.55 s` baseline (15 resident) → **`40.98 s`** optimized (12 resident: `3.08 s` prompt, `7.82 s` DiT load, `21.00 s` sampling, `2.01 s` VAE; two seeds in `67.02 s`; identical PNG for seed 42).
- Optional local Level Zero headers/import libs in `%KREA2_CACHE_DIR%\include` (`oneapi-src/level-zero` v1.22.4 `ze_api.h` + `ze_loader.lib` generated from `System32\ze_loader.dll` exports) are automatically picked up by `scripts\activate_xpu_env.cmd`.

### Interactive Resident Session (`Krea2-Session.cmd`)
Run `Krea2-Session.cmd` at project root (default `1536×1024`, seed `42`, 4 steps). Enter a plain prompt per line, press Enter to repeat with the next seed, or send JSON:
```json
{"prompt":"a red fox in snow, photo","width":1536,"height":1024,"seed":42}
```
- Commands: `/clear` releases models and clears prompt cache; `/quit` exits. Outputs are saved under `%KREA2_CACHE_DIR%\session`. No network listener. In-memory text LRU is capped at 8 prompts / 64 MiB.
- Dynamic budget adjusts resident layers between requests with hysteresis (separate growth/shrink thresholds). The first forward pass incorporates deferred block reads; two independent file handles prefetch alternating pinned buffers; CPU VAE loading overlaps sampling. Requires `>= 20 GiB` initial free XPU space.
- Observed single sequence on Arc B390 (OS file cache uncontrolled; cold and warm timings not interchangeable; no forced 28-block mode or pagefile changes):
  - Seed 42 fox (cold, incl. launch): **`36.17 s`** (`3.60 s` startup + `3.16 s` text + `3.07 s` setup + `22.97 s` sampling incl. deferred reads + `3.38 s` decode/save; 20 resident).
  - Seed 43 fox (warm cache hit): **`22.59 s`** (16 resident).
  - Seed 44 blue ceramic teapot (warm cache miss): **`24.64 s`** (16 resident).

See [P1-B390.md](P1-B390.md) for matched `1536×1024` / 6-step reproducibility runs, SHA-256 verification, and experiment logs.

## Reproduce the rainy city run

After setup, check that at least 20 GiB of XPU memory is available. Open `Krea2-Session.cmd` and paste the following line twice in the same process. Keep the seed fixed. Use `/quit` to release the model.

```json
{"prompt":"Atmospheric hand drawn anime key visual, rainy night in a steep hillside city, a young adult woman with a long black ponytail in a red raincoat carrying a transparent umbrella, seen from behind on wet stone steps, glowing amber lanterns and tiny storefronts, electric blue rooftops in mist, dramatic perspective, luminous reflections, exquisite line art, cel shaded character, painterly detail, no text","seed":682,"steps":6,"width":1536,"height":1024}
```

Compare the two PNGs in the session output directory. The [six-step experiment](P1-B390.md) records the historical digest. Driver, kernel and attention changes can affect pixels across builds. Report process startup separately from cached repeats.

## Report a result

[Open an issue](https://github.com/chaster987/xpu-fast-ops/issues) with your GPU, driver, OS, PyTorch XPU version, commit, model, resolution, steps and attention mode. For shared memory, include the resident block count and available RAM. For a regression, include the last working commit and a minimal input you can share. Remove private paths and prompts from logs.

## Performance data

[Raw measurements](benchmarks) · [Benchmark script](scripts/bench_krea2_xpu.py) · [Real-weight checks](scripts/bench_real_weights_b390.py)

The T4 comparison below covers selected operators. It excludes text encoding, attention, VAE decoding and PNG output. Compare full image timings only within the same workload.

### 1. Full 28-Block Krea 2 Linear + Norm + SwiGLU Step Scaling (`M = 64 .. 4096`)

| Tokens (`M`) | NVIDIA T4 `ck_eager` | NVIDIA T4 `FP16` | NVIDIA T4 `krea2 v4` | **Arc B390 `BF16`** | **Arc B390 `v4` (Triton-XPU)** | **Arc B390 `Hybrid v5` (SYCL+oneDNN)** | **v5 vs T4 v4** | **v5 vs B390 BF16** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `818.0 ms` | `98.9 ms` | `72.8 ms` | `259.0 ms` | `139.8 ms` | **`122.6 ms`** (`12.7 TOPS`) | 0.59× | **2.11×** |
| `256` | `1273.6 ms` | `292.2 ms` | `185.2 ms` | `270.8 ms` | `171.1 ms` | **`145.6 ms`** (`42.7 TOPS`) | **1.27×** | **1.86×** |
| `512` | `2002.2 ms` | `635.0 ms` | `350.6 ms` | `360.0 ms` | `229.2 ms` | **`181.5 ms`** (`68.6 TOPS`) | **1.93×** | **1.98×** |
| **`1024` (512²)** | `3553.2 ms` | `1041.3 ms` | `690.6 ms` | `710.7 ms` | `411.7 ms` | **`326.4 ms`** (`76.3 TOPS`)\* | **2.12× faster** | **2.18×** |
| **`2048`** | `6815.9 ms` | `2256.6 ms` | `1345.4 ms` | `1543.3 ms` | `795.3 ms` | **`775.1 ms`** (`64.2 TOPS`) | **1.74× faster** | **1.99×** |
| **`4096` (1024²)** | `13296.6 ms` | `5193.2 ms` | `2724.6 ms` | `3247.8 ms` | `1634.0 ms` | **`1735.6 ms`** (`57.4 TOPS`)\* | **1.57× faster** | **1.87×** |

*\*Paired back-to-back BF16 vs Hybrid v5 timings above match [`benchmarks/b390_v5_hybrid_scaling_curve.json`](benchmarks/b390_v5_hybrid_scaling_curve.json) directly (T4 columns from `benchmarks/t4_v4_scaling_curve.json`; B390 v4 from `benchmarks/b390_v4_scaling_curve.json`). In cool standalone runs ([`benchmarks/b390_hybrid_v5_smoke.json`](benchmarks/b390_hybrid_v5_smoke.json)), Hybrid v5 reached **`309.4 ms` (`80.5 Eff TOPS`, 2.23× vs T4)** at `M=1024` and **`1317.3 ms` (`75.6 Eff TOPS`, 2.07× vs T4)** at `M=4096`.*

> All **32 / 32 pytest** checks pass on real Windows 11 Intel Arc B390 (`torch 2.16.0+xpu` + `triton-xpu 3.9.1` + native `_krea2_xpu_sycl.pyd`), including full `Krea2FusedMMDiTBlock`, Triton-XPU Per-Block INT8 `SageAttention` + fused SYCL `QK-Norm+RoPE+FP32 K-Mean Smooth+INT8`, `64×64` SLM SYCL `int8` transpose, zero-copy 4D `sigmoid_gate_bhm`, `Krea2UMAEngine` streaming + dynamic rebalance, live `comfy_kitchen` v0.2.45 low-coupling dispatch & fallback parity, and **`cos = 0.999896`** end-to-end full-block parity on **real trained Krea 2 Block 0 weights**.

### 2. Real End-to-End `1536×1024` Text-to-Image on Intel Arc B390 (32 GB Unified Memory)

Measured end-to-end (`Qwen3-VL-4B INT8 ConvRot` → `Krea 2 12B INT8 ConvRot DiT` → `Qwen Image VAE 2D NHWC` → PNG save) on Windows 11 with **no pagefile or power-plan tweaks** (OS file cache uncontrolled; cold and warm runs reported separately):

| Workload (`1536×1024`, Real Prompts) | Cold First Image (incl. launch) | Warm Repeat (cached prompt) | Warm New Prompt | Resident Blocks | Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **v7 4-Step Turbo (Fused SYCL + Triton-XPU SageAttention + Block-0 Guard)** | — | **`15.37 s` best / `16.46 s` ABBA avg** (`3.28 s/it` steady) | — | `18 / 28` | **`cos = 0.999318`**, **`PSNR = 34.74 dB`**, `MAE = 2.80/255` vs exact BF16 SDPA |
| **v6/v7 4-Step Turbo (Exact BF16 oneDNN SDPA + Zero-Copy SYCL)** | — | **`16.37 s` best / `17.42 s` ABBA avg** (`3.56 s/it` steady) | — | `18 / 28` | Exact BF16 attention baseline (`-5.17 s` vs v5!) |
| **v5 4-Step Turbo** (`Krea2-Session.cmd`, baseline) | `36.17 s` | `22.59 s` | `24.64 s` | `20 → 16 / 28` | Deterministic per seed |
| **v5 6-Step Anime Key Visual** (`seed 682`, see [P1-B390.md](P1-B390.md)) | `48.29 s` | `27.04 s` (`25.86 s` sample) | — | `23 → 19 / 28` | Identical PNG SHA-256 (`53AAD39F…`) |

#### v7 Operator timings on Intel Arc B390 (`Xe3`, Real Random Tensors — Nonconstant Inputs)

| Operator (`1536×1024`, `M=6232`, `H=48, Hkv=12, D=128`) | Baseline | **v7 Optimized (SYCL + Triton-XPU)** | Speedup / Throughput |
| :--- | :---: | :---: | :---: |
| **Per-Block INT8 `SageAttention` + Fused SYCL QK-Norm/RoPE/K-Smooth (`M=4096`)** | `16.87 ms` (BF16 prep + oneDNN SDPA) | **`10.16 ms`** (`8.18–8.81 ms` attn, **50.4 TFLOPs**!) | **1.66×–1.88×** (`cos=0.999996`) |
| **Per-Block INT8 `SageAttention` + Fused SYCL QK-Norm/RoPE/K-Smooth (`M=6232`)** | `36.72 ms` (BF16 prep + oneDNN SDPA) | **`23.58 ms`** (`21.38 ms` attn, **44.0 TFLOPs**!) | **1.56×–1.85×** (`cos=0.999996`) |
| **Zero-Copy 4D `sigmoid_gate_bhm_rht256_quant` (`[B,H,M,128]` direct)** | `4.32 ms` (transpose + gate + RHT) | **`2.13 ms`** (`-76 MB` peak VRAM!) | **2.03×** (`max_i8_diff = 0`) |
| **`64×64` Bank-Conflict-Free SLM SYCL `transpose_2d_i8` (`6144×16384`)** | `7.69 ms` (`26.2 GB/s`, PyTorch XPU) | **`2.26 ms`** (**`89.0 GB/s`**) | **3.40×** (bit-exact `torch.equal`) |
| **Bit-Exact SYCL NHWC BF16 `vae_rmsnorm_silu` (`1536×1024` VAE decode)** | `851.8 ms` (PyTorch XPU) | **`535.6 ms`** (`1204 ms` @ `2048×1536`) | **1.59×–1.62×** (bit-exact `torch.equal`) |
| **REAL 42-Layer `MOSS-Image 5B` INT8 ConvRot (`4.48 GiB` 100% resident)** | `1.188 s` / `1.992 s` (BF16 SDPA) | **`1.040 s/step`** (`1024²`) / **`1.737 s/step`** (`1536×1024`) | **1.14×–1.15×** (`cos=0.9990`, fused SYCL `SiTU` + Half-RoPE + SageV7) |
| **oneDNN `s8->bf16` GEMMs + Cached `dnnl::stream` (`M=6232`)** | — | **`104–107 TOPS`** / `120 TOPS` peak | **87–89%** of Arc B390 INT8 ceiling |

### 3. Real Trained 13.49 GB Weights (`krea2_turbo_int8_convrot.safetensors`, 878/878 Tensors) + Real `qwen_image_vae.safetensors`

| Benchmark (Real Trained Weights on Intel Arc B390) | `512×512` (`M=1024`) | `1024×1024` (`M=4096`) | Parity / Safety Telemetry |
| :--- | :---: | :---: | :--- |
| **Real Block 0 (`434.5 MB`, full `SingleStreamBlock`)** | **`13.75 ms/blk`** (`385.0 ms/28b`) | `68.9–96.7 ms/blk` | **`cos = 0.999896`** vs ComfyUI Ref |
| **18/28 Unique Real Resident Blocks (`7.8 GB` DRAM)** | **`244.9 ms`** (**`13.61 ms/blk`**, `381 ms/28b`) | `1673.9 ms` (`88.1 ms/blk` @ 19b) | **0 MB** `pagefile.sys` growth during load |
| **Full 878-Tensor 12B Auto-Budget Zero-Swap (4-Step)** | `41.08 s` (`18b` res + `10b` NVMe stream) | `40.92 s` (`19b` res + `9b` stream) | **+3 MB** total `pagefile.sys` delta (`2009→2012 MB`) |
| **Real `qwen_image_vae.safetensors` (`T=1` 2D NHWC)** | **`130.8 ms`** (`0.36 GB` peak) | **`560.4 ms`** (`1.28 GB` peak) | 194/194 keys loaded, 100% finite |
| **SYCL Strided `QK-Norm + 3-Axis RoPE + Transpose`** | **`0.37 ms`** (**10.81×** vs PyTorch) | **`1.21 ms`** (**13.38×** vs PyTorch) | **`cos = 0.999997`** |
| **Windows 11 UMA Model Loader (`100.7 MB` tensor)** | `mmap->XPU`: `0.82 GB/s` → **Pinned DMA: `52.52 GB/s` (64×)** | Cold Block 0: **`2.53 GB/s` (3.17×)** | Bypasses WDDM cold mmap page faults |

### 4. Real-Hardware 4-Step Full-Resident Smoke Test (`scripts/smoke_krea2_b390.py`)

Verified on real **Intel Arc B390** with `< 2.4 GB` peak GPU memory (reusing 1 real-dim `Krea2FusedMMDiTBlock` across 112 consecutive blocks = 4 denoising steps, 100% finite outputs, zero NaNs):

| Resolution (`M`) | Linear+Norm+SwiGLU (28b) | **Full MMDiT + 4:1 GQA FlashAttn (28b)** | **REAL 4-Step (112b) Sustained** | VAE Decode Proxy (`channels_last`) | **Total 4-Step + VAE** | Peak GPU Mem |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`512×512` (`1024`)** | `326.3 ms` (**76.3 TOPS**) | **`349.1 ms/step`** (`12.47 ms/blk`) | **`1.44 s`** (`359.0 ms/step`) | `7.6 ms` | **`1.44 s`** | `1.00 GB / 25.36 GB` |
| **`1024×1024` (`4096`)** | `1241.2 ms` (**80.2 TOPS**) | **`1567.7 ms/step`** (`55.99 ms/blk`) | **`6.47 s`** (`1617.5 ms/step`) | `31.4 ms` | **`6.50 s`** | `2.38 GB / 25.36 GB` |

### 5. Native SYCL 2020 (`2 KB Ping-Pong SLM`) + Intel oneDNN v3.11.2 (`ptl-h` Xe3 AOT, `M=1024`)

| Operation / Shape | Baseline (`M=1024`, BF16) | Hybrid v5 SYCL / oneDNN `s8->bf16` | Peak Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| SYCL `rht256_quant` (`K=6144`) | `0.606 ms` (Triton) / `18.28 ms` (eager) | **`0.361 ms`** | — | **1.68×** vs Triton / **50.6×** vs eager |
| SYCL `rmsnorm_adaln_rht256` (`K=6144`) | `0.756 ms` (Triton) / `21.15 ms` (eager) | **`0.390 ms`** (1 launch!) | — | **1.94×** vs Triton / **54.2×** vs eager |
| SYCL `sigmoid_gate_rht256` (`K=6144`) | Unfused `sigmoid*x` + RHT | **`0.350 ms`** (0 extra DRAM!) | — | Fuses Attn Gate + RHT256 |
| SYCL `swiglu_rht256` strided (`K=16384`) | `1.819 ms` (Triton) | **`1.184 ms`** (zero-copy `gu` slice!) | — | **1.54×** vs Triton |
| `attn_q_or_out [6144, 6144]` | `1.959 ms` (BF16) | **`0.807 ms`** (NN) / `0.868 ms` (TN) | **95.8 TOPS** | **2.43×** |
| `attn_kv [1536, 6144]` | `0.561 ms` (BF16) | **`0.250 ms`** (NN) / `0.272 ms` (TN) | **77.3 TOPS** | **2.24×** |
| `mlp_gate_up [16384, 6144]` | `5.301 ms` (BF16) | **`2.087 ms`** (TN zero-copy `ba`) | **98.8 TOPS** | **2.54×** |
| `mlp_down [6144, 16384]` | `7.187 ms` (BF16) | **`2.870 ms`** (NN `ab`) | **71.8 TOPS** | **2.50×** |

*(With Xe3 `ptl-h` AOT via `ocloc`, cold startup drops from `532.8 ms` to **`4.47 ms` — 119× faster**. On Xe3's 16 MB L2 LLC, keeping SLM at **2 KB ping-pong + 3 barriers** maximizes Xe3 thread occupancy and beats 26–34 KB 1-pass SLM by `1.3×–4.4×`!)*

---

## Implementation notes

1. **Zero-Copy TN Layout Fix (`4.12×` in the T4 test in `Comfy-Org/comfy-kitchen`)**:
   Passing `qweight.t()` directly (`stride=(1, K)`) instead of `qweight.t().contiguous()` activates cuBLASLt IMMA Tensor Cores on NVIDIA (**35.4 TOPS vs 8.6 TOPS = 4.12× faster**) and oneDNN `format_tag::ba` on Intel XPU with **0 extra VRAM**. See [patches/UPSTREAM_PR_COMFY_KITCHEN.md](patches/UPSTREAM_PR_COMFY_KITCHEN.md) and [patches/repro_4x_tn_layout_bug.py](patches/repro_4x_tn_layout_bug.py).
2. **Per-Shape Auto-Layout Probing (`krea2_intel_xpu/runtime.py`)**:
   Real Arc B390 silicon exhibits shape-dependent layout optima: wide-N `mlp_gate_up` peaks in zero-copy TN (`98.8 TOPS`), whereas deep-K `mlp_down` (`K=16384, N=6144`) runs **1.28×–1.34× faster** in NN. `prefer_tn_for_shape()` probes once per `(device, K, N)` tuple and caches the winner automatically.
3. **Atomic-Free Split-K Kronecker-16×16 Triton Kernels (`v4`)**:
   Exploits $H_{256} = H_{16} \otimes H_{16} \Rightarrow v H_{256} = \text{vec}(H_{16} V H_{16})$ (**1 KB** `H_16` vs 256 KB `H_256`), uses zero float atomics, zero `bf16` SPIR-V arithmetic (`has_bfloat16_conversions=False` on B390!), and zero CUDA-only `libdevice.rint`.
   - **v4 Fused `RMSNorm + AdaLN + ConvRot + INT8`**: **40.0× faster** than eager on Arc B390 (`21.15 ms -> 0.529 ms`).
   - **v3/v4 Fused `INT32 Gate+Up -> SwiGLU -> ConvRot -> INT8` Mega-Kernel**: eliminates **4.48 GB/step** of intermediate BF16 DRAM traffic (`Krea2FusedSwiGLUMLP` runs **1.65× faster than BF16** on B390).
   - **1-Slot Weak-Ref `ActivationConvRotCache`**: halves ConvRot calls across shared Krea 2 Attention (`wq/wk/wv/gate`) and MLP (`gate/up`) inputs automatically.
4. **Native SYCL 2020 + Intel oneDNN v3.11.2 Post-Ops (`sycl/w8a8_convrot_xpu.cpp`)**:
   Includes the verified real-B390 oneDNN v3.11.2 workaround (`DNNL_ARG_WEIGHTS mask=1<<1` + `binary_mul({M,1})` per-row `x_scale` + `binary_add` bias/residual), achieving `max_int8_diff=0` and `98.8 TOPS`.

---

## Framework Architecture

| Module | Purpose |
| :--- | :--- |
| `krea2_intel_xpu/reference.py` | Exact `comfy-kitchen` Regular Hadamard + $O(N \log_4 G)$ Radix-4 FRHT & XPU/CUDA reference math |
| `krea2_intel_xpu/triton_kernels.py` | Atomic-free Split-K Kronecker-16×16, v4 `RMSNorm+AdaLN+ConvRot`, SwiGLU Mega-Kernel, tuned `16×256` INT32 Epilogue, weak-ref caches |
| `krea2_intel_xpu/runtime.py` | `probe_device()` + per-shape `prefer_tn_for_shape()` auto-layout selector |
| `krea2_intel_xpu/modules.py` | High-level `Krea2INT8ConvRotLinear`, `Krea2FusedQKVGateProj`, `Krea2FusedSwiGLUMLP`, `Krea2FusedMMDiTBlock` (with 4:1 GQA FlashAttention) |
| `krea2_intel_xpu/sage_attn_xpu.py` | Intel Xe2/Xe3 Triton-XPU Per-Block INT8 `SageAttention` (`tl.make_tensor_descriptor` + `grf_mode="256"`, **44–50.4 TFLOPs**, `1.56×–1.88×` vs Intel oneDNN SDPA) |
| `krea2_intel_xpu/sycl_ext.py` | Zero-conflict Windows DLL loader for native `_krea2_xpu_sycl.pyd` (keeps PyTorch's bundled `sycl9.dll`) |
| `krea2_intel_xpu/loader.py` | Windows 11 UMA `FastPinnedSafetensorsReader` (`52.5 GB/s` DMA) + `Krea2UMAEngine` dual-handle prefetch & dynamic resident rebalance |
| `krea2_intel_xpu/krea2_model.py` | Full 878-tensor `Krea2SingleStreamDiT` + Turbo FlowMatch sampler |
| `krea2_intel_xpu/text_encoder.py` | Streaming `Qwen3-VL-4B INT8 ConvRot` prompt encoder (`< 0.5 GB` VRAM) |
| `krea2_intel_xpu/vae_fast.py` | Exact `T=1` 2D `channels_last` BF16 `QwenImageVAEDecoder2D` (`130.8 ms` @ 512², `560.4 ms` @ 1024²) |
| `krea2_intel_xpu/comfy_bridge.py` | Plug-and-play ComfyUI / `comfy_kitchen.registry` patch (`int8_linear`, `int8_linear_rms_modulated`, `quantize_and_rotate_rowwise`) |
| `krea2_intel_xpu/roofline.py` | Hardware Roofline analyzer calibrated with real Arc B390 & NVIDIA T4 measurements |
| `sycl/w8a8_convrot_xpu.cpp` | Native SYCL 2020 (2 KB Ping-Pong SLM 3-barrier RHT/RMSNorm/AttnGate/SwiGLU + strided QK-Norm/3-Axis RoPE) + oneDNN v3.11.2 `s8->bf16` C++ backend + `torch_xpu_binding.cpp` |
| `Krea2-Session.cmd` / `scripts/krea2_session.py` | Interactive resident local text-to-image session (prompt LRU cache, dynamic UMA budget, async CPU VAE preload) |
| `scripts/generate_krea2_b390.py` | Standalone 3-stage CLI text-to-image runner (`TE -> DiT -> VAE`) |
| `scripts/download_krea2_weights.py` | Resumable multi-connection downloader for `Comfy-Org/Krea-2` weights |
| `scripts/build_sycl_ext_win.cmd` | One-click AOT builder for `_krea2_xpu_sycl.pyd` (defaults to `KREA2_AOT_DEVICE=ptl-h`) |
| `scripts/smoke_krea2_b390.py` | Safe real-hardware 4-step (112-block) MMDiT + FlashAttention + VAE smoke test (`< 2.4 GB` VRAM) |
| `scripts/activate_xpu_env.cmd` | Windows 11 Intel XPU activator (VS 2022 `vcvars64.bat`, configurable `KREA2_VENV` / `KREA2_CACHE_DIR`, avoids oneAPI DLL conflicts) |
| `scripts/bench_krea2_xpu.py` | Turnkey multi-resolution Krea 2 Hybrid v5 benchmark runner |
| `benchmarks/` & `P1-B390.md` | Raw auditable real-hardware benchmark JSONs (Arc B390 & Tesla T4) and matched 1536×1024 6-step reproducibility log |
| `patches/` | Upstream `Comfy-Org/comfy-kitchen` 4.12× TN layout fix PR draft + 30-line reproducer |

---

## Acknowledgments

Built directly on top of the open-source ComfyUI / Intel XPU community ecosystem:
- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) (`comfy/quant_ops.py`, PR `#18636`)
- [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (`int8_utils.py`, Issue `#379`)
- [intel/torch-xpu-ops](https://github.com/intel/torch-xpu-ops) (`test_linalg_int_mm_xpu.py`) & [intel/llm-scaler](https://github.com/intel/llm-scaler)
- [Jianmiao/triton-xpu-windows-kitchen](https://github.com/Jianmiao/triton-xpu-windows-kitchen), [xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu), [Blackwood416/ComfyUI-OmniXPU](https://github.com/Blackwood416/ComfyUI-OmniXPU)
