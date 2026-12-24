# Draft Upstream PR for `Comfy-Org/comfy-kitchen`: Pass Zero-Copy `weight.T` (TN Layout) in Eager `int8_linear`

## Summary

- In `comfy_kitchen/backends/eager/quantization.py` (`int8_linear`, line 1065 on `v0.2.45`), `weight` is already normalized to contiguous `[N, K]` on line 1041 (`weight = weight.to(device=x.device).contiguous()`), yet line 1065 calls `_int8_matmul_accumulate(x_8, weight.T.contiguous())`.
- Calling `.contiguous()` on `weight.T` both copies the entire INT8 weight matrix on every forward call (~13.5 GB/step on Krea 2 12B) **and** converts `B` from column-major (`TN`, `stride=(1, K)`) to row-major (`NN`, `stride=(N, 1)`).
- On NVIDIA cuBLASLt (`torch._int_mm`), row-major `NN` forces fallback out of IMMA INT8 Tensor Cores (**`8.6 TOPS -> 35.4 TOPS = 4.12×` GEMM speedup on Tesla T4**, verified bit-exact via `torch.equal`).
- On Intel XPU (`intel/torch-xpu-ops`, oneDNN `format_tag::ba`) and CPU, `torch._int_mm` natively accepts the zero-copy `weight.T` view (`stride=(1, K)`, `torch.equal == True`), eliminating 13.5 GB/step of redundant copies with **0 extra VRAM**.

## Minimal Diff

```diff
--- a/comfy_kitchen/backends/eager/quantization.py
+++ b/comfy_kitchen/backends/eager/quantization.py
@@ -1062,6 +1062,8 @@ def int8_linear(
 
     # Compute: x_8 @ weight.T using fast int8 matmul when shape constraints allow it.
-    # weight is [N, K], we need [K, N] for matmul so transpose
-    result = _int8_matmul_accumulate(x_8, weight.T.contiguous())
+    # weight is contiguous [N, K], so weight.T is a zero-copy column-major [K, N] view
+    # (stride=(1, K)): this avoids copying the weight matrix every call and activates
+    # the fast TN INT8 Tensor Core path in cuBLASLt / oneDNN.
+    result = _int8_matmul_accumulate(x_8, weight.T)
```

## Verification (`patches/repro_4x_tn_layout_bug.py`, Tesla T4, Krea 2 `[1024, 6144] @ [6144, 16384]`)
- `w.t().contiguous()` per call: `28.9 ms`
- `w.t().contiguous()` pre-cached (`NN`): `23.977 ms` (`8.6 TOPS`)
- **`w.t()` zero-copy (`TN`)**: **`5.823 ms` (`35.4 TOPS`, `torch.equal == True`, `4.12×` faster GEMM, 0 extra VRAM)**
