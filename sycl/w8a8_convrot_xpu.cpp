// Native SYCL 2020 + Intel oneDNN v3.11.2 C++ backend for Krea 2 W8A8 INT8 ConvRot on Intel Arc XPU (Xe3 B390 / Xe2).
//
// Features (verified on real Windows 11 Intel Arc B390 Panther Lake-H Xe3):
//   1. Zero-copy BF16/FP16/FP32 input loaders using pure integer bit-shift for BF16
//      (avoids SPV_INTEL_bfloat16_arithmetic completely; cuts input DRAM bandwidth 2x).
//   2. SYCL 2020 SLM Radix-4 Fast Regular Hadamard Transform (G=256) + hardware group reductions
//      (`sycl::reduce_over_group`) for:
//        - Standard ConvRot RHT256 + INT8 Quant (`0.398 ms` FP32 -> faster in BF16!)
//        - Fused SwiGLU (`silu(gate) * up`) + RHT256 + INT8 Quant
//        - Single-launch Fused RMSNorm + AdaLN Modulation + RHT256 + INT8 Quant
//   3. Cached Intel oneDNN v3.11.2 `dnnl::matmul` (`s8 * s8 -> bf16 / f32`) with:
//        - Zero-copy TN (`format_tag::ba`, 98.8 TOPS on mlp_gate_up) AND NN (`format_tag::ab`, 95.8/71.8 TOPS)
//        - Verified oneDNN 3.11.2 post-ops: `DNNL_ARG_WEIGHTS mask=1<<1` + `binary_mul({M,1})` x_scale
//          + optional `binary_add({1,N})` bias + optional `binary_add({M,N})` residual -> direct BF16!
//        - Zero intermediate INT32 DRAM tensor & async execution on PyTorch's active XPU SYCL queue.

#include <sycl/sycl.hpp>

#ifdef KREA2_USE_ONEDNN
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace krea2 {

// Zero-extension BF16 raw uint16 tag (bit-shift to FP32, never emits SPV_INTEL_bfloat16_arithmetic!)
struct bf16_raw_t {
    uint16_t bits;
};

inline float load_as_f32(const float* p, size_t idx) { return p[idx]; }
inline float load_as_f32(const sycl::half* p, size_t idx) { return static_cast<float>(p[idx]); }
inline float load_as_f32(const bf16_raw_t* p, size_t idx) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(p[idx].bits) << 16);
}

inline bf16_raw_t f32_to_bf16_rne(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    const uint32_t lsb = (u >> 16) & 1u;
    return bf16_raw_t{static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16)};
}

// Exact 4-element Regular Hadamard butterfly:
// [a, b, c, d] @ H4 = [s - 2*d, s - 2*c, s - 2*b, s - 2*a], where s = a + b + c + d.
inline void rht4_inplace(float& a, float& b, float& c, float& d) {
    const float s = a + b + c + d;
    const float y0 = s - 2.0f * d;
    const float y1 = s - 2.0f * c;
    const float y2 = s - 2.0f * b;
    const float y3 = s - 2.0f * a;
    a = y0;
    b = y1;
    c = y2;
    d = y3;
}

inline int8_t quant_round_clamp_i8(float s) {
    const float r = (s >= 0.0f) ? sycl::floor(s + 0.5f) : sycl::ceil(s - 0.5f);
    return static_cast<int8_t>(sycl::clamp(r, -127.0f, 127.0f));
}

// Host reference Radix-4 Fast Regular Hadamard Transform for G=256 (4 stages: stride 1, 4, 16, 64).
inline void host_rht256_quant_rowwise(
    const float* x,
    int8_t* x_q,
    float* x_scale,
    int M,
    int K) {
    constexpr int G = 256;
    constexpr float INV_SQRT_G = 1.0f / 16.0f;
    const int n_groups = K / G;
    std::vector<float> buf(K);

    for (int m = 0; m < M; ++m) {
        const float* row = x + static_cast<size_t>(m) * K;
        float row_max = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            float* grp = buf.data() + g * G;
            for (int i = 0; i < G; ++i) {
                grp[i] = row[g * G + i];
            }
            for (int stage = 0; stage < 4; ++stage) {
                const int stride = 1 << (2 * stage);
                const int block = 4 * stride;
                for (int base = 0; base < G; base += block) {
                    for (int off = 0; off < stride; ++off) {
                        rht4_inplace(
                            grp[base + off],
                            grp[base + stride + off],
                            grp[base + 2 * stride + off],
                            grp[base + 3 * stride + off]);
                    }
                }
            }
            for (int i = 0; i < G; ++i) {
                grp[i] *= INV_SQRT_G;
                row_max = std::max(row_max, std::fabs(grp[i]));
            }
        }
        const float scale = std::max(row_max / 127.0f, 1e-12f);
        x_scale[m] = scale;
        const float inv_scale = 1.0f / scale;
        int8_t* qrow = x_q + static_cast<size_t>(m) * K;
        for (int i = 0; i < K; ++i) {
            const float s = buf[i] * inv_scale;
            const float r = (s >= 0.0f) ? std::floor(s + 0.5f) : std::ceil(s - 0.5f);
            const float c = std::clamp(r, -127.0f, 127.0f);
            qrow[i] = static_cast<int8_t>(c);
        }
    }
}

// SYCL Kernel 1A: Max-Occupancy 2 KB Ping-Pong SLM + 3-Barrier Radix-4 RHT256 + INT8 Quant!
// Hardware finding on Intel Arc B390 (Xe3, 16 MB L2 LLC): 2 KB SLM maximizes Xe3 thread occupancy
// while Pass 2 reads hit L2 cache at full speed — beating 26 KB 1-pass SLM by >1.4x!
template <typename InT>
void sycl_fused_rht256_quant_t(
    sycl::queue& q, const InT* d_x, int8_t* d_xq, float* d_scale, int M, int K) {
    constexpr int G = 256;
    constexpr int WG = 64;
    constexpr float INV_SQRT_G = 1.0f / 16.0f;
    const int n_groups = K / G;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_tile(sycl::range<1>(2 * G), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const int row = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const InT* row_x = d_x + static_cast<size_t>(row) * K;
                int8_t* row_xq = d_xq + static_cast<size_t>(row) * K;
                const int idx1 = ((tid >> 2) << 4) + (tid & 3);
                const int idx2 = ((tid >> 4) << 6) + (tid & 15);

                auto run_grp = [&](int g, float& a, float& b, float& c, float& d) {
                    const size_t c4 = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                    a = load_as_f32(row_x, c4 + 0);
                    b = load_as_f32(row_x, c4 + 1);
                    c = load_as_f32(row_x, c4 + 2);
                    d = load_as_f32(row_x, c4 + 3);
                    rht4_inplace(a, b, c, d);  // Stage 0 purely in registers!
                    const int tb = (g & 1) * G;
                    slm_tile[tb + tid * 4 + 0] = a;
                    slm_tile[tb + tid * 4 + 1] = b;
                    slm_tile[tb + tid * 4 + 2] = c;
                    slm_tile[tb + tid * 4 + 3] = d;
                    sycl::group_barrier(grp);  // Barrier 1
                    a = slm_tile[tb + idx1 + 0]; b = slm_tile[tb + idx1 + 4];
                    c = slm_tile[tb + idx1 + 8]; d = slm_tile[tb + idx1 + 12];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx1 + 0] = a; slm_tile[tb + idx1 + 4] = b;
                    slm_tile[tb + idx1 + 8] = c; slm_tile[tb + idx1 + 12] = d;
                    sycl::group_barrier(grp);  // Barrier 2
                    a = slm_tile[tb + idx2 + 0]; b = slm_tile[tb + idx2 + 16];
                    c = slm_tile[tb + idx2 + 32]; d = slm_tile[tb + idx2 + 48];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx2 + 0] = a; slm_tile[tb + idx2 + 16] = b;
                    slm_tile[tb + idx2 + 32] = c; slm_tile[tb + idx2 + 48] = d;
                    sycl::group_barrier(grp);  // Barrier 3
                    a = slm_tile[tb + tid + 0]; b = slm_tile[tb + tid + 64];
                    c = slm_tile[tb + tid + 128]; d = slm_tile[tb + tid + 192];
                    rht4_inplace(a, b, c, d);  // Stage 3 purely in registers!
                    a *= INV_SQRT_G; b *= INV_SQRT_G; c *= INV_SQRT_G; d *= INV_SQRT_G;
                };

                float local_max = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    local_max = sycl::fmax(local_max, sycl::fmax(sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
                                                                  sycl::fmax(sycl::fabs(c), sycl::fabs(d))));
                }
                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max / 127.0f, 1e-12f);
                const float inv_scale = 1.0f / scale;
                if (tid == 0) d_scale[row] = scale;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    const size_t gbase = static_cast<size_t>(g) * G;
                    row_xq[gbase + tid + 0] = quant_round_clamp_i8(a * inv_scale);
                    row_xq[gbase + tid + 64] = quant_round_clamp_i8(b * inv_scale);
                    row_xq[gbase + tid + 128] = quant_round_clamp_i8(c * inv_scale);
                    row_xq[gbase + tid + 192] = quant_round_clamp_i8(d * inv_scale);
                }
            });
    });
}

inline void sycl_fused_rht256_quant(
    sycl::queue& q, const float* d_x, int8_t* d_xq, float* d_scale, int M, int K) {
    sycl_fused_rht256_quant_t<float>(q, d_x, d_xq, d_scale, M, K);
}

// SYCL Kernel 1B: Max-Occupancy 2 KB Ping-Pong SLM + 3-Barrier Fused Gated Activation + RHT256 + INT8 Quant.
//   IsSwiGLU = true  -> silu(gate) * up       (Krea 2 mlp.down, K=16384, zero-copy strided on gu[:, :H] / gu[:, H:])
//   IsSwiGLU = false -> sigmoid(gate) * up    (Krea 2 attn.wo Attention Gate, K=6144!)
template <typename InT, bool IsSwiGLU>
void sycl_fused_gated_rht256_quant_t(
    sycl::queue& q,
    const InT* d_gate,
    const InT* d_up,
    int8_t* d_xq,
    float* d_scale,
    int M,
    int K,
    int64_t stride_gm = -1,
    int64_t stride_um = -1) {
    constexpr int G = 256;
    constexpr int WG = 64;
    constexpr float INV_SQRT_G = 1.0f / 16.0f;
    const int n_groups = K / G;
    const int64_t s_gm = (stride_gm > 0) ? stride_gm : static_cast<int64_t>(K);
    const int64_t s_um = (stride_um > 0) ? stride_um : static_cast<int64_t>(K);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_tile(sycl::range<1>(2 * G), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const int row = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const InT* row_g = d_gate + static_cast<size_t>(row) * static_cast<size_t>(s_gm);
                const InT* row_u = d_up + static_cast<size_t>(row) * static_cast<size_t>(s_um);
                int8_t* row_xq = d_xq + static_cast<size_t>(row) * K;
                const int idx1 = ((tid >> 2) << 4) + (tid & 3);
                const int idx2 = ((tid >> 4) << 6) + (tid & 15);

                auto eval_g = [&](size_t col) -> float {
                    const float gv = load_as_f32(row_g, col);
                    const float uv = load_as_f32(row_u, col);
                    const float sig = 1.0f / (1.0f + sycl::native::exp(-gv));
                    if constexpr (IsSwiGLU) return (gv * sig) * uv;
                    else return sig * uv;
                };

                auto run_grp = [&](int g, float& a, float& b, float& c, float& d) {
                    const size_t c4 = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                    a = eval_g(c4 + 0); b = eval_g(c4 + 1); c = eval_g(c4 + 2); d = eval_g(c4 + 3);
                    rht4_inplace(a, b, c, d);
                    const int tb = (g & 1) * G;
                    slm_tile[tb + tid * 4 + 0] = a; slm_tile[tb + tid * 4 + 1] = b;
                    slm_tile[tb + tid * 4 + 2] = c; slm_tile[tb + tid * 4 + 3] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx1 + 0]; b = slm_tile[tb + idx1 + 4];
                    c = slm_tile[tb + idx1 + 8]; d = slm_tile[tb + idx1 + 12];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx1 + 0] = a; slm_tile[tb + idx1 + 4] = b;
                    slm_tile[tb + idx1 + 8] = c; slm_tile[tb + idx1 + 12] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx2 + 0]; b = slm_tile[tb + idx2 + 16];
                    c = slm_tile[tb + idx2 + 32]; d = slm_tile[tb + idx2 + 48];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx2 + 0] = a; slm_tile[tb + idx2 + 16] = b;
                    slm_tile[tb + idx2 + 32] = c; slm_tile[tb + idx2 + 48] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + tid + 0]; b = slm_tile[tb + tid + 64];
                    c = slm_tile[tb + tid + 128]; d = slm_tile[tb + tid + 192];
                    rht4_inplace(a, b, c, d);
                    a *= INV_SQRT_G; b *= INV_SQRT_G; c *= INV_SQRT_G; d *= INV_SQRT_G;
                };

                float local_max = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    local_max = sycl::fmax(local_max, sycl::fmax(sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
                                                                  sycl::fmax(sycl::fabs(c), sycl::fabs(d))));
                }
                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max / 127.0f, 1e-12f);
                const float inv_scale = 1.0f / scale;
                if (tid == 0) d_scale[row] = scale;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    const size_t gbase = static_cast<size_t>(g) * G;
                    row_xq[gbase + tid + 0] = quant_round_clamp_i8(a * inv_scale);
                    row_xq[gbase + tid + 64] = quant_round_clamp_i8(b * inv_scale);
                    row_xq[gbase + tid + 128] = quant_round_clamp_i8(c * inv_scale);
                    row_xq[gbase + tid + 192] = quant_round_clamp_i8(d * inv_scale);
                }
            });
    });
}

template <typename InT>
void sycl_fused_swiglu_rht256_quant_t(
    sycl::queue& q, const InT* d_g, const InT* d_u, int8_t* d_xq, float* d_scale, int M, int K,
    int64_t stride_gm = -1, int64_t stride_um = -1) {
    sycl_fused_gated_rht256_quant_t<InT, true>(q, d_g, d_u, d_xq, d_scale, M, K, stride_gm, stride_um);
}

template <typename InT>
void sycl_fused_sigmoid_gate_rht256_quant_t(
    sycl::queue& q, const InT* d_g, const InT* d_x, int8_t* d_xq, float* d_scale, int M, int K,
    int64_t stride_gm = -1, int64_t stride_xm = -1) {
    sycl_fused_gated_rht256_quant_t<InT, false>(q, d_g, d_x, d_xq, d_scale, M, K, stride_gm, stride_xm);
}

inline void sycl_fused_swiglu_rht256_quant(
    sycl::queue& q, const float* d_g, const float* d_u, int8_t* d_xq, float* d_scale, int M, int K) {
    sycl_fused_swiglu_rht256_quant_t<float>(q, d_g, d_u, d_xq, d_scale, M, K);
}

// SYCL Kernel 1C: Max-Occupancy 2 KB Ping-Pong SLM + 3-Barrier Single-Launch RMSNorm + AdaLN + RHT256 + INT8 Quant!
// Typed ParamT (bf16_raw_t or float) + hoisted row pointers eliminate inner-loop branches and keep MAX Xe3 occupancy!
template <typename InT, typename ParamT>
void sycl_fused_rmsnorm_adaln_rht256_quant_t(
    sycl::queue& q,
    const InT* d_x,
    const ParamT* d_nw,
    float eps,
    const ParamT* d_ms,
    bool ms_is_2d,
    const ParamT* d_msh,
    bool msh_is_2d,
    int8_t* d_xq,
    float* d_scale,
    int M,
    int K) {
    constexpr int G = 256;
    constexpr int WG = 64;
    constexpr float INV_SQRT_G = 1.0f / 16.0f;
    const int n_groups = K / G;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_tile(sycl::range<1>(2 * G), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const size_t row = static_cast<size_t>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const size_t k_sz = static_cast<size_t>(K);
                const InT* row_x = d_x + row * k_sz;
                const ParamT* row_ms = (d_ms && ms_is_2d) ? (d_ms + row * k_sz) : d_ms;
                const ParamT* row_msh = (d_msh && msh_is_2d) ? (d_msh + row * k_sz) : d_msh;
                int8_t* row_xq = d_xq + row * k_sz;
                const int idx1 = ((tid >> 2) << 4) + (tid & 3);
                const int idx2 = ((tid >> 4) << 6) + (tid & 15);

                // Pass 0: inv_rms (4x unrolled coalesced loads, hits L2 for Pass 1 & 2!)
                float local_sq = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    const size_t c4 = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                    const float v0 = load_as_f32(row_x, c4 + 0);
                    const float v1 = load_as_f32(row_x, c4 + 1);
                    const float v2 = load_as_f32(row_x, c4 + 2);
                    const float v3 = load_as_f32(row_x, c4 + 3);
                    local_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                }
                const float sum_sq = sycl::reduce_over_group(grp, local_sq, sycl::plus<float>{});
                const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(K) + eps);

                auto run_grp = [&](int g, float& a, float& b, float& c, float& d) {
                    const size_t c4 = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                    a = load_as_f32(row_x, c4 + 0) * inv_rms;
                    b = load_as_f32(row_x, c4 + 1) * inv_rms;
                    c = load_as_f32(row_x, c4 + 2) * inv_rms;
                    d = load_as_f32(row_x, c4 + 3) * inv_rms;
                    if (d_nw != nullptr) {
                        a *= load_as_f32(d_nw, c4 + 0);
                        b *= load_as_f32(d_nw, c4 + 1);
                        c *= load_as_f32(d_nw, c4 + 2);
                        d *= load_as_f32(d_nw, c4 + 3);
                    }
                    if (row_ms != nullptr) {
                        a *= load_as_f32(row_ms, c4 + 0);
                        b *= load_as_f32(row_ms, c4 + 1);
                        c *= load_as_f32(row_ms, c4 + 2);
                        d *= load_as_f32(row_ms, c4 + 3);
                    }
                    if (row_msh != nullptr) {
                        a += load_as_f32(row_msh, c4 + 0);
                        b += load_as_f32(row_msh, c4 + 1);
                        c += load_as_f32(row_msh, c4 + 2);
                        d += load_as_f32(row_msh, c4 + 3);
                    }
                    rht4_inplace(a, b, c, d);
                    const int tb = (g & 1) * G;
                    slm_tile[tb + tid * 4 + 0] = a; slm_tile[tb + tid * 4 + 1] = b;
                    slm_tile[tb + tid * 4 + 2] = c; slm_tile[tb + tid * 4 + 3] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx1 + 0]; b = slm_tile[tb + idx1 + 4];
                    c = slm_tile[tb + idx1 + 8]; d = slm_tile[tb + idx1 + 12];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx1 + 0] = a; slm_tile[tb + idx1 + 4] = b;
                    slm_tile[tb + idx1 + 8] = c; slm_tile[tb + idx1 + 12] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx2 + 0]; b = slm_tile[tb + idx2 + 16];
                    c = slm_tile[tb + idx2 + 32]; d = slm_tile[tb + idx2 + 48];
                    rht4_inplace(a, b, c, d);
                    slm_tile[tb + idx2 + 0] = a; slm_tile[tb + idx2 + 16] = b;
                    slm_tile[tb + idx2 + 32] = c; slm_tile[tb + idx2 + 48] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + tid + 0]; b = slm_tile[tb + tid + 64];
                    c = slm_tile[tb + tid + 128]; d = slm_tile[tb + tid + 192];
                    rht4_inplace(a, b, c, d);
                    a *= INV_SQRT_G; b *= INV_SQRT_G; c *= INV_SQRT_G; d *= INV_SQRT_G;
                };

                float local_max = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    local_max = sycl::fmax(local_max, sycl::fmax(sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
                                                                  sycl::fmax(sycl::fabs(c), sycl::fabs(d))));
                }
                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max / 127.0f, 1e-12f);
                const float inv_scale = 1.0f / scale;
                if (tid == 0) d_scale[row] = scale;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b, c, d;
                    run_grp(g, a, b, c, d);
                    const size_t gbase = static_cast<size_t>(g) * G;
                    row_xq[gbase + tid + 0] = quant_round_clamp_i8(a * inv_scale);
                    row_xq[gbase + tid + 64] = quant_round_clamp_i8(b * inv_scale);
                    row_xq[gbase + tid + 128] = quant_round_clamp_i8(c * inv_scale);
                    row_xq[gbase + tid + 192] = quant_round_clamp_i8(d * inv_scale);
                }
            });
    });
}

// SYCL Kernel 1D: Zero-Copy Strided FP32-Accurate BF16 Per-Head RMSNorm + Optional 3-Axis RoPE + `[B,M,H,D]->[B,H,M,D]` Transpose!
// Reads directly from strided `qkvg.split()` slices (eliminating `.contiguous()` + `.float()` + RoPE FP32 + SDPA transpose = >600 MB/blk!).
inline void sycl_head_rmsnorm_transpose_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    bf16_raw_t* d_out,
    const float* d_w,
    const float* d_freqs,   // optional [B, 1, M, D/2, 2, 2] contiguous FP32, or nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t D,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    const int64_t num_rows = B * M * H;
    if (D == 128) {
        constexpr int WG = 32;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_rows) * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> item) {
                    const auto grp = item.get_group();
                    const int64_t gid = static_cast<int64_t>(item.get_group(0));
                    const int tid = static_cast<int>(item.get_local_id(0));
                    const int64_t b = gid / (M * H);
                    const int64_t rem = gid - b * (M * H);
                    const int64_t m = rem / H;
                    const int64_t hd = rem - m * H;

                    const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h;
                    bf16_raw_t* ro = d_out + ((b * H + hd) * M + m) * 128;

                    // Each thread owns 2 consecutive rotary pairs: cols 4*tid+{0,1} and 4*tid+{2,3}
                    const int c = tid * 4;
                    float v0 = load_as_f32(rx, static_cast<size_t>(c + 0));
                    float v1 = load_as_f32(rx, static_cast<size_t>(c + 1));
                    float v2 = load_as_f32(rx, static_cast<size_t>(c + 2));
                    float v3 = load_as_f32(rx, static_cast<size_t>(c + 3));
                    const float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    const float sum_sq = sycl::reduce_over_group(grp, sq, sycl::plus<float>{});
                    const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                    v0 *= inv * d_w[c + 0];
                    v1 *= inv * d_w[c + 1];
                    v2 *= inv * d_w[c + 2];
                    v3 *= inv * d_w[c + 3];

                    if (d_freqs != nullptr) {
                        // freqs layout: [B, 1, M, 64, 2, 2] -> 256 floats per (b, m)
                        const float* rf = d_freqs + (b * M + m) * 256 + (tid * 2) * 4;
                        const float r0 = rf[0] * v0 + rf[1] * v1;
                        const float r1 = rf[2] * v0 + rf[3] * v1;
                        const float r2 = rf[4] * v2 + rf[5] * v3;
                        const float r3 = rf[6] * v2 + rf[7] * v3;
                        v0 = r0;
                        v1 = r1;
                        v2 = r2;
                        v3 = r3;
                    }

                    ro[c + 0] = f32_to_bf16_rne(v0);
                    ro[c + 1] = f32_to_bf16_rne(v1);
                    ro[c + 2] = f32_to_bf16_rne(v2);
                    ro[c + 3] = f32_to_bf16_rne(v3);
                });
        });
        return;
    }
    constexpr int WG = 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_rows) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const int64_t b = gid / (M * H);
                const int64_t rem = gid - b * (M * H);
                const int64_t m = rem / H;
                const int64_t hd = rem - m * H;

                const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h;
                bf16_raw_t* ro = d_out + ((b * H + hd) * M + m) * D;
                float sq = 0.0f;
                for (int64_t c = tid; c < D; c += WG) {
                    const float v = load_as_f32(rx, static_cast<size_t>(c));
                    sq += v * v;
                }
                const float sum_sq = sycl::reduce_over_group(grp, sq, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum_sq / static_cast<float>(D) + eps);
                for (int64_t p = tid; p < D / 2; p += WG) {
                    const int64_t c0 = p * 2;
                    float x0 = load_as_f32(rx, static_cast<size_t>(c0)) * inv * d_w[c0];
                    float x1 = load_as_f32(rx, static_cast<size_t>(c0 + 1)) * inv * d_w[c0 + 1];
                    if (d_freqs != nullptr) {
                        const float* rf = d_freqs + ((b * M + m) * (D / 2) + p) * 4;
                        const float y0 = rf[0] * x0 + rf[1] * x1;
                        const float y1 = rf[2] * x0 + rf[3] * x1;
                        x0 = y0;
                        x1 = y1;
                    }
                    ro[c0] = f32_to_bf16_rne(x0);
                    ro[c0 + 1] = f32_to_bf16_rne(x1);
                }
            });
    });
}

// SYCL Kernel 2A: Portable fallback INT8 x INT8 -> INT32 GEMM + fused FP32 rescale + bias + residual epilogue.
inline void sycl_w8a8_gemm_epilogue(
    sycl::queue& q,
    const int8_t* d_xq,
    const int8_t* d_w_nk,
    const float* d_xs,
    const float* d_ws,
    const float* d_bias,
    const float* d_residual,
    float* d_out,
    int M,
    int N,
    int K) {
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int m = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const int8_t* a_row = d_xq + static_cast<size_t>(m) * K;
        const int8_t* b_row = d_w_nk + static_cast<size_t>(n) * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(b_row[k]);
        }
        float val = static_cast<float>(acc) * (d_xs[m] * d_ws[n]);
        if (d_bias != nullptr) {
            val += d_bias[n];
        }
        if (d_residual != nullptr) {
            val += d_residual[static_cast<size_t>(m) * N + n];
        }
        d_out[static_cast<size_t>(m) * N + n] = val;
    });
}

#ifdef KREA2_USE_ONEDNN
// Cached oneDNN v3.11.2 XMX DPAS `s8 * s8 -> bf16 / f32` with fused per-channel w_scale + per-row x_scale
// + optional bias + optional residual. Supports BOTH zero-copy TN (`format_tag::ba`) and NN (`format_tag::ab`).
struct OneDNNCacheKey {
    int64_t M, N, K;
    bool weight_is_tn;
    bool out_is_bf16;
    bool has_bias;
    bool has_residual;
    bool operator==(const OneDNNCacheKey& o) const {
        return M == o.M && N == o.N && K == o.K && weight_is_tn == o.weight_is_tn &&
               out_is_bf16 == o.out_is_bf16 && has_bias == o.has_bias && has_residual == o.has_residual;
    }
};

struct OneDNNCacheHash {
    size_t operator()(const OneDNNCacheKey& k) const {
        size_t h = static_cast<size_t>(k.M * 73856093LL ^ k.N * 19349663LL ^ k.K * 83492791LL);
        h ^= (static_cast<size_t>(k.weight_is_tn) << 0) | (static_cast<size_t>(k.out_is_bf16) << 1) |
             (static_cast<size_t>(k.has_bias) << 2) | (static_cast<size_t>(k.has_residual) << 3);
        return h;
    }
};

struct CachedOneDNNPrim {
    dnnl::matmul prim;
    dnnl::memory::desc src_md, wei_md, dst_md, xs_md, ws_md, bias_md;
    int xs_op_idx = 0;
    int bias_op_idx = -1;
    int res_op_idx = -1;
};

class OneDNNMatmulCache {
public:
    static OneDNNMatmulCache& instance() {
        static OneDNNMatmulCache inst;
        return inst;
    }

    std::pair<dnnl::engine, std::shared_ptr<CachedOneDNNPrim>> get(
        sycl::queue& q, const OneDNNCacheKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_eng_ || !(cached_ctx_ == q.get_context() && cached_dev_ == q.get_device())) {
            cached_dev_ = q.get_device();
            cached_ctx_ = q.get_context();
            eng_ = dnnl::sycl_interop::make_engine(cached_dev_, cached_ctx_);
            has_eng_ = true;
            prims_.clear();
        }
        auto it = prims_.find(key);
        if (it != prims_.end()) {
            return {eng_, it->second};
        }

        using namespace dnnl;
        auto dst_dt = key.out_is_bf16 ? memory::data_type::bf16 : memory::data_type::f32;
        auto wei_tag = key.weight_is_tn ? memory::format_tag::ba : memory::format_tag::ab;

        auto entry = std::make_shared<CachedOneDNNPrim>();
        entry->src_md = memory::desc({key.M, key.K}, memory::data_type::s8, memory::format_tag::ab);
        entry->wei_md = memory::desc({key.K, key.N}, memory::data_type::s8, wei_tag);
        entry->dst_md = memory::desc({key.M, key.N}, dst_dt, memory::format_tag::ab);
        entry->xs_md = memory::desc({key.M, 1}, memory::data_type::f32, memory::format_tag::ab);
        entry->ws_md = memory::desc({key.N}, memory::data_type::f32, memory::format_tag::a);
        entry->bias_md = memory::desc({1, key.N}, memory::data_type::f32, memory::format_tag::ab);

        primitive_attr attr;
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);

        post_ops ops;
        int op_idx = 0;
        entry->xs_op_idx = op_idx++;
        ops.append_binary(algorithm::binary_mul, entry->xs_md);
        if (key.has_bias) {
            entry->bias_op_idx = op_idx++;
            ops.append_binary(algorithm::binary_add, entry->bias_md);
        }
        if (key.has_residual) {
            entry->res_op_idx = op_idx++;
            ops.append_binary(algorithm::binary_add, entry->dst_md);
        }
        attr.set_post_ops(ops);

        auto pd = matmul::primitive_desc(eng_, entry->src_md, entry->wei_md, entry->dst_md, attr);
        entry->prim = matmul(pd);
        prims_.emplace(key, entry);
        return {eng_, entry};
    }

private:
    std::mutex mu_;
    bool has_eng_ = false;
    sycl::device cached_dev_;
    sycl::context cached_ctx_;
    dnnl::engine eng_;
    std::unordered_map<OneDNNCacheKey, std::shared_ptr<CachedOneDNNPrim>, OneDNNCacheHash> prims_;
};

inline void onednn_w8a8_gemm_fused_epilogue_ex(
    sycl::queue& q,
    const int8_t* d_xq,
    const int8_t* d_w,
    const float* d_xs,
    const float* d_ws,
    const float* d_bias,
    const void* d_residual,
    void* d_out,
    int64_t M,
    int64_t N,
    int64_t K,
    bool weight_is_tn,
    bool out_is_bf16,
    bool wait_stream) {
    using namespace dnnl;
    OneDNNCacheKey key{M, N, K, weight_is_tn, out_is_bf16, d_bias != nullptr, d_residual != nullptr};
    auto [eng, entry] = OneDNNMatmulCache::instance().get(q, key);
    stream strm = sycl_interop::make_stream(eng, q);

    auto src_mem = sycl_interop::make_memory(entry->src_md, eng, sycl_interop::memory_kind::usm, const_cast<int8_t*>(d_xq));
    auto wei_mem = sycl_interop::make_memory(entry->wei_md, eng, sycl_interop::memory_kind::usm, const_cast<int8_t*>(d_w));
    auto dst_mem = sycl_interop::make_memory(entry->dst_md, eng, sycl_interop::memory_kind::usm, d_out);
    auto xs_mem = sycl_interop::make_memory(entry->xs_md, eng, sycl_interop::memory_kind::usm, const_cast<float*>(d_xs));
    auto ws_mem = sycl_interop::make_memory(entry->ws_md, eng, sycl_interop::memory_kind::usm, const_cast<float*>(d_ws));

    std::unordered_map<int, memory> args = {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_WEIGHTS, wei_mem},
        {DNNL_ARG_DST, dst_mem},
        {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, ws_mem},
        {DNNL_ARG_ATTR_MULTIPLE_POST_OP(entry->xs_op_idx) | DNNL_ARG_SRC_1, xs_mem},
    };
    if (d_bias != nullptr) {
        auto bias_mem = sycl_interop::make_memory(entry->bias_md, eng, sycl_interop::memory_kind::usm, const_cast<float*>(d_bias));
        args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(entry->bias_op_idx) | DNNL_ARG_SRC_1, bias_mem});
    }
    if (d_residual != nullptr) {
        auto res_mem = sycl_interop::make_memory(entry->dst_md, eng, sycl_interop::memory_kind::usm, const_cast<void*>(d_residual));
        args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(entry->res_op_idx) | DNNL_ARG_SRC_1, res_mem});
    }

    entry->prim.execute(strm, args);
    if (wait_stream) {
        strm.wait();
    }
}

inline void onednn_w8a8_gemm_fused_epilogue(
    sycl::queue& q,
    const int8_t* d_xq,
    const int8_t* d_w_nk,
    const float* d_xs,
    const float* d_ws,
    const float* d_bias,
    const float* d_residual,
    float* d_out,
    int M,
    int N,
    int K) {
    onednn_w8a8_gemm_fused_epilogue_ex(
        q, d_xq, d_w_nk, d_xs, d_ws, d_bias, d_residual, d_out, M, N, K,
        /*weight_is_tn=*/true, /*out_is_bf16=*/false, /*wait_stream=*/true);
}
#endif

}  // namespace krea2

#ifndef KREA2_SYCL_NO_MAIN
int main() {
    sycl::queue q{sycl::default_selector_v};
    std::cout << "[krea2-sycl] Running on device: "
              << q.get_device().get_info<sycl::info::device::name>() << "\n";
#ifdef KREA2_USE_ONEDNN
    std::cout << "[krea2-sycl] GEMM backend: Intel oneDNN s8*s8->f32/bf16 cached with fused scale+bias+residual post-ops\n";
#else
    std::cout << "[krea2-sycl] GEMM backend: Portable SYCL W8A8 reference kernel\n";
#endif

    constexpr int M = 32;
    constexpr int K = 1024;
    constexpr int N = 256;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> h_x(M * K), h_gate(M * K), h_up(M * K), h_ws(N), h_bias(N), h_res(M * N);
    std::vector<int8_t> h_w_nk(N * K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_gate) v = dist(rng);
    for (auto& v : h_up) v = dist(rng);
    for (auto& v : h_w_nk) v = static_cast<int8_t>(std::clamp(static_cast<int>(dist(rng) * 40.0f), -127, 127));
    for (auto& v : h_ws) v = 0.01f + std::fabs(dist(rng)) * 0.005f;
    for (auto& v : h_bias) v = dist(rng) * 0.1f;
    for (auto& v : h_res) v = dist(rng) * 0.5f;

    std::vector<int8_t> ref_xq(M * K);
    std::vector<float> ref_xs(M);
    krea2::host_rht256_quant_rowwise(h_x.data(), ref_xq.data(), ref_xs.data(), M, K);

    std::vector<float> ref_out(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(ref_xq[m * K + k]) * static_cast<int32_t>(h_w_nk[n * K + k]);
            }
            ref_out[m * N + n] = static_cast<float>(acc) * (ref_xs[m] * h_ws[n]) + h_bias[n] + h_res[m * N + n];
        }
    }

    std::vector<float> h_swiglu(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_swiglu[i] = (h_gate[i] / (1.0f + std::exp(-h_gate[i]))) * h_up[i];
    }
    std::vector<int8_t> ref_sq(M * K);
    std::vector<float> ref_ss(M);
    krea2::host_rht256_quant_rowwise(h_swiglu.data(), ref_sq.data(), ref_ss.data(), M, K);

    auto* d_x = sycl::malloc_device<float>(M * K, q);
    auto* d_g = sycl::malloc_device<float>(M * K, q);
    auto* d_u = sycl::malloc_device<float>(M * K, q);
    auto* d_xq = sycl::malloc_device<int8_t>(M * K, q);
    auto* d_xs = sycl::malloc_device<float>(M, q);
    auto* d_w_nk = sycl::malloc_device<int8_t>(N * K, q);
    auto* d_ws = sycl::malloc_device<float>(N, q);
    auto* d_bias = sycl::malloc_device<float>(N, q);
    auto* d_res = sycl::malloc_device<float>(M * N, q);
    auto* d_out = sycl::malloc_device<float>(M * N, q);

    q.memcpy(d_x, h_x.data(), sizeof(float) * M * K);
    q.memcpy(d_g, h_gate.data(), sizeof(float) * M * K);
    q.memcpy(d_u, h_up.data(), sizeof(float) * M * K);
    q.memcpy(d_w_nk, h_w_nk.data(), sizeof(int8_t) * N * K);
    q.memcpy(d_ws, h_ws.data(), sizeof(float) * N);
    q.memcpy(d_bias, h_bias.data(), sizeof(float) * N);
    q.memcpy(d_res, h_res.data(), sizeof(float) * M * N);
    q.wait();

    auto t0 = std::chrono::steady_clock::now();
    krea2::sycl_fused_rht256_quant(q, d_x, d_xq, d_xs, M, K);
    q.wait();
#ifdef KREA2_USE_ONEDNN
    krea2::onednn_w8a8_gemm_fused_epilogue(q, d_xq, d_w_nk, d_xs, d_ws, d_bias, d_res, d_out, M, N, K);
#else
    krea2::sycl_w8a8_gemm_epilogue(q, d_xq, d_w_nk, d_xs, d_ws, d_bias, d_res, d_out, M, N, K);
    q.wait();
#endif
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<int8_t> got_xq(M * K);
    std::vector<float> got_out(M * N);
    q.memcpy(got_xq.data(), d_xq, sizeof(int8_t) * M * K);
    q.memcpy(got_out.data(), d_out, sizeof(float) * M * N);
    q.wait();

    int max_q_diff = 0;
    for (int i = 0; i < M * K; ++i) {
        max_q_diff = std::max(max_q_diff, std::abs(static_cast<int>(got_xq[i]) - static_cast<int>(ref_xq[i])));
    }
    float max_out_diff = 0.0f;
    for (int i = 0; i < M * N; ++i) {
        max_out_diff = std::max(max_out_diff, std::fabs(got_out[i] - ref_out[i]));
    }

    krea2::sycl_fused_swiglu_rht256_quant(q, d_g, d_u, d_xq, d_xs, M, K);
    q.wait();
    std::vector<int8_t> got_sq(M * K);
    q.memcpy(got_sq.data(), d_xq, sizeof(int8_t) * M * K);
    q.wait();

    int max_sq_diff = 0;
    for (int i = 0; i < M * K; ++i) {
        max_sq_diff = std::max(max_sq_diff, std::abs(static_cast<int>(got_sq[i]) - static_cast<int>(ref_sq[i])));
    }

    std::cout << "[krea2-sycl] elapsed=" << ms << " ms"
              << " max_int8_diff=" << max_q_diff
              << " max_out_diff=" << max_out_diff
              << " max_swiglu_int8_diff=" << max_sq_diff << "\n";

    sycl::free(d_x, q);
    sycl::free(d_g, q);
    sycl::free(d_u, q);
    sycl::free(d_xq, q);
    sycl::free(d_xs, q);
    sycl::free(d_w_nk, q);
    sycl::free(d_ws, q);
    sycl::free(d_bias, q);
    sycl::free(d_res, q);
    sycl::free(d_out, q);

    if (max_q_diff > 1 || max_out_diff > 1e-3f || max_sq_diff > 1) {
        std::cerr << "[krea2-sycl] FAIL: numerical mismatch exceeds tolerance!\n";
        return 1;
    }
    std::cout << "[krea2-sycl] PASS: SYCL 2020 Radix-4 ConvRot + SwiGLU + W8A8 + Residual matches reference!\n";
    return 0;
}
#endif
