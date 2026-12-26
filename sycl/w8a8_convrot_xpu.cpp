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
#include <sycl/ext/intel/math/imf_rounding_math.hpp>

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

inline void load_bf16x4_as_f32(const bf16_raw_t* ptr, float& a, float& b, float& c, float& d) {
    const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(ptr);
    a = sycl::bit_cast<float>((v.x() & 0xFFFFu) << 16);
    b = sycl::bit_cast<float>(v.x() & 0xFFFF0000u);
    c = sycl::bit_cast<float>((v.y() & 0xFFFFu) << 16);
    d = sycl::bit_cast<float>(v.y() & 0xFFFF0000u);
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
                    if constexpr (std::is_same_v<InT, bf16_raw_t>) {
                        load_bf16x4_as_f32(row_x + c4, a, b, c, d);
                    } else {
                        a = load_as_f32(row_x, c4 + 0);
                        b = load_as_f32(row_x, c4 + 1);
                        c = load_as_f32(row_x, c4 + 2);
                        d = load_as_f32(row_x, c4 + 3);
                    }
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
//   SwiGLU      -> silu(first) * second               (Krea 2 mlp.down, [gate | up])
//   SigmoidGate -> sigmoid(first) * second            (Krea 2 attn.wo Attention Gate)
//   SiTU        -> 25*tanh(first/25) * 4*tanh(second/4)*sigmoid(second)  (MOSS-Image ffn_down, [hidden | gate])
enum class GatedActKind { SwiGLU, SigmoidGate, SiTU };

inline float eval_situ_safe(float h, float g) {
    // Overflow-safe sigmoid & tanh even for +-1e4 extremes (matches comfy_kitchen _activations.py contract)
    const float sig = (g >= 0.0f) ? (1.0f / (1.0f + sycl::native::exp(-g)))
                                  : (sycl::native::exp(g) / (1.0f + sycl::native::exp(g)));
    return (25.0f * sycl::tanh(h * 0.04f)) * ((4.0f * sycl::tanh(g * 0.25f)) * sig);
}

template <typename InT, GatedActKind ActKind>
void sycl_fused_gated_rht256_quant_t(
    sycl::queue& q,
    const InT* d_first,
    const InT* d_second,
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
                const InT* row_g = d_first + static_cast<size_t>(row) * static_cast<size_t>(s_gm);
                const InT* row_u = d_second + static_cast<size_t>(row) * static_cast<size_t>(s_um);
                int8_t* row_xq = d_xq + static_cast<size_t>(row) * K;
                const int idx1 = ((tid >> 2) << 4) + (tid & 3);
                const int idx2 = ((tid >> 4) << 6) + (tid & 15);

                auto eval_pair = [](float x0, float x1) -> float {
                    if constexpr (ActKind == GatedActKind::SiTU) {
                        return eval_situ_safe(x0, x1);
                    } else {
                        const float sig = 1.0f / (1.0f + sycl::native::exp(-x0));
                        if constexpr (ActKind == GatedActKind::SwiGLU) return (x0 * sig) * x1;
                        else return sig * x1;
                    }
                };

                auto run_grp = [&](int g, float& a, float& b, float& c, float& d) {
                    const size_t c4 = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                    if constexpr (std::is_same_v<InT, bf16_raw_t>) {
                        float g0, g1, g2, g3, u0, u1, u2, u3;
                        load_bf16x4_as_f32(row_g + c4, g0, g1, g2, g3);
                        load_bf16x4_as_f32(row_u + c4, u0, u1, u2, u3);
                        a = eval_pair(g0, u0);
                        b = eval_pair(g1, u1);
                        c = eval_pair(g2, u2);
                        d = eval_pair(g3, u3);
                    } else {
                        a = eval_pair(load_as_f32(row_g, c4 + 0), load_as_f32(row_u, c4 + 0));
                        b = eval_pair(load_as_f32(row_g, c4 + 1), load_as_f32(row_u, c4 + 1));
                        c = eval_pair(load_as_f32(row_g, c4 + 2), load_as_f32(row_u, c4 + 2));
                        d = eval_pair(load_as_f32(row_g, c4 + 3), load_as_f32(row_u, c4 + 3));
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

template <typename InT>
void sycl_fused_swiglu_rht256_quant_t(
    sycl::queue& q, const InT* d_g, const InT* d_u, int8_t* d_xq, float* d_scale, int M, int K,
    int64_t stride_gm = -1, int64_t stride_um = -1) {
    sycl_fused_gated_rht256_quant_t<InT, GatedActKind::SwiGLU>(q, d_g, d_u, d_xq, d_scale, M, K, stride_gm, stride_um);
}

template <typename InT>
void sycl_fused_sigmoid_gate_rht256_quant_t(
    sycl::queue& q, const InT* d_g, const InT* d_x, int8_t* d_xq, float* d_scale, int M, int K,
    int64_t stride_gm = -1, int64_t stride_xm = -1) {
    sycl_fused_gated_rht256_quant_t<InT, GatedActKind::SigmoidGate>(q, d_g, d_x, d_xq, d_scale, M, K, stride_gm, stride_xm);
}

template <typename InT>
void sycl_fused_situ_rht256_quant_t(
    sycl::queue& q, const InT* d_hidden, const InT* d_gate, int8_t* d_xq, float* d_scale, int M, int K,
    int64_t stride_hm = -1, int64_t stride_gm = -1) {
    sycl_fused_gated_rht256_quant_t<InT, GatedActKind::SiTU>(q, d_hidden, d_gate, d_xq, d_scale, M, K, stride_hm, stride_gm);
}

inline void sycl_fused_swiglu_rht256_quant(
    sycl::queue& q, const float* d_g, const float* d_u, int8_t* d_xq, float* d_scale, int M, int K) {
    sycl_fused_swiglu_rht256_quant_t<float>(q, d_g, d_u, d_xq, d_scale, M, K);
}

// SYCL Kernel 1B-BHM: Zero-Copy [B, H, M, 128] SDPA output + strided [B, M, H*128] gate -> sigmoid(gate)*attn + RHT256!
// Built on our Xe3-optimal 2 KB Ping-Pong SLM engine (0 register spill). Eliminates the entire
// `attn_out.transpose(1, 2).reshape(B, M, D)` 152 MB/blk copy (~1.95 ms/blk @ M=6232 + 76 MB VRAM!).
template <bool HasGate>
inline void sycl_fused_bhm_rht256_quant_bf16_impl(
    sycl::queue& q,
    const bf16_raw_t* d_gate,   // [B, M, H*128], row stride s_gm, batch stride s_gb (unused when !HasGate)
    const bf16_raw_t* d_attn,   // [B, H, M, 128] contiguous (H = K / 128)
    int8_t* d_xq,               // [B*M, K] contiguous
    float* d_scale,             // [B*M] contiguous
    int B,
    int M,
    int K,
    int64_t s_gb,
    int64_t s_gm) {
    constexpr int G = 256;
    constexpr int WG = 64;
    constexpr float INV_SQRT_G = 1.0f / 16.0f;
    const int n_groups = K / G;
    const int64_t H = K / 128;
    const int64_t m64 = M;
    const int total_rows = B * M;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_tile(sycl::range<1>(2 * G), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const int grow = static_cast<int>(item.get_group(0));
                const int b = grow / M;
                const int m = grow - b * M;
                const int tid = static_cast<int>(item.get_local_id(0));
                const bf16_raw_t* row_g = HasGate
                    ? (d_gate + static_cast<size_t>(b) * static_cast<size_t>(s_gb)
                              + static_cast<size_t>(m) * static_cast<size_t>(s_gm))
                    : nullptr;
                const bf16_raw_t* attn_b = d_attn + static_cast<size_t>(b) * static_cast<size_t>(H * m64 * 128);
                int8_t* row_xq = d_xq + static_cast<size_t>(grow) * K;
                const int idx1 = ((tid >> 2) << 4) + (tid & 3);
                const int idx2 = ((tid >> 4) << 6) + (tid & 15);
                // Each G=256 group spans 2 heads of 128: tid 0..31 -> head 2*g, tid 32..63 -> head 2*g+1
                const int head_sub = tid >> 5;
                const int col_in_h = (tid & 31) * 4;

                auto run_grp = [&](int g, float& a, float& b_v, float& c, float& d) {
                    const int64_t head_idx = static_cast<int64_t>(g * 2 + head_sub);
                    const bf16_raw_t* aptr = attn_b + (head_idx * m64 + m) * 128 + col_in_h;
                    float u0, u1, u2, u3;
                    load_bf16x4_as_f32(aptr, u0, u1, u2, u3);
                    if constexpr (HasGate) {
                        const size_t goff = static_cast<size_t>(g) * G + static_cast<size_t>(tid) * 4;
                        float g0, g1, g2, g3;
                        load_bf16x4_as_f32(row_g + goff, g0, g1, g2, g3);
                        a = (1.0f / (1.0f + sycl::native::exp(-g0))) * u0;
                        b_v = (1.0f / (1.0f + sycl::native::exp(-g1))) * u1;
                        c = (1.0f / (1.0f + sycl::native::exp(-g2))) * u2;
                        d = (1.0f / (1.0f + sycl::native::exp(-g3))) * u3;
                    } else {
                        a = u0; b_v = u1; c = u2; d = u3;
                    }
                    rht4_inplace(a, b_v, c, d);
                    const int tb = (g & 1) * G;
                    slm_tile[tb + tid * 4 + 0] = a; slm_tile[tb + tid * 4 + 1] = b_v;
                    slm_tile[tb + tid * 4 + 2] = c; slm_tile[tb + tid * 4 + 3] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx1 + 0]; b_v = slm_tile[tb + idx1 + 4];
                    c = slm_tile[tb + idx1 + 8]; d = slm_tile[tb + idx1 + 12];
                    rht4_inplace(a, b_v, c, d);
                    slm_tile[tb + idx1 + 0] = a; slm_tile[tb + idx1 + 4] = b_v;
                    slm_tile[tb + idx1 + 8] = c; slm_tile[tb + idx1 + 12] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + idx2 + 0]; b_v = slm_tile[tb + idx2 + 16];
                    c = slm_tile[tb + idx2 + 32]; d = slm_tile[tb + idx2 + 48];
                    rht4_inplace(a, b_v, c, d);
                    slm_tile[tb + idx2 + 0] = a; slm_tile[tb + idx2 + 16] = b_v;
                    slm_tile[tb + idx2 + 32] = c; slm_tile[tb + idx2 + 48] = d;
                    sycl::group_barrier(grp);
                    a = slm_tile[tb + tid + 0]; b_v = slm_tile[tb + tid + 64];
                    c = slm_tile[tb + tid + 128]; d = slm_tile[tb + tid + 192];
                    rht4_inplace(a, b_v, c, d);
                    a *= INV_SQRT_G; b_v *= INV_SQRT_G; c *= INV_SQRT_G; d *= INV_SQRT_G;
                };

                float local_max = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b_v, c, d;
                    run_grp(g, a, b_v, c, d);
                    local_max = sycl::fmax(local_max, sycl::fmax(sycl::fmax(sycl::fabs(a), sycl::fabs(b_v)),
                                                                  sycl::fmax(sycl::fabs(c), sycl::fabs(d))));
                }
                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max / 127.0f, 1e-12f);
                const float inv_scale = 1.0f / scale;
                if (tid == 0) d_scale[grow] = scale;
                for (int g = 0; g < n_groups; ++g) {
                    float a, b_v, c, d;
                    run_grp(g, a, b_v, c, d);
                    const size_t gbase = static_cast<size_t>(g) * G;
                    row_xq[gbase + tid + 0] = quant_round_clamp_i8(a * inv_scale);
                    row_xq[gbase + tid + 64] = quant_round_clamp_i8(b_v * inv_scale);
                    row_xq[gbase + tid + 128] = quant_round_clamp_i8(c * inv_scale);
                    row_xq[gbase + tid + 192] = quant_round_clamp_i8(d * inv_scale);
                }
            });
    });
}

inline void sycl_fused_sigmoid_gate_bhm_rht256_quant_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_gate,
    const bf16_raw_t* d_attn,
    int8_t* d_xq,
    float* d_scale,
    int B, int M, int K,
    int64_t s_gb, int64_t s_gm) {
    sycl_fused_bhm_rht256_quant_bf16_impl<true>(q, d_gate, d_attn, d_xq, d_scale, B, M, K, s_gb, s_gm);
}

inline void sycl_fused_bhm_rht256_quant_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_attn,
    int8_t* d_xq,
    float* d_scale,
    int B, int M, int K) {
    sycl_fused_bhm_rht256_quant_bf16_impl<false>(q, nullptr, d_attn, d_xq, d_scale, B, M, K, 0, 0);
}

// SYCL Kernel 1E: Vectorized zero-copy strided [B, M, H, D] -> contiguous [B, H, M, D] BF16 transpose (for V!).
// Making V contiguous before oneDNN Graph SDPA cuts SDPA time by ~3.1 ms/blk at M=6232 while costing <0.15 ms!
inline void sycl_transpose_bmd_to_bhm_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    bf16_raw_t* d_out,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t D,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    const int64_t num_rows = B * M * H;
    if (D == 128) {
        constexpr int WG = 32;  // 32 threads x 4 bf16 (64-bit) = 128 bf16 per head
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_rows) * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> item) {
                    const int64_t gid = static_cast<int64_t>(item.get_group(0));
                    const int tid = static_cast<int>(item.get_local_id(0));
                    const int64_t b = gid / (M * H);
                    const int64_t rem = gid - b * (M * H);
                    const int64_t m = rem / H;
                    const int64_t hd = rem - m * H;
                    const auto* src = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(
                        d_x + b * stride_b + m * stride_m + hd * stride_h + tid * 4);
                    auto* dst = reinterpret_cast<sycl::vec<uint32_t, 2>*>(
                        d_out + ((b * H + hd) * M + m) * 128 + tid * 4);
                    *dst = *src;
                });
        });
        return;
    }
    const int64_t total = num_rows * D;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> idx) {
        const int64_t i = static_cast<int64_t>(idx[0]);
        const int64_t d = i % D;
        const int64_t rem0 = i / D;
        const int64_t hd = rem0 % H;
        const int64_t rem1 = rem0 / H;
        const int64_t m = rem1 % M;
        const int64_t b = rem1 / M;
        d_out[((b * H + hd) * M + m) * D + d] = d_x[b * stride_b + m * stride_m + hd * stride_h + d];
    });
}

// SYCL Kernel 1E-T2D: Bank-conflict-free 64x64 SLM vectorized 2D INT8 transpose ([R, C] -> [C, R]).
// Replaces PyTorch XPU's 24 GB/s strided copy (8.37 ms) with ~100 GB/s (~2.0 ms, 4x faster!) for mlp_down NN!
inline void sycl_transpose_2d_i8(
    sycl::queue& q, const int8_t* d_in, int8_t* d_out, int64_t R, int64_t C) {
    if (R % 64 == 0 && C % 64 == 0) {
        constexpr int WG = 256;
        const int64_t nb_r = R / 64;
        const int64_t nb_c = C / 64;
        const int64_t total_wg = nb_r * nb_c;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1> slm(sycl::range<1>(64 * 68), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> item) {
                    const auto grp = item.get_group();
                    const int64_t gid = static_cast<int64_t>(item.get_group(0));
                    const int tid = static_cast<int>(item.get_local_id(0));
                    const int lx = tid & 15;
                    const int ly = tid >> 4;
                    const int64_t bx = gid % nb_c;
                    const int64_t by = gid / nb_c;
                    const int64_t row_base = by * 64;
                    const int64_t col_base = bx * 64;
                    const int c4 = lx * 4;
                    for (int i = 0; i < 4; ++i) {
                        const int r = ly + i * 16;
                        const auto v = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(
                            d_in + static_cast<size_t>(row_base + r) * static_cast<size_t>(C) + (col_base + c4));
                        slm[r * 68 + c4 + 0] = v[0];
                        slm[r * 68 + c4 + 1] = v[1];
                        slm[r * 68 + c4 + 2] = v[2];
                        slm[r * 68 + c4 + 3] = v[3];
                    }
                    sycl::group_barrier(grp);
                    for (int i = 0; i < 4; ++i) {
                        const int out_r = ly + i * 16;
                        sycl::vec<int8_t, 4> out4(
                            slm[(c4 + 0) * 68 + out_r],
                            slm[(c4 + 1) * 68 + out_r],
                            slm[(c4 + 2) * 68 + out_r],
                            slm[(c4 + 3) * 68 + out_r]);
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(
                            d_out + static_cast<size_t>(col_base + out_r) * static_cast<size_t>(R) + (row_base + c4)) = out4;
                    }
                });
        });
        return;
    }
    constexpr int T = 32;
    const int64_t nb_r = (R + T - 1) / T;
    const int64_t nb_c = (C + T - 1) / T;
    const int64_t total_wg = nb_r * nb_c;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> slm(sycl::range<1>(T * (T + 1)), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * (T * 8)), sycl::range<1>(T * 8)),
            [=](sycl::nd_item<1> item) {
                const auto grp = item.get_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const int lx = tid & 31;
                const int ly = tid >> 5;
                const int64_t bx = gid % nb_c;
                const int64_t by = gid / nb_c;
                for (int i = 0; i < 4; ++i) {
                    const int r = ly + i * 8;
                    const int64_t gr = by * T + r;
                    const int64_t gc = bx * T + lx;
                    if (gr < R && gc < C) {
                        slm[r * (T + 1) + lx] = d_in[gr * C + gc];
                    }
                }
                sycl::group_barrier(grp);
                for (int i = 0; i < 4; ++i) {
                    const int r = ly + i * 8;
                    const int64_t out_r = bx * T + r;
                    const int64_t out_c = by * T + lx;
                    if (out_r < C && out_c < R) {
                        d_out[out_r * R + out_c] = slm[lx * (T + 1) + r];
                    }
                }
            });
    });
}

// SYCL Kernel 1E-FP16: Vectorized strided [B, M, H, 128] BF16 -> contiguous [B, H, M, 128] FP16 (feeds SageAttention V!).
inline void sycl_transpose_bmd_bf16_to_bhm_fp16(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    sycl::half* d_out,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int WG = 32;
    const int64_t num_rows = B * M * H;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_rows) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const int64_t b = gid / (M * H);
                const int64_t rem = gid - b * (M * H);
                const int64_t m = rem / H;
                const int64_t hd = rem - m * H;
                float a, b_v, c, d;
                load_bf16x4_as_f32(d_x + b * stride_b + m * stride_m + hd * stride_h + tid * 4, a, b_v, c, d);
                sycl::vec<sycl::half, 4> out4(
                    static_cast<sycl::half>(a), static_cast<sycl::half>(b_v),
                    static_cast<sycl::half>(c), static_cast<sycl::half>(d));
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(d_out + ((b * H + hd) * M + m) * 128 + tid * 4) = out4;
            });
    });
}

// SYCL Kernel 1F-Partials: Compute 8-chunk exact FP32 per-channel sums of QK-Norm+RoPE(K) for zero-BF16-loss K-mean smoothing.
inline void sycl_head_rmsnorm_rope_kmean_partials_f32(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    float* d_partials,      // [B, H, 8, 128] FP32
    const float* d_w,       // [128] FP32
    const float* d_freqs,   // [B, 1, M, 64, 2, 2] FP32 or nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int D = 128;
    constexpr int NUM_CHUNKS = 8;
    constexpr int SG = 16;
    constexpr int NUM_SG = 16;
    constexpr int WG = SG * NUM_SG;
    const int64_t total_wg = B * H * NUM_CHUNKS;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(NUM_SG * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const int64_t chunk = gid % NUM_CHUNKS;
                const int64_t rem0 = gid / NUM_CHUNKS;
                const int64_t hd = rem0 % H;
                const int64_t b = rem0 / H;

                const int64_t m_start = (M * chunk) / NUM_CHUNKS;
                const int64_t m_end = (M * (chunk + 1)) / NUM_CHUNKS;
                const int c = lane * 8;
                const float w0 = d_w[c + 0], w1 = d_w[c + 1], w2 = d_w[c + 2], w3 = d_w[c + 3];
                const float w4 = d_w[c + 4], w5 = d_w[c + 5], w6 = d_w[c + 6], w7 = d_w[c + 7];

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                for (int64_t m = m_start + sg_id; m < m_end; m += NUM_SG) {
                    const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h + c;
                    float v0, v1, v2, v3, v4, v5, v6, v7;
                    load_bf16x4_as_f32(rx + 0, v0, v1, v2, v3);
                    load_bf16x4_as_f32(rx + 4, v4, v5, v6, v7);
                    const float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
                    const float sum_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>{});
                    const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                    v0 *= inv * w0; v1 *= inv * w1; v2 *= inv * w2; v3 *= inv * w3;
                    v4 *= inv * w4; v5 *= inv * w5; v6 *= inv * w6; v7 *= inv * w7;
                    if (d_freqs != nullptr) {
                        const float* rf = d_freqs + (b * M + m) * 256 + (lane * 4) * 4;
                        float r0 = rf[0]*v0 + rf[1]*v1, r1 = rf[2]*v0 + rf[3]*v1;
                        float r2 = rf[4]*v2 + rf[5]*v3, r3 = rf[6]*v2 + rf[7]*v3;
                        float r4 = rf[8]*v4 + rf[9]*v5, r5 = rf[10]*v4 + rf[11]*v5;
                        float r6 = rf[12]*v6 + rf[13]*v7, r7 = rf[14]*v6 + rf[15]*v7;
                        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                        v4 = r4; v5 = r5; v6 = r6; v7 = r7;
                    }
                    s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                    s4 += v4; s5 += v5; s6 += v6; s7 += v7;
                }
                float* dst_s = &slm_sum[sg_id * D + c];
                dst_s[0] = s0; dst_s[1] = s1; dst_s[2] = s2; dst_s[3] = s3;
                dst_s[4] = s4; dst_s[5] = s5; dst_s[6] = s6; dst_s[7] = s7;
                sycl::group_barrier(grp);
                if (sg_id == 0) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
                    for (int k = 0; k < NUM_SG; ++k) {
                        const float* p = &slm_sum[k * D + c];
                        t0 += p[0]; t1 += p[1]; t2 += p[2]; t3 += p[3];
                        t4 += p[4]; t5 += p[5]; t6 += p[6]; t7 += p[7];
                    }
                    float* out_p = d_partials + ((b * H + hd) * NUM_CHUNKS + chunk) * D + c;
                    out_p[0] = t0; out_p[1] = t1; out_p[2] = t2; out_p[3] = t3;
                    out_p[4] = t4; out_p[5] = t5; out_p[6] = t6; out_p[7] = t7;
                }
            });
    });
}

// SYCL Kernel 1F: Fused QK-Norm + 3-Axis RoPE + Optional Exact FP32 K-Mean Smooth + Per-Block INT8 Quant (D=128).
// 1.67x-1.74x FASTER than BF16 head_rmsnorm_transpose_bf16 while feeding Triton-XPU SageAttention directly!
template <int B_BLK, bool SmoothK>
void sycl_head_rmsnorm_rope_quant_perblock_i8(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    int8_t* d_out_i8,
    float* d_scales,        // [B, H, ceil(M / B_BLK)]
    const float* d_w,       // [128]
    const float* d_freqs,   // [B, 1, M, 64, 2, 2] or nullptr
    const float* d_partials,// [B, H, 8, 128] when SmoothK=true, else nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int D = 128;
    constexpr int NUM_CHUNKS = 8;
    constexpr int SG = 16;
    constexpr int NUM_SG = 16;
    constexpr int WG = SG * NUM_SG;
    const int64_t num_blks = (M + B_BLK - 1) / B_BLK;
    const int64_t total_wg = B * H * num_blks;
    const float inv_m = 1.0f / static_cast<float>(M);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_blk(sycl::range<1>(B_BLK * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const int64_t blk_idx = gid % num_blks;
                const int64_t rem0 = gid / num_blks;
                const int64_t hd = rem0 % H;
                const int64_t b = rem0 / H;
                const int64_t m_base = blk_idx * B_BLK;
                const int c = lane * 8;

                const float w0 = d_w[c + 0], w1 = d_w[c + 1], w2 = d_w[c + 2], w3 = d_w[c + 3];
                const float w4 = d_w[c + 4], w5 = d_w[c + 5], w6 = d_w[c + 6], w7 = d_w[c + 7];

                float km0 = 0.0f, km1 = 0.0f, km2 = 0.0f, km3 = 0.0f;
                float km4 = 0.0f, km5 = 0.0f, km6 = 0.0f, km7 = 0.0f;
                if constexpr (SmoothK) {
                    const float* pbase = d_partials + (b * H + hd) * (NUM_CHUNKS * D) + c;
                    for (int ch = 0; ch < NUM_CHUNKS; ++ch) {
                        const float* pch = pbase + ch * D;
                        km0 += pch[0]; km1 += pch[1]; km2 += pch[2]; km3 += pch[3];
                        km4 += pch[4]; km5 += pch[5]; km6 += pch[6]; km7 += pch[7];
                    }
                    km0 *= inv_m; km1 *= inv_m; km2 *= inv_m; km3 *= inv_m;
                    km4 *= inv_m; km5 *= inv_m; km6 *= inv_m; km7 *= inv_m;
                }

                float lmax = 0.0f;
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h + c;
                        float v0, v1, v2, v3, v4, v5, v6, v7;
                        load_bf16x4_as_f32(rx + 0, v0, v1, v2, v3);
                        load_bf16x4_as_f32(rx + 4, v4, v5, v6, v7);
                        const float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
                        const float sum_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>{});
                        const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                        v0 *= inv * w0; v1 *= inv * w1; v2 *= inv * w2; v3 *= inv * w3;
                        v4 *= inv * w4; v5 *= inv * w5; v6 *= inv * w6; v7 *= inv * w7;
                        if (d_freqs != nullptr) {
                            const float* rf = d_freqs + (b * M + m) * 256 + (lane * 4) * 4;
                            float r0 = rf[0]*v0 + rf[1]*v1, r1 = rf[2]*v0 + rf[3]*v1;
                            float r2 = rf[4]*v2 + rf[5]*v3, r3 = rf[6]*v2 + rf[7]*v3;
                            float r4 = rf[8]*v4 + rf[9]*v5, r5 = rf[10]*v4 + rf[11]*v5;
                            float r6 = rf[12]*v6 + rf[13]*v7, r7 = rf[14]*v6 + rf[15]*v7;
                            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                            v4 = r4; v5 = r5; v6 = r6; v7 = r7;
                        }
                        if constexpr (SmoothK) {
                            v0 -= km0; v1 -= km1; v2 -= km2; v3 -= km3;
                            v4 -= km4; v5 -= km5; v6 -= km6; v7 -= km7;
                        }
                        float* dst = &slm_blk[t * D + c];
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                        dst[4] = v4; dst[5] = v5; dst[6] = v6; dst[7] = v7;
                        const float tm = sycl::fmax(
                            sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::fmax(sycl::fabs(v2), sycl::fabs(v3))),
                            sycl::fmax(sycl::fmax(sycl::fabs(v4), sycl::fabs(v5)), sycl::fmax(sycl::fabs(v6), sycl::fabs(v7))));
                        lmax = sycl::fmax(lmax, tm);
                    }
                }
                const float blk_max = sycl::reduce_over_group(grp, lmax, sycl::maximum<float>{});
                const float scale = sycl::fmax(blk_max / 127.0f, 1e-8f);
                const float inv_s = 1.0f / scale;
                if (item.get_local_id(0) == 0) {
                    d_scales[(b * H + hd) * num_blks + blk_idx] = scale;
                }
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        const float* src = &slm_blk[t * D + c];
                        int8_t* ro = d_out_i8 + ((b * H + hd) * M + m) * D + c;
                        sycl::vec<int8_t, 4> q0(
                            quant_round_clamp_i8(src[0] * inv_s), quant_round_clamp_i8(src[1] * inv_s),
                            quant_round_clamp_i8(src[2] * inv_s), quant_round_clamp_i8(src[3] * inv_s));
                        sycl::vec<int8_t, 4> q1(
                            quant_round_clamp_i8(src[4] * inv_s), quant_round_clamp_i8(src[5] * inv_s),
                            quant_round_clamp_i8(src[6] * inv_s), quant_round_clamp_i8(src[7] * inv_s));
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + 0) = q0;
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + 4) = q1;
                    }
                }
            });
    });
}

// SYCL Kernel 1G: Standalone [B, H, M, 128] BF16 Per-Block INT8 Quantizer (+ optional exact channel mean smooth).
inline void sycl_bhm_mean_partials_bf16(
    sycl::queue& q, const bf16_raw_t* d_x, float* d_partials, int64_t B, int64_t H, int64_t M) {
    constexpr int D = 128, NUM_CHUNKS = 8, SG = 16, NUM_SG = 16, WG = SG * NUM_SG;
    const int64_t total_wg = B * H * NUM_CHUNKS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(NUM_SG * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int64_t chunk = gid % NUM_CHUNKS;
                const int64_t bh = gid / NUM_CHUNKS;
                const int64_t m_start = (M * chunk) / NUM_CHUNKS;
                const int64_t m_end = (M * (chunk + 1)) / NUM_CHUNKS;
                const int c = lane * 8;
                const bf16_raw_t* bh_ptr = d_x + bh * M * D + c;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                for (int64_t m = m_start + sg_id; m < m_end; m += NUM_SG) {
                    float v0, v1, v2, v3, v4, v5, v6, v7;
                    load_bf16x4_as_f32(bh_ptr + m * D + 0, v0, v1, v2, v3);
                    load_bf16x4_as_f32(bh_ptr + m * D + 4, v4, v5, v6, v7);
                    s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                    s4 += v4; s5 += v5; s6 += v6; s7 += v7;
                }
                float* dst_s = &slm_sum[sg_id * D + c];
                dst_s[0] = s0; dst_s[1] = s1; dst_s[2] = s2; dst_s[3] = s3;
                dst_s[4] = s4; dst_s[5] = s5; dst_s[6] = s6; dst_s[7] = s7;
                sycl::group_barrier(grp);
                if (sg_id == 0) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
                    for (int k = 0; k < NUM_SG; ++k) {
                        const float* p = &slm_sum[k * D + c];
                        t0 += p[0]; t1 += p[1]; t2 += p[2]; t3 += p[3];
                        t4 += p[4]; t5 += p[5]; t6 += p[6]; t7 += p[7];
                    }
                    float* out_p = d_partials + (bh * NUM_CHUNKS + chunk) * D + c;
                    out_p[0] = t0; out_p[1] = t1; out_p[2] = t2; out_p[3] = t3;
                    out_p[4] = t4; out_p[5] = t5; out_p[6] = t6; out_p[7] = t7;
                }
            });
    });
}

template <int B_BLK, bool SmoothMean>
void sycl_quant_perblock_bhm_i8(
    sycl::queue& q, const bf16_raw_t* d_x, int8_t* d_out_i8, float* d_scales,
    const float* d_partials, int64_t B, int64_t H, int64_t M) {
    constexpr int D = 128, NUM_CHUNKS = 8, SG = 16, NUM_SG = 16, WG = SG * NUM_SG;
    const int64_t num_blks = (M + B_BLK - 1) / B_BLK;
    const int64_t total_wg = B * H * num_blks;
    const float inv_m = 1.0f / static_cast<float>(M);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_blk(sycl::range<1>(B_BLK * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int64_t blk_idx = gid % num_blks;
                const int64_t bh = gid / num_blks;
                const int64_t m_base = blk_idx * B_BLK;
                const int c = lane * 8;

                float km0 = 0.0f, km1 = 0.0f, km2 = 0.0f, km3 = 0.0f;
                float km4 = 0.0f, km5 = 0.0f, km6 = 0.0f, km7 = 0.0f;
                if constexpr (SmoothMean) {
                    const float* pbase = d_partials + bh * (NUM_CHUNKS * D) + c;
                    for (int ch = 0; ch < NUM_CHUNKS; ++ch) {
                        const float* pch = pbase + ch * D;
                        km0 += pch[0]; km1 += pch[1]; km2 += pch[2]; km3 += pch[3];
                        km4 += pch[4]; km5 += pch[5]; km6 += pch[6]; km7 += pch[7];
                    }
                    km0 *= inv_m; km1 *= inv_m; km2 *= inv_m; km3 *= inv_m;
                    km4 *= inv_m; km5 *= inv_m; km6 *= inv_m; km7 *= inv_m;
                }

                float lmax = 0.0f;
                const bf16_raw_t* bh_in = d_x + bh * M * D + c;
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        float v0, v1, v2, v3, v4, v5, v6, v7;
                        load_bf16x4_as_f32(bh_in + m * D + 0, v0, v1, v2, v3);
                        load_bf16x4_as_f32(bh_in + m * D + 4, v4, v5, v6, v7);
                        if constexpr (SmoothMean) {
                            v0 -= km0; v1 -= km1; v2 -= km2; v3 -= km3;
                            v4 -= km4; v5 -= km5; v6 -= km6; v7 -= km7;
                        }
                        float* dst = &slm_blk[t * D + c];
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                        dst[4] = v4; dst[5] = v5; dst[6] = v6; dst[7] = v7;
                        const float tm = sycl::fmax(
                            sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::fmax(sycl::fabs(v2), sycl::fabs(v3))),
                            sycl::fmax(sycl::fmax(sycl::fabs(v4), sycl::fabs(v5)), sycl::fmax(sycl::fabs(v6), sycl::fabs(v7))));
                        lmax = sycl::fmax(lmax, tm);
                    }
                }
                const float blk_max = sycl::reduce_over_group(grp, lmax, sycl::maximum<float>{});
                const float scale = sycl::fmax(blk_max / 127.0f, 1e-8f);
                const float inv_s = 1.0f / scale;
                if (item.get_local_id(0) == 0) {
                    d_scales[bh * num_blks + blk_idx] = scale;
                }
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        const float* src = &slm_blk[t * D + c];
                        int8_t* ro = d_out_i8 + (bh * M + m) * D + c;
                        sycl::vec<int8_t, 4> q0(
                            quant_round_clamp_i8(src[0] * inv_s), quant_round_clamp_i8(src[1] * inv_s),
                            quant_round_clamp_i8(src[2] * inv_s), quant_round_clamp_i8(src[3] * inv_s));
                        sycl::vec<int8_t, 4> q1(
                            quant_round_clamp_i8(src[4] * inv_s), quant_round_clamp_i8(src[5] * inv_s),
                            quant_round_clamp_i8(src[6] * inv_s), quant_round_clamp_i8(src[7] * inv_s));
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + 0) = q0;
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + 4) = q1;
                    }
                }
            });
    });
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

// SYCL Kernel 1H: Bit-exact NHWC BF16 VAE RMSNorm + optional BF16 SiLU LUT (C in {96, 192, 384}).
// Preserves both BF16 rounding points and exact fdiv_rn near rounding boundaries (1.59x faster 1536x1024 VAE decode!).
template <int C>
inline void sycl_vae_rmsnorm_silu_nhwc_bf16_t(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    const bf16_raw_t* d_scale,
    const float* d_norm,
    const bf16_raw_t* d_lut,
    bf16_raw_t* d_out,
    int64_t M) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(C / 4);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> ix) {
        const size_t idx = ix[0];
        const size_t j = idx * 4;
        const float raw = d_norm[idx / static_cast<size_t>(C / 4)];
        const float length = (raw < 1.e-12f) ? 1.e-12f : raw;
        const float inv = sycl::native::recip(length);
        const size_t c_off = j % static_cast<size_t>(C);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float xf = load_as_f32(d_x, j + t);
            const float approx = xf * inv;
            const float quotient = sycl::fma(sycl::fma(-length, approx, xf), inv, approx);
            const uint32_t low = sycl::bit_cast<uint32_t>(quotient) & 0xFFFFu;
            const bool fence = (low >= 0x7FFCu && low <= 0x8004u);
            const float q_exact = (fence || !sycl::isfinite(length) || (sycl::fabs(quotient) < 1e-35f && xf != 0.0f))
                                      ? sycl::ext::intel::math::fdiv_rn(xf, length)
                                      : quotient;
            const bf16_raw_t val_bf = f32_to_bf16_rne(q_exact);
            const float val_f = sycl::bit_cast<float>(static_cast<uint32_t>(val_bf.bits) << 16);
            const bf16_raw_t scaled = f32_to_bf16_rne(val_f * load_as_f32(d_scale, c_off + t));
            d_out[j + t] = (d_lut != nullptr) ? d_lut[scaled.bits] : scaled;
        }
    });
}

inline void sycl_vae_rmsnorm_silu_nhwc_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    const bf16_raw_t* d_scale,
    const float* d_norm,
    const bf16_raw_t* d_lut,
    bf16_raw_t* d_out,
    int64_t M,
    int64_t C) {
    if (C == 96) {
        sycl_vae_rmsnorm_silu_nhwc_bf16_t<96>(q, d_x, d_scale, d_norm, d_lut, d_out, M);
    } else if (C == 192) {
        sycl_vae_rmsnorm_silu_nhwc_bf16_t<192>(q, d_x, d_scale, d_norm, d_lut, d_out, M);
    } else if (C == 384) {
        sycl_vae_rmsnorm_silu_nhwc_bf16_t<384>(q, d_x, d_scale, d_norm, d_lut, d_out, M);
    }
}

// SYCL Kernel 1I: MOSS-Image Half-Split RoPE (`rope = [B, M, 128] = cat(sin[64], cos[64])`)
//   1I-A: Fused QK-Norm + Half-Split RoPE + Transpose -> [B, H, M, 128] BF16
//   1I-B: Exact FP32 K-Mean Partials + Fused QK-Norm + Half-Split RoPE + Per-Block INT8 Quant -> SageAttention!
inline void sycl_head_rmsnorm_halfrope_transpose_bf16(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    bf16_raw_t* d_out,
    const float* d_w,
    const float* d_rope,    // optional [B, M, 128] contiguous FP32 = [sin(64), cos(64)], or nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int D = 128;
    constexpr int SG = 16;
    constexpr int NUM_SG = 8;  // WG = 128 (8 tokens per WG)
    constexpr int WG = SG * NUM_SG;
    const int64_t num_rows = B * M * H;
    const int64_t total_wg = (num_rows + NUM_SG - 1) / NUM_SG;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int64_t row_id = static_cast<int64_t>(item.get_group(0)) * NUM_SG
                                     + static_cast<int64_t>(sg.get_group_linear_id());
                if (row_id >= num_rows) return;
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int64_t b = row_id / (M * H);
                const int64_t rem = row_id - b * (M * H);
                const int64_t m = rem / H;
                const int64_t hd = rem - m * H;
                const int c = lane * 4;

                const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h;
                float a0, a1, a2, a3, b0, b1, b2, b3;
                load_bf16x4_as_f32(rx + c, a0, a1, a2, a3);
                load_bf16x4_as_f32(rx + 64 + c, b0, b1, b2, b3);
                const float sq = a0*a0 + a1*a1 + a2*a2 + a3*a3 + b0*b0 + b1*b1 + b2*b2 + b3*b3;
                const float sum_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                a0 *= inv * d_w[c + 0]; a1 *= inv * d_w[c + 1]; a2 *= inv * d_w[c + 2]; a3 *= inv * d_w[c + 3];
                b0 *= inv * d_w[64 + c + 0]; b1 *= inv * d_w[64 + c + 1]; b2 *= inv * d_w[64 + c + 2]; b3 *= inv * d_w[64 + c + 3];

                if (d_rope != nullptr) {
                    const float* rsin = d_rope + (b * M + m) * 128 + c;
                    const float* rcos = rsin + 64;
                    float na0 = a0 * rcos[0] - b0 * rsin[0], nb0 = b0 * rcos[0] + a0 * rsin[0];
                    float na1 = a1 * rcos[1] - b1 * rsin[1], nb1 = b1 * rcos[1] + a1 * rsin[1];
                    float na2 = a2 * rcos[2] - b2 * rsin[2], nb2 = b2 * rcos[2] + a2 * rsin[2];
                    float na3 = a3 * rcos[3] - b3 * rsin[3], nb3 = b3 * rcos[3] + a3 * rsin[3];
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
                bf16_raw_t* ro = d_out + ((b * H + hd) * M + m) * D;
                ro[c + 0] = f32_to_bf16_rne(a0); ro[c + 1] = f32_to_bf16_rne(a1);
                ro[c + 2] = f32_to_bf16_rne(a2); ro[c + 3] = f32_to_bf16_rne(a3);
                ro[64 + c + 0] = f32_to_bf16_rne(b0); ro[64 + c + 1] = f32_to_bf16_rne(b1);
                ro[64 + c + 2] = f32_to_bf16_rne(b2); ro[64 + c + 3] = f32_to_bf16_rne(b3);
            });
    });
}

inline void sycl_head_rmsnorm_halfrope_kmean_partials_f32(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    float* d_partials,      // [B, H, 8, 128] FP32
    const float* d_w,       // [128] FP32
    const float* d_rope,    // [B, M, 128] FP32 or nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int D = 128, NUM_CHUNKS = 8, SG = 16, NUM_SG = 16, WG = SG * NUM_SG;
    const int64_t total_wg = B * H * NUM_CHUNKS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(NUM_SG * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int64_t chunk = gid % NUM_CHUNKS;
                const int64_t rem0 = gid / NUM_CHUNKS;
                const int64_t hd = rem0 % H;
                const int64_t b = rem0 / H;
                const int64_t m_start = (M * chunk) / NUM_CHUNKS;
                const int64_t m_end = (M * (chunk + 1)) / NUM_CHUNKS;
                const int c = lane * 4;
                const float wa0 = d_w[c + 0], wa1 = d_w[c + 1], wa2 = d_w[c + 2], wa3 = d_w[c + 3];
                const float wb0 = d_w[64 + c + 0], wb1 = d_w[64 + c + 1], wb2 = d_w[64 + c + 2], wb3 = d_w[64 + c + 3];

                float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
                float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
                for (int64_t m = m_start + sg_id; m < m_end; m += NUM_SG) {
                    const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h;
                    float a0, a1, a2, a3, b0, b1, b2, b3;
                    load_bf16x4_as_f32(rx + c, a0, a1, a2, a3);
                    load_bf16x4_as_f32(rx + 64 + c, b0, b1, b2, b3);
                    const float sq = a0*a0 + a1*a1 + a2*a2 + a3*a3 + b0*b0 + b1*b1 + b2*b2 + b3*b3;
                    const float sum_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>{});
                    const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                    a0 *= inv * wa0; a1 *= inv * wa1; a2 *= inv * wa2; a3 *= inv * wa3;
                    b0 *= inv * wb0; b1 *= inv * wb1; b2 *= inv * wb2; b3 *= inv * wb3;
                    if (d_rope != nullptr) {
                        const float* rsin = d_rope + (b * M + m) * 128 + c;
                        const float* rcos = rsin + 64;
                        float na0 = a0 * rcos[0] - b0 * rsin[0], nb0 = b0 * rcos[0] + a0 * rsin[0];
                        float na1 = a1 * rcos[1] - b1 * rsin[1], nb1 = b1 * rcos[1] + a1 * rsin[1];
                        float na2 = a2 * rcos[2] - b2 * rsin[2], nb2 = b2 * rcos[2] + a2 * rsin[2];
                        float na3 = a3 * rcos[3] - b3 * rsin[3], nb3 = b3 * rcos[3] + a3 * rsin[3];
                        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                    }
                    sa0 += a0; sa1 += a1; sa2 += a2; sa3 += a3;
                    sb0 += b0; sb1 += b1; sb2 += b2; sb3 += b3;
                }
                float* dst_s = &slm_sum[sg_id * D];
                dst_s[c + 0] = sa0; dst_s[c + 1] = sa1; dst_s[c + 2] = sa2; dst_s[c + 3] = sa3;
                dst_s[64 + c + 0] = sb0; dst_s[64 + c + 1] = sb1; dst_s[64 + c + 2] = sb2; dst_s[64 + c + 3] = sb3;
                sycl::group_barrier(grp);
                if (sg_id == 0) {
                    float ta0 = 0.0f, ta1 = 0.0f, ta2 = 0.0f, ta3 = 0.0f;
                    float tb0 = 0.0f, tb1 = 0.0f, tb2 = 0.0f, tb3 = 0.0f;
                    for (int k = 0; k < NUM_SG; ++k) {
                        const float* p = &slm_sum[k * D];
                        ta0 += p[c + 0]; ta1 += p[c + 1]; ta2 += p[c + 2]; ta3 += p[c + 3];
                        tb0 += p[64 + c + 0]; tb1 += p[64 + c + 1]; tb2 += p[64 + c + 2]; tb3 += p[64 + c + 3];
                    }
                    float* out_p = d_partials + ((b * H + hd) * NUM_CHUNKS + chunk) * D;
                    out_p[c + 0] = ta0; out_p[c + 1] = ta1; out_p[c + 2] = ta2; out_p[c + 3] = ta3;
                    out_p[64 + c + 0] = tb0; out_p[64 + c + 1] = tb1; out_p[64 + c + 2] = tb2; out_p[64 + c + 3] = tb3;
                }
            });
    });
}

template <int B_BLK, bool SmoothK>
void sycl_head_rmsnorm_halfrope_quant_perblock_i8(
    sycl::queue& q,
    const bf16_raw_t* d_x,
    int8_t* d_out_i8,
    float* d_scales,        // [B, H, ceil(M / B_BLK)]
    const float* d_w,       // [128]
    const float* d_rope,    // [B, M, 128] or nullptr
    const float* d_partials,// [B, H, 8, 128] when SmoothK=true, else nullptr
    float eps,
    int64_t B,
    int64_t M,
    int64_t H,
    int64_t stride_b,
    int64_t stride_m,
    int64_t stride_h) {
    constexpr int D = 128, NUM_CHUNKS = 8, SG = 16, NUM_SG = 16, WG = SG * NUM_SG;
    const int64_t num_blks = (M + B_BLK - 1) / B_BLK;
    const int64_t total_wg = B * H * num_blks;
    const float inv_m = 1.0f / static_cast<float>(M);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_blk(sycl::range<1>(B_BLK * D), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wg) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = item.get_group();
                const auto sg = item.get_sub_group();
                const int64_t gid = static_cast<int64_t>(item.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const int64_t blk_idx = gid % num_blks;
                const int64_t rem0 = gid / num_blks;
                const int64_t hd = rem0 % H;
                const int64_t b = rem0 / H;
                const int64_t m_base = blk_idx * B_BLK;
                const int c = lane * 4;

                const float wa0 = d_w[c + 0], wa1 = d_w[c + 1], wa2 = d_w[c + 2], wa3 = d_w[c + 3];
                const float wb0 = d_w[64 + c + 0], wb1 = d_w[64 + c + 1], wb2 = d_w[64 + c + 2], wb3 = d_w[64 + c + 3];

                float ka0 = 0.0f, ka1 = 0.0f, ka2 = 0.0f, ka3 = 0.0f;
                float kb0 = 0.0f, kb1 = 0.0f, kb2 = 0.0f, kb3 = 0.0f;
                if constexpr (SmoothK) {
                    const float* pbase = d_partials + (b * H + hd) * (NUM_CHUNKS * D);
                    for (int ch = 0; ch < NUM_CHUNKS; ++ch) {
                        const float* pch = pbase + ch * D;
                        ka0 += pch[c + 0]; ka1 += pch[c + 1]; ka2 += pch[c + 2]; ka3 += pch[c + 3];
                        kb0 += pch[64 + c + 0]; kb1 += pch[64 + c + 1]; kb2 += pch[64 + c + 2]; kb3 += pch[64 + c + 3];
                    }
                    ka0 *= inv_m; ka1 *= inv_m; ka2 *= inv_m; ka3 *= inv_m;
                    kb0 *= inv_m; kb1 *= inv_m; kb2 *= inv_m; kb3 *= inv_m;
                }

                float lmax = 0.0f;
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        const bf16_raw_t* rx = d_x + b * stride_b + m * stride_m + hd * stride_h;
                        float a0, a1, a2, a3, b0, b1, b2, b3;
                        load_bf16x4_as_f32(rx + c, a0, a1, a2, a3);
                        load_bf16x4_as_f32(rx + 64 + c, b0, b1, b2, b3);
                        const float sq = a0*a0 + a1*a1 + a2*a2 + a3*a3 + b0*b0 + b1*b1 + b2*b2 + b3*b3;
                        const float sum_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>{});
                        const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
                        a0 *= inv * wa0; a1 *= inv * wa1; a2 *= inv * wa2; a3 *= inv * wa3;
                        b0 *= inv * wb0; b1 *= inv * wb1; b2 *= inv * wb2; b3 *= inv * wb3;
                        if (d_rope != nullptr) {
                            const float* rsin = d_rope + (b * M + m) * 128 + c;
                            const float* rcos = rsin + 64;
                            float na0 = a0 * rcos[0] - b0 * rsin[0], nb0 = b0 * rcos[0] + a0 * rsin[0];
                            float na1 = a1 * rcos[1] - b1 * rsin[1], nb1 = b1 * rcos[1] + a1 * rsin[1];
                            float na2 = a2 * rcos[2] - b2 * rsin[2], nb2 = b2 * rcos[2] + a2 * rsin[2];
                            float na3 = a3 * rcos[3] - b3 * rsin[3], nb3 = b3 * rcos[3] + a3 * rsin[3];
                            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                        }
                        if constexpr (SmoothK) {
                            a0 -= ka0; a1 -= ka1; a2 -= ka2; a3 -= ka3;
                            b0 -= kb0; b1 -= kb1; b2 -= kb2; b3 -= kb3;
                        }
                        float* dst = &slm_blk[t * D];
                        dst[c + 0] = a0; dst[c + 1] = a1; dst[c + 2] = a2; dst[c + 3] = a3;
                        dst[64 + c + 0] = b0; dst[64 + c + 1] = b1; dst[64 + c + 2] = b2; dst[64 + c + 3] = b3;
                        const float tm = sycl::fmax(
                            sycl::fmax(sycl::fmax(sycl::fabs(a0), sycl::fabs(a1)), sycl::fmax(sycl::fabs(a2), sycl::fabs(a3))),
                            sycl::fmax(sycl::fmax(sycl::fabs(b0), sycl::fabs(b1)), sycl::fmax(sycl::fabs(b2), sycl::fabs(b3))));
                        lmax = sycl::fmax(lmax, tm);
                    }
                }
                const float blk_max = sycl::reduce_over_group(grp, lmax, sycl::maximum<float>{});
                const float scale = sycl::fmax(blk_max / 127.0f, 1e-8f);
                const float inv_s = 1.0f / scale;
                if (item.get_local_id(0) == 0) {
                    d_scales[(b * H + hd) * num_blks + blk_idx] = scale;
                }
                for (int t = sg_id; t < B_BLK; t += NUM_SG) {
                    const int64_t m = m_base + t;
                    if (m < M) {
                        const float* src = &slm_blk[t * D];
                        int8_t* ro = d_out_i8 + ((b * H + hd) * M + m) * D;
                        sycl::vec<int8_t, 4> qa(
                            quant_round_clamp_i8(src[c + 0] * inv_s), quant_round_clamp_i8(src[c + 1] * inv_s),
                            quant_round_clamp_i8(src[c + 2] * inv_s), quant_round_clamp_i8(src[c + 3] * inv_s));
                        sycl::vec<int8_t, 4> qb(
                            quant_round_clamp_i8(src[64 + c + 0] * inv_s), quant_round_clamp_i8(src[64 + c + 1] * inv_s),
                            quant_round_clamp_i8(src[64 + c + 2] * inv_s), quant_round_clamp_i8(src[64 + c + 3] * inv_s));
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + c) = qa;
                        *reinterpret_cast<sycl::vec<int8_t, 4>*>(ro + 64 + c) = qb;
                    }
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

    std::tuple<dnnl::engine, dnnl::stream, std::shared_ptr<CachedOneDNNPrim>> get(
        sycl::queue& q, const OneDNNCacheKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_eng_ || !(cached_ctx_ == q.get_context() && cached_dev_ == q.get_device())) {
            cached_dev_ = q.get_device();
            cached_ctx_ = q.get_context();
            eng_ = dnnl::sycl_interop::make_engine(cached_dev_, cached_ctx_);
            has_eng_ = true;
            has_strm_ = false;
            prims_.clear();
        }
        if (!has_strm_ || !(cached_q_ == q)) {
            cached_q_ = q;
            strm_ = dnnl::sycl_interop::make_stream(eng_, cached_q_);
            has_strm_ = true;
        }
        auto it = prims_.find(key);
        if (it != prims_.end()) {
            return {eng_, strm_, it->second};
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
        return {eng_, strm_, entry};
    }

private:
    std::mutex mu_;
    bool has_eng_ = false;
    bool has_strm_ = false;
    sycl::device cached_dev_;
    sycl::context cached_ctx_;
    sycl::queue cached_q_;
    dnnl::engine eng_;
    dnnl::stream strm_;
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
    auto [eng, strm, entry] = OneDNNMatmulCache::instance().get(q, key);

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
