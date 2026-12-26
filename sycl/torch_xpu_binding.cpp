// Native PyTorch XPU C++/SYCL 2020 + Intel oneDNN v3.11.2 Python extension (`_krea2_xpu_sycl`).
//
// Zero-copy, async on PyTorch's active XPU SYCL queue (`c10::xpu::getCurrentXPUStream().queue()`):
//   - rht256_quant(x) -> (x_q, x_scale)                        [BF16 / FP16 / FP32 direct load]
//   - swiglu_rht256_quant(gate, up) -> (x_q, x_scale)          [BF16 / FP16 / FP32 direct load]
//   - rmsnorm_adaln_rht256_quant(x, nw, eps, ms, msh)          [Single-launch fused norm+mod+RHT]
//   - onednn_w8a8_gemm(x_q, w, x_s, w_s, bias, res, is_tn, out_bf16) -> out [98.8 TOPS s8->bf16!]

#define KREA2_SYCL_NO_MAIN
#define KREA2_USE_ONEDNN
#include "w8a8_convrot_xpu.cpp"

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>

namespace {

inline sycl::queue& get_xpu_queue(const torch::Tensor& t) {
    TORCH_CHECK(t.is_xpu(), "Expected an Intel XPU tensor");
    return c10::xpu::getCurrentXPUStream(t.get_device()).queue();
}

std::tuple<torch::Tensor, torch::Tensor> py_rht256_quant(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    TORCH_CHECK(x.size(1) % 256 == 0, "K must be divisible by 256");
    auto xc = x.contiguous();
    const int M = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    auto x_q = torch::empty({M, K}, xc.options().dtype(torch::kInt8));
    auto x_s = torch::empty({M}, xc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(xc);

    if (xc.scalar_type() == torch::kBFloat16) {
        krea2::sycl_fused_rht256_quant_t<krea2::bf16_raw_t>(
            q, reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    } else if (xc.scalar_type() == torch::kFloat16) {
        krea2::sycl_fused_rht256_quant_t<sycl::half>(
            q, reinterpret_cast<const sycl::half*>(xc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    } else {
        auto xf = xc.to(torch::kFloat32).contiguous();
        krea2::sycl_fused_rht256_quant_t<float>(
            q, xf.data_ptr<float>(), x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    }
    return std::make_tuple(x_q, x_s);
}

template <krea2::GatedActKind ActKind>
std::tuple<torch::Tensor, torch::Tensor> py_gated_rht256_quant_impl(torch::Tensor first, torch::Tensor second) {
    TORCH_CHECK(first.dim() == 2 && first.sizes() == second.sizes(), "first and second must be matching 2D [M, K]");
    TORCH_CHECK(first.size(1) % 256 == 0, "K must be divisible by 256");
    // Zero-copy on row-strided slices like gu[:, :H], gu[:, H:] where inner stride == 1!
    auto gc = (first.stride(1) == 1) ? first : first.contiguous();
    auto uc_t = (second.scalar_type() == gc.scalar_type()) ? second : second.to(gc.scalar_type());
    auto uc = (uc_t.stride(1) == 1) ? uc_t : uc_t.contiguous();
    const int M = static_cast<int>(gc.size(0));
    const int K = static_cast<int>(gc.size(1));
    const int64_t s_gm = gc.stride(0);
    const int64_t s_um = uc.stride(0);
    auto x_q = torch::empty({M, K}, gc.options().dtype(torch::kInt8));
    auto x_s = torch::empty({M}, gc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(gc);

    if (gc.scalar_type() == torch::kBFloat16) {
        krea2::sycl_fused_gated_rht256_quant_t<krea2::bf16_raw_t, ActKind>(
            q,
            reinterpret_cast<const krea2::bf16_raw_t*>(gc.data_ptr()),
            reinterpret_cast<const krea2::bf16_raw_t*>(uc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, s_gm, s_um);
    } else if (gc.scalar_type() == torch::kFloat16) {
        krea2::sycl_fused_gated_rht256_quant_t<sycl::half, ActKind>(
            q,
            reinterpret_cast<const sycl::half*>(gc.data_ptr()),
            reinterpret_cast<const sycl::half*>(uc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, s_gm, s_um);
    } else {
        auto gf = (gc.scalar_type() == torch::kFloat32 && gc.stride(1) == 1) ? gc : gc.to(torch::kFloat32).contiguous();
        auto uf = (uc.scalar_type() == torch::kFloat32 && uc.stride(1) == 1) ? uc : uc.to(torch::kFloat32).contiguous();
        krea2::sycl_fused_gated_rht256_quant_t<float, ActKind>(
            q, gf.data_ptr<float>(), uf.data_ptr<float>(),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, gf.stride(0), uf.stride(0));
    }
    return std::make_tuple(x_q, x_s);
}

std::tuple<torch::Tensor, torch::Tensor> py_swiglu_rht256_quant(torch::Tensor gate, torch::Tensor up) {
    return py_gated_rht256_quant_impl<krea2::GatedActKind::SwiGLU>(gate, up);
}

std::tuple<torch::Tensor, torch::Tensor> py_sigmoid_gate_rht256_quant(torch::Tensor gate, torch::Tensor x) {
    return py_gated_rht256_quant_impl<krea2::GatedActKind::SigmoidGate>(gate, x);
}

std::tuple<torch::Tensor, torch::Tensor> py_situ_rht256_quant(torch::Tensor hidden, torch::Tensor gate) {
    return py_gated_rht256_quant_impl<krea2::GatedActKind::SiTU>(hidden, gate);
}

std::tuple<torch::Tensor, torch::Tensor> py_sigmoid_gate_bhm_rht256_quant(torch::Tensor gate, torch::Tensor attn_bhm) {
    TORCH_CHECK(gate.is_xpu() && attn_bhm.is_xpu(), "Expected Intel XPU tensors");
    TORCH_CHECK(gate.scalar_type() == torch::kBFloat16 && attn_bhm.scalar_type() == torch::kBFloat16,
                "Expected BF16 tensors");
    TORCH_CHECK(gate.dim() == 3 && attn_bhm.dim() == 4, "gate must be [B,M,K] and attn_bhm must be [B,H,M,128]");
    const int B = static_cast<int>(gate.size(0));
    const int M = static_cast<int>(gate.size(1));
    const int K = static_cast<int>(gate.size(2));
    TORCH_CHECK(K % 256 == 0 && attn_bhm.size(0) == B && attn_bhm.size(1) == K / 128 &&
                attn_bhm.size(2) == M && attn_bhm.size(3) == 128,
                "Shape mismatch between gate [B,M,K] and attn_bhm [B,K/128,M,128]");
    auto gc = (gate.stride(2) == 1) ? gate : gate.contiguous();
    auto ac = attn_bhm.contiguous();
    auto x_q = torch::empty({B * M, K}, gc.options().dtype(torch::kInt8));
    auto x_s = torch::empty({B * M}, gc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(gc);
    krea2::sycl_fused_sigmoid_gate_bhm_rht256_quant_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(gc.data_ptr()),
        reinterpret_cast<const krea2::bf16_raw_t*>(ac.data_ptr()),
        x_q.data_ptr<int8_t>(),
        x_s.data_ptr<float>(),
        B, M, K, gc.stride(0), gc.stride(1));
    return std::make_tuple(x_q, x_s);
}

std::tuple<torch::Tensor, torch::Tensor> py_rht256_bhm_quant(torch::Tensor attn_bhm) {
    TORCH_CHECK(attn_bhm.is_xpu(), "Expected Intel XPU tensor");
    TORCH_CHECK(attn_bhm.scalar_type() == torch::kBFloat16, "Expected BF16 tensor");
    TORCH_CHECK(attn_bhm.dim() == 4 && attn_bhm.size(3) == 128 && (attn_bhm.size(1) % 2 == 0),
                "attn_bhm must be [B,H,M,128] with even H");
    const int B = static_cast<int>(attn_bhm.size(0));
    const int H = static_cast<int>(attn_bhm.size(1));
    const int M = static_cast<int>(attn_bhm.size(2));
    const int K = H * 128;
    auto ac = attn_bhm.contiguous();
    auto x_q = torch::empty({B * M, K}, ac.options().dtype(torch::kInt8));
    auto x_s = torch::empty({B * M}, ac.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(ac);
    krea2::sycl_fused_bhm_rht256_quant_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(ac.data_ptr()),
        x_q.data_ptr<int8_t>(),
        x_s.data_ptr<float>(),
        B, M, K);
    return std::make_tuple(x_q, x_s);
}

torch::Tensor py_transpose_bmd_to_bhm_bf16(torch::Tensor x) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4,
                "x must be 4D [B, M, H, D] BF16 XPU tensor");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0), M = xc.size(1), H = xc.size(2), D = xc.size(3);
    auto out = torch::empty({B, H, M, D}, xc.options());
    sycl::queue& q = get_xpu_queue(xc);
    krea2::sycl_transpose_bmd_to_bhm_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
        reinterpret_cast<krea2::bf16_raw_t*>(out.data_ptr()),
        B, M, H, D, xc.stride(0), xc.stride(1), xc.stride(2));
    return out;
}

torch::Tensor py_transpose_2d_i8(torch::Tensor src, c10::optional<torch::Tensor> dst_opt = c10::nullopt) {
    TORCH_CHECK(src.is_xpu() && src.scalar_type() == torch::kInt8 && src.dim() == 2,
                "src must be 2D [R, C] int8 XPU tensor");
    auto sc = src.contiguous();
    const int64_t R = sc.size(0), C = sc.size(1);
    torch::Tensor out;
    if (dst_opt.has_value() && dst_opt->defined()) {
        TORCH_CHECK(dst_opt->is_xpu() && dst_opt->scalar_type() == torch::kInt8 &&
                    dst_opt->is_contiguous() && dst_opt->size(0) == C && dst_opt->size(1) == R,
                    "dst must be contiguous [C, R] int8 XPU tensor");
        out = *dst_opt;
    } else {
        out = torch::empty({C, R}, sc.options());
    }
    sycl::queue& q = get_xpu_queue(sc);
    krea2::sycl_transpose_2d_i8(q, sc.data_ptr<int8_t>(), out.data_ptr<int8_t>(), R, C);
    return out;
}

torch::Tensor py_transpose_bmd_bf16_to_bhm_fp16(torch::Tensor x) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4 && x.size(3) == 128,
                "x must be 4D [B, M, H, 128] BF16 XPU tensor");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0), M = xc.size(1), H = xc.size(2);
    auto out = torch::empty({B, H, M, 128}, xc.options().dtype(torch::kFloat16));
    sycl::queue& q = get_xpu_queue(xc);
    krea2::sycl_transpose_bmd_bf16_to_bhm_fp16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
        reinterpret_cast<sycl::half*>(out.data_ptr()),
        B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> py_head_rmsnorm_rope_quant_perblock_i8(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    int64_t block_size,
    bool smooth_k = false,
    c10::optional<torch::Tensor> freqs_opt = c10::nullopt) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4 && x.size(3) == 128,
                "x must be 4D [B, M, H, 128] BF16 XPU tensor");
    TORCH_CHECK(block_size == 32 || block_size == 64, "block_size must be 32 or 64");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0), M = xc.size(1), H = xc.size(2);
    const int64_t num_blks = (M + block_size - 1) / block_size;
    auto out_i8 = torch::empty({B, H, M, 128}, xc.options().dtype(torch::kInt8));
    auto scales = torch::empty({B, H, num_blks}, xc.options().dtype(torch::kFloat32));
    auto wf = weight.to(xc.device(), torch::kFloat32).reshape({128}).contiguous();
    torch::Tensor ff;
    const float* fp = nullptr;
    if (freqs_opt.has_value() && freqs_opt->defined()) {
        ff = freqs_opt->to(xc.device(), torch::kFloat32).contiguous();
        fp = ff.data_ptr<float>();
    }
    sycl::queue& q = get_xpu_queue(xc);
    const auto* xp = reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr());
    if (smooth_k) {
        auto partials = torch::empty({B, H, 8, 128}, xc.options().dtype(torch::kFloat32));
        krea2::sycl_head_rmsnorm_rope_kmean_partials_f32(
            q, xp, partials.data_ptr<float>(), wf.data_ptr<float>(), fp,
            static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        if (block_size == 32) {
            krea2::sycl_head_rmsnorm_rope_quant_perblock_i8<32, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), fp,
                partials.data_ptr<float>(), static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        } else {
            krea2::sycl_head_rmsnorm_rope_quant_perblock_i8<64, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), fp,
                partials.data_ptr<float>(), static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        }
    } else {
        if (block_size == 32) {
            krea2::sycl_head_rmsnorm_rope_quant_perblock_i8<32, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), fp,
                nullptr, static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        } else {
            krea2::sycl_head_rmsnorm_rope_quant_perblock_i8<64, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), fp,
                nullptr, static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        }
    }
    return std::make_tuple(out_i8, scales);
}

std::tuple<torch::Tensor, torch::Tensor> py_quant_perblock_bhm_i8(
    torch::Tensor x,
    int64_t block_size,
    bool smooth_mean = false) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4 && x.size(3) == 128,
                "x must be 4D [B, H, M, 128] BF16 XPU tensor");
    TORCH_CHECK(block_size == 32 || block_size == 64, "block_size must be 32 or 64");
    auto xc = x.contiguous();
    const int64_t B = xc.size(0), H = xc.size(1), M = xc.size(2);
    const int64_t num_blks = (M + block_size - 1) / block_size;
    auto out_i8 = torch::empty({B, H, M, 128}, xc.options().dtype(torch::kInt8));
    auto scales = torch::empty({B, H, num_blks}, xc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(xc);
    const auto* xp = reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr());
    if (smooth_mean) {
        auto partials = torch::empty({B, H, 8, 128}, xc.options().dtype(torch::kFloat32));
        krea2::sycl_bhm_mean_partials_bf16(q, xp, partials.data_ptr<float>(), B, H, M);
        if (block_size == 32) {
            krea2::sycl_quant_perblock_bhm_i8<32, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), partials.data_ptr<float>(), B, H, M);
        } else {
            krea2::sycl_quant_perblock_bhm_i8<64, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), partials.data_ptr<float>(), B, H, M);
        }
    } else {
        if (block_size == 32) {
            krea2::sycl_quant_perblock_bhm_i8<32, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), nullptr, B, H, M);
        } else {
            krea2::sycl_quant_perblock_bhm_i8<64, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), nullptr, B, H, M);
        }
    }
    return std::make_tuple(out_i8, scales);
}

std::tuple<torch::Tensor, torch::Tensor> py_rmsnorm_adaln_rht256_quant(
    torch::Tensor x,
    c10::optional<torch::Tensor> norm_w_opt,
    double eps,
    c10::optional<torch::Tensor> mod_scale_opt,
    c10::optional<torch::Tensor> mod_shift_opt) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 256 == 0, "x must be 2D [M, K] with K % 256 == 0");
    auto xc = x.contiguous();
    const int M = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    auto x_q = torch::empty({M, K}, xc.options().dtype(torch::kInt8));
    auto x_s = torch::empty({M}, xc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(xc);

    auto is_bf16_or_empty = [&](const c10::optional<torch::Tensor>& opt) -> bool {
        if (!opt.has_value() || !opt->defined()) return true;
        return opt->device() == xc.device() && opt->scalar_type() == torch::kBFloat16;
    };

    const bool all_bf16_params = (xc.scalar_type() == torch::kBFloat16) &&
                                 is_bf16_or_empty(norm_w_opt) &&
                                 is_bf16_or_empty(mod_scale_opt) &&
                                 is_bf16_or_empty(mod_shift_opt);

    if (all_bf16_params) {
        torch::Tensor nw_b, ms_b, msh_b;
        const krea2::bf16_raw_t* nw_p = nullptr;
        const krea2::bf16_raw_t* ms_p = nullptr;
        const krea2::bf16_raw_t* msh_p = nullptr;
        bool ms_2d = false, msh_2d = false;
        if (norm_w_opt.has_value() && norm_w_opt->defined()) {
            nw_b = norm_w_opt->contiguous();
            nw_p = reinterpret_cast<const krea2::bf16_raw_t*>(nw_b.data_ptr());
        }
        if (mod_scale_opt.has_value() && mod_scale_opt->defined()) {
            ms_b = mod_scale_opt->contiguous();
            ms_2d = (ms_b.numel() != K);
            ms_p = reinterpret_cast<const krea2::bf16_raw_t*>(ms_b.data_ptr());
        }
        if (mod_shift_opt.has_value() && mod_shift_opt->defined()) {
            msh_b = mod_shift_opt->contiguous();
            msh_2d = (msh_b.numel() != K);
            msh_p = reinterpret_cast<const krea2::bf16_raw_t*>(msh_b.data_ptr());
        }
        krea2::sycl_fused_rmsnorm_adaln_rht256_quant_t<krea2::bf16_raw_t, krea2::bf16_raw_t>(
            q, reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
            nw_p, static_cast<float>(eps), ms_p, ms_2d, msh_p, msh_2d,
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
        return std::make_tuple(x_q, x_s);
    }

    torch::Tensor nw_f, ms_f, msh_f;
    const float* nw_p = nullptr;
    const float* ms_p = nullptr;
    const float* msh_p = nullptr;
    bool ms_2d = false, msh_2d = false;
    if (norm_w_opt.has_value() && norm_w_opt->defined()) {
        nw_f = norm_w_opt->to(xc.device(), torch::kFloat32).reshape({K}).contiguous();
        nw_p = nw_f.data_ptr<float>();
    }
    if (mod_scale_opt.has_value() && mod_scale_opt->defined()) {
        ms_f = mod_scale_opt->to(xc.device(), torch::kFloat32).contiguous();
        ms_2d = (ms_f.numel() != K);
        ms_p = ms_f.data_ptr<float>();
    }
    if (mod_shift_opt.has_value() && mod_shift_opt->defined()) {
        msh_f = mod_shift_opt->to(xc.device(), torch::kFloat32).contiguous();
        msh_2d = (msh_f.numel() != K);
        msh_p = msh_f.data_ptr<float>();
    }

    if (xc.scalar_type() == torch::kBFloat16) {
        krea2::sycl_fused_rmsnorm_adaln_rht256_quant_t<krea2::bf16_raw_t, float>(
            q, reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
            nw_p, static_cast<float>(eps), ms_p, ms_2d, msh_p, msh_2d,
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    } else if (xc.scalar_type() == torch::kFloat16) {
        krea2::sycl_fused_rmsnorm_adaln_rht256_quant_t<sycl::half, float>(
            q, reinterpret_cast<const sycl::half*>(xc.data_ptr()),
            nw_p, static_cast<float>(eps), ms_p, ms_2d, msh_p, msh_2d,
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    } else {
        auto xf = xc.to(torch::kFloat32).contiguous();
        krea2::sycl_fused_rmsnorm_adaln_rht256_quant_t<float, float>(
            q, xf.data_ptr<float>(), nw_p, static_cast<float>(eps), ms_p, ms_2d, msh_p, msh_2d,
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K);
    }
    return std::make_tuple(x_q, x_s);
}

torch::Tensor py_head_rmsnorm_transpose_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    c10::optional<torch::Tensor> freqs_opt = c10::nullopt) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4,
                "x must be 4D [B, M, H, D] BF16 XPU tensor");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0);
    const int64_t M = xc.size(1);
    const int64_t H = xc.size(2);
    const int64_t D = xc.size(3);
    auto out = torch::empty({B, H, M, D}, xc.options());
    auto wf = weight.to(xc.device(), torch::kFloat32).reshape({D}).contiguous();
    torch::Tensor ff;
    const float* fp = nullptr;
    if (freqs_opt.has_value() && freqs_opt->defined()) {
        ff = freqs_opt->to(xc.device(), torch::kFloat32).contiguous();
        fp = ff.data_ptr<float>();
    }
    sycl::queue& q = get_xpu_queue(xc);
    krea2::sycl_head_rmsnorm_transpose_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
        reinterpret_cast<krea2::bf16_raw_t*>(out.data_ptr()),
        wf.data_ptr<float>(),
        fp,
        static_cast<float>(eps),
        B, M, H, D,
        xc.stride(0), xc.stride(1), xc.stride(2));
    return out;
}

torch::Tensor py_head_rmsnorm_halfrope_transpose_bf16(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    c10::optional<torch::Tensor> rope_opt = c10::nullopt) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4 && x.size(3) == 128,
                "x must be 4D [B, M, H, 128] BF16 XPU tensor");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0), M = xc.size(1), H = xc.size(2);
    auto out = torch::empty({B, H, M, 128}, xc.options());
    auto wf = weight.to(xc.device(), torch::kFloat32).reshape({128}).contiguous();
    torch::Tensor rf;
    const float* rp = nullptr;
    if (rope_opt.has_value() && rope_opt->defined()) {
        rf = rope_opt->to(xc.device(), torch::kFloat32).contiguous();
        rp = rf.data_ptr<float>();
    }
    sycl::queue& q = get_xpu_queue(xc);
    krea2::sycl_head_rmsnorm_halfrope_transpose_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr()),
        reinterpret_cast<krea2::bf16_raw_t*>(out.data_ptr()),
        wf.data_ptr<float>(), rp, static_cast<float>(eps),
        B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> py_head_rmsnorm_halfrope_quant_perblock_i8(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    int64_t block_size,
    bool smooth_k = false,
    c10::optional<torch::Tensor> rope_opt = c10::nullopt) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4 && x.size(3) == 128,
                "x must be 4D [B, M, H, 128] BF16 XPU tensor");
    TORCH_CHECK(block_size == 32 || block_size == 64, "block_size must be 32 or 64");
    auto xc = (x.stride(3) == 1) ? x : x.contiguous();
    const int64_t B = xc.size(0), M = xc.size(1), H = xc.size(2);
    const int64_t num_blks = (M + block_size - 1) / block_size;
    auto out_i8 = torch::empty({B, H, M, 128}, xc.options().dtype(torch::kInt8));
    auto scales = torch::empty({B, H, num_blks}, xc.options().dtype(torch::kFloat32));
    auto wf = weight.to(xc.device(), torch::kFloat32).reshape({128}).contiguous();
    torch::Tensor rf;
    const float* rp = nullptr;
    if (rope_opt.has_value() && rope_opt->defined()) {
        rf = rope_opt->to(xc.device(), torch::kFloat32).contiguous();
        rp = rf.data_ptr<float>();
    }
    sycl::queue& q = get_xpu_queue(xc);
    const auto* xp = reinterpret_cast<const krea2::bf16_raw_t*>(xc.data_ptr());
    if (smooth_k) {
        auto partials = torch::empty({B, H, 8, 128}, xc.options().dtype(torch::kFloat32));
        krea2::sycl_head_rmsnorm_halfrope_kmean_partials_f32(
            q, xp, partials.data_ptr<float>(), wf.data_ptr<float>(), rp,
            static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        if (block_size == 32) {
            krea2::sycl_head_rmsnorm_halfrope_quant_perblock_i8<32, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), rp,
                partials.data_ptr<float>(), static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        } else {
            krea2::sycl_head_rmsnorm_halfrope_quant_perblock_i8<64, true>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), rp,
                partials.data_ptr<float>(), static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        }
    } else {
        if (block_size == 32) {
            krea2::sycl_head_rmsnorm_halfrope_quant_perblock_i8<32, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), rp,
                nullptr, static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        } else {
            krea2::sycl_head_rmsnorm_halfrope_quant_perblock_i8<64, false>(
                q, xp, out_i8.data_ptr<int8_t>(), scales.data_ptr<float>(), wf.data_ptr<float>(), rp,
                nullptr, static_cast<float>(eps), B, M, H, xc.stride(0), xc.stride(1), xc.stride(2));
        }
    }
    return std::make_tuple(out_i8, scales);
}

torch::Tensor py_vae_rmsnorm_silu_nhwc_bf16(
    torch::Tensor x,
    torch::Tensor scale,
    torch::Tensor norm,
    c10::optional<torch::Tensor> silu_lut_opt = c10::nullopt) {
    TORCH_CHECK(x.is_xpu() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4,
                "x must be 4D [B, C, H, W] BF16 XPU tensor");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast), "x must be channels_last contiguous");
    const int64_t C = x.size(1);
    TORCH_CHECK(C == 96 || C == 192 || C == 384, "C must be 96, 192, or 384, got ", C);
    const int64_t M = x.numel() / C;
    auto sc = scale.to(x.device(), torch::kBFloat16).reshape({C}).contiguous();
    auto nf = norm.to(x.device(), torch::kFloat32).contiguous();
    TORCH_CHECK(nf.numel() == M, "norm numel mismatch: ", nf.numel(), " vs ", M);
    auto out = torch::empty_like(x);
    const krea2::bf16_raw_t* lut_p = nullptr;
    torch::Tensor lut_c;
    if (silu_lut_opt.has_value() && silu_lut_opt->defined()) {
        TORCH_CHECK(silu_lut_opt->is_xpu() && silu_lut_opt->scalar_type() == torch::kBFloat16 &&
                    silu_lut_opt->numel() == 65536, "silu_lut must be 65536-entry BF16 XPU tensor");
        lut_c = silu_lut_opt->contiguous();
        lut_p = reinterpret_cast<const krea2::bf16_raw_t*>(lut_c.data_ptr());
    }
    sycl::queue& q = get_xpu_queue(x);
    krea2::sycl_vae_rmsnorm_silu_nhwc_bf16(
        q,
        reinterpret_cast<const krea2::bf16_raw_t*>(x.data_ptr()),
        reinterpret_cast<const krea2::bf16_raw_t*>(sc.data_ptr()),
        nf.data_ptr<float>(),
        lut_p,
        reinterpret_cast<krea2::bf16_raw_t*>(out.data_ptr()),
        M, C);
    return out;
}

torch::Tensor py_onednn_w8a8_gemm(
    torch::Tensor x_q,
    torch::Tensor w_mat,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_opt,
    c10::optional<torch::Tensor> residual_opt,
    bool weight_is_tn,
    bool out_is_bf16) {
    TORCH_CHECK(x_q.scalar_type() == torch::kInt8 && w_mat.scalar_type() == torch::kInt8, "x_q and w_mat must be int8");
    TORCH_CHECK(x_q.dim() == 2 && w_mat.dim() == 2, "x_q and w_mat must be 2D");
    auto xqc = x_q.contiguous();
    auto wc = w_mat.contiguous();
    const int64_t M = xqc.size(0);
    const int64_t K = xqc.size(1);
    const int64_t N = weight_is_tn ? wc.size(0) : wc.size(1);
    const int64_t K_w = weight_is_tn ? wc.size(1) : wc.size(0);
    TORCH_CHECK(K == K_w, "Inner dim K mismatch: ", K, " vs ", K_w);

    auto xs = x_scale.to(xqc.device(), torch::kFloat32).reshape({M}).contiguous();
    auto ws = w_scale.to(xqc.device(), torch::kFloat32).reshape({N}).contiguous();

    auto out_dt = out_is_bf16 ? torch::kBFloat16 : torch::kFloat32;
    auto out = torch::empty({M, N}, xqc.options().dtype(out_dt));

    torch::Tensor bias_f, res_t;
    const float* bias_p = nullptr;
    const void* res_p = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        bias_f = bias_opt->to(xqc.device(), torch::kFloat32).reshape({N}).contiguous();
        bias_p = bias_f.data_ptr<float>();
    }
    if (residual_opt.has_value() && residual_opt->defined()) {
        res_t = residual_opt->to(xqc.device(), out_dt).reshape({M, N}).contiguous();
        res_p = res_t.data_ptr();
    }

    sycl::queue& q = get_xpu_queue(xqc);
    krea2::onednn_w8a8_gemm_fused_epilogue_ex(
        q,
        xqc.data_ptr<int8_t>(),
        wc.data_ptr<int8_t>(),
        xs.data_ptr<float>(),
        ws.data_ptr<float>(),
        bias_p,
        res_p,
        out.data_ptr(),
        M, N, K,
        weight_is_tn,
        out_is_bf16,
        /*wait_stream=*/false);
    return out;
}

}  // namespace

PYBIND11_MODULE(_krea2_xpu_sycl, m) {
    m.doc() = "Native SYCL 2020 + Intel oneDNN v3.11.2 (Xe3 ptl-h AOT) backend for Krea 2 W8A8 ConvRot";
    m.def("rht256_quant", &py_rht256_quant, "Fused SYCL 2020 Radix-4 RHT256 + dynamic INT8 quant (BF16/FP16/FP32)");
    m.def("swiglu_rht256_quant", &py_swiglu_rht256_quant, "Fused 1-pass SLM SYCL 2020 SwiGLU + Radix-4 RHT256 + INT8 quant");
    m.def("situ_rht256_quant", &py_situ_rht256_quant,
          "Fused 2KB-SLM SYCL 2020 MOSS-Image SiTU ([hidden|gate]) + Radix-4 RHT256 + INT8 quant");
    m.def("sigmoid_gate_rht256_quant", &py_sigmoid_gate_rht256_quant,
          "Fused 1-pass SLM SYCL 2020 Attention Gate (sigmoid(gate)*x) + Radix-4 RHT256 + INT8 quant");
    m.def("sigmoid_gate_bhm_rht256_quant", &py_sigmoid_gate_bhm_rht256_quant,
          "Zero-copy [B,H,M,128] SDPA output + strided [B,M,D] gate -> sigmoid*attn + RHT256 + INT8 quant");
    m.def("rht256_bhm_quant", &py_rht256_bhm_quant,
          "Zero-copy [B,H,M,128] SDPA output -> direct RHT256 + INT8 quant (skips transpose copy for MOSS/Flux/DiT)");
    m.def("transpose_bmd_to_bhm_bf16", &py_transpose_bmd_to_bhm_bf16,
          "Vectorized zero-copy strided [B,M,H,D] -> contiguous [B,H,M,D] BF16 transpose");
    m.def("transpose_2d_i8", &py_transpose_2d_i8,
          py::arg("src"), py::arg("dst") = c10::nullopt,
          "Bank-conflict-free 64x64 SLM SYCL 2D INT8 transpose ([R,C] -> [C,R])");
    m.def("transpose_bmd_bf16_to_bhm_fp16", &py_transpose_bmd_bf16_to_bhm_fp16,
          "Vectorized zero-copy strided [B,M,H,128] BF16 -> contiguous [B,H,M,128] FP16 transpose (for SageAttention V)");
    m.def("head_rmsnorm_rope_quant_perblock_i8", &py_head_rmsnorm_rope_quant_perblock_i8,
          py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("block_size"),
          py::arg("smooth_k") = false, py::arg("freqs") = c10::nullopt,
          "Fused strided QK-Norm + 3-Axis RoPE + optional exact FP32 K-mean smooth + Per-Block INT8 quant");
    m.def("quant_perblock_bhm_i8", &py_quant_perblock_bhm_i8,
          py::arg("x"), py::arg("block_size"), py::arg("smooth_mean") = false,
          "SYCL Per-Block INT8 quantizer for [B,H,M,128] BF16 tensors (+ optional exact channel mean smooth)");
    m.def("rmsnorm_adaln_rht256_quant", &py_rmsnorm_adaln_rht256_quant,
          "Single-launch 2KB-SLM SYCL 2020 RMSNorm + AdaLN + Radix-4 RHT256 + INT8 quant");
    m.def("head_rmsnorm_transpose_bf16", &py_head_rmsnorm_transpose_bf16,
          py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("freqs") = c10::nullopt,
          "Zero-copy strided FP32-accurate BF16 per-head RMSNorm + optional 3-axis RoPE + [B,M,H,D]->[B,H,M,D] transpose");
    m.def("head_rmsnorm_halfrope_transpose_bf16", &py_head_rmsnorm_halfrope_transpose_bf16,
          py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("rope") = c10::nullopt,
          "Zero-copy strided BF16 per-head RMSNorm + MOSS half-split RoPE + [B,M,H,128]->[B,H,M,128] transpose");
    m.def("head_rmsnorm_halfrope_quant_perblock_i8", &py_head_rmsnorm_halfrope_quant_perblock_i8,
          py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("block_size"),
          py::arg("smooth_k") = false, py::arg("rope") = c10::nullopt,
          "Fused strided QK-Norm + MOSS half-split RoPE + optional FP32 K-mean smooth + Per-Block INT8 quant");
    m.def("vae_rmsnorm_silu_nhwc_bf16", &py_vae_rmsnorm_silu_nhwc_bf16,
          py::arg("x"), py::arg("scale"), py::arg("norm"), py::arg("silu_lut") = c10::nullopt,
          "Bit-exact NHWC BF16 VAE RMSNorm + optional SiLU LUT (C in {96, 192, 384})");
    m.def("onednn_w8a8_gemm", &py_onednn_w8a8_gemm,
          "Cached Intel oneDNN v3.11.2 s8*s8->bf16/f32 GEMM with fused scale+bias+residual post-ops");
}
