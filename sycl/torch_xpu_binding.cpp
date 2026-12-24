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

template <bool IsSwiGLU>
std::tuple<torch::Tensor, torch::Tensor> py_gated_rht256_quant_impl(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.dim() == 2 && gate.sizes() == up.sizes(), "gate and up must be matching 2D [M, K]");
    TORCH_CHECK(gate.size(1) % 256 == 0, "K must be divisible by 256");
    // Zero-copy on row-strided slices like gu[:, :H], gu[:, H:] where inner stride == 1!
    auto gc = (gate.stride(1) == 1) ? gate : gate.contiguous();
    auto uc_t = (up.scalar_type() == gc.scalar_type()) ? up : up.to(gc.scalar_type());
    auto uc = (uc_t.stride(1) == 1) ? uc_t : uc_t.contiguous();
    const int M = static_cast<int>(gc.size(0));
    const int K = static_cast<int>(gc.size(1));
    const int64_t s_gm = gc.stride(0);
    const int64_t s_um = uc.stride(0);
    auto x_q = torch::empty({M, K}, gc.options().dtype(torch::kInt8));
    auto x_s = torch::empty({M}, gc.options().dtype(torch::kFloat32));
    sycl::queue& q = get_xpu_queue(gc);

    if (gc.scalar_type() == torch::kBFloat16) {
        krea2::sycl_fused_gated_rht256_quant_t<krea2::bf16_raw_t, IsSwiGLU>(
            q,
            reinterpret_cast<const krea2::bf16_raw_t*>(gc.data_ptr()),
            reinterpret_cast<const krea2::bf16_raw_t*>(uc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, s_gm, s_um);
    } else if (gc.scalar_type() == torch::kFloat16) {
        krea2::sycl_fused_gated_rht256_quant_t<sycl::half, IsSwiGLU>(
            q,
            reinterpret_cast<const sycl::half*>(gc.data_ptr()),
            reinterpret_cast<const sycl::half*>(uc.data_ptr()),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, s_gm, s_um);
    } else {
        auto gf = (gc.scalar_type() == torch::kFloat32 && gc.stride(1) == 1) ? gc : gc.to(torch::kFloat32).contiguous();
        auto uf = (uc.scalar_type() == torch::kFloat32 && uc.stride(1) == 1) ? uc : uc.to(torch::kFloat32).contiguous();
        krea2::sycl_fused_gated_rht256_quant_t<float, IsSwiGLU>(
            q, gf.data_ptr<float>(), uf.data_ptr<float>(),
            x_q.data_ptr<int8_t>(), x_s.data_ptr<float>(), M, K, gf.stride(0), uf.stride(0));
    }
    return std::make_tuple(x_q, x_s);
}

std::tuple<torch::Tensor, torch::Tensor> py_swiglu_rht256_quant(torch::Tensor gate, torch::Tensor up) {
    return py_gated_rht256_quant_impl<true>(gate, up);
}

std::tuple<torch::Tensor, torch::Tensor> py_sigmoid_gate_rht256_quant(torch::Tensor gate, torch::Tensor x) {
    return py_gated_rht256_quant_impl<false>(gate, x);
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
    m.def("sigmoid_gate_rht256_quant", &py_sigmoid_gate_rht256_quant,
          "Fused 1-pass SLM SYCL 2020 Attention Gate (sigmoid(gate)*x) + Radix-4 RHT256 + INT8 quant");
    m.def("rmsnorm_adaln_rht256_quant", &py_rmsnorm_adaln_rht256_quant,
          "Single-launch 2KB-SLM SYCL 2020 RMSNorm + AdaLN + Radix-4 RHT256 + INT8 quant");
    m.def("head_rmsnorm_transpose_bf16", &py_head_rmsnorm_transpose_bf16,
          py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("freqs") = c10::nullopt,
          "Zero-copy strided FP32-accurate BF16 per-head RMSNorm + optional 3-axis RoPE + [B,M,H,D]->[B,H,M,D] transpose");
    m.def("onednn_w8a8_gemm", &py_onednn_w8a8_gemm,
          "Cached Intel oneDNN v3.11.2 s8*s8->bf16/f32 GEMM with fused scale+bias+residual post-ops");
}
