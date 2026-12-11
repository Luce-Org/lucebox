// Parity test for maskless causal fattn-rdna-wmma (D=256, Q8_0 and F16 KV)
// on RDNA4 (gfx1201) and RDNA3.5 (gfx1151).
//
// Compares maskless causal flash_attn_ext (mask == nullptr, op_params[4] == 'CAUS',
// via both src[6] device I32 causal_kv_start and op_params[5] immediate) against
// explicit F16 causal mask flash_attn_ext on GPU within <= 1e-3 across
// nq in {8, 16, 512} and S_kv in {64, 512, 4096}.
//
// Also verifies dynamic causal_kv_start updates across repeated graph computes
// (HIP graph capture + replay safety) and sinks=true/false.
//
// Exits 77 (ctest SKIP) if no gfx12/gfx1151 HIP device is present.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int D  = 256;
constexpr int Hq = 24;
constexpr int Hk = 4;
constexpr float MASKLESS_VS_MASKED_TOL = 1.0e-3f;

uint32_t g_rng = 0x51a7c3d9u;
float next_float() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((int32_t)(g_rng >> 8) - 8388608) / 8388608.0f;
}

struct CaseSpec {
    int  S_kv;
    int  nq;
    bool q8_0;
    bool use_device_cs;
    bool sinks;
    int  cs_override; // < 0 means std::max(0, S_kv - nq)
};

bool run_case(ggml_backend_t gpu, int dev, const char * arch, const CaseSpec & c) {
    const ggml_type kv_type = c.q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const float scale = 1.0f / std::sqrt((float) D);
    const int cs = (c.cs_override >= 0) ? c.cs_override : std::max(0, c.S_kv - c.nq);

    ggml_init_params params = { 8u << 20, nullptr, true };
    ggml_context * ctx_m = ggml_init(params); // explicit F16 mask
    ggml_context * ctx_c = ggml_init(params); // maskless causal
    if (!ctx_m || !ctx_c) {
        if (ctx_m) ggml_free(ctx_m);
        if (ctx_c) ggml_free(ctx_c);
        return false;
    }

    // ── Explicit F16 causal mask graph ──
    ggml_tensor * Qm    = ggml_new_tensor_3d(ctx_m, GGML_TYPE_F32, D, c.nq, Hq);
    ggml_tensor * Km    = ggml_new_tensor_3d(ctx_m, kv_type, D, c.S_kv, Hk);
    ggml_tensor * Vm    = ggml_new_tensor_3d(ctx_m, kv_type, D, c.S_kv, Hk);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx_m, GGML_TYPE_F16, c.S_kv, c.nq);
    ggml_set_input(Qm); ggml_set_input(Km); ggml_set_input(Vm); ggml_set_input(mask);
    ggml_tensor * out_m = ggml_flash_attn_ext(ctx_m, Qm, Km, Vm, mask, scale, 0.0f, 0.0f);
    if (c.sinks) {
        ggml_tensor * sm = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, Hq);
        ggml_set_input(sm);
        ggml_flash_attn_ext_add_sinks(out_m, sm);
    }
    ggml_set_output(out_m);
    ggml_cgraph * gf_m = ggml_new_graph(ctx_m);
    ggml_build_forward_expand(gf_m, out_m);

    // ── Maskless causal graph ──
    ggml_tensor * Qc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D, c.nq, Hq);
    ggml_tensor * Kc    = ggml_new_tensor_3d(ctx_c, kv_type, D, c.S_kv, Hk);
    ggml_tensor * Vc    = ggml_new_tensor_3d(ctx_c, kv_type, D, c.S_kv, Hk);
    ggml_set_input(Qc); ggml_set_input(Kc); ggml_set_input(Vc);
    ggml_tensor * out_c = ggml_flash_attn_ext(ctx_c, Qc, Kc, Vc, nullptr, scale, 0.0f, 0.0f);
    out_c->op_params[4] = 0x43415553; // 'CAUS'
    ggml_tensor * cs_ten = nullptr;
    if (c.use_device_cs) {
        cs_ten = ggml_new_tensor_1d(ctx_c, GGML_TYPE_I32, 1);
        ggml_set_input(cs_ten);
        out_c->op_params[5] = 0;
        out_c->src[6] = cs_ten;
    } else {
        out_c->op_params[5] = (c.S_kv >= c.nq && c.cs_override < 0) ? -1 : cs;
        out_c->src[6] = nullptr;
    }
    if (c.sinks) {
        ggml_tensor * sc = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, Hq);
        ggml_set_input(sc);
        ggml_flash_attn_ext_add_sinks(out_c, sc);
    }
    ggml_set_output(out_c);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c);
    ggml_build_forward_expand(gf_c, out_c);

    ggml_gallocr_t ga_m = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    ggml_gallocr_t ga_c = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    auto cleanup = [&]() {
        if (ga_m) ggml_gallocr_free(ga_m);
        if (ga_c) ggml_gallocr_free(ga_c);
        ggml_free(ctx_m);
        ggml_free(ctx_c);
    };
    if (!ga_m || !ga_c ||
        !ggml_gallocr_alloc_graph(ga_m, gf_m) ||
        !ggml_gallocr_alloc_graph(ga_c, gf_c)) {
        cleanup();
        return false;
    }

    // Shared inputs
    std::vector<float> qv(ggml_nelements(Qm));
    for (float & x : qv) x = next_float();
    ggml_backend_tensor_set(Qm, qv.data(), 0, ggml_nbytes(Qm));
    ggml_backend_tensor_set(Qc, qv.data(), 0, ggml_nbytes(Qc));

    const size_t n_kv_rows = (size_t) c.S_kv * Hk;
    std::vector<float> k_f32(n_kv_rows * D), v_f32(n_kv_rows * D);
    for (float & x : k_f32) x = next_float();
    for (float & x : v_f32) x = next_float();

    if (c.q8_0) {
        std::vector<uint8_t> k_q8(ggml_nbytes(Km)), v_q8(ggml_nbytes(Vm));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, k_f32.data(), k_q8.data(), 0, (int64_t) n_kv_rows, D, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, v_f32.data(), v_q8.data(), 0, (int64_t) n_kv_rows, D, nullptr);
        ggml_backend_tensor_set(Km, k_q8.data(), 0, k_q8.size());
        ggml_backend_tensor_set(Vm, v_q8.data(), 0, v_q8.size());
        ggml_backend_tensor_set(Kc, k_q8.data(), 0, k_q8.size());
        ggml_backend_tensor_set(Vc, v_q8.data(), 0, v_q8.size());
    } else {
        std::vector<ggml_fp16_t> k_f16(n_kv_rows * D), v_f16(n_kv_rows * D);
        for (size_t i = 0; i < k_f16.size(); ++i) k_f16[i] = ggml_fp32_to_fp16(k_f32[i]);
        for (size_t i = 0; i < v_f16.size(); ++i) v_f16[i] = ggml_fp32_to_fp16(v_f32[i]);
        ggml_backend_tensor_set(Km, k_f16.data(), 0, k_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(Vm, v_f16.data(), 0, v_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(Kc, k_f16.data(), 0, k_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(Vc, v_f16.data(), 0, v_f16.size() * sizeof(ggml_fp16_t));
    }

    std::vector<ggml_fp16_t> mv((size_t) c.S_kv * c.nq);
    for (int q = 0; q < c.nq; ++q) {
        for (int kv = 0; kv < c.S_kv; ++kv) {
            const float val = (kv <= cs + q) ? 0.0f : -INFINITY;
            mv[(size_t) q * c.S_kv + kv] = ggml_fp32_to_fp16(val);
        }
    }
    ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));

    if (cs_ten) {
        const int32_t cs_i32 = cs;
        ggml_backend_tensor_set(cs_ten, &cs_i32, 0, sizeof(cs_i32));
    }

    if (c.sinks) {
        std::vector<float> sv(Hq);
        for (float & v : sv) v = 2.0f * next_float();
        ggml_backend_tensor_set(out_m->src[4], sv.data(), 0, sv.size() * sizeof(float));
        ggml_backend_tensor_set(out_c->src[4], sv.data(), 0, sv.size() * sizeof(float));
    }

    const size_t mma_before = ggml_backend_cuda_get_fattn_mma256_launch_count();
    if (ggml_backend_graph_compute(gpu, gf_m) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(gpu, gf_c) != GGML_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    const size_t mma_delta = ggml_backend_cuda_get_fattn_mma256_launch_count() - mma_before;
    const bool route_ok = (c.S_kv % 256 != 0) || (mma_delta >= 2);

    std::vector<float> got_m(ggml_nelements(out_m)), got_c(ggml_nelements(out_c));
    ggml_backend_tensor_get(out_m, got_m.data(), 0, ggml_nbytes(out_m));
    ggml_backend_tensor_get(out_c, got_c.data(), 0, ggml_nbytes(out_c));

    float max_diff = 0.0f;
    bool nonfinite = false;
    for (size_t i = 0; i < got_m.size(); ++i) {
        if (!std::isfinite(got_m[i]) || !std::isfinite(got_c[i])) {
            nonfinite = true;
            break;
        }
        max_diff = std::max(max_diff, std::fabs(got_m[i] - got_c[i]));
    }

    const bool pass = route_ok && !nonfinite && max_diff <= MASKLESS_VS_MASKED_TOL;
    std::printf(
        "[fattn-maskless-causal] dev=%d (%s) S_kv=%d nq=%d kv=%s cs=%d(%s)%s max_diff=%.3e (tol=%.1e) mma=%zu %s\n",
        dev, arch, c.S_kv, c.nq, c.q8_0 ? "q8_0" : "f16", cs,
        c.use_device_cs ? "dev" : "imm", c.sinks ? " sinks" : "",
        max_diff, MASKLESS_VS_MASKED_TOL, mma_delta, pass ? "PASS" : "FAIL");

    cleanup();
    return pass;
}

// Verifies that reusing the same maskless-causal graph across computes with a
// changing device causal_kv_start (src[6]) updates the causal bound accurately
// even when HIP graph capture & replay is active.
bool test_dynamic_causal_start_replay(ggml_backend_t gpu, int dev, const char * arch) {
    const int S_kv = 512, nq = 16;
    const float scale = 1.0f / std::sqrt((float) D);

    ggml_init_params params = { 16u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * Q      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, nq, Hq);
    ggml_tensor * K      = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, S_kv, Hk);
    ggml_tensor * V      = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, S_kv, Hk);
    ggml_tensor * cs_ten = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(Q); ggml_set_input(K); ggml_set_input(V); ggml_set_input(cs_ten);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
    out->op_params[4] = 0x43415553;
    out->op_params[5] = 0;
    out->src[6] = cs_ten;
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // Explicit F16 causal-masked reference graph sharing the same Q/K/V data.
    ggml_context * ctx_ref = ggml_init(params);
    ggml_tensor * Qr   = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, D, nq, Hq);
    ggml_tensor * Kr   = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_Q8_0, D, S_kv, Hk);
    ggml_tensor * Vr   = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_Q8_0, D, S_kv, Hk);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx_ref, GGML_TYPE_F16, S_kv, nq);
    ggml_set_input(Qr); ggml_set_input(Kr); ggml_set_input(Vr); ggml_set_input(mask);
    ggml_tensor * out_ref = ggml_flash_attn_ext(ctx_ref, Qr, Kr, Vr, mask, scale, 0.0f, 0.0f);
    ggml_set_output(out_ref);
    ggml_cgraph * gf_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(gf_ref, out_ref);

    ggml_gallocr_t ga     = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    ggml_gallocr_t ga_ref = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    if (!ga || !ga_ref ||
        !ggml_gallocr_alloc_graph(ga, gf) ||
        !ggml_gallocr_alloc_graph(ga_ref, gf_ref)) {
        if (ga)     ggml_gallocr_free(ga);
        if (ga_ref) ggml_gallocr_free(ga_ref);
        ggml_free(ctx);
        ggml_free(ctx_ref);
        return false;
    }

    std::vector<float> qv(ggml_nelements(Q));
    for (float & x : qv) x = next_float();
    const size_t n_kv_rows = (size_t) S_kv * Hk;
    std::vector<float> k_f32(n_kv_rows * D), v_f32(n_kv_rows * D);
    for (float & x : k_f32) x = next_float();
    for (float & x : v_f32) x = next_float();
    std::vector<uint8_t> k_q8(ggml_nbytes(K)), v_q8(ggml_nbytes(V));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, k_f32.data(), k_q8.data(), 0, (int64_t) n_kv_rows, D, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, v_f32.data(), v_q8.data(), 0, (int64_t) n_kv_rows, D, nullptr);
    ggml_backend_tensor_set(Q,  qv.data(),   0, ggml_nbytes(Q));
    ggml_backend_tensor_set(K,  k_q8.data(), 0, k_q8.size());
    ggml_backend_tensor_set(V,  v_q8.data(), 0, v_q8.size());
    ggml_backend_tensor_set(Qr, qv.data(),   0, ggml_nbytes(Qr));
    ggml_backend_tensor_set(Kr, k_q8.data(), 0, k_q8.size());
    ggml_backend_tensor_set(Vr, v_q8.data(), 0, v_q8.size());

    std::vector<ggml_fp16_t> mv((size_t) S_kv * nq);
    std::vector<float> prev_out;
    bool ok = true;
    for (int step = 0; step < 4; ++step) {
        const int32_t cs_val = 64 + step * 64;
        for (int q = 0; q < nq; ++q) {
            for (int kv = 0; kv < S_kv; ++kv) {
                mv[(size_t) q * S_kv + kv] = ggml_fp32_to_fp16((kv <= cs_val + q) ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(cs_ten, &cs_val, 0, sizeof(cs_val));
        if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(gpu, gf_ref) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        std::vector<float> cur(ggml_nelements(out)), ref(ggml_nelements(out_ref));
        ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
        ggml_backend_tensor_get(out_ref, ref.data(), 0, ggml_nbytes(out_ref));
        float ref_diff = 0.0f;
        bool nonfinite = false;
        for (size_t i = 0; i < cur.size(); ++i) {
            if (!std::isfinite(cur[i]) || !std::isfinite(ref[i])) {
                nonfinite = true;
                break;
            }
            ref_diff = std::max(ref_diff, std::fabs(cur[i] - ref[i]));
        }
        if (nonfinite || ref_diff > MASKLESS_VS_MASKED_TOL) {
            std::fprintf(stderr,
                "[fattn-maskless-causal] dev=%d (%s) dynamic cs=%d parity failed (nonfinite=%d max_diff=%.3e tol=%.1e)\n",
                dev, arch, cs_val, (int) nonfinite, ref_diff, MASKLESS_VS_MASKED_TOL);
            ok = false;
        }
        if (!prev_out.empty()) {
            float diff = 0.0f;
            for (size_t i = 0; i < cur.size(); ++i) diff = std::max(diff, std::fabs(cur[i] - prev_out[i]));
            if (!(diff > 1e-4f)) {
                std::fprintf(stderr,
                    "[fattn-maskless-causal] dev=%d (%s) dynamic cs=%d replay did not change output (diff=%.3e)\n",
                    dev, arch, cs_val, diff);
                ok = false;
            }
        }
        prev_out = std::move(cur);
    }
    std::printf("[fattn-maskless-causal] dev=%d (%s) dynamic causal_kv_start replay %s\n",
                dev, arch, ok ? "PASS" : "FAIL");

    ggml_gallocr_free(ga);
    ggml_gallocr_free(ga_ref);
    ggml_free(ctx);
    ggml_free(ctx_ref);
    return ok;
}

}  // namespace

int main() {
#if !defined(GGML_USE_HIP)
    std::printf("[fattn-maskless-causal] SKIP: HIP-only test\n");
    return 77;
#else
    int n_dev = ggml_backend_cuda_get_device_count();
    std::vector<int> devs;
    std::vector<std::string> arches;
    for (int d = 0; d < n_dev; ++d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) != hipSuccess) continue;
        std::string arch(prop.gcnArchName);
        if (arch.rfind("gfx12", 0) == 0 || arch.rfind("gfx1151", 0) == 0) {
            devs.push_back(d);
            arches.push_back(arch);
        }
    }
    if (devs.empty()) {
        std::printf("[fattn-maskless-causal] SKIP: no gfx12/gfx1151 HIP device\n");
        return 77;
    }

    const std::vector<CaseSpec> cases = {
        {   64,   8, true,  true,  false, -1 },
        {   64,  16, true,  false, false, -1 },
        {   64, 512, true,  true,  false,  0 },
        {  512,   8, true,  true,  false, -1 },
        {  512,  16, true,  false, false, -1 },
        {  512, 512, true,  true,  false, -1 },
        { 4096,   8, true,  true,  false, -1 },
        { 4096,  16, true,  true,  true,  -1 },
        { 4096, 512, true,  false, false, -1 },
        {  512,  16, false, true,  false, -1 },
    };

    bool ok = true;
    for (size_t di = 0; di < devs.size(); ++di) {
        const int dev = devs[di];
        const char * arch = arches[di].c_str();
        ggml_backend_t gpu = ggml_backend_cuda_init(dev);
        if (!gpu) {
            std::fprintf(stderr, "[fattn-maskless-causal] FAIL: ggml_backend_cuda_init(%d) failed\n", dev);
            return 1;
        }
        for (const CaseSpec & c : cases) {
            ok = run_case(gpu, dev, arch, c) && ok;
        }
        ok = test_dynamic_causal_start_replay(gpu, dev, arch) && ok;
        ggml_backend_free(gpu);
    }

    std::printf("[fattn-maskless-causal] %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
#endif
}
