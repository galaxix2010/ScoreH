// ScoreH C ABI over the vendored prompt GEMM (prompt_gemm.cu / prompt_gemm.hpp, MIT, see LICENSE).
//
// One call:
//   y[nrows][w_rows] = quantize_rule_E(x)[nrows][w_cols]  x  W[w_rows][w_cols]
// with W read in place from its GGUF blocks (Q8_0 = 8, Q4_K = 12, Q6_K = 14; no repack, no cuBLAS).
// The activation image (40 B per 32 values: f32 d, f32 s, int8 q[32]) and the device bounds
// array {0, nrows} are cached here; their size follows the largest (nrows, w_cols) seen so far.
//
// Limitations (same as the reference kernel, see prompt_gemm.hpp):
//   - single current CUDA device, one static cache (rebuild it after switching devices);
//   - the cache is process-wide and calls are serialised by a mutex: a caller may use several
//     streams, but concurrent calls run back-to-back on the host (kernels themselves stay async);
//   - no synchronisation: the caller must order the stream (or sync before reading y);
//   - Q5_K / IQ4_XS weights are not supported (sh_pgemm_run returns 2) - keep the old path for them.
#include "prompt_gemm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {

constexpr int kQ8_0 = 8;
constexpr int kQ4_K = 12;
constexpr int kQ5_K = 13;
constexpr int kQ6_K = 14;
constexpr int kIQ4_XS = 23;

char g_err[512] = {0};
void* g_xq = nullptr;
std::size_t g_xq_bytes = 0;
std::int32_t* g_bounds = nullptr;
std::mutex g_mu;

void set_err(const char* fmt, long long a = 0, long long b = 0) {
    std::snprintf(g_err, sizeof(g_err), fmt, a, b);
}

bool type_ok(int t) { return t == kQ8_0 || t == kQ4_K || t == kQ5_K || t == kQ6_K || t == kIQ4_XS; }
int block_elems(int t) { return t == kQ8_0 ? 32 : 256; }

}  // namespace

extern "C" {

__declspec(dllexport) const char* sh_pgemm_last_error(void) { return g_err; }

__declspec(dllexport) int sh_pgemm_supported(int type) { return type_ok(type) ? 1 : 0; }

__declspec(dllexport) int sh_pgemm_fits(int type, long long w_rows) {
    return type_ok(type) && w_rows > 0 && w_rows <= (1ll << 24) ? 1 : 0;
}

__declspec(dllexport) unsigned long long sh_pgemm_q8_bytes(long long rows, long long cols) {
    return static_cast<unsigned long long>(strata::hy4_flash::pgemm::q8_bytes(rows, cols));
}

__declspec(dllexport) unsigned long long sh_pgemm_matrix_bytes(int type, long long rows, long long cols) {
    return static_cast<unsigned long long>(strata::hy4_flash::pgemm::matrix_bytes(type, rows, cols));
}

// Row-packed (w_rows x w_cols) activation image size: ceil(w_cols / 32) * 40 bytes per row.
__declspec(dllexport) unsigned long long sh_pgemm_act_row_bytes(long long w_cols) {
    if (w_cols <= 0) return 0;
    return static_cast<unsigned long long>((w_cols + 31) / 32) * 40ull;
}

// Test hook: path 0 = automatic (tensor cores on sm_80+, else dp4a), 1 = force dp4a; cfg -1 = auto, 0..2 = tile.
__declspec(dllexport) void sh_pgemm_test_force(int path, int cfg) {
    strata::hy4_flash::pgemm::test_force(path, cfg);
}

// Free the cached activation image / bounds buffer (e.g. before closing the process or switching GPUs).
__declspec(dllexport) int sh_pgemm_release_cache(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_xq != nullptr) { cudaFree(g_xq); g_xq = nullptr; g_xq_bytes = 0; }
    if (g_bounds != nullptr) { cudaFree(g_bounds); g_bounds = nullptr; }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_release_cache: %s", cudaGetErrorString(e));
        return 4;
    }
    return 0;
}

// y[nrows][w_rows] = int8-activation GEMM of W[w_rows][w_cols] (GGUF blocks in place).
//   stream : cudaStream_t as void* (NULL/0 = the default stream)
//   w      : device pointer to w_rows * (w_cols / block_elems) blocks (2-byte aligned)
//   type   : 8 (Q8_0), 12 (Q4_K) or 14 (Q6_K)
//   x      : device pointer to float32 x[nrows][w_cols] (row stride w_cols)
//   y      : device pointer to float32 y[nrows][w_rows] (row stride w_rows), overwritten
// Returns 0 on success; 1 bad argument, 2 unsupported type, 3 product refused by pgemm,
// 4 CUDA allocation / copy / launch error. Does NOT synchronise.
__declspec(dllexport) int sh_pgemm_run(void* stream, const void* w, int type, long long w_rows,
                                        long long w_cols, const float* x, int nrows, float* y) {
    using namespace strata::hy4_flash::pgemm;
    std::lock_guard<std::mutex> lock(g_mu);
    g_err[0] = '\0';
    if (w == nullptr || x == nullptr || y == nullptr) { set_err("sh_pgemm_run: null pointer"); return 1; }
    if (type_ok(type) == false) { std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: type %d unsupported (Q8_0=8, Q4_K=12, Q6_K=14)", type); return 2; }
    if (w_rows <= 0 || w_rows > (1ll << 24) || w_cols <= 0 || (w_cols % block_elems(type)) != 0 || nrows <= 0) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: bad dims rows=%lld cols=%lld nrows=%d", w_rows, w_cols, nrows);
        return 1;
    }
    if ((reinterpret_cast<std::uintptr_t>(w) & 1u) != 0) { set_err("sh_pgemm_run: weight pointer is not 2-byte aligned"); return 1; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    // ---- cached device buffers: activation image + bounds {0, nrows}
    const std::size_t need = q8_bytes(nrows, w_cols);
    if (need == 0) { set_err("sh_pgemm_run: q8_bytes underflow"); return 1; }
    if (g_xq == nullptr || g_xq_bytes < need) {
        if (g_xq != nullptr) { cudaFree(g_xq); g_xq = nullptr; g_xq_bytes = 0; }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, need);
        if (e != cudaSuccess) {
            std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: cudaMalloc(%llu) failed: %s",
                          static_cast<unsigned long long>(need), cudaGetErrorString(e));
            return 4;
        }
        g_xq = p;
        g_xq_bytes = need;
    }
    if (g_bounds == nullptr) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&g_bounds), 2 * sizeof(std::int32_t));
        if (e != cudaSuccess) {
            std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: bounds cudaMalloc failed: %s", cudaGetErrorString(e));
            return 4;
        }
    }
    const std::int32_t hb[2] = {0, nrows};
    cudaError_t ce = cudaMemcpyAsync(g_bounds, hb, sizeof(hb), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: bounds copy failed: %s", cudaGetErrorString(ce));
        return 4;
    }

    Product p;
    p.w = w;
    p.type = type;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = g_xq;
    p.bounds = g_bounds;
    p.ids = nullptr;
    p.total_rows = nrows;
    p.max_rows = nrows;
    p.opt_rows = 0;
    p.dst = y;
    p.ld_dst = w_rows;

    Context ctx;
    if (!ctx.can_run(p)) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: product refused (type %d, w_rows %lld, w_cols %lld, nrows %d)",
                      type, w_rows, w_cols, nrows);
        return 3;
    }

    (void)cudaGetLastError();  // clear a stale sticky error from the caller before our launches
    quantize(x, nullptr, g_xq, type, w_cols, w_cols, nrows, stream);
    cudaError_t qe = cudaGetLastError();
    if (qe != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: quantize launch failed: %s", cudaGetErrorString(qe));
        return 4;
    }
    ctx.run(p, stream);
    cudaError_t re = cudaGetLastError();
    if (re != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_run: run launch failed: %s", cudaGetErrorString(re));
        return 4;
    }
    return 0;
}

// General Product: y[out_ids[r]*ld_y + j] = sum_k W_expert[out...] * x[x_ids[r]][k].
// Used by grouped MoE (n=256 experts, expert_bytes=stride, bounds=cumsum counts,
// x_ids=row_entry, out_ids=row_entry). x_ids / out_ids may be null for identity rows.
// bounds is a device int32[n+1] array. Does NOT synchronise.
__declspec(dllexport) int sh_pgemm_product(
        void* stream, const void* w, int type, long long w_rows, long long w_cols,
        long long expert_bytes, int n, const float* x, const int* x_ids,
        long long x_rows, long long x_ld, const int* bounds, const int* out_ids,
        long long max_rows, float* y, long long ld_y) {
    using namespace strata::hy4_flash::pgemm;
    std::lock_guard<std::mutex> lock(g_mu);
    g_err[0] = '\0';
    if (w == nullptr || x == nullptr || y == nullptr || bounds == nullptr) {
        set_err("sh_pgemm_product: null pointer");
        return 1;
    }
    if (type_ok(type) == false) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: type %d unsupported", type);
        return 2;
    }
    if (w_rows <= 0 || w_rows > (1ll << 24) || w_cols <= 0 ||
        (w_cols % block_elems(type)) != 0 || n <= 0 || x_rows <= 0 || x_ld < w_cols ||
        max_rows <= 0 || ld_y < w_rows || (expert_bytes & 1ll) != 0) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: bad dims rows=%lld cols=%lld n=%d x_rows=%lld",
                      w_rows, w_cols, n, x_rows);
        return 1;
    }
    if ((reinterpret_cast<std::uintptr_t>(w) & 1u) != 0) {
        set_err("sh_pgemm_product: weight pointer is not 2-byte aligned");
        return 1;
    }
    const std::size_t need = q8_bytes(x_rows, w_cols);
    if (need == 0) { set_err("sh_pgemm_product: q8_bytes underflow"); return 1; }
    if (g_xq == nullptr || g_xq_bytes < need) {
        if (g_xq != nullptr) { cudaFree(g_xq); g_xq = nullptr; g_xq_bytes = 0; }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, need);
        if (e != cudaSuccess) {
            std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: cudaMalloc(%llu) failed: %s",
                          static_cast<unsigned long long>(need), cudaGetErrorString(e));
            return 4;
        }
        g_xq = p;
        g_xq_bytes = need;
    }
    Product p;
    p.w = w;
    p.type = type;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.expert_bytes = static_cast<std::size_t>(expert_bytes);
    p.n = n;
    p.xq = g_xq;
    p.bounds = bounds;
    p.ids = out_ids;
    p.total_rows = x_rows;
    p.max_rows = max_rows;
    p.opt_rows = 0;
    p.dst = y;
    p.ld_dst = ld_y;
    Context ctx;
    if (!ctx.can_run(p)) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: product refused (type %d, w_rows %lld, w_cols %lld)",
                      type, w_rows, w_cols);
        return 3;
    }
    (void)cudaGetLastError();
    quantize(x, x_ids, g_xq, type, w_cols, x_ld, x_rows, stream);
    cudaError_t qe = cudaGetLastError();
    if (qe != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: quantize launch failed: %s", cudaGetErrorString(qe));
        return 4;
    }
    ctx.run(p, stream);
    cudaError_t re = cudaGetLastError();
    if (re != cudaSuccess) {
        std::snprintf(g_err, sizeof(g_err), "sh_pgemm_product: run launch failed: %s", cudaGetErrorString(re));
        return 4;
    }
    return 0;
}

}  // extern "C"
