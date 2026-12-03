// src/ling/lf_lt.cu - see lf_lt.hpp.
#include "lf_lt.hpp"

#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace lf::lt {
namespace {
constexpr size_t kWorkspace = (size_t) 64 << 20;
constexpr int kCandidates = 16;

struct Key {
    int ta, tb, m, n, k, lda, ldb, ldc, batch, acc;
    long long sa, sb, sc;
    bool operator<(const Key& o) const {
        return std::tie(ta, tb, m, n, k, lda, ldb, ldc, batch, acc, sa, sb, sc) <
               std::tie(o.ta, o.tb, o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.batch, o.acc, o.sa, o.sb, o.sc);
    }
};
struct Desc;
struct Pick {
    bool ok = false;
    hipblasLtMatmulAlgo_t algo{};
    Desc* desc = nullptr;   // (kept with the pick: a product is one call, not four creations and one call)
};
struct Dev {
    std::mutex mu;
    bool tried = false, live = false;
    hipblasLtHandle_t h = nullptr;
    void* ws = nullptr;
    std::map<Key, Pick> picks;
};
Dev g_dev[64];

struct Desc {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    ~Desc() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }
    static bool batch(hipblasLtMatrixLayout_t l, int n, long long stride) {
        const int32_t bc = n;
        const int64_t st = stride;
        return hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof bc) ==
                   HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof st) ==
                   HIPBLAS_STATUS_SUCCESS;
    }
    bool init(const Key& q) {
        const hipblasOperation_t ta = q.ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, tb = q.tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const int ar = q.ta ? q.k : q.m, ac = q.ta ? q.m : q.k;
        const int br = q.tb ? q.n : q.k, bcn = q.tb ? q.k : q.n;
        return hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&a, HIP_R_16F, ar, ac, q.lda) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&b, HIP_R_16F, br, bcn, q.ldb) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, q.m, q.n, q.ldc) == HIPBLAS_STATUS_SUCCESS &&
               batch(a, q.batch, q.sa) && batch(b, q.batch, q.sb) && batch(c, q.batch, q.sc);
    }
};
// ---- FP32 x FP32 -> FP32 (the routers' products): hipBLAS's sgemm runs ~2 TFLOP/s here.  The kernel is measured
// once per (m, k, power-of-two bucket of n) and reused for every n of the bucket.
struct F32Desc {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    bool init(int m, int n, int k, int lda, int ldb, int ldc) {
        const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        return hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&a, HIP_R_32F, k, m, lda) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&b, HIP_R_32F, k, n, ldb) == HIPBLAS_STATUS_SUCCESS &&
               hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, m, n, ldc) == HIPBLAS_STATUS_SUCCESS;
    }
};
struct F32Pick { int state = 0; hipblasLtMatmulAlgo_t algo{}; };   // 0 not measured, 1 picked, -1 none ran
std::map<std::tuple<int, int, int, int, int, int>, F32Desc*> g_f32_desc;   // (dev, m, n, k, lda|ldb, ldc)
std::map<std::tuple<int, int, int, int>, F32Pick> g_f32_pick;              // (dev, m, k, bucket of n)
int bucket_of(int n) { int b = 256; while (b < n) b <<= 1; return b; }

bool off() {
    static const bool o = std::getenv("LINGFAST_LTB") != nullptr && std::atoi(std::getenv("LINGFAST_LTB")) == 0;
    return o;
}
}  // namespace

bool gemm_batched(void* stream, bool trans_a, bool trans_b, int m, int n, int k, float alpha, const uint16_t* A, int lda,
                  long long stride_a, const uint16_t* B, int ldb, long long stride_b, float beta, float* C, int ldc,
                  long long stride_c, int batch) {
    if (off() || m <= 0 || n <= 0 || k <= 0 || batch <= 0) return false;
    if ((double) m * n * k * batch < 2.5e8) return false;   // (a small product: not worth a measurement)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    Dev& d = g_dev[dev];
    std::lock_guard<std::mutex> lk(d.mu);
    if (!d.tried) {
        d.tried = true;
        d.live = hipblasLtCreate(&d.h) == HIPBLAS_STATUS_SUCCESS && hipMalloc(&d.ws, kWorkspace) == hipSuccess;
        if (!d.live) std::fprintf(stderr, "lf gemm: hipBLASLt unavailable on device %d - hipBLAS instead\n", dev);
    }
    if (!d.live) return false;
    const Key key{trans_a ? 1 : 0, trans_b ? 1 : 0, m, n, k, lda, ldb, ldc, batch, beta != 0.0f ? 1 : 0,
                  stride_a, stride_b, stride_c};
    hipStream_t s = (hipStream_t) stream;
    auto it = d.picks.find(key);
    if (it != d.picks.end()) {
        if (!it->second.ok) return false;
        Desc& dd = *it->second.desc;
        if (hipblasLtMatmul(d.h, dd.op, &alpha, A, dd.a, B, dd.b, &beta, C, dd.c, C, dd.c, &it->second.algo, d.ws,
                            kWorkspace, s) == HIPBLAS_STATUS_SUCCESS)
            return true;
        it->second.ok = false;
        (void) hipGetLastError();
        return false;
    }
    Desc* dp = new Desc;
    Desc& desc = *dp;
    if (!desc.init(key)) {
        (void) hipGetLastError();
        delete dp;
        Pick bad;
        d.picks.emplace(key, bad);
        return false;
    }
    {
        // the shape's first product here: every candidate timed on this GPU into a scratch C (the real C may be an
        // accumulator), the fastest kept
        Pick pick;
        const bool verbose = std::getenv("LINGFAST_LT_VERBOSE") != nullptr;
        const size_t c_elems = (size_t) stride_c * (size_t) (batch - 1) + (size_t) ldc * (size_t) n;
        void* scratch = nullptr;
        if (hipMalloc(&scratch, c_elems * sizeof(float)) != hipSuccess) scratch = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        std::vector<hipblasLtMatmulHeuristicResult_t> res(kCandidates);
        int got = 0;
        size_t wsb = kWorkspace;
        const float zero = 0.0f;
        if (scratch != nullptr && hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb) ==
                HIPBLAS_STATUS_SUCCESS)
            (void) hipblasLtMatmulAlgoGetHeuristic(d.h, desc.op, desc.a, desc.b, desc.c, desc.c, pref, kCandidates,
                                                  res.data(), &got);
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        hipEvent_t e0 = nullptr, e1 = nullptr;
        float best = 1e30f;
        if (got > 0 && hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
            for (int i = 0; i < got; ++i) {
                if (res[(size_t) i].state != HIPBLAS_STATUS_SUCCESS || res[(size_t) i].workspaceSize > kWorkspace) continue;
                const hipblasLtMatmulAlgo_t* algo = &res[(size_t) i].algo;
                if (hipblasLtMatmul(d.h, desc.op, &alpha, A, desc.a, B, desc.b, &zero, scratch, desc.c, scratch, desc.c,
                                    algo, d.ws, kWorkspace, s) != HIPBLAS_STATUS_SUCCESS)
                    continue;
                (void) hipEventRecord(e0, s);
                bool ran = true;
                for (int r = 0; r < 2 && ran; ++r)
                    ran = hipblasLtMatmul(d.h, desc.op, &alpha, A, desc.a, B, desc.b, &zero, scratch, desc.c, scratch,
                                          desc.c, algo, d.ws, kWorkspace, s) == HIPBLAS_STATUS_SUCCESS;
                (void) hipEventRecord(e1, s);
                float ms = 0.0f;
                if (!ran || hipEventSynchronize(e1) != hipSuccess || hipEventElapsedTime(&ms, e0, e1) != hipSuccess) continue;
                if (ms < best) {
                    best = ms;
                    pick.ok = true;
                    pick.algo = *algo;
                }
            }
        }
        if (e0) (void) hipEventDestroy(e0);
        if (e1) (void) hipEventDestroy(e1);
        if (scratch != nullptr) {
            (void) hipStreamSynchronize(s);
            (void) hipFree(scratch);
        }
        (void) hipGetLastError();
        if (verbose)
            std::fprintf(stderr, "lf gemm: batched %c%c m %d n %d k %d batch %d: %d candidates, %s %.3f ms\n",
                         trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, batch, got, pick.ok ? "the fastest" : "none ran",
                         pick.ok ? best / 2 : 0.0f);
        pick.desc = dp;
        it = d.picks.emplace(key, pick).first;
    }
    if (!it->second.ok) return false;
    if (hipblasLtMatmul(d.h, desc.op, &alpha, A, desc.a, B, desc.b, &beta, C, desc.c, C, desc.c, &it->second.algo, d.ws,
                        kWorkspace, s) == HIPBLAS_STATUS_SUCCESS)
        return true;
    it->second.ok = false;
    (void) hipGetLastError();
    return false;
}
bool gemm_f32_tn(void* stream, int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    if (off() || m <= 0 || n <= 0 || k <= 0 || lda != k || ldb != k) return false;
    if ((double) m * n * k < 2.5e8) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    Dev& d = g_dev[dev];
    std::lock_guard<std::mutex> lk(d.mu);
    if (!d.tried) {
        d.tried = true;
        d.live = hipblasLtCreate(&d.h) == HIPBLAS_STATUS_SUCCESS && hipMalloc(&d.ws, kWorkspace) == hipSuccess;
    }
    if (!d.live) return false;
    hipStream_t s = (hipStream_t) stream;
    F32Pick& pick = g_f32_pick[std::make_tuple(dev, m, k, bucket_of(n))];
    if (pick.state < 0) return false;
    F32Desc*& dp = g_f32_desc[std::make_tuple(dev, m, n, k, lda, ldc)];
    if (dp == nullptr) {
        dp = new F32Desc;
        if (!dp->init(m, n, k, lda, ldb, ldc)) {
            (void) hipGetLastError();
            pick.state = -1;
            return false;
        }
    }
    const float one = 1.0f, zero = 0.0f;
    auto run = [&](const hipblasLtMatmulAlgo_t* algo) {
        return hipblasLtMatmul(d.h, dp->op, &one, A, dp->a, B, dp->b, &zero, C, dp->c, C, dp->c, algo, d.ws, kWorkspace, s) ==
               HIPBLAS_STATUS_SUCCESS;
    };
    if (pick.state == 1) {
        if (run(&pick.algo)) return true;
        (void) hipGetLastError();
        pick.state = 0;   // (this n does not take the bucket's kernel: measured again below)
    }
    hipblasLtMatmulPreference_t pref = nullptr;
    std::vector<hipblasLtMatmulHeuristicResult_t> res(kCandidates);
    int got = 0;
    size_t wsb = kWorkspace;
    if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb) ==
            HIPBLAS_STATUS_SUCCESS)
        (void) hipblasLtMatmulAlgoGetHeuristic(d.h, dp->op, dp->a, dp->b, dp->c, dp->c, pref, kCandidates, res.data(), &got);
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    hipEvent_t e0 = nullptr, e1 = nullptr;
    float best = 1e30f;
    pick.state = -1;
    if (got > 0 && hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
        for (int i = 0; i < got; ++i) {   // (C is this call's output: each candidate writes the same product)
            if (res[(size_t) i].state != HIPBLAS_STATUS_SUCCESS || res[(size_t) i].workspaceSize > kWorkspace) continue;
            const hipblasLtMatmulAlgo_t* algo = &res[(size_t) i].algo;
            if (!run(algo)) continue;
            (void) hipEventRecord(e0, s);
            const bool ran = run(algo);
            (void) hipEventRecord(e1, s);
            float ms = 0.0f;
            if (!ran || hipEventSynchronize(e1) != hipSuccess || hipEventElapsedTime(&ms, e0, e1) != hipSuccess) continue;
            if (ms < best) {
                best = ms;
                pick.state = 1;
                pick.algo = *algo;
            }
        }
    }
    if (e0) (void) hipEventDestroy(e0);
    if (e1) (void) hipEventDestroy(e1);
    (void) hipGetLastError();
    if (std::getenv("LINGFAST_LT_VERBOSE") != nullptr)
        std::fprintf(stderr, "lf gemm: f32 m %d n %d k %d: %d candidates, %s %.3f ms\n", m, n, k, got,
                     pick.state == 1 ? "the fastest" : "none ran", pick.state == 1 ? best : 0.0f);
    if (pick.state != 1) return false;
    if (run(&pick.algo)) return true;   // (the product left in C is the kept kernel's)
    (void) hipGetLastError();
    pick.state = -1;
    return false;
}
}  // namespace lf::lt
#else
namespace lf::lt {
bool gemm_batched(void*, bool, bool, int, int, int, float, const uint16_t*, int, long long, const uint16_t*, int, long long,
                  float, float*, int, long long, int) {
    return false;
}
bool gemm_f32_tn(void*, int, int, int, const float*, int, const float*, int, float*, int) { return false; }
}  // namespace lf::lt
#endif
