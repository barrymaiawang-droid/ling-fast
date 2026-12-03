// src/ling/lf_lt.hpp - ling-fast: strided-batched FP16 GEMMs on hipBLASLt with the fastest kernel measured per shape
// (the attention's products; hipBLAS's own batched GEMM runs ~3 TFLOP/s on gfx1151).
#pragma once
#include <cstdint>

namespace lf::lt {

/// C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b], b < batch - the arguments of cublasGemmStridedBatchedEx with FP16
/// A and B and FP32 C (column-major, strides in elements).  false: not taken (no hipBLASLt, LINGFAST_LTB=0, a shape no
/// kernel runs) - the caller's hipBLAS call then.
bool gemm_batched(void* stream, bool trans_a, bool trans_b, int m, int n, int k, float alpha, const uint16_t* A, int lda,
                  long long stride_a, const uint16_t* B, int ldb, long long stride_b, float beta, float* C, int ldc,
                  long long stride_c, int batch);

/// C (m x n) = A^T (A: k x m, lda = k) * B (k x n, ldb = k), all FP32 - cublasSgemm(OP_T, OP_N, ...) with alpha 1, beta 0.
bool gemm_f32_tn(void* stream, int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc);

}  // namespace lf::lt
