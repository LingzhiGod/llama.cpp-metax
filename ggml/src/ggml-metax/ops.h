#pragma once

#include "kernels.h"
#include <mcblas/mcblas.h>
#include <mcblas/mcblasLt.h>
#include <mcdnn/mcdnn.h>

#include <algorithm>
#include <climits>
#include <dlfcn.h>

// Registering unused MACA device libraries slows down the first device query.
// Keep the SDK handles alive until process exit, including pending stream work.
struct mx_library {
    void * handle;
    bool available;

    explicit mx_library(const char * soname) : handle(dlopen(soname, RTLD_NOW | RTLD_LOCAL)), available(handle != nullptr) {}

    template<typename T> T resolve(const char * name) {
        auto fn = handle ? reinterpret_cast<T>(dlsym(handle, name)) : nullptr;
        available &= fn != nullptr;
        return fn;
    }
};

#define MX_SYMBOL(name) decltype(&::name) name = resolve<decltype(&::name)>(#name)

struct mx_dnn_api : mx_library {
    mx_dnn_api() : mx_library("libmcdnn.so") {}

    MX_SYMBOL(mcdnnCreate);
    MX_SYMBOL(mcdnnSetStream);
    MX_SYMBOL(mcdnnCreateTensorDescriptor);
    MX_SYMBOL(mcdnnCreateActivationDescriptor);
    MX_SYMBOL(mcdnnSetActivationDescriptor);
    MX_SYMBOL(mcdnnSetActivationDescriptorSwishBeta);
    MX_SYMBOL(mcdnnSetTensor4dDescriptor);
    MX_SYMBOL(mcdnnActivationForward);
    MX_SYMBOL(mcdnnDestroyActivationDescriptor);
    MX_SYMBOL(mcdnnDestroyTensorDescriptor);
    MX_SYMBOL(mcdnnDestroy);
};

static const mx_dnn_api & mx_dnn() {
    static const mx_dnn_api api;
    return api;
}

struct mx_context {
    mcStream_t stream = nullptr;
    mcblasHandle_t blas = nullptr;
    mcblasLtHandle_t lt = nullptr;
    mcblasLtMatmulDescOpaque_t tn = {};
    static constexpr size_t scratch_size = 32*1024*1024;
    void * scratch = nullptr;

    mcdnnHandle_t dnn = nullptr;
    mcdnnTensorDescriptor_t tensor = nullptr;
    mcdnnActivationDescriptor_t swish = nullptr;

    bool silu(const ggml_tensor * op) {
        const int64_t count = ggml_nelements(op);
        if (!mx_dnn().available || count > INT_MAX || !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) {
            return false;
        }
        // Most models use fused SwiGLU. Create the activation descriptors only for standalone SiLU.
        if (!dnn && (mx_dnn().mcdnnCreate(&dnn) != MCDNN_STATUS_SUCCESS ||
                     mx_dnn().mcdnnSetStream(dnn, stream) != MCDNN_STATUS_SUCCESS ||
                     mx_dnn().mcdnnCreateTensorDescriptor(&tensor) != MCDNN_STATUS_SUCCESS ||
                     mx_dnn().mcdnnCreateActivationDescriptor(&swish) != MCDNN_STATUS_SUCCESS ||
                     mx_dnn().mcdnnSetActivationDescriptor(swish, MCDNN_ACTIVATION_SWISH, MCDNN_PROPAGATE_NAN, 0.0) != MCDNN_STATUS_SUCCESS ||
                     mx_dnn().mcdnnSetActivationDescriptorSwishBeta(swish, 1.0) != MCDNN_STATUS_SUCCESS)) {
            free_dnn();
            return false;
        }
        const float one = 1.0f, zero = 0.0f;
        return mx_dnn().mcdnnSetTensor4dDescriptor(tensor, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT, 1, 1, 1, int(count)) == MCDNN_STATUS_SUCCESS &&
               mx_dnn().mcdnnActivationForward(dnn, swish, &one, tensor, op->src[0]->data, &zero, tensor, op->data) == MCDNN_STATUS_SUCCESS;
    }

    void free_dnn() {
        if (swish)  { mx_dnn().mcdnnDestroyActivationDescriptor(swish); }
        if (tensor) { mx_dnn().mcdnnDestroyTensorDescriptor(tensor); }
        if (dnn)    { mx_dnn().mcdnnDestroy(dnn); }
        swish = nullptr;
        tensor = nullptr;
        dnn = nullptr;
    }

    bool init() {
        if (mcStreamCreate(&stream) != mcSuccess) {
            return false;
        }
        if (mcblasCreate(&blas) == MCBLAS_STATUS_SUCCESS && mcblasSetStream(blas, stream) != MCBLAS_STATUS_SUCCESS) {
            mcblasDestroy(blas);
            blas = nullptr;
        }
        const mcblasOperation_t trans = MCBLAS_OP_T;
        if (mcblasLtCreate(&lt) != MCBLAS_STATUS_SUCCESS ||
            mcblasLtMatmulDescInit(&tn, MCBLAS_COMPUTE_32F, MACA_R_32F) != MCBLAS_STATUS_SUCCESS ||
            mcblasLtMatmulDescSetAttribute(&tn, MCBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != MCBLAS_STATUS_SUCCESS) {
            if (lt) {
                mcblasLtDestroy(lt);
                lt = nullptr;
            }
        }
        // All operations sharing this storage are ordered on the same stream.
        if (mcMalloc(&scratch, scratch_size) != mcSuccess) {
            mcGetLastError();
            scratch = nullptr;
        }
        return true;
    }

    ~mx_context() {
        if (stream) {
            mcStreamSynchronize(stream);
        }
        free_dnn();
        if (lt) {
            mcblasLtDestroy(lt);
        }
        if (blas) {
            mcblasDestroy(blas);
        }
        if (scratch) {
            mcFree(scratch);
        }
        if (stream) {
            mcStreamDestroy(stream);
        }
    }
};

static bool mx_gemm_half(mx_context & ctx, int m, int n, int k, const void * a, const void * b, float * c, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    mcblasLtMatrixLayoutOpaque_t x = {}, y = {}, z = {};
    if (ctx.lt && mcblasLtMatrixLayoutInit(&x, MACA_R_16F, k, m, k) == MCBLAS_STATUS_SUCCESS &&
        mcblasLtMatrixLayoutInit(&y, MACA_R_16F, k, n, k) == MCBLAS_STATUS_SUCCESS &&
        mcblasLtMatrixLayoutInit(&z, MACA_R_32F, m, n, ldc) == MCBLAS_STATUS_SUCCESS &&
        mcblasLtMatmul(ctx.lt, &ctx.tn, &one, a, &x, b, &y, &zero, c, &z, c, &z, nullptr, nullptr, 0, ctx.stream) == MCBLAS_STATUS_SUCCESS) {
        return true;
    }
    return ctx.blas && mcblasGemmEx(ctx.blas, MCBLAS_OP_T, MCBLAS_OP_N, m, n, k, &one, a, MACA_R_16F, k, b, MACA_R_16F, k,
                        &zero, c, MACA_R_32F, ldc, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP) == MCBLAS_STATUS_SUCCESS;
}

static bool mx_gemm(mx_context & ctx, const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (op->src[2] || !ggml_is_matrix(a) || !ggml_is_matrix(b) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        !ggml_is_contiguous(op) || a->ne[1] > INT_MAX || b->ne[1] > INT_MAX || a->ne[0] > INT_MAX) {
        return false;
    }
    const int m = int(a->ne[1]), n = int(b->ne[1]), k = int(a->ne[0]);
    float * out = static_cast<float *>(op->data);
    if (m <= 0 || n <= 0 || k <= 0) {
        return false;
    }
    if (a->type == GGML_TYPE_F32) {
        const float one = 1.0f, zero = 0.0f;
        return ctx.blas && mcblasSgemm(ctx.blas, MCBLAS_OP_T, MCBLAS_OP_N, m, n, k, &one, static_cast<const float *>(a->data), k,
                           static_cast<const float *>(b->data), k, &zero, out, m) == MCBLAS_STATUS_SUCCESS;
    }

    // Decode directly from compressed blocks when too few tokens reuse the weights.
    const ggml_prec prec = ggml_prec_get_src(op, 1);
    if ((!ctx.lt && !ctx.blas) || !ctx.scratch || n > 65535 || k%16 != 0 || a->type == GGML_TYPE_BF16 ||
        (ggml_is_quantized(a->type) && n < 4) || prec == GGML_PREC_F32 || prec == GGML_PREC_BF16) {
        return false;
    }
    const int capacity = int(ctx.scratch_size/sizeof(uint16_t)/k);
    if (n >= capacity) {
        return false;
    }
    auto * y = static_cast<uint16_t *>(ctx.scratch);
    metax_pack_f16(b, 0, n, y, ctx.stream);
    if (a->type == GGML_TYPE_F16) {
        return mx_gemm_half(ctx, m, n, k, a->data, y, out, m);
    }

    const int tile = std::min(capacity - n, 65535);
    uint16_t * x = y + size_t(n)*k;
    for (int first = 0; first < m;) {
        const int rows = std::min(tile, m - first);
        metax_pack_f16(a, first, rows, x, ctx.stream);
        if (!mx_gemm_half(ctx, rows, n, k, x, y, out + first, m)) {
            return false;
        }
        first += rows;
    }
    return true;
}

static bool mx_blas_op(mcblasHandle_t handle, const ggml_tensor * op) {
    if (op->op != GGML_OP_ADD && op->op != GGML_OP_MUL && op->op != GGML_OP_SCALE) {
        return false;
    }

    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    const int64_t count = ggml_nelements(op);
    if (!handle || count <= 0 || count > INT_MAX || op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, op) || !ggml_is_contiguous(op) || !ggml_is_contiguous(a)) {
        return false;
    }

    const int m = int(op->ne[0]);
    const int n = int(count/m);
    const float * x = static_cast<const float *>(a->data);
    float * dst = static_cast<float *>(op->data);
    if (op->op == GGML_OP_SCALE) {
        if (ggml_get_op_params_f32(op, 1) != 0.0f) {
            return false;
        }
        const float scale = ggml_get_op_params_f32(op, 0);
        if (x == dst) {
            return mcblasSscal(handle, int(count), &scale, dst, 1) == MCBLAS_STATUS_SUCCESS;
        }
        const float zero = 0.0f;
        return mcblasSgeam(handle, MCBLAS_OP_N, MCBLAS_OP_N, m, n, &scale, x, m, &zero, x, m, dst, m) == MCBLAS_STATUS_SUCCESS;
    }

    if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b)) {
        return false;
    }
    const float * y = static_cast<const float *>(b->data);
    if (op->op == GGML_OP_MUL) {
        // GGML rows are mcBLAS columns. Scale each column by the same vector.
        if (!ggml_is_vector(b) || b->ne[0] != m || y == dst) {
            return false;
        }
        return mcblasSdgmm(handle, MCBLAS_SIDE_LEFT, m, n, x, m, y, 1, dst, m) == MCBLAS_STATUS_SUCCESS;
    }
    if (!ggml_are_same_shape(a, b)) {
        return false;
    }
    const float one = 1.0f;
    if (x == dst || y == dst) {
        return mcblasSaxpy(handle, int(count), &one, x == dst ? y : x, 1, dst, 1) == MCBLAS_STATUS_SUCCESS;
    }
    return mcblasSgeam(handle, MCBLAS_OP_N, MCBLAS_OP_N, m, n, &one, x, m, &one, y, m, dst, m) == MCBLAS_STATUS_SUCCESS;
}
