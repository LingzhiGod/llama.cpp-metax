#include "flash-attn.h"
#include "common.muh"

#include <flash_attn/flash_attn.h>

#include <climits>

// mcFlashAttn uses [batch, token, head, channel] FP16 tensors.
static __global__ void mx_pack_attention(mx_tensor src, uint16_t * dst) {
    const int64_t row = blockIdx.x;
    const int64_t head = row % src.ne[2];
    const int64_t token = row / src.ne[2] % src.ne[1];
    const int64_t batch = row / (src.ne[2]*src.ne[1]);
    const char * in = src.data + batch*src.nb[3] + token*src.nb[1] + head*src.nb[2];
    for (int i = threadIdx.x; i < src.ne[0]; i += blockDim.x) {
        dst[row*src.ne[0] + i] = mx_float_to_half(mx_load(in, src.type, i));
    }
}

static __global__ void mx_unpack_attention(const uint16_t * src, float * dst, int count) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = mx_half_to_float(src[i]);
    }
}

static bool mx_dense_kv(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F16 && t->nb[2] == t->ne[0]*sizeof(uint16_t) && t->nb[1] == t->ne[2]*t->nb[2] &&
           (t->ne[3] == 1 || t->nb[3] == t->ne[1]*t->nb[1]);
}

bool mx_flash_official(const ggml_tensor * op, mcStream_t stream, void * scratch, size_t bytes) {
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * v = op->src[2];
    const auto * mask = op->src[3];
    const float scale = ggml_get_op_params_f32(op, 0);
    if (!scratch || op->src[4] || op->src[5] || op->src[6] || op->src[7] ||
        ggml_get_op_params_f32(op, 1) != 0.0f || ggml_get_op_params_f32(op, 2) != 0.0f ||
        q->ne[0] < 32 || q->ne[0] > 256 || q->ne[0] % 8 != 0 || q->ne[0] != k->ne[0] ||
        q->ne[3] != k->ne[3] || !ggml_are_same_shape(k, v) || !ggml_is_contiguous(op) ||
        k->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F32 ||
        ggml_nelements(q) > INT_MAX || ggml_nelements(k) > INT_MAX) {
        return false;
    }

    const int batch = q->ne[3], heads = q->ne[2], kv_heads = k->ne[2], dim = q->ne[0];
    const int nq = q->ne[1], nk = k->ne[1];
    if (mask && (!ggml_is_contiguous(mask) || mask->ne[0] != nk || mask->ne[3] != batch ||
                 (mask->ne[2] != 1 && mask->ne[2] != heads) ||
                 (mask->ne[1] != nq && (batch > 1 || mask->ne[2] > 1)) || ggml_nelements(mask) > INT_MAX)) {
        return false;
    }

    const bool pack_k = !mx_dense_kv(k);
    const bool pack_v = !mx_dense_kv(v);
    const size_t count = ggml_nelements(q);
    const size_t q_bytes = GGML_PAD(count*sizeof(uint16_t), 256);
    const size_t kv_bytes = GGML_PAD(ggml_nelements(k)*sizeof(uint16_t), 256);
    const size_t lse_bytes = count/dim*sizeof(float);
    if (2*q_bytes + (pack_k + pack_v)*kv_bytes + lse_bytes > bytes) {
        return false;
    }

    char * q_data = static_cast<char *>(scratch);
    char * out_data = q_data + q_bytes;
    char * tmp = out_data + q_bytes;
    const auto pack = [&](const ggml_tensor * t, bool needed) -> void * {
        if (!needed) {
            return t->data;
        }
        void * data = tmp;
        mx_pack_attention<<<ggml_nrows(t), 128, 0, stream>>>(mx_desc(t), static_cast<uint16_t *>(data));
        tmp += kv_bytes;
        return data;
    };
    mx_pack_attention<<<ggml_nrows(q), 128, 0, stream>>>(mx_desc(q), reinterpret_cast<uint16_t *>(q_data));
    const auto f16 = MCFLASHATTN_DATATYPE_FP16;
    Tensor_t tq = make_contiguous_tensor4d(q_data, f16, batch, nq, heads, dim);
    Tensor_t tk = make_contiguous_tensor4d(pack(k, pack_k), f16, batch, nk, kv_heads, dim);
    Tensor_t tv = make_contiguous_tensor4d(pack(v, pack_v), f16, batch, nk, kv_heads, dim);
    Tensor_t to = make_contiguous_tensor4d(out_data, f16, batch, nq, heads, dim);
    Tensor_t tl = make_contiguous_tensor3d(tmp, MCFLASHATTN_DATATYPE_FP32, batch, heads, nq);
    Tensor_t tm = mask ? make_contiguous_tensor4d(mask->data, f16, batch, mask->ne[2], nq, nk) : nullptr;

    // The additive mask already encodes causality, padding and sequence boundaries.
    const auto status = mha_fwd(batch, nq, heads, nk, kv_heads, dim, tq, tk, tv, to, nullptr, tm, tl,
                                nullptr, nullptr, 0.0f, scale, false, -1, -1, stream);
    release_tensor(tq);
    release_tensor(tk);
    release_tensor(tv);
    release_tensor(to);
    release_tensor(tl);
    if (tm) {
        release_tensor(tm);
    }
    if (status != MCFLASHATTN_STATUS_SUCCESS) {
        return false;
    }
    mx_unpack_attention<<<(count+255)/256, 256, 0, stream>>>(reinterpret_cast<const uint16_t *>(out_data),
                                                            static_cast<float *>(op->data), count);
    return true;
}
