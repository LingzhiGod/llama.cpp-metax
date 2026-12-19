#include "common.muh"
#include "attention.muh"

static __device__ char * mx_row(mx_tensor t, int64_t row) {
    if (row < t.ne[1]) {
        return t.data + row*t.nb[1];
    }
    return t.data + row%t.ne[1]*t.nb[1] + (row/t.ne[1])%t.ne[2]*t.nb[2] + row/(t.ne[1]*t.ne[2])*t.nb[3];
}

static __device__ float mx_reduce(float value, float * shared) {
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();
    for (int d = blockDim.x/2; d; d >>= 1) {
        if (tid < d) {
            shared[tid] += shared[tid+d];
        }
        __syncthreads();
    }
    return shared[0];
}

constexpr int mx_threads = 128;

// One wavefront owns a row. Reuse the packed weights across input tokens.
constexpr int mx_waves = 4;

template<int tile, ggml_type type>
static __global__ void mx_matmul(mx_tensor a, mx_tensor b, mx_tensor dst, mx_tensor scales, int64_t tiles) {
    const int mx_wave = warpSize;
    const int lane = threadIdx.x % mx_wave;
    const int64_t index = int64_t(blockIdx.x)*mx_waves + threadIdx.x/mx_wave;
    if (index >= tiles) {
        return;
    }
    const int64_t m = index % dst.ne[0];
    const int64_t nt = (dst.ne[1] + tile - 1)/tile;
    const int64_t n = index/dst.ne[0]%nt*tile;
    const int64_t batch = index/(dst.ne[0]*nt);
    const int64_t i2 = batch%dst.ne[2], i3 = batch/dst.ne[2];
    const char * x = a.data + m*a.nb[1] + i2/(b.ne[2]/a.ne[2])*a.nb[2] + i3/(b.ne[3]/a.ne[3])*a.nb[3];
    const char * y = b.data + n*b.nb[1] + i2*b.nb[2] + i3*b.nb[3];
    float acc[tile] = {};
    for (int64_t k = lane; k < a.ne[0]; k += mx_wave) {
        const float w = mx_load(x, type == GGML_TYPE_COUNT ? a.type : type, k);
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            if (n+j < b.ne[1]) {
                acc[j] += w * reinterpret_cast<const float *>(y + j*b.nb[1])[k];
            }
        }
    }
    #pragma unroll
    for (int d = mx_wave/2; d > 0; d >>= 1) {
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            acc[j] += __shfl_down_sync(~0ULL, acc[j], d, mx_wave);
        }
    }
    if (lane == 0) {
        const float scale = scales.data ? *reinterpret_cast<const float *>(scales.data + m%scales.ne[0]*scales.nb[0]) : 1.0f;
        for (int j = 0; j < tile && n+j < dst.ne[1]; ++j) {
            char * out = dst.data + (n+j)*dst.nb[1] + i2*dst.nb[2] + i3*dst.nb[3];
            reinterpret_cast<float *>(out)[m] = acc[j]*scale;
        }
    }
}

template<ggml_type type>
static __global__ void mx_matvec(const char * a, const float * b, float * dst, int k, size_t stride) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const char * x = a + row*stride;
    float sum = 0.0f;
    #pragma unroll 8
    for (int i = lane; i < k; i += warpSize) {
        sum += mx_load(x, type, i)*b[i];
    }
    #pragma unroll
    for (int d = warpSize/2; d; d >>= 1) {
        sum += __shfl_down_sync(~0ULL, sum, d);
    }
    if (lane == 0) {
        dst[row] = sum;
    }
}

template<ggml_type type, int tile>
static void mx_launch_mm(mx_tensor a, mx_tensor b, mx_tensor dst, mx_tensor scales, mcStream_t stream, int wave_size) {
    const int64_t tiles = dst.ne[0]*((dst.ne[1]+tile-1)/tile)*dst.ne[2]*dst.ne[3];
    const int64_t blocks = (tiles + mx_waves-1)/mx_waves;
    const int block_size = mx_waves*wave_size;
    if constexpr (tile == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        if (!scales.data && tiles == dst.ne[0] && tiles < INT32_MAX && a.ne[0] < INT32_MAX - wave_size) {
            mx_matvec<type><<<tiles, wave_size, 0, stream>>>(a.data, reinterpret_cast<const float *>(b.data),
                    reinterpret_cast<float *>(dst.data), a.ne[0], a.nb[1]);
            return;
        }
    }
    mx_matmul<tile, type><<<blocks, block_size, 0, stream>>>(a, b, dst, scales, tiles);
}

template<int tile>
static void mx_dispatch_mm(mx_tensor a, mx_tensor b, mx_tensor dst, mx_tensor scales, mcStream_t stream, int wave_size) {
    switch (a.type) {
        case GGML_TYPE_Q4_K: mx_launch_mm<GGML_TYPE_Q4_K, tile>(a, b, dst, scales, stream, wave_size); break;
        case GGML_TYPE_Q6_K: mx_launch_mm<GGML_TYPE_Q6_K, tile>(a, b, dst, scales, stream, wave_size); break;
        case GGML_TYPE_F32:  mx_launch_mm<GGML_TYPE_F32,  tile>(a, b, dst, scales, stream, wave_size); break;
        default:             mx_launch_mm<GGML_TYPE_COUNT, tile>(a, b, dst, scales, stream, wave_size);
    }
}

// Pack GGML block rows directly into the column-major input of mcBLASLt.
template<ggml_type type>
static __global__ void mx_pack_f16(mx_tensor a, int first, uint16_t * dst) {
    const int row = blockIdx.y;
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col < a.ne[0]) {
        const char * x = a.data + (first + row)*a.nb[1];
        dst[row*a.ne[0] + col] = mx_float_to_half(mx_load(x, type == GGML_TYPE_COUNT ? a.type : type, col));
    }
}

void metax_pack_f16(const ggml_tensor * src, int first, int rows, uint16_t * dst, mcStream_t stream) {
    const dim3 grid((src->ne[0]+255)/256, rows);
    const mx_tensor a = mx_desc(src);
    switch (src->type) {
        case GGML_TYPE_Q4_K: mx_pack_f16<GGML_TYPE_Q4_K><<<grid, 256, 0, stream>>>(a, first, dst); break;
        case GGML_TYPE_Q6_K: mx_pack_f16<GGML_TYPE_Q6_K><<<grid, 256, 0, stream>>>(a, first, dst); break;
        case GGML_TYPE_F32:  mx_pack_f16<GGML_TYPE_F32><<<grid, 256, 0, stream>>>(a, first, dst); break;
        default:             mx_pack_f16<GGML_TYPE_COUNT><<<grid, 256, 0, stream>>>(a, first, dst);
    }
}

static __global__ void mx_rms_norm(mx_tensor a, mx_tensor dst, float eps) {
    const auto * x = reinterpret_cast<const float *>(mx_row(a, blockIdx.x));
    auto * out = reinterpret_cast<float *>(mx_row(dst, blockIdx.x));
    float sum = 0;
    for (int64_t i = threadIdx.x; i < a.ne[0]; i += blockDim.x) {
        sum += x[i]*x[i];
    }
    __shared__ float tmp[mx_threads];
    const float scale = rsqrtf(mx_reduce(sum, tmp)/a.ne[0] + eps);
    for (int64_t i = threadIdx.x; i < a.ne[0]; i += blockDim.x) {
        out[i] = x[i]*scale;
    }
}

static __device__ void mx_store(char * row, ggml_type type, int64_t col, float x) {
    if (type == GGML_TYPE_F16) {
        reinterpret_cast<uint16_t *>(row)[col] = mx_float_to_half(x);
    } else {
        reinterpret_cast<float *>(row)[col] = x;
    }
}

static __global__ void mx_rope(mx_tensor a, mx_tensor pos, mx_tensor freqs, mx_tensor dst,
                               int dims, int offset, bool neox, float base, float scale, float mag,
                               float ext, float low, float high) {
    const int64_t token = blockIdx.x/a.ne[1]%a.ne[2];
    const int p = reinterpret_cast<const int32_t *>(pos.data)[token];
    const char * x = mx_row(a, blockIdx.x);
    char * out = mx_row(dst, blockIdx.x);
    for (int64_t i = threadIdx.x; i < a.ne[0]/2; i += blockDim.x) {
        if (2*i < offset || 2*i >= offset + dims) {
            mx_store(out, dst.type, 2*i,   mx_load(x, a.type, 2*i));
            mx_store(out, dst.type, 2*i+1, mx_load(x, a.type, 2*i+1));
            continue;
        }
        const int pair = i - offset/2;
        const int l = offset + (neox ? pair : 2*pair);
        const int r = l + (neox ? dims/2 : 1);
        const float factor = freqs.data ? reinterpret_cast<const float *>(freqs.data)[pair] : 1.0f;
        const float angle = p*powf(base, -2.0f*pair/dims)/factor;
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, (pair - low)/fmaxf(0.001f, high-low)));
        const float theta = angle*(scale + (1.0f-scale)*ramp*ext);
        const float cs = cosf(theta)*mag, sn = sinf(theta)*mag;
        const float xl = mx_load(x, a.type, l), xr = mx_load(x, a.type, r);
        mx_store(out, dst.type, l, xl*cs - xr*sn);
        mx_store(out, dst.type, r, xl*sn + xr*cs);
    }
}

static __global__ void mx_elementwise(mx_tensor a, mx_tensor b, mx_tensor dst, ggml_op op,
                                      float scale, float bias, bool swapped) {
    const int64_t row = blockIdx.x;
    int64_t i1 = row, i2 = 0, i3 = 0;
    if (row >= dst.ne[1]) {
        i1 = row%dst.ne[1];
        i2 = (row/dst.ne[1])%dst.ne[2];
        i3 = row/(dst.ne[1]*dst.ne[2]);
    }
    auto * out = reinterpret_cast<float *>(mx_row(dst, row));
    const char * x = op == GGML_OP_GET_ROWS || op == GGML_OP_FILL ? nullptr : mx_row(a, row);
    const float * y = nullptr;
    if (b.data && op != GGML_OP_GET_ROWS) {
        const char * ptr = b.data;
        if (row > 0) {
            ptr += i1%b.ne[1]*b.nb[1] + i2%b.ne[2]*b.nb[2] + i3%b.ne[3]*b.nb[3];
        }
        y = reinterpret_cast<const float *>(ptr);
    }
    if (op == GGML_OP_GET_ROWS) {
        const int idx = *reinterpret_cast<const int32_t *>(b.data + i1*b.nb[0] + i2*b.nb[1] + i3*b.nb[2]);
        if (idx < 0 || idx >= a.ne[1]) {
            return;
        }
        x = a.data + idx*a.nb[1] + i2*a.nb[2] + i3*a.nb[3];
    }
    for (int64_t i = threadIdx.x; i < dst.ne[0]; i += blockDim.x) {
        if (op == GGML_OP_FILL) {
            out[i] = scale;
            continue;
        }
        const float v = mx_load(x, a.type, i);
        switch (op) {
            case GGML_OP_ADD: out[i] = v + y[i%b.ne[0]]; break;
            case GGML_OP_MUL: out[i] = v * y[i%b.ne[0]]; break;
            case GGML_OP_DIV: out[i] = v / y[i%b.ne[0]]; break;
            case GGML_OP_SCALE: out[i] = v*scale + bias; break;
            case GGML_OP_UNARY: out[i] = v/(1.0f + expf(-v)); break;
            case GGML_OP_GLU: {
                const float u = y ? y[i] : mx_load(x, a.type, i + dst.ne[0]);
                const float gate = !y && swapped ? u : v;
                const float up   = !y && swapped ? v : u;
                out[i] = gate/(1.0f + expf(-gate))*up;
                break;
            }
            case GGML_OP_GET_ROWS: out[i] = v; break;
            default: break;
        }
    }
}

static __global__ void mx_copy(mx_tensor a, mx_tensor dst) {
    const int64_t row = blockIdx.x;
    char * out = mx_row(dst, row);
    if (dst.type == GGML_TYPE_Q8_0 || dst.type == GGML_TYPE_Q4_0) {
        for (int64_t j = threadIdx.x; j < dst.ne[0]/32; j += blockDim.x) {
            const int64_t index = row*dst.ne[0] + j*32;
            mx_quantize_cache(mx_row(a, index/a.ne[0]), a.type, index%a.ne[0], out + j*dst.nb[0], dst.type == GGML_TYPE_Q8_0);
        }
        return;
    }
    for (int64_t j = threadIdx.x; j < dst.ne[0]; j += blockDim.x) {
        const int64_t index = row*dst.ne[0] + j;
        const char * x = mx_row(a, index/a.ne[0]);
        const int64_t col = index%a.ne[0];
        const float v = a.type == GGML_TYPE_F32 ? *reinterpret_cast<const float *>(x + col*a.nb[0]) : mx_load(x, a.type, col);
        char * p = out + j*dst.nb[0];
        if (dst.type == GGML_TYPE_F32) {
            *reinterpret_cast<float *>(p) = v;
        } else if (dst.type == GGML_TYPE_F16) {
            *reinterpret_cast<uint16_t *>(p) = mx_float_to_half(v);
        } else {
            const uint32_t u = __float_as_uint(v);
            *reinterpret_cast<uint16_t *>(p) = (u & 0x7fffffff) > 0x7f800000 ?
                    (u >> 16) | 64 : (u + 0x7fff + ((u >> 16) & 1)) >> 16;
        }
    }
}

static bool mx_readable(ggml_type t) {
    return mx_cache_type(t) || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

bool metax_supports_op(const ggml_tensor * op) {
    const auto * a = op->src[0];
    const auto * b = op->src[1];
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_SET_ROWS:
            return metax_supports_attention(op);
        case GGML_OP_ROPE: {
            const int dims = op->op_params[1], offset = op->op_params[15];
            return (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16) && a->type == op->type &&
                   ggml_is_contiguous_rows(a) && ggml_is_contiguous_rows(op) && a->ne[0]%2 == 0 &&
                   dims > 0 && dims%2 == 0 && offset >= 0 && offset%2 == 0 && offset <= a->ne[0]-dims &&
                   b->type == GGML_TYPE_I32 && ggml_is_contiguous(b) &&
                   (op->op_params[2] == GGML_ROPE_TYPE_NORMAL || op->op_params[2] == GGML_ROPE_TYPE_NEOX) &&
                   (!op->src[2] || (op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2])));
        }
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            if (op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_Q4_0) {
                return a->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(a) && ggml_is_contiguous_rows(op) && a->ne[0]%32 == 0;
            }
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                   (a->type == GGML_TYPE_F32 || (mx_readable(a->type) && ggml_is_contiguous_rows(a)));
        default:
            break;
    }
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(op) || !a || !ggml_is_contiguous_rows(a)) {
        return false;
    }
    switch (op->op) {
        case GGML_OP_MUL_MAT:
            return mx_readable(a->type) && b->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(b) && !op->src[3] &&
                   (!op->src[2] || (op->src[2]->type == GGML_TYPE_F32 && ggml_is_vector(op->src[2]) &&
                    (op->src[2]->ne[0] == 1 || op->src[2]->ne[0] == op->ne[0])));
        case GGML_OP_GET_ROWS: return mx_readable(a->type) && b->type == GGML_TYPE_I32;
        case GGML_OP_RMS_NORM:
        case GGML_OP_SCALE:
        case GGML_OP_FILL: return a->type == GGML_TYPE_F32;
        case GGML_OP_UNARY: return a->type == GGML_TYPE_F32 && ggml_get_unary_op(op) == GGML_UNARY_OP_SILU;
        case GGML_OP_GLU:
            return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && a->type == GGML_TYPE_F32 &&
                   (!b || (b->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(b)));
        case GGML_OP_ADD:
        case GGML_OP_DIV:
        case GGML_OP_MUL:
            return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(b) && ggml_are_same_shape(a, op);
        default:
            return false;
    }
}

void metax_launch(const ggml_tensor * op, mcStream_t stream, int wave_size) {
    const mx_tensor a = mx_desc(op->src[0]), b = mx_desc(op->src[1]), dst = mx_desc(op);
    const int64_t rows = ggml_nrows(op);
    switch (op->op) {
        case GGML_OP_SET_ROWS:
        case GGML_OP_FLASH_ATTN_EXT:
            metax_launch_attention(op, stream);
            break;
        case GGML_OP_MUL_MAT:
            if (dst.ne[1] >= 4) {
                mx_dispatch_mm<8>(a, b, dst, mx_desc(op->src[2]), stream, wave_size);
            } else {
                mx_dispatch_mm<1>(a, b, dst, mx_desc(op->src[2]), stream, wave_size);
            }
            break;
        case GGML_OP_RMS_NORM:
            mx_rms_norm<<<rows, mx_threads, 0, stream>>>(a, dst, ggml_get_op_params_f32(op, 0));
            break;
        case GGML_OP_ROPE: {
            const float base = ggml_get_op_params_f32(op, 5), scale = ggml_get_op_params_f32(op, 6), ext = ggml_get_op_params_f32(op, 7);
            float mag = ggml_get_op_params_f32(op, 8);
            float corr[2] = {};
            if (ext != 0.0f) {
                ggml_rope_yarn_corr_dims(op->op_params[1], op->op_params[4], base, ggml_get_op_params_f32(op, 9), ggml_get_op_params_f32(op, 10),
                                          ggml_rope_get_truncate(op), corr);
                mag *= 1.0f + 0.1f*logf(1.0f/scale);
            }
            mx_rope<<<rows, mx_threads, 0, stream>>>(a, b, mx_desc(op->src[2]), dst, op->op_params[1], op->op_params[15],
                    op->op_params[2] == GGML_ROPE_TYPE_NEOX, base, scale, mag, ext, corr[0], corr[1]);
            break;
        }
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            mx_copy<<<rows, mx_threads, 0, stream>>>(a, dst);
            break;
        default:
            mx_elementwise<<<rows, mx_threads, 0, stream>>>(a, b, dst, op->op, ggml_get_op_params_f32(op, 0), ggml_get_op_params_f32(op, 1), op->op_params[1] != 0);
    }
}
