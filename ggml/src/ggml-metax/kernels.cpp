#include "common.muh"
#include "attention.muh"
#include "q8-decode.muh"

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

// A group of 32 lanes consumes one 256-weight superblock. Each lane reads
// four packed bytes and the corresponding pair of four-element vectors.
static __device__ float mx_dot_q4_k(const block_q4_K & x, const float * y, int lane) {
    const int pair = lane/8;
    const int i = (lane%8)*4;
    uint4 header;
    uint32_t qs;
    __builtin_memcpy(&header, &x, sizeof(header));
    __builtin_memcpy(&qs, x.qs + 32*pair + i, sizeof(qs));

    // The high two bits of groups 4..7 are stored above the first four scales.
    const int shift = 16*(pair%2);
    const unsigned sc = (pair < 2 ? header.y : (header.w & 0x0f0f0f0fu) | ((header.y >> 2) & 0x30303030u)) >> shift;
    const unsigned mn = (pair < 2 ? header.z : ((header.w >> 4) & 0x0f0f0f0fu) | ((header.z >> 2) & 0x30303030u)) >> shift;
    const float d = mx_half_to_float(header.x);
    const float m = mx_half_to_float(header.x >> 16);
    const float4 lo = *reinterpret_cast<const float4 *>(y + 64*pair + i);
    const float4 hi = *reinterpret_cast<const float4 *>(y + 64*pair + i + 32);
    const float b0[] = { lo.x, lo.y, lo.z, lo.w };
    const float b1[] = { hi.x, hi.y, hi.z, hi.w };
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s0 += (d*(sc & 63)*((qs >> (8*j)) & 15) - m*(mn & 63))*b0[j];
        s1 += (d*((sc >> 8) & 63)*((qs >> (8*j + 4)) & 15) - m*((mn >> 8) & 63))*b1[j];
    }
    return s0 + s1;
}

static __device__ float mx_dot_q6_k(const block_q6_K & x, const float * y, int lane) {
    const int half_block = lane/16;
    const int i = (lane%16)*2;
    const float d = mx_half_to_float(x.d);
    uint16_t hi, lo0, lo1;
    __builtin_memcpy(&hi,  x.qh + 32*half_block + i,      sizeof(hi));
    __builtin_memcpy(&lo0, x.ql + 64*half_block + i,      sizeof(lo0));
    __builtin_memcpy(&lo1, x.ql + 64*half_block + i + 32, sizeof(lo1));
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = (j%2) ? lo1 : lo0;
        const float scale = d*x.scales[8*half_block + 2*j + i/16];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ql = (lo >> (8*c + (j/2)*4)) & 15;
            const int qh = (hi >> (8*c + 2*j)) & 3;
            sum += scale*((ql | (qh << 4)) - 32)*y[128*half_block + 32*j + i + c];
        }
    }
    return sum;
}

template<ggml_type type, int waves>
static __global__ void mx_matvec(const char * a, const float * b, float * dst, int k, size_t stride) {
    constexpr int lanes = QK_K/8;
    const int tid = threadIdx.x;
    const char * row = a + blockIdx.x*stride;
    float sum = 0.0f;
    #pragma unroll 2
    for (int block = tid/lanes; block < k/QK_K; block += waves*warpSize/lanes) {
        const float * y = b + block*QK_K;
        if constexpr (type == GGML_TYPE_Q4_K) {
            sum += mx_dot_q4_k(reinterpret_cast<const block_q4_K *>(row)[block], y, tid%lanes);
        } else {
            sum += mx_dot_q6_k(reinterpret_cast<const block_q6_K *>(row)[block], y, tid%lanes);
        }
    }
    #pragma unroll
    for (int d = warpSize/2; d; d >>= 1) {
        sum += __shfl_down_sync(~0ULL, sum, d);
    }
    if constexpr (waves > 1) {
        __shared__ float partial[waves];
        if (tid%warpSize == 0) {
            partial[tid/warpSize] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            for (int i = 1; i < waves; ++i) {
                sum += partial[i];
            }
        }
    }
    if (tid == 0) {
        dst[blockIdx.x] = sum;
    }
}

template<ggml_type type, int tile>
static void mx_launch_mm(mx_tensor a, mx_tensor b, mx_tensor dst, mx_tensor scales, mcStream_t stream, int wave_size) {
    const int64_t tiles = dst.ne[0]*((dst.ne[1]+tile-1)/tile)*dst.ne[2]*dst.ne[3];
    const int64_t blocks = (tiles + mx_waves-1)/mx_waves;
    const int block_size = mx_waves*wave_size;
    if constexpr (tile == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        if (!scales.data && tiles == dst.ne[0] && tiles < INT32_MAX && a.ne[0] < INT32_MAX &&
            a.ne[0]%QK_K == 0 && wave_size%32 == 0 && uintptr_t(b.data)%alignof(float4) == 0) {
            const float * y = reinterpret_cast<const float *>(b.data);
            float * out = reinterpret_cast<float *>(dst.data);
            if (type == GGML_TYPE_Q6_K && a.ne[0] <= 1024) {
                mx_matvec<type, 1><<<tiles, wave_size, 0, stream>>>(a.data, y, out, a.ne[0], a.nb[1]);
            } else {
                mx_matvec<type, 2><<<tiles, 2*wave_size, 0, stream>>>(a.data, y, out, a.ne[0], a.nb[1]);
            }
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

// Keep the unscaled values in registers across the row reduction.
template<int threads, int items>
static __global__ void mx_rms_mul(const float * x, const float * w, float * out, int cols, float eps) {
    const int tid = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x)*cols;
    float values[items];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = tid + i*threads;
        values[i] = j < cols ? x[base + j] : 0.0f;
        sum += values[i]*values[i];
    }
    #pragma unroll
    for (int d = warpSize/2; d; d >>= 1) {
        sum += __shfl_down_sync(~0ULL, sum, d);
    }
    __shared__ float waves[threads/warpSize];
    if (tid%warpSize == 0) {
        waves[tid/warpSize] = sum;
    }
    __syncthreads();
    sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < threads/warpSize; ++j) {
        sum += waves[j];
    }
    const float scale = rsqrtf(sum/cols + eps);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = tid + i*threads;
        if (j < cols) {
            out[base + j] = values[i]*scale*w[j];
        }
    }
}

bool metax_rms_mul(const ggml_tensor * norm, const ggml_tensor * mul, mcStream_t stream) {
    const ggml_tensor * weight = mul->src[1];
    if (mul->src[0] != norm || !weight || weight->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] || weight->data == mul->data ||
        !ggml_is_contiguous(norm->src[0]) || !ggml_is_contiguous(weight) || !ggml_is_contiguous(mul) ||
        norm->ne[0] > 4096) {
        return false;
    }
    const float eps = ggml_get_op_params_f32(norm, 0);
    const float * x = static_cast<const float *>(norm->src[0]->data);
    const float * w = static_cast<const float *>(weight->data);
    float * out = static_cast<float *>(mul->data);
    const int cols = int(norm->ne[0]);
    const int rows = int(ggml_nrows(norm));
    if (cols <= 128) {
        mx_rms_mul<128, 1><<<rows, 128, 0, stream>>>(x, w, out, cols, eps);
    } else {
        mx_rms_mul<512, 8><<<rows, 512, 0, stream>>>(x, w, out, cols, eps);
    }
    return true;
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

static __global__ void mx_swiglu(const float * gate, const float * up, float * dst, int64_t n) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = gate[i];
        dst[i] = x/(1.0f + expf(-x))*up[i];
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
    if (op->op == GGML_OP_GLU && b.data && ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        ggml_is_contiguous(op->src[1]) && ggml_are_same_shape(op, op->src[1])) {
        const int64_t n = ggml_nelements(op);
        mx_swiglu<<<(n + 255)/256, 256, 0, stream>>>(reinterpret_cast<const float *>(a.data),
                reinterpret_cast<const float *>(b.data), reinterpret_cast<float *>(dst.data), n);
        return;
    }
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
