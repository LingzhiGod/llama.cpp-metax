#include "ggml-metax.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "kernels.h"
#include "ops.h"
#ifdef GGML_METAX_FLASH_ATTN
#include "flash-attn.h"
#endif

#ifdef GGML_METAX_MCCL
#include <mccl.h>
#endif

#include <algorithm>
#include <cstring>
#include <future>
#include <string>
#include <vector>

#define MX_CHECK(call) do { \
    const mcError_t rc = (call); \
    if (rc != mcSuccess) { GGML_ABORT("MetaX: %s: %s", #call, mcGetErrorString(rc)); } \
} while (0)

struct mx_device {
    int id;
    int wave_size;
    std::string name;
    std::string description;
    char pci[32] = {};
    ggml_backend_device dev = {};
    ggml_backend_buffer_type buft = {};
};

static mx_device * device(ggml_backend_dev_t dev) {
    return static_cast<mx_device *>(dev->context);
}

static void select_device(ggml_backend_dev_t dev) {
    MX_CHECK(mcSetDevice(device(dev)->id));
}

static mcStream_t stream_of(ggml_backend_t backend) {
    return static_cast<mx_context *>(backend->context)->stream;
}

struct mx_staging {
    static constexpr size_t limit = 4*1024*1024;
    char * pinned = nullptr;
    std::vector<char> fallback;
    bool attempted = false;

    char * get(size_t bytes) {
        if (!attempted && bytes >= 64*1024) {
            attempted = true;
            if (mcMallocHost(reinterpret_cast<void **>(&pinned), 2*limit, mcMallocHostPortable) != mcSuccess) {
                mcGetLastError();
                pinned = nullptr;
            }
        }
        if (pinned) {
            return pinned;
        }
        if (fallback.size() < bytes) {
            fallback.resize(bytes);
        }
        return fallback.data();
    }

    ~mx_staging() {
        if (pinned) {
            mcFreeHost(pinned);
        }
    }
};

// MACA can silently fail to pin read-only file mappings. Stage uploads through
// writable pages and pack the strided slices of tensor-parallel weights here.
static void mx_upload(ggml_backend_buffer_t buf, ggml_tensor * t, const void * data, size_t offset, size_t width,
                      size_t rows, size_t dst_pitch, size_t src_pitch) {
    select_device(buf->buft->device);
    constexpr size_t limit = mx_staging::limit;
    thread_local mx_staging host;
    bool pending = false;
    unsigned slot = 0;
    char * dst = static_cast<char *>(t->data) + offset;
    const char * src = static_cast<const char *>(data);
    for (size_t col = 0; col < width; col += limit) {
        const size_t bytes = std::min(limit, width - col);
        const size_t chunk = std::min(rows, limit/bytes);
        char * base = host.get(chunk*bytes);
        for (size_t row = 0; row < rows; row += chunk) {
            const size_t n = std::min(chunk, rows - row);
            char * staging = base + slot*limit;
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(staging + i*bytes, src + (row+i)*src_pitch + col, bytes);
            }
            char * out = dst + row*dst_pitch + col;
            // Fill the next slot on the CPU while the previous transfer is in flight.
            if (pending) {
                MX_CHECK(mcStreamSynchronize(nullptr));
                pending = false;
            }
            if (host.pinned && (width > limit || rows > chunk) && (n == 1 || dst_pitch == bytes)) {
                MX_CHECK(mcMemcpyAsync(out, staging, n*bytes, mcMemcpyHostToDevice, nullptr));
                pending = true;
                slot ^= 1;
            } else if (n == 1 || dst_pitch == bytes) {
                MX_CHECK(mcMemcpy(out, staging, n*bytes, mcMemcpyHostToDevice));
            } else {
                MX_CHECK(mcMemcpy2D(out, dst_pitch, staging, bytes, bytes, n, mcMemcpyHostToDevice));
            }
        }
    }
    if (pending) {
        MX_CHECK(mcStreamSynchronize(nullptr));
    }
}

// Overlap the one-time mcBLAS initialization with the first weight upload.
static void mx_preload_blas(int id) {
    static const auto warmup = std::async(std::launch::async | std::launch::deferred, [id]() {
        mcblasHandle_t handle = nullptr;
        if (mcSetDevice(id) == mcSuccess && mcblasCreate(&handle) == MCBLAS_STATUS_SUCCESS) {
            mcblasDestroy(handle);
        }
    });
}

static ggml_backend_buffer_t mx_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    select_device(buft->device);
    if (size >= 1024*1024) {
        mx_preload_blas(device(buft->device)->id);
    }
    void * ptr = nullptr;
    const mcError_t rc = mcMalloc(&ptr, size);
    if (rc != mcSuccess) {
        GGML_LOG_ERROR("MetaX: allocation of %zu bytes failed: %s\n", size, mcGetErrorString(rc));
        mcGetLastError();
        return nullptr;
    }

    ggml_backend_buffer_i iface = {};
    iface.get_base = [](ggml_backend_buffer_t buf) { return buf->context; };
    iface.free_buffer = [](ggml_backend_buffer_t buf) {
        select_device(buf->buft->device);
        MX_CHECK(mcFree(buf->context));
    };
    iface.clear = [](ggml_backend_buffer_t buf, uint8_t val) {
        select_device(buf->buft->device);
        MX_CHECK(mcMemset(buf->context, val, buf->size));
    };
    iface.memset_tensor = [](ggml_backend_buffer_t buf, ggml_tensor * t, uint8_t val, size_t off, size_t len) {
        select_device(buf->buft->device);
        MX_CHECK(mcMemset(static_cast<char *>(t->data) + off, val, len));
    };
    iface.set_tensor = [](ggml_backend_buffer_t buf, ggml_tensor * t, const void * src, size_t off, size_t len) {
        mx_upload(buf, t, src, off, len, 1, len, len);
    };
    iface.set_tensor_2d = mx_upload;
    iface.get_tensor = [](ggml_backend_buffer_t buf, const ggml_tensor * t, void * dst, size_t off, size_t len) {
        select_device(buf->buft->device);
        MX_CHECK(mcMemcpy(dst, static_cast<const char *>(t->data) + off, len, mcMemcpyDeviceToHost));
    };
    iface.cpy_tensor = [](ggml_backend_buffer_t buf, const ggml_tensor * src, ggml_tensor * dst) {
        if (!src->buffer || src->buffer->buft->iface.alloc_buffer != mx_alloc) {
            return false;
        }
        select_device(buf->buft->device);
        const int from = device(src->buffer->buft->device)->id;
        const int to   = device(buf->buft->device)->id;
        if (from == to) {
            MX_CHECK(mcMemcpy(dst->data, src->data, ggml_nbytes(src), mcMemcpyDeviceToDevice));
        } else if (mcMemcpyPeer(dst->data, to, src->data, from, ggml_nbytes(src)) != mcSuccess) {
            mcGetLastError();
            return false;
        }
        return true;
    };
    return ggml_backend_buffer_init(buft, iface, ptr, size);
}

static ggml_status mx_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    select_device(backend->device);
    auto & ctx = *static_cast<mx_context *>(backend->context);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node) || ggml_op_is_empty(node->op)) {
            continue;
        }
        if (!metax_supports_op(node)) {
            GGML_LOG_ERROR("MetaX: unsupported %s on %s\n", ggml_op_desc(node), node->name);
            return GGML_STATUS_FAILED;
        }
        bool done = false;
        if (node->op == GGML_OP_RMS_NORM && ggml_nrows(node) <= 64 &&
            ggml_can_fuse(graph, i, {GGML_OP_RMS_NORM, GGML_OP_MUL}) &&
            metax_rms_mul(node, ggml_graph_node(graph, i+1), ctx.stream)) {
            ++i;
            done = true;
        } else if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) {
            done = ctx.silu(node);
        } else if (node->op == GGML_OP_MUL_MAT) {
            done = mx_gemm(ctx, node);
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT && ctx.scratch) {
            done = mx_decode_q8(node, ctx.stream, ctx.scratch, ctx.scratch_size);
#ifdef GGML_METAX_FLASH_ATTN
            if (!done) {
                done = mx_flash_official(node, ctx.stream, ctx.scratch, ctx.scratch_size);
            }
#endif
        } else {
            done = mx_blas_op(ctx.blas, node);
        }
        if (!done) {
            metax_launch(node, ctx.stream, device(backend->device)->wave_size);
        }
        const mcError_t rc = mcGetLastError();
        if (rc != mcSuccess) {
            GGML_LOG_ERROR("MetaX: %s on %s: %s\n", ggml_op_desc(node), node->name, mcGetErrorString(rc));
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_guid mx_guid = { 0xcb, 0x28, 0xb4, 0x91, 0xd3, 0xab, 0x48, 0x87, 0x8b, 0x71, 0x38, 0xef, 0x76, 0xa7, 0x97, 0x91 };

static ggml_backend_t mx_init(ggml_backend_dev_t dev, const char *) {
    select_device(dev);
    auto * ctx = new mx_context;
    if (!ctx->init()) {
        GGML_LOG_ERROR("MetaX: failed to initialize stream\n");
        delete ctx;
        return nullptr;
    }

    ggml_backend_i iface = {};
    iface.get_name = [](ggml_backend_t b) { return device(b->device)->name.c_str(); };
    iface.free = [](ggml_backend_t b) {
        select_device(b->device);
        delete static_cast<mx_context *>(b->context);
        delete b;
    };
    iface.synchronize = [](ggml_backend_t b) {
        select_device(b->device);
        MX_CHECK(mcStreamSynchronize(stream_of(b)));
    };
    iface.graph_compute = mx_compute;
    return new ggml_backend { &mx_guid, iface, dev, ctx };
}

#ifdef GGML_METAX_MCCL
struct mx_mccl_api : mx_library {
    mx_mccl_api() : mx_library("libmccl.so") {}

    MX_SYMBOL(mcclCommInitAll);
    MX_SYMBOL(mcclGetErrorString);
    MX_SYMBOL(mcclGetUniqueId);
    MX_SYMBOL(mcclCommInitRank);
    MX_SYMBOL(mcclCommDestroy);
    MX_SYMBOL(mcclGroupStart);
    MX_SYMBOL(mcclAllReduce);
    MX_SYMBOL(mcclGroupEnd);
};

static const mx_mccl_api & mx_mccl() {
    static const mx_mccl_api api;
    return api;
}

struct mx_comm {
    std::vector<ggml_backend_t> backends;
    std::vector<mcclComm_t> ranks;
};

static void * mx_comm_init(ggml_backend_t * backends, size_t n) {
    std::vector<int> ids;
    for (size_t i = 0; i < n; ++i) {
        if (!backends[i] || !ggml_guid_matches(backends[i]->guid, &mx_guid)) {
            return nullptr;
        }
        ids.push_back(device(backends[i]->device)->id);
    }
    if (!mx_mccl().available) {
        return nullptr;
    }
    std::vector<mcclComm_t> ranks(n);
    const mcclResult_t rc = mx_mccl().mcclCommInitAll(ranks.data(), int(n), ids.data());
    if (rc != mcclSuccess) {
        GGML_LOG_WARN("MetaX: MCCL initialization failed: %s, using generic reduction\n", mx_mccl().mcclGetErrorString(rc));
        return nullptr;
    }
    GGML_LOG_INFO("MetaX: MCCL tensor parallelism across %zu devices\n", n);
    return new mx_comm { { backends, backends + n }, std::move(ranks) };
}

static void * mx_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
        ggml_backend_comm_bootstrap_callback bootstrap, void * data) {
    select_device(backend->device);
    if (!mx_mccl().available) {
        return nullptr;
    }
    mcclUniqueId id = {};
    if (rank == 0 && mx_mccl().mcclGetUniqueId(&id) != mcclSuccess) {
        return nullptr;
    }
    std::vector<mcclUniqueId> ids(world_size);
    if (!bootstrap(data, &id, ids.data(), sizeof(id))) {
        return nullptr;
    }
    mcclComm_t comm;
    if (mx_mccl().mcclCommInitRank(&comm, world_size, ids.front(), rank) != mcclSuccess) {
        return nullptr;
    }
    return new mx_comm { { backend }, { comm } };
}

static void mx_comm_free(void * ctx) {
    auto * c = static_cast<mx_comm *>(ctx);
    for (size_t i = 0; i < c->ranks.size(); ++i) {
        ggml_backend_synchronize(c->backends[i]);
        mx_mccl().mcclCommDestroy(c->ranks[i]);
    }
    delete c;
}

static bool mx_allreduce(void * ctx, ggml_tensor ** tensors) {
    auto * c = static_cast<mx_comm *>(ctx);
    const int64_t count = ggml_nelements(tensors[0]);
    if (count == 0) {
        return true;
    }
    for (size_t i = 0; i < c->ranks.size(); ++i) {
        const auto * t = tensors[i];
        if (!ggml_is_contiguously_allocated(t) || t->type != GGML_TYPE_F32 || ggml_nelements(t) != count) {
            return false;
        }
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            select_device(c->backends[i]->device);
            MX_CHECK(mcMemsetAsync(t->data, 0, ggml_nbytes(t), stream_of(c->backends[i])));
        }
    }
    GGML_ASSERT(mx_mccl().mcclGroupStart() == mcclSuccess);
    for (size_t i = 0; i < c->ranks.size(); ++i) {
        select_device(c->backends[i]->device);
        void * ptr = tensors[i]->data;
        GGML_ASSERT(mx_mccl().mcclAllReduce(ptr, ptr, count, mcclFloat, mcclSum, c->ranks[i], stream_of(c->backends[i])) == mcclSuccess);
    }
    GGML_ASSERT(mx_mccl().mcclGroupEnd() == mcclSuccess);
    return true;
}
#endif

#undef MX_SYMBOL

static void * mx_proc(ggml_backend_reg_t, const char * name) {
#ifdef GGML_METAX_MCCL
    if (strcmp(name, "ggml_backend_comm_init") == 0)             { return (void *) mx_comm_init; }
    // RPC negotiates its pairwise fallback before calling the rank initializer.
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return mx_mccl().available ? (void *) mx_comm_init_rank : nullptr;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0)             { return (void *) mx_comm_free; }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) { return (void *) mx_allreduce; }
#else
    GGML_UNUSED(name);
#endif
    return nullptr;
}

static void mx_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    select_device(dev);
    MX_CHECK(mcMemGetInfo(free, total));
}

static void mx_register(mx_device & d, ggml_backend_reg_t reg, int id, const char * description) {
    d.id = id;
    d.name = "MetaX" + std::to_string(id);
    d.description = description;
    MX_CHECK(mcDeviceGetPCIBusId(d.pci, sizeof(d.pci), id));
    d.dev.context = &d;
    d.dev.reg = reg;
    auto & iface = d.dev.iface;
    iface.get_name        = [](ggml_backend_dev_t dev) { return device(dev)->name.c_str(); };
    iface.get_description = [](ggml_backend_dev_t dev) { return device(dev)->description.c_str(); };
    iface.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    iface.get_memory      = mx_memory;
    iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name        = device(dev)->name.c_str();
        props->description = device(dev)->description.c_str();
        props->device_id   = device(dev)->pci;
        props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
        props->caps.mmap_support = true;
        mx_memory(dev, &props->memory_free, &props->memory_total);
    };
    iface.init_backend    = mx_init;
    iface.get_buffer_type = [](ggml_backend_dev_t dev) { return &device(dev)->buft; };
    iface.supports_op     = [](ggml_backend_dev_t, const ggml_tensor * op) { return metax_supports_op(op); };
    iface.supports_buft   = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) { return buft == &device(dev)->buft; };

    d.buft.device = &d.dev;
    d.buft.iface.get_name = [](ggml_backend_buffer_type_t b) { return device(b->device)->name.c_str(); };
    d.buft.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 256; };
    d.buft.iface.alloc_buffer = mx_alloc;
}

ggml_backend_reg_t ggml_backend_metax_reg() {
    static std::vector<mx_device> devices;
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            [](ggml_backend_reg_t) { return "MetaX"; },
            [](ggml_backend_reg_t) { return devices.size(); },
            [](ggml_backend_reg_t, size_t i) { return &devices.at(i).dev; },
            mx_proc,
        },
        nullptr
    };
    static const bool initialized = []() {
        int n = 0;
        if (mcGetDeviceCount(&n) == mcSuccess) {
            devices.resize(n);
            for (int i = 0; i < n; ++i) {
                mcDeviceProp_t prop = {};
                MX_CHECK(mcGetDeviceProperties(&prop, i));
                devices[i].wave_size = prop.warpSize;
                mx_register(devices[i], &reg, i, prop.name);
                GGML_LOG_INFO("MetaX%d: %s (%s), warp size %d\n", i, prop.name, devices[i].pci, prop.warpSize);
            }
        }
        return true;
    }();
    GGML_UNUSED(initialized);
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_metax_reg)
