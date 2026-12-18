#include <hetmesh/backend_abi.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <new>

struct HmContextImpl {
    int32_t device;
    HmAdapterDesc adapters[3];
};

namespace {
constexpr unsigned block_size = 256;

__global__ void fp32_to_bf16_kernel(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        dst[i] = static_cast<uint16_t>(__float_as_uint(src[i]) >> 16);
    }
}

__global__ void fp16_to_bf16_kernel(const __half* src, uint16_t* dst, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        dst[i] = static_cast<uint16_t>(__float_as_uint(__half2float(src[i])) >> 16);
    }
}

__device__ float bf16_value(uint16_t bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__global__ void bf16_to_int8_per_row_kernel(const uint16_t* src, int8_t* dst, size_t rows,
                                            size_t width, const float* scales_in,
                                            float* scales_out) {
    __shared__ float maxima[block_size];
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base = row * width;
        float scale;
        if (scales_in) {
            scale = scales_in[row];
        } else {
            float peak = 0;
            for (size_t j = threadIdx.x; j < width; j += blockDim.x) {
                float x = fabsf(bf16_value(src[base + j]));
                if (isnan(x) || x > peak) peak = x;
            }
            maxima[threadIdx.x] = peak;
            __syncthreads();
            for (unsigned step = block_size / 2; step; step >>= 1) {
                if (threadIdx.x < step) {
                    float other = maxima[threadIdx.x + step];
                    if (isnan(other) || other > maxima[threadIdx.x]) maxima[threadIdx.x] = other;
                }
                __syncthreads();
            }
            scale = maxima[0] / 127.0f;
            if (!threadIdx.x) scales_out[row] = scale;
        }
        for (size_t j = threadIdx.x; j < width; j += blockDim.x) {
            float x = bf16_value(src[base + j]);
            float q = isfinite(x) && isfinite(scale) && scale != 0.f ? nearbyintf(x / scale) : 0.f;
            dst[base + j] = static_cast<int8_t>(fminf(127.f, fmaxf(-127.f, q)));
        }
        __syncthreads();
    }
}

HmStatus status(cudaError_t rc) {
    switch (rc) {
    case cudaSuccess:
        return HM_OK;
    case cudaErrorInvalidValue:
        return HM_ERR_INVALID_ARG;
    case cudaErrorMemoryAllocation:
        return HM_ERR_NO_MEMORY;
    case cudaErrorNotSupported:
        return HM_ERR_UNSUPPORTED;
    default:
        return HM_ERR_DEVICE;
    }
}

cudaStream_t stream(HmStream s) {
    return reinterpret_cast<cudaStream_t>(s);
}
cudaEvent_t event(HmEvent e) {
    return reinterpret_cast<cudaEvent_t>(e);
}

HmStatus create(int32_t device, HmContext* out) {
    if (!out || device < 0) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    int clock_khz = 0, bus_bits = 0;
    if (auto rc = cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device))
        return status(rc);
    if (auto rc = cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device))
        return status(rc);
    // Roofline estimates in input Gb/s, accounting for reads and writes.
    const double bandwidth = 2e-6 * clock_khz * bus_bits;
    if (bandwidth <= 0) return HM_ERR_DEVICE;
    auto* ctx = new (std::nothrow)
        HmContextImpl{device,
                      {{"fp32_to_bf16", HM_DTYPE_FP32, HM_DTYPE_BF16, "contiguous", "contiguous",
                        bandwidth * 4 / 6, 0, 0, HM_DTYPE_FP32, HM_REGION_PAYLOAD, 1},
                       {"fp16_to_bf16", HM_DTYPE_FP16, HM_DTYPE_BF16, "contiguous", "contiguous",
                        bandwidth / 2, 0, 0, HM_DTYPE_FP32, HM_REGION_PAYLOAD, 1},
                       {"bf16_to_int8_per_row", HM_DTYPE_BF16, HM_DTYPE_INT8, "contiguous",
                        "contiguous", bandwidth * 2 / 5, 1, 1, HM_DTYPE_FP32,
                        HM_REGION_PAYLOAD | HM_REGION_COMPANION_SCALE, 1}}};
    if (!ctx) return HM_ERR_NO_MEMORY;
    *out = ctx;
    return HM_OK;
}

HmStatus destroy(HmContext ctx) {
    delete ctx;
    return HM_OK;
}

HmStatus capabilities(HmContext ctx, int32_t device, HmCapabilities* caps) {
    if (!ctx || ctx->device != device || !caps) return HM_ERR_INVALID_ARG;
    *caps = {};
    caps->default_visibility = {HM_VIS_TENSOR, HM_VIS_TENSOR};
    caps->alloc_visibility[HM_ALLOC_APP_TENSOR] = caps->default_visibility;
    caps->alloc_visibility[HM_ALLOC_DEVICE_STAGING] = caps->default_visibility;
    caps->alloc_visibility[HM_ALLOC_PINNED_HOST] = {HM_VIS_HOST_ONLY, HM_VIS_HOST_ONLY};
    caps->copy_paths = HM_PATH_D2D | HM_PATH_H2D | HM_PATH_D2H | HM_PATH_IPC | HM_PATH_NVLINK |
                       HM_PATH_PCIE_P2P | HM_PATH_HOST_COPY;
    caps->async_copy_paths = caps->copy_paths & ~HM_PATH_HOST_COPY;
    caps->ordering = HM_ORDER_STREAM_EVENT;
    caps->adapter_count = 3;
    caps->adapters = ctx->adapters;
    return HM_OK;
}

HmStatus pointer_device(HmContext ctx, const void* ptr, int32_t* out) {
    if (!ctx || !ptr || !out) return HM_ERR_INVALID_ARG;
    cudaPointerAttributes attr{};
    if (auto rc = cudaPointerGetAttributes(&attr, ptr)) return status(rc);
    *out = attr.device;
    return HM_OK;
}

HmStatus pci(HmContext ctx, int32_t device, char* buf, size_t len) {
    if (!ctx || ctx->device != device || !buf || !len || len > INT_MAX) return HM_ERR_INVALID_ARG;
    return status(cudaDeviceGetPCIBusId(buf, static_cast<int>(len), device));
}

HmStatus release(HmContext ctx, HmAllocationClass cls, void* ptr) {
    if (!ctx || !ptr) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cls == HM_ALLOC_PINNED_HOST ? cudaFreeHost(ptr) : cudaFree(ptr));
}

HmStatus allocate(HmContext ctx, int32_t device, HmAllocationClass cls, uint32_t usage,
                  size_t bytes, size_t alignment, void** out) {
    if (!ctx || ctx->device != device || !out || !bytes || !alignment ||
        (alignment & (alignment - 1)) || (usage & ~(HM_MEM_USAGE_RDMA | HM_MEM_USAGE_IPC)) ||
        cls < HM_ALLOC_APP_TENSOR || cls > HM_ALLOC_PINNED_HOST)
        return HM_ERR_INVALID_ARG;
    if (cls == HM_ALLOC_PINNED_HOST && (usage & HM_MEM_USAGE_IPC)) return HM_ERR_UNSUPPORTED;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    void* ptr = nullptr;
    auto rc = cls == HM_ALLOC_PINNED_HOST ? cudaMallocHost(&ptr, bytes) : cudaMalloc(&ptr, bytes);
    if (rc != cudaSuccess) return status(rc);
    if (reinterpret_cast<uintptr_t>(ptr) % alignment) {
        auto result = release(ctx, cls, ptr);
        return result == HM_OK ? HM_ERR_UNSUPPORTED : result;
    }
    *out = ptr;
    return HM_OK;
}

HmStatus create_stream(HmContext ctx, int32_t device, HmStream* out) {
    if (!ctx || ctx->device != device || !out) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    cudaStream_t s{};
    if (auto rc = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)) return status(rc);
    *out = reinterpret_cast<HmStream>(s);
    return HM_OK;
}

HmStatus destroy_stream(HmContext ctx, HmStream s) {
    if (!ctx || !s) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cudaStreamDestroy(stream(s)));
}

HmStatus record(HmContext ctx, HmStream s, HmEvent* out) {
    if (!ctx || !out || !s) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    cudaEvent_t e{};
    if (auto rc = cudaEventCreateWithFlags(&e, cudaEventDisableTiming)) return status(rc);
    if (auto rc = cudaEventRecord(e, stream(s))) {
        cudaEventDestroy(e);
        return status(rc);
    }
    *out = reinterpret_cast<HmEvent>(e);
    return HM_OK;
}

HmStatus poll_event(HmContext ctx, HmEvent e, uint8_t* ready) {
    if (!ctx || !ready || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    auto rc = cudaEventQuery(event(e));
    *ready = rc == cudaSuccess;
    return rc == cudaErrorNotReady ? HM_OK : status(rc);
}

HmStatus wait(HmContext ctx, HmEvent e) {
    if (!ctx || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cudaEventSynchronize(event(e)));
}

HmStatus stream_wait(HmContext ctx, HmStream s, HmEvent e) {
    if (!ctx || !s || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cudaStreamWaitEvent(stream(s), event(e), 0));
}

HmStatus destroy_event(HmContext ctx, HmEvent e) {
    if (!ctx || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cudaEventDestroy(event(e)));
}

HmStatus copy(HmContext ctx, int32_t device, HmCopyKind kind, void* dst, const void* src,
              size_t bytes, HmStream s) {
    if (!ctx || ctx->device != device || !src || !dst || !bytes || kind < HM_COPY_D2D ||
        kind > HM_COPY_H2H)
        return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    constexpr cudaMemcpyKind modes[] = {cudaMemcpyDeviceToDevice, cudaMemcpyHostToDevice,
                                        cudaMemcpyDeviceToHost, cudaMemcpyHostToHost};
    return status(cudaMemcpyAsync(dst, src, bytes, modes[kind], stream(s)));
}

HmStatus rects(HmContext ctx, int32_t device, const HmCopyRect* rs, size_t count, HmStream s) {
    if (!ctx || ctx->device != device || !rs || !count) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    for (size_t i = 0; i < count; ++i) {
        const auto& r = rs[i];
        if (auto rc = cudaMemcpy2DAsync(r.dst, r.dst_pitch, r.src, r.src_pitch, r.width, r.height,
                                        cudaMemcpyDefault, stream(s)))
            return status(rc);
    }
    return HM_OK;
}

HmStatus transform(HmContext ctx, int32_t device, const HmTransformDesc* t, HmStream s) {
    if (!ctx || ctx->device != device || !t || !t->src || !t->dst || !t->elements ||
        !t->src_format || !t->dst_format || t->elements > SIZE_MAX - t->element_offset)
        return HM_ERR_INVALID_ARG;
    if (std::strcmp(t->src_format, "contiguous") || std::strcmp(t->dst_format, "contiguous"))
        return HM_ERR_UNSUPPORTED;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    size_t n = t->elements, off = t->element_offset;
    unsigned grid = static_cast<unsigned>(std::min<size_t>(65535, 1 + (n - 1) / block_size));
    if (t->src_dtype == HM_DTYPE_FP32 && t->dst_dtype == HM_DTYPE_BF16) {
        fp32_to_bf16_kernel<<<grid, block_size, 0, stream(s)>>>(
            static_cast<const float*>(t->src) + off, static_cast<uint16_t*>(t->dst) + off, n);
    } else if (t->src_dtype == HM_DTYPE_FP16 && t->dst_dtype == HM_DTYPE_BF16) {
        fp16_to_bf16_kernel<<<grid, block_size, 0, stream(s)>>>(
            static_cast<const __half*>(t->src) + off, static_cast<uint16_t*>(t->dst) + off, n);
    } else if (t->src_dtype == HM_DTYPE_BF16 && t->dst_dtype == HM_DTYPE_INT8) {
        if (!t->row_width || n % t->row_width || off % t->row_width ||
            (!t->row_scales_in && !t->row_scales_out))
            return HM_ERR_INVALID_ARG;
        size_t rows = n / t->row_width, first = off / t->row_width;
        grid = static_cast<unsigned>(std::min<size_t>(65535, rows));
        bf16_to_int8_per_row_kernel<<<grid, block_size, 0, stream(s)>>>(
            static_cast<const uint16_t*>(t->src) + off, static_cast<int8_t*>(t->dst) + off, rows,
            t->row_width, t->row_scales_in ? t->row_scales_in + first : nullptr,
            t->row_scales_out ? t->row_scales_out + first : nullptr);
    } else
        return HM_ERR_UNSUPPORTED;
    return status(cudaGetLastError());
}

HmStatus publish(HmContext, int32_t, void*, size_t, HmStream) {
    return HM_OK;
}

static_assert(sizeof(cudaIpcMemHandle_t) == HM_IPC_HANDLE_SIZE);

HmStatus export_ipc(HmContext ctx, const void* ptr, size_t bytes, HmIpcHandle* out,
                    size_t* offset) {
    if (!ctx || !ptr || !out || !bytes || !offset) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    CUdeviceptr base{};
    size_t size = 0;
    auto address = reinterpret_cast<CUdeviceptr>(ptr);
    if (cuMemGetAddressRange(&base, &size, address) != CUDA_SUCCESS) return HM_ERR_DEVICE;
    *offset = address - base;
    if (*offset > size || bytes > size - *offset) return HM_ERR_INVALID_ARG;
    cudaIpcMemHandle_t handle{};
    if (auto rc = cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(base))) return status(rc);
    std::memcpy(out->bytes, &handle, sizeof(handle));
    return HM_OK;
}

HmStatus open_ipc(HmContext ctx, int32_t device, const HmIpcHandle* handle, void** out) {
    if (!ctx || ctx->device != device || !handle || !out) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(device)) return status(rc);
    cudaIpcMemHandle_t native{};
    std::memcpy(&native, handle->bytes, sizeof(native));
    return status(cudaIpcOpenMemHandle(out, native, cudaIpcMemLazyEnablePeerAccess));
}

HmStatus close_ipc(HmContext ctx, void* ptr) {
    if (!ctx || !ptr) return HM_ERR_INVALID_ARG;
    if (auto rc = cudaSetDevice(ctx->device)) return status(rc);
    return status(cudaIpcCloseMemHandle(ptr));
}
} // namespace

extern "C" const HmBackendV1* hetmesh_backend_v1(void) {
    static const HmBackendV1 api{HM_BACKEND_ABI_VERSION,
                                 sizeof(HmBackendV1),
                                 "cuda",
                                 create,
                                 destroy,
                                 capabilities,
                                 pointer_device,
                                 pci,
                                 allocate,
                                 release,
                                 create_stream,
                                 destroy_stream,
                                 record,
                                 poll_event,
                                 wait,
                                 stream_wait,
                                 destroy_event,
                                 copy,
                                 rects,
                                 transform,
                                 publish,
                                 export_ipc,
                                 open_ipc,
                                 close_ipc};
    return &api;
}
