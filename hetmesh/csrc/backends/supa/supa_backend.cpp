#include <hetmesh/backend_abi.h>
#include <supa_runtime.h>
#include <driver/supa_driver_base.h>

#include <climits>
#include <cstring>
#include <mutex>
#include <new>

struct HmEventImpl {
    suEvent_t event;
    HmEvent next;
};

struct HmContextImpl {
    int32_t device;
    bool supports_16_section_uma;
    std::mutex mutex;
    HmEvent free_events = nullptr;
};

namespace {
using SupaContext = HmContextImpl;

HmStatus status(suError_t rc) {
    switch (rc) {
    case suSuccess:
        return HM_OK;
    case suErrorMemoryAllocation:
        return HM_ERR_NO_MEMORY;
    case suErrorInvalidValue:
        return HM_ERR_INVALID_ARG;
    case suErrorNotSupported:
        return HM_ERR_UNSUPPORTED;
    default:
        return HM_ERR_DEVICE;
    }
}

suStream_t stream(HmStream s) {
    return reinterpret_cast<suStream_t>(s);
}

HmStatus create(int32_t device, HmContext* out) {
    if (!out || device < 0) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(device)) return status(rc);
    void* ptr = nullptr;
    size_t pitch = 0;
    auto probe = suNumaMallocDevice(&ptr, &pitch, 1, 4096, suMemArchType4KUMA16);
    if (probe == suSuccess) {
        if (auto rc = suFree(ptr)) return status(rc);
    } else {
        if (probe != suErrorNotSupported && probe != suErrorInvalidValue) return status(probe);
        suGetLastError();
    }
    auto* ctx = new (std::nothrow) SupaContext;
    if (!ctx) return HM_ERR_NO_MEMORY;
    ctx->device = device;
    ctx->supports_16_section_uma = probe == suSuccess;
    *out = ctx;
    return HM_OK;
}

HmStatus destroy(HmContext ctx) {
    if (!ctx) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    HmStatus result = HM_OK;
    while (ctx->free_events) {
        auto e = ctx->free_events;
        ctx->free_events = e->next;
        if (auto rc = suEventDestroy(e->event)) result = status(rc);
        delete e;
    }
    delete ctx;
    return result;
}

HmStatus capabilities(HmContext ctx, int32_t device, HmCapabilities* caps) {
    if (!ctx || ctx->device != device || !caps) return HM_ERR_INVALID_ARG;
    *caps = {};
    caps->default_visibility = {HM_VIS_GPU_STAGING, HM_VIS_GPU_STAGING};
    caps->alloc_visibility[HM_ALLOC_APP_TENSOR] = caps->default_visibility;
    caps->alloc_visibility[HM_ALLOC_DEVICE_STAGING] = {HM_VIS_TENSOR, HM_VIS_TENSOR};
    caps->alloc_visibility[HM_ALLOC_PINNED_HOST] = {HM_VIS_HOST_ONLY, HM_VIS_HOST_ONLY};
    caps->copy_paths = HM_PATH_D2D | HM_PATH_H2D | HM_PATH_D2H | HM_PATH_IPC | HM_PATH_DIRECT_LINK |
                       HM_PATH_PCIE_P2P | HM_PATH_HOST_COPY;
    caps->async_copy_paths = caps->copy_paths & ~HM_PATH_HOST_COPY;
    caps->ordering = HM_ORDER_STREAM_EVENT;
    return HM_OK;
}

HmStatus pointer_device(HmContext ctx, const void* ptr, int32_t* out) {
    if (!ctx || !ptr || !out) return HM_ERR_INVALID_ARG;
    suPointerAttributes attr{};
    if (auto rc = suPointerGetAttributes(&attr, ptr)) return status(rc);
    *out = attr.device;
    return HM_OK;
}

HmStatus pci(HmContext ctx, int32_t device, char* buf, size_t len) {
    if (!ctx || ctx->device != device || !buf || !len || len > INT_MAX) return HM_ERR_INVALID_ARG;
    return status(suDeviceGetPCIBusId(buf, static_cast<int>(len), device));
}

HmStatus allocate(HmContext ctx, int32_t device, HmAllocationClass cls, uint32_t usage,
                  size_t bytes, size_t alignment, void** out) {
    if (!ctx || ctx->device != device || !out || !bytes || !alignment ||
        (alignment & (alignment - 1)) || (usage & ~(HM_MEM_USAGE_RDMA | HM_MEM_USAGE_IPC))) {
        return HM_ERR_INVALID_ARG;
    }
    if (auto rc = suSetDevice(device)) return status(rc);
    void* ptr = nullptr;
    if (cls == HM_ALLOC_PINNED_HOST) {
        if (usage & HM_MEM_USAGE_IPC) return HM_ERR_UNSUPPORTED;
        if (auto rc = suMallocHost(&ptr, bytes, suMallocHostDefault)) return status(rc);
    } else if (cls == HM_ALLOC_APP_TENSOR || cls == HM_ALLOC_DEVICE_STAGING) {
        const bool wide = cls == HM_ALLOC_DEVICE_STAGING && ctx->supports_16_section_uma &&
                          !(usage & HM_MEM_USAGE_IPC);
        size_t pitch = 0;
        auto arch = wide ? suMemArchType4KUMA16 : suMemArchType4KUMA;
        if (auto rc = suNumaMallocDevice(&ptr, &pitch, 1, bytes, arch)) return status(rc);
    } else
        return HM_ERR_INVALID_ARG;
    if (reinterpret_cast<uintptr_t>(ptr) % alignment) {
        if (auto rc = suFree(ptr)) return status(rc);
        return HM_ERR_UNSUPPORTED;
    }
    *out = ptr;
    return HM_OK;
}

HmStatus release(HmContext ctx, HmAllocationClass, void* ptr) {
    if (!ctx || !ptr) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    // The runtime's unified deallocator covers pinned and device memory.
    return status(suFree(ptr));
}

HmStatus create_stream(HmContext ctx, int32_t device, HmStream* out) {
    if (!ctx || ctx->device != device || !out) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(device)) return status(rc);
    suStream_t s{};
    if (auto rc = suStreamCreateWithFlags(&s, suStreamNonBlocking)) return status(rc);
    *out = reinterpret_cast<HmStream>(s);
    return HM_OK;
}

HmStatus destroy_stream(HmContext ctx, HmStream s) {
    if (!ctx || !s) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    return status(suStreamDestroy(stream(s)));
}

HmStatus record(HmContext ctx, HmStream s, HmEvent* out) {
    if (!ctx || !s || !out) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    HmEvent e;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        e = ctx->free_events;
        if (e) ctx->free_events = e->next;
    }
    if (!e) {
        e = new (std::nothrow) HmEventImpl{};
        if (!e) return HM_ERR_NO_MEMORY;
        if (auto rc = suEventCreateWithFlags(&e->event, suEventDisableTiming)) {
            delete e;
            return status(rc);
        }
    }
    if (auto rc = suEventRecord(e->event, stream(s))) {
        suEventDestroy(e->event);
        delete e;
        return status(rc);
    }
    *out = e;
    return HM_OK;
}

HmStatus poll_event(HmContext ctx, HmEvent e, uint8_t* ready) {
    if (!ctx || !e || !ready) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    auto rc = suEventQuery(e->event);
    *ready = rc == suSuccess;
    return rc == suErrorNotReady ? HM_OK : status(rc);
}

HmStatus wait(HmContext ctx, HmEvent e) {
    if (!ctx || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    return status(suEventSynchronize(e->event));
}

HmStatus stream_wait(HmContext ctx, HmStream s, HmEvent e) {
    if (!ctx || !s || !e) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    return status(suStreamWaitEvent(stream(s), e->event, 0));
}

HmStatus recycle(HmContext ctx, HmEvent e) {
    if (!ctx || !e) return HM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    e->next = ctx->free_events;
    ctx->free_events = e;
    return HM_OK;
}

HmStatus copy(HmContext ctx, int32_t device, HmCopyKind kind, void* dst, const void* src,
              size_t bytes, HmStream s) {
    if (!ctx || ctx->device != device || !src || !dst || !bytes || kind < HM_COPY_D2D ||
        kind > HM_COPY_H2H)
        return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(device)) return status(rc);
    constexpr suMemcpyKind modes[] = {suMemcpyDeviceToDevice, suMemcpyHostToDevice,
                                      suMemcpyDeviceToHost, suMemcpyHostToHost};
    return status(suMemcpyAsync(dst, src, bytes, stream(s), modes[kind]));
}

HmStatus rects(HmContext ctx, int32_t device, const HmCopyRect* rs, size_t count, HmStream s) {
    if (!ctx || ctx->device != device || !rs || !count) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(device)) return status(rc);
    for (size_t i = 0; i < count; ++i) {
        const auto& r = rs[i];
        if (r.height == 1) {
            if (auto rc = suMemcpyAsync(r.dst, r.src, r.width, stream(s), suMemcpyDeviceToDevice))
                return status(rc);
            continue;
        }
        if (auto rc = suMemcpy2DAsync(r.dst, r.dst_pitch, r.src, r.src_pitch, r.width, r.height,
                                      stream(s), suMemcpyDefault))
            return status(rc);
    }
    return HM_OK;
}

HmStatus transform(HmContext, int32_t, const HmTransformDesc*, HmStream) {
    return HM_ERR_UNSUPPORTED;
}
HmStatus publish(HmContext, int32_t, void*, size_t, HmStream) {
    return HM_OK;
}

static_assert(sizeof(suIpcMemHandle_t) == HM_IPC_HANDLE_SIZE);

HmStatus export_ipc(HmContext ctx, const void* ptr, size_t bytes, HmIpcHandle* out,
                    size_t* offset) {
    if (!ctx || !ptr || !out || !bytes || !offset) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    suDeviceptr_t base{};
    size_t size = 0;
    if (auto rc = sudrvMemGetAddressRange(&base, &size, const_cast<void*>(ptr))) return status(rc);
    *offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    if (*offset > size || bytes > size - *offset) return HM_ERR_INVALID_ARG;
    suIpcMemHandle_t handle{};
    if (auto rc = suIpcGetMemHandle(&handle, base)) return status(rc);
    std::memcpy(out->bytes, &handle, sizeof(handle));
    return HM_OK;
}

HmStatus open_ipc(HmContext ctx, int32_t device, const HmIpcHandle* handle, void** out) {
    if (!ctx || ctx->device != device || !handle || !out) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(device)) return status(rc);
    suIpcMemHandle_t native{};
    std::memcpy(&native, handle->bytes, sizeof(native));
    return status(suIpcOpenMemHandle(out, native, suIpcMemLazyEnablePeerAccess));
}

HmStatus close_ipc(HmContext ctx, void* ptr) {
    if (!ctx || !ptr) return HM_ERR_INVALID_ARG;
    if (auto rc = suSetDevice(ctx->device)) return status(rc);
    return status(suIpcCloseMemHandle(ptr));
}
} // namespace

extern "C" const HmBackendV1* hetmesh_backend_v1(void) {
    static const HmBackendV1 api{HM_BACKEND_ABI_VERSION,
                                 sizeof(HmBackendV1),
                                 "supa",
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
                                 recycle,
                                 copy,
                                 rects,
                                 transform,
                                 publish,
                                 export_ipc,
                                 open_ipc,
                                 close_ipc};
    return &api;
}
