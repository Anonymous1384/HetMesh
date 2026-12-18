#ifndef HETMESH_BACKEND_ABI_H
#define HETMESH_BACKEND_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_BACKEND_ABI_VERSION 1u
#define HM_IPC_HANDLE_SIZE 64u

typedef struct HmContextImpl* HmContext;
typedef struct HmStreamImpl* HmStream;
typedef struct HmEventImpl* HmEvent;
typedef struct HmIpcHandle {
    uint8_t bytes[HM_IPC_HANDLE_SIZE];
} HmIpcHandle;

typedef enum HmStatus {
    HM_OK = 0,
    HM_ERR_INVALID_ARG,
    HM_ERR_UNSUPPORTED,
    HM_ERR_NO_MEMORY,
    HM_ERR_DEVICE,
    HM_ERR_INTERNAL
} HmStatus;

typedef enum HmVisibility {
    HM_VIS_HOST_ONLY,
    HM_VIS_GPU_STAGING,
    HM_VIS_TENSOR
} HmVisibility;

typedef struct HmDirectionalVisibility {
    HmVisibility send;
    HmVisibility receive;
} HmDirectionalVisibility;

typedef enum HmCopyPath {
    HM_PATH_NONE = 0,
    HM_PATH_D2D = 1u << 0,
    HM_PATH_H2D = 1u << 1,
    HM_PATH_D2H = 1u << 2,
    HM_PATH_IPC = 1u << 3,
    HM_PATH_NVLINK = 1u << 4,
    HM_PATH_DIRECT_LINK = 1u << 5,
    HM_PATH_PCIE_P2P = 1u << 6,
    HM_PATH_HOST_COPY = 1u << 7
} HmCopyPath;

typedef enum HmOrderingMode {
    HM_ORDER_STREAM_EVENT,
    HM_ORDER_BLOCKING_SYNC
} HmOrderingMode;

typedef enum HmDType {
    HM_DTYPE_FP32,
    HM_DTYPE_FP16,
    HM_DTYPE_BF16,
    HM_DTYPE_INT8,
    HM_DTYPE_FP8_E4M3FN,
    HM_DTYPE_FP8_E4M3FNUZ
} HmDType;

typedef enum HmAllocationClass {
    HM_ALLOC_APP_TENSOR = 0,
    HM_ALLOC_DEVICE_STAGING = 1,
    HM_ALLOC_PINNED_HOST = 2
} HmAllocationClass;

typedef enum HmMemoryUsage {
    HM_MEM_USAGE_DEFAULT = 0,
    HM_MEM_USAGE_RDMA = 1u << 0,
    HM_MEM_USAGE_IPC = 1u << 1
} HmMemoryUsage;

typedef enum HmWritableRegion {
    HM_REGION_PAYLOAD = 1u << 0,
    HM_REGION_COMPANION_SCALE = 1u << 1,
    HM_REGION_MIRRORED_HBM = 1u << 2
} HmWritableRegion;

typedef struct HmAdapterDesc {
    const char* name;
    HmDType src_dtype;
    HmDType dst_dtype;
    const char* src_format;
    const char* dst_format;
    double throughput_gbps; /* Decimal gigabits per second. */
    uint8_t requires_reduction_axis_complete;
    uint8_t has_companion_scale;
    HmDType companion_scale_dtype;
    uint32_t writable_region_mask;
    size_t alignment_elements;
} HmAdapterDesc;

/* Strings and adapter arrays are borrowed until context destruction.
 * All allocation entries contain their effective directional visibility. */
typedef struct HmCapabilities {
    HmDirectionalVisibility default_visibility;
    HmDirectionalVisibility alloc_visibility[3];
    uint32_t copy_paths;
    uint32_t async_copy_paths;
    HmOrderingMode ordering;
    size_t adapter_count;
    const HmAdapterDesc* adapters;
} HmCapabilities;

typedef enum HmCopyKind {
    HM_COPY_D2D,
    HM_COPY_H2D,
    HM_COPY_D2H,
    HM_COPY_H2H
} HmCopyKind;

/* Width and pitches are byte counts. Height counts rows. */
typedef struct HmCopyRect {
    void* dst;
    const void* src;
    size_t width;
    size_t height;
    size_t dst_pitch;
    size_t src_pitch;
} HmCopyRect;

typedef struct HmTransformDesc {
    HmDType src_dtype;
    HmDType dst_dtype;
    const char* src_format;
    const char* dst_format;
    const void* src;
    void* dst;
    size_t elements;
    const float* row_scales_in;
    float* row_scales_out;
    size_t row_width;
    size_t element_offset;
} HmTransformDesc;

/* The provider owns this table for its entire loaded lifetime. All operations
 * return status codes. No exception may cross this boundary. */
typedef struct HmBackendV1 {
    uint32_t abi_version;
    size_t struct_size;
    const char* backend_name;
    HmStatus (*create_context)(int32_t device_id, HmContext* out_ctx);
    HmStatus (*destroy_context)(HmContext ctx);
    HmStatus (*query_capabilities)(HmContext ctx, int32_t device_id, HmCapabilities* out_caps);
    HmStatus (*pointer_device)(HmContext ctx, const void* ptr, int32_t* out_device_id);

    HmStatus (*device_pci_bus_id)(HmContext ctx, int32_t device_id, char* buf, size_t buf_len);
    HmStatus (*allocate)(HmContext ctx, int32_t device_id, HmAllocationClass alloc_class,
                         uint32_t usage_flags, size_t bytes, size_t alignment, void** out_ptr);
    HmStatus (*release)(HmContext ctx, HmAllocationClass alloc_class, void* ptr);

    HmStatus (*create_stream)(HmContext ctx, int32_t device_id, HmStream* out_stream);
    HmStatus (*destroy_stream)(HmContext ctx, HmStream stream);
    HmStatus (*record_event)(HmContext ctx, HmStream stream, HmEvent* out_event);
    HmStatus (*poll_event)(HmContext ctx, HmEvent event, uint8_t* out_ready);
    HmStatus (*wait_event)(HmContext ctx, HmEvent event);
    HmStatus (*stream_wait_event)(HmContext ctx, HmStream stream, HmEvent event);
    HmStatus (*destroy_event)(HmContext ctx, HmEvent event);

    HmStatus (*copy_async)(HmContext ctx, int32_t device_id, HmCopyKind kind, void* dst,
                           const void* src, size_t bytes, HmStream stream);
    HmStatus (*copy_rects_async)(HmContext ctx, int32_t device_id, const HmCopyRect* rects,
                                 size_t count, HmStream stream);
    HmStatus (*transform_async)(HmContext ctx, int32_t device_id, const HmTransformDesc* desc,
                               HmStream stream);
    HmStatus (*publish_external_write)(HmContext ctx, int32_t device_id, void* ptr,
                                      size_t bytes, HmStream stream);

    HmStatus (*export_ipc)(HmContext ctx, const void* dev_ptr, size_t bytes,
                           HmIpcHandle* out_handle, size_t* out_offset);
    HmStatus (*open_ipc)(HmContext ctx, int32_t device_id, const HmIpcHandle* handle,
                         void** out_dev_ptr);
    HmStatus (*close_ipc)(HmContext ctx, void* dev_ptr);
} HmBackendV1;

const HmBackendV1* hetmesh_backend_v1(void);

#ifdef __cplusplus
}
#endif
#endif
