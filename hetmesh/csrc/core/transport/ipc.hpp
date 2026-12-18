#pragma once

#include "wire.hpp"

#include <array>
#include <map>
#include <mutex>

namespace hetmesh {

class IpcTransport {
    using Key = std::pair<uint32_t, std::array<uint8_t, HM_IPC_HANDLE_SIZE>>;
    const HmBackendV1* api_;
    HmContext context_;
    int32_t device_;
    std::map<Key, void*> opened_;
    std::mutex mutex_;

public:
    IpcTransport(const HmBackendV1* backend, HmContext ctx, int32_t device_id);
    ~IpcTransport();
    IpcMemoryDesc export_memory(const void* dev_ptr, size_t bytes);
    void* open_remote(uint32_t peer_handle, const IpcMemoryDesc& desc);
    HmEvent copy_d2d_async(void* dst, const void* src, size_t bytes, HmStream stream);
    bool poll_event(HmEvent event);
    void wait_event(HmEvent event);
    void destroy_event(HmEvent event);
};

} // namespace hetmesh
