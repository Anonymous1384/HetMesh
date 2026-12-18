#include "ipc.hpp"
#include "device/backend.hpp"

#include <cstring>
#include <stdexcept>

namespace hetmesh {

IpcTransport::IpcTransport(const HmBackendV1* backend, HmContext ctx, int32_t device_id)
    : api_(backend), context_(ctx), device_(device_id) {
    if (!backend || !ctx || device_id < 0) throw std::invalid_argument("invalid IPC context");
}

IpcTransport::~IpcTransport() {
    for (const auto& entry : opened_) {
        if (api_->close_ipc(context_, entry.second) != HM_OK) std::terminate();
    }
}

IpcMemoryDesc IpcTransport::export_memory(const void* dev_ptr, size_t bytes) {
    if (!dev_ptr || !bytes) throw std::invalid_argument("invalid IPC export range");
    IpcMemoryDesc result{};
    size_t offset = 0;
    check_backend(api_->export_ipc(context_, dev_ptr, bytes, &result.handle, &offset),
                  "export_ipc");
    result.offset = offset;
    result.bytes = bytes;
    return result;
}

void* IpcTransport::open_remote(uint32_t peer_handle, const IpcMemoryDesc& desc) {
    if (!desc.bytes || desc.offset > UINTPTR_MAX - desc.bytes) {
        throw std::invalid_argument("invalid IPC range");
    }
    Key key{};
    key.first = peer_handle;
    std::memcpy(key.second.data(), desc.handle.bytes, key.second.size());
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = opened_.find(key);
    if (it == opened_.end()) {
        void* base = nullptr;
        check_backend(api_->open_ipc(context_, device_, &desc.handle, &base), "open_ipc");
        if (!base) throw std::runtime_error("null IPC mapping");
        it = opened_.emplace(key, base).first;
    }
    if (reinterpret_cast<uintptr_t>(it->second) > UINTPTR_MAX - desc.offset - desc.bytes) {
        throw std::invalid_argument("IPC address overflow");
    }
    return static_cast<std::byte*>(it->second) + desc.offset;
}

HmEvent IpcTransport::copy_d2d_async(void* dst, const void* src, size_t bytes, HmStream stream) {
    check_backend(api_->copy_async(context_, device_, HM_COPY_D2D, dst, src, bytes, stream),
                  "IPC copy");
    check_backend(api_->publish_external_write(context_, device_, dst, bytes, stream),
                  "publish IPC copy");
    HmEvent event = nullptr;
    check_backend(api_->record_event(context_, stream, &event), "record_event");
    return event;
}

bool IpcTransport::poll_event(HmEvent event) {
    uint8_t ready = 0;
    check_backend(api_->poll_event(context_, event, &ready), "poll_event");
    return ready != 0;
}

void IpcTransport::wait_event(HmEvent event) {
    check_backend(api_->wait_event(context_, event), "wait_event");
}

void IpcTransport::destroy_event(HmEvent event) {
    check_backend(api_->destroy_event(context_, event), "destroy_event");
}

} // namespace hetmesh
