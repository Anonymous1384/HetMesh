#include "device/backend.hpp"

#include <dlfcn.h>
#include <stdexcept>

namespace hetmesh {
namespace {

void validate(const HmBackendV1* api) {
    if (!api || api->abi_version != HM_BACKEND_ABI_VERSION ||
        api->struct_size < sizeof(HmBackendV1)) {
        throw std::runtime_error("incompatible backend ABI or truncated table");
    }
    if (!api->backend_name || !*api->backend_name || !api->create_context ||
        !api->destroy_context || !api->query_capabilities || !api->pointer_device ||
        !api->device_pci_bus_id || !api->allocate || !api->release || !api->create_stream ||
        !api->destroy_stream || !api->record_event || !api->poll_event || !api->wait_event ||
        !api->stream_wait_event || !api->destroy_event || !api->copy_async ||
        !api->copy_rects_async || !api->transform_async || !api->publish_external_write ||
        !api->export_ipc || !api->open_ipc || !api->close_ipc) {
        throw std::runtime_error("incomplete backend v1 operation table");
    }
}

} // namespace

void check_backend(HmStatus status, const char* operation) {
    if (status == HM_ERR_DEVICE) throw DeviceFailure(std::string(operation) + " failed on device");
    if (status != HM_OK) {
        throw std::runtime_error(std::string(operation) + " failed with backend status " +
                                 std::to_string(status));
    }
}

BackendLibrary::BackendLibrary(const HmBackendV1* borrowed) : api_(borrowed) {
    validate(api_);
}

BackendLibrary::BackendLibrary(const std::string& path) {
    if (path.empty()) throw std::runtime_error("empty backend library path");
    void* module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!module) throw std::runtime_error(dlerror());
    library_.reset(module, [](void* handle) { dlclose(handle); });
    dlerror();
    auto entry =
        reinterpret_cast<decltype(&hetmesh_backend_v1)>(dlsym(module, "hetmesh_backend_v1"));
    if (const auto* error = dlerror()) throw std::runtime_error(error);
    if (!entry) throw std::runtime_error("missing backend v1 entry point");
    api_ = entry();
    validate(api_);
}

std::shared_ptr<HmContextImpl> BackendLibrary::create_context(int32_t device_id) const {
    HmContext ctx = nullptr;
    check_backend(api_->create_context(device_id, &ctx), "create_context");
    if (!ctx) throw std::runtime_error("backend returned a null context");
    return {ctx, [owner = *this](HmContext ptr) {
                if (owner->destroy_context(ptr) != HM_OK) std::terminate();
            }};
}

} // namespace hetmesh
