#include "device/backend.hpp"
#include <hetmesh/comm_group.hpp>
#include <thread>
#include "check.hpp"
#include "transport/ipc.hpp"
#include "memory/staging.hpp"
#include "memory/registration.hpp"

#include <array>
#include <cstring>

using namespace hetmesh;

struct HmContextImpl {
    std::array<std::byte, 256> memory{};
    int opens = 0;
    int closes = 0;
    int events = 0;
};
struct HmEventImpl {};
struct HmStreamImpl {};

namespace {

HmBackendV1 test_api() {
    HmBackendV1 t{};
    t.abi_version = HM_BACKEND_ABI_VERSION;
    t.struct_size = sizeof(t);
    t.backend_name = "cpu-test";
    t.create_context = [](int32_t, HmContext* out) {
        *out = new HmContextImpl;
        return HM_OK;
    };
    t.destroy_context = [](HmContext ctx) {
        delete ctx;
        return HM_OK;
    };
    t.query_capabilities = [](HmContext, int32_t, HmCapabilities*) { return HM_ERR_UNSUPPORTED; };
    t.pointer_device = [](HmContext, const void*, int32_t*) { return HM_ERR_UNSUPPORTED; };
    t.device_pci_bus_id = [](HmContext, int32_t, char*, size_t) { return HM_ERR_UNSUPPORTED; };
    t.allocate = [](HmContext, int32_t, HmAllocationClass, uint32_t, size_t, size_t, void**) {
        return HM_ERR_UNSUPPORTED;
    };
    t.release = [](HmContext, HmAllocationClass, void*) { return HM_ERR_UNSUPPORTED; };
    t.create_stream = [](HmContext, int32_t, HmStream* out) {
        *out = new HmStreamImpl;
        return HM_OK;
    };
    t.destroy_stream = [](HmContext, HmStream s) {
        delete s;
        return HM_OK;
    };
    t.record_event = [](HmContext ctx, HmStream, HmEvent* out) {
        ++ctx->events;
        *out = new HmEventImpl;
        return HM_OK;
    };
    t.poll_event = [](HmContext, HmEvent, uint8_t* ready) {
        *ready = 1;
        return HM_OK;
    };
    t.wait_event = [](HmContext, HmEvent) { return HM_OK; };
    t.stream_wait_event = [](HmContext, HmStream, HmEvent) { return HM_OK; };
    t.destroy_event = [](HmContext ctx, HmEvent e) {
        --ctx->events;
        delete e;
        return HM_OK;
    };
    t.copy_async = [](HmContext, int32_t, HmCopyKind kind, void* dst, const void* src, size_t n,
                      HmStream) {
        if (kind != HM_COPY_D2D) return HM_ERR_UNSUPPORTED;
        std::memcpy(dst, src, n);
        return HM_OK;
    };
    t.copy_rects_async = [](HmContext, int32_t, const HmCopyRect*, size_t, HmStream) {
        return HM_ERR_UNSUPPORTED;
    };
    t.transform_async = [](HmContext, int32_t, const HmTransformDesc*, HmStream) {
        return HM_ERR_UNSUPPORTED;
    };
    t.publish_external_write = [](HmContext, int32_t, void*, size_t, HmStream) { return HM_OK; };
    t.export_ipc = [](HmContext ctx, const void* ptr, size_t, HmIpcHandle* handle, size_t* offset) {
        *offset = static_cast<const std::byte*>(ptr) - ctx->memory.data();
        handle->bytes[63] = 8;
        return HM_OK;
    };
    t.open_ipc = [](HmContext ctx, int32_t, const HmIpcHandle*, void** ptr) {
        ++ctx->opens;
        *ptr = ctx->memory.data();
        return HM_OK;
    };
    t.close_ipc = [](HmContext ctx, void* ptr) {
        if (ptr != ctx->memory.data()) return HM_ERR_INVALID_ARG;
        ++ctx->closes;
        return HM_OK;
    };
    return t;
}

void lazy_device_context() {
    static unsigned contexts = 0, streams = 0;
    static std::thread::id copied;
    auto api = test_api();
    api.create_context = [](int32_t, HmContext* out) {
        ++contexts;
        *out = new HmContextImpl;
        return HM_OK;
    };
    api.query_capabilities = [](HmContext, int32_t, HmCapabilities* caps) {
        caps->alloc_visibility[HM_ALLOC_DEVICE_STAGING] = {HM_VIS_TENSOR, HM_VIS_TENSOR};
        return HM_OK;
    };
    api.device_pci_bus_id = [](HmContext, int32_t, char* out, size_t size) {
        const char bdf[] = "0000:01:00.0";
        CHECK(size >= sizeof(bdf));
        std::memcpy(out, bdf, sizeof(bdf));
        return HM_OK;
    };
    api.create_stream = [](HmContext, int32_t, HmStream* stream) {
        ++streams;
        *stream = new HmStreamImpl;
        return HM_OK;
    };
    api.copy_async = [](HmContext, int32_t, HmCopyKind, void* dst, const void* src, size_t bytes,
                        HmStream) {
        copied = std::this_thread::get_id();
        std::memcpy(dst, src, bytes);
        return HM_OK;
    };
    RuntimeContext first, second;
    RuntimeOptions options;
    options.hca = "absent-device";
    auto ep = first.add_device(BackendLibrary(&api), {}, options);
    CHECK(second.add_device(BackendLibrary(&api), {}, options) == ep);
    CHECK(!contexts && !ep->activated() && !ep->has_staging() && !streams);
    CHECK(ep->local_descriptor().pci_bdf == "0000:01:00.0");
    CHECK(ep->local_descriptor().backend_name == "cpu-test");
    CHECK(contexts == 1 && streams == 2 && !ep->peer_connection_count() && !ep->has_staging());
    EXPECT_ERROR(std::logic_error, ep->send_pool());
    auto group = ep->create_group({ep->connect_peer({"local", 1, 1})});
    Bytes src(128 << 10, 17), dst(src.size());
    RuntimeProgram program;
    auto& op = program.program.staged_hops.emplace_back();
    op.hop_kind = HopKind::LOCAL_RELAY;
    op.total_bytes = op.chunk_bytes = src.size();
    op.chunk_count = 1;
    program.bindings[0].src = {src.data(), src.size()};
    program.bindings[0].dst = {dst.data(), dst.size()};
    group->prepare(program);
    CHECK(streams == 2 && !ep->has_staging());
    group->execute(1);
    CHECK(streams == 2 && dst == src && copied != std::this_thread::get_id());
    group->execute(2);
    CHECK(streams == 2 && !ep->has_staging());
    group->close();

    auto broken = ep->create_group({ep->connect_peer({"another", 1, 1})});
    api.copy_async = [](HmContext, int32_t, HmCopyKind, void*, const void*, size_t, HmStream) {
        return HM_ERR_DEVICE;
    };
    broken->prepare(program);
    EXPECT_ERROR(DeviceFailure, broken->execute(1));
    EXPECT_ERROR(std::runtime_error, broken->prepare(program));
}

void validate_abi() {
    auto table = test_api();
    BackendLibrary library(&table);
    CHECK(library.get() == &table);
    EXPECT_ERROR(std::runtime_error, BackendLibrary("missing-plugin.so"));
    EXPECT_ERROR(std::runtime_error, BackendLibrary(static_cast<const HmBackendV1*>(nullptr)));
    auto invalid = table;
    invalid.abi_version++;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.struct_size--;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.backend_name = nullptr;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.copy_rects_async = nullptr;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.create_stream = nullptr;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.device_pci_bus_id = nullptr;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
    invalid = table;
    invalid.close_ipc = nullptr;
    EXPECT_ERROR(std::runtime_error, BackendLibrary(&invalid));
}

void lifetime() {
    MrCache cache;
    int released = 0;
    auto owner = std::shared_ptr<void>(new int(1), [&](void* p) {
        delete static_cast<int*>(p);
        ++released;
    });
    AllocationKey key{4096, 1024, 0, 7, 3};
    cache.register_allocation(key, 11, 23, owner);
    owner.reset();
    auto slice = cache.lookup_record(4321, 256, 0, 7, 3);
    CHECK(slice && slice->key.base_addr == 4096 && slice->lkey == 11 && slice->rkey == 23);
    cache.evict_allocation(key);
    CHECK(!cache.lookup_record(4096, 1, 0, 7, 3) && !released);
    slice.reset();
    CHECK(released == 1);
    auto other = std::make_shared<int>(2);
    cache.register_allocation(key, 1, 2, other);
    CHECK(other.use_count() == 2);
    CHECK(cache.evict_domain(7) == 1 && other.use_count() == 1);
    bool freed = false;
    auto* slab = new std::byte[512];
    {
        SharedStagingPool pool(0, PoolClass::SEND, 4, 128, 2, slab, [&](std::byte* p) {
            delete[] p;
            freed = true;
        });
        CHECK(pool.total_bytes() == 512 && pool.base_data() == slab);
        auto a = pool.lease_slot(1);
        auto b = pool.lease_slot(2);
        CHECK(pool.slot_data(1, a) == slab && pool.slot_data(2, b) == slab + 128);
        EXPECT_ERROR(std::logic_error, pool.slot_data(1, b));
    }
    CHECK(freed);
}

void ipc_offsets() {
    auto table = test_api();
    auto ctx = BackendLibrary(&table).create_context(0);
    HmStream stream{};
    CHECK(table.create_stream(ctx.get(), 0, &stream) == HM_OK);
    {
        IpcTransport ipc(&table, ctx.get(), 0);
        auto* base = ctx->memory.data();
        auto desc = ipc.export_memory(base + 5, 16);
        CHECK(desc.offset == 5 && desc.bytes == 16);
        CHECK(ipc.open_remote(1, desc) == base + 5);
        desc.offset = 9;
        CHECK(ipc.open_remote(1, desc) == base + 9 && ctx->opens == 1);
        CHECK(ipc.open_remote(2, desc) == base + 9 && ctx->opens == 2);
        desc.handle.bytes[63]++;
        CHECK(ipc.open_remote(2, desc) == base + 9 && ctx->opens == 3);
        base[9] = std::byte{42};
        auto e = ipc.copy_d2d_async(base + 32, base + 9, 16, stream);
        CHECK(ipc.poll_event(e) && base[32] == std::byte{42});
        ipc.wait_event(e);
        ipc.destroy_event(e);
        CHECK(!ctx->events);
        desc.offset = UINT64_MAX;
        EXPECT_ERROR(std::invalid_argument, ipc.open_remote(1, desc));
    }
    CHECK(ctx->closes == 3);
    CHECK(table.destroy_stream(ctx.get(), stream) == HM_OK);
}

} // namespace

int main() {
    validate_abi();
    lazy_device_context();
    lifetime();
    ipc_offsets();
}
