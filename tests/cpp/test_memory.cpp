#include "check.hpp"
#include "memory/registration.hpp"

#include <limits>
#include <type_traits>

using namespace hetmesh;

static_assert(HM_BACKEND_ABI_VERSION == 1);
static_assert(sizeof(HmIpcHandle) == 64);
static_assert(std::is_standard_layout<HmBackendV1>::value);
static_assert(offsetof(HmBackendV1, abi_version) == 0);
static_assert(offsetof(HmBackendV1, struct_size) < offsetof(HmBackendV1, backend_name));
static_assert(HM_ALLOC_APP_TENSOR == 0 && HM_ALLOC_DEVICE_STAGING == 1 && HM_ALLOC_PINNED_HOST == 2);
static_assert(HM_PATH_D2D == 1 && HM_PATH_HOST_COPY == 128);

int main() {
    MrCache cache;
    const AllocationKey key{4096, 256, 2, 10, 3};
    cache.register_allocation(key);
    CHECK(cache.lookup(4096, 256, 2, 10, 3)->base_addr == 4096);
    CHECK(cache.lookup(4351, 1, 2, 10, 3)->byte_size == 256);
    CHECK(!cache.lookup(4095, 2, 2, 10, 3));
    CHECK(!cache.lookup(4351, 2, 2, 10, 3));
    CHECK(!cache.lookup(4100, 4, 1, 10, 3));
    CHECK(!cache.lookup(4100, 4, 2, 11, 3));
    CHECK(!cache.lookup(4100, 4, 2, 10, 1));
    EXPECT_ERROR(std::invalid_argument, cache.lookup(UINTPTR_MAX - 3, 8, 2, 10, 3));
    EXPECT_ERROR(std::invalid_argument, cache.register_allocation({4090, 20, 2, 10, 3}));
    EXPECT_ERROR(std::invalid_argument, cache.evict_allocation({4096, 128, 2, 10, 3}));
    cache.register_allocation({4096, 256, 2, 11, 3});
    cache.register_allocation({4352, 128, 2, 10, 3});
    cache.evict_allocation(key);
    CHECK(!cache.lookup(4096, 4, 2, 10, 3));
    cache.register_allocation({4096, 32, 2, 10, 3});
    CHECK(!cache.lookup(4150, 4, 2, 10, 3));
    CHECK(cache.evict_domain(10) == 2);
    CHECK(cache.lookup(4096, 4, 2, 11, 3).has_value());

    HmCapabilities caps{};
    caps.default_visibility = {HM_VIS_TENSOR, HM_VIS_TENSOR};
    caps.alloc_visibility[HM_ALLOC_APP_TENSOR] = {HM_VIS_TENSOR, HM_VIS_HOST_ONLY};
    caps.alloc_visibility[HM_ALLOC_DEVICE_STAGING] = {HM_VIS_GPU_STAGING, HM_VIS_GPU_STAGING};
    caps.copy_paths = HM_PATH_D2D | HM_PATH_H2D | HM_PATH_D2H;
    TransferEstimate costs{true, true, false, 2, 1, 2};
    auto choose = [&](Direction direction) {
        return select_transfer_path(caps, HM_ALLOC_APP_TENSOR, direction, costs);
    };
    CHECK(choose(Direction::SEND) == TransferPath::GPU_STAGING);
    costs.mr_cache_hit = true;
    CHECK(choose(Direction::SEND) == TransferPath::DIRECT);
    CHECK(choose(Direction::RECEIVE) == TransferPath::PINNED_HOST);
    costs.contiguous_direct_legal = false;
    CHECK(choose(Direction::SEND) == TransferPath::GPU_STAGING);
    costs.contiguous_direct_legal = true;
    costs.format_and_dtype_match = false;
    CHECK(choose(Direction::SEND) == TransferPath::GPU_STAGING);
    caps.copy_paths = HM_PATH_D2H;
    EXPECT_ERROR(std::invalid_argument, choose(Direction::RECEIVE));
    CHECK(choose(Direction::SEND) == TransferPath::PINNED_HOST);
    costs.registration_miss_s = std::numeric_limits<double>::infinity();
    EXPECT_ERROR(std::invalid_argument, choose(Direction::SEND));
}
