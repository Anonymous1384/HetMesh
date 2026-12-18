#pragma once

#include <hetmesh/program.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>

namespace hetmesh {

struct AllocationKey {
    uintptr_t base_addr;
    size_t byte_size;
    int32_t device_id;
    uint32_t domain_id;
    uint32_t access_flags;
    uint64_t owner_generation = 0;
};

struct MrRecord {
    AllocationKey key;
    uint32_t lkey = 0;
    uint32_t rkey = 0;
    std::shared_ptr<void> owner;
    std::weak_ptr<void> owner_token{};
};

// Registration identity includes the entire allocation, even for a slice hit.
class MrCache {
    using Index = std::tuple<int32_t, uint32_t, uint32_t, uintptr_t>;
    std::map<Index, MrRecord> entries_;
    mutable std::mutex mutex_;

public:
    void register_allocation(AllocationKey key);
    void register_allocation(AllocationKey key, uint32_t lkey, uint32_t rkey,
                             std::shared_ptr<void> owner = {},
                             const std::shared_ptr<void>& owner_token = {});
    std::optional<MrRecord> lookup_record(uintptr_t ptr, size_t len, int32_t device_id,
                                          uint32_t domain_id, uint32_t access_flags,
                                          const std::shared_ptr<void>& owner_token = {},
                                          uint64_t owner_generation = 0) const;
    std::optional<AllocationKey> lookup(uintptr_t ptr, size_t len, int32_t device_id,
                                        uint32_t domain_id, uint32_t access_flags) const;
    void evict_allocation(AllocationKey key);
    size_t evict_domain(uint32_t domain_id);
};

enum class TransferPath { DIRECT, GPU_STAGING, PINNED_HOST };

struct TransferEstimate {
    bool format_and_dtype_match;
    bool contiguous_direct_legal;
    bool mr_cache_hit;
    double registration_miss_s;
    double direct_pipeline_s;
    double staged_pipeline_s;
};

TransferPath select_transfer_path(const HmCapabilities& caps, HmAllocationClass alloc_class,
                                  Direction direction, TransferEstimate estimate);

} // namespace hetmesh
