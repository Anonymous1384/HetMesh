#include "registration.hpp"

#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>

namespace hetmesh {
namespace {

void validate_range(uintptr_t base, size_t bytes) {
    if (!base || !bytes || bytes > std::numeric_limits<uintptr_t>::max() - base) {
        throw std::invalid_argument("invalid allocation range");
    }
}

bool same_space(const AllocationKey& a, const AllocationKey& b) {
    return a.device_id == b.device_id && a.domain_id == b.domain_id &&
           a.access_flags == b.access_flags;
}

bool same_owner(const MrRecord& record, const std::shared_ptr<void>& token, uint64_t generation) {
    return record.key.owner_generation == generation && !record.owner_token.owner_before(token) &&
           !token.owner_before(record.owner_token);
}
} // namespace

void MrCache::register_allocation(AllocationKey key) {
    register_allocation(key, 0, 0);
}

void MrCache::register_allocation(AllocationKey key, uint32_t lkey, uint32_t rkey,
                                  std::shared_ptr<void> owner, const std::shared_ptr<void>& token) {
    std::vector<MrRecord> retired;
    validate_range(key.base_addr, key.byte_size);
    std::lock_guard<std::mutex> lock(mutex_);
    Index index{key.device_id, key.domain_id, key.access_flags, key.base_addr};
    auto next = entries_.lower_bound(index);
    auto overlaps = [&](const AllocationKey& other) {
        return same_space(key, other) && key.base_addr < other.base_addr + other.byte_size &&
               other.base_addr < key.base_addr + key.byte_size;
    };
    if (next != entries_.begin() && overlaps(std::prev(next)->second.key)) --next;
    auto last = next;
    while (last != entries_.end() && overlaps(last->second.key)) {
        auto& r = last->second;
        if (same_owner(r, token, key.owner_generation) ||
            (key.owner_generation && key.owner_generation < r.key.owner_generation))
            throw std::invalid_argument("overlapping or stale allocation registration");
        ++last;
    }
    while (next != last) {
        retired.push_back(std::move(next->second));
        next = entries_.erase(next);
    }
    entries_.emplace_hint(next, index, MrRecord{key, lkey, rkey, std::move(owner), token});
}

std::optional<AllocationKey> MrCache::lookup(uintptr_t ptr, size_t len, int32_t device_id,
                                             uint32_t domain_id, uint32_t access_flags) const {
    auto record = lookup_record(ptr, len, device_id, domain_id, access_flags);
    if (!record) return std::nullopt;
    return record->key;
}

std::optional<MrRecord> MrCache::lookup_record(uintptr_t ptr, size_t len, int32_t device_id,
                                               uint32_t domain_id, uint32_t access_flags,
                                               const std::shared_ptr<void>& token,
                                               uint64_t generation) const {
    validate_range(ptr, len);
    std::lock_guard<std::mutex> lock(mutex_);
    auto next = entries_.upper_bound({device_id, domain_id, access_flags, ptr});
    if (next == entries_.begin()) return std::nullopt;
    const auto& record = std::prev(next)->second;
    const auto& key = record.key;
    if (!same_owner(record, token, generation) ||
        !same_space(key, {ptr, len, device_id, domain_id, access_flags}) ||
        ptr + len > key.base_addr + key.byte_size)
        return std::nullopt;
    return record;
}

void MrCache::evict_allocation(AllocationKey key) {
    // Run external deleters outside the cache lock.
    std::shared_ptr<void> retired;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find({key.device_id, key.domain_id, key.access_flags, key.base_addr});
    if (it == entries_.end() || it->second.key.byte_size != key.byte_size ||
        it->second.key.owner_generation != key.owner_generation) {
        throw std::invalid_argument("unknown allocation identity");
    }
    retired = std::move(it->second.owner);
    entries_.erase(it);
}

size_t MrCache::evict_domain(uint32_t domain_id) {
    std::vector<std::shared_ptr<void>> retired;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto before = entries_.size();
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.key.domain_id == domain_id) {
            retired.push_back(std::move(it->second.owner));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    return before - entries_.size();
}

TransferPath select_transfer_path(const HmCapabilities& caps, HmAllocationClass allocation,
                                  Direction direction, TransferEstimate t) {
    if (allocation < HM_ALLOC_APP_TENSOR || allocation > HM_ALLOC_PINNED_HOST ||
        (direction != Direction::SEND && direction != Direction::RECEIVE)) {
        throw std::invalid_argument("invalid allocation or direction");
    }
    for (double cost : {t.registration_miss_s, t.direct_pipeline_s, t.staged_pipeline_s}) {
        if (!std::isfinite(cost) || cost < 0) throw std::invalid_argument("invalid time estimate");
    }
    const bool send = direction == Direction::SEND;
    const auto visibility = [&](HmAllocationClass cls) {
        auto v = caps.alloc_visibility[cls];
        return send ? v.send : v.receive;
    };
    const auto mode = visibility(allocation);
    const bool direct =
        mode == HM_VIS_TENSOR && t.format_and_dtype_match && t.contiguous_direct_legal;
    const double direct_s = t.direct_pipeline_s + (t.mr_cache_hit ? 0 : t.registration_miss_s);
    const bool gpu = mode != HM_VIS_HOST_ONLY &&
                     visibility(HM_ALLOC_DEVICE_STAGING) != HM_VIS_HOST_ONLY &&
                     (caps.copy_paths & HM_PATH_D2D);
    const bool host = allocation == HM_ALLOC_PINNED_HOST ||
                      (caps.copy_paths & (HM_PATH_HOST_COPY | (send ? HM_PATH_D2H : HM_PATH_H2D)));
    if (direct && ((!gpu && !host) || direct_s <= t.staged_pipeline_s)) return TransferPath::DIRECT;
    if (gpu) return TransferPath::GPU_STAGING;
    if (host) return TransferPath::PINNED_HOST;
    throw std::invalid_argument("no legal transfer path");
}

} // namespace hetmesh
