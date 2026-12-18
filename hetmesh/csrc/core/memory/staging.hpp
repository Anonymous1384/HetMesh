#pragma once

#include <hetmesh/config.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace hetmesh {

enum class PoolClass { SEND, RECEIVE };

// A single contiguous arena per pool. Slot addresses remain stable across leases.
class SharedStagingPool {
    const int32_t device_;
    const PoolClass class_;
    const size_t slot_bytes_;
    const uint32_t peer_limit_;
    std::shared_ptr<std::byte> storage_;
    std::vector<std::optional<uint64_t>> owners_;
    std::vector<uint64_t> waiting_;
    mutable std::mutex mutex_;

public:
    SharedStagingPool(int32_t device_id, PoolClass pool_class, uint32_t total_slots,
                      size_t slot_bytes, uint32_t max_slots_per_peer);
    SharedStagingPool(int32_t device_id, PoolClass pool_class, uint32_t total_slots,
                      size_t slot_bytes, uint32_t max_slots_per_peer, std::byte* external_base,
                      std::function<void(std::byte*)> deleter);
    std::byte* base_data() const { return storage_.get(); }
    size_t total_bytes() const { return owners_.size() * slot_bytes_; }
    int32_t device_id() const { return device_; }
    PoolClass pool_class() const { return class_; }
    uint32_t total_slots() const { return owners_.size(); }
    size_t slot_bytes() const { return slot_bytes_; }
    uint32_t max_slots_per_peer() const { return peer_limit_; }
    size_t leased_slots() const;
    std::optional<uint16_t> try_lease_slot(uint32_t peer_id, uint16_t channel = 0);
    void cancel_wait(uint32_t peer_id, uint16_t channel);
    uint16_t lease_slot(uint32_t peer_id, uint16_t channel = 0);
    std::byte* slot_data(uint32_t peer_id, uint16_t slot_id, uint16_t channel = 0);
    void release_slot(uint32_t peer_id, uint16_t slot_id, uint16_t channel = 0);

private:
    void initialize(uint32_t total_slots);
    void check_owner(uint32_t peer_id, uint16_t slot_id, uint16_t channel = 0) const;
};

struct StagingPools {
    explicit StagingPools(const EndpointConfig& config);
    StagingPools(const EndpointConfig& config, std::shared_ptr<std::byte> tx,
                 std::shared_ptr<std::byte> rx)
        : send(config.device_id, PoolClass::SEND, config.send_pool_slots, config.staging_slot_bytes,
               config.max_slots_per_peer, tx.get(), [tx](std::byte*) {}),
          receive(config.device_id, PoolClass::RECEIVE, config.recv_pool_slots,
                  config.staging_slot_bytes, config.max_slots_per_peer, rx.get(),
                  [rx](std::byte*) {}) {}
    SharedStagingPool send;
    SharedStagingPool receive;
};

} // namespace hetmesh
