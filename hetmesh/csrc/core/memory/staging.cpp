#include "staging.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace hetmesh {

SharedStagingPool::SharedStagingPool(int32_t device_id, PoolClass pool_class, uint32_t total_slots,
                                     size_t slot_bytes, uint32_t max_slots_per_peer)
    : device_(device_id), class_(pool_class), slot_bytes_(slot_bytes),
      peer_limit_(max_slots_per_peer) {
    initialize(total_slots);
    storage_.reset(new std::byte[total_bytes()], std::default_delete<std::byte[]>());
}

SharedStagingPool::SharedStagingPool(int32_t device_id, PoolClass pool_class, uint32_t total_slots,
                                     size_t slot_bytes, uint32_t max_slots_per_peer,
                                     std::byte* external_base,
                                     std::function<void(std::byte*)> deleter)
    : device_(device_id), class_(pool_class), slot_bytes_(slot_bytes),
      peer_limit_(max_slots_per_peer) {
    if (!external_base || !deleter) throw std::invalid_argument("invalid external arena");
    storage_.reset(external_base, std::move(deleter));
    initialize(total_slots);
}

void SharedStagingPool::initialize(uint32_t total_slots) {
    if ((class_ != PoolClass::SEND && class_ != PoolClass::RECEIVE) || device_ < 0 ||
        !total_slots || total_slots > 128 || !peer_limit_ || !slot_bytes_ ||
        slot_bytes_ > std::numeric_limits<size_t>::max() / total_slots) {
        throw std::invalid_argument("invalid staging pool geometry");
    }
    owners_.resize(total_slots);
    waiting_.reserve(total_slots * 64);
}

size_t SharedStagingPool::leased_slots() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return owners_.size() - std::count(owners_.begin(), owners_.end(), std::nullopt);
}

static uint64_t owner(uint32_t peer, uint16_t channel) {
    if (channel >= 64) throw std::invalid_argument("invalid staging channel");
    return (uint64_t(peer) << 6) | channel;
}

std::optional<uint16_t> SharedStagingPool::try_lease_slot(uint32_t peer, uint16_t channel) {
    auto key = owner(peer, channel);
    std::lock_guard<std::mutex> lock(mutex_);
    unsigned used = 0;
    auto free = owners_.end();
    for (auto it = owners_.begin(); it != owners_.end(); ++it) {
        if (*it)
            used += (**it >> 6) == peer;
        else if (free == owners_.end())
            free = it;
    }
    auto first =
        std::find_if(waiting_.begin(), waiting_.end(), [&](auto k) { return (k >> 6) == peer; });
    // Reserve the next available slot for the oldest blocked channel on this peer.
    if (used >= peer_limit_ || free == owners_.end() ||
        (first != waiting_.end() && *first != key)) {
        if (used && std::find(first, waiting_.end(), key) == waiting_.end())
            waiting_.push_back(key);
        return std::nullopt;
    }
    if (first != waiting_.end()) waiting_.erase(first);
    *free = key;
    return static_cast<uint16_t>(free - owners_.begin());
}

void SharedStagingPool::cancel_wait(uint32_t peer, uint16_t channel) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::find(waiting_.begin(), waiting_.end(), owner(peer, channel));
    if (it != waiting_.end()) waiting_.erase(it);
}

uint16_t SharedStagingPool::lease_slot(uint32_t peer, uint16_t channel) {
    auto slot = try_lease_slot(peer, channel);
    if (!slot) {
        cancel_wait(peer, channel);
        throw std::logic_error("staging capacity exhausted");
    }
    return *slot;
}

void SharedStagingPool::check_owner(uint32_t peer, uint16_t slot, uint16_t channel) const {
    if (slot >= owners_.size()) throw std::invalid_argument("invalid staging slot");
    if (owners_[slot] != owner(peer, channel))
        throw std::logic_error("staging slot ownership mismatch");
}

std::byte* SharedStagingPool::slot_data(uint32_t peer, uint16_t slot, uint16_t channel) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_owner(peer, slot, channel);
    return storage_.get() + slot * slot_bytes_;
}

void SharedStagingPool::release_slot(uint32_t peer, uint16_t slot, uint16_t channel) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_owner(peer, slot, channel);
    owners_[slot].reset();
}

StagingPools::StagingPools(const EndpointConfig& c)
    : send(c.device_id, PoolClass::SEND, c.send_pool_slots, c.staging_slot_bytes,
           c.max_slots_per_peer),
      receive(c.device_id, PoolClass::RECEIVE, c.recv_pool_slots, c.staging_slot_bytes,
              c.max_slots_per_peer) {}

} // namespace hetmesh
