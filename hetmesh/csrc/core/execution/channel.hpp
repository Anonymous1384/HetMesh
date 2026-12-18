#pragma once

#include <hetmesh/endpoint.hpp>
#include "transport/wire.hpp"

#include <array>
#include <atomic>
#include <bitset>

namespace hetmesh {

enum class ChannelState { ACTIVE, CLOSING, DRAINING, FENCING, RETIRED, QUARANTINED };

class Channel {
    std::mutex slots_mutex_;
    std::bitset<64> fixed_, dynamic_;
    std::atomic<ChannelState> state_{ChannelState::ACTIVE};
    std::atomic<uint64_t> lanes_{0};
    uint64_t received_ = 0, completed_ = 0;
    bool handshake_ = false;
    void transition(ChannelState from, ChannelState to);

public:
    const ChannelRoute route;
    const uint64_t group_uid;
    explicit Channel(ChannelRoute route, uint64_t uid = 0);
    ChannelState state() const { return state_.load(); }
    uint64_t used_lanes() const { return lanes_; }
    void use_lane(uint16_t lane);
    void reserve_fixed(uint16_t slot);
    void clear_fixed() {
        std::lock_guard<std::mutex> lock(slots_mutex_);
        fixed_.reset();
    }
    // Sequential stages share a prefix of reserved slots.
    void bind_prepared(uint16_t slot, uint16_t lane) {
        use_lane(lane);
        std::lock_guard<std::mutex> lock(slots_mutex_);
        if (dynamic_.test(slot)) throw std::logic_error("wire slot in use by P2P");
        fixed_.set(slot);
    }
    uint16_t claim();
    void release(uint16_t slot);

    void retire_unused();
    void begin_close();
    void drain();
    void begin_fencing();
    ChannelClose close_message() const;
    void observe_close(ChannelClose message);
    void observe_fence(uint16_t lane, bool received);
    bool retire();
    void quarantine() noexcept { state_ = ChannelState::QUARANTINED; }
};

struct PendingWrite {
    uint64_t local_epoch;
    PeerHandle peer;
    uint16_t local_channel_id;
    uint16_t lane;
    uint16_t op_seq;
    uint16_t slot_id;
    uint16_t chunk_idx;
    uint16_t kind;
};

// One table per physical peer. Posting and polling share the peer lock.
class PendingWriteTable {
    struct Entry {
        PendingWrite write{};
        uint32_t generation = 0;
        bool active = false;
    };
    std::vector<Entry> entries_;
    std::vector<uint32_t> free_;

public:
    explicit PendingWriteTable(uint32_t capacity);
    size_t available() const { return free_.size(); }
    uint64_t claim(PendingWrite write);
    PendingWrite take(uint64_t cookie);
};

struct Signal {
    uint16_t lane;
    uint32_t tag;
    bool received;
    uint64_t epoch;
};

// The receive CQ identifies the physical peer. A retired ID may be reused
// only after the peer has fenced every lane that could carry an old tag.
class ChannelMux {
    struct Inbox {
        std::shared_ptr<Channel> channel;
        std::vector<Signal> tx_signals, rx_signals;
        uint64_t p2p_tx = 0, p2p_rx = 0;
        uint64_t rx_fences = 0, tx_fences = 0;
    };
    PeerHandle peer_;
    std::array<Inbox, 64> slots_;
    Inbox& lookup(uint16_t id, uint64_t epoch);
    void deliver(Inbox& box, Signal signal);

public:
    PendingWriteTable pending;
    ChannelMux(PeerHandle peer, uint32_t capacity) : peer_(peer), pending(capacity) {}
    void attach(const std::shared_ptr<Channel>& channel, size_t capacity);
    uint64_t track(const ChannelRoute& route, uint16_t lane, uint32_t wire_tag);
    void tx(uint64_t cookie, uint16_t lane);
    void rx(uint32_t immediate, uint16_t lane);
    void collect(const ChannelRoute& route, std::vector<Signal>& result);
    bool take_p2p(const ChannelRoute&, uint16_t slot, bool tx);
    void collect_fences(Channel& channel);
};

} // namespace hetmesh
