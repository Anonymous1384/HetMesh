#include "channel.hpp"

namespace hetmesh {
namespace {
uint64_t lane_bit(uint16_t lane) {
    if (lane >= 64) throw std::invalid_argument("lane outside retirement mask");
    return uint64_t{1} << lane;
}
} // namespace

Channel::Channel(ChannelRoute r, uint64_t uid) : route(r), group_uid(uid) {
    if (r.local_id >= 64 || r.remote_id >= 64 || !r.local_epoch || !r.remote_epoch)
        throw std::invalid_argument("invalid channel route");
}

void Channel::use_lane(uint16_t lane) {
    if (state() != ChannelState::ACTIVE) throw std::logic_error("channel closing");
    lanes_ |= lane_bit(lane);
}

void Channel::reserve_fixed(uint16_t slot) {
    std::lock_guard<std::mutex> lock(slots_mutex_);
    if (state() != ChannelState::ACTIVE || slot >= 64 || fixed_[slot] || dynamic_[slot])
        throw std::logic_error("unavailable wire operation slot");
    fixed_.set(slot);
}

uint16_t Channel::claim() {
    std::lock_guard<std::mutex> lock(slots_mutex_);
    if (state() != ChannelState::ACTIVE) throw std::logic_error("channel closing");
    for (uint16_t i = 0; i < 64; ++i) {
        if (fixed_[i] || dynamic_[i]) continue;
        dynamic_.set(i);
        return i;
    }
    throw std::logic_error("wire operation slots exhausted");
}

void Channel::release(uint16_t slot) {
    std::lock_guard<std::mutex> lock(slots_mutex_);
    if (slot >= 64 || !dynamic_[slot]) throw std::logic_error("unowned dynamic slot");
    dynamic_.reset(slot);
}

void Channel::transition(ChannelState from, ChannelState to) {
    if (!state_.compare_exchange_strong(from, to))
        throw std::logic_error("invalid channel transition");
}

void Channel::retire_unused() {
    std::lock_guard<std::mutex> lock(slots_mutex_);
    if (lanes_ || dynamic_.any()) throw std::logic_error("channel requires fencing");
    transition(ChannelState::ACTIVE, ChannelState::RETIRED);
}

void Channel::begin_close() {
    transition(ChannelState::ACTIVE, ChannelState::CLOSING);
}
void Channel::drain() {
    transition(ChannelState::CLOSING, ChannelState::DRAINING);
}

void Channel::begin_fencing() {
    std::lock_guard<std::mutex> lock(slots_mutex_);
    if (dynamic_.any()) throw std::logic_error("undrained operation slots");
    transition(ChannelState::DRAINING, ChannelState::FENCING);
}

ChannelClose Channel::close_message() const {
    return {route.local_epoch, route.remote_epoch, lanes_};
}

void Channel::observe_close(ChannelClose m) {
    if (state() != ChannelState::FENCING || handshake_ || m.local_epoch != route.remote_epoch ||
        m.remote_epoch != route.local_epoch || m.lane_mask != lanes_)
        throw std::logic_error("stale or incompatible channel close");
    handshake_ = true;
}

void Channel::observe_fence(uint16_t lane, bool received) {
    auto bit = lane_bit(lane);
    auto& mask = received ? received_ : completed_;
    if (state() != ChannelState::FENCING || !(lanes_ & bit) || (mask & bit))
        throw std::logic_error("unexpected lane fence");
    mask |= bit;
}

bool Channel::retire() {
    if (!handshake_ || received_ != lanes_ || completed_ != lanes_) return false;
    transition(ChannelState::FENCING, ChannelState::RETIRED);
    return true;
}

PendingWriteTable::PendingWriteTable(uint32_t capacity) : entries_(capacity) {
    free_.reserve(capacity);
    while (capacity)
        free_.push_back(--capacity);
}

uint64_t PendingWriteTable::claim(PendingWrite write) {
    if (free_.empty()) throw std::logic_error("pending write table full");
    auto index = free_.back();
    auto& entry = entries_[index];
    if (entry.generation == UINT32_MAX) throw std::overflow_error("write generation exhausted");
    free_.pop_back();
    entry.write = write;
    entry.active = true;
    return (uint64_t{++entry.generation} << 32) | index;
}

PendingWrite PendingWriteTable::take(uint64_t cookie) {
    auto index = cookie & UINT32_MAX;
    if (index >= entries_.size()) throw std::logic_error("invalid write cookie");
    auto& entry = entries_[index];
    if (!entry.active || entry.generation != (cookie >> 32))
        throw std::logic_error("stale write cookie");
    entry.active = false;
    free_.push_back(index);
    return entry.write;
}

void ChannelMux::attach(const std::shared_ptr<Channel>& channel, size_t capacity) {
    const auto& r = channel->route;
    auto& box = slots_[r.local_id];
    if (box.channel == channel) return;
    if (r.peer != peer_ || (box.channel && (box.channel->state() != ChannelState::RETIRED ||
                                            r.local_epoch <= box.channel->route.local_epoch)))
        throw std::logic_error("channel binding collision");
    box.rx_fences = box.tx_fences = 0;
    box.channel = channel;
    box.tx_signals.reserve(capacity);
    box.rx_signals.reserve(capacity);
}

ChannelMux::Inbox& ChannelMux::lookup(uint16_t id, uint64_t epoch) {
    auto& box = slots_.at(id);
    if (!box.channel || (epoch && box.channel->route.local_epoch != epoch))
        throw std::logic_error("unknown or stale channel");
    return box;
}

void ChannelMux::deliver(Inbox& box, Signal signal) {
    if (box.channel->state() == ChannelState::QUARANTINED) return;
    if (box.channel->state() == ChannelState::RETIRED) throw std::logic_error("late completion");
    auto tag = ImmTag::decode(signal.tag);
    if (!tag.kind && tag.slot_id == ImmTag::P2P_SLOT) {
        auto& bits = signal.received ? box.p2p_rx : box.p2p_tx;
        auto bit = uint64_t{1} << tag.op_seq;
        if (bits & bit || signal.lane) throw std::logic_error("invalid P2P completion");
        bits |= bit;
        return;
    }
    if (tag.kind == ImmTag::RETIRE_FENCE) {
        auto& mask = signal.received ? box.rx_fences : box.tx_fences;
        auto bit = lane_bit(signal.lane);
        if (mask & bit) throw std::logic_error("duplicate fence");
        mask |= bit;
        return;
    }
    auto& queue = signal.received ? box.rx_signals : box.tx_signals;
    if (queue.size() == queue.capacity())
        throw std::overflow_error("channel completion queue full");
    queue.push_back(signal);
}

uint64_t ChannelMux::track(const ChannelRoute& r, uint16_t lane, uint32_t wire_tag) {
    const auto tag = ImmTag::decode(wire_tag);
    auto& c = *lookup(r.local_id, r.local_epoch).channel;
    auto expected = tag.kind == ImmTag::RETIRE_FENCE ? ChannelState::FENCING : ChannelState::ACTIVE;
    if (r.peer != peer_ || c.state() != expected || tag.channel_id != c.route.remote_id ||
        r.remote_epoch != c.route.remote_epoch)
        throw std::logic_error("incorrect write route");
    return pending.claim({r.local_epoch, r.peer, r.local_id, lane, uint16_t(tag.op_seq),
                          uint16_t(tag.slot_id), uint16_t(tag.chunk_idx), uint16_t(tag.kind)});
}

void ChannelMux::tx(uint64_t cookie, uint16_t lane) {
    const auto w = pending.take(cookie);
    if (w.peer != peer_ || w.lane != lane) throw std::logic_error("wrong send CQ");
    auto& box = lookup(w.local_channel_id, w.local_epoch);
    auto tag = ImmTag{w.kind, w.local_channel_id, w.op_seq, w.slot_id, w.chunk_idx}.encode();
    deliver(box, {lane, tag, false, w.local_epoch});
}

void ChannelMux::rx(uint32_t immediate, uint16_t lane) {
    auto& box = lookup(ImmTag::decode(immediate).channel_id, 0);
    deliver(box, {lane, immediate, true, box.channel->route.local_epoch});
}

void ChannelMux::collect(const ChannelRoute& r, std::vector<Signal>& result) {
    if (r.peer != peer_) throw std::logic_error("wrong completion peer");
    auto& box = lookup(r.local_id, r.local_epoch);
    result.clear();
    for (auto* queue : {&box.tx_signals, &box.rx_signals}) {
        result.insert(result.end(), queue->begin(), queue->end());
        queue->clear();
    }
}

bool ChannelMux::take_p2p(const ChannelRoute& r, uint16_t slot, bool tx) {
    auto& box = lookup(r.local_id, r.local_epoch);
    auto& bits = tx ? box.p2p_tx : box.p2p_rx;
    auto bit = uint64_t{1} << slot;
    if (!(bits & bit)) return false;
    bits &= ~bit;
    return true;
}

void ChannelMux::collect_fences(Channel& channel) {
    auto& box = lookup(channel.route.local_id, channel.route.local_epoch);
    if (!box.tx_signals.empty() || !box.rx_signals.empty())
        throw std::logic_error("undrained signals");
    for (bool rx : {false, true}) {
        auto& mask = rx ? box.rx_fences : box.tx_fences;
        while (mask) {
            channel.observe_fence(__builtin_ctzll(mask), rx);
            mask &= mask - 1;
        }
    }
}

} // namespace hetmesh
