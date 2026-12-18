#pragma once

#include "execution/channel.hpp"
#include <algorithm>

namespace hetmesh {

// One table per physical peer. The endpoint serializes allocation and retirement.
class ChannelTable {
    std::array<std::shared_ptr<Channel>, 64> slots_;
    std::array<uint64_t, 64> epochs_{};
    std::array<uint64_t, 64> remote_epochs_{};
    std::bitset<64> quarantined_, remote_busy_, pending_;
    uint64_t generation_ = 0;

public:
    std::pair<uint16_t, uint64_t> reserve() {
        for (uint16_t id = 0; id < 64; ++id) {
            if (slots_[id] || pending_[id] || quarantined_[id]) continue;
            generation_ = std::max(generation_, epochs_[id]);
            if (generation_ == UINT64_MAX) throw std::overflow_error("channel epoch exhausted");
            pending_.set(id);
            epochs_[id] = ++generation_;
            return {id, generation_};
        }
        throw std::logic_error("channel slot unavailable");
    }

    void cancel(uint16_t id) { pending_.reset(id); }

    std::shared_ptr<Channel> bind(ChannelRoute route, uint64_t uid) {
        const auto id = route.local_id;
        if (!pending_.test(id) || epochs_[id] != route.local_epoch)
            throw std::logic_error("stale reservation");
        auto channel = install(route, uid);
        pending_.reset(id);
        return channel;
    }

    std::shared_ptr<Channel> claim(PeerHandle peer, uint64_t uid,
                                   const ChannelRoute* requested = nullptr) {
        uint16_t id = 0;
        if (requested)
            id = requested->local_id;
        else
            while (id < 64 && (slots_[id] || pending_[id] || quarantined_[id] || remote_busy_[id]))
                ++id;
        if (id >= 64 || slots_[id] || pending_[id] || quarantined_[id])
            throw std::logic_error("channel slot unavailable");
        const auto epoch =
            (requested ? epochs_[id] : std::max(epochs_[id], remote_epochs_[id])) + 1;
        ChannelRoute route = requested ? *requested : ChannelRoute{peer, id, epoch, id, epoch};
        if (route.peer != peer || !epoch || route.local_epoch < epoch)
            throw std::logic_error("stale channel lease");
        return install(route, uid);
    }

private:
    std::shared_ptr<Channel> install(ChannelRoute route, uint64_t uid) {
        auto id = route.local_id;
        auto channel = std::make_shared<Channel>(route, uid);
        if (remote_busy_[route.remote_id] || route.remote_epoch <= remote_epochs_[route.remote_id])
            throw std::logic_error("stale or occupied remote channel");
        remote_busy_.set(route.remote_id);
        remote_epochs_[route.remote_id] = route.remote_epoch;
        slots_[id] = channel;
        epochs_[id] = route.local_epoch;
        return channel;
    }

public:
    const ChannelRoute& route(uint64_t uid) const {
        for (const auto& c : slots_)
            if (c && c->group_uid == uid && c->state() == ChannelState::ACTIVE) return c->route;
        throw std::logic_error("unknown channel lease");
    }

    void release(Channel& channel) {
        auto id = channel.route.local_id;
        if (slots_[id].get() != &channel) throw std::logic_error("stale channel release");
        if (channel.state() != ChannelState::RETIRED) {
            channel.quarantine();
            quarantined_.set(id);
        } else {
            remote_busy_.reset(channel.route.remote_id);
        }
        slots_[id].reset();
    }

    bool quarantined(uint16_t id) const { return quarantined_.test(id); }
};

} // namespace hetmesh
