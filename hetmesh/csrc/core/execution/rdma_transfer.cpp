#include "pipeline_internal.hpp"

namespace hetmesh {
namespace {

// CTS names a receiver-owned wire slot. The local CQ cookie uses our own
// slot, so full duplex transfers need no shared sequence allocator.
class RdmaTransfer final : public DeviceTransfer {
    PipelineEngine::State& s;
    Peer& peer;
    Channel& channel;
    const ChannelRoute& route;
    const BufferView view;
    const bool tx;
    const bool staged;
    uint16_t sequence;
    MrRecord mr{};
    std::shared_ptr<void> lifetime;
    std::optional<uint16_t> slot;
    size_t offset = 0, length = 0;
    bool copying = false, posted = false, packed = false;
    HmEvent event = nullptr;
    CopyWorker::Ticket ticket;

    SharedStagingPool& pool() const { return tx ? s.pools->send : s.pools->receive; }
    std::byte* app() const { return static_cast<std::byte*>(view.data) + offset; }
    void* buffer() const {
        return staged ? pool().slot_data(route.peer, *slot, route.local_id) : app();
    }
    bool lease() {
        if (staged && !slot) slot = pool().try_lease_slot(route.peer, route.local_id);
        return !staged || slot.has_value();
    }
    uint32_t limit() const {
        return staged ? std::min<size_t>(UINT32_MAX, s.config.staging_slot_bytes) : UINT32_MAX;
    }

    bool copy() {
        if (!copying) {
            copying = true;
            auto path = s.allocation == HM_ALLOC_PINNED_HOST ? (tx ? HM_PATH_D2H : HM_PATH_H2D)
                                                             : HM_PATH_D2D;
            s.copies.submit(
                ticket, s.caps.async_copy_paths, path, staged ? length : 0, [this, path] {
                    auto stream = tx ? s.pack.get() : s.unpack.get();
                    auto kind =
                        path == HM_PATH_D2D ? HM_COPY_D2D : (tx ? HM_COPY_D2H : HM_COPY_H2D);
                    if (staged)
                        check_backend(s.backend->copy_async(s.context.get(), s.config.device_id,
                                                            kind, tx ? buffer() : app(),
                                                            tx ? app() : buffer(), length, stream),
                                      "P2P copy");
                    if (!tx)
                        check_backend(s.backend->publish_external_write(s.context.get(),
                                                                        s.config.device_id, app(),
                                                                        length, stream),
                                      "P2P publish");
                    check_backend(s.backend->record_event(s.context.get(), stream, &event),
                                  "P2P event");
                });
        }
        if (!ticket.ready() || !s.ipc.poll_event(event)) return false;
        s.ipc.destroy_event(event);
        event = nullptr;
        copying = false;
        return true;
    }

public:
    RdmaTransfer(PipelineEngine::State& state, Channel& c, BufferView v,
                 const std::shared_ptr<void>& owner, bool send, MrCache& cache)
        : s(state), peer(*s.peer(c.route.peer)), channel(c), route(c.route), view(v), tx(send),
          staged((send ? s.caps.alloc_visibility[HM_ALLOC_APP_TENSOR].send
                       : s.caps.alloc_visibility[HM_ALLOC_APP_TENSOR].receive) != HM_VIS_TENSOR) {
        lifetime = owner;
        if (tx && s.config.inline_threshold && (!staged || s.allocation != HM_ALLOC_PINNED_HOST))
            throw std::invalid_argument("inline writes require host-readable sources");
        if (staged)
            s.ensure_staging(cache);
        else
            mr = s.registration(cache, view, owner);
        channel.use_lane(0);
        sequence = channel.claim();
    }

    ~RdmaTransfer() override {
        while (ticket.busy)
            std::this_thread::yield();
        if (event) {
            if (s.backend->wait_event(s.context.get(), event) != HM_OK) s.progress.fail();
            if (s.backend->destroy_event(s.context.get(), event) != HM_OK) s.progress.fail();
        }
        if (offset != view.bytes && (posted || (!tx && length) || copying))
            s.quarantined.push_back({lifetime, mr});
        if (staged) pool().cancel_wait(route.peer, route.local_id);
        channel.release(sequence);
    }

    RemoteMemoryDesc offer(size_t requested) override {
        if (tx) return {0, view.bytes, 0, limit()};
        if (!requested) throw std::runtime_error("invalid RDMA segment limit");
        if (!lease()) return {};
        length = std::min({requested, view.bytes - offset, size_t(limit())});
        return {reinterpret_cast<uintptr_t>(buffer()), length, staged ? s.rx->mr->rkey() : mr.rkey,
                sequence};
    }

    Status poll(const RemoteMemoryDesc& remote) override try {
        if (tx && !posted) {
            if (!remote.bytes || remote.bytes > limit() || remote.bytes > view.bytes - offset ||
                remote.reserved >= 64)
                throw std::runtime_error("invalid P2P grant");
            if (!length) length = remote.bytes;
            if (!lease()) return Status::WAIT;
            if (staged && !packed) {
                if (!copy()) return Status::WAIT;
                packed = true;
            }
            auto tag = [&](uint32_t slot) {
                return ImmTag{0, route.remote_id, slot, ImmTag::P2P_SLOT, 0}.encode();
            };
            RdmaWriteOp wr{reinterpret_cast<uintptr_t>(buffer()),
                           staged ? s.tx->mr->lkey() : mr.lkey,
                           remote.addr,
                           remote.rkey,
                           uint32_t(length),
                           tag(remote.reserved),
                           0};
            posted = peer.post(route, 0, &wr, 1, tag(sequence));
            if (!posted) return Status::WAIT;
        }
        if (tx || !copying) {
            std::lock_guard<std::mutex> lock(peer.polling);
            peer.drain_cqs();
            if (!peer.mux.take_p2p(route, sequence, tx)) return Status::WAIT;
        }
        if (!tx && !copying && staged)
            check_backend(s.backend->publish_external_write(s.context.get(), s.config.device_id,
                                                            buffer(), length, s.unpack.get()),
                          "P2P staging visibility");
        if (!tx && !copy()) return Status::WAIT;
        if (slot) {
            pool().release_slot(route.peer, *slot, route.local_id);
            slot.reset();
        }
        offset += length;
        length = 0;
        posted = packed = false;
        return offset == view.bytes ? Status::COMPLETE : Status::NEXT;
    } catch (const DeviceFailure&) {
        s.progress.fail();
        throw;
    }
};
} // namespace

std::unique_ptr<DeviceTransfer> PipelineEngine::transfer(const std::shared_ptr<Channel>& channel,
                                                         BufferView view,
                                                         const std::shared_ptr<void>& owner,
                                                         bool tx, MrCache& cache) {
    state_->peer(channel->route.peer)->attach(channel);
    return std::make_unique<RdmaTransfer>(*state_, *channel, view, owner, tx, cache);
}
} // namespace hetmesh
