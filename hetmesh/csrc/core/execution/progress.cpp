#include "pipeline_internal.hpp"
#include <cstring>
#include <type_traits>

namespace hetmesh {

ControlFrame expect(ControlChannel& channel, Msg type, uint16_t group, uint64_t seq, int timeout) {
    auto frame = channel.recv_group(group, timeout);
    if (frame.msg_type != type || frame.seq != seq)
        throw std::runtime_error("unexpected control frame");
    return frame;
}

Peer::Peer(PeerHandle handle, ControlChannel channel, const RdmaDevice& device,
           const EndpointConfig& config, int timeout)
    : control(std::move(channel)), rdma(device, config),
      mux(handle, config.qp_lanes_per_peer * RdmaPeer::send_depth),
      lanes(config.qp_lanes_per_peer) {
    const auto local = rdma.local_lane_infos();
    control.send_frame({Msg::HELLO, 0, local.size(), {}}, timeout);
    expect(control, Msg::HELLO, 0, local.size(), timeout);
    std::vector<QpLaneInfo> remote;
    for (const auto& lane : local) {
        control.send_frame({Msg::QP_INFO, 0, lane.lane_id, encode(lane)}, timeout);
        remote.push_back(
            decode_lane(expect(control, Msg::QP_INFO, 0, lane.lane_id, timeout).payload));
    }
    rdma.connect(remote);
    control.send_frame({Msg::SYNC_BARRIER, 0, 0, {}}, timeout);
    expect(control, Msg::SYNC_BARRIER, 0, 0, timeout);
}

void Peer::attach(const std::shared_ptr<Channel>& channel) {
    std::lock_guard<std::mutex> lock(polling);
    mux.attach(channel, lanes * RdmaPeer::send_depth);
}

// Serialize cookie publication with polling. On SQ backpressure no WR was
// submitted, so all the batch's cookies can be returned immediately.
template <class Op>
bool Peer::post(const ChannelRoute& route, uint16_t lane, Op* ops, size_t count, uint32_t tag) {
    std::lock_guard<std::mutex> lock(polling);
    if (mux.pending.available() < count) return false;
    for (size_t i = 0; i < count; ++i) {
        uint32_t cookie_tag = ops[i].imm_data.value_or(tag);
        if constexpr (std::is_same_v<Op, RdmaWriteOp>) {
            if (count == 1) cookie_tag = tag;
        }
        ops[i].wr_id = mux.track(route, lane, cookie_tag);
    }
    bool posted;
    try {
        if constexpr (std::is_same_v<Op, RdmaWriteOp>)
            posted = rdma.try_post_writes(lane, ops, count);
        else
            posted = rdma.try_post_scatter_batch(lane, ops, count);
    } catch (const std::runtime_error&) {
        control.interrupt();
        throw;
    }
    if (!posted)
        for (size_t i = 0; i < count; ++i)
            mux.pending.take(ops[i].wr_id);
    return posted;
}

template bool Peer::post(const ChannelRoute&, uint16_t, RdmaWriteOp*, size_t, uint32_t);
template bool Peer::post(const ChannelRoute&, uint16_t, RdmaScatterWrite*, size_t, uint32_t);

void Peer::drain_cqs() try {
    if (control.failed()) throw std::runtime_error("peer connection failed");
    uint64_t sent[64];
    uint32_t received[64];
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        auto tx = rdma.poll_send_completions(lane, sent, 64);
        for (size_t i = 0; i < tx; ++i)
            mux.tx(sent[i], lane);
        auto rx = rdma.poll_recv_immediates(lane, received, 64);
        for (size_t i = 0; i < rx; ++i)
            mux.rx(received[i], lane);
    }
} catch (const std::runtime_error&) {
    control.interrupt();
    throw;
}

void Peer::poll(const ChannelRoute& route, std::vector<Signal>& result) {
    std::lock_guard<std::mutex> lock(polling);
    drain_cqs();
    mux.collect(route, result);
}

void PipelineEngine::retire(const std::vector<std::shared_ptr<Channel>>& channels, Deadline end) {
    auto remaining = [&] {
        auto ms = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()).count();
        if (ms <= 0) throw std::runtime_error("channel retirement timeout");
        return static_cast<int>(ms);
    };
    // Send every close first. Peer rank order can differ across processes.
    std::vector<std::pair<Channel*, std::shared_ptr<Peer>>> closing;
    for (const auto& c : channels) {
        const auto& r = c->route;
        {
            std::lock_guard<std::mutex> guard(state_->mutex);
            auto it = state_->peers.find(r.peer);
            if (it == state_->peers.end()) {
                // A local rank with no transport has no remote lease to fence.
                c->retire_unused();
                continue;
            }
            closing.emplace_back(c.get(), it->second);
        }
        c->begin_close();
        c->drain();
        if (!c->used_lanes()) closing.back().second->attach(c);
        c->begin_fencing();
        closing.back().second->control.send_frame(
            {Msg::CHANNEL_CLOSE, r.remote_id, r.remote_epoch, encode(c->close_message())},
            remaining());
    }

    // Validate both epochs before sending a fence, which has no epoch bits.
    for (auto& [c, peer] : closing) {
        const auto& r = c->route;
        auto frame =
            expect(peer->control, Msg::CHANNEL_CLOSE, r.local_id, r.local_epoch, remaining());
        c->observe_close(decode_close(frame.payload));
        for (auto mask = c->used_lanes(); mask; mask &= mask - 1) {
            const auto lane = uint16_t(__builtin_ctzll(mask));
            const auto tag = ImmTag{ImmTag::RETIRE_FENCE, r.remote_id, 0, 0, 0}.encode();
            RdmaWriteOp fence{0, 0, 0, 0, 0, tag, 0};
            while (!peer->post(r, lane, &fence, 1, tag)) {
                remaining();
                std::lock_guard<std::mutex> lock(peer->polling);
                peer->drain_cqs();
            }
        }
    }
    for (auto& [c, peer] : closing) {
        do {
            remaining();
            std::lock_guard<std::mutex> lock(peer->polling);
            peer->drain_cqs();
            peer->mux.collect_fences(*c);
        } while (!c->retire());
    }
}

PipelineEngine::State::State(BackendLibrary library, EndpointConfig cfg,
                             const RuntimeOptions& options, Progress& driver)
    : backend(std::move(library)), config(cfg), allocation(options.staging_class),
      context(backend.create_context(cfg.device_id)),
      pack(backend.get(), context.get(), cfg.device_id),
      unpack(backend.get(), context.get(), cfg.device_id),
      ipc(backend.get(), context.get(), cfg.device_id), options(options), progress(driver) {
    check_backend(backend->query_capabilities(context.get(), cfg.device_id, &caps),
                  "query_capabilities");
    require(pack.handle != unpack.handle, "backend returned aliased streams");
    require(allocation == HM_ALLOC_DEVICE_STAGING || allocation == HM_ALLOC_PINNED_HOST,
            "invalid runtime staging class");
    if (allocation == HM_ALLOC_DEVICE_STAGING) {
        const auto vis = caps.alloc_visibility[allocation];
        require(vis.send != HM_VIS_HOST_ONLY && vis.receive != HM_VIS_HOST_ONLY,
                "device staging is not network visible");
        require(!cfg.inline_threshold, "inline writes require host-readable sources");
    }
}

std::shared_ptr<StagingPools> PipelineEngine::staging() const {
    std::lock_guard<std::mutex> guard(state_->mutex);
    return state_->pools;
}

void PipelineEngine::State::ensure_staging(MrCache& cache) {
    std::lock_guard<std::mutex> lock(mutex);
    if (pools) return;
    if (!device) throw std::logic_error("staging requires a connected device");
    tx = arena(config.send_pool_slots);
    rx = arena(config.recv_pool_slots);
    for (const auto& buffer : {tx, rx}) {
        auto& mr = *buffer->mr;
        cache.register_allocation({mr.addr(), mr.bytes(), config.device_id, 0, RdmaMr::access},
                                  mr.lkey(), mr.rkey(), buffer);
    }
    pools = std::make_shared<StagingPools>(config, tx->storage, rx->storage);
}

std::string PipelineEngine::pci_bdf() const {
    char id[32]{};
    check_backend(
        state_->backend->device_pci_bus_id(context(), state_->config.device_id, id, sizeof(id)),
        "device_pci_bus_id");
    require(id[0] && std::memchr(id, 0, sizeof(id)), "invalid PCI bus ID");
    return id;
}

std::shared_ptr<Arena> PipelineEngine::State::arena(uint32_t slots) {
    require(config.staging_slot_bytes <= SIZE_MAX / slots, "staging arena overflow");
    size_t bytes = config.staging_slot_bytes * slots;
    auto result = std::make_shared<Arena>();
    void* ptr = nullptr;
    check_backend(backend->allocate(context.get(), config.device_id, allocation, HM_MEM_USAGE_RDMA,
                                    bytes, 64, &ptr),
                  "allocate RDMA arena");
    result->storage.reset(static_cast<std::byte*>(ptr),
                          [ctx = context, api = backend.get(), cls = allocation](std::byte* p) {
                              if (api->release(ctx.get(), cls, p) != HM_OK) std::terminate();
                          });
    result->mr = device->register_memory(ptr, bytes);
    return result;
}

std::shared_ptr<Peer> PipelineEngine::State::peer(PeerHandle handle) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = peers.find(handle);
    if (it == peers.end()) throw std::invalid_argument("unconnected runtime peer");
    return it->second;
}

PipelineEngine::PipelineEngine(BackendLibrary library, EndpointConfig config,
                               RuntimeOptions options, Progress& progress)
    : state_(std::make_unique<State>(std::move(library), config, options, progress)) {}

PipelineEngine::~PipelineEngine() = default;

ControlChannel PipelineEngine::control(PeerHandle handle) {
    return state_->peer(handle)->control.share();
}

const HmCapabilities& PipelineEngine::capabilities() const {
    return state_->caps;
}

HmContext PipelineEngine::context() const {
    return state_->context.get();
}

IpcTransport& PipelineEngine::ipc() {
    return state_->ipc;
}

void PipelineEngine::connect(PeerHandle handle, ControlChannel channel, int timeout) {
    auto& s = *state_;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.device)
            s.device = std::make_unique<RdmaDevice>(
                s.options.hca, s.options.hca.empty() && s.options.select_by_pci ? pci_bdf() : "",
                s.config.gid_index, s.options.port);
        require(!s.peers.count(handle) && s.connecting.insert(handle).second,
                "peer already connected or connecting");
    }
    try {
        auto peer =
            std::make_shared<Peer>(handle, std::move(channel), *s.device, s.config, timeout);
        std::lock_guard<std::mutex> lock(s.mutex);
        s.peers.emplace(handle, std::move(peer));
        s.connecting.erase(handle);
    } catch (...) {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.connecting.erase(handle);
        throw;
    }
}

void PipelineEngine::export_ipc(PeerHandle handle, uint16_t group, uint64_t seq, BufferView view) {
    auto desc = ipc().export_memory(view.data, view.bytes);
    state_->peer(handle)->control.send_frame(Msg::IPC_HANDLE, group, seq, encode(desc));
}

BufferView PipelineEngine::import_ipc(PeerHandle handle, uint16_t group, uint64_t seq,
                                      int timeout) {
    auto frame = expect(state_->peer(handle)->control, Msg::IPC_HANDLE, group, seq, timeout);
    auto desc = decode_ipc(frame.payload);
    return {ipc().open_remote(handle, desc), desc.bytes};
}

std::shared_ptr<TransferEndpoint>
RuntimeContext::add_device(BackendLibrary library, EndpointConfig config, RuntimeOptions options) {
    config.validate();
    std::lock_guard<std::mutex> lock(mutex_);
    require(!devices_.count(config.device_id), "device already attached");
    auto ep = TransferEndpoint::shared(config, options, {},
                                       std::make_shared<BackendLibrary>(std::move(library)));
    devices_.emplace(config.device_id, ep);
    return ep;
}

std::shared_ptr<TransferEndpoint> RuntimeContext::endpoint(int32_t id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!devices_.count(id)) throw std::invalid_argument("unknown runtime device");
    return devices_.at(id);
}

Step::Step(PipelineEngine::State& state, PreparedTransfer& program, uint64_t step)
    : Protocol(program, step, program.storage), s(state) {
    signals.reserve(2 * s.config.qp_lanes_per_peer * RdmaPeer::send_depth);
    if (plan.storage) deferred.reserve(2 * s.config.recv_pool_slots);
    for (const auto& w : plan.work) {
        if (w.tile) {
            rects.reserve(w.tile->rects.size());
            if (!(s.caps.async_copy_paths & HM_PATH_D2D))
                worker_rects.reserve(w.tile->rects.size());
        }
        if (!w.local()) peers.emplace(w.peer, s.peer(w.peer));
    }
}

void Step::publish(void* dst, size_t bytes) {
    check_backend(s.backend->publish_external_write(s.context.get(), s.config.device_id, dst, bytes,
                                                    s.unpack.get()),
                  "publish_external_write");
}

void Step::record(Chunk& c, HmStream stream) {
    check_backend(s.backend->record_event(s.context.get(), stream, &c.event), "record_event");
}

void Step::receive(PeerHandle peer, Signal signal) {
    auto* task = on_signal(peer, signal);
    if (!task) return;
    const auto& w = task->op;
    const auto tag = ImmTag::decode(signal.tag);
    auto& c = task->chunks[tag.chunk_idx];
    auto n = bytes(w, tag.chunk_idx);
    if (w.direct()) {
        publish(w.binding.dst.data, n);
    } else {
        auto* ptr = s.pools->receive.slot_data(peer, *c.slot, w.route.local_id);
        publish(ptr, n);
        schedule_copy(*task, tag.chunk_idx);
        return;
    }
    record(c, s.unpack.get());
}

void Step::complete_events(Task& task) {
    const auto& w = task.op;
    for (uint32_t i = 0; i < w.count; ++i) {
        auto& c = task.chunks[i];
        if (!c.copy.ready() || !c.event || !s.ipc.poll_event(c.event)) continue;
        s.ipc.destroy_event(c.event);
        c.event = nullptr;
        if (c.phase == Phase::UNPACKING && c.slot) credit(w, c, Msg::CREDIT_RETURN);
        complete_event(task, c);
    }
}

Step::~Step() {
    if (!remaining && deferred.empty()) return;
    // Failed transfers may still be referenced by a QP. Quarantine
    // their leases until endpoint teardown; never recycle them in place.
    for (auto& [peer, r] : plan.routes) {
        if (plan.storage) {
            plan.storage->send.cancel_wait(peer, r.local_id);
            plan.storage->receive.cancel_wait(peer, r.local_id);
        }
    }
    for (auto& task : tasks) {
        if (task.op.lease) task.op.lease->quarantine();
        for (auto& c : task.chunks) {
            while (c.copy.busy)
                std::this_thread::yield();
            if (!c.event) continue;
            if (s.backend->wait_event(s.context.get(), c.event) != HM_OK) s.progress.fail();
            if (s.backend->destroy_event(s.context.get(), c.event) != HM_OK) s.progress.fail();
        }
    }
}

void Step::run(int timeout) {
    const auto end = Clock::now() + std::chrono::milliseconds(timeout);
    if (!plan.next_receives.empty()) {
        Progress::Guard turn(s.progress, end);
        if (!turn.acquired) throw std::runtime_error("progress owner timeout");
        const auto early = plan.next_receives.size();
        for (size_t i = 0; i < early; ++i) {
            auto entry = plan.next_receives[i];
            receive(entry.first, entry.second);
        }
        plan.next_receives.erase(plan.next_receives.begin(), plan.next_receives.begin() + early);
    }
    bool flushed;
    do {
        Progress::Guard turn(s.progress, end);
        if (!turn.acquired) throw std::runtime_error("progress owner timeout");
        do {
            if (Clock::now() >= end) throw std::runtime_error("pipeline progress timeout");
            s.progress.check();
            if (s.progress.pending()) s.progress.poll();
            flushed = true;
            for (auto& [handle, peer] : peers) {
                const auto& route = plan.routes.at(handle);
                peer->poll(route, signals);
                for (auto signal : signals)
                    receive(handle, signal);
                if (plan.credit_peers.count(handle)) {
                    while (auto frame = peer->control.try_recv_credit(route, seq))
                        on_credit(handle, frame->msg_type, frame->seq, *frame->credit);
                }
            }
            progress(*this);
            if (plan.storage) {
                for (auto it = deferred.begin(); it != deferred.end();) {
                    if (it->first->try_send_frame(it->second))
                        it = deferred.erase(it);
                    else
                        ++it;
                }
                flushed = deferred.empty();
                for (auto& item : peers)
                    flushed &= item.second->control.flush();
            }
        } while ((remaining || !flushed) && !s.progress.contended());
    } while (remaining || !flushed);
}

void PipelineEngine::execute(PreparedTransfer& plan, uint64_t step, int timeout) {
    require(timeout > 0, "invalid progress timeout");
    if (plan.failed || (plan.last_step && step <= *plan.last_step))
        throw std::logic_error("failed or repeated runtime step");
    plan.failed = true;
    Step execution(*state_, plan, step);
    try {
        execution.run(timeout);
    } catch (const DeviceFailure&) {
        state_->progress.fail();
        throw;
    }
    plan.last_step = step;
    plan.failed = false;
}

} // namespace hetmesh
