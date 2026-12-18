#include "pipeline_internal.hpp"

namespace hetmesh {

std::byte* slice(const BufferView& view, size_t offset, size_t length) {
    require(view.data && length && offset <= view.bytes && length <= view.bytes - offset,
            "transfer outside bound buffer");
    return static_cast<std::byte*>(view.data) + offset;
}

// Compare canonical operation metadata before exposing a destination to writes.
// Source and destination tensor pitches may differ, but their wire layouts agree.
static Payload operation_hello(const PreparedOp& w, bool outgoing) {
    Payload payload;
    const uint64_t fields[] = {w.id,
                               w.lane,
                               w.sequence,
                               outgoing ? w.route.local_epoch : w.route.remote_epoch,
                               outgoing ? w.route.remote_epoch : w.route.local_epoch,
                               outgoing ? w.sends() : !w.sends(),
                               uint32_t(w.kind),
                               w.count,
                               w.stride,
                               w.total,
                               w.stage && w.stage->requires_scale ? w.binding.row_width : 0};
    for (auto value : fields) {
        for (unsigned byte = 0; byte < 8; ++byte) {
            payload.push_back(static_cast<uint8_t>(value >> (8 * byte)));
        }
    }
    return payload;
}

MrRecord PipelineEngine::State::registration(MrCache& cache, BufferView view,
                                             const std::shared_ptr<void>& token,
                                             uint64_t generation) {
    const auto& owner = token ? token : view.owner;
    auto address = reinterpret_cast<uintptr_t>(view.data);
    std::lock_guard<std::mutex> lock(mutex);
    auto found = cache.lookup_record(address, view.bytes, config.device_id, 0, RdmaMr::access,
                                     owner, generation);
    if (found) {
        require(bool(found->owner), "registration lacks hardware owner");
        return *found;
    }
    if (!device) throw std::logic_error("registration requires a connected device");
    auto mr = device->register_memory(view.data, view.bytes);
    MrRecord record{{address, view.bytes, config.device_id, 0, RdmaMr::access, generation},
                    mr->lkey(),
                    mr->rkey(),
                    mr,
                    owner};
    cache.register_allocation(record.key, record.lkey, record.rkey, mr, owner);
    return record;
}

std::shared_ptr<PreparedTransfer>
PipelineEngine::prepare(const std::vector<std::shared_ptr<Channel>>& channels,
                        const RuntimeProgram& input, MrCache& cache, int timeout) {
    auto& s = *state_;
    s.progress.check();
    auto plan = std::make_shared<PreparedTransfer>();
    plan->input = input;
    auto& program = plan->input.program;
    program.validate(s.config, true);
    auto bind = [&](const auto& op, PrimitiveKind kind, uint32_t count, size_t stride, size_t total,
                    uint32_t depth) -> PreparedOp& {
        require(static_cast<size_t>(op.peer_rank) < channels.size(), "unbound runtime peer");
        auto it = input.bindings.find(op.op_id);
        require(it != input.bindings.end(), "missing operation binding");
        require(it->second.direction == Direction::SEND ||
                    it->second.direction == Direction::RECEIVE,
                "invalid operation direction");
        const auto& b = it->second;
        require(!b.dst.readonly && (b.direction == Direction::SEND || !b.scales.readonly) &&
                    std::none_of(b.mirrors.begin(), b.mirrors.end(),
                                 [](const auto& v) { return v.readonly; }),
                "read-only destination binding");
        plan->work.push_back({op.op_id, op.edge_id, op.phase, channels[op.peer_rank]->route.peer,
                              op.lane_id, kind, it->second, count, stride, total, depth});
        auto& w = plan->work.back();
        w.route = channels[op.peer_rank]->route;
        plan->routes.emplace(w.peer, w.route);
        w.lease = channels[op.peer_rank];
        return w;
    };

    for (const auto& op : program.registered_writes) {
        auto& w = bind(op, PrimitiveKind::REGISTERED_WRITE, 1, op.byte_length, op.byte_length, 1);
        prepare_registered(s, cache, w, op);
    }
    for (const auto& op : program.staged_hops) {
        auto& w = bind(op, PrimitiveKind::STAGED_TRANSFER, op.chunk_count, op.chunk_bytes,
                       op.total_bytes, s.config.pipeline_depth);
        prepare_staged(s, input, w, op);
    }
    for (const auto& op : program.tiled_transfers) {
        require(s.allocation == HM_ALLOC_DEVICE_STAGING, "tiles require registered device slabs");
        auto& w = bind(op, PrimitiveKind::TILED_TRANSFER, op.tile_count, op.tile_bytes,
                       op.tile_count * op.tile_bytes, op.pipeline_depth);
        prepare_tiled(w, op);
    }
    if (std::any_of(plan->work.begin(), plan->work.end(),
                    [](const PreparedOp& w) { return !w.local() && !w.direct(); })) {
        s.ensure_staging(cache);
        plan->storage = s.pools.get();
    }
    std::sort(plan->work.begin(), plan->work.end(), [](const PreparedOp& a, const PreparedOp& b) {
        return std::tie(a.phase, a.edge, a.id) < std::tie(b.phase, b.edge, b.id);
    });

    // Match per-peer wire operation IDs at setup. Issue all advertisements
    // before waiting on any peer, so symmetric and cyclic peer sets work.
    std::map<PeerHandle, uint32_t> sequences;
    std::set<PeerHandle> advertised;
    for (auto& w : plan->work) {
        if (w.local()) continue;
        if (!w.direct() && w.sends()) plan->credit_peers.insert(w.peer);
        auto peer = s.peer(w.peer);
        auto& channel = peer->control;
        if (!sequences.count(w.peer)) peer->attach(w.lease);
        if (!w.direct() && advertised.insert(w.peer).second) {
            channel.send_frame({Msg::MR_DESC, w.route.remote_id, program.program_seq,
                                encode(s.rx->mr->remote_desc())},
                               timeout);
        }
        w.sequence = sequences[w.peer]++;
        w.lease->bind_prepared(w.sequence, w.lane);
        channel.send_frame(
            {Msg::HELLO, w.route.remote_id, program.program_seq, operation_hello(w, true)},
            timeout);
        if (w.direct() && !w.sends()) {
            RemoteMemoryDesc desc{reinterpret_cast<uintptr_t>(w.binding.dst.data), w.total,
                                  w.registrations.front().rkey};
            channel.send_frame({Msg::MR_DESC, w.route.remote_id, w.id, encode(desc)}, timeout);
        }
    }
    for (auto& w : plan->work) {
        if (w.local()) continue;
        auto& channel = s.peer(w.peer)->control;
        if (!w.direct() && !plan->remote.count(w.peer)) {
            plan->remote[w.peer] = decode_memory(
                expect(channel, Msg::MR_DESC, w.route.local_id, program.program_seq, timeout)
                    .payload);
        }
        const auto hello =
            expect(channel, Msg::HELLO, w.route.local_id, program.program_seq, timeout);
        require(hello.payload == operation_hello(w, false), "mismatched transfer peers");
        if (w.direct() && w.sends()) bind_direct(*plan, w, channel, timeout);
    }
    if (!program.registered_writes.empty())
        plan->next_receives.reserve(std::max(program.registered_writes.size(),
                                             RdmaPeer::send_depth * s.config.qp_lanes_per_peer));
    return plan;
}

} // namespace hetmesh
