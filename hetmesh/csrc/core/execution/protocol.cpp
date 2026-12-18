#include "protocol.hpp"

namespace hetmesh {

Protocol::Protocol(PreparedTransfer& program, uint64_t step, StagingPools* storage)
    : admission(program.input.program.admission), pools(storage), plan(program), seq(step),
      tiled_window(program.input.program.admission.policy == AdmissionPolicy::WINDOW &&
                   program.input.program.tiled_transfers.size() == program.work.size()) {
    tasks.reserve(plan.work.size());
    for (const auto& w : plan.work) {
        tasks.emplace_back(w);
        auto* task = &tasks.back();
        by_id.emplace(w.id, task);
        if (!w.local()) {
            by_wire.emplace(std::make_pair(w.peer, w.sequence), task);
        }
        if (!edges.count(w.edge)) {
            admission.register_edge(w.phase, w.edge);
            order.push_back(w.edge);
        }
        ++edges[w.edge];
        remaining += w.count;
    }
    admission.admit_ready();
}

void Protocol::retire_edges() {
    // Visibility and credit delivery may precede admission of a
    // prefetched receive. Retire edges only after their admission.
    for (auto edge : order) {
        if (!edges.at(edge) && admission.active(edge)) {
            admission.complete_edge(edge);
            admission.admit_ready();
        }
    }
}

Admission Protocol::eligibility(const Task& task, WindowCursor& cursor) const {
    const auto policy = plan.input.program.admission;
    const auto& w = task.op;
    const auto lead = plan.input.grant_lead ? plan.input.grant_lead : policy.window_size;
    // For tiled duplex transfers, TX completions and RX immediates
    // advance independent peer windows. Slot reuse still waits for
    // placement and credit return in both directions.
    auto& [ahead, last] = tiled_window && !w.sends() ? cursor.rx : cursor.tx;
    if (!last || *last != w.edge) {
        ++ahead;
        last = w.edge;
    }
    bool receiver =
        policy.policy == AdmissionPolicy::WINDOW && !w.sends() && !w.direct() && !w.local();
    bool active = admission.active(w.edge);
    if (receiver)
        active = ahead <= lead;
    else if (tiled_window)
        active = ahead <= policy.window_size;
    // Pack the next peer into spare slots only after all earlier
    // sends have storage. A grant is always required for posting.

    if (active) return Admission::ACTIVE;
    if (tiled_window && w.sends() && policy.window_size == 1 && ahead == 2 && cursor.packed_prefix)
        return Admission::PACK_ONLY;
    return Admission::WAIT;
}

bool Protocol::launch(Task& task) {
    const auto i = task.next;
    const auto& w = task.op;
    auto& c = task.chunks[i];
    if (w.stage && w.stage->depends_on_op &&
        by_id.at(*w.stage->depends_on_op)->chunks[i].phase != Phase::DONE)
        return false;
    if (w.local()) {
        c.phase = Phase::UNPACKING;
    } else if (w.sends()) {
        if (!c.granted && !(tiled_window && plan.input.program.admission.window_size == 1))
            return false;
        c.slot = pools->send.try_lease_slot(w.peer, w.route.local_id);
        if (!c.slot) return false;

        c.phase = Phase::PACKING;
    } else {
        c.slot = pools->receive.try_lease_slot(w.peer, w.route.local_id);
        if (!c.slot) return false;

        c.phase = Phase::GRANTED;
    }
    ++task.live;
    return true;
}

void Protocol::complete_event(Task& task, Chunk& c) {
    if (c.phase == Phase::PACKING) {
        c.phase = Phase::POSTING;
        return;
    }
    require(c.phase == Phase::UNPACKING, "unexpected device completion");
    if (c.slot) {
        pools->receive.release_slot(task.op.peer, *c.slot, task.op.route.local_id);
        c.slot.reset();
    }
    finish(task, c);
}

void Protocol::finish(Task& task, Chunk& c) {
    c.phase = Phase::DONE;
    --task.live;
    --remaining;
    if (++task.done == task.op.count) --edges.at(task.op.edge);
}

void Protocol::sent(Task& task, Chunk& c) {
    if (c.slot) {
        pools->send.release_slot(task.op.peer, *c.slot, task.op.route.local_id);
        c.slot.reset();
    }
    if (task.op.direct() || c.returned) finish(task, c);
}

void Protocol::on_credit(PeerHandle peer, Msg type, uint64_t step, const CreditMsg& grant) {
    require(step == seq && (type == Msg::CREDIT_GRANT || type == Msg::CREDIT_RETURN),
            "unexpected pipeline credit");
    auto it = by_id.find(grant.op_id);
    require(it != by_id.end(), "unknown credit operation");
    auto& task = *it->second;
    const auto& w = task.op;
    require(w.peer == peer && w.sends() && !w.local() && !w.direct() && grant.flags < w.count &&
                grant.slot_id < 128,
            "invalid credit target");
    auto& c = task.chunks[grant.flags];
    if (type == Msg::CREDIT_RETURN) {
        require(c.phase == Phase::SENT && !c.returned && grant.slot_id == c.credit.slot_id &&
                    grant.generation == c.credit.generation,
                "stale or premature credit return");
        c.returned = true;
        if (!c.pending) sent(task, c);
        return;
    }
    const auto& mr = plan.remote.at(peer);
    const auto length = bytes(w, grant.flags);
    require(!c.granted && grant.remote_rkey == mr.rkey && grant.remote_addr >= mr.addr &&
                length <= mr.bytes && grant.remote_addr - mr.addr <= mr.bytes - length,
            "grant outside prepared receive arena");
    c.credit = grant;
    c.granted = true;
    if (c.phase == Phase::IDLE) c.phase = Phase::GRANTED;
}

// A receive returns its task for publication. Send completions and next-step
// immediates are consumed without issuing a device operation.
Task* Protocol::on_signal(PeerHandle peer, Signal signal) {
    auto tag = ImmTag::decode(signal.tag);
    auto it = by_wire.find({peer, tag.op_seq});
    require(it != by_wire.end(), "unmatched RDMA immediate");
    auto& task = *it->second;
    const auto& w = task.op;
    require(tag.channel_id == w.route.local_id && signal.epoch == w.route.local_epoch &&
                tag.kind != ImmTag::RETIRE_FENCE && tag.kind == static_cast<uint32_t>(w.kind) &&
                tag.chunk_idx < w.count && w.lane == signal.lane && signal.received != w.sends(),
            "wrong RDMA lane or direction");
    auto& c = task.chunks[tag.chunk_idx];
    if (!signal.received) {
        require(c.pending && tag.slot_id == c.credit.slot_id, "unexpected send completion");
        if (w.tile) --tile_writes;
        if (--c.pending || c.phase != Phase::SENT) return nullptr;
        if (tiled_window) ++task.wire_done;
        sent(task, c);
        return nullptr;
    }
    if (w.direct()) {
        require(tag.slot_id == 0, "registered write cannot use a staging slot");
        if (c.phase != Phase::IDLE) {
            // RC preserves peer-lane order, including across step boundaries.
            require(plan.next_receives.size() < plan.next_receives.capacity(),
                    "undrained direct receives");
            plan.next_receives.emplace_back(peer, signal);
            return nullptr;
        }
        ++task.live;
    } else {
        require(c.phase == Phase::GRANTED && c.slot == tag.slot_id, "ungranted write");
        if (tiled_window) ++task.wire_done;
    }
    c.phase = Phase::UNPACKING;
    return &task;
}

void Protocol::direct_posted(PeerHandle peer, uint32_t tag) {
    auto& task = *by_wire.at({peer, ImmTag::decode(tag).op_seq});
    task.live = 1;
    task.chunks[0].pending = 1;
    task.chunks[0].phase = Phase::SENT;
}

} // namespace hetmesh
