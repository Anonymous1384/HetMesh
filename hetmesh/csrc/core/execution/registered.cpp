#include "pipeline_internal.hpp"

namespace hetmesh {

void prepare_registered(PipelineEngine::State& s, MrCache& cache, PreparedOp& w,
                        const RegisteredWriteOp& op) {
    w.registration = &op;
    const auto cls = w.binding.allocation;
    require(cls >= HM_ALLOC_APP_TENSOR && cls <= HM_ALLOC_PINNED_HOST, "invalid allocation class");
    const auto vis = s.caps.alloc_visibility[cls];
    require((w.sends() ? vis.send : vis.receive) == HM_VIS_TENSOR || cls == HM_ALLOC_PINNED_HOST,
            "allocation is not directly visible");
    require(!s.config.inline_threshold || !w.sends() || cls == HM_ALLOC_PINNED_HOST,
            "inline RDMA requires a host-readable source");
    if (w.sends()) {
        auto views = w.binding.scatter;
        if (views.empty()) {
            auto local = w.binding.src;
            if (op.local_addr) {
                require(!local.data || local.data == reinterpret_cast<void*>(op.local_addr),
                        "conflicting source addresses");
                local.data = reinterpret_cast<void*>(op.local_addr);
                local.bytes = op.byte_length;
            }
            slice(local, 0, op.byte_length);
            local.bytes = op.byte_length;
            views.push_back(local);
        }
        size_t remaining = op.byte_length;
        for (auto view : views) {
            require(view.bytes && view.bytes <= remaining && view.bytes <= UINT32_MAX,
                    "invalid direct segment");
            w.registrations.push_back(
                s.registration(cache, view, w.binding.owner_token, w.binding.owner_generation));
            w.segments.push_back({reinterpret_cast<uintptr_t>(view.data),
                                  w.registrations.back().lkey, uint32_t(view.bytes)});
            remaining -= view.bytes;
        }
        require(!remaining && op.byte_length <= UINT32_MAX, "incomplete registered write");
    } else {
        auto dst = w.binding.dst;
        slice(dst, 0, op.byte_length);
        w.registrations.push_back(
            s.registration(cache, dst, w.binding.owner_token, w.binding.owner_generation));
    }
}

void bind_direct(PreparedTransfer& plan, PreparedOp& w, ControlChannel& channel, int timeout) {
    w.remote =
        decode_memory(expect(channel, Msg::MR_DESC, w.route.local_id, w.id, timeout).payload);
    require(w.remote.addr && w.remote.bytes >= w.total, "short registered destination");
    const auto& op = *w.registration;
    require((!op.remote_addr || op.remote_addr == w.remote.addr) &&
                (!op.remote_rkey || op.remote_rkey == w.remote.rkey),
            "registered destination does not match peer advertisement");
    auto imm = ImmTag{0, w.route.remote_id, w.sequence, 0, 0}.encode();
    plan.direct[{w.edge, w.peer, w.lane}].push_back(
        {std::move(w.segments), w.remote.addr, w.remote.rkey, imm, 0});
}

void Step::post_direct(const PreparedOp& w) {
    auto& batch = plan.direct.at({w.edge, w.peer, w.lane});
    auto& peer = *peers.at(w.peer);
    if (batch.size() == 1 && batch.front().sges.size() == 1) {
        const auto& op = batch.front();
        const auto& src = op.sges.front();
        RdmaWriteOp write{src.addr,  src.lkey,    op.remote_addr, op.rkey,
                          src.bytes, op.imm_data, op.wr_id};
        if (!peer.post(w.route, w.lane, &write, 1, *op.imm_data)) return;
    } else if (!peer.post(w.route, w.lane, batch.data(), batch.size(), 0))
        return;
    for (const auto& op : batch) {
        direct_posted(w.peer, *op.imm_data);
    }
}

} // namespace hetmesh
