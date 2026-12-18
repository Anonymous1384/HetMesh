#include "pipeline_internal.hpp"

namespace hetmesh {

void prepare_tiled(PreparedOp& w, const TiledTransferOp& op) {
    w.tile = &op;
    w.total = 0;
    for (const auto& rect : op.rects) {
        w.total += rect.width * rect.height * op.tile_count;
        auto base = (op.tile_count - 1) * op.tile_bytes;
        auto offset = w.sends() ? rect.src_offset : rect.dst_offset;
        size_t pitch = w.sends() ? rect.src_pitch : rect.dst_pitch;
        require(offset <= SIZE_MAX - base, "tile address overflow");
        slice(w.sends() ? w.binding.src : w.binding.dst, base + offset,
              (rect.height - 1) * pitch + rect.width);
    }
}

void Step::tile_copy(const PreparedOp& w, uint32_t i, std::byte* arena, bool pack) {
    auto& scratch = !(s.caps.async_copy_paths & HM_PATH_D2D) && bytes(w, i) > (64u << 10)
                        ? worker_rects
                        : rects;
    scratch.clear();
    size_t offset = 0;
    for (const auto& r : w.tile->rects) {
        auto* data = slice(pack ? w.binding.src : w.binding.dst,
                           i * w.stride + (pack ? r.src_offset : r.dst_offset), r.width);
        if (pack)
            scratch.push_back({arena + offset, data, r.width, r.height, r.width, r.src_pitch});
        else
            scratch.push_back({data, arena + offset, r.width, r.height, r.dst_pitch, r.width});
        offset += r.width * r.height;
    }
    check_backend(s.backend->copy_rects_async(s.context.get(), s.config.device_id, scratch.data(),
                                              scratch.size(), pack ? s.pack.get() : s.unpack.get()),
                  "copy_rects_async");
    if (!pack) {
        for (const auto& r : scratch)
            publish(r.dst, (r.height - 1) * r.dst_pitch + r.width);
    }
}

void Step::post(Task& task, uint32_t i) {
    auto& c = task.chunks[i];
    const auto& w = task.op;
    auto& peer = *peers.at(w.peer);
    uint32_t imm = tag(w, i, c);
    const size_t total = bytes(w, i);
    size_t offset = c.posted, count = 0;
    auto limit = w.tile ? w.tile->wr_chunk_bytes : s.config.wr_chunk_bytes;
    const auto local =
        reinterpret_cast<uintptr_t>(s.pools->send.slot_data(w.peer, *c.slot, w.route.local_id));
    // All tiled peers on this endpoint share the rail's WR budget.
    const auto available = budget(w, s.config.pipeline_depth, writes.size());
    if (!available) return;
    while (offset < total && count < available) {
        auto len = std::min({limit, total - offset, size_t(UINT32_MAX)});
        auto& wr = writes[count++];
        wr = {local + offset,
              s.tx->mr->lkey(),
              c.credit.remote_addr + offset,
              c.credit.remote_rkey,
              uint32_t(len),
              std::nullopt,
              0};
        offset += len;
        if (offset == total) wr.imm_data = imm;
    }
    if (peer.post(w.route, w.lane, writes.data(), count, imm)) {
        posted(task, c, count, offset, total);
    }
}

} // namespace hetmesh
