#include "pipeline_internal.hpp"

#include <cstring>

namespace hetmesh {

void prepare_staged(PipelineEngine::State& s, const RuntimeProgram& input, PreparedOp& w,
                    const StagedHopOp& op) {
    w.stage = &op;
    auto& b = w.binding;
    if (op.depends_on_op) {
        const auto& source = input.bindings.at(*op.depends_on_op);
        if (!b.src.data) b.src = source.dst;
        if (!b.source_scales.data) b.source_scales = source.scales;
        if (w.sends() && !b.scales.data) b.scales = source.scales;
    }
    if (op.requires_scale) {
        require(w.local() || !(s.config.staging_slot_bytes % alignof(float)),
                "scaled staging requires FP32-aligned slots");
        require(b.row_width && b.row_width <= SIZE_MAX - 4 && !(b.row_width % 4) &&
                    !(op.total_bytes % (b.row_width + 4)) &&
                    (op.chunk_count == 1 || !(op.chunk_bytes % (b.row_width + 4))),
                "scaled chunks must contain complete aligned INT8 rows");
    }
    if (op.hop_kind == HopKind::CONVERT_PACK || op.hop_kind == HopKind::CONVERT_UNPACK)
        require(b.transform.has_value(), "missing conversion descriptor");
    if (b.transform) {
        require(w.local() || (w.sends() && s.allocation == HM_ALLOC_DEVICE_STAGING),
                "wire conversion requires a device send arena");
        const auto& t = *b.transform;
        require(t.src_format && t.dst_format && !std::strcmp(t.src_format, "contiguous") &&
                    !std::strcmp(t.dst_format, "contiguous"),
                "unsupported transform format");
        auto adapters = s.caps.adapters;
        bool supported = false;
        for (size_t i = 0; i < s.caps.adapter_count; ++i) {
            const auto& a = adapters[i];
            if (a.src_dtype == t.src_dtype && a.dst_dtype == t.dst_dtype &&
                a.has_companion_scale == op.requires_scale)
                supported = true;
        }
        require(supported, "unsupported runtime transform");
    }
    const size_t scale_bytes = op.requires_scale ? op.total_bytes / (b.row_width + 4) * 4 : 0;
    const size_t payload = op.total_bytes - scale_bytes;
    if (w.local() || w.sends()) {
        size_t input_bytes = payload;
        if (b.transform) {
            size_t out_width = b.transform->dst_dtype == HM_DTYPE_INT8 ? 1 : 2;
            size_t in_width = b.transform->src_dtype == HM_DTYPE_FP32 ? 4 : 2;
            require(payload % out_width == 0 && payload / out_width <= SIZE_MAX / in_width &&
                        (w.count == 1 || w.stride % out_width == 0),
                    "invalid transform bounds");
            input_bytes = payload / out_width * in_width;
        }
        slice(b.src, 0, input_bytes);
        if (scale_bytes && !b.transform)
            slice(w.local() ? b.source_scales : b.scales, 0, scale_bytes);
    }
    if (w.local() || !w.sends()) {
        for (const auto& region : op.required_regions) {
            if (region.kind == RegionKind::MIRRORED_HBM)
                require(size_t(region.region_tag - 2) < b.mirrors.size(), "missing mirror binding");
            if (region.kind == RegionKind::COMPANION_SCALE)
                require(op.requires_scale, "missing scale layout");
        }
        slice(b.dst, 0, payload);
        if (scale_bytes) slice(b.scales, 0, scale_bytes);
        for (auto mirror : b.mirrors)
            slice(mirror, 0, payload);
    }
}

void Step::copy(void* dst, const void* src, size_t bytes, HmStream stream, HmCopyKind kind) {
    check_backend(
        s.backend->copy_async(s.context.get(), s.config.device_id, kind, dst, src, bytes, stream),
        "copy_async");
}

void Step::staged_copy(const PreparedOp& w, uint32_t i, std::byte* arena, bool pack) {
    const auto& b = w.binding;
    const auto stream = pack ? s.pack.get() : s.unpack.get();
    size_t length = bytes(w, i), offset = i * w.stride;
    size_t scale_bytes = 0, scale_offset = 0;
    if (w.stage->requires_scale) {
        scale_bytes = length / (b.row_width + 4) * 4;
        scale_offset = offset / (b.row_width + 4) * 4;
        length -= scale_bytes;
        offset -= scale_offset;
    }
    auto* dst = pack ? arena : slice(b.dst, offset, length);
    auto* scales = scale_bytes
                       ? (pack ? arena + length : slice(b.scales, scale_offset, scale_bytes))
                       : nullptr;
    const auto kind = w.local() || s.allocation == HM_ALLOC_DEVICE_STAGING
                          ? HM_COPY_D2D
                          : (pack ? HM_COPY_D2H : HM_COPY_H2D);
    if (b.transform) {
        auto t = *b.transform;
        const size_t width = t.dst_dtype == HM_DTYPE_INT8 ? 1 : 2;
        const size_t input = t.src_dtype == HM_DTYPE_FP32 ? 4 : 2;
        require(!(length % width) && !(offset % width) && w.total <= SIZE_MAX / input,
                "invalid transform chunk");
        t.elements = length / width;
        t.element_offset = 0;
        t.src = slice(b.src, offset / width * input, t.elements * input);
        t.dst = dst;
        t.src_format = "contiguous";
        t.dst_format = "contiguous";
        if (scale_bytes) {
            t.row_width = b.row_width;
            t.row_scales_out = reinterpret_cast<float*>(scales);
            if (t.row_scales_in) {
                t.row_scales_in += scale_offset / 4;
                copy(scales, t.row_scales_in, scale_bytes, stream, HM_COPY_D2D);
            }
        }
        check_backend(s.backend->transform_async(s.context.get(), s.config.device_id, &t, stream),
                      "transform_async");
    } else {
        auto* src = pack || w.local() ? slice(b.src, offset, length) : arena;
        copy(dst, src, length, stream, kind);
        if (scale_bytes) {
            auto* scale_src = w.local() ? slice(b.source_scales, scale_offset, scale_bytes)
                              : pack    ? slice(b.scales, scale_offset, scale_bytes)
                                        : arena + length;
            copy(scales, scale_src, scale_bytes, stream, kind);
        }
    }
    if (!pack) {
        publish(dst, length);
        if (scale_bytes) publish(scales, scale_bytes);
        for (auto mirror : b.mirrors) {
            auto* target = slice(mirror, offset, length);
            copy(target, dst, length, stream, HM_COPY_D2D);
            publish(target, length);
        }
    }
}

void Step::credit(const PreparedOp& w, Chunk& c, Msg type) {
    auto& control = peers.at(w.peer)->control;
    ControlFrame frame{type, w.route.remote_id, seq, {}, c.credit, w.route.remote_epoch};
    if (!deferred.empty() || !control.try_send_frame(frame))
        deferred.emplace_back(&control, std::move(frame));
}

void Step::start(Task& task, uint32_t i) {
    const auto& w = task.op;
    auto& c = task.chunks[i];
    if (w.local() || w.sends())
        schedule_copy(task, i);
    else {
        auto* ptr = s.pools->receive.slot_data(w.peer, *c.slot, w.route.local_id);
        c.credit = {w.id,
                    *c.slot,
                    uint16_t(i),
                    s.next_generation++,
                    reinterpret_cast<uintptr_t>(ptr),
                    s.rx->mr->rkey()};
        credit(w, c, Msg::CREDIT_GRANT);
    }
}

void Step::schedule_copy(Task& task, uint32_t index) {
    const auto& w = task.op;
    auto& c = task.chunks[index];
    c.op = &w;
    c.index = index;
    auto path = w.local() || s.allocation == HM_ALLOC_DEVICE_STAGING
                    ? HM_PATH_D2D
                    : (w.sends() ? HM_PATH_D2H : HM_PATH_H2D);
    size_t length = bytes(w, index);
    if (w.binding.transform && !w.binding.transform->row_scales_in && w.binding.mirrors.empty())
        length = 0;
    s.copies.submit(c.copy, s.caps.async_copy_paths, path, length, [this, &c] { copy_chunk(c); });
}

void Step::copy_chunk(Chunk& c) {
    auto& w = *c.op;
    bool pack = !w.local() && w.sends();
    auto& b = w.binding;
    if (w.local() && !b.transform && !w.stage->requires_scale && b.mirrors.empty()) {
        auto length = bytes(w, c.index);
        c.event =
            s.ipc.copy_d2d_async(slice(b.dst, c.index * w.stride, length),
                                 slice(b.src, c.index * w.stride, length), length, s.unpack.get());
        return;
    }
    auto* ptr = w.local() ? nullptr
                          : (pack ? s.pools->send : s.pools->receive)
                                .slot_data(w.peer, *c.slot, w.route.local_id);
    if (w.tile)
        tile_copy(w, c.index, ptr, pack);
    else
        staged_copy(w, c.index, ptr, pack);
    record(c, pack ? s.pack.get() : s.unpack.get());
}

} // namespace hetmesh
