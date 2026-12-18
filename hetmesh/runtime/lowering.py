"""Project a frozen delivery plan onto rank-local operations in wire order."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import count

from ..contract import (
    AdmissionPolicy, BufferKind, ConversionSite, DType, ElementarySlice,
    Hop, HopKind, PhysicalPlan, SliceRange,
)
from ..contract.capability import _integer


class PrimitiveKind(Enum):
    REGISTERED_WRITE = auto()
    STAGED_TRANSFER = auto()
    TILED_TRANSFER = auto()


class RegionKind(str, Enum):
    PAYLOAD = "payload"
    COMPANION_SCALE = "companion_scale"
    MIRRORED_HBM = "mirrored_hbm"


@dataclass(frozen=True)
class RegionRequirement:
    route_id: int
    chunk_idx: int
    kind: RegionKind
    region_tag: int


@dataclass(frozen=True)
class CopyRectSpec:
    src_offset: int
    dst_offset: int
    width: int
    height: int
    src_pitch: int
    dst_pitch: int


@dataclass(frozen=True)
class RankOp:
    op_id: int
    primitive: PrimitiveKind
    route_id: int
    demand_id: int
    direction: str
    peer_gpu: int
    lane_id: int
    hop_kind: HopKind
    phase: int
    edge_id: int
    total_bytes: int
    chunk_bytes: int
    chunk_count: int
    fanout_readers: int = 1
    requires_scale: bool = False
    row_width: int = 0
    adapter_name: str | None = None
    depends_on_op: int | None = None
    required_regions: tuple[RegionRequirement, ...] = ()
    tile_bytes: int = 0
    wr_chunk_bytes: int = 0
    pipeline_depth: int = 1
    rects: tuple[CopyRectSpec, ...] = ()
    slice_ranges: tuple[SliceRange, ...] = ()


@dataclass(frozen=True)
class LocalTransfer:
    route_id: int
    root_rank: int
    target_ranks: tuple[int, ...]
    hop_kind: HopKind
    before_transport: bool


@dataclass(frozen=True)
class RankProgram:
    snapshot_id: str
    rank: int
    admission_policy: AdmissionPolicy
    window_size: int | None
    ops: tuple[RankOp, ...]
    local_fanouts: tuple[LocalTransfer, ...]
    route_ids: tuple[int, ...]
    grant_lead: int = 0


def _shapes(plan):
    # The union of the views reconstructs each contiguous shard's local shape.
    shapes = {}
    for demand in plan.demands:
        for piece in demand.slices:
            if not isinstance(piece, ElementarySlice):
                continue
            for side, views in enumerate((piece.source_views, piece.target_views)):
                for v in views:
                    end = tuple(i + n for i, n in zip(v.local_offsets, v.extents))
                    key = side, v.rank
                    shapes[key] = tuple(map(max, shapes.get(key, end), end))
    return shapes


def _row_address(view, shape, row, col):
    address = col + view.local_offsets[-1]
    stride = shape[-1]
    for axis in range(len(shape) - 2, -1, -1):
        row, index = divmod(row, view.extents[axis])
        address += (index + view.local_offsets[axis]) * stride
        stride *= shape[axis]
    return address * view.dtype.itemsize


def _tiles(demand, route, hop, shapes, limit):
    """Cut the packed wire stream, preserving both physical row pitches."""
    rects, ranges = [], []
    used = 0
    for part in route.slice_ranges:
        piece = demand.slices[part.slice_index]
        if (
            not isinstance(piece, ElementarySlice)
            or piece.src_format != "contiguous"
            or piece.dst_format != "contiguous"
        ):
            raise ValueError("tiled transfers require contiguous tensor layouts")
        src = next((v for v in piece.source_views if v.rank == hop.src_gpu), None)
        dst = next((v for v in piece.target_views if v.rank == hop.dst_gpu), None)
        if src is None or dst is None:
            raise ValueError("tile endpoints require matching tensor views")
        a, b = shapes[0, src.rank], shapes[1, dst.rank]
        size = piece.src_dtype.itemsize
        width = src.extents[-1] * size
        if limit % size:
            raise ValueError("tile size must align to elements")
        cursor, left = part.byte_offset, part.byte_length
        while left:
            row, col = divmod(cursor, width)
            length = min(limit - used, left, width - col)
            rect = CopyRectSpec(
                _row_address(src, a, row, col // size),
                _row_address(dst, b, row, col // size),
                length,
                1,
                a[-1] * size,
                b[-1] * size,
            )
            prev = rects[-1] if rects else None
            if (
                prev
                and prev.width == length
                and prev.src_pitch == rect.src_pitch
                and prev.dst_pitch == rect.dst_pitch
                and prev.src_offset + prev.height * prev.src_pitch == rect.src_offset
                and prev.dst_offset + prev.height * prev.dst_pitch == rect.dst_offset
            ):
                rects[-1] = replace(prev, height=prev.height + 1)
            else:
                rects.append(rect)
            if (
                ranges
                and ranges[-1].slice_index == part.slice_index
                and ranges[-1].byte_offset + ranges[-1].byte_length == cursor
            ):
                ranges[-1] = replace(ranges[-1], byte_length=ranges[-1].byte_length + length)
            else:
                ranges.append(SliceRange(part.slice_index, cursor, length))
            used += length
            cursor += length
            left -= length
            if used == limit:
                yield used, tuple(rects), tuple(ranges)
                used, rects, ranges = 0, [], []
    if used:
        yield used, tuple(rects), tuple(ranges)


def _tile_runs(demand, route, hop, shapes, limit):
    """Group tiles whose source and destination offsets both advance by one tile."""
    template = ()
    count = 0
    ranges = []
    for length, rects, parts in _tiles(demand, route, hop, shapes, limit):
        delta = count * limit
        if count and (
            length != limit
            or count == 2048
            or len(template) != len(rects)
            or any(
                replace(r, src_offset=r.src_offset + delta, dst_offset=r.dst_offset + delta) != next_rect
                for r, next_rect in zip(template, rects)
            )
        ):
            yield count * limit, template, tuple(ranges)
            count, ranges = 0, []
        if not count:
            template = rects
        count += 1
        ranges.extend(parts)
    if count:
        yield (count - 1) * limit + length, template, tuple(ranges)


def _wire(demand, ranges, row_widths):
    sender = demand.conversion_site is ConversionSite.SENDER
    first = demand.slices[0]
    dtype = first.dst_dtype if sender else first.src_dtype
    elements = []
    for piece in demand.slices:
        if isinstance(piece, ElementarySlice):
            elements.append(piece.element_count)
        else:
            if piece.payload_bytes % piece.src_dtype.itemsize:
                raise ValueError("dispatch contains a partial element")
            elements.append(piece.payload_bytes // piece.src_dtype.itemsize)
    extra = demand.wire_bytes - sum(elements) * dtype.itemsize
    receive_scale = (
        demand.conversion_site is ConversionSite.RECEIVER
        and first.dst_dtype is DType.INT8
        and (demand.adapter_name == "bf16_to_int8_per_row" or demand.demand_id in row_widths)
    )
    width = 0
    if extra or receive_scale:
        if extra and (not sender or dtype is not DType.INT8):
            raise ValueError("invalid companion scale representation")
        widths = set()
        if demand.demand_id in row_widths:
            widths.add(row_widths[demand.demand_id])
        for piece in demand.slices:
            if isinstance(piece, ElementarySlice):
                if piece.reduction_axis != len(piece.global_box) - 1:
                    raise ValueError("per-row conversion requires a contiguous last axis")
                widths.add(piece.source_views[0].extents[-1])
        if len(widths) != 1:
            raise ValueError("ambiguous companion scale row width")
        width = widths.pop()
        _integer(width, "row width", 1)
        if width % 4 or any(n % width for n in elements):
            raise ValueError("scaled INT8 rows require FP32 alignment")
    row = width or 1
    unit = row * dtype.itemsize + (4 if extra else 0)
    out_unit = row * first.dst_dtype.itemsize + (4 if receive_scale else 0)
    sizes = [n // row * unit for n in elements]
    if sum(sizes) != demand.wire_bytes:
        raise ValueError("inconsistent companion FP32 volume")
    for r in ranges:
        if (
            r.slice_index >= len(sizes)
            or r.byte_offset + r.byte_length > sizes[r.slice_index]
            or r.byte_offset % unit
            or r.byte_length % unit
        ):
            raise ValueError("slice range exceeds its slice or splits an element or scale row")
    return width, unit, out_unit


def _hops(tree, demand):
    """A receive conversion consumes the completed wire chunk locally."""
    hops = list(tree.hops)
    if demand.conversion_site is ConversionSite.RECEIVER:
        explicit = {h.dst_gpu for h in hops if h.kind is HopKind.CONVERT_UNPACK}
        for rank in tree.target_gpus:
            if rank not in explicit:
                hops.append(Hop(rank, rank, HopKind.CONVERT_UNPACK, BufferKind.GPU_STAGING, BufferKind.TENSOR))
    elif demand.conversion_site is ConversionSite.SENDER:
        roots = [h for h in hops if h.src_gpu == tree.root_gpu]
        if not any(h.kind is HopKind.CONVERT_PACK for h in roots) and (
            len(roots) != 1 or roots[0].kind is not HopKind.FABRIC_RDMA
        ):
            g = tree.root_gpu
            hops.insert(0, Hop(g, g, HopKind.CONVERT_PACK, BufferKind.TENSOR, BufferKind.GPU_STAGING))
    return hops


def _regions(route, chunks, scaled, mirrors):
    kinds = [(RegionKind.PAYLOAD, 0)]
    if scaled:
        kinds.append((RegionKind.COMPANION_SCALE, 1))
    kinds.extend((RegionKind.MIRRORED_HBM, i + 2) for i in range(mirrors))
    return tuple(RegionRequirement(route, i, k, tag) for i in range(chunks) for k, tag in kinds)


def _schedule(plan):
    edges = {}
    for order in plan.orders:
        for entry in order.entries:
            for index in entry.routed_slice_indices:
                key = index, entry.src_gpu, entry.dst_gpu
                value = entry.phase, entry.edge_id
                if edges.setdefault(key, value) != value:
                    raise ValueError("conflicting endpoint schedules")
    return edges


def lower_plan_to_program(
    plan: PhysicalPlan,
    rank: int,
    *,
    primitive=PrimitiveKind.STAGED_TRANSFER,
    chunk_bytes=16 << 20,
    tile_bytes=7 << 20,
    wr_chunk_bytes=1 << 20,
    pipeline_depth=4,
    qp_lanes_per_peer=1,
    grant_lead=0,
    mirrored_hbm_regions=0,
    row_widths=None,
    local_shapes=None,
) -> RankProgram:
    """Assign IDs before projection so absent routes never shift a peer's IDs."""
    _integer(rank, "rank")
    for name, n in (
        ("chunk_bytes", chunk_bytes),
        ("tile_bytes", tile_bytes),
        ("wr_chunk_bytes", wr_chunk_bytes),
        ("pipeline_depth", pipeline_depth),
        ("qp_lanes_per_peer", qp_lanes_per_peer),
    ):
        _integer(n, name, 1)
    _integer(grant_lead, "grant_lead")
    _integer(mirrored_hbm_regions, "mirrored_hbm_regions")
    if not isinstance(primitive, PrimitiveKind):
        raise TypeError("invalid primitive")
    if wr_chunk_bytes > tile_bytes or qp_lanes_per_peer > 65536 or mirrored_hbm_regions > 65534:
        raise ValueError("invalid write, lane or mirror geometry")
    demands = {d.demand_id: d for d in plan.demands}
    edges = _schedule(plan)
    extra_edge = max((e for _, e in edges.values()), default=-1) + 1
    shapes = local_shapes
    if primitive is PrimitiveKind.TILED_TRANSFER and shapes is None:
        shapes = _shapes(plan)
    order = next((o for o in plan.orders if o.gpu_id == rank), None)
    ops, forwards, touched = [], [], []
    ids = count()
    for rid, route in enumerate(plan.routes):
        tree = route.tree
        demand = demands[route.demand_id]
        total = route.assigned_bytes
        width, unit, out_unit = _wire(demand, route.slice_ranges, row_widths or {})
        fabric = HopKind.FABRIC_RDMA
        staged = primitive is PrimitiveKind.STAGED_TRANSFER
        if not tree.hops and rank == tree.root_gpu:
            touched.append(rid)
        if not staged and (
            demand.conversion_site is not ConversionSite.NONE
            or any(s.src_dtype != s.dst_dtype or s.src_format != s.dst_format for s in demand.slices)
            or any(h.kind is not fabric for h in tree.hops)
        ):
            raise ValueError("direct and tiled primitives require unconverted fabric paths")
        # Use the same number of complete rows on either side of a conversion.
        span = max(unit, out_unit) if demand.conversion_site is ConversionSite.RECEIVER else unit
        chunk = min(total, chunk_bytes // span * unit) if staged else total
        if not chunk:
            raise ValueError("chunk cannot hold a complete element or scale row")
        chunks = (total + chunk - 1) // chunk
        if chunks > 2048:
            raise ValueError("too many chunks for immediate tag")

        def schedule(h):
            # Same-node transfers are absent from the inter-node coloring.
            return edges.get((rid, h.src_gpu, h.dst_gpu), (0, extra_edge + rid))

        incoming = {}
        groups = defaultdict(list)
        hops = _hops(tree, demand)
        downstream = {}
        for h in reversed(hops):
            if h.kind is fabric:
                downstream[h.src_gpu] = schedule(h)
            elif h.dst_gpu in downstream:
                downstream[h.src_gpu] = downstream[h.dst_gpu]
        for hop in hops:
            src, dst = hop.src_gpu, hop.dst_gpu
            parent = incoming.get(src)
            phase, edge = schedule(hop)
            if hop.kind is not fabric:
                if parent is not None:
                    phase, edge = parent[1:]
                else:
                    phase, edge = downstream.get(dst, (phase, edge))
                if hop.kind in (HopKind.LOCAL_RELAY, HopKind.LOCAL_FANOUT):
                    before = dst in downstream
                    if rank == src == tree.root_gpu and demand.conversion_site is ConversionSite.SENDER:
                        before = False
                    if rank == dst and demand.conversion_site is ConversionSite.RECEIVER:
                        before = True
                    groups[src, hop.kind, before].append(dst)
            parts = (
                _tile_runs(demand, route, hop, shapes, tile_bytes)
                if primitive is PrimitiveKind.TILED_TRANSFER
                else ((total, (), route.slice_ranges),)
            )
            for length, rectangles, ranges in parts:
                op_id = next(ids)
                incoming[dst] = (op_id, phase, edge)
                if rank not in (src, dst):
                    continue
                if not touched or touched[-1] != rid:
                    touched.append(rid)
                direction = "local" if hop.kind is not fabric else "send" if src == rank else "receive"
                adapter = None
                unpack = hop.kind is HopKind.CONVERT_UNPACK
                if (
                    unpack
                    or hop.kind is HopKind.CONVERT_PACK
                    or (
                        rank == src == tree.root_gpu
                        and parent is None
                        and demand.conversion_site is ConversionSite.SENDER
                    )
                ):
                    adapter = demand.adapter_name
                scaled = width if unpack or demand.conversion_site is ConversionSite.SENDER else 0
                op_chunk = chunk
                if unpack:
                    length = length // unit * out_unit
                    op_chunk = chunk // unit * out_unit
                ops.append(
                    RankOp(
                        op_id, primitive, rid, route.demand_id,
                        direction, dst if rank == src else src,
                        edge % qp_lanes_per_peer, hop.kind, phase, edge,
                        length,
                        op_chunk if staged else min(length, tile_bytes) if rectangles else length,
                        (length + tile_bytes - 1) // tile_bytes if rectangles else chunks,
                        requires_scale=bool(scaled),
                        row_width=scaled,
                        adapter_name=adapter,
                        depends_on_op=parent[0] if parent and rank == src and staged else None,
                        tile_bytes=tile_bytes if rectangles else 0,
                        wr_chunk_bytes=wr_chunk_bytes if rectangles else 0,
                        pipeline_depth=pipeline_depth,
                        rects=rectangles,
                        slice_ranges=ranges,
                    )
                )
        for (src, kind, before), targets in groups.items():
            if rank == src or rank in targets:
                forwards.append(LocalTransfer(rid, src, tuple(targets), kind, before))
    readers = Counter(op.depends_on_op for op in ops)
    result = []
    for op in sorted(ops, key=lambda o: (o.phase, o.edge_id, o.op_id)):
        regions = ()
        if op.direction != "send" and not readers[op.op_id]:
            regions = _regions(op.route_id, op.chunk_count, op.requires_scale, mirrored_hbm_regions)
        result.append(replace(op, fanout_readers=max(1, readers[op.op_id]), required_regions=regions))
    return RankProgram(
        plan.snapshot_id,
        rank,
        order.admission_policy if order else AdmissionPolicy.UNCONSTRAINED,
        order.window_size if order else None,
        tuple(result),
        tuple(forwards),
        tuple(touched),
        grant_lead,
    )
