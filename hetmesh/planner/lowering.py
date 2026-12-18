"""Lower tensor layouts and content-driven dispatches before conversion planning."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise, product
from math import lcm, prod

from ..contract import (
    Box,
    ConversionSite,
    DispatchRecord,
    ElementarySlice,
    LogicalDemand,
    TensorPlacement,
    TensorView,
)
from ..contract.capability import _integer, _require


def _views(
    placement: TensorPlacement, cell: Box, extents: tuple[int, ...]
) -> tuple[TensorView, ...]:
    views = []
    for rank, box in placement.rank_boxes:
        if all(lo <= start and end <= hi for (lo, hi), (start, end) in zip(box, cell)):
            offsets = tuple(start - lo for (lo, _), (start, _) in zip(box, cell))
            views.append(
                TensorView(rank, offsets, extents, placement.dtype, placement.memory_format)
            )
    return tuple(sorted(views, key=lambda view: view.rank))


def partition_elementary_slices(
    src_placement: TensorPlacement,
    dst_placement: TensorPlacement,
) -> tuple[ElementarySlice, ...]:
    """Intersect both layouts on the common grid of all box boundaries."""
    src, dst = src_placement, dst_placement
    _require(src, TensorPlacement, "src_placement")
    _require(dst, TensorPlacement, "dst_placement")
    if src.global_shape != dst.global_shape:
        raise ValueError("source and destination shape mismatch")
    axis = src.reduction_axis if src.reduction_axis is not None else dst.reduction_axis
    if dst.reduction_axis is not None and axis != dst.reduction_axis:
        raise ValueError("incompatible reduction axes")

    boxes = src.rank_boxes + dst.rank_boxes
    intervals = []
    for dim in range(len(src.global_shape)):
        points = {point for _, box in boxes for point in box[dim]}
        intervals.append(pairwise(sorted(points)))

    result = []
    for cell in product(*intervals):
        extents = tuple(end - start for start, end in cell)
        targets = _views(dst, cell, extents)
        if not targets:
            continue
        sources = _views(src, cell, extents)
        if not sources:
            raise ValueError(f"uncovered destination cell {cell}")
        result.append(
            ElementarySlice(
                cell,
                tuple(v.rank for v in sources),
                tuple(v.rank for v in targets),
                sources,
                targets,
                prod(extents),
                src.dtype,
                dst.dtype,
                src.memory_format,
                dst.memory_format,
                axis,
            )
        )
    return tuple(result)


def _coalesce(
    pieces: Iterable[ElementarySlice | DispatchRecord],
    alignment_unit: int,
) -> tuple[LogicalDemand, ...]:
    groups = defaultdict(list)
    for piece in pieces:
        if isinstance(piece, DispatchRecord):
            if piece.payload_bytes == 0:
                continue
            sources, targets = (piece.source_rank,), piece.target_ranks
            alignment = piece.alignment_bytes
        else:
            sources, targets = piece.sources, piece.targets
            alignment = 1
        key = (
            sources,
            targets,
            piece.src_dtype.name,
            piece.dst_dtype.name,
            piece.src_format,
            piece.dst_format,
            alignment,
        )
        groups[key].append(piece)

    demands = []
    for demand_id, key in enumerate(sorted(groups)):
        sources, targets, *_, alignment = key
        slices = tuple(groups[key])
        wire_bytes = sum(
            (
                s.payload_bytes
                if isinstance(s, DispatchRecord)
                else s.element_count * s.src_dtype.itemsize
            )
            for s in slices
        )
        demands.append(
            LogicalDemand(
                demand_id,
                sources,
                targets,
                wire_bytes,
                lcm(alignment_unit, alignment),
                ConversionSite.NONE,
                None,
                slices,
            )
        )
    return tuple(demands)


def lower_layout_demands(
    src_placement: TensorPlacement,
    dst_placement: TensorPlacement,
    *,
    alignment_unit: int = 1,
) -> tuple[LogicalDemand, ...]:
    """Count source bytes once per cell, irrespective of fanout."""
    _integer(alignment_unit, "alignment_unit", 1)
    return _coalesce(partition_elementary_slices(src_placement, dst_placement), alignment_unit)


def lower_dispatch_demands(
    records: Sequence[DispatchRecord],
    *,
    alignment_unit: int = 1,
) -> tuple[LogicalDemand, ...]:
    """Preserve record order and the correspondence between targets and offsets."""
    _integer(alignment_unit, "alignment_unit", 1)
    _require(records, Sequence, "records")
    for record in records:
        _require(record, DispatchRecord, "record")
    return _coalesce(records, alignment_unit)
