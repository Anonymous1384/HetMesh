"""Freeze the transfer representation and provide CPU reference conversions."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import lcm

import numpy as np

from ..contract import (
    AdapterSpec,
    ClusterTopology,
    ConversionSite,
    DispatchRecord,
    ElementarySlice,
    LogicalDemand,
)


def _common_adapter(gpus, spec) -> AdapterSpec | None:
    """Combine constraints for the first common implementation in declaration order."""
    candidates = []
    for gpu in gpus:
        matches = {}
        for a in gpu.capability.transformation.adapters:
            if (a.src_dtype, a.dst_dtype, a.src_format, a.dst_format) == spec:
                matches.setdefault((a.name, a.companion_scale_dtype), a)
        candidates.append(matches)
    for key, first in candidates[0].items():
        if all(key in choices for choices in candidates):
            group = [choices[key] for choices in candidates]
            return replace(
                first,
                throughput_gbps=min(a.throughput_gbps for a in group),
                alignment_elements=lcm(*(a.alignment_elements for a in group)),
                requires_reduction_axis_complete=any(
                    a.requires_reduction_axis_complete for a in group
                ),
            )
    return None


def _check_reduction(demand, complete, shape):
    for piece in demand.slices:
        axis = piece.reduction_axis
        if axis is None:
            raise ValueError("adapter requires a reduction_axis")
        if complete is not None:
            if not all(complete.get(rank) is True for rank in demand.sources):
                raise ValueError("split or unverified source reduction axis")
        elif shape is not None and isinstance(piece, ElementarySlice):
            if (
                len(shape) != len(piece.global_box)
                or any(
                    view.extents[axis] != shape[axis] or view.local_offsets[axis] != 0
                    for view in piece.source_views
                )
                or piece.global_box[axis][0] != 0
            ):
                raise ValueError("split reduction axis")
        else:
            raise ValueError(
                "reduction completeness requires complete_reduction_sources or src_global_shape"
            )


def _rows(piece: ElementarySlice | DispatchRecord) -> int:
    if isinstance(piece, DispatchRecord) or piece.reduction_axis is None:
        raise ValueError("companion scales require a layout with a known row extent")
    return piece.element_count // piece.source_views[0].extents[piece.reduction_axis]


def _payload(piece: ElementarySlice | DispatchRecord, converted: bool) -> int:
    if isinstance(piece, DispatchRecord):
        if not converted:
            return piece.payload_bytes
        elements, remainder = divmod(piece.payload_bytes, piece.src_dtype.itemsize)
        if remainder:
            raise ValueError("dispatch payload must contain whole source elements")
    else:
        elements = piece.element_count
    return elements * (piece.dst_dtype if converted else piece.src_dtype).itemsize


def _slice_wire_bytes(demand: LogicalDemand) -> tuple[int, ...]:
    """Recover the common scale width from the frozen wire volume and exact row counts."""
    sender = demand.conversion_site is ConversionSite.SENDER
    sizes = tuple(_payload(piece, sender) for piece in demand.slices)
    extra = demand.wire_bytes - sum(sizes)
    if not extra:
        return sizes
    if sender and extra > 0:
        rows = tuple(_rows(piece) for piece in demand.slices)
        width, remainder = divmod(extra, sum(rows))
        if not remainder and width in (1, 2, 4):
            return tuple(size + n * width for size, n in zip(sizes, rows))
    raise ValueError("slice sizes do not match frozen wire bytes")


def resolve_demand_conversion(
    demand: LogicalDemand,
    topology: ClusterTopology,
    *,
    complete_reduction_sources: Mapping[int, bool] | None = None,
    src_global_shape: tuple[int, ...] | None = None,
) -> LogicalDemand:
    """Place one common adapter on all eligible roots or all receivers."""
    specs = {(s.src_dtype, s.dst_dtype, s.src_format, s.dst_format) for s in demand.slices}
    if len(specs) != 1:
        raise ValueError("incompatible conversion specifications in a demand")
    spec = specs.pop()
    src, dst, src_format, dst_format = spec
    if src == dst and src_format == dst_format:
        return demand

    tx = _common_adapter([topology.gpu(i) for i in demand.sources], spec)
    rx = _common_adapter([topology.gpu(i) for i in demand.targets], spec)
    if not tx and not rx:
        raise ValueError(f"no common adapter for demand {demand.demand_id}")
    sender = tx is not None and (
        rx is None
        or src.itemsize > dst.itemsize
        or (
            src.itemsize == dst.itemsize
            and tx.throughput_gbps * len(demand.targets) >= rx.throughput_gbps
        )
    )
    adapter = tx if sender else rx
    if adapter.requires_reduction_axis_complete:
        _check_reduction(demand, complete_reduction_sources, src_global_shape)

    source_bytes = sum(_payload(s, False) for s in demand.slices)
    converted_bytes = sum(_payload(s, True) for s in demand.slices)
    if not source_bytes:
        raise ValueError("empty conversion payload")
    if sender and adapter.companion_scale_dtype is not None:
        converted_bytes += (
            sum(_rows(s) for s in demand.slices) * adapter.companion_scale_dtype.itemsize
        )
    wire_bytes = converted_bytes if sender else source_bytes
    element_size = dst.itemsize if sender else src.itemsize
    return replace(
        demand,
        conversion_site=ConversionSite.SENDER if sender else ConversionSite.RECEIVER,
        adapter_name=adapter.name,
        alignment_unit=lcm(demand.alignment_unit, adapter.alignment_elements * element_size),
        wire_bytes=wire_bytes,
        pre_conversion_ratio=source_bytes / wire_bytes,
    )


def resolve_conversions(
    demands: Sequence[LogicalDemand], topology: ClusterTopology, **kwargs
) -> tuple[LogicalDemand, ...]:
    return tuple(resolve_demand_conversion(d, topology, **kwargs) for d in demands)


def cast_fp32_to_bf16_trunc(array: np.ndarray) -> np.ndarray:
    """Truncate the low 16 significand bits without rounding."""
    if array.dtype != np.float32:
        raise TypeError("expected float32 input")
    return (array.view(np.uint32) >> 16).astype(np.uint16)


def cast_fp16_to_bf16_trunc(array: np.ndarray) -> np.ndarray:
    if array.dtype not in (np.float16, np.uint16):
        raise TypeError("expected float16 or uint16 input")
    return cast_fp32_to_bf16_trunc(array.view(np.float16).astype(np.float32))


def _matrix(bits: np.ndarray) -> np.ndarray:
    if bits.dtype != np.uint16 or bits.ndim != 2 or not bits.shape[1]:
        raise ValueError("expected a uint16 BF16 matrix with nonempty rows")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def compute_row_scales_fp32(bf16_bits: np.ndarray) -> np.ndarray:
    return np.max(np.abs(_matrix(bf16_bits)), axis=1) / np.float32(127)


def quantize_bf16_to_int8_per_row(bf16_bits: np.ndarray, row_scales: np.ndarray) -> np.ndarray:
    values = _matrix(bf16_bits)
    if row_scales.shape != (len(values),):
        raise ValueError("expected one scale per row")
    scales = row_scales[:, None]
    valid = np.isfinite(values) & np.isfinite(scales) & (scales != 0)
    ratios = np.zeros_like(values)
    with np.errstate(over="ignore"):
        np.divide(values, scales, out=ratios, where=valid)
    return np.clip(np.rint(ratios), -127, 127).astype(np.int8)
