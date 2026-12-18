"""Immutable tensor placements, dispatches, and logical transfers."""

from dataclasses import dataclass
from enum import Enum, auto
from itertools import product
from math import prod

from .capability import DType, _integer, _items, _name, _positive, _require

Box = tuple[tuple[int, int], ...]


def _dimensions(values: tuple[int, ...], name: str, minimum: int = 1) -> None:
    _items(values, int, name, nonempty=True)
    for value in values:
        _integer(value, name, minimum)


def _ranks(values: tuple[int, ...], name: str) -> None:
    _dimensions(values, name, 0)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate rank in {name}")


def _extents(box: Box) -> tuple[int, ...]:
    _items(box, tuple, "box", nonempty=True)
    for start, end in box:
        _integer(start, "start")
        _integer(end, "end", start + 1)
    return tuple(end - start for start, end in box)


def _axis(axis: int | None, ndim: int) -> None:
    if axis is not None:
        _integer(axis, "reduction_axis")
        if axis >= ndim:
            raise ValueError("reduction_axis is outside the tensor dimensions")


@dataclass(frozen=True)
class ShardSpec:
    dim: int
    num_shards: int

    def __post_init__(self):
        _integer(self.dim, "dim")
        _integer(self.num_shards, "num_shards", 1)


@dataclass(frozen=True)
class TensorPlacement:
    global_shape: tuple[int, ...]
    rank_boxes: tuple[tuple[int, Box], ...]
    dtype: DType
    memory_format: str = "contiguous"
    reduction_axis: int | None = None

    def __post_init__(self):
        _dimensions(self.global_shape, "global_shape")
        _require(self.dtype, DType, "dtype")
        _name(self.memory_format, "memory_format")
        _axis(self.reduction_axis, len(self.global_shape))
        _items(self.rank_boxes, tuple, "rank_boxes")
        _ranks(tuple(rank for rank, _ in self.rank_boxes), "rank_boxes")
        for rank, box in self.rank_boxes:
            _extents(box)
            if len(box) != len(self.global_shape):
                raise ValueError(f"rank {rank} box dimension count differs from global_shape")
            if any(end > size for (_, end), size in zip(box, self.global_shape)):
                raise ValueError(f"rank {rank} box exceeds global_shape")

    @classmethod
    def from_sharding(
        cls,
        global_shape: tuple[int, ...],
        shards: tuple[ShardSpec, ...],
        rank_groups: tuple[tuple[int, ...], ...],
        dtype: DType,
        memory_format: str = "contiguous",
        reduction_axis: int | None = None,
    ) -> "TensorPlacement":
        """Replicate a Cartesian grid, varying the last listed shard fastest."""
        _dimensions(global_shape, "global_shape")
        _items(shards, ShardSpec, "shards")
        _items(rank_groups, tuple, "rank_groups", nonempty=True)
        if len({s.dim for s in shards}) != len(shards):
            raise ValueError("duplicate sharded dimension")
        for shard in shards:
            if shard.dim >= len(global_shape):
                raise ValueError("sharded dimension is outside global_shape")
            if shard.num_shards > global_shape[shard.dim]:
                raise ValueError("partition would produce an empty shard")

        count = prod(s.num_shards for s in shards)
        if any(len(group) != count for group in rank_groups):
            raise ValueError(f"each rank group must contain {count} ranks")

        # Give one extra element to each of the first remainder shards.
        boxes = []
        for indices in product(*(range(s.num_shards) for s in shards)):
            box = [(0, size) for size in global_shape]
            for spec, index in zip(shards, indices):
                size, remainder = divmod(global_shape[spec.dim], spec.num_shards)
                start = index * size + min(index, remainder)
                box[spec.dim] = (start, start + size + (index < remainder))
            boxes.append(tuple(box))
        rank_boxes = tuple(pair for group in rank_groups for pair in zip(group, boxes))
        return cls(global_shape, rank_boxes, dtype, memory_format, reduction_axis)


@dataclass(frozen=True)
class TensorView:
    rank: int
    local_offsets: tuple[int, ...]
    extents: tuple[int, ...]
    dtype: DType
    memory_format: str

    def __post_init__(self):
        _integer(self.rank, "rank")
        _dimensions(self.local_offsets, "local_offsets", 0)
        _dimensions(self.extents, "extents")
        if len(self.local_offsets) != len(self.extents):
            raise ValueError("local_offsets and extents must have the same length")
        _require(self.dtype, DType, "dtype")
        _name(self.memory_format, "memory_format")


def _formats(src_dtype: DType, dst_dtype: DType, src_format: str, dst_format: str) -> None:
    _require(src_dtype, DType, "src_dtype")
    _require(dst_dtype, DType, "dst_dtype")
    _name(src_format, "src_format")
    _name(dst_format, "dst_format")


@dataclass(frozen=True)
class ElementarySlice:
    global_box: Box
    sources: tuple[int, ...]
    targets: tuple[int, ...]
    source_views: tuple[TensorView, ...]
    target_views: tuple[TensorView, ...]
    element_count: int
    src_dtype: DType
    dst_dtype: DType
    src_format: str
    dst_format: str
    reduction_axis: int | None = None

    def __post_init__(self):
        extents = _extents(self.global_box)
        _integer(self.element_count, "element_count", 1)
        if self.element_count != prod(extents):
            raise ValueError("element_count does not match global_box")
        _axis(self.reduction_axis, len(extents))
        _formats(self.src_dtype, self.dst_dtype, self.src_format, self.dst_format)
        for ranks, views, dtype, fmt in (
            (self.sources, self.source_views, self.src_dtype, self.src_format),
            (self.targets, self.target_views, self.dst_dtype, self.dst_format),
        ):
            _ranks(ranks, "slice ranks")
            _items(views, TensorView, "views")
            if tuple(view.rank for view in views) != ranks:
                raise ValueError("view ranks do not match slice ranks")
            if any((v.extents, v.dtype, v.memory_format) != (extents, dtype, fmt) for v in views):
                raise ValueError("view shape or representation does not match slice")


@dataclass(frozen=True)
class DispatchRecord:
    source_rank: int
    target_ranks: tuple[int, ...]
    source_offset_bytes: int
    target_offsets_bytes: tuple[int, ...]
    payload_bytes: int
    src_dtype: DType
    dst_dtype: DType
    alignment_bytes: int = 1
    src_format: str = "contiguous"
    dst_format: str = "contiguous"
    reduction_axis: int | None = None

    def __post_init__(self):
        _integer(self.source_rank, "source_rank")
        _ranks(self.target_ranks, "target_ranks")
        _integer(self.source_offset_bytes, "source_offset_bytes")
        _dimensions(self.target_offsets_bytes, "target_offsets_bytes", 0)
        if len(self.target_ranks) != len(self.target_offsets_bytes):
            raise ValueError("target_offsets_bytes must contain one offset per target")
        _integer(self.payload_bytes, "payload_bytes")
        _integer(self.alignment_bytes, "alignment_bytes", 1)
        _formats(self.src_dtype, self.dst_dtype, self.src_format, self.dst_format)
        if self.reduction_axis is not None:
            _integer(self.reduction_axis, "reduction_axis")


class ConversionSite(Enum):
    NONE = auto()
    SENDER = auto()
    RECEIVER = auto()


@dataclass(frozen=True)
class LogicalDemand:
    demand_id: int
    sources: tuple[int, ...]
    targets: tuple[int, ...]
    wire_bytes: int
    alignment_unit: int
    conversion_site: ConversionSite
    adapter_name: str | None
    slices: tuple[ElementarySlice | DispatchRecord, ...]
    pre_conversion_ratio: float = 1.0

    def __post_init__(self):
        _integer(self.demand_id, "demand_id")
        _ranks(self.sources, "sources")
        _ranks(self.targets, "targets")
        _integer(self.wire_bytes, "wire_bytes", 1)
        _integer(self.alignment_unit, "alignment_unit", 1)
        _require(self.conversion_site, ConversionSite, "conversion_site")
        if self.adapter_name is not None:
            _name(self.adapter_name, "adapter_name")
        _require(self.slices, tuple, "slices")
        if not self.slices or not all(
            isinstance(s, (ElementarySlice, DispatchRecord)) for s in self.slices
        ):
            raise ValueError("slices must contain elementary slices or dispatch records")
        _positive(self.pre_conversion_ratio, "pre_conversion_ratio")
