"""Exact geometry and byte accounting for layout and dispatch lowering."""

from dataclasses import replace
from itertools import product
from math import prod

import pytest

from hetmesh.contract import ConversionSite, DType, DispatchRecord, ShardSpec, TensorPlacement
from hetmesh.planner import (
    lower_dispatch_demands,
    lower_layout_demands,
    partition_elementary_slices,
)


def placement(shape, dimension, count, first, replicas=1, dtype=DType.BF16):
    groups = tuple(
        tuple(range(start, start + count))
        for start in range(first, first + replicas * count, count)
    )
    return TensorPlacement.from_sharding(shape, (ShardSpec(dimension, count),), groups, dtype)


@pytest.mark.parametrize("dp", [32, 8], ids=["DP32", "DP8"])
@pytest.mark.parametrize("reverse", [False, True], ids=["to_SP8", "from_SP8"])
def test_data_and_sequence_parallel(dp, reverse):
    shape = (64, 128, 3)
    data = placement(shape, 0, dp, 0)
    sequence = placement(shape, 1, 8, dp)
    src, dst = (sequence, data) if reverse else (data, sequence)
    demands = lower_layout_demands(src, dst, alignment_unit=16)
    assert len(demands) == dp * 8
    assert [d.demand_id for d in demands] == list(range(dp * 8))
    assert sum(d.wire_bytes for d in demands) == prod(shape) * 2
    assert all(d.alignment_unit == 16 for d in demands)
    assert all(len(d.slices) == 1 for d in demands)
    for demand in demands:
        (src_rank,) = demand.sources
        (dst_rank,) = demand.targets
        row, col = (dst_rank, src_rank - dp) if reverse else (src_rank, dst_rank - dp)
        (cell,) = demand.slices
        data_view, sequence_view = cell.source_views[0], cell.target_views[0]
        if reverse:
            data_view, sequence_view = sequence_view, data_view
        assert data_view.local_offsets == (0, col * 16, 0)
        assert sequence_view.local_offsets == (row * (64 // dp), 0, 0)
        assert data_view.extents == sequence_view.extents == (64 // dp, 16, 3)


def test_ep8_to_ep2_with_four_replicas_and_reverse():
    shape = (16, 5)
    ep8 = placement(shape, 0, 8, 0)
    replicated = placement(shape, 0, 2, 8, replicas=4)
    forward = lower_layout_demands(ep8, replicated)
    backward = lower_layout_demands(replicated, ep8)
    assert len(forward) == len(backward) == 8
    for i, demand in enumerate(forward):
        replicas = tuple(8 + 2 * j + i // 4 for j in range(4))
        assert demand.sources == (i,)
        assert demand.targets == replicas
        assert backward[i].sources == replicas
        assert backward[i].targets == (i,)
        assert demand.wire_bytes == backward[i].wire_bytes == 20
        assert all(v.local_offsets == (2 * (i % 4), 0) for v in demand.slices[0].target_views)


def test_uneven_grid_is_exact_and_last_shard_varies_fastest():
    shape = (7, 11)
    src = TensorPlacement.from_sharding(
        shape,
        (ShardSpec(1, 3), ShardSpec(0, 2)),
        (tuple(range(6)),),
        DType.FP32,
        memory_format="blocked",
        reduction_axis=0,
    )
    assert src.rank_boxes == tuple(
        enumerate((rows, cols) for cols in ((0, 4), (4, 8), (8, 11)) for rows in ((0, 4), (4, 7)))
    )
    dst = placement(shape, 0, 3, 6, dtype=DType.INT8)
    demands = lower_layout_demands(src, dst)
    covered = []
    for demand in demands:
        assert demand.conversion_site is ConversionSite.NONE
        assert demand.adapter_name is None
        for cell in demand.slices:
            assert cell.reduction_axis == 0
            assert cell.src_format == "blocked" and cell.dst_format == "contiguous"
            assert cell.src_dtype is DType.FP32 and cell.dst_dtype is DType.INT8
            covered.extend(product(*(range(lo, hi) for lo, hi in cell.global_box)))
    assert sorted(covered) == list(product(range(7), range(11)))
    assert sum(d.wire_bytes for d in demands) == 77 * 4


def test_replica_overlap_coalesces_disjoint_cells_in_coordinate_order():
    src = TensorPlacement((10,), ((7, ((0, 10),)), (2, ((3, 6),))), DType.FP16)
    dst = TensorPlacement.from_sharding((10,), (), ((9,), (8,)), DType.FP16)
    overlap, outer = lower_layout_demands(src, dst)
    assert overlap.sources == (2, 7)
    assert overlap.targets == outer.targets == (8, 9)
    assert outer.sources == (7,)
    assert [s.global_box for s in outer.slices] == [((0, 3),), ((6, 10),)]
    assert (overlap.wire_bytes, outer.wire_bytes) == (6, 14)
    assert (overlap, outer) == lower_layout_demands(
        replace(src, rank_boxes=src.rank_boxes[::-1]), replace(dst, rank_boxes=dst.rank_boxes[::-1])
    )


def test_only_destination_coverage_is_required():
    src = TensorPlacement((10,), ((0, ((1, 4),)), (1, ((5, 9),))), DType.FP16)
    dst = TensorPlacement((10,), ((2, ((2, 4),)),), DType.FP16)
    assert partition_elementary_slices(src, dst)[0].element_count == 2
    with pytest.raises(ValueError, match="uncovered destination"):
        lower_layout_demands(src, replace(dst, rank_boxes=((2, ((2, 6),)),)))
    with pytest.raises(ValueError, match="shape mismatch"):
        partition_elementary_slices(src, replace(dst, global_shape=(11,)))


@pytest.mark.parametrize(
    "shards,groups",
    [
        ((ShardSpec(0, 4),), ((0, 1, 2, 3),)),
        ((ShardSpec(0, 2),), ((0, 1), (2, 0))),
        ((ShardSpec(0, 2),), ((0,),)),
        ((ShardSpec(1, 1),), ((0,),)),
        ((ShardSpec(0, 1), ShardSpec(0, 2)), ((0, 1),)),
    ],
)
def test_invalid_sharding(shards, groups):
    with pytest.raises(ValueError):
        TensorPlacement.from_sharding((3,), shards, groups, DType.FP16)


def test_moe_dispatch_preserves_offsets_and_distinguishes_alignments():
    first = DispatchRecord(4, (8, 5), 0, (32, 96), 24, DType.FP16, DType.FP32, 8)
    second = replace(first, source_offset_bytes=48, target_offsets_bytes=(96, 0), payload_bytes=16)
    single = replace(first, source_rank=1, target_ranks=(5,), target_offsets_bytes=(16,))
    separate = replace(first, alignment_bytes=4)
    records = [first, single, replace(first, payload_bytes=0), second, separate]
    one, four, eight = lower_dispatch_demands(records, alignment_unit=6)
    assert one.slices == (single,)
    assert four.slices == (separate,) and four.alignment_unit == 12
    assert eight.sources == (4,) and eight.targets == (8, 5)
    assert eight.slices == (first, second)
    assert eight.wire_bytes == 40 and eight.alignment_unit == 24
    assert eight.conversion_site is ConversionSite.NONE and eight.adapter_name is None
    assert lower_dispatch_demands([replace(first, payload_bytes=0)]) == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"target_ranks": ()},
        {"target_ranks": (2, 2)},
        {"target_offsets_bytes": (0,)},
        {"source_offset_bytes": -1},
        {"target_offsets_bytes": (-1, 2)},
        {"payload_bytes": -1},
        {"alignment_bytes": 0},
    ],
)
def test_invalid_dispatch(changes):
    record = DispatchRecord(0, (1, 2), 0, (0, 2), 8, DType.FP16, DType.FP16)
    with pytest.raises(ValueError):
        lower_dispatch_demands([replace(record, **changes)])


def test_alignment_and_record_types_are_checked_before_lowering():
    with pytest.raises(ValueError, match="alignment_unit"):
        lower_dispatch_demands([], alignment_unit=0)
    with pytest.raises(TypeError, match="record"):
        lower_dispatch_demands([object()])


def test_partition_boundaries_remain_exact_above_float_precision():
    size = 2**60 + 1
    grid = placement((size,), 0, 3, 0)
    first, second, last = [box[0] for _, box in grid.rank_boxes]
    assert first[0] == 0 and last[1] == size
    assert first[1] == second[0] and second[1] == last[0]
    assert first[1] - first[0] == last[1] - last[0] + 1


def test_dispatch_keeps_distinct_representations_separate():
    record = DispatchRecord(0, (1,), 4, (8,), 16, DType.FP16, DType.INT8)
    records = [
        record,
        replace(record, src_dtype=DType.BF16),
        replace(record, dst_dtype=DType.FP32),
        replace(record, src_format="packed"),
        replace(record, dst_format="blocked"),
    ]
    demands = lower_dispatch_demands(records)
    assert len(demands) == len(records)
    assert demands == lower_dispatch_demands(records[::-1])
