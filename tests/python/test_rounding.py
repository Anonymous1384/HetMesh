"""Quota discretization, exact slice reconstruction and analytical load bounds."""

from collections import defaultdict
from dataclasses import replace
from random import Random

import pytest

from hetmesh.contract import (
    AdapterSpec,
    ClusterTopology,
    ConversionSite,
    CopyPath,
    DType,
    DeliveryScope,
    DeliveryTree,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    TensorPlacement,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    ResourceModel,
    build_candidate_columns,
    lower_dispatch_demands,
    lower_layout_demands,
    resolve_demand_conversion,
    round_demand_quotas,
    round_solution,
    rounding_error_bound,
    solve_balp,
)


def dispatch(*sizes):
    return lower_dispatch_demands(
        [
            DispatchRecord(0, (3,), i * 1024, (i * 1024,), size, DType.INT8, DType.INT8)
            for i, size in enumerate(sizes)
        ]
    )[0]


def quotas(*amounts):
    return tuple(
        (DeliveryTree(DeliveryScope.FLAT, i, (), (3,)), amount) for i, amount in enumerate(amounts)
    )


def reconstruct(routes, sizes):
    offsets = [0] * len(sizes)
    for route in routes:
        assert sum(s.byte_length for s in route.slice_ranges) == route.assigned_bytes
        for part in route.slice_ranges:
            assert part.byte_offset == offsets[part.slice_index]
            offsets[part.slice_index] += part.byte_length
    assert offsets == sizes


def test_unboosted_tail_and_zero_support():
    routes = round_demand_quotas(dispatch(13, 22), quotas(18.5, 13.5, 3, 0), rounding_unit=10)
    assert [(r.tree.root_gpu, r.assigned_bytes) for r in routes] == [(0, 20), (1, 15)]
    reconstruct(routes, [13, 22])
    small = round_demand_quotas(dispatch(4), quotas(1, 3), rounding_unit=8)
    assert len(small) == 1 and small[0].tree.root_gpu == 1 and small[0].assigned_bytes == 4


def test_hamilton_stable_ties_and_strict_unit_error():
    d = replace(dispatch(7, 31, 10), alignment_unit=8)
    support = quotas(12, 12, 24)
    routes = round_demand_quotas(d, support)
    assert [r.assigned_bytes for r in routes] == [16, 8, 24]
    assert all(abs(r.assigned_bytes - q) < 8 for r, (_, q) in zip(routes, support))
    reconstruct(routes, [7, 31, 10])


def test_invalid_support_or_unit():
    for support in (quotas(), quotas(0), quotas(-1, 11), quotas(4, 4), quotas(float("nan"))):
        with pytest.raises(ValueError, match="quota"):
            round_demand_quotas(dispatch(10), support)
    with pytest.raises(ValueError, match="unit"):
        round_demand_quotas(dispatch(10), quotas(10), rounding_unit=0)


@pytest.mark.parametrize(
    "site,sizes",
    [
        (ConversionSite.SENDER, [4, 8]),
        (ConversionSite.RECEIVER, [8, 16]),
        (ConversionSite.NONE, [8, 16]),
    ],
)
def test_dispatch_wire_representation(site, sizes):
    records = [
        DispatchRecord(0, (3,), i * 16, (i * 16,), n, DType.FP32, DType.BF16)
        for i, n in enumerate((8, 16))
    ]
    d = replace(lower_dispatch_demands(records)[0], conversion_site=site, wire_bytes=sum(sizes))
    routes = round_demand_quotas(d, quotas(5, d.wire_bytes - 5))
    reconstruct(routes, sizes)


def cluster(rates, adapter=None):
    cap = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
        MobilityCapability(CopyPath.NONE),
        OrderingMode.STREAM_EVENT,
        TransformationCapability((adapter,) if adapter else ()),
    )
    gpus = tuple(GpuSpec(i, str(i), str(i), str(i), str(i), cap) for i in range(len(rates)))
    nics = tuple(NicSpec(str(i), str(i), 0, rate) for i, rate in enumerate(rates))
    return ClusterTopology("test", gpus, nics, (), 1, 100, 100)


def test_layout_companion_bytes_distributed_by_row_count():
    adapter = AdapterSpec(
        "quant",
        DType.BF16,
        DType.INT8,
        throughput_gbps=100,
        companion_scale_dtype=DType.FP32,
        requires_reduction_axis_complete=True,
    )
    src = TensorPlacement(
        (6, 8), ((0, ((0, 6), (0, 8))), (1, ((1, 3), (0, 8)))), DType.BF16, reduction_axis=1
    )
    dst = TensorPlacement.from_sharding((6, 8), (), ((3,),), DType.INT8)
    d = next(item for item in lower_layout_demands(src, dst) if item.sources == (0,))
    result = resolve_demand_conversion(d, cluster([100] * 4, adapter), src_global_shape=(6, 8))
    assert result.wire_bytes == 48
    reconstruct(round_demand_quotas(result, quotas(17, 31)), [12, 36])


def test_exact_median_bound_with_sparse_support():
    model = ResourceModel(cluster([8, 8, 8, 800]))
    d = replace(dispatch(90), sources=(0, 1, 2), alignment_unit=10)
    result = solve_balp(model, [d], build_candidate_columns([d], model), epsilon=0)
    assert len(result.quotas[0]) == 3
    # Each TX row has service times (0, 0, 1 ns). The common RX has zero deviation.
    assert rounding_error_bound(model, [d], result, epsilon=0) == pytest.approx(40e-9, abs=1e-18)


def test_seeded_skewed_rounding_bound():
    rng = Random(1729)
    for iteration in range(50):
        rates = [10 ** rng.uniform(0, 2.5) for _ in range(3)] + [2000]
        model = ResourceModel(cluster(rates))
        demands = [
            replace(
                dispatch(rng.randint(1, 100000), rng.randint(1, 2000)),
                demand_id=i,
                sources=(0, 1, 2),
            )
            for i in range(1 + iteration % 4)
        ]
        units = {d.demand_id: 2 ** rng.randint(0, 14) for d in demands}
        solution = solve_balp(model, demands, build_candidate_columns(demands, model))
        routes = round_solution(demands, solution, rounding_units=units)
        totals = defaultdict(int)
        for route in routes:
            totals[route.demand_id] += route.assigned_bytes
        assert totals == {d.demand_id: d.wire_bytes for d in demands}
        actual = max(model.evaluate_loads(routes).values())
        bound = rounding_error_bound(model, demands, solution, rounding_units=units)
        assert actual <= bound + 1e-15
