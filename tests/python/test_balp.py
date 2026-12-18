"""Analytically solvable two-stage LPs and shared resource contention."""

from dataclasses import replace

import pytest

from hetmesh.contract import (
    ClusterTopology,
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
    SharedEngineSpec,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    Column,
    ResourceModel,
    build_candidate_columns,
    lower_dispatch_demands,
    solve_balp,
)


def model(engine=False):
    cap = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
        MobilityCapability(CopyPath.NONE),
        OrderingMode.BLOCKING_SYNC,
        TransformationCapability(),
    )
    gpus = tuple(
        GpuSpec(i, node, node, str(i), node, cap) for i, node in enumerate(("a", "b", "b"))
    )
    engines = (SharedEngineSpec("shared", (("tx:a", 4),)),) if engine else ()
    return ResourceModel(
        ClusterTopology(
            "test",
            gpus,
            (NicSpec("a", "a", 0, 8), NicSpec("b", "b", 0, 16)),
            (),
            1,
            80,
            80,
            shared_engines=engines,
        )
    )


def demand(size=100):
    record = DispatchRecord(0, (1,), 0, (0,), size, DType.INT8, DType.INT8)
    return lower_dispatch_demands([record])[0]


@pytest.mark.parametrize("epsilon", [0.0, 1e-6, 0.25])
def test_secondary_objective_spends_only_allowed_slack(epsilon):
    resources = model()
    d = demand()
    cheap = DeliveryTree(DeliveryScope.FLAT, 0, (), (1,))
    expensive = replace(cheap, scope=DeliveryScope.PER_NODE)
    columns = (
        Column(0, cheap, ((0, 0.01),)),
        Column(0, expensive, ((1, 0.01), (2, 0.01))),
    )
    solution = solve_balp(resources, [d], columns, epsilon=epsilon)
    assert solution.fluid_makespan_s == pytest.approx(0.5)
    fraction = (1 + epsilon) / 2
    assert dict(solution.quotas[0])[cheap] == pytest.approx(100 * fraction, abs=1e-9)
    assert solution.total_cost_s == pytest.approx(2 - fraction, abs=1e-10)
    assert max(solution.resource_times.values()) == pytest.approx(fraction, abs=1e-10)


def test_engine_constrains_peak_but_is_excluded_from_busy_time():
    resources = model(engine=True)
    d = demand(1_000_000_000)
    result = solve_balp(resources, [d], build_candidate_columns([d], resources))
    assert result.fluid_makespan_s == pytest.approx(2)
    assert result.total_cost_s == pytest.approx(1.5)
    assert result.resource_times["engine:shared"] == pytest.approx(2)


def test_mixed_unicast_and_replication_share_nics():
    resources = model()
    single = demand(200_000_000)
    many = replace(
        lower_dispatch_demands(
            [DispatchRecord(0, (1, 2), 0, (0, 0), 400_000_000, DType.INT8, DType.INT8)]
        )[0],
        demand_id=1,
    )
    demands = (single, many)
    columns = build_candidate_columns(demands, resources)
    solution = solve_balp(resources, demands, columns)
    assert solution.fluid_makespan_s == pytest.approx(1)
    assert solution.resource_times["tx:a"] == pytest.approx(1)
    assert solution.resource_times["rx:b"] == pytest.approx(0.5)
    assert solution.total_cost_s == pytest.approx(1.5)
    for d in demands:
        assert sum(q for _, q in solution.quotas[d.demand_id]) == d.wire_bytes


def test_zero_service_and_empty_problem():
    resources = model()
    d = demand()
    zero = Column(0, DeliveryTree(DeliveryScope.FLAT, 0, (), (1,)), ())
    result = solve_balp(resources, [d], [zero])
    assert result.fluid_makespan_s == result.total_cost_s == 0
    assert result.quotas == {0: ((zero.tree, 100),)}
    assert solve_balp(resources, (), ()).quotas == {}


def test_one_byte_demand_survives_solver_cutoff():
    resources = model()
    d = demand(1)
    solution = solve_balp(resources, [d], build_candidate_columns([d], resources))
    assert solution.fluid_makespan_s == pytest.approx(1e-9, abs=1e-21)
    assert solution.total_cost_s == pytest.approx(1.5e-9, abs=1e-21)


def test_reject_infeasible_or_malformed_program():
    resources = model()
    d = demand()
    (column,) = build_candidate_columns([d], resources)
    with pytest.raises(ValueError, match="no columns"):
        solve_balp(resources, [d], [])
    with pytest.raises(ValueError, match="duplicate"):
        solve_balp(resources, [d, d], [column])
    with pytest.raises(ValueError, match="unknown demand"):
        solve_balp(resources, [d], [replace(column, demand_id=1)])
    with pytest.raises(ValueError, match="invalid service"):
        solve_balp(resources, [d], [replace(column, service_time=((0, -1.0),))])
    with pytest.raises(ValueError, match="epsilon"):
        solve_balp(resources, [d], [column], epsilon=-0.01)
