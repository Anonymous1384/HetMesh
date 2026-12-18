"""Differential tests against explicit delivery trees and the general two-stage LP."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from hetmesh.contract import (
    ClusterTopology,
    CopyPath,
    DType,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    LocalLinkSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    PcieDevice,
    PcieTopology,
    SharedEngineSpec,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    PersistentUnicastSession,
    PlanCompiler,
    ResourceModel,
    UnicastRailSpec,
    build_candidate_columns,
    is_separable_unicast_rail_model,
    lower_dispatch_demands,
    solve_balp,
    solve_unicast_demands,
    solve_unicast_rail_matrix,
)
from hetmesh.planner.unicast import PRICE_TOL


def cluster(beta=0, case="uniform", n=8):
    caps = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.GPU_STAGING),
        MobilityCapability(CopyPath.DIRECT_LINK | CopyPath.HOST_COPY),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
    )
    gpus, nics, links = [], [], []
    for side, base in (("s", 0), ("t", n)):
        count = n - 1 if side == "s" and case == "asymmetric" else n
        for i in range(count):
            rail = (3 * i + 1) % n if case in ("permuted", "asymmetric") and side == "t" else i
            rate = 80 + 20 * i + base if case == "asymmetric" else 200
            active = not (case == "offline" and i == (1 if side == "s" else 2))
            nics.append(NicSpec(f"{side}{i}", side, rail, rate, active))
        for i in range(n):
            nic = 0 if case == "shared" and side == "s" and i == 1 else i % count
            gpus.append(GpuSpec(base + i, side, side, side, f"{side}{nic}", caps, str(base + i)))
        for i, j in permutations(range(base, base + n), 2):
            rate = 60 if case == "slow" else 600
            links.append(LocalLinkSpec(i, j, "direct", rate))
    return ClusterTopology(case, tuple(gpus), tuple(nics), tuple(links), beta, 120, 120)


def traffic(n=8, alpha=0, seed=None):
    rng = np.random.default_rng(seed) if seed is not None else None
    return [
        (
            i,
            n + j,
            round(1000000 / (i + 1) ** alpha) if rng is None else int(rng.integers(10000, 100000)),
        )
        for i in range(n)
        for j in range(n)
    ]


def lower(pairs):
    return lower_dispatch_demands(
        [DispatchRecord(g, (h,), 0, (0,), v, DType.INT8, DType.INT8) for g, h, v in pairs]
    )


def relative(actual, expected, tol=1e-12):
    assert abs(actual / expected - 1) < tol, (actual, expected)


@pytest.mark.parametrize("beta", [0, 0.125, 0.25, 0.5, 1])
@pytest.mark.parametrize(
    "case,alpha",
    [
        ("uniform", 0),
        ("uniform", 0.8),
        ("uniform", 1.5),
        ("uniform", 2.0),
        ("shared", 0),
        ("offline", 0.8),
        ("asymmetric", 1.5),
        ("permuted", 2.0),
        ("slow", 1.5),
    ],
)
def test_match_explicit_both_stages(beta, case, alpha):
    topology = cluster(beta, case)
    model = ResourceModel(topology)
    pairs = traffic(alpha=alpha)
    demands = lower(pairs)
    assert is_separable_unicast_rail_model(model, demands)
    expected = solve_balp(model, demands, build_candidate_columns(demands, model))
    actual = solve_unicast_demands(model, demands)
    relative(actual.fluid_makespan_s, expected.fluid_makespan_s)
    relative(actual.total_cost_s, expected.total_cost_s)
    assert max(actual.resource_times.values()) <= (1 + 1e-6 + 1e-12) * actual.fluid_makespan_s
    for d in demands:
        relative(sum(value for _, value in actual.quotas[d.demand_id]), d.wire_bytes)
    spec = UnicastRailSpec.from_topology(topology, demands)
    direct = solve_unicast_rail_matrix(spec, pairs)
    relative(direct.fluid_makespan_s, expected.fluid_makespan_s)
    relative(direct.total_cost_s, expected.total_cost_s)
    if 0 < beta < 1:
        assert direct.formulation == "cross_column_gen"
        for stage in ("lp1", "lp2"):
            assert direct.stage_stats[stage]["min_reduced_cost"] >= -PRICE_TOL
    for (g, h, p, q), volume in direct.flows.items():
        tx = topology.nic(topology.gpu(p).nic_id)
        rx = topology.nic(topology.gpu(q).nic_id)
        assert tx.active and rx.active and volume > 0
        assert beta or tx.rail_id == rx.rail_id


@pytest.mark.parametrize("alpha,case", [(0, "uniform"), (2, "uniform"), (0, "shared")])
def test_only_excess_above_global_cap_is_relayed(alpha, case):
    pairs = traffic(alpha=alpha)
    spec = UnicastRailSpec.from_topology(cluster(1, case), lower(pairs))
    solution = solve_unicast_rail_matrix(spec, pairs)
    assert solution.formulation == "independent_marginal"
    limit = solution.fluid_makespan_s * (1 + 1e-6)
    for nic, rate in enumerate(spec.src_nic_bw):
        members = {g for g, index in enumerate(spec.src_nic_of_port) if index == nic}
        offered = sum(v for g, h, v in pairs if g in members)
        relayed = sum(v for (g, h, p, q), v in solution.flows.items() if g in members and g != p)
        assert relayed == pytest.approx(max(0, offered - rate * limit), abs=1e-7)
    assert all(h == q for g, h, p, q in solution.flows)
    if alpha == 0 and case == "uniform":
        assert all(g == p for g, h, p, q in solution.flows)


@pytest.mark.parametrize("beta", [0, 0.125, 0.25, 0.5, 1])
def test_random_matrix_and_nonidentity_rails(beta):
    pairs = traffic(seed=13)
    demands = lower(pairs)
    topology = cluster(beta, "permuted")
    model = ResourceModel(topology)
    spec = UnicastRailSpec.from_topology(topology, demands)
    solution = solve_unicast_rail_matrix(spec, pairs)
    baseline = solve_balp(model, demands, build_candidate_columns(demands, model))
    relative(solution.fluid_makespan_s, baseline.fluid_makespan_s)
    relative(solution.total_cost_s, baseline.total_cost_s)
    if 0 < beta < 1:
        assert solution.stage_stats["lp1"]["columns_added"] > 0
        assert solution.stage_stats["lp2"]["pricing_rounds"] > 0
    for g, h, size in pairs:
        relative(sum(v for (i, j, _, _), v in solution.flows.items() if (i, j) == (g, h)), size)


def test_persistent_updates_retain_both_masters_and_match_cold():
    pairs = traffic(seed=11)
    spec = UnicastRailSpec.from_topology(cluster(0, "asymmetric"), lower(pairs))
    session = PersistentUnicastSession(spec, pairs)
    solvers = (session.first.h, session.second.h)
    for solver in solvers:
        for option, value in (("threads", 1), ("solver", "simplex"), ("output_flag", False)):
            assert solver.getOptionValue(option)[1] == value
    assert not session.solve(pairs).warm_start_used
    rng = np.random.default_rng(37)
    variants = [
        [(g, h, v * (1 + delta)) for g, h, v in pairs] for delta in (-0.2, -0.05, 0.05, 0.2)
    ]
    variants.extend(
        [[(g, h, v * rng.uniform(0.8, 1.2)) for g, h, v in pairs], traffic(seed=19)[::-1]]
    )
    for updated in variants:
        warm = solve_unicast_rail_matrix(spec, updated, session=session)
        cold = solve_unicast_rail_matrix(spec, updated)
        assert warm.warm_start_used and not cold.warm_start_used
        assert (session.first.h, session.second.h) == solvers
        relative(warm.fluid_makespan_s, cold.fluid_makespan_s, 1e-9)
        relative(warm.total_cost_s, cold.total_cost_s, 1e-9)
    for factor in (1 / 16, 16):
        assert session.solve([(g, h, v * factor) for g, h, v in pairs]).warm_start_used
    for factor in (1 / 17, 17):
        assert not session.solve([(g, h, v * factor) for g, h, v in pairs]).warm_start_used
    assert not session.solve(pairs[:-1]).warm_start_used
    assert not session.solve(pairs, warm_start=False).warm_start_used
    assert session.solve(pairs).warm_start_used


def test_duplicate_pairs_are_distributed_back_to_each_demand():
    (d,) = lower([(0, 8, 400)])
    (other,) = lower([(0, 8, 700)])
    demands = (d, replace(other, demand_id=4))
    model = ResourceModel(cluster())
    result = solve_unicast_demands(model, demands)
    for demand in demands:
        relative(sum(x for _, x in result.quotas[demand.demand_id]), demand.wire_bytes)


def test_missing_same_rail_is_infeasible_and_intermediate_beta_still_works():
    pairs = [(0, 8, 100)]
    spec = UnicastRailSpec.from_topology(cluster(), lower(pairs))
    spec = replace(spec, dst_rail_ids=(99,) * 8)
    with pytest.raises(ValueError, match="same-rail"):
        solve_unicast_rail_matrix(spec, pairs)
    result = solve_unicast_rail_matrix(replace(spec, cross_rail_ratio=0.5), pairs)
    relative(sum(result.flows.values()), 100)
    with pytest.raises(ValueError, match="active NIC"):
        solve_unicast_rail_matrix(replace(spec, src_nic_bw=(0,) * 8), pairs)
    with pytest.raises(ValueError, match="positive"):
        solve_unicast_rail_matrix(spec, [(0, 8, 0)])
    with pytest.raises(ValueError, match="mapping"):
        replace(spec, src_nic_of_port=(8,) * 8)


@pytest.mark.parametrize("case", ["host", "pcie", "shared_engine", "asymmetric_link", "replica"])
def test_guard_routes_coupled_batches_to_general_planner(case):
    topology = cluster(n=2)
    demands = lower([(0, 2, 100)])
    if case == "host":
        first = topology.gpus[0]
        cap = replace(
            first.capability,
            visibility=DirectionalVisibility(Visibility.HOST_ONLY, Visibility.TENSOR),
        )
        topology = replace(topology, gpus=(replace(first, capability=cap), *topology.gpus[1:]))
    elif case == "pcie":
        devices = {
            key: PcieDevice("host:0", key, 16, 16, 0, "0x030000", 0)
            for key in ("0", "1", "s0", "s1")
        }
        pcie = PcieTopology(devices, ("0", "1"), {"s0": "s0", "s1": "s1"})
        topology = replace(topology, pcie_by_node=(("s", pcie),))
    elif case == "shared_engine":
        first, *rest = topology.local_links
        topology = replace(
            topology,
            local_links=(replace(first, shared_engine_id="copy"), *rest),
            shared_engines=(SharedEngineSpec("copy", (("local", 40),)),),
        )
    elif case == "asymmetric_link":
        first, *rest = topology.local_links
        topology = replace(topology, local_links=(replace(first, bandwidth_gbps=100), *rest))
    else:
        demands = lower_dispatch_demands(
            [DispatchRecord(0, (2, 3), 0, (0, 0), 100, DType.INT8, DType.INT8)]
        )
    model = ResourceModel(topology)
    assert not is_separable_unicast_rail_model(model, demands)
    with pytest.raises(ValueError, match="separable"):
        solve_unicast_demands(model, demands)
    compiler = PlanCompiler()
    plan = compiler.compile_demands(demands, topology)
    assert not compiler.warm_sessions
    assert sum(r.assigned_bytes for r in plan.routes) == 100
    assert dict(plan.resource_loads) == model.evaluate_loads(plan.routes)


@pytest.mark.parametrize("beta", [0, 0.25, 1])
def test_rectangular_sparse_pair_support_and_repeated_rails(beta):
    data = cluster(beta, n=4)
    # Two sources can share a rail without sharing its physical NIC.
    topology = replace(
        data,
        gpus=data.gpus[:6],
        nics=tuple(replace(n, rail_id=i % 2) for i, n in enumerate(data.nics[:6])),
        local_links=tuple(link for link in data.local_links if max(link.src_gpu, link.dst_gpu) < 6),
    )
    demands = lower([(0, 5, 99), (1, 4, 1400), (2, 5, 42), (3, 5, 700)])
    model = ResourceModel(topology)
    actual = solve_unicast_demands(model, demands, epsilon=0)
    reference = solve_balp(model, demands, build_candidate_columns(demands, model), epsilon=0)
    relative(actual.fluid_makespan_s, reference.fluid_makespan_s)
    relative(actual.total_cost_s, reference.total_cost_s)


def test_shared_nic_mapping_preserves_physical_indices_and_rail_ids():
    spec = UnicastRailSpec.from_topology(cluster(0, "shared"), lower(traffic()))
    assert spec.src_nic_of_port == (0, 0, 2, 3, 4, 5, 6, 7)
    assert spec.src_rail_ids == tuple(range(8))


def test_same_node_cannot_enter_the_rail_model():
    model = ResourceModel(cluster())
    assert not is_separable_unicast_rail_model(model, lower([(0, 1, 16)]))
    assert not is_separable_unicast_rail_model(model, ())


def test_persistent_updates_keep_matrix_fixed_and_change_only_traffic_rhs():
    pairs = [(0, 3, 300), (1, 2, 500)]
    spec = UnicastRailSpec.from_topology(cluster(n=2), lower(pairs))
    session = PersistentUnicastSession(spec, pairs)
    session.solve(pairs)
    solvers = (session.first.h, session.second.h)
    before = [solver.getLp() for solver in solvers]
    assert session.solve([(0, 3, 400), (1, 2, 500)]).warm_start_used
    for solver, old in zip(solvers, before):
        new = solver.getLp()
        for field in ("start_", "index_", "value_"):
            np.testing.assert_array_equal(
                getattr(old.a_matrix_, field), getattr(new.a_matrix_, field)
            )
        np.testing.assert_array_equal(old.col_cost_, new.col_cost_)
        np.testing.assert_array_equal(old.row_upper_[1:], new.row_upper_[1:])
        assert new.row_lower_[0] == new.row_upper_[0]
        relative(new.row_lower_[0], old.row_upper_[0] * 4 / 3)


def test_slower_receiver_sets_common_lp2_cap_for_both_endpoints():
    data = cluster(1, n=2)
    nics = tuple(replace(n, bandwidth_gbps=50) if n.node_id == "t" else n for n in data.nics)
    topology = replace(data, nics=nics)
    pairs = [(0, 2, 800), (0, 3, 800)]
    spec = UnicastRailSpec.from_topology(topology, lower(pairs))
    solution = solve_unicast_rail_matrix(spec, pairs, epsilon=0)
    # The source alone would split its 1600 bytes across both 200 Gbit/s NICs.
    # The global receiver bound allows the entire source volume on the direct NIC.
    assert solution.flows == {(0, 2, 0, 2): 800, (0, 3, 0, 3): 800}
    relative(solution.fluid_makespan_s, 800 / 6.25e9)
