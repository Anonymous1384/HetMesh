"""Compile immutable placements and dispatches into rounded, ordered physical plans."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite

from ..contract import (
    AdmissionPolicy,
    ClusterTopology,
    DispatchRecord,
    LogicalDemand,
    PhysicalPlan,
    TensorPlacement,
)
from ..contract.capability import _integer
from .adapters import resolve_conversions
from .balp import solve_balp
from .coloring import EdgeColorCache, build_submission_orders
from .lowering import lower_dispatch_demands, lower_layout_demands
from .replica import build_candidate_columns
from .resources import ResourceModel
from .rounding import round_solution
from .unicast import PersistentUnicastSession, _pairs, _rail_spec, solve_unicast_demands


@dataclass
class PlanCache:
    """Snapshot IDs identify immutable topology and capability inventories."""

    hits: int = 0
    misses: int = 0
    _plans: dict[tuple, PhysicalPlan] = field(default_factory=dict, init=False, repr=False)

    def get(self, key: tuple) -> PhysicalPlan | None:
        plan = self._plans.get(key)
        if plan is None:
            self.misses += 1
        else:
            self.hits += 1
        return plan

    def put(self, key: tuple, plan: PhysicalPlan) -> None:
        self._plans[key] = plan

    def invalidate_snapshot(self, snapshot_id: str) -> None:
        for key in tuple(self._plans):
            if key[0] == snapshot_id:
                del self._plans[key]

    def clear(self) -> None:
        self._plans.clear()
        self.hits = self.misses = 0


class PlanCompiler:
    """Reuse complete plans by content, bases by support, and phases by edge set."""

    def __init__(
        self, plan_cache: PlanCache | None = None, color_cache: EdgeColorCache | None = None
    ):
        self.plan_cache = PlanCache() if plan_cache is None else plan_cache
        self.color_cache = EdgeColorCache() if color_cache is None else color_cache
        self.warm_sessions: dict[tuple, PersistentUnicastSession] = {}

    def invalidate_topology(self, snapshot_id: str) -> None:
        self.plan_cache.invalidate_snapshot(snapshot_id)
        for key in tuple(self.warm_sessions):
            if key[0] == snapshot_id:
                del self.warm_sessions[key]

    def _solve(self, model, demands, epsilon, warm_start):
        spec = _rail_spec(model, demands)
        if spec is None:
            columns = build_candidate_columns(demands, model)
            return solve_balp(model, demands, columns, epsilon=epsilon)

        session = None
        if warm_start and spec.cross_rail_ratio == 0:
            pairs = _pairs(demands)
            support = tuple(sorted({(g, h) for g, h, _ in pairs}))
            key = (model.topology.snapshot_id, support)
            session = self.warm_sessions.get(key)
            if session is None or session.epsilon != epsilon:
                session = PersistentUnicastSession(spec, pairs, epsilon=epsilon)
                self.warm_sessions[key] = session
        return solve_unicast_demands(
            model, demands, epsilon=epsilon, session=session, warm_start=warm_start
        )

    def compile_demands(
        self,
        demands: Sequence[LogicalDemand],
        topology: ClusterTopology,
        *,
        admission_policy: AdmissionPolicy = AdmissionPolicy.UNCONSTRAINED,
        window_size: int | None = None,
        rounding_units: Mapping[int, int] | None = None,
        epsilon: float = 1e-6,
        complete_reduction_sources: Mapping[int, bool] | None = None,
        src_global_shape: tuple[int, ...] | None = None,
        warm_start: bool = True,
    ) -> PhysicalPlan:
        """Keep the slice order in the signature because ranges index the original slices."""
        demands = tuple(demands)
        if not isinstance(admission_policy, AdmissionPolicy):
            raise ValueError("invalid admission policy")
        if admission_policy is AdmissionPolicy.WINDOW:
            _integer(window_size, "window_size", 1)
        elif window_size is not None:
            raise ValueError("window_size requires WINDOW admission")
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        units = tuple(sorted(rounding_units.items())) if rounding_units is not None else ()
        for _, unit in units:
            _integer(unit, "rounding unit", 1)
        proof = (
            None
            if complete_reduction_sources is None
            else tuple(sorted(complete_reduction_sources.items()))
        )
        if proof is not None and any(type(value) is not bool for _, value in proof):
            raise ValueError("reduction evidence must be boolean")
        key = (
            topology.snapshot_id,
            demands,
            admission_policy,
            window_size,
            units,
            epsilon,
            proof,
            src_global_shape,
        )
        cached = self.plan_cache.get(key)
        if cached is not None:
            return cached
        if not demands:
            plan = PhysicalPlan(topology.snapshot_id, (), (), (), 0, ())
        else:
            resolved = resolve_conversions(
                demands,
                topology,
                complete_reduction_sources=complete_reduction_sources,
                src_global_shape=src_global_shape,
            )
            model = ResourceModel(topology)
            solution = self._solve(model, resolved, epsilon, warm_start)
            routes = round_solution(resolved, solution, rounding_units=rounding_units)
            orders, count = build_submission_orders(
                routes,
                topology,
                admission_policy=admission_policy,
                window_size=window_size,
                cache=self.color_cache,
            )
            loads = tuple(sorted(model.evaluate_loads(routes).items()))
            plan = PhysicalPlan(topology.snapshot_id, resolved, routes, orders, count, loads)
        self.plan_cache.put(key, plan)
        return plan

    def compile_layout(
        self,
        src_placement: TensorPlacement,
        dst_placement: TensorPlacement,
        topology: ClusterTopology,
        *,
        alignment_unit: int = 1,
        **kwargs,
    ) -> PhysicalPlan:
        demands = lower_layout_demands(src_placement, dst_placement, alignment_unit=alignment_unit)
        shape = kwargs.pop("src_global_shape", src_placement.global_shape)
        if shape != src_placement.global_shape:
            raise ValueError("src_global_shape conflicts with the source placement")
        return self.compile_demands(demands, topology, src_global_shape=shape, **kwargs)

    def compile_dispatch(
        self,
        records: Sequence[DispatchRecord],
        topology: ClusterTopology,
        *,
        alignment_unit: int = 1,
        **kwargs,
    ) -> PhysicalPlan:
        demands = lower_dispatch_demands(records, alignment_unit=alignment_unit)
        return self.compile_demands(demands, topology, **kwargs)
