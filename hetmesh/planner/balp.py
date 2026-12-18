"""Two-stage bandwidth allocation using fractional demand variables in HiGHS."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite

import highspy
import numpy as np

from ..contract import DeliveryTree, LogicalDemand
from .resources import Column, ResourceModel


@dataclass(frozen=True)
class BalpSolution:
    quotas: dict[int, tuple[tuple[DeliveryTree, float], ...]]
    fluid_makespan_s: float
    total_cost_s: float
    resource_times: dict[str, float]


def _check(status, action):
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS {action} failed with {status}")


def _optimize(h, stage):
    _check(h.run(), stage)
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"{stage} not optimal: {h.modelStatusToString(status)}")


def solve_balp(
    model: ResourceModel,
    demands: Sequence[LogicalDemand],
    columns: Sequence[Column],
    *,
    epsilon: float = 1e-6,
) -> BalpSolution:
    """Minimize peak load, then busy time within the allowed peak envelope.

    The final column is T. Keeping all load inequalities and bounding T in
    stage two lets HiGHS reuse the basis without changing the feasible allocations.
    """
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    sizes = {d.demand_id: d.wire_bytes for d in demands}
    if len(sizes) != len(demands):
        raise ValueError("duplicate demand ID")
    groups = {key: [] for key in sizes}
    loads = [[] for _ in model.rows]
    for j, column in enumerate(columns):
        key = column.demand_id
        if key not in sizes:
            raise ValueError(f"unknown demand {key}")
        groups[key].append(j)
        seen = set()
        for i, time in column.service_time:
            if i in seen or not 0 <= i < len(loads) or time < 0 or not isfinite(time):
                raise ValueError(f"invalid service time for row {i}")
            seen.add(i)
            if time:
                loads[i].append((j, time * sizes[key]))
    for key, indices in groups.items():
        if not indices:
            raise ValueError(f"infeasible demand {key} has no columns")
    if not demands:
        return BalpSolution({}, 0.0, 0.0, {r.name: 0.0 for r in model.rows})

    # Normalize seconds so even byte-sized demands survive the matrix cutoff.
    peak = max((v for terms in loads for _, v in terms), default=0.0)
    scale = 1000 / peak if peak else 1.0
    n = len(columns)
    h = highspy.Highs()
    _check(h.setOptionValue("output_flag", False), "output flag")
    for name, value in (
        ("primal_feasibility_tolerance", 1e-9),
        ("dual_feasibility_tolerance", 1e-9),
        ("small_matrix_value", 1e-12),
    ):
        _check(h.setOptionValue(name, value), name)
    _check(h.addVars(n + 1, np.zeros(n + 1), np.append(np.ones(n), highspy.kHighsInf)), "variables")
    _check(h.changeColCost(n, 1.0), "peak objective")
    for indices in groups.values():
        _check(h.addRow(1, 1, len(indices), indices, np.ones(len(indices))), "conservation")

    cost = np.zeros(n + 1)
    for row, terms in zip(model.rows, loads):
        if not terms:
            continue
        indices = [j for j, _ in terms]
        values = [v * scale for _, v in terms]
        if row.is_cost_row:
            cost[indices] += values
        _check(
            h.addRow(-highspy.kHighsInf, 0, len(terms) + 1, indices + [n], values + [-1.0]),
            f"capacity {row.name}",
        )
    _optimize(h, "LP1")
    optimum = max(0.0, h.getObjectiveValue())
    _check(h.changeColBounds(n, 0, optimum * (1 + epsilon)), "peak bound")
    _check(h.changeColsCost(n + 1, np.arange(n + 1, dtype=np.int32), cost), "busy-time objective")
    _optimize(h, "LP2")

    # Remove signed roundoff at the bounds and check the returned allocation
    # again in the same units used by the LP.
    fractions = h.getSolution().col_value
    quotas = {}
    for key, indices in groups.items():
        positive = [j for j in indices if fractions[j] > 0]
        total = fsum(fractions[j] for j in positive)
        if abs(total - 1) > 1e-7:
            raise RuntimeError(f"LP2 failed demand conservation for {key}")
        for j in indices:
            fractions[j] = max(0.0, fractions[j]) / total
        quotas[key] = tuple((columns[j].tree, sizes[key] * fractions[j]) for j in positive)
    times = {
        row.name: fsum(fractions[j] * value for j, value in terms)
        for row, terms in zip(model.rows, loads)
    }
    peak_load = max(times.values(), default=0.0) * scale
    if peak_load > optimum * (1 + epsilon) + 1e-7:
        raise RuntimeError("LP2 allocation exceeds the peak bound")
    busy = fsum(times[row.name] for row in model.rows if row.is_cost_row)
    return BalpSolution(quotas, optimum / scale, busy, times)
