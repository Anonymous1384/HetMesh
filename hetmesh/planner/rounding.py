"""Hamilton rounding of fluid byte quotas and the median deviation bound."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import fsum, isclose, isfinite
from statistics import median

from ..contract import DeliveryTree, LogicalDemand, RoutedSlice, SliceRange
from ..contract.capability import _integer
from .adapters import _slice_wire_bytes
from .balp import BalpSolution
from .resources import ResourceModel


def _unit(demand, override):
    unit = demand.alignment_unit if override is None else override
    _integer(unit, "rounding unit", 1)
    return unit


def _support(demand, quotas):
    support = []
    for tree, quota in quotas:
        if not isfinite(quota) or quota < 0:
            raise ValueError("quotas must be nonnegative and finite")
        if quota > 0:
            support.append((tree, quota))
    total = fsum(q for _, q in support)
    if not support or not isclose(total, demand.wire_bytes, rel_tol=1e-9):
        raise ValueError(f"quotas must sum to wire bytes for demand {demand.demand_id}")
    return support


def _hamilton(support, size, unit):
    """Rank exact fractional units, breaking ties by original support order."""
    units, tail = divmod(size, unit)
    weights = [Fraction(q) for _, q in support]
    scale = Fraction(size, unit) / sum(weights)
    parts = [divmod(weight * scale, 1) for weight in weights]
    amounts = [whole * unit for whole, _ in parts]
    missing = units - sum(whole for whole, _ in parts)
    order = sorted(range(len(parts)), key=lambda i: parts[i][1], reverse=True)
    for i in order[:missing]:
        amounts[i] += unit
    if tail:
        amounts[order[missing % len(order)]] += tail
    return amounts


def round_demand_quotas(
    demand: LogicalDemand,
    tree_quotas: Sequence[tuple[DeliveryTree, float]],
    *,
    rounding_unit: int | None = None,
) -> tuple[RoutedSlice, ...]:
    """Partition the concatenated wire slices without gaps or duplicated bytes."""
    support = _support(demand, tree_quotas)
    unit = _unit(demand, rounding_unit)
    amounts = _hamilton(support, demand.wire_bytes, unit)
    sizes = _slice_wire_bytes(demand)
    index = offset = 0
    routes = []
    for (tree, _), amount in zip(support, amounts):
        if not amount:
            continue
        ranges = []
        remaining = amount
        while remaining:
            if offset == sizes[index]:
                index += 1
                offset = 0
                continue
            take = min(remaining, sizes[index] - offset)
            ranges.append(SliceRange(index, offset, take))
            remaining -= take
            offset += take
        routes.append(RoutedSlice(demand.demand_id, tree, amount, tuple(ranges)))
    return tuple(routes)


def round_solution(
    demands: Sequence[LogicalDemand],
    solution: BalpSolution,
    *,
    rounding_units: Mapping[int, int] | None = None,
) -> tuple[RoutedSlice, ...]:
    units = {} if rounding_units is None else rounding_units
    return tuple(
        route
        for demand in demands
        for route in round_demand_quotas(
            demand,
            solution.quotas.get(demand.demand_id, ()),
            rounding_unit=units.get(demand.demand_id),
        )
    )


def rounding_error_bound(
    model: ResourceModel,
    demands: Sequence[LogicalDemand],
    solution: BalpSolution,
    *,
    epsilon: float = 1e-6,
    rounding_units: Mapping[int, int] | None = None,
) -> float:
    """Bound peak service time using the exact L1 minimizer on positive support."""
    if epsilon < 0 or not isfinite(epsilon):
        raise ValueError("epsilon must be finite and nonnegative")
    units = {} if rounding_units is None else rounding_units
    deviations = defaultdict(float)
    for demand in demands:
        unit = _unit(demand, units.get(demand.demand_id))
        support = _support(demand, solution.quotas.get(demand.demand_id, ()))
        times = defaultdict(list)
        for tree, _ in support:
            for row, value in model.column(demand, tree).service_time:
                times[row].append(value)
        for row, values in times.items():
            # Columns absent from this sparse row still participate in the median.
            values.extend([0.0] * (len(support) - len(values)))
            center = median(values)
            deviations[row] += unit * fsum(abs(value - center) for value in values)
    return (1 + epsilon) * solution.fluid_makespan_s + max(deviations.values(), default=0.0)
