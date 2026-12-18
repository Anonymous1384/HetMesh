"""Public discovery, lowering and planning interfaces."""

from .adapters import (
    cast_fp16_to_bf16_trunc,
    cast_fp32_to_bf16_trunc,
    compute_row_scales_fp32,
    quantize_bf16_to_int8_per_row,
    resolve_conversions,
    resolve_demand_conversion,
)
from .balp import BalpSolution, solve_balp
from .coloring import EdgeColorCache, build_submission_orders, color_bipartite_edges
from .compiler import PlanCache, PlanCompiler
from .discovery import discover_pcie_topology
from .lowering import lower_dispatch_demands, lower_layout_demands, partition_elementary_slices
from .replica import build_candidate_columns, enumerate_trees
from .resources import GBPS_TO_BYTES_PER_SEC, Column, ResourceModel, ResourceRow
from .rounding import round_demand_quotas, round_solution, rounding_error_bound
from .unicast import (
    PersistentUnicastSession,
    UnicastRailSolution,
    UnicastRailSpec,
    is_separable_unicast_rail_model,
    solve_unicast_demands,
    solve_unicast_rail_matrix,
)

__all__ = [
    "PlanCache",
    "PlanCompiler",
    "PersistentUnicastSession",
    "UnicastRailSolution",
    "UnicastRailSpec",
    "is_separable_unicast_rail_model",
    "solve_unicast_demands",
    "solve_unicast_rail_matrix",
    "cast_fp16_to_bf16_trunc",
    "cast_fp32_to_bf16_trunc",
    "compute_row_scales_fp32",
    "quantize_bf16_to_int8_per_row",
    "resolve_conversions",
    "resolve_demand_conversion",
    "BalpSolution",
    "solve_balp",
    "EdgeColorCache",
    "build_submission_orders",
    "color_bipartite_edges",
    "discover_pcie_topology",
    "lower_dispatch_demands",
    "lower_layout_demands",
    "partition_elementary_slices",
    "build_candidate_columns",
    "enumerate_trees",
    "GBPS_TO_BYTES_PER_SEC",
    "Column",
    "ResourceModel",
    "ResourceRow",
    "round_demand_quotas",
    "round_solution",
    "rounding_error_bound",
]
