"""Rank-local execution. Device libraries load only when a native operation is used."""

from .arena import ArenaLayout, ArenaSlice, ResidentArena, pack_arena
from .backend import BackendHetMesh, connect_peers_via_store, register_torch_backend
from .collectives import cross_mesh_all_reduce, make_torch_cross_mesh_hooks
from .executor import PlanExecutor, PreparedExecution
from .local import IpcForwarder, LocalForwarder, NativeCollectiveForwarder
from .lowering import (
    CopyRectSpec, LocalTransfer, PrimitiveKind, RankOp, RankProgram,
    RegionKind, RegionRequirement, lower_plan_to_program,
)

__all__ = [
    "ArenaLayout", "ArenaSlice", "ResidentArena", "pack_arena",
    "BackendHetMesh", "connect_peers_via_store", "register_torch_backend",
    "cross_mesh_all_reduce", "make_torch_cross_mesh_hooks",
    "PlanExecutor", "PreparedExecution",
    "IpcForwarder", "LocalForwarder", "NativeCollectiveForwarder",
    "CopyRectSpec", "LocalTransfer", "PrimitiveKind", "RankOp", "RankProgram",
    "RegionKind", "RegionRequirement", "lower_plan_to_program",
]
