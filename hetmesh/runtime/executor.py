"""Separate plan compilation, rank projection, binding and steady-state execution."""

from collections.abc import Mapping
from types import MappingProxyType

from ..contract import HopKind
from ..contract.capability import _integer
from .lowering import PrimitiveKind, lower_plan_to_program


def _binding_key(value):
    if isinstance(value, Mapping):
        return frozenset((k, _binding_key(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(map(_binding_key, value))
    return id(value)


class PreparedExecution:
    """A runner receives (program, buffers, step, timeout_ms) and completes synchronously."""

    def __init__(
        self,
        program,
        buffers=None,
        *,
        arena_layout=None,
        comm_group=None,
        transport_runner=None,
        local_forwarder=None,
        stream=None,
        on_execute=None,
    ):
        if transport_runner is not None and comm_group is not None:
            raise ValueError("choose one transport")
        self.program = program
        self.snapshot_id = program.snapshot_id
        self.arena_layout = arena_layout
        self.buffers = MappingProxyType(
            {
                k: (
                    {name: tuple(v) if isinstance(v, list) else v for name, v in value.items()}
                    if isinstance(value, dict)
                    else value
                )
                for k, value in (buffers or {}).items()
            }
        )
        self.comm_group = comm_group
        self.transport_runner = transport_runner
        self.local_forwarder = local_forwarder
        self.stream = stream
        self.step_count = 0
        self._last = -1
        self._on_execute = on_execute
        self._valid = True
        self._executable = (
            comm_group is not None
            or transport_runner is not None
            or all(
                local_forwarder is not None and o.hop_kind in (HopKind.LOCAL_RELAY, HopKind.LOCAL_FANOUT)
                for o in program.ops
            )
        )

    def _forward(self, before):
        for local in self.program.local_fanouts:
            if local.before_transport != before:
                continue
            data = self.buffers.get(
                ("route", local.route_id), self.buffers.get(local.route_id, self.buffers.get("payload"))
            )
            if data is None:
                raise ValueError(f"missing route buffer {local.route_id}")
            if local.hop_kind is HopKind.LOCAL_FANOUT:
                self.local_forwarder.forward_fanout(local.root_rank, local.target_ranks, data, stream=self.stream)
            else:
                for dst in local.target_ranks:
                    if self.program.rank in (local.root_rank, dst):
                        self.local_forwarder.relay(local.root_rank, dst, data, data, stream=self.stream)

    def execute(self, step=None, *, timeout_ms=10000):
        if not self._valid:
            raise RuntimeError("execution snapshot invalidated")
        step = self._last + 1 if step is None else step
        _integer(step, "step", self._last + 1)
        _integer(timeout_ms, "timeout_ms", 1)
        if not self._executable:
            raise RuntimeError("no prepared transport")
        if self.local_forwarder is not None:
            self._forward(True)
        if self.transport_runner is not None:
            self.transport_runner(self.program, self.buffers, step, timeout_ms)
        elif self.comm_group is not None:
            self.comm_group.execute(step, timeout_ms=timeout_ms)
        if self.local_forwarder is not None:
            self._forward(False)
        self._last = step
        self.step_count += 1
        if self._on_execute is not None:
            self._on_execute()


class PlanExecutor:
    """Cache projections by plan and preparation by the identities of bound storage."""

    def __init__(self, compiler=None, *, transport_runner=None, local_forwarder=None):
        self._compiler = compiler
        self.transport_runner = transport_runner
        self.local_forwarder = local_forwarder
        self._lowered = {}
        self._prepared = {}
        self.lower_hits = self.lower_misses = self.prepare_count = self.execute_count = 0

    @property
    def compiler(self):
        if self._compiler is None:
            from ..planner import PlanCompiler

            self._compiler = PlanCompiler()
        return self._compiler

    def _record(self):
        self.execute_count += 1

    def prepare_plan(
        self,
        plan,
        rank,
        *,
        primitive=PrimitiveKind.STAGED_TRANSFER,
        buffers=None,
        arena_layout=None,
        comm_group=None,
        transport_runner=None,
        local_forwarder=None,
        stream=None,
        **options,
    ):
        opts = tuple(
            sorted((k, tuple(sorted(v.items())) if isinstance(v, Mapping) else v) for k, v in options.items())
        )
        key = (plan.snapshot_id, plan, rank, primitive, opts)
        if key not in self._lowered:
            self._lowered[key] = lower_plan_to_program(plan, rank, primitive=primitive, **options)
            self.lower_misses += 1
        else:
            self.lower_hits += 1
        program = self._lowered[key]
        runner = self.transport_runner if transport_runner is None else transport_runner
        forwarder = self.local_forwarder if local_forwarder is None else local_forwarder
        bindings = _binding_key(buffers or {})
        identity = (key, bindings, id(arena_layout), id(comm_group), id(runner), id(forwarder), id(stream))
        if identity in self._prepared:
            return self._prepared[identity]
        prepared = PreparedExecution(
            program,
            buffers,
            arena_layout=arena_layout,
            comm_group=comm_group,
            transport_runner=runner,
            local_forwarder=forwarder,
            stream=stream,
            on_execute=self._record,
        )
        if comm_group is not None:
            from .backend import BackendHetMesh

            backend = comm_group if isinstance(comm_group, BackendHetMesh) else BackendHetMesh(comm_group)
            backend.prepare(program, prepared.buffers, external_local=forwarder is not None)
            prepared.comm_group = backend
            # A native group owns exactly one mutable prepared program.
            for old in tuple(self._prepared):
                other = self._prepared[old]
                if other.comm_group is not None and other.comm_group.group is backend.group:
                    other._valid = False
                    del self._prepared[old]
        self._prepared[identity] = prepared
        self.prepare_count += 1
        return prepared

    def prepare_layout(self, src_placement, dst_placement, topology, rank, *, alignment_unit=1, **kwargs):
        compile_options = {
            key: kwargs.pop(key)
            for key in (
                "admission_policy",
                "window_size",
                "rounding_units",
                "epsilon",
                "complete_reduction_sources",
                "warm_start",
            )
            if key in kwargs
        }
        plan = self.compiler.compile_layout(
            src_placement, dst_placement, topology, alignment_unit=alignment_unit, **compile_options
        )
        shapes = {
            (side, peer): tuple(stop - start for start, stop in box)
            for side, p in enumerate((src_placement, dst_placement))
            for peer, box in p.rank_boxes
        }
        return self.prepare_plan(plan, rank, local_shapes=shapes, **kwargs)

    def invalidate_topology(self, snapshot_id):
        if self._compiler is not None:
            self._compiler.invalidate_topology(snapshot_id)
        for key in tuple(self._lowered):
            if key[0] == snapshot_id:
                del self._lowered[key]
        for key in tuple(self._prepared):
            if key[0][0] == snapshot_id:
                self._prepared.pop(key)._valid = False
