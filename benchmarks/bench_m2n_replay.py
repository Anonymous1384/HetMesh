"""Replay skewed BALP routes, both mesh boundaries and a hierarchical sum."""

from functools import partial

import numpy as np

from _common import cluster, host, launch, measure, parser, sync, upload, view
from hetmesh.contract import DispatchRecord, DType, HopKind
from hetmesh.planner import PlanCompiler
from hetmesh.runtime import (
    BackendHetMesh, LocalForwarder, PlanExecutor, cross_mesh_all_reduce, lower_plan_to_program,
)


def dispatch(src, dst, size, alpha=0):
    weights = np.arange(1, len(dst) + 1, dtype=float) ** -alpha
    cuts = np.rint(np.cumsum(weights / weights.sum()) * (size - len(dst))).astype(int)
    sizes = np.diff(cuts, prepend=0) + 1
    return [DispatchRecord(i, (j,), 0, (0,), int(n), DType.INT8, DType.INT8)
            for i in src for j, n in zip(dst, sizes)]


def plans(a):
    left, right = a.src_ranks, a.dst_ranks
    forward = dispatch(left, right, a.bytes)
    reverse = dispatch(right, left, a.bytes)
    cases = (
        (f"BALP alpha={a.alpha}", dispatch(left, right, a.bytes, a.alpha), True),
        ("M->N", forward, False),
        ("N->M", reverse, False),
        ("duplex", forward + reverse, False),
    )
    return {
        name: (PlanCompiler().compile_dispatch(records, cluster(left, right, relays=relays)), relays)
        for name, records, relays in cases
    }


class MeshForwarder(LocalForwarder):
    def __init__(self, args, rank, group):
        self.args, self.rank, self.group = args, rank, group

    def relay(self, src_rank, dst_rank, src_buffer, dst_buffer, *, stream=None):
        sync(self.args)
        if self.rank == src_rank:
            work = self.group.isend(dst_rank, view(src_buffer))
        else:
            work = self.group.irecv(src_rank, view(dst_buffer))
        work.wait()

    def forward_fanout(self, root_rank, target_ranks, buffer, *, stream=None):
        for dst in target_ranks:
            if self.rank in (root_rank, dst):
                self.relay(root_rank, dst, buffer, buffer)


def payload(route_id, size):
    return np.random.default_rng(route_id).integers(256, size=size, dtype=np.uint8)


def replay(a, rank, group, ep, pg, plan, relays):
    chunk_bytes = min(1 << 20, max(1, a.bytes))
    program = lower_plan_to_program(plan, rank, chunk_bytes=chunk_bytes)
    buffers = {}
    for rid in program.route_ids:
        route = plan.routes[rid]
        nbytes = route.assigned_bytes
        data = payload(rid, nbytes) if rank == route.tree.root_gpu else np.zeros(nbytes, np.uint8)
        buffers["route", rid] = upload(a, data)
    fabric = {op.op_id: buffers["route", op.route_id] for op in program.ops
              if op.hop_kind is HopKind.FABRIC_RDMA}
    buffers.update(fabric)

    size = len(a.src_ranks) + len(a.dst_ranks)
    executor = None
    if relays or not fabric:
        executor = PlanExecutor(local_forwarder=MeshForwarder(a, rank, group))
        # Relay-only ranks have no native program to execute.
        backend = BackendHetMesh(group, ep, rank=rank, world_size=size) if fabric else None
        prepared = executor.prepare_plan(
            plan, rank, buffers=buffers, comm_group=backend, chunk_bytes=chunk_bytes
        )
        run = prepared.execute
    elif pg is None:
        exec_group = BackendHetMesh(group, ep, rank=rank, world_size=size)
        exec_group.prepare(program, buffers)
        run = exec_group.execute
    else:
        import hetmesh.torch as hmt

        prepared = hmt.prepare(program, buffers, group=pg)
        run = partial(hmt.m2n, prepared)

    times = measure(a, group, run)
    group.barrier()
    if executor is not None:
        executor.invalidate_topology(plan.snapshot_id)
    for rid in program.route_ids:
        route = plan.routes[rid]
        if rank in route.tree.target_gpus:
            expected = payload(rid, route.assigned_bytes)
            np.testing.assert_array_equal(host(buffers["route", rid]), expected)
    return times


def reduction(a, rank, group):
    left, right = a.src_ranks, a.dst_ranks
    mesh, other = (left, right) if rank in left else (right, left)
    leader = mesh[0]
    original = upload(a, np.full(a.bytes // 4, rank + 1, np.float32))
    value = upload(a, np.zeros(a.bytes // 4, np.float32))
    scratch = upload(a, np.zeros(a.bytes // 4, np.float32))

    src, dst, temp = map(view, (original, value, scratch))

    def exchange(data, send_to, receive_from, source, tag):
        sync(a)
        send = group.isend(send_to, source, tag)
        group.recv(receive_from, temp, tag)
        send.wait()
        data += scratch

    def local_sum(data):
        i = mesh.index(rank)
        for d in range(1, len(mesh)):
            exchange(data, mesh[(i + d) % len(mesh)], mesh[i - d], src, d)

    def broadcast(data):
        sync(a)
        if rank == leader:
            sends = [group.isend(peer, dst) for peer in mesh[1:]]
            for send in sends:
                send.wait()
        else:
            group.recv(leader, dst)

    def run():
        value[:] = original
        cross_mesh_all_reduce(value, mesh_id=leader, mesh_representative=rank == leader,
                              intra_all_reduce=local_sum, intra_broadcast=broadcast,
                              inter_mesh_exchange_sum=lambda x: exchange(x, other[0], other[0], dst, 0))

    times = measure(a, group, run)
    np.testing.assert_array_equal(host(value), sum(i + 1 for i in left + right))
    return times


def main():
    p = parser(__doc__)
    p.add_argument("--loopback", action="store_true", help="one CPU endpoint per rank")
    p.add_argument("--src-ranks", type=int, nargs="+", default=[0, 1])
    p.add_argument("--dst-ranks", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--bytes", type=int, help="bytes per source and per reduction tensor")
    a = p.parse_args()
    size = len(a.src_ranks + a.dst_ranks)
    if sorted(a.src_ranks + a.dst_ranks) != list(range(size)):
        p.error("rank lists must partition the world")
    if a.bytes is None:
        a.bytes = 65536 if a.loopback else 64 << 20
    if a.bytes < size or a.bytes % 4 or not np.isfinite(a.alpha) or a.alpha < 0:
        p.error("use nonnegative finite alpha and a multiple of four bytes >= world size")
    cases = plans(a)

    def benchmark(rank, group, ep, pg):
        times = [replay(a, rank, group, ep, pg, plan, relays) for plan, relays in cases.values()]
        return times + [reduction(a, rank, group)]

    results = launch(a, size, benchmark)
    if results is not None:
        for label, samples in zip([*cases, "cross_mesh_all_reduce"], results):
            lo, mid, hi = np.percentile(samples, [25, 50, 75])
            print(f"{label} P50={mid:.3f} ms IQR={hi - lo:.3f} ms verified")


if __name__ == "__main__":
    main()
