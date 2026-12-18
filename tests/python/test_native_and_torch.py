"""Loopback tests for the standalone SDK and the optional c10d backend."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import weakref

import numpy as np
import pytest

from hetmesh.contract import AdmissionPolicy, HopKind
from hetmesh.runtime import PrimitiveKind, RankOp, RankProgram, cross_mesh_all_reduce
from hetmesh.runtime.backend import _peer_rank


def test_group_local_rank_validation():
    assert _peer_rank(3, {1: 0, 3: 1}, 2) == 1
    with pytest.raises(ValueError):
        _peer_rank(2, {1: 0, 3: 1}, 2)
    with pytest.raises(ValueError):
        _peer_rank(3, None, 2)


def test_lazy_package_import():
    subprocess.run([sys.executable, "-c", """
import hetmesh, hetmesh.runtime, sys
assert callable(hetmesh.configure)
assert not {"torch", "hetmesh._hetmesh_native", "hetmesh._hetmesh_torch"} & sys.modules.keys()
"""], check=True)


def _native_loopback():
    import hetmesh
    if len(sys.argv) == 3:
        hetmesh.__path__.append(sys.argv[2])
    from hetmesh import _hetmesh_native as n

    hetmesh.configure(device_id=0)
    a, b = n.TransferEndpoint.acquire(), n.TransferEndpoint.create()
    assert not a.activated() and not a.has_staging()
    pa = a.connect(n.EndpointDescriptor.decode(b.local_descriptor().encode()))
    pb = b.connect(a.local_descriptor())
    assert pa == a.connect(b.local_descriptor())
    with ThreadPoolExecutor(2) as pool:
        opening = pool.submit(a.open_session, pa, "weights", 3000)
        rx = b.open_session(pb, "weights", 3000)
        tx = opening.result()
        data = np.arange(4096, dtype=np.int32)
        dest = np.empty_like(data)
        alive = weakref.ref(data)
        send = tx.isend(data, tag=7)
        del data
        gc.collect()
        assert alive() is not None
        rx.irecv(n.from_dlpack(dest.__dlpack__()), tag=7).wait(3000)
        send.wait(3000)
        assert send.is_completed() and send.exception() is None
        np.testing.assert_array_equal(dest, np.arange(4096))
        tx_buffer = n.from_dlpack(dest)
        assert tx_buffer.bytes == dest.nbytes
        if np.lib.NumpyVersion(np.__version__) >= "2.1.0":
            versioned = dest.__dlpack__(max_version=(1, 0))
            assert n.from_dlpack(versioned).address == dest.ctypes.data
            with pytest.raises(ValueError):
                n.from_dlpack(versioned)
        with pytest.raises(ValueError):
            tx.send(dest[::2])
        with pytest.raises(ValueError):
            rx.irecv(b"read only")
        region = rx.export_region(dest)
        assert region.valid() and region.bytes == dest.nbytes
        close = pool.submit(tx.close)
        rx.close()
        close.result()
        assert not region.valid()

        root = n.TcpRendezvous("127.0.0.1", 0, True)
        client = n.TcpRendezvous("127.0.0.1", root.bound_port())
        opening = pool.submit(a.create_group, root, n.GroupSpec("pair", 0, 2), 3000)
        right = b.create_group(client, n.GroupSpec("pair", 1, 2), 3000)
        left = opening.result()
        assert left.route(1).remote_id == right.route(0).local_id
        out = bytearray(4)
        pending = pool.submit(right.recv, 0, out, 9, 3000)
        left.send(1, b"data", 9, 3000)
        pending.result()
        assert out == b"data"
        program = n.RuntimeProgram()
        op = n.RegisteredWriteOp()
        op.peer_rank, op.byte_length = 1, 4
        program.program.registered_writes = [op]
        binding = n.OpBinding()
        source = np.arange(4, dtype=np.uint8)
        alive = weakref.ref(source)
        binding.src = n.buffer_view(source)
        program.bindings = {0: binding}
        left.prepare(program)
        del binding, source, program
        gc.collect()
        assert alive() is not None
        pending = pool.submit(left.execute, 1, 3000)
        right.recv(0, out, timeout_ms=3000)
        pending.result()
        assert out == bytes(range(4))
        pending = pool.submit(right.barrier, 3000)
        left.barrier(3000)
        pending.result()
        assert a.peer_connection_count() == 1
        pending = pool.submit(right.close)
        left.close()
        pending.result()

    class Store(n.BootstrapStore):
        def set(self, key, value):
            self.data = {key: value}

        def wait(self, keys, timeout_ms):
            assert set(keys) == self.data.keys() and timeout_ms > 0

        def get(self, key, timeout_ms):
            return self.data[key]

    single = n.GroupSpec("single", 0, 1)
    assert n.StoreRendezvous(Store()).all_gather(single, b"one") == [b"one"]
    callback = n.CallbackRendezvous(lambda spec, value, ms: [value])
    assert callback.all_gather(single, b"two") == [b"two"]
    assert "torch" not in sys.modules


def test_native_without_torch():
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, __file__, "native"]
    if find_spec("hetmesh._hetmesh_native") is not None:
        subprocess.run(command, env=env, check=True, timeout=30)
        return

    # A source checkout can run the same test without installing any binaries.
    with tempfile.TemporaryDirectory(prefix="hm_r5_native_") as build:
        env.update(TMPDIR=build, XDG_CACHE_HOME=build, UV_CACHE_DIR=f"{build}/uv")
        tools = []
        if not shutil.which("cmake") or find_spec("pybind11") is None:
            tools = ["uv", "run", "--no-project", "--python", sys.executable,
                     "--with", "cmake", "--with", "pybind11"]
        args = dict(cwd=build, env=env, check=True, timeout=180)
        subprocess.run([*tools, "cmake", "-S", str(root), "-B", build,
                        "-DHETMESH_BUILD_RUNTIME=ON", "-DHETMESH_BUILD_NATIVE_EXTENSION=ON"], **args)
        subprocess.run([*tools, "cmake", "--build", build, "--target", "_hetmesh_native",
                        "--parallel", "4"], **args)
        subprocess.run([*command, build], **args)


def _program(rank):
    op = RankOp(
        5, PrimitiveKind.REGISTERED_WRITE, 0, 0, "send" if rank == 1 else "receive",
        3 if rank == 1 else 1, 0, HopKind.FABRIC_RDMA, 0, 0, 16, 16, 1,
    )
    return RankProgram("pair", rank, AdmissionPolicy.UNCONSTRAINED, None, (op,), (), (0,))


def _torch_rank(rank, port):
    import torch
    import torch.distributed as dist

    defaults = dict(dist.Backend.default_device_backend_map)
    import hetmesh.torch as hmt
    from hetmesh import _hetmesh_native as native
    from hetmesh import _hetmesh_torch as binding

    hmt.register()
    assert defaults == dist.Backend.default_device_backend_map
    opts = hmt.Options()
    opts.runtime = native.RuntimeOptions()
    opts.config = native.EndpointConfig()
    assert isinstance(opts.runtime, native.RuntimeOptions)
    assert isinstance(opts.config, native.EndpointConfig)
    timeout = timedelta(seconds=15)
    store = dist.TCPStore("127.0.0.1", port, 5, False, timeout)
    dist.init_process_group("gloo", rank=rank, world_size=4, store=store, timeout=timeout)
    hmt.configure(device_id=0)
    assert not hmt.endpoint().activated()
    ranks = [1, 3]
    first = dist.new_group(ranks, backend="hetmesh", timeout=timeout)
    second = dist.new_group(ranks, backend="hetmesh", timeout=timeout, pg_options=opts)
    if rank in ranks:
        other = 4 - rank
        a, b = hmt.group(first), hmt.group(second)
        ep = hmt.endpoint(first)
        assert ep is hmt.endpoint(second) is hmt.endpoint()
        assert a.group_uid != b.group_uid and ep.peer_connection_count() == 1
        peer = ranks.index(other)
        assert a.route(peer).local_id != b.route(peer).local_id
        src = torch.full((4,), rank, dtype=torch.int32)
        dest = torch.zeros_like(src)
        if rank == 1:
            dist.send(src, dst=other, group=first, tag=8)
        else:
            dist.recv(dest, src=other, group=first, tag=8)
            assert torch.equal(dest, torch.ones_like(src))
        dist.barrier(group=first)
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.irecv, dest, other, second, 12),
            dist.P2POp(dist.isend, src, other, second, 12),
        ])
        for request in reqs:
            request.wait()
        assert torch.all(dest == other)
        with pytest.raises(RuntimeError, match="explicit source"):
            dist.recv(dest, group=first)
        with pytest.raises(RuntimeError, match="does not implement"):
            dist.all_reduce(src, group=first)

        # Only the outer device scope differs across participants.
        prefix = "cuda/" if rank == 1 else "supa/"
        parent = dist.PrefixStore("manual/", store)
        custom = binding.create_backend(dist.PrefixStore(prefix, parent), ranks.index(rank), 2, timeout)
        custom.comm_group().barrier(3000)
        assert parent.check(["hetmesh/2/0", "hetmesh/2/1"])
        assert not store.check(["hetmesh/2/0"])
        assert ep.peer_connection_count() == 1

        dest.zero_()
        value = src if rank == 1 else dest
        work = hmt.m2n(_program(rank), {5: value}, group=first, async_op=True)
        work.wait(5000)
        assert torch.all(value == 1)
        prepared = hmt.prepare(_program(rank), {5: value}, group=second)
        dest.zero_()
        hmt.m2n(prepared, group=second)
        assert torch.all(value == 1)
        result = cross_mesh_all_reduce(
            src.clone(), mesh_id=rank, mesh_representative=True,
            intra_all_reduce=lambda x: None, intra_broadcast=lambda x: None,
            inter_mesh_group=prepared,
        )
        assert torch.all(result == 4)
        custom.comm_group().close()
        a.close()
        b.close()
    dist.barrier()
    dist.destroy_process_group()


def test_distributed_backend():
    pytest.importorskip("torch")
    pytest.importorskip("hetmesh._hetmesh_torch")
    import torch.distributed as dist

    server = dist.TCPStore("127.0.0.1", 0, 5, True, wait_for_workers=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    workers = [subprocess.Popen([sys.executable, __file__, "rank", str(i), str(server.port)], env=env)
               for i in range(4)]
    try:
        assert [worker.wait(timeout=55) for worker in workers] == [0] * 4
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    if sys.argv[1] == "native":
        _native_loopback()
    else:
        _torch_rank(int(sys.argv[2]), int(sys.argv[3]))
