# Build, Installation & Usage Guide

HetMesh supports CPU-only planning and protocol testing out of the box, standalone native Python transfers without PyTorch, a public C++17 SDK, and a PyTorch `ProcessGroup` integration (`hetmesh.torch`).

---

## 1. Prerequisites & CPU-Only Python Setup

Python `>= 3.10` is required. Core planner and Python runtime modules depend only on `numpy>=1.24` and `highspy>=1.16.1`. Installing with `.[dev]` adds `pytest>=7.0`:

```sh
pip install -e ".[dev]"
python3 -m pytest tests/python
```

> **Note:** The CPU-only Python suite requires no GPU, RDMA HCA, or PyTorch. One standalone loopback integration test (`tests/python/test_native_and_torch.py`) builds `_hetmesh_native` in a temporary directory if it is not yet installed; that test requires a C++17 compiler, `libibverbs` development headers, and either `cmake` + `pybind11` or `uv`.

---

## 2. Building Native Libraries, Tests & Extensions

### CPU-Only C++17 Protocol Tests

Use a C++17 compiler and CMake `>= 3.20`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHETMESH_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### CMake Build Matrix

All runtime, plugin, and Python extension options default to `OFF`. Use a separate build directory per configuration:

| Component | Configure Flags | Requirements |
| --- | --- | --- |
| CPU protocol CTests (8 suites) | `-DHETMESH_BUILD_TESTS=ON` | C++17 compiler, `cmake>=3.20` |
| Verbs/IPC runtime + runtime CTests (10 suites) | `-DHETMESH_BUILD_RUNTIME=ON -DHETMESH_BUILD_TESTS=ON` | Linux, `libibverbs` development headers |
| CUDA device plugin | `-DHETMESH_BUILD_CUDA_BACKEND=ON` | CUDA toolkit and CUDA driver library |
| SUPA device plugin | `-DHETMESH_BUILD_SUPA_BACKEND=ON -DHETMESH_SUPA_ROOT=<sdk_root>` | Complete SUPA SDK containing `include/` and `lib/` or `lib64/` |
| Standalone Python (`_hetmesh_native`) | `-DHETMESH_BUILD_RUNTIME=ON -DHETMESH_BUILD_NATIVE_EXTENSION=ON` | Python headers, `pybind11>=2.12` (unless Torch build is also enabled) |
| PyTorch backend (`_hetmesh_torch`) | `-DHETMESH_BUILD_RUNTIME=ON -DHETMESH_BUILD_TORCH_EXTENSION=ON` | Python headers and `torch>=2.3` in the build interpreter |

To stage compiled libraries alongside the Python package via CMake:

```sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DHETMESH_BUILD_RUNTIME=ON \
  -DHETMESH_BUILD_NATIVE_EXTENSION=ON \
  -DHETMESH_BUILD_TORCH_EXTENSION=ON
cmake --build build-native -j
cmake --install build-native --prefix <package_parent>
```

### Python `pip` Opt-In Extension Build

`setup.py` builds `hetmesh._hetmesh_native` together with `hetmesh._hetmesh_torch` (automatically enabled when `torch` is importable in the build interpreter) and links both against one shared `libhetmesh.so`:

```sh
pip install "cmake>=3.20"
# Required only for standalone builds without PyTorch:
pip install "pybind11>=2.12"
HETMESH_BUILD_EXT=1 pip install --no-build-isolation -e .
```

When `torch` is present, CMake automatically inspects PyTorch's `_GLIBCXX_USE_CXX11_ABI` and bundled `pybind11` headers so both extensions share compatible C++ type bindings without manual version pinning.

---

## 3. Pure-CPU Planning Example

You can compile and verify transfer plans completely offline without opening a device or allocating transport buffers. In the example below, GPU 0 can send directly from tensor memory, while GPU 1 can receive only into `PINNED_HOST` memory and supports `H2D` copies. Link rates are in decimal gigabits per second:

```python
from hetmesh.contract import (
    BufferKind, ClusterTopology, CopyPath, DType, DirectionalVisibility,
    DispatchRecord, GpuCapability, GpuSpec, MobilityCapability, NicSpec,
    OrderingMode, PhysicalPlan, TransformationCapability, Visibility,
)
from hetmesh.planner import PlanCompiler


def capability(mode, paths):
    return GpuCapability(
        DirectionalVisibility(mode, mode), MobilityCapability(paths),
        OrderingMode.STREAM_EVENT, TransformationCapability(),
    )


source = capability(Visibility.TENSOR, CopyPath.D2D)
target = capability(Visibility.HOST_ONLY, CopyPath.H2D)
topology = ClusterTopology(
    snapshot_id="example",
    gpus=(
        GpuSpec(0, "a", "left", "d0", "tx", source),
        GpuSpec(1, "b", "right", "d1", "rx", target),
    ),
    nics=(NicSpec("tx", "left", 0, 200), NicSpec("rx", "right", 0, 100)),
    local_links=(), cross_rail_ratio=0.0, d2h_gbps=80, h2d_gbps=80,
)
record = DispatchRecord(0, (1,), 0, (0,), 4096, DType.BF16, DType.BF16)
plan: PhysicalPlan = PlanCompiler().compile_dispatch([record], topology)
route, = plan.routes
hop, = route.tree.hops
assert hop.dst_buffer is BufferKind.PINNED_HOST
print(route.assigned_bytes, hop.dst_buffer.name, plan.phase_count)
```

Expected output:

```text
4096 PINNED_HOST 1
```

Whenever hardware capabilities or topology change, use a new `snapshot_id` or call `PlanCompiler.invalidate_snapshot(...)` (or `PlanCache` eviction) so cached plans and edge colorings are regenerated cleanly.

---

## 4. Standalone Native Python (`_hetmesh_native`)

`hetmesh._hetmesh_native` accepts contiguous Python buffers and DLPack capsules without importing PyTorch. Device endpoints require `hetmesh.configure(...)` with a device plugin path and HCA configuration, whereas CPU endpoints run over loopback directly:

```python
from concurrent.futures import ThreadPoolExecutor
from hetmesh import _hetmesh_native as hm

a, b = hm.TransferEndpoint.create(), hm.TransferEndpoint.create()
ab = a.connect(b.local_descriptor())
ba = b.connect(a.local_descriptor())
with ThreadPoolExecutor(1) as pool:
    opening = pool.submit(a.open_session, ab, "weights")
    rx = b.open_session(ba, "weights")
    tx = opening.result()
    output = bytearray(4)
    work = tx.isend(b"mesh", tag=7)
    rx.recv(output, tag=7)
    work.wait()
    assert output == b"mesh"
    closing = pool.submit(tx.close)
    rx.close()
    closing.result()
```

---

## 5. Public C++17 SDK (`<hetmesh/hetmesh.hpp>`)

Compile C++ callers with `-std=c++17 -Ihetmesh/csrc/include` and link against `libhetmesh.so`. `configure_endpoint()` stores defaults without eagerly allocating staging memory or activating hardware contexts until needed:

```cpp
#include <hetmesh/hetmesh.hpp>
#include <cassert>

int main() {
    hetmesh::configure_endpoint({}, {});
    auto endpoint = hetmesh::TransferEndpoint::acquire();
    assert(!endpoint->activated());
    assert(endpoint->local_descriptor().control_port != 0);
    assert(!endpoint->has_staging());
}
```

Key configuration structs in [`hetmesh/csrc/include/hetmesh/config.hpp`](../hetmesh/csrc/include/hetmesh/config.hpp):
- **`EndpointConfig`**: `device_id`, `staging_slot_bytes` (default 1 MiB), `send_pool_slots` (8), `recv_pool_slots` (8), `max_slots_per_peer` (4), `qp_lanes_per_peer` (1), `gid_index` (0), `mtu` (4096), `tile_bytes` (1 MiB), `wr_chunk_bytes` (64 KiB), `pipeline_depth` (2).
- **`RuntimeOptions`**: `hca` (InfiniBand/RoCE device name), `port`, `select_by_pci`, `staging_class` (`HM_ALLOC_DEVICE_STAGING` or `HM_ALLOC_PINNED_HOST`).
- **`Rendezvous` & Groups**: Connect peers with `StoreRendezvous`, `TcpRendezvous`, or `CallbackRendezvous`; share `TransferEndpoint` across any number of `PeerSession` and `CommGroup` handles via `create_group(...)`.

---

## 6. PyTorch Distributed Integration (`hetmesh.torch`)

Importing `hetmesh.torch` registers `"hetmesh"` as an explicit `torch.distributed` backend without altering any device's default process group backend. If you use an out-of-tree PyTorch accelerator extension, import that extension before selecting its `torch.device`.

Save the snippet below as `pair.py` and launch with `torchrun --standalone --nproc-per-node=2 pair.py`:

```python
import torch
import torch.distributed as dist
import hetmesh.torch as hmt
from hetmesh.contract import AdmissionPolicy, HopKind
from hetmesh.runtime import PrimitiveKind, RankOp, RankProgram

dist.init_process_group("gloo")
hmt.configure(device_id=0)
pg = dist.new_group(backend="hetmesh")
rank = dist.get_rank()
data = torch.full((4,), 7 if rank == 0 else 0, dtype=torch.int32)
op = RankOp(0, PrimitiveKind.REGISTERED_WRITE, 0, 0,
            "send" if rank == 0 else "receive", 1 - rank, 0,
            HopKind.FABRIC_RDMA, 0, 0, 16, 16, 1)
program = RankProgram("pair", rank, AdmissionPolicy.UNCONSTRAINED,
                      None, (op,), (), (0,))
hmt.m2n(program, {0: data}, group=pg, async_op=True).wait()
assert torch.all(data == 7)
dist.barrier(group=pg)
hmt.group(pg).close()
dist.destroy_process_group()
```

### Usage Notes for PyTorch Workloads

- **Prepared Steady-State Replay**: Call `prepared = hmt.prepare(program, buffers, group=pg)` once to validate and register buffers, then replay with `hmt.m2n(prepared, group=pg)` across iterations.
- **Subgroups & Custom GPU IDs**: `RankProgram` instances reference global GPU IDs. By default `hmt.prepare()` maps global process group ranks (`dist.get_process_group_ranks(pg)`) to group-local ranks. Pass `peer_map={gpu_id: local_rank, ...}` when ranks use custom accelerator numbering.
- **Group Handle Access**: Use `hmt.group(pg)` to access the underlying `CommGroup` (for `isend`, `irecv`, `send`, `recv`, `barrier`), and `hmt.endpoint(pg)` to inspect the shared `TransferEndpoint`. Call `hmt.group(pg).close()` cleanly across all participants before `dist.destroy_process_group()`.

---

## 7. Writing a Custom Device Backend Plugin

To add support for a new accelerator runtime, build a shared module exporting `const HmBackendV1* hetmesh_backend_v1(void)` matching [`hetmesh/csrc/include/hetmesh/backend_abi.h`](../hetmesh/csrc/include/hetmesh/backend_abi.h):

1. Populate `abi_version = HM_BACKEND_ABI_VERSION`, `struct_size = sizeof(HmBackendV1)`, and `backend_name`.
2. Return `HmStatus` error codes from every function pointer; never let C++ exceptions cross the C boundary.
3. Implement `query_capabilities()` accurately (`default_visibility`, `alloc_visibility[3]`, `copy_paths`, `async_copy_paths`, `ordering`, and any hardware `HmAdapterDesc` entries).
4. Implement context, allocation (`HM_ALLOC_APP_TENSOR`, `HM_ALLOC_DEVICE_STAGING`, `HM_ALLOC_PINNED_HOST`), stream/event, async copy (`copy_async`, `copy_rects_async`), `transform_async`, `publish_external_write`, and IPC hooks (`export_ipc`, `open_ipc`, `close_ipc`).
5. Pass the compiled `.so` path via `hetmesh.configure(plugin_path=...)` or `hetmesh::configure_endpoint(...)`.
