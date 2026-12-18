# HetMesh

HetMesh compiles and executes tensor redistributions across heterogeneous accelerator meshes. Given distributed layouts or epoch-dynamic dispatch records, it chooses where to convert datatypes, which links and relays to traverse, and how to phase RDMA submissions into non-blocking schedules, then replays pre-bound transfer programs over a shared C++17 RDMA/IPC runtime.

![HetMesh System Architecture](docs/assets/hetmesh_overview.png)

## Key Capabilities

- **Immutable Plan Compilation (`hetmesh/contract/`, `hetmesh/planner/`)**: Combines Linux `sysfs` topology discovery, capability contracts (`GpuCapability`, `ClusterTopology`), conversion-aware replica trees, a two-stage BALP LP (`highspy`) with `beta`-specialized solvers and `beta=0` warm basis reuse, Hamilton rounding, and Algorithm 2 bipartite edge coloring.
- **Zero-Allocation Replay & Lowering (`hetmesh/runtime/`, `hetmesh/torch/`)**: Lowers cluster plans into rank-local `RankProgram` schedules executed via `PlanExecutor`, `ResidentArena`, `LocalForwarder` relays, and `hetmesh.torch` (`ProcessGroup`, `hmt.prepare`, `hmt.m2n`), plus standalone `cross_mesh_all_reduce`.
- **Isolated Multi-Group Native Runtime (`hetmesh/csrc/`)**: Shares one lazy process-wide `TransferEndpoint` across arbitrary `PeerSession` and `CommGroup` handles via per-peer 64-slot `Channel` isolation (split RX/TX queues, 32-bit `ImmTag`, 64-bit epoch retirement) and `PipelineEngine` (`RegisteredWrite`, `StagedTransfer`, `TiledTransfer`).
- **Pluggable Device Backend C ABI (`hetmesh/csrc/include/hetmesh/backend_abi.h`)**: Decouples `_hetmesh_native.so` (pure Python buffers and DLPack, zero PyTorch dependency) from optional `_hetmesh_torch.so` on top of one `libhetmesh.so`, with reference CUDA and SUPA plugins via `hetmesh_backend_v1()`.

## Repository Layout

| Path | Contents |
| --- | --- |
| [`hetmesh/contract/`](hetmesh/contract) | Capability, topology, demand, and immutable `PhysicalPlan` data contracts |
| [`hetmesh/planner/`](hetmesh/planner) | `sysfs` discovery, conversion placement, replica trees, BALP LP solver, rounding, coloring |
| [`hetmesh/runtime/`](hetmesh/runtime) | Rank lowering, `ResidentArena`, `LocalForwarder`, `PlanExecutor`, and `cross_mesh_all_reduce` |
| [`hetmesh/csrc/`](hetmesh/csrc) | C++17 runtime (`libhetmesh.so`), public headers, CUDA/SUPA plugins, Python/Torch bindings |
| [`hetmesh/torch/`](hetmesh/torch) | PyTorch `hetmesh` process-group registration and `hmt.prepare` / `hmt.m2n` helpers |
| [`benchmarks/`](benchmarks) | CPU planner, multi-rail P2P sweep, fused conversion, and M-to-N replay benchmarks |
| [`docs/`](docs) | Architecture specification, build/usage guide, benchmark recipes, and experimental results |
| [`tests/`](tests) | Python (`tests/python/`) and C++17 (`tests/cpp/`) unit and integration suites |

## Quickstart

Install Python dependencies and run the pure-CPU test suite (`Python >= 3.10`):

```sh
pip install -e ".[dev]"
python3 -m pytest tests/python
```

Build and run the CPU-only C++17 protocol test suite (`CMake >= 3.20`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHETMESH_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To build the native RDMA/IPC runtime alongside standalone (`_hetmesh_native`) and optional PyTorch (`_hetmesh_torch`) bindings:

```sh
HETMESH_BUILD_EXT=1 pip install --no-build-isolation -e .
```

See [Build, Installation & Usage Guide](docs/usage.md) for runnable Python/C++/PyTorch examples and full CMake flags (including CUDA and SUPA device plugins).

## Highlight Results

| Benchmark / Workload | Environment | Key Metric | Details |
| --- | --- | --- | --- |
| BALP LP planning & cached coloring | Single-core x86 CPU | `1.54 / 7.47 / 143.0 ms` (`G=8/32/128`), `0.18 ms` coloring | [`docs/results.md`](docs/results.md#5-planning--runtime-overhead) |
| Multi-rail P2P `RegisteredWrite` (64 MiB) | Dual 8xCUDA, 200 Gb/s RoCEv2 | **746 Gbps** uni / **1218 Gbps** duplex (4 rails); **13.0 us** 8 KiB P2P | [`docs/results.md`](docs/results.md#2-data-plane-scaling--fused-conversion) |
| Fused `CUDA -> SUPA` conversion (64 MiB) | 200 Gb/s RoCEv2 | **3.95-4.38 ms** (`BF16`, `FP16->BF16`, `FP32->BF16`, `BF16->INT8`) | [`docs/results.md`](docs/results.md#2-data-plane-scaling--fused-conversion) |
| Qwen3.5-35B-A3B RL weight sync (148.9 GB) | `8xCUDA -> 8xSUPA`, 2x200G | **1.94 s** (open-source) / **2.09 s** (paper), **9.4x-10.1x** over Host-BF16 | [`docs/results.md`](docs/results.md#3-cross-vendor-rl-policy-weight-synchronization) |
| 48-GPU asymmetric MoE training & replay | 48xSUPA, 200 Gb/s RoCEv2 | **49.83 s** E2E step (**+12.5%** throughput); **12.8 ms** 8->8 (`9.59x`) | [`docs/results.md`](docs/results.md#4-asymmetric-training-boundary-replay--planner-resilience) |

## Documentation

- [Architecture (`docs/architecture.md`)](docs/architecture.md) -- Layered design, BALP planning plane, lowering, runtime summary, and backend C ABI.
- [Native C++17 Runtime (`docs/csrc_architecture.md`)](docs/csrc_architecture.md) -- Four-tier TE/Peer/Channel/Group hierarchy, 64-slot channel isolation, `ImmTag` layout, cooperative retirement, and pool fairness.
- [Build & Usage (`docs/usage.md`)](docs/usage.md) -- CMake matrix, Python/C++ SDKs, runnable planner, loopback session, and PyTorch `ProcessGroup` examples.
- [Benchmarks (`docs/benchmarks.md`)](docs/benchmarks.md) -- Single-host loopback checks and distributed multi-node launch commands.
- [Experimental Results (`docs/results.md`)](docs/results.md) -- Curated cluster metrics, fused conversion ablations, RL policy sync, and planner scaling.

## License

Released under the [Non-Commercial Academic Research License](LICENSE) for peer review, academic evaluation, and non-commercial academic research.
