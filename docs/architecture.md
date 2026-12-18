# HetMesh Architecture

HetMesh separates **planning** from **execution** to deliver capability-aware, contention-bounded tensor redistribution across heterogeneous accelerator meshes. The **Planning Plane** compiles distributed tensor placements or dispatch records into an immutable `PhysicalPlan` strictly on CPU, allowing routes, conversions, and schedules to be inspected or cached without touching device hardware. The **Execution Plane** lowers each plan into rank-local operations (`RankProgram`) and replays prepared resources across training or policy-synchronization steps over a shared C++17 RDMA/IPC runtime (`libhetmesh.so`) and versioned device backend plugins.

![HetMesh System Architecture](assets/hetmesh_overview.png)

---

## 1. Immutable Data Contracts (`hetmesh/contract/`)

All communication between the planner and runtime passes through frozen dataclasses defined under `hetmesh/contract/`:

| Contract Group | Key Types | Role |
| --- | --- | --- |
| Capabilities (`capability.py`) | `GpuCapability`, `DirectionalVisibility`, `MobilityCapability`, `OrderingMode`, `TransformationCapability`, `AdapterSpec` | Declares per-direction buffer visibility (`HOST_ONLY`, `GPU_STAGING`, `TENSOR`), local copy paths (`D2D`, `H2D`, `D2H`, `IPC`, `DIRECT_LINK`, `PCIE_P2P`), synchronization semantics, and wire format adapters |
| Topology (`topology.py`) | `ClusterTopology`, `GpuSpec`, `NicSpec`, `LocalLinkSpec`, `SharedEngineSpec`, `PcieTopology` | Immutable cluster snapshot keyed by `snapshot_id`, binding each device to its domain, local interconnect, NIC attachment, and PCIe hierarchy |
| Demands (`demand.py`) | `TensorPlacement`, `DispatchRecord`, `LogicalDemand`, `ElementarySlice`, `ConversionSite` | Represents either AOT sharded layout remapping (`compile_layout`) or sparse epoch-dynamic transfers (`compile_dispatch`) partitioned into disjoint elementary slices |
| Plans (`plan.py`) | `PhysicalPlan`, `RoutedSlice`, `DeliveryTree`, `Hop`, `HopKind`, `BufferKind`, `SubmissionOrder`, `AdmissionPolicy` | Immutable compiled output specifying conversion sites, multi-hop delivery trees, integer byte quotas, and per-rank phase schedules |

---

## 2. Planning Plane (`hetmesh/planner/`)

```mermaid
flowchart LR
    A["Topology & GpuCapability"] --> B["Conversion & Slice Lowering"]
    B --> C["Replica Tree Enumeration"]
    C --> D["Two-Stage BALP LP (highspy)"]
    D --> E["Hamilton Quota Rounding"]
    E --> F["Alg. 2 Bipartite Coloring"]
    F --> G["Immutable PhysicalPlan"]
    A -. "snapshot_id" .-> H["PlanCache / EdgeColorCache"]
    H -. "reuse / warm basis" .-> D
```

1. **Topology Discovery & Contention Modeling (`discovery.py`, `resources.py`)**:
   `discover_pcie_topology()` inspects Linux `sysfs` to capture host bridge domains and PCIe switch trees. `ResourceModel` creates explicit resource constraints (`ResourceRow`, `Column`) for NIC egress/ingress, cross-rail fabric gates, local copy/relay links, and shared copy/conversion engines using decimal bandwidth units (`GBPS_TO_BYTES_PER_SEC`).
2. **Conversion Placement & Format Semantics (`adapters.py`, `lowering.py`)**:
   `resolve_conversions()` and `resolve_demand_conversion()` determine whether datatype casts or quantization execute at the sender (`CONVERT_PACK`) or receiver (`CONVERT_UNPACK`), respecting reduction-axis completeness and companion FP32 row scales. Bit-exact NumPy reference helpers (`cast_fp16_to_bf16_trunc`, `cast_fp32_to_bf16_trunc`, `compute_row_scales_fp32`, `quantize_bf16_to_int8_per_row`) anchor compile-time sizing and runtime verification.
3. **Replica Trees (`replica.py`)**:
   For multi-destination deliveries sharing a source slice, `enumerate_trees()` and `build_candidate_columns()` construct multi-domain trees that deduplicate expensive cross-mesh RDMA hops (per-node or per-domain) and fan out over intra-domain direct links or PCIe switches.
4. **Two-Stage Bottleneck-Aware Linear Program (`balp.py`, `unicast.py`)**:
   Backed by `highspy`, `solve_balp()` runs two sequential LPs:
   - **Stage 1**: Minimizes peak bottleneck resource completion time across all network, cross-rail, and local relay constraints.
   - **Stage 2**: Minimizes total aggregate busy time (eliminating unnecessary relays and cross-rail detours) subject to remaining within the allowed peak slack.
   For eligible unicast matrices, `unicast.py` (`UnicastRailSpec`, `solve_unicast_rail_matrix`) specializes on the cross-rail-to-same-rail bandwidth ratio `beta`:
   - At `beta = 1` (full-bisection cross-rail fabrics), the formulation decomposes into independent endpoint allocations under a shared peak bound.
   - For `0 < beta < 1`, cold solves use column generation over relay paths.
   - At `beta = 0`, `PersistentUnicastSession` retains both HiGHS simplex bases for millisecond warm replanning when traffic volumes change within compatible bounds.
5. **Rounding, Edge Coloring & Caching (`rounding.py`, `coloring.py`, `compiler.py`)**:
   - **Hamilton Rounding**: `round_demand_quotas()` and `round_solution()` convert continuous LP flows into integer byte assignments while preserving exact conservation within theoretical `rounding_error_bound()` guarantees.
   - **Algorithm 2 Edge Coloring**: `color_bipartite_edges()` and `build_submission_orders()` schedule transfer edges into conflict-free bipartite matching phases (`EdgeColorCache`), preventing receive-port fan-in saturation when paired with bounded in-flight windows.
   - **Plan Reuse**: `PlanCompiler` caches compiled `PhysicalPlan` instances in `PlanCache`. Whenever topology or device capabilities change, callers supply a new `snapshot_id` or invalidate the snapshot.

---

## 3. Lowering, Python Runtime & PyTorch Integration (`hetmesh/runtime/`, `hetmesh/torch/`)

- **Rank Lowering (`lowering.py`)**: `lower_plan_to_program()` projects a cluster-wide `PhysicalPlan` onto a single rank's `RankProgram`, emitting ordered `RankOp` records (`PrimitiveKind.REGISTERED_WRITE`, `STAGED_TRANSFER`, `TILED_TRANSFER`), intra-mesh `LocalTransfer` descriptors, `RegionRequirement` tags (distinguishing payload, companion scale, and mirrored replicas), and strided `CopyRectSpec` pack descriptors.
- **Prepared Execution & Arenas (`executor.py`, `arena.py`)**: `PlanExecutor` and `PreparedExecution` pre-bind routes, RDMA registrations, and views into pre-allocated `ResidentArena` slabs (`ArenaLayout`, `ArenaSlice`, `pack_arena`) so steady-state training steps execute without allocation or planning overhead.
- **Intra-Mesh Relays (`local.py`)**: `LocalForwarder` delegates local relay and fan-out hops to either `NativeCollectiveForwarder` or `IpcForwarder` when multi-domain routing spans intra-mesh paths.
- **PyTorch Distributed Backend (`backend.py`, `hetmesh/torch/__init__.py`)**: Importing `hetmesh.torch` registers the `"hetmesh"` process group backend without hijacking existing device defaults (including private/out-of-tree PyTorch devices). `BackendHetMesh` exposes `hmt.prepare()`, `hmt.m2n()`, `hmt.group(pg)`, `hmt.endpoint(pg)`, tagged P2P (`isend`/`irecv`/`send`/`recv`), and a group-scoped `barrier`.
- **Cross-Mesh Collectives (`collectives.py`)**: `cross_mesh_all_reduce` and `make_torch_cross_mesh_hooks()` implement hierarchical reduction by reducing within each mesh, exchanging one whole reduced tensor between mesh representatives over HetMesh, and broadcasting within each mesh.

---

## 4. Native C++17 Runtime (`hetmesh/csrc/`)

> For a deep dive into the four-tier ownership model (`TransferEndpoint` -> Peer Connection -> `Channel` -> `PeerSession` / `CommGroup`), cardinality rules, `ImmTag` wire layout, cooperative retirement FSM, staging fairness, and PyTorch `StoreAdapter` design, see [Native C++17 Runtime Architecture](csrc_architecture.md).

The native runtime compiles into one shared library `libhetmesh.so`, structured across six cohesive modules under `hetmesh/csrc/core/`:

| Directory | Files | Responsibilities |
| --- | --- | --- |
| `device/` | `backend.{hpp,cpp}` | Dynamic loading (`dlopen`) and lifecycle wrapper around `HmBackendV1` |
| `memory/` | `registration.{hpp,cpp}`, `staging.{hpp,cpp}` | Peer-isolated `MrCache` and bounded `SharedStagingPool` send/receive arenas |
| `transport/` | `control.{hpp,cpp}`, `wire.{hpp,cpp}`, `rdma.{hpp,cpp}`, `ipc.{hpp,cpp}` | TCP control plane (`ControlChannel`), wire framing, `libibverbs` RDMA RC transport, and IPC handles |
| `endpoint/` | `endpoint.cpp`, `peer_manager.{hpp,cpp}`, `peer_session.cpp`, `channel_table.hpp` | Lazy process `TransferEndpoint`, `RuntimeContext`, `PeerManager` link reuse, 64-slot `ChannelTable`, `PeerSession` |
| `group/` | `rendezvous.cpp`, `comm_group.cpp` | `StoreRendezvous`, `TcpRendezvous`, `CallbackRendezvous`, `CommGroup` membership and collective barriers |
| `execution/` | `channel.{hpp,cpp}`, `protocol.{hpp,cpp}`, `credits.hpp`, `admission.hpp`, `completion.hpp`, `program.cpp`, `prepare.cpp`, `progress.{hpp,cpp}`, `copy_worker.hpp`, `p2p.cpp`, `rdma_transfer.cpp`, `registered.cpp`, `staged.cpp`, `tiled.cpp`, `pipeline_internal.hpp` | Deterministic channel protocol state machines, `PipelineEngine`, Single Progress Owner loop, async `CopyWorker`, and the three transfer primitives |

### Key Runtime Design Mechanisms

- **Lazy Process-Level `TransferEndpoint` & `PeerManager` Reuse**: Each process lazily acquires a single `TransferEndpoint` per configured device (`TransferEndpoint::acquire()` or `RuntimeContext`). Hardware RDMA contexts and bounded `SharedStagingPool` arenas activate only on first non-CPU group or session use. Establishing new `CommGroup` or `PeerSession` instances over an existing peer pair reuses the underlying TCP/RDMA transport via `PeerManager`.
- **Per-Peer 64-Slot `Channel` Isolation**: Multiple concurrent groups or sessions sharing an endpoint never interleave or misdeliver messages. Each peer link hosts up to 64 concurrent `Channel` instances indexed by channel ID in a 32-bit RDMA immediate tag (`ImmTag`), paired with a 64-bit `epoch` to prevent late completions from colliding after channel closure. Within each channel, TX and RX maintain independent submission and completion queues so traffic in one direction does not block the other. If a group is destroyed without calling `close()`, its channel lease is quarantined rather than immediately recycled.
- **Deterministic Credit, Admission & Completion State Machine**: Staging transfers (`StagedTransfer`, `TiledTransfer`) exchange explicit slot credits (`credits.hpp`) to bound memory consumption (`SharedStagingPool`) while preventing receiver overrun. `AdmissionConfig` enforces `UNCONSTRAINED`, `WINDOW`, or `PHASE_BARRIER` pacing aligned with Algorithm 2 submission phases. Both sender and receiver synchronize through explicit completion tracking (`completion.hpp`) so `receiver-ready` means all device writes and unpack conversions have completed on the target buffer.
- **Pipelined `TiledTransfer` & Eager Streams**: Chunked device transfers overlap sender pack/convert, RDMA `Write-with-Immediate`, and receiver unpack over dedicated `HmStream` queues provisioned eagerly at `PipelineEngine` hardware initialization (`pipeline_internal.hpp`), avoiding lazy stream contention with concurrent intra-mesh collectives. A `Single Progress Owner` fast path advances RDMA CQs directly in the calling thread (`Work::wait()`) while offloading device/host copy steps to a dedicated `CopyWorker`.

```mermaid
sequenceDiagram
    participant SP as Sender Stream (Pack/Convert)
    participant RDMA as RDMA Fabric (Write-with-Imm)
    participant RU as Receiver Stream (Unpack)
    Note over SP,RU: Pre-bound Peer Channel & Staging Slots (e.g. Slot 0, Slot 1)
    RDMA-->>SP: Initial RX Slot Credits (c0, c1)
    SP->>RDMA: Tile 0 ready (D2D/Transform -> Slot 0)
    RDMA->>RU: Tile 0 Write-with-Imm (ImmTag: ch, seq, slot 0)
    par Overlap Tile 1 & Tile 0
        SP->>RDMA: Tile 1 ready -> RDMA Write-with-Imm (Slot 1)
    and
        RU->>RU: Record event / Unpack Tile 0 to dst tensor
        RU-->>RDMA: Control Credit Return (Slot 0 free)
    end
    RDMA->>SP: Credit c0 received -> Pack Tile 2 into Slot 0
    Note over SP,RU: Receiver marks op receiver-ready after final tile unpack completes
```

- **Decoupled Python Extension ABI**: Both Python extensions link dynamically against the same `libhetmesh.so` so they share one process-wide `TransferEndpoint` registry:
  - `_hetmesh_native.so` (`native_binding.cpp`): Standalone Python extension accepting contiguous buffer protocol objects and DLPack capsules with zero PyTorch (`torch`/`c10`) dependencies.
  - `_hetmesh_torch.so` (`torch_binding.cpp`): PyTorch `ProcessGroup` backend automatically compiled against PyTorch's `_GLIBCXX_USE_CXX11_ABI` and bundled `pybind11` internals.

---

## 5. Pluggable Device Backend ABI (`hetmesh/csrc/include/hetmesh/backend_abi.h`)

Device support is isolated behind a single C99/C11-compatible symbol exported by runtime plugins:

```c
const HmBackendV1* hetmesh_backend_v1(void);
```

All functions in `HmBackendV1` (`HM_BACKEND_ABI_VERSION == 1`) return `HmStatus` error codes (`HM_OK`, `HM_ERR_INVALID_ARG`, `HM_ERR_UNSUPPORTED`, `HM_ERR_NO_MEMORY`, `HM_ERR_DEVICE`, `HM_ERR_INTERNAL`), forbidding C++ exceptions across the plugin boundary. Plugins declare:
- Context management, PCI BDF lookup (`device_pci_bus_id` for NIC affinity selection), and pointer ownership (`pointer_device`).
- Allocator hooks parameterized by `HmAllocationClass` (`HM_ALLOC_APP_TENSOR`, `HM_ALLOC_DEVICE_STAGING`, `HM_ALLOC_PINNED_HOST`) and `HmMemoryUsage` flags (`RDMA`, `IPC`).
- Capability tables (`HmCapabilities`): per-allocation directional visibility, async copy bitmasks (`copy_paths`, `async_copy_paths`), synchronization mode (`HM_ORDER_STREAM_EVENT` or `HM_ORDER_BLOCKING_SYNC`), and fused kernel descriptors (`HmAdapterDesc`).
- Asynchronous stream/event primitives, contiguous and 2D strided rectangle copies (`copy_async`, `copy_rects_async`), in-stream format adapters (`transform_async`), RDMA target visibility publication (`publish_external_write`), and IPC memory sharing (`export_ipc`, `open_ipc`, `close_ipc`).

Reference plugins ship under [`hetmesh/csrc/backends/cuda/cuda_backend.cu`](../hetmesh/csrc/backends/cuda/cuda_backend.cu) and [`hetmesh/csrc/backends/supa/supa_backend.cpp`](../hetmesh/csrc/backends/supa/supa_backend.cpp).
