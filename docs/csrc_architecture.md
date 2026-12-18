# Native C++17 Runtime Architecture (`hetmesh/csrc/`)

HetMesh's native C++17 runtime (`libhetmesh.so`) is organized around a strict four-tier ownership hierarchy spanning physical device endpoints, multiplexed peer connections, per-peer logical isolation channels, and upper communication views. The same core library backs the public C++17 SDK ([`<hetmesh/hetmesh.hpp>`](../hetmesh/csrc/include/hetmesh/hetmesh.hpp)), the PyTorch-free Python extension (`_hetmesh_native.so`), and the optional PyTorch `c10d` extension (`_hetmesh_torch.so`).

```mermaid
flowchart TD
    classDef app fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b
    classDef view fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a
    classDef chan fill:#eef2ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
    classDef link fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#78350f
    classDef res fill:#f8fafc,stroke:#475569,stroke-width:1.5px,color:#0f172a

    APP(["Applications: C++17 SDK / Standalone Python (_hetmesh_native) / PyTorch c10d (_hetmesh_torch)"]):::app
    APP --> PS("PeerSession (2-Party Direct P2P: holds 1 Channel directly)"):::view
    APP --> CG("CommGroup (N-Party Group: group_uid + peer_rank -> Channel map via Rendezvous)"):::view
    PS --> CH{{"Channel (Pairwise Logical Isolation 0..63, Dual P2P+M2N Domains, Retirement FSM)"}}:::chan
    CG --> CH
    CH --> PC("Physical Peer Link (PeerManager: 1 TCP ControlChannel + N QP Lanes + ChannelTable[64] + ChannelMux)"):::link
    PC --> TE{{"Lazy Shared TransferEndpoint (Process+GPU UUID, Unordered Across Channels)"}}:::link
    TE --> MEM[("Shared Memory Pools (MrCache owner+gen / Per-TE SharedStagingPool CREDIT_GRANT)")]:::res
    TE --> PROG("PipelineEngine & Progress (Single Progress Owner + CopyWorker + Eager Pack/Unpack Streams)"):::res
    TE --> ABI(["Single-Entry C ABI: hetmesh_backend_v1() (CUDA / SUPA / Custom Plugins)"]):::res
```

```text
Process A                                            Process B
+-------------------------------+                    +-------------------------------+
| PP CommGroup   (Ch 0)         |                    | PP CommGroup   (Ch 2)         |
| Embed CommGroup (Ch 1)        |                    | Embed CommGroup (Ch 0)        |
| RL PeerSession  (Ch 2)        |                    | RL PeerSession  (Ch 5)        |
+---------------+---------------+                    +---------------+---------------+
                |   asymmetric local/remote ChannelRoute IDs (0..63) |
                v                                                    v
       TransferEndpoint A ================================== TransferEndpoint B
       (1 TCP ControlChannel, N QP Lanes, IPC, MrCache, SharedStagingPool, Progress)
```

---

## 1. Four-Tier Ownership Model & Cardinality

> **Invariant:** `TransferEndpoint` owns physical device, memory, and progress resources; `PeerManager` owns the unique physical link between a pair of endpoints; `Channel` owns an isolated logical communication domain between that pair; `PeerSession` and `CommGroup` are upper views layered over `Channel`; and `PreparedTransfer` / `Work` own bound execution state and completion handles.

| Tier / Abstraction | Source Header / Module | Core Ownership & Responsibilities |
| --- | --- | --- |
| **`TransferEndpoint` (TE) & `RuntimeContext`** | [`endpoint.hpp`](../hetmesh/csrc/include/hetmesh/endpoint.hpp), `endpoint/endpoint.cpp` | Lazy singleton per `(Process, GPU)` paired with a 128-bit `EndpointId` UUID and `incarnation`; owns the device plugin (`BackendLibrary`), listener, peer table, `MrCache`, bounded `SharedStagingPool` arenas, `PipelineEngine`, and `Progress`. Cross-channel ordering is intentionally unconstrained. `RuntimeContext` indexes multiple TEs when one process manages multiple accelerators. |
| **`PeerManager`, `ControlChannel`, `ChannelTable`, `ChannelMux` & `PendingWriteTable`** | `endpoint/peer_manager.*`, `endpoint/channel_table.hpp`, `execution/channel.*`, `transport/control.*` | Maintains at most one physical `PeerEntry` (one multiplexed `TCP_NODELAY` `ControlChannel`, N RDMA QP lanes, and local IPC links) per remote TE. Hosts per-peer `ChannelTable` (`slots_[64]`, monotonic 64-bit epochs, quarantine bits), `ChannelMux` O(1) receive demuxing, and 64-bit `PendingWriteTable` cookies. |
| **`Channel`** | `execution/channel.{hpp,cpp}` | Pairwise logical isolation domain (`0..63` per peer link) identified by `ChannelRoute`. Separates P2P (independent TX queue and RX tag matcher) from Prepared M2N (`fixed_` vs `dynamic_` 64-bit `op_seq` masks) and runs the cooperative retirement state machine. Channels never leak packets across groups or block one another. |
| **`PeerSession` & `ExportedRegion`** | [`session.hpp`](../hetmesh/csrc/include/hetmesh/session.hpp), `endpoint/peer_session.cpp` | 2-party direct point-to-point view holding a single `Channel` directly without `Rendezvous` or `CommGroup`. Negotiates symmetric `SESSION_OPEN`/`ACCEPT`/`REJECT` by string key, exposes `isend`/`irecv`/`send`/`recv`, and supports generation-guarded one-sided writes via `ExportedRegion`. |
| **`CommGroup` & `Rendezvous`** | [`comm_group.hpp`](../hetmesh/csrc/include/hetmesh/comm_group.hpp), [`rendezvous.hpp`](../hetmesh/csrc/include/hetmesh/rendezvous.hpp), `group/*` | N-party logical group owning `group_uid` (used during bootstrap handshake and host control bookkeeping, never encoded on the RDMA wire) and a `channels_[peer_rank]` mapping table. Focuses on heterogeneous P2P, control-plane `barrier`, and `prepare`/`prepare_stages`/`execute`/`execute_stage`. |
| **`PipelineEngine`, `Progress`, `SharedStagingPool` & `MrCache`** | `execution/*`, `memory/*`, `device/*` | Executes `RegisteredWrite`, `StagedTransfer`, and `TiledTransfer` under the `Single Progress Owner` coordinator, offloading blocking copies to `CopyWorker` while sharing bounded staging arenas and generation-checked MR registrations across all groups. |

### Object Cardinality & Multi-Process Sharing

| Relationship | Cardinality | Architectural Rationale |
| --- | :---: | --- |
| `Process -> GPU` | `1 : N` | A single process may acquire independent `TransferEndpoint` instances across devices via `RuntimeContext` |
| `Physical GPU -> Process` | `1 : N` | Multiple independent processes may share one physical GPU concurrently without conflict |
| `(Process, GPU) -> TE` | `1 : 1` | Lazily shared per `(Process, Device)`; repeated `create_group()` or `open_session()` calls reuse the same TE |
| `TE -> Physical Peer Link` | `1 : N` | One persistent TCP control stream and QP set per remote `(EndpointId, incarnation, compat_hash)` |
| `Physical Peer Link -> Channel` | `1 : 64` | Up to 64 active isolated channels per peer pair, freeing TE-wide peer scaling from a global 64-group cap |
| `TE -> Active RDMA NIC` | `1 : 1` | Each TE binds one active HCA (`TransportPath{nic, lane}` and `domain_id` in `MrCache` preserve future multi-NIC expansion) |
| `Physical NIC -> TE` | `N : 1` (shared) | Multiple devices or co-resident processes share a fabric HCA cleanly |

Because RDMA `ibv_pd`, MRs (`lkey`/`rkey`), QPs, device virtual addresses, and control sockets are all process-private, co-resident processes sharing the same physical GPU own distinct 128-bit `EndpointId` UUIDs and distinct listening ports. Peer identity (`PeerKey`) is strictly keyed by remote `EndpointId`, `incarnation`, and `compat_hash`; `pci_bdf` acts only as locality metadata for HCA affinity selection and local IPC eligibility.

---

## 2. Two-Stage Lazy Activation & Two-Layer Connection Establishment

```mermaid
flowchart LR
    A["configure_endpoint() / hmt.configure()"] -->|"0 contexts, 0 buffers, 0 sockets"| B["TransferEndpoint::acquire()"]
    B -->|"Metadata / descriptor query only"| C["connect() or create_group()"]
    C -->|"activate(): dlopen plugin + HmContext + ControlListener"| D["Peer Link (QP/IPC)"]
    D -->|"First prepare() needing staging"| E["Lazy SharedStagingPool Arena"]
```

- **Deferred Resource Allocation**: Calling `configure_endpoint()` stores validated defaults without loading device plugins, opening sockets, or allocating device memory. Calling `TransferEndpoint::acquire()` creates the lazy endpoint handle whose control listener activates once via `std::once_flag` on the first `connect()` or `create_group()`, and whose `SharedStagingPool` arenas allocate only when a staged or tiled program is prepared (zero-copy `RegisteredWrite` workloads consume 0 B of staging memory). Updating configuration after activation fails explicitly rather than silently spawning a conflicting TE.

### Layer 1: Direct Endpoint Links & `PeerSession`

For dynamic 2-party workloads (such as disaggregated KV-cache transfer or asymmetric worker pairing) without a fixed world barrier:
1. Applications exchange `EndpointDescriptor` (128-bit `endpoint_id`, `incarnation`, `control_host`, `control_port`, `device_id`, `pci_bdf`, `backend_name`, `compat_hash`) out-of-band.
2. Calling `te->connect(remote, deadline)` connects to the peer's persistent `ControlListener`. Unilateral connection from either side succeeds, and simultaneous mutual dials resolve deterministically by comparing `EndpointId` so both sides converge onto the same single `ControlChannel`.
3. Calling `te->open_session(peer, key, deadline)` runs a symmetric `SESSION_OPEN` / `SESSION_ACCEPT` / `SESSION_REJECT` handshake over TCP: concurrent mutual opens with matching keys merge deterministically, duplicate opens on an active key are rejected, and closed sessions reallocate fresh channel epochs. One-sided direct writes operate through capability-checked `ExportedRegion` leases tracking access mode (`READ_ONLY` or `REMOTE_WRITE`), monotonic `generation`, and owner lifetime.

### Layer 2: Generic `Rendezvous` & N-Party `CommGroup`

`CommGroup` decouples group membership from any specific cluster manager via the minimal [`Rendezvous`](../hetmesh/csrc/include/hetmesh/rendezvous.hpp) interface (`all_gather(BootstrapRound, local_bytes, deadline)`):
- Built-in implementations include `StoreRendezvous` (wrapping `BootstrapStore`), standalone `TcpRendezvous` (supporting ephemeral port `0` binding on the coordinator), and `CallbackRendezvous`, avoiding external MPI or KV-store dependencies.
- During `create_group()`, participants gather `GroupDescriptor` records, map group-local ranks to peer descriptors, connect lazily as needed (`eager_connect = true` or deferred until `prepare()` populates `channels_[peer_rank]` via `ensure_peers()` / `ensure_rank()`), avoiding `O(N^2)` eager channel exhaustion on sparse cross-mesh boundaries.
- After bootstrap discovery, runtime control messages (`QP_INFO`, `MR_DESC`, `IPC_HANDLE`, `CREDIT_GRANT`, `CREDIT_RETURN`, `SYNC_BARRIER`, `CHANNEL_CLOSE`, `RTS`, `CTS`, `BARRIER`, `ABORT`) travel over the persistent `TCP_NODELAY` `ControlChannel`, whose non-blocking outgoing path uses an atomic `has_outgoing` flag for lock-free fast-path flushes.

---

## 3. Per-Peer 64-Slot `Channel` Isolation & Wire Protocol

Multi-group sharing rests on separating **outbound addressing** (`CommGroup -> Channel -> wire`) from **inbound demultiplexing** (`wire -> PeerConnection -> ChannelMux -> Channel`):

1. **Sender Path**: Each `CommGroup` holds per-peer `ChannelRoute { peer, local_id, local_epoch, remote_id, remote_epoch }`. Asymmetric group setups need not assign matching local slot IDs on both sides: outbound control frames and RDMA writes always carry `remote_id` in the wire header, while `group_uid` stays off the wire.
2. **Receiver Demux**: RDMA CQ polling and `ControlChannel` reads already know which physical `PeerHandle` delivered the event. `(PeerHandle, local_channel_id)` therefore indexes `ChannelMux::slots_[64]` directly in $O(1)$ time and verifies `epoch` monotonicity before queueing the signal onto that channel.

### 32-Bit `ImmTag` & 64-Bit `wr_id` Wire Separation

[`hetmesh/csrc/core/execution/program.cpp`](../hetmesh/csrc/core/execution/program.cpp) and [`wire.hpp`](../hetmesh/csrc/core/transport/wire.hpp) encode remote dispatch strictly in 32-bit RDMA `imm_data` while preserving the full 64-bit RDMA `wr_id` for local completion lookup via `PendingWriteTable`:

| Bit Range | Width | `ImmTag` Field | Valid Values & Purpose |
| --- | :---: | --- | --- |
| `31..30` | 2 bits | `kind` | `0..2`: transfer kind; `3`: `RETIRE_FENCE` end-of-channel marker |
| `29..24` | 6 bits | `channel_id` | `0..63`: receiver-side slot inside the peer's `ChannelTable` |
| `23..18` | 6 bits | `op_seq` | `0..63`: operation index inside the channel (`fixed_` or `dynamic_` slot) |
| `17..11` | 7 bits | `slot_id` | `0..126`: shared staging slot; `127`: `P2P_SLOT` |
| `10..0` | 11 bits | `chunk_idx` | `0..2047`: chunk index within the operation |

Meanwhile, `PendingWriteTable` stamps `wr.wr_id` with an opaque `(index, generation)` 64-bit cookie mapping completed local WQEs directly back to `{ local_epoch, peer, local_channel_id, lane, op_seq, slot_id, chunk_idx, kind }`.

### Dual Submission Domains Within Each `Channel`

```text
Channel (pairwise logical isolation, op_seq 0..63)
|-- P2P Domain (dynamic_ slots, split RX/TX queues, zero head-of-line blocking)
|   |-- TX Queue: FIFO per (channel, tag), controlled RTS/CTS above threshold
|   `-- RX Matcher: independent (tag, msg_seq) matching
|-- Prepared M2N Domain (fixed_ prefix slots, frozen lane & MR owners per step)
`-- Control Barrier (SYNC_BARRIER / BARRIER frames, 0 data-slot contention)
```

- **Independent P2P Queues (`dynamic_` slots)**: `p2p.cpp` separates TX submission and RX tag matching (`(tag, msg_seq)` FIFO per tag) across peers and directions so a blocked send never stalls concurrent receives or distinct tags. Large P2P payloads above eager thresholds transition to controlled `RTS`/`CTS` handshakes bounded by receiver targets.
- **Prepared M2N Domain (`fixed_` prefix slots)**: `CommGroup::prepare()` and `prepare_stages()` pre-validate `TransferProgram` topologies (`AdmissionConfig::UNCONSTRAINED`, `WINDOW`, or `PHASE_BARRIER`), freeze lane bindings and `op_seq` slots via `Channel::bind_prepared()`, and keep active `OpBinding` tensor owners and MR records alive across repeated steps (`execute(step)`).
- **Control `barrier()`**: Uses dedicated `BARRIER` control frames on the channel without consuming `op_seq` data slots or blocking unrelated peer channels.

---

## 4. Cooperative Retirement, Shared Memory Pools & Execution Progress

```mermaid
stateDiagram-v2
    [*] --> ACTIVE
    ACTIVE --> CLOSING: begin_close() / reject new ops
    CLOSING --> DRAINING: pending writes & events drained
    DRAINING --> FENCING: send RETIRE_FENCE (kind=3) on used lanes
    FENCING --> RETIRED: peer fences & close ack observed
    ACTIVE --> QUARANTINED: uncoordinated destruction
    CLOSING --> QUARANTINED: fence timeout / peer loss
    RETIRED --> [*]
```

- **Cooperative Retirement & Quarantine**: Calling `close()` on `PeerSession` or `CommGroup` drives every channel cleanly through `ACTIVE -> CLOSING -> DRAINING -> FENCING -> RETIRED`, posting an RDMA `RETIRE_FENCE` (`kind = 3`) on every QP lane touched by that channel before recycling the slot ID and advancing the 64-bit epoch. If a handle is destroyed without `close()` or times out mid-flight, `ChannelTable::release()` moves the slot to `QUARANTINED` (`TransferEndpoint::State::quarantined` retains underlying leases until teardown) so stale CQ completions cannot alias subsequent allocations.
- **Receiver-Exclusive `SharedStagingPool` (`memory/staging.{hpp,cpp}`)**: Instead of allocating $O(N)$ per-peer static staging memory, each TE allocates one bounded contiguous send arena and one receive arena lazily per active hardware endpoint. Receivers grant exclusive leases per slot (`CREDIT_GRANT(op_id, slot_id, generation, remote_addr, rkey)`), guaranteeing that concurrent remote senders never overwrite live staging slices; releases and credit waits track `(peer_id, channel)` ownership with wait-queue fairness so speculative transfers on one channel cannot starve progress on another.
- **Owner-Verified `MrCache` (`memory/registration.{hpp,cpp}`)**: Indexes registered memory by `{ base_addr, byte_size, device_id, domain_id, access_flags, owner_generation }` plus `owner_token`, preventing stale cached keys from colliding when framework caching allocators recycle device virtual addresses.
- **Single Progress Owner & `CopyWorker` Overlap (`execution/progress.{hpp,cpp}`, `copy_worker.hpp`)**: Calling threads running synchronous `execute()` or `Work::wait()` acquire `Progress::Guard` directly, driving RDMA CQ polling, control credit flushes, and device event checks in place with zero per-step thread creation or per-chunk heap allocations. Non-async copies (such as `HM_PATH_HOST_COPY` CPU copies above threshold) offload to background `CopyWorker` threads so local copies overlap with active RDMA transfers without stalling CQ progress. `PipelineEngine` creates dedicated `pack` and `unpack` streams eagerly inside its hardware state constructor so packed/converted pipelines never contend on lazy stream allocation with concurrent intra-mesh collectives.

---

## 5. Directory Organization & Python/PyTorch Binding Layer

```text
hetmesh/csrc/
|-- include/hetmesh/          # Public C++17 SDK (hetmesh.hpp) & plugin C ABI (backend_abi.h)
|-- core/
|   |-- endpoint/             # TransferEndpoint, PeerManager, PeerSession, ChannelTable
|   |-- group/                # CommGroup, StoreRendezvous, TcpRendezvous, CallbackRendezvous
|   |-- execution/            # Channel, ChannelMux, protocol FSM, Progress, PipelineEngine, 3 primitives
|   |-- transport/            # ControlChannel (TCP), ImmTag/ControlFrame wire, libibverbs RDMA, IPC
|   |-- memory/               # MrCache (owner + generation), SharedStagingPool (bounded leases)
|   `-- device/               # BackendLibrary (dlopen) and stream/event helpers
|-- binding/
|   |-- native_binding.cpp    # _hetmesh_native.so (Python buffers + DLPack, zero Torch dependency)
|   |-- python_buffer.hpp     # Buffer protocol & DLPack capsule extraction
|   |-- torch_binding.cpp     # _hetmesh_torch.so (c10d::Backend, P2P, barrier, M2N extensions)
|   |-- store_adapter.hpp     # c10d::Store adapter (single outermost PrefixStore strip)
|   `-- compat.hpp            # Compile-time PyTorch 2.3 / 2.9 c10d virtual API adaptation
`-- backends/
    |-- cuda/cuda_backend.cu
    `-- supa/supa_backend.cpp
```

- **Shared `libhetmesh.so` & Dual Bindings**: Both `_hetmesh_native.so` and `_hetmesh_torch.so` dynamically link the exact same `libhetmesh.so`, ensuring a process combining standalone Python buffer/DLPack transfers, C++ SDK calls, and PyTorch `ProcessGroup` instances shares one `TransferEndpoint` registry.
- **Cross-Vendor `StoreAdapter` & PyTorch Compatibility**: When creating a process group (`dist.new_group(backend="hetmesh")`), PyTorch wraps the store twice (`group_name/` around `device_type/`). [`store_adapter.hpp`](../hetmesh/csrc/binding/store_adapter.hpp) strips strictly the single outermost device `PrefixStore` layer (`outer->getUnderlyingStore()`), preserving group isolation while allowing heterogeneous meshes (e.g., `cuda` and `supa` ranks) to rendezvous over the same `group_name/` keys. [`compat.hpp`](../hetmesh/csrc/binding/compat.hpp) adapts PyTorch 2.3 and 2.9 `c10d::Backend` virtual signatures cleanly, implementing heterogeneous P2P (`send`, `recv`, `batch_isend_irecv`), `barrier`, and M2N extensions (`hmt.prepare`, `hmt.m2n`) while leaving intra-mesh collectives cleanly decoupled from `csrc/`.
