# Experimental Results & Metrics

This document summarizes verified experimental measurements across physical GPU clusters and single-core CPU runs, covering data-plane transport primitives, cross-vendor RL policy synchronization, asymmetric multi-mesh training, route-planner resilience, and control-plane overhead.

---

## 1. Testbeds & Measurement Methodology

| Testbed | Cluster Configuration | Evaluated Workloads |
| --- | --- | --- |
| 48-GPU SUPA Cluster | Six 8-GPU nodes over 200 Gb/s RoCEv2 (one 32-GPU supernode with intra-domain direct links + two 8-GPU nodes) | DeepSeek-V3-style MoE (`DP32 <-> SP8 <-> DP8`), boundary replay, order ablation, `cross_mesh_all_reduce` |
| Cross-Vendor Cluster | 8x80 GB CUDA node (high-bandwidth NVLink + 200 Gb/s InfiniBand/RoCEv2) <-> 8x SUPA node (2x4-GPU PCIe/direct domains + 2x200 Gb/s NICs) | 64 MiB single-link fused conversion, Qwen3.5-35B-A3B RL weight sync (`EP8 -> EP2xDP4`), 4-regime adaptation, heterogeneous `2->4` M-to-N replay |
| Dual-Node 16xCUDA Cluster | Two 8x80 GB CUDA-SXM4 nodes, NVLink intra-node, 8x200 Gb/s InfiniBand/RoCEv2 rails (`beta=1`) | Multi-rail P2P & AFD scaling, `SP8->DP8` / `TP8->DP8` resharding, skewed Zipf MoE dispatch, failed-NIC resilience |

All communication timings measure wall-clock completion until the slowest receiver holds **receiver-ready** target tensors (after RDMA writes, credit completions, format unpacking, and destination placement finish). Correctness (payload elements, companion FP32 row scales, and W8A16 matmul / training loss parity) is verified out-of-band on every benchmark configuration with zero mismatches.

---

## 2. Data-Plane Scaling & Fused Conversion

![Data-Plane Scaling and Fused Conversion](assets/perf_dataplane.svg)

### Multi-Rail Latency, Bandwidth & Roofline Attainment

- **Microsecond P2P Latency (8 KiB, Dual CUDA 200 Gb/s RoCEv2)**: `13.0 us` unidirectional (`P50`), `24.3 us` round-trip (vs `34-243 us` p50 across 8-256 KiB/link bipartite AFD shapes on InfiniBand).
- **Intra-Node Peer Copy**: Reaches `246.10 GB/s` at 256 MiB (`90.0%` of raw PyTorch peer-copy bandwidth `273.45 GB/s`).
- **Dual-Node All-Pairs Sweep (16 MiB)**: Passes all `120/120` ordered GPU pairs; representative links reach `273.83 Gbps` (intra-node direct), `195.84 Gbps` (RDMA), and `211.29 Gbps` (relay).

| Workload (200 Gb/s Fabric) | 1 Rail | 2 Rails | 4 Rails | Roofline / Line Rate |
| --- | ---: | ---: | ---: | --- |
| 64 MiB P2P `RegisteredWrite`, Unidirectional (RoCEv2) | 196 Gbps | 381 Gbps | 746 Gbps | 93%-98% of line rate |
| 64 MiB P2P `RegisteredWrite`, Full Duplex (RoCEv2) | 319 Gbps | 617 Gbps | 1218 Gbps | Simultaneous bi-directional |
| Fixed-`T=8192` AFD Goodput, A2F / F2A (IB) | 180.99 / 180.52 Gbps | 375.68 / 378.31 Gbps | 726.02 / 736.28 Gbps | 99.2% of raw CUDA-GDR uni roofline |
| Fixed-`T=8192` AFD Goodput, Full Duplex (IB) | 297.10 Gbps | 598.34 Gbps | 1195.33 Gbps | 97.9% of raw CUDA-GDR duplex roofline |

Across the prefill AFD surface (`8-256 MiB/link`), aggregate duplex goodput scales up to `1268 Gbps` on 4 rails (`93.0%-105.4%` scaling efficiency).

### Single-Link Cross-Vendor Fused Conversion (64 MiB, `CUDA -> SUPA`)

| Workload (64 MiB Dst) | UCX (Host) | Recv Convert | Send Serial | HetMesh Fused (Paper) | Wire-Only Bound | Open-Source Verified (`bench_convert_link.py`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16 -> BF16` | -- | -- | -- | 3.99 ms | -- | **3.95 ms** |
| `FP16 -> BF16` (1x wire) | 53.57 ms | 30.41 ms | 4.48 ms | **4.02 ms** | 4.00 ms | **3.96 ms** |
| `FP32 -> BF16` (2x shrink) | 43.94 ms | 8.61 ms | 4.37 ms | **4.04 ms** | 4.05 ms | **3.99 ms** |
| `BF16 -> INT8` (2x + row scales) | 71.99 ms | 30.84 ms | 6.62 ms | **4.55 ms** | 4.15 ms | **4.38 ms** |

On floating-point conversions, pipelined sender fusion hides kernel execution behind RDMA wire time within `0.02 ms` (`2.1x-7.6x` faster than receiver-side conversion). For `BF16 -> INT8`, per-row FP32 scale reduction precedes pipelined quantization, adding a small pre-computation cost (`~0.4 ms`) while halving wire payload (`6.8x` faster than receiver quantization and `1.45x` over serial sender conversion).

---

## 3. Cross-Vendor RL Policy Weight Synchronization

Evaluating Qwen3.5-35B-A3B rollout synchronization from `8xCUDA` trainers (`EP8`, BF16) to `8xSUPA` inference GPUs (`EP2xDP4`, W8A16: `37.2 GB/replica` after MoE INT8 quantization, `148.9 GB` total across 4 replicas):

![Cross-Vendor RL Weight Sync](assets/perf_cross_vendor_rl.svg)

| Configuration / Regime | Receiver-Ready Latency | Cross-Node IB Traffic | Highlight |
| --- | ---: | ---: | --- |
| `Host-BF16` (ship BF16 + recv quantize) | 19.60 s | 139+ GB BF16 | Baseline |
| `P2P Fused` (per-replica sender quantize) | 4.17 s | 148.9 GB | Removes receiver compute |
| `P2P Ordered` (4-color gated P2P) | 3.74 s | 148.9 GB | Removes fan-in stalls |
| `Per-Node M2N` (fixed 1x copy + PCIe cut) | 2.52 s | 37.2 GB | Bottlenecked on cross-domain PCIe |
| **HetMesh Auto (`2x200G GDR`, Paper)** | **2.09 s** | **74.5 GB** | **9.40x** over Host-BF16, **1.21x** over Per-Node M2N |
| **HetMesh Auto (`2x200G GDR`, Open-Source)** | **1.94 s** (1943.69 ms) | **74.5 GB** | **10.1x** over Host-BF16, 0/384 W8A16 mismatches |
| `1x200G GDR` (Auto flips to Per-Node) | **3.17 s** | 37.2 GB | Tracks lower envelope as ingress halves |
| `Host-Staged Dst` (Paper / Open-Source) | 2.49 s / **1.96 s** | 74.5 GB | Auto selects Per-Domain under host staging |
| `PCIe-Only` Intra-Node (No Direct Link) | **2.22 s** | 74.5 GB | Detects dual PCIe switch roots; within 6.4% of direct link |

Notice that ordering and deduplication are both required: disabling Algorithm 2 phase ordering on the identical `74.5 GB` per-domain route slows completion from `2.09 s` to `2.85 s` (`+36.8%`).

---

## 4. Asymmetric Training, Boundary Replay & Planner Resilience

![Boundary Replay and Planner Resilience](assets/perf_cluster_and_planner.svg)

### 48-GPU Asymmetric MoE Training & Cross-Mesh Replay

| Scenario | Baseline / Reference | HetMesh Result | Gain / Parity |
| --- | --- | --- | --- |
| 48-GPU DeepSeek-V3-style MoE E2E step (`DP32 <-> SP8 <-> DP8`, 1.75 GiB boundary) | 56.06 s (`Peer-HostRDMA`) | **49.83 s** (Paper) / **50.03 s** (Open-Source) | **+12.5%** training throughput; max loss diff `2.86e-6` |
| 1.75 GiB `8->8` ordering ablation | 122.9 ms (`Nat.+W8`) / 108.3 ms (`Peer-HostRDMA`) | **12.8 ms** (`Cyc.+W1`) / **19.1 ms** (duplex) | **9.59x** over unordered GDR (`86.8%` uni roofline) |
| Refactored 16-GPU OAM boundary replay (`8->8` uni / duplex) | -- | **12.80 ms** / **19.25 ms** | Post-refactor verified |
| Refactored 40-GPU boundary replay (`8->32` / `32->8` / duplex) | -- | **14.61 ms** / **16.61 ms** / **21.38 ms** | Post-refactor verified |
| 40-GPU hierarchical `cross_mesh_all_reduce` (64 MiB) | -- | **63.79 ms** | Post-refactor verified |
| Heterogeneous `2 CUDA -> 4 SUPA` M2N (`1 MiB`, `bench_m2n_replay.py`) | -- | `BALP` **0.307 ms**, `M->N` **0.290 ms**, `N->M` **0.378 ms**, `duplex` **0.418 ms** (`120.41 Gbps`) | 6/6 ranks, 0 errors |

### Contention-Aware Routing Under Skew, Resharding & Failed NICs (16xCUDA)

| Experiment | Baseline | HetMesh (`BALP`) | Key Mechanism |
| --- | --- | --- | --- |
| Uniform `SP8->DP8` activation resharding (`1 GiB`) | 58.8 ms (`Leader`), 9.0 ms (`NCCL`) | **6.8 ms** | **8.7x** over single-NIC leader; zero unnecessary relay |
| Uniform `TP8->DP8` static redistribution (`[8192,32,8192]`) | 27.11 ms (`NCCL`) | **26.90 ms** | Parity with native NCCL on full-bisection uniform meshes |
| Skewed MoE dispatch (`4 GiB`, Zipf `alpha=2.0`) | 115.2 ms (`Direct`) | **30.5 ms** (P50) / **29.4 ms** (best) | **3.77x** P50 (**3.88x** best); offloads only hot excess (`2.3 GiB`) |
| Failed-NIC `8->7` HCA (`TP->DP`, `4 GiB`) | 46.3 ms (`Direct`) | **28.5 ms** | **1.62x** speedup by shedding overloaded shared HCA (`0.86 GiB` relay vs `3.50 GiB` greedy) |
| Failed-NIC `8->7` HCA (`MoE alpha=1.0`, `4 GiB`) | 50.5 ms (`Direct`) | **29.7 ms** (best) / **30.5 ms** (P50) | **1.70x** best (**1.68x** P50); `1.23x` faster than greedy heuristic |
| Planner optimality (50 test instances) | Up to +66% (`NIC-only`), +13.6% (`Greedy`) | Within **0.3%** mean (**0.7%** max) of continuous LP lower bound | Two-stage LP prevents unnecessary cross-rail and relay traffic |

---

## 5. Planning & Runtime Overhead

Measured on a single CPU core (`highspy` dual-simplex solver) and steady-state hardware runtime:

| Operation | Scale / Configuration | Latency / Footprint |
| --- | --- | --- |
| Unicast BALP cold solve (8 destinations/GPU) | `G = 8` / `32` / `128` GPUs per side | **1.54 ms** / **7.47 ms** / **143.0 ms** |
| Dense all-to-all cold solve (`Zipf alpha=1.2`) | `G = 8` / `32` / `128` (`G^2` demands) | 9.69-12.14 ms / 32.6-110.1 ms / 0.43-1.90 s |
| Warm basis replanning (`beta=0`, all `G^2` demands) | `G = 8` / `16` GPUs per side | **1.74-1.81 ms** / **6.36-10.76 ms** |
| Algorithm 2 bipartite edge coloring (cached) | Full 40-layer Qwen sync | **0.18 ms** (`0.14-0.30 ms`) |
| Pre-allocated device staging pools | `64 MiB` send + `32 MiB` receive | **96 MiB / GPU** (eliminates dynamic CUDA allocation/MR spikes) |
