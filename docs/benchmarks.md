# Benchmark Suite & Reproduction Guide

The [`benchmarks/`](../benchmarks) directory provides standalone, reproducible microbenchmarks and distributed replay harnesses covering the planning plane, P2P data plane, fused format conversion, and cross-mesh M-to-N workloads.

---

## 1. Suite Overview

| Script | Workload | Execution Path | Environment Required |
| --- | --- | --- | --- |
| [`benchmarks/_common.py`](../benchmarks/_common.py) | Shared CLI parsing, endpoint setup, timing barrier loop (`measure`), and synthetic cluster helper | `_hetmesh_native` or `hetmesh.torch` | Imported by transport benchmarks |
| [`benchmarks/bench_planner.py`](../benchmarks/bench_planner.py) | Two-stage unicast BALP LP (`beta=0, 0.25, 1`), `beta=0` warm replanning, and Algorithm 2 edge coloring | `hetmesh.planner` (`highspy`) | CPU-only Python |
| [`benchmarks/bench_p2p_sweep.py`](../benchmarks/bench_p2p_sweep.py) | Paired unidirectional and full-duplex P2P sweeps across `1/2/4` rails (`8 KiB..64 MiB` by default) | `p2p`, `session`, or `registered` (`RegisteredWrite`) | CPU loopback or multi-node GPU + RDMA |
| [`benchmarks/bench_convert_link.py`](../benchmarks/bench_convert_link.py) | Single-link heterogeneous transfer (`BF16`, `FP16->BF16`, `FP32->BF16`, `BF16->INT8` + FP32 row scales) | CPU `--plan-only` check or `hmt.prepare` / `hmt.m2n` | CPU plan check or 2-node GPU + RDMA |
| [`benchmarks/bench_m2n_replay.py`](../benchmarks/bench_m2n_replay.py) | Cross-mesh `BALP` Zipf replay, `M->N`, `N->M`, `duplex`, and `cross_mesh_all_reduce` | C++ `CommGroup` (`hmt.prepare`/`hmt.m2n` or `BackendHetMesh`) + `PlanExecutor` (`LocalForwarder`) for relays | CPU loopback or multi-node GPU + RDMA |

---

## 2. CLI Reference

### Shared Arguments (`benchmarks/_common.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--master-addr` | `$MASTER_ADDR` | Coordinator hostname/IP for distributed `gloo` bootstrap |
| `--master-port` | `$MASTER_PORT` or `29500` | Coordinator TCP port |
| `--rank` | `$RANK` or `0` | Global process rank |
| `--world-size` | `$WORLD_SIZE` | Total ranks (must match the benchmark case) |
| `--device` | `cpu` | Target PyTorch/runtime device (e.g., `cpu`, `cuda:0`, `supa:0`) |
| `--device-module` | `""` | Optional Python module imported before device initialization for out-of-tree PyTorch devices |
| `--plugin` | `""` | Path to compiled `HmBackendV1` device plugin `.so` (required when `--device != cpu`) |
| `--hca` | `""` | RDMA HCA device name (e.g., `mlx5_0`) |
| `--control-host` | `""` | Local IP address advertised for HetMesh control channels |
| `--gid-index` | `0` | RoCEv2/IB GID index |
| `--iters` | `10` | Measured iterations after warmup |
| `--warmup` | `2` | Warmup iterations before timing |

### Script-Specific Flags

- **`bench_planner.py`**: `--quick` (single sample at `G=8`), `--iters` (default `3`, samples per median), `--peers` (default `8`, destinations per source capped at `G`).
- **`bench_p2p_sweep.py`**: `--loopback` (CPU self-test without PyTorch), `--mode {p2p,session,registered}` (default `p2p`), `--rails {1,2,4}` (default `1`), `--sizes ...` (bytes per rail; defaults to `8192 1048576` on loopback, `8 KiB` through `64 MiB` powers of 2 otherwise).
- **`bench_convert_link.py`**: `--plan-only` / `--dry-run` (verifies lowered chunk schedules and chunked NumPy conversion parity on CPU), `--bytes` (default `67108864`, 64 MiB logical BF16 size), `--width` (default `4096`, elements per row, must divide cleanly into <= 1 MiB rows with width divisible by 4).
- **`bench_m2n_replay.py`**: `--loopback` (CPU endpoints), `--src-ranks` (default `0 1`), `--dst-ranks` (default `2 3 4 5`), `--alpha` (default `1.0`, Zipf skew parameter), `--bytes` (default `65536` on loopback, `67108864` on distributed devices). Note: `--src-ranks` and `--dst-ranks` must partition `0..world_size-1`, and a single invocation executes all five sub-cases sequentially (`BALP alpha=...`, `M->N`, `N->M`, `duplex`, and `cross_mesh_all_reduce`).

---

## 3. Single-Host CPU & Loopback Commands

Run these from the repository root with HetMesh (and `_hetmesh_native` for loopback runs) installed:

```sh
# 1. CPU Planner (G=8, 32, 128 across beta=0, 0.25, 1.0 + warm replan + coloring cache)
python3 benchmarks/bench_planner.py
python3 benchmarks/bench_planner.py --quick

# 2. Fused conversion chunking and NumPy math verification (no GPU required)
python3 benchmarks/bench_convert_link.py --plan-only

# 3. CPU loopback P2P sweep using real TransferEndpoint / RegisteredWrite
python3 benchmarks/bench_p2p_sweep.py --loopback --mode registered

# 4. CPU loopback M-to-N replay (2->4 BALP, M->N, N->M, duplex, and all-reduce)
python3 benchmarks/bench_m2n_replay.py --loopback --src-ranks 0 1 --dst-ranks 2 3 4 5
```

---

## 4. Distributed Hardware Runs

For distributed GPU runs, build both Python bindings (`_hetmesh_native`, `_hetmesh_torch`) and the relevant device plugin on every node. Launch one process per rank with identical case arguments across ranks. Every timed loop synchronizes the device and barriers before execution, then reports the slowest rank's elapsed latency.

### Multi-Rail P2P Sweep (`1`, `2`, or `4` Rails)

Assign each local rail index `I` in `0..RAILS-1` its own GPU and HCA:

```sh
# Host A (run for each I in 0 .. RAILS-1)
python3 benchmarks/bench_p2p_sweep.py --master-addr '<HOST_A>' --master-port '<PORT>' \
  --rank "$I" --world-size "$((2 * RAILS))" --rails "$RAILS" --mode registered \
  --device "cuda:$I" --control-host '<HOST_A>' --plugin '<PLUGIN_SO>' --hca '<HCA>'

# Host B (run for each I in 0 .. RAILS-1)
python3 benchmarks/bench_p2p_sweep.py --master-addr '<HOST_A>' --master-port '<PORT>' \
  --rank "$((I + RAILS))" --world-size "$((2 * RAILS))" --rails "$RAILS" --mode registered \
  --device "cuda:$I" --control-host '<HOST_B>' --plugin '<PLUGIN_SO>' --hca '<HCA>'
```

Use `--mode p2p` or `--mode session` when evaluating staging paths rather than directly registered application tensors.

### Single-Link Heterogeneous Fused Conversion

Rank `0` provides sender format adapters (`cuda:0`), and rank `1` receives (`supa:0`). For out-of-tree PyTorch devices, add `--device-module <MODULE>` on the corresponding node. Receiver ranks validate payload bytes and FP32 row scales bit-exactly against the NumPy reference:

```sh
# Host A (sender)
python3 benchmarks/bench_convert_link.py --master-addr '<HOST_A>' --master-port '<PORT>' \
  --rank 0 --world-size 2 --device cuda:0 --control-host '<HOST_A>' \
  --plugin '<PLUGIN_A_SO>' --hca '<HCA_A>' --bytes 67108864

# Host B (receiver; add --device-module <MODULE> if using an out-of-tree device plugin)
python3 benchmarks/bench_convert_link.py --master-addr '<HOST_A>' --master-port '<PORT>' \
  --rank 1 --world-size 2 --device supa:0 --device-module '<MODULE>' \
  --control-host '<HOST_B>' --plugin '<PLUGIN_B_SO>' --hca '<HCA_B>' --bytes 67108864
```

### Cross-Mesh M-to-N Replay (`8->8`, `8->32`, and Heterogeneous `2->4`)

In `bench_m2n_replay.py`, pure boundary patterns (`M->N`, `N->M`, `duplex`) prepare and execute through a single C++ `CommGroup` call (`hmt.prepare` / `hmt.m2n` over `PipelineEngine`). The `BALP` Zipf case couples `PlanExecutor` and `MeshForwarder` (`LocalForwarder`) for intra-mesh relays around the same native transfer step, followed by `cross_mesh_all_reduce`.

```sh
# 8->8 replay across two 8-GPU hosts (ranks 0..7 on Host A, 8..15 on Host B)
python3 benchmarks/bench_m2n_replay.py --master-addr '<HOST_A>' --master-port '<PORT>' \
  --rank '<RANK>' --world-size 16 --device '<DEVICE>' --control-host '<LOCAL_HOST>' \
  --plugin '<PLUGIN_SO>' --hca '<HCA>' \
  --src-ranks 0 1 2 3 4 5 6 7 --dst-ranks 8 9 10 11 12 13 14 15 \
  --alpha 1.5 --bytes 67108864 --warmup 5 --iters 50
```

- **8->32 replay (40 GPUs)**: Set `--world-size 40 --src-ranks {0..7} --dst-ranks {8..39}` in Bash across all participating ranks.
- **Heterogeneous 2->4 replay (6 GPUs)**: Set `--world-size 6 --src-ranks 0 1 --dst-ranks 2 3 4 5` with `--device cuda:<I>` on Host A and `--device supa:<J> --device-module <MODULE>` on Host B.
