# kvmesh

**Disaggregated Prefill/Decode LLM Serving Fabric, Prefix-Locality Router, 3-Tier KV Cache Hierarchy, and Lock-Free Lineage Sidecar in Modern C++20.**

`kvmesh` is a clean-room, first-principles systems implementation of the core data plane and control plane required to serve multi-turn, long-context agentic LLM workloads at high **Goodput per GPU-dollar** — built from scratch in zero-dependency C++20 with POSIX shared memory, `kqueue` TCP multiplexing, ARMv8 hardware CRC32, `F_NOCACHE` direct NVMe tiering, an out-of-process Unix-domain-socket telemetry sidecar, chaos fault injection, and a 256-GPU roofline-calibrated discrete-event simulator.

> **Companion Technical Deep Dive:** [Building `kvmesh` From First Principles — Disaggregated KV Serving Fabrics](https://sandeep-alajangi.github.io/posts/kvmesh-disaggregated-serving-fabric.html)

---

## Measured Benchmark Highlights

All local numbers below were measured directly with `release-native` (`-O3 -mcpu=native`) on an **Apple M5 Pro (18 cores, 48 GB unified memory, macOS arm64)** from [`benchmarks/results/summary.json`](benchmarks/results/summary.json) (zero fabricated estimates; all 32 unit/concurrency/regression tests verified clean under **ASan+UBSan** and **TSan**).

| Subsystem | Metric | Real Measured Result | Notes |
|---|---|---:|---|
| **POSIX SHM Zero-Copy Transport** | 2 MiB KV layer throughput (no CRC / HW CRC32) | **41.95 GB/s** / **8.22 GB/s** | p50 **16.94 µs**, p99 **37.18 µs**; ARMv8 `__crc32d` |
| **TCP `kqueue` Multiplexed Transport** | 4-stream loopback (no CRC / HW CRC32) | **6.69 GB/s** / **4.67 GB/s** | High/low-watermark `EVFILT_READ` backpressure |
| **Layer-Wise Pipelined P→D Transfer** | Overlap efficiency / TTFT reduction (28 layers) | **96.10%** / **-37.4%** | Exposed transfer cut **39.66 ms → 1.55 ms** (ceiling: 96.43%) |
| **3-Tier KV Store (256 KiB Blocks)** | Cold `F_NOCACHE` NVMe → Async Prefetch Tier 0 | **180.04 µs → 3.71 µs** (**48.6×**) | **853.3 MB/s** uncached NVMe read; bit-exact CRC32 |
| **Out-of-Process Lineage Sidecar** | `AF_UNIX` throughput / dedup / hot-path overhead | **15.05M ev/s** / **2,500×** / **0.217%** | **1.80 ns** SPSC ring op; **179 KB** Perfetto trace |
| **Chaos: Live Worker-Kill Mid-Stream** | Lost responses / avg failover migration | **0 / 24 lost** / **0.027 ms** | 100% bit-exact KV restoration from checkpoint tier |
| **Chaos: 3× Straggler Injection** | p99 TTFT (Round-Robin vs. Prefix-Locality) | **92.82 ms → 18.82 ms** (**4.93×**) | Straggler hits shed **40 → 2** |
| **256-GPU H100 Fleet Sim (3,200 RPS)** | Goodput / GPU-\$ (Colocated vs. `kvmesh` 96P:160D) | **5,126 → 11,324** (**2.21×**) | **99.97% SLO** (vs. 45.25% colocated, 3.25% disagg-RR) |
| **Real 2-Process `Qwen2.5-1.5B` E2E** (`kvmesh` ↔ `infercore`) | Live 28-layer SHM KV handoff + 16-tok decode | **16/16 BIT-EXACT (`0.0000` diff)** | **89.9–90.7% real overlap**, **1.35× vs F32 / 4.32× vs F16** (`F32 P → F16 D`) |

---

## Architecture

```mermaid
flowchart LR
    Client["Multi-Turn Agentic Requests"] --> Router["PrefixLocalityRouter\nα·ΔTTFT_net - β·QueueWait - γ·KvPressure"]
    Router <--> Radix["DistributedRadixDirectory\nCausal Prefix Tree + Bounded TTL"]

    Router --> Prefill["Prefill Pool (N_P GPUs)\nCompute-Bound · Layer-Wise Export"]
    Prefill -- "Layer l KV Async Stream\n(PosixShm / TCP kqueue / RDMA ABI)" --> Pipe["PipelinedTransferEngine\nEWMA Backpressure + Colocated Fallback"]
    Pipe --> Decode["Decode Pool (N_D GPUs)\nHBM-BW-Bound · Zero Prefill Interference"]

    Prefill <--> Tiers["3-Tier KV Cache Store\nTier 0 Device → Tier 1 Host RAM → Tier 2 NVMe\n+ Async Lookahead Prefetch (L* Model)"]
    Decode <--> Tiers

    Router -. "64B SPSC Ring (1.8 ns)\n0.217% Hot-Path Overhead" .-> Sidecar["Out-of-Process AF_UNIX Sidecar\n2,500× Dedup · Perfetto JSON"]
    Pipe -.-> Sidecar
    Tiers -.-> Sidecar
    Sidecar --> Tuner["GoodputAutoTuner\nClosed-Loop P:D Ratio & Tier Watermarks"]
    Tuner -. "Hysteresis + Headroom Veto" .-> Router
    Tuner -.-> Tiers
```

---

## Visual Benchmark Gallery

### 1. Real Two-Process Disaggregated `Qwen2.5-1.5B-Instruct` (`kvmesh` ↔ `infercore`)
Two distinct OS processes (`Process P: Prefill` → `kvmesh::PosixShmTransport` with ARMv8 HW CRC32 → `Process D: Decode`) loading real 3.1 GB `model.safetensors` via zero-copy `mmap`, streaming all 28 computed FP32 K/V layers (**7.0 MiB**) live across processes with **zero prompt recomputation on Process D**:
- **5-token prompt (`"The capital of France is"`):** `" Paris. The capital of France is also the capital of which country?\nA)"` — **16/16 bit-exact tokens**, **`0.0000` max logit diff** across prefill, Process D step-1 decode, and step-16 decode, **0 CRC errors**.
- **128-token systems prompt:** `"Separating Prefill and Decode workers in disaggregated LLM serving reduces inter-token"` — **16/16 bit-exact tokens**, **`0.0000` max logit diff**, **89.9%–90.7% real layer-wise overlap** (cutting exposed transfer **1.256 ms → 0.146–0.155 ms**), and heterogeneous **`F32 AMX P → F16 NEON D`** finishes in **753.5 ms** (**1.35× faster than colocated F32 AMX**, **4.32× faster than colocated F16**!).

![Real two-process disaggregated Qwen2.5-1.5B-Instruct generation benchmark](docs/assets/e2e_disagg_qwen.png)

### 2. Layer-Wise Pipelined P→D Overlap & 3-Tier NVMe Prefetch (Apple M5 Pro)
![Layer-wise pipelined transfer overlap and 3-tier KV cache latency](docs/assets/pipelined_vs_bulk_and_tiers.png)

### 3. 256-GPU Fleet Simulation: Colocated vs. Disaggregated & Routing Policies
![256-GPU fleet simulation comparing colocated vs disaggregated and routing policies](docs/assets/routing_and_disagg_comparison.png)

### 4. 256-GPU Disaggregated P:D Replica Ratio Sweep (Goodput / GPU-$)
![256-GPU P:D replica ratio sweep showing Goodput per GPU dollar optimum](docs/assets/pd_ratio_sweep_256gpu.png)

---

## 60-Second Quickstart

Requires **CMake ≥ 3.24**, **Ninja**, and a **C++20 compiler** (Apple Clang 16+/21 or GCC 12+/Clang 16+ on Linux).

```bash
git clone https://github.com/sandeep-alajangi/kvmesh.git
cd kvmesh

# 1. Build & run all 32 unit, concurrency, and chaos tests under AddressSanitizer + UBSan
cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure

# 2. Verify zero data races under ThreadSanitizer
cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure

# 3. Build release-native (-O3 -mcpu=native) and reproduce all local benchmarks + Perfetto trace
cmake --preset release-native && cmake --build --preset release-native
./build/release-native/kvmesh_bench benchmarks/results
```

### Real Two-Process `kvmesh` ↔ `infercore` E2E Demo (Optional)
`kvmesh` builds 100% standalone by default (`KVMESH_WITH_INFERCORE=OFF`). When a sibling `../infercore` checkout is present, enable `KVMESH_WITH_INFERCORE=ON` to build the real two-process disaggregated demo & bit-exact test:
```bash
# Fast two-process synthetic bit-exact test (runs cleanly even on 8-16 GB RAM Macs!)
cmake --preset debug-asan-e2e && cmake --build --preset debug-asan-e2e --target test_e2e_disagg
ctest --preset debug-asan-e2e -R test_e2e_disagg --verbose

# Full real-weights two-process Qwen2.5-1.5B-Instruct benchmark (needs ~12 GB RAM for 2 processes)
cmake --preset release-e2e-infercore && cmake --build --preset release-e2e-infercore
./build/release-e2e-infercore/kvmesh_e2e_disagg --model-dir /path/to/qwen2.5-1.5b
```

### Portable Cloud GPU Validation (1×–4× NVIDIA GPUs)
Validate CUDA dual-stream P→D overlap (`compute_stream` vs. `copy_stream`) or multi-GPU NCCL `isend`/`irecv` on any cloud NVIDIA host:
```bash
# Single/Multi-GPU CUDA dual-stream overlap (or auto CPU smoke test without CUDA)
python3 cloud/run_multigpu_bench.py --model qwen2.5-1.5b --seq-len 2048

# 2-GPU NCCL disaggregated P -> D transfer benchmark
torchrun --nproc_per_node=2 cloud/run_multigpu_bench.py --mode nccl --model llama3-8b --seq-len 4096
```

---

## Learn From First Principles — Reading Guide

This repository was engineered in incremental, self-contained milestones so you can read the git history and documentation bottom-up:

1. **Physics & Mathematical Foundations** → [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md)
   - Prefill vs. decode roofline physics, GQA KV sizing, pipelined overlap bounds, straggler-proof routing utility, quadratic prefetch-vs-recompute crossover $L^*$, and Goodput-per-GPU-\$ control theory.
2. **System Architecture & Invariants** → [`docs/DESIGN.md`](docs/DESIGN.md)
   - Wire protocol, POSIX SHM `ready` release/acquire protocol, `kqueue` backpressure state machine, causal radix tree invalidation, generation-guarded NVMe ABA protection, and out-of-process `AF_UNIX` sidecar.
3. **Reproducible Benchmarks & Methodology** → [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
   - Full raw measurements from [`benchmarks/results/summary.json`](benchmarks/results/summary.json), Perfetto trace walkthrough ([`benchmarks/results/kvmesh_trace.json`](benchmarks/results/kvmesh_trace.json)), and cloud GPU validation instructions.
4. **Staff / Principal Interview Deep-Dive Q&A** → [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md)
   - 12 hard systems questions covering real concurrency bugs, failure modes, and trade-offs encountered while building and auditing `kvmesh`.
5. **Blog Walkthrough** → [Building `kvmesh` From First Principles](https://sandeep-alajangi.github.io/posts/kvmesh-disaggregated-serving-fabric.html)

### Commit-by-Commit Code Map

| Milestone | Key Files | What It Teaches |
|---|---|---|
| **M1 — Wire & Transports** | [`wire_protocol.hpp`](include/kvmesh/wire_protocol.hpp), [`shm_transport.cpp`](src/transfer/shm_transport.cpp), [`tcp_transport.cpp`](src/transfer/tcp_transport.cpp) | Endian-safe framing, ARMv8 HW CRC32 + Slicing-by-8, lock-free zero-copy SHM rings, `kqueue` multiplexing + TCP backpressure |
| **M2 — Layer-Wise Pipelining** | [`pipelined_transfer.hpp`](include/kvmesh/pipelined_transfer.hpp), [`pipelined_transfer.cpp`](src/transfer/pipelined_transfer.cpp) | Overlapping layer $l$ KV DMA with layer $l+1$ prefill compute, EWMA link saturation detection, colocated fallback |
| **M3 — Prefix-Locality Router** | [`prefix_router.hpp`](include/kvmesh/prefix_router.hpp), [`prefix_router.cpp`](src/router/prefix_router.cpp) | Distributed causal radix directory, bounded TTL staleness, straggler-proof $\Delta\text{TTFT}_{\text{net}}$ scoring, hot-spot shedding |
| **M4 — 3-Tier KV Store** | [`tiered_kv_store.hpp`](include/kvmesh/tiered_kv_store.hpp), [`tiered_kv_store.cpp`](src/tiers/tiered_kv_store.cpp) | Device → Host RAM → 4KB-aligned `F_NOCACHE` NVMe, pinned-slot + generation-guarded ABA safety, async lookahead prefetch, $L^*$ |
| **M5 — Sidecar & Auto-Tuner** | [`lineage_sidecar.hpp`](include/kvmesh/lineage_sidecar.hpp), [`goodput_tuner.hpp`](include/kvmesh/goodput_tuner.hpp) | Cacheline-isolated prefaulted SPSC ring, `AF_UNIX` 2,500× dedup sidecar, Perfetto JSON, closed-loop Goodput/GPU-\$ controller |
| **Review Hardening** | Commit `cc6712d` | Independent cross-model concurrency audit resolving NVMe ABA overwrite, ARM64 SHM init ordering, causal radix holes, and TCP flow control |
| **M6 — Sim, Chaos & Bench** | [`cluster_sim.cpp`](src/sim/cluster_sim.cpp), [`chaos_harness.cpp`](src/chaos/chaos_harness.cpp), [`infercore_adapter.hpp`](src/worker/infercore_adapter.hpp), [`kvmesh_bench.cpp`](benchmarks/kvmesh_bench.cpp) | 256-GPU roofline simulator, live worker-kill zero-loss failover, 3× straggler chaos, `infercore` worker ABI, native benchmarks |
| **M7 — Live 2-Process E2E** | [`infercore_disagg_runner.hpp`](src/worker/infercore_disagg_runner.hpp), [`kvmesh_e2e_disagg.cpp`](benchmarks/kvmesh_e2e_disagg.cpp), [`test_e2e_disagg.cpp`](tests/test_e2e_disagg.cpp) | Real two-process (`fork()`) `Qwen2.5-1.5B-Instruct` layer-wise P→D SHM KV streaming with `0.0000` logit diff & 16/16 exact tokens |

---

## Current Status & Roadmap (Next Steps)

- **Completed & Verified (Local Apple M5 Pro, 18 cores, 48 GB RAM):**
  - All 6 core milestones + independent cross-model concurrency audit (`cc6712d`) + real two-process `kvmesh` ↔ `infercore` `Qwen2.5-1.5B-Instruct` E2E serving demo & benchmark (`benchmarks/results/e2e_infercore_disagg.json`).
  - **100% pass across all 7 test suites (33 tests)** under `debug-asan` / `debug-asan-e2e` (ASan+UBSan), `debug-tsan` / `debug-tsan-e2e` (TSan), and `release-native` / `release-e2e-infercore` (`-O3 -mcpu=native`), zero compiler warnings, zero clean-room violations.
- **Exact Low-RAM Mac Verification Commands (works on 8–16 GB RAM Macs without downloading 3 GB weights):**
  ```bash
  cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure
  cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure
  cmake --preset release-native && cmake --build --preset release-native && ./build/release-native/kvmesh_bench benchmarks/results
  # Optional synthetic 2-process E2E test (when sibling ../infercore exists; < 50 MB RAM):
  cmake --preset debug-asan-e2e && cmake --build --preset debug-asan-e2e --target test_e2e_disagg && ctest --preset debug-asan-e2e -R test_e2e_disagg --verbose
  ```
- **Next Steps (Cloud Multi-GPU Hardware Validation & Extensions):**
  1. **Multi-GPU NVIDIA NCCL / CUDA Stream Validation:** Run `torchrun --nproc_per_node=2 cloud/run_multigpu_bench.py --mode nccl --model llama3-8b --seq-len 4096` on a 2×–4× L4/A100/H100 node to record real NVLink / PCIe P2P overlap and NCCL P→D GB/s alongside our M5 Pro results.
  2. **RDMA / UCX `IKvTransport` Backend:** Plug `ucp_put_nbx` / `ibv_post_send` behind `IKvTransport::register_memory_region` for cross-node InfiniBand/RoCEv2 KV transfer without changing `PipelinedTransferEngine`.
  3. **FP16/FP8 Wire KV Quantization:** Quantize streamed FP32 KV tensors to BF16/FP8 on the wire inside `LayerwisePrefillWorker` to halve/quarter interconnect bytes for 32K–128K context prompts.

---

## License

MIT License — see [`LICENSE`](LICENSE).
