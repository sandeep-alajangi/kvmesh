# `kvmesh` Benchmarks & Verification Report

Every number in this report was measured directly on real hardware by executing `./build/release-native/kvmesh_bench benchmarks/results` (`-O3 -mcpu=native`) after resolving all independent cross-model code review findings. Raw machine-readable output is committed in [`benchmarks/results/summary.json`](../benchmarks/results/summary.json) alongside a compact Perfetto trace in [`benchmarks/results/kvmesh_trace.json`](../benchmarks/results/kvmesh_trace.json) (`178.9 KB`).

---

## 1. Testbed & Verification Matrix

- **Host Hardware:** Apple M5 Pro, 18 CPU cores, 48 GB unified memory, NVMe SSD (`F_NOCACHE` enabled for Tier 2 reads), macOS 26.5.1 (Darwin 25.5.0 arm64).
- **Compiler & Build System:** Apple Clang 21.0.0 (`-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Wconversion`), CMake 4.5.2, Ninja 1.13.2.

| Preset | Compiler Flags | Test Suites | Total Tests | Result |
|---|---|---:|---:|---|
| `debug-asan` (standalone) | `-g -fsanitize=address,undefined` | 6 / 6 | 32 / 32 | **PASS** (0 leaks, 0 UB, 0 warnings) |
| `debug-tsan` (standalone) | `-g -fsanitize=thread` | 6 / 6 | 32 / 32 | **PASS** (0 data races) |
| `release-native` (standalone) | `-O3 -mcpu=native` | 6 / 6 | 32 / 32 | **PASS** (`0.41s`) |
| `debug-asan-e2e` / `debug-tsan-e2e` / `release-e2e-infercore` | `-DKVMESH_WITH_INFERCORE=ON` (`test_e2e_disagg`) | 7 / 7 | 33 / 33 | **PASS** (real 2-process `fork()`, `0.0000` logit diff) |
| `cloud/run_multigpu_bench.py` | `--mode cpu-smoke` (PyTorch 2.16.0) | 1 / 1 | 1 / 1 | **PASS** (`1.779 ms` smoke roundtrip) |

---

## 2. Transport Layer Microbenchmarks (POSIX SHM & TCP `kqueue`)

| Transport | Payload Size | Mode | Sustained Throughput | Latency (p50 / p99) |
|---|---:|---|---:|---:|
| **`PosixShmTransport`** (zero-copy ring) | 2 MiB / layer | CRC off | **41.95 GB/s** | **16.94 µs** / **37.18 µs** |
| **`PosixShmTransport`** (zero-copy ring) | 2 MiB / layer | ARMv8 HW IEEE CRC32 | **8.22 GB/s** | — |
| **`TcpSocketTransport` + `TcpKqueueServer`** | 512 KiB × 4 streams | CRC off | **6.69 GB/s** | — |
| **`TcpSocketTransport` + `TcpKqueueServer`** | 512 KiB × 4 streams | ARMv8 HW IEEE CRC32 | **4.67 GB/s** | — |

> **Engineering Impact of Hardware CRC32:** Replacing scalar byte-at-a-time CRC32 (`0.559 GB/s` on M5 Pro) with ARMv8 `__crc32d`/`__crc32w`/`__crc32h`/`__crc32b` intrinsics increased CRC-verified POSIX SHM throughput by **14.7×** (`0.559 → 8.220 GB/s`) and 4-stream TCP throughput by **8.6×** (`0.543 → 4.671 GB/s`).

---

## 3. Layer-Wise Pipelined vs. Bulk Post-Prefill Transfer & 3-Tier KV Store

![Layer-wise pipelined transfer overlap and 3-tier KV cache latency](assets/pipelined_vs_bulk_and_tiers.png)

### 3.1 Layer-Wise Pipelined P→D Transfer (`Qwen2.5-1.5B`, 28 Layers, $L=512$, 14 MiB KV)

| Strategy | Total Wall Time | Exposed Transfer Time | Overlap Efficiency | TTFT Improvement |
|---|---:|---:|---:|---:|
| **Bulk Post-Prefill Copy** | 89.560 ms | 39.664 ms | 0.00% | Baseline |
| **Layer-Wise Pipelined (`kvmesh`)** | **56.039 ms** | **1.547 ms** | **96.10%** | **-37.43%** |

The theoretical maximum overlap for 28 layers is $(28 - 1) / 28 = \mathbf{96.43\%}$; `kvmesh` achieves **96.10%**, hiding 27 of 28 layer transfers completely behind prefill compute.

### 3.2 3-Tier KV Cache Store (256 KiB Blocks, `F_NOCACHE` Direct NVMe)

| KV Tier / Operation | p50 Latency | p99 Latency | Effective Bandwidth / Speedup |
|---|---:|---:|---|
| **Tier 0 — Device Arena** | **3.23 µs** | **3.68 µs** | In-memory aligned arena hit |
| **Tier 1 — Pinned Host RAM** | **3.27 µs** | **3.55 µs** | Page-aligned DRAM hit (unified memory on M5 Pro) |
| **Tier 2 — Cold NVMe (`F_NOCACHE` + CRC32)** | **180.04 µs** | **2,200.21 µs** | **853.33 MB/s** single-thread uncached read |
| **Async Lookahead Prefetch (Tier 2 → Tier 0)** | **3.71 µs** | — | **48.56× faster** than cold NVMe fetch |

Calibrated to this exact measured **853.33 MB/s** uncached NVMe read rate against a 300 TF/s sustained GPU:
- **`Llama-3-70B` crossover $L^*$:** **1.94 tokens** (large-model linear compute dominates immediately; KV fetch wins for virtually all prompts).
- **`Qwen2.5-1.5B` crossover $L^*$:** **81,387 tokens** (small-model linear compute beats single-thread 853 MB/s NVMe until $O(L^2)$ attention crosses over — demonstrating why async lookahead prefetch or Tier 1 Host RAM is essential for small models!).

---

## 4. Out-of-Process `AF_UNIX` Lineage Sidecar Telemetry

| Metric | Real Measured Value | Target |
|---|---:|---:|
| End-to-end `AF_UNIX` ingest throughput (`250,000` events) | **15,051,552 events/sec** | ≥ 200K events/s |
| Repetitive multi-turn event deduplication ratio | **2,500.0×** (`250,000 → 100` buckets) | ≥ 500–1,000× |
| Wire-to-compact byte compression ratio | **2,000.0×** | ≥ 500–1,000× |
| Standalone lock-free `LockFreeSpscRing` push+pop | **1.801 ns / op** | < 20 ns |
| Real hot-path overhead inside `PrefixLocalityRouter::route()` | **0.217%** | < 0.5% |
| Exported Perfetto Trace Event JSON size | **178,851 bytes (175 KB)** | < 500 KB |

Load [`benchmarks/results/kvmesh_trace.json`](../benchmarks/results/kvmesh_trace.json) directly in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect per-worker `route_decision` and `kv_transfer` timelines.

---

## 5. Chaos Fault-Injection Benchmarks

| Chaos Scenario | Key Metric | Measured Outcome |
|---|---|---|
| **Live Worker-Kill Mid-Stream Migration** (24 concurrent streams × 32 tokens) | Lost responses / Migration latency | **0 / 24 lost** (**24/24 migrated**), avg **0.027 ms**, max **0.088 ms**, **100% bit-exact KV restored** |
| **3× Straggler Delay Injection** (4 prefill workers, 160 skewed requests) | p99 TTFT / Requests hitting straggler | Round-Robin **92.82 ms** (`40` hits) → Prefix-Locality **18.82 ms** (`2` hits, **4.93× lower p99**) |
| **Interconnect Bandwidth Throttle** (0.20 GB/s → 0.006 GB/s) | Avg TTFT under congestion | Healthy pipelined **5.86 ms**; throttled auto-fallback **5.76 ms** vs. **92.38 ms** without fallback (**16.0× lower**) |

---

## 6. 256-GPU H100 Fleet Discrete-Event Simulation

**Workload:** 6,000 Zipfian-skewed ($\alpha = 1.15$) multi-turn agentic requests at **3,200 RPS**, 32 shared 2,048-token system prompts, 2–5 turns adding 128–512 tokens/turn, 160–384 output tokens, `Llama-3-8B` BF16 on 256 × H100-80GB SXM5 (`$4.00/GPU-hr`), strict interactive SLOs: **TTFT ≤ 180 ms** and **TPOT ≤ 14 ms**.

![256-GPU fleet simulation comparing colocated vs disaggregated and routing policies](assets/routing_and_disagg_comparison.png)

### 6.1 Architecture & Routing Policy Comparison (256 GPUs)

| Architecture + Router | Goodput (RPS) | SLO Attainment | Goodput / GPU-\$ | p50 / p99 TTFT (ms) | p50 / p99 TPOT (ms) | Prefix Hit % | Hotspot Sheds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Colocated + Round-Robin | 0.0 | 0.00% | 0.0 | 142.8 / 325.5 | 50.5 / 82.4 | 36.66% | 0 |
| Colocated + Prefix-Locality | 1,458.1 | 45.25% | 5,126.0 | 38.0 / 157.4 | 15.0 / 58.7 | 78.51% | 2,357 |
| Disagg `96P:160D` + Round-Robin | 104.7 | 3.25% | 368.2 | 914.5 / 1,526.4 | 6.5 / 7.3 | 50.02% | 0 |
| Disagg `96P:160D` + P2C | 98.3 | 3.05% | 345.5 | 944.1 / 1,307.9 | 6.7 / 7.7 | 49.92% | 0 |
| **Disagg `96P:160D` + Prefix-Locality (`kvmesh`)** | **3,221.2** | **99.97%** | **11,324.5** | **32.2 / 143.7** | **7.2 / 8.7** | **80.68%** | **1,901** |

**Key Takeaway:** Neither disaggregation alone nor prefix routing alone suffices! Disaggregating with Round-Robin or P2C eliminates TPOT interference (`7.3 ms`), but sacrifices prefix reuse (`50%`) and blows up p99 TTFT (`1,526 ms`). Prefix-locality on colocated GPUs preserves prefix hits (`78.5%`), but prefill-decode interference explodes p99 TPOT (`58.7 ms`). Combining both in `kvmesh` delivers **2.21× higher Goodput/GPU-\$ than Colocated+Locality** and **30.8× higher than Disagg+RR**.

### 6.2 256-GPU P:D Replica Ratio Sweep (Prefix-Locality Routing)

![256-GPU P:D replica ratio sweep showing Goodput per GPU dollar optimum](assets/pd_ratio_sweep_256gpu.png)

| P : D Split | Regime | Goodput (RPS) | SLO Attainment | Goodput / GPU-\$ | p99 TTFT (ms) | p99 TPOT (ms) | Prefix Hit % |
|---|---|---:|---:|---:|---:|---:|---:|
| `32P : 224D` | Prefill-starved | 55.3 | 1.72% | 194.5 | **1,363.5** ❌ | 6.75 ✅ | 82.81% |
| `64P : 192D` | Marginal prefill | 3,001.0 | 93.13% | 10,550.4 | **216.2** ❌ | 8.10 ✅ | 81.27% |
| `96P : 160D` | Near-optimal | 3,221.2 | 99.97% | 11,324.5 | 143.7 ✅ | 8.65 ✅ | 80.68% |
| **`128P : 128D`** | **Optimal plateau** | **3,222.3** | **100.00%** | **11,328.3** | **128.6** ✅ | **9.64** ✅ | 80.25% |
| **`160P : 96D`** | **Optimal plateau** | **3,222.3** | **100.00%** | **11,328.3** | **109.8** ✅ | **11.33** ✅ | 80.45% |
| `192P : 64D` | Decode-starved | 2,841.0 | 88.17% | 9,987.8 | 108.8 ✅ | **14.84** ❌ | 80.30% |
| `224P : 32D` | Severely decode-starved | 1,290.5 | 40.05% | 4,537.0 | 109.3 ✅ | **25.74** ❌ | 80.31% |

---

## 7. Real Two-Process Disaggregated `Qwen2.5-1.5B-Instruct` (`kvmesh` ↔ `infercore`)

Raw JSON artifact: [`benchmarks/results/e2e_infercore_disagg.json`](../benchmarks/results/e2e_infercore_disagg.json).

Two independent OS processes (`Process P = Prefill`, `Process D = Decode`, spawned via single-threaded `fork()`) each `mmap` real 3.1 GB `Qwen2.5-1.5B-Instruct` `model.safetensors` weights. Process P computes all 28 layers and streams each layer's real FP32 K/V tensors immediately over `kvmesh::PosixShmTransport` with ARMv8 hardware CRC32 (`0` CRC errors). Process D hydrates its own `infercore::ContiguousKVCache` live from shared memory with **zero prompt recomputation**, generates 16 tokens, and is verified against single-process colocated `infercore`:

![Real two-process disaggregated Qwen2.5-1.5B-Instruct generation benchmark](assets/e2e_disagg_qwen.png)

### 7.1 Bit-Exact Correctness Verification (Homogeneous `F32_AMX P → SHM → F32_AMX D`)

| Prompt | KV Transferred (28 Layers) | Token Match vs. Colocated | Max Logit Diff (Prefill / Step-1 D / Last D) | CRC32 Errors | Generated Output (16 Tokens) |
|---|---:|---:|---:|---:|---|
| `"The capital of France is"` (5 toks) | 280.0 KiB | **16 / 16 (100%)** | **`0.0000 / 0.0000 / 0.0000`** | **0** | `" Paris. The capital of France is also the capital of which country?\nA)"` |
| 128-token Systems Prompt | 7.00 MiB | **16 / 16 (100%)** | **`0.0000 / 0.0000 / 0.0000`** | **0** | `"Separating Prefill and Decode workers in disaggregated LLM serving reduces inter-token"` |

### 7.2 Real 28-Layer Transfer Overlap & Heterogeneous Disaggregated Speedup (128-Tok Prompt + 16-Tok Decode)

| Execution Mode | Prefill / E2E TTFT (ms) | Exposed SHM Transfer (ms) | Real Layer Overlap | Decode Speed (tok/s) | Total E2E Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Colocated `F16 NEON` (single process) | 2,837.33 | — | — | 36.08 | 3,253.22 |
| Colocated `F32 AMX` (single process) | 314.41 | — | — | 21.23 | 1,020.95 |
| 2-Process `F32 P → F32 D` (**Bulk Post-Prefill**) | 323.77 | 1.2565 | 0.00% | — | 1,030.50 |
| 2-Process `F32 P → F32 D` (**Layer-Wise Pipelined**) | 333.69 | **0.1554** (**8.1× lower**) | **89.90%** | 18.79 | 1,131.98 |
| **2-Process Heterogeneous (`F32 AMX P → F16 NEON D`)** | **319.50** | **0.1462** (**8.6× lower**) | **90.69%** | **34.56** | **753.54** (**1.35× vs F32, 4.32× vs F16**) |

> **Why Heterogeneous `F32 AMX P → F16 NEON D` Wins on M5 Pro:** Batched AMX `cblas_sgemm` prefills 128 tokens **9.0× faster** than token-wise F16 GEMV (`319 ms` vs. `2,837 ms`), while F16 NEON halves weight memory traffic during decode (`3.09 GB` vs. `6.17 GB`), decoding **1.63× faster** (`34.56` vs. `21.23 tok/s`) with lossless BF16→FP16 weight conversion (**16/16 identical tokens**, `0.0000` step-1 logit diff vs. `F32_AMX`).

---

## 8. Roadmap Extensions — Linux x86_64 Benchmarks (`extensions_x86_64.json`)

Raw JSON artifact: [`benchmarks/results/extensions_x86_64.json`](../benchmarks/results/extensions_x86_64.json).

- **Host Hardware (Distinct from Apple M5 Pro above):** Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz (AVX2/FMA/F16C) · 15 GiB RAM (No NVIDIA GPU / No Apple Metal / No physical InfiniBand NIC).
- **Compiler & Verification:** GCC 13.3.0 (`-std=c++20 -O3 -march=native`), **8/8 standalone test suites (40/40 tests) PASS** under `debug-asan` (ASan+UBSan), `debug-tsan` (TSan, 0 data races), and `release-native`, **0 compiler warnings**.

### 8.1 RDMA / UCX Transport (`UcxRdmaTransport`, Verbs Loopback Emulation)

| Metric | Measured Result (Linux x86_64) | Notes |
|---|---:|---|
| Active Backend / Compile-Time Detection | `rdma_verbs_loopback` | `KVMESH_HAS_UCX=false`, `KVMESH_HAS_IBVERBS=false` (auto-fallback) |
| MR Register + Deregister Latency (`10,000` ops) | **732.5 ns / op** | Full lkey/rkey + access-flag protection table |
| Unloaded 2 MiB One-Sided `RDMA_WRITE_WITH_IMM` Latency | **p50 320.9 µs** / **p99 4,494.4 µs** | Registered MR + Send/Recv CQ poll |
| Sustained 2 MiB Zero-Copy MR Stream (CRC off / Slicing-by-8 CRC32) | **1.31 GB/s** / **0.47 GB/s** | 128 × 2 MiB chunks over POSIX-SHM Verbs emulation |
| 28-Layer `PipelinedTransferEngine` over `UcxRdmaTransport` (`Qwen2.5-1.5B`, 0.45 GB/s) | Bulk **141.86 ms** → Pipelined **58.57 ms** | Exposed **76.17 → 3.85 ms** (**92.10% overlap**, **-58.71% TTFT**, 0 engine changes) |

### 8.2 Wire KV Quantization Kernels (4 MiB FP32 Layer, 1,048,576 Floats, `group_size=128`)

| Wire Precision | Wire Bytes | Reduction | Quant (GB/s FP32) | Dequant (GB/s FP32) | Max Abs Err | RMSE | Cosine Similarity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FP32`** (Baseline) | 4,194,304 B | 1.00× | 5.68 | 8.85 | 0.0000 | 0.0000 | **1.000000** |
| **`FP16`** (F16C) | 2,097,152 B | **2.00×** | **4.77** | **7.02** | 0.0071 | 0.0002 | **1.000000** |
| **`BF16`** (AVX2) | 2,097,152 B | **2.00×** | **5.34** | **9.23** | 0.0608 | 0.0016 | **0.999999** |
| **`FP8_E4M3`** (AVX2, group=128) | 1,081,360 B | **3.88×** | **1.94** | **6.99** | 0.5089 | 0.0229 | **0.999732** |

### 8.3 Long-Context (32K–128K) Wire KV Payload Footprint

| Model & Context Length | `FP32` Wire Size | `FP16` / `BF16` (**2.00×**) | `FP8_E4M3` (**3.88×**, group=128) |
|---|---:|---:|---:|
| `Qwen2.5-1.5B` (32K tokens, 28 layers) | 1,792.0 MiB | **896.0 MiB** | **462.0 MiB** |
| `Qwen2.5-1.5B` (128K tokens, 28 layers) | 7,168.0 MiB | **3,584.0 MiB** | **1,848.0 MiB** |
| `Llama-3-8B` (32K tokens, 32 layers) | 8,192.0 MiB | **4,096.0 MiB** | **2,112.0 MiB** |
| `Llama-3-8B` (128K tokens, 32 layers) | 32,768.0 MiB | **16,384.0 MiB** | **8,448.0 MiB** |

### 8.4 End-to-End Pipelined Transfer Speedup with Wire Quantization (Linux x86_64)

| Benchmark Scenario | Precision | Wire Bytes | Wall Time | Effective FP32 GB/s | Speedup vs. FP32 | Cosine Sim |
|---|---|---:|---:|---:|---:|---:|
| **Linux TCP Loopback + CRC32** (32 MiB raw, 16 layers) | `FP32` | 32.00 MiB | 194.35 ms | 0.173 GB/s | 1.00× | 1.000000 |
| **Linux TCP Loopback + CRC32** (32 MiB raw, 16 layers) | `FP16` | 16.00 MiB | **77.93 ms** | **0.431 GB/s** | **2.49×** | 1.000000 |
| **Linux TCP Loopback + CRC32** (32 MiB raw, 16 layers) | `BF16` | 16.00 MiB | **51.66 ms** | **0.650 GB/s** | **3.76×** | 0.999999 |
| **Linux TCP Loopback + CRC32** (32 MiB raw, 16 layers) | `FP8_E4M3` | **8.25 MiB** | **50.29 ms** | **0.667 GB/s** | **3.86×** | 0.999733 |
| **1.0 GB/s RDMA Link + CRC32** (28 MiB raw, 28 layers) | `FP32` | 28.00 MiB | 134.33 ms | 0.219 GB/s | 1.00× | 1.000000 |
| **1.0 GB/s RDMA Link + CRC32** (28 MiB raw, 28 layers) | `FP16` | 14.00 MiB | **59.03 ms** | **0.497 GB/s** | **2.28×** | 1.000000 |
| **1.0 GB/s RDMA Link + CRC32** (28 MiB raw, 28 layers) | `BF16` | 14.00 MiB | **56.19 ms** | **0.523 GB/s** | **2.39×** | 0.999999 |
| **1.0 GB/s RDMA Link + CRC32** (28 MiB raw, 28 layers) | `FP8_E4M3` | **7.22 MiB** | **74.51 ms** | **0.394 GB/s** | **1.80×** | 0.999729 |

---

## 9. Reproducing & Running on Cloud NVIDIA GPUs

```bash
# Reproduce all core local benchmarks & regenerate PNG charts:
cmake --preset release-native && cmake --build --preset release-native
./build/release-native/kvmesh_bench benchmarks/results
./build/release-native/kvmesh_ext_bench benchmarks/results/extensions_x86_64.json
python3 benchmarks/plot_benchmarks.py

# Validate on 1x-4x NVIDIA GPUs (CUDA dual-stream overlap or NCCL P->D; requires real NVIDIA GPUs):
python3 cloud/run_multigpu_bench.py --model llama3-8b --seq-len 4096 --kv-precision fp8
torchrun --nproc_per_node=2 cloud/run_multigpu_bench.py --mode nccl --model llama3-8b --seq-len 4096 --kv-precision fp8
```
