# First-Principles Mathematical Foundations of `kvmesh`

This document derives the exact physical, algorithmic, and queueing equations that govern disaggregated LLM inference serving and drive every design decision in `kvmesh`.

---

## 1. Why Colocated Prefill & Decode Fails Under Tight Interactive SLOs

Autoregressive transformer serving consists of two fundamentally opposite hardware regimes:

1. **Prefill (Prompt Ingestion)** — *Compute-Bound*:
   Processing $L_{\text{miss}}$ uncached prompt tokens attending over $L_{\text{hit}} + L_{\text{miss}}$ total context performs:
   $$\text{FLOPs}_{\text{prefill}}(L_{\text{hit}}, L_{\text{miss}}) \approx 2 P_{\text{active}} L_{\text{miss}} + 2 N_L d_{\text{model}} L_{\text{miss}} \left(L_{\text{hit}} + \frac{L_{\text{miss}}}{2}\right)$$
   Its arithmetic intensity is $\Theta(L_{\text{miss}})$ FLOPs/byte ($\gg$ H100's $\approx 295$ FLOPs/byte ridge point for $L_{\text{miss}} \ge 512$), saturating tensor cores.

2. **Decode (Token Generation)** — *Memory-Bandwidth-Bound*:
   Generating 1 token per sequence across a batch of $B$ active requests reads all model weights $W_{\text{bytes}}$ plus all active KV cache tensors from HBM:
   $$T_{\text{decode\_step}}(B) = t_{\text{launch}} + \max\!\left(\frac{W_{\text{bytes}} + B_{\text{tok}} \sum_{r=1}^{B} L_r}{BW_{\text{hbm}}},\; \frac{2 P_{\text{active}} B}{F_{\text{sustained}}}\right)$$
   Its arithmetic intensity at interactive batch sizes ($B \in [1, 64]$) is far below the ridge point, making **TPOT (Time Per Output Token)** strictly governed by HBM3 bandwidth ($3.35\text{ TB/s}$ on H100 SXM5).

**Colocation Interference:**
When prefill and decode share the same GPU, every arriving long prompt injects a compute burst of duration $T_{\text{prefill}}$ (tens to hundreds of milliseconds). Even with chunked prefill, an active prefill duty cycle $d_P \in (0, 1)$ stretches decode step latency by at least $\frac{1}{1 - d_P}$ and injects head-of-line burst stalls. In our 256-GPU H100 simulation at 3,200 RPS (`Llama-3-8B`, TTFT ≤ 180 ms, TPOT ≤ 14 ms), colocated GPUs suffer **p99 TPOT = 58.7–82.4 ms**, collapsing SLO attainment to **0.0–45.25%**.

Disaggregating the fleet into dedicated **Prefill GPUs ($N_P$)** and **Decode GPUs ($N_D$)** decouples the two rooflines completely — cutting p99 TPOT down to **8.65 ms** — *provided* we solve two new bottlenecks: **P→D KV transfer latency** and **cross-replica KV prefix fragmentation**.

---

## 2. Exact KV Cache Sizing & Layer-Wise Pipelined Overlap

### 2.1 Exact GQA KV Footprint
For a Grouped-Query Attention (GQA) transformer with $N_L$ layers, $n_{\text{kv}}$ KV heads, head dimension $d_h$, and element size $b$ bytes (2 for FP16/BF16, 1 for FP8):

$$B_{\text{tok,layer}} = 2 \cdot n_{\text{kv}} \cdot d_h \cdot b$$
$$B_{\text{layer}}(L) = 2 \cdot n_{\text{kv}} \cdot d_h \cdot L \cdot b$$
$$B_{\text{total}}(L) = N_L \cdot B_{\text{layer}}(L)$$

| Model | $N_L$ | $n_{\text{kv}}$ | $d_h$ | $b$ | Bytes / Token / Layer | Total KV at $L = 2048$ | Total KV at $L = 4096$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | 28 | 2 | 128 | 2 | 1,024 B | 56.0 MiB | 112.0 MiB |
| **Llama-3-8B** | 32 | 8 | 128 | 2 | 4,096 B | 256.0 MiB | 512.0 MiB |
| **Llama-3-70B** | 80 | 8 | 128 | 2 | 4,096 B | 640.0 MiB | 1,280.0 MiB |

### 2.2 Bulk vs. Layer-Wise Pipelined Transfer Bounds
Let $t_{\text{comp}}$ be the prefill compute time of one transformer layer and $t_{\text{xfer}} = B_{\text{layer}}(L) / BW_{\text{link}}$ be its interconnect transmission time.

- **Bulk Post-Prefill Copy:** Computes all $N_L$ layers, then transmits all $N_L$ layers sequentially:
  $$T_{\text{bulk}} = N_L \cdot t_{\text{comp}} + N_L \cdot t_{\text{xfer}}$$
- **Layer-Wise Pipelined Transfer (`PipelinedTransferEngine`):** As soon as layer $l$ finishes prefill, an asynchronous DMA/transport thread immediately streams layer $l$'s KV tensor while the compute engine executes layer $l + 1$:
  $$T_{\text{pipe}} = t_{\text{comp}} + (N_L - 1) \cdot \max(t_{\text{comp}}, t_{\text{xfer}}) + t_{\text{xfer}}$$

Defining **exposed transfer overhead** $\Delta T_{\text{exposed}} = T_{\text{pipe}} - N_L t_{\text{comp}}$ and **overlap efficiency**:
$$\eta_{\text{overlap}} = 1 - \frac{\Delta T_{\text{exposed}}}{N_L \cdot t_{\text{xfer}}}$$

Whenever the interconnect stays ahead of compute ($t_{\text{xfer}} \le t_{\text{comp}}$), **$(N_L - 1)$ layer transfers hide completely behind prefill**, leaving only the final layer's $t_{\text{xfer}}$ exposed:
$$\eta_{\text{overlap}}^{\max} = \frac{N_L - 1}{N_L}$$
For 28-layer Qwen2.5-1.5B, $\eta_{\text{overlap}}^{\max} = 27/28 = \mathbf{96.43\%}$. On Apple M5 Pro, `kvmesh` measures **96.10%** real overlap efficiency, reducing exposed transfer from **39.66 ms → 1.55 ms**.

### 2.3 Bandwidth Saturation & Automatic Colocated Fallback
When concurrent requests saturate the P→D interconnect ($t_{\text{xfer}} > t_{\text{comp}}$ or queue depth grows), transfer wait overtakes prefill. `TransferBackpressureMonitor` tracks live pending bytes $Q_{\text{bytes}}$ and an EWMA of measured link bandwidth $\widehat{BW}_{\text{link}}$, evaluating admission before sending:
$$\widehat{T}_{\text{TTFT}} = \max\!\left(\widehat{T}_{\text{prefill}},\; \frac{Q_{\text{bytes}} + B_{\text{total}}(L)}{\widehat{BW}_{\text{link}}}\right)$$
If $\widehat{T}_{\text{TTFT}} > \rho \cdot \text{SLO}_{\text{TTFT}}$ (default $\rho = 0.90$) or pending chunks hit high-watermark, `PipelinedTransferEngine` **automatically falls back to colocated decode** rather than queueing behind a congested fabric.

---

## 3. Straggler-Proof Prefix-Locality Routing & Hot-Spot Shedding

Disaggregating without prefix-aware routing destroys cache locality: across $N_P$ prefill replicas, stateless Round-Robin or Power-of-Two-Choices (P2C) scatters identical system prompts across all $N_P$ GPUs, dropping cache hit rates from ~80% to ~50% and exhausting prefill capacity.

### 3.1 Causal Radix Directory & Staleness Decay
Each prompt is chunked into fixed KV page blocks of $B_{\text{page}} = 16$ tokens and hashed sequentially:
$$H_0 = \text{seed}, \qquad H_k = \text{mix}(H_{k-1},\; \text{tokens}[k B_{\text{page}} \dots (k+1) B_{\text{page}} - 1])$$
Because KV attention is strictly **causal**, block $k$ is only reusable if every ancestor block $0 \dots k-1$ is resident and non-expired on the same worker. `DistributedRadixDirectory` enforces this contiguity invariant and applies bounded-staleness confidence decay:
$$c_w(\Delta t) = \begin{cases} \exp(-\Delta t / \tau_{\text{soft}}) & \text{if } \Delta t \le \text{TTL}_{\text{hard}} \\ 0 \text{ (filtered)} & \text{if } \Delta t > \text{TTL}_{\text{hard}} \end{cases}$$

### 3.2 Net TTFT Saving (Why Naive $\Delta\text{TTFT}_{\text{hit}}$ Fails on Stragglers)
A subtle distributed-systems pitfall arises if a router naively scores $\Delta\text{TTFT}_{\text{hit}}(w) = c_w L_{\text{hit}}(w) / R_w$ using worker $w$'s own prefill rate $R_w$: **a 3× slower straggler ($R_w = R_{\text{ref}}/3$) receives a 3× LARGER "saving" bonus** because avoiding a cache miss on an infinitely slow node appears to save infinite time!

Instead, `PrefixLocalityRouter` computes the **net TTFT gain relative to a healthy fleet reference rate** $R_{\text{ref}} = \max_{u} R_u$:
$$\Delta\text{TTFT}_{\text{net}}(w) = \frac{L}{R_{\text{ref}}} - \frac{\max(0,\; L - c_w L_{\text{hit}}(w))}{R_w}$$
- On **homogeneous healthy workers** ($R_w = R_{\text{ref}}$), this reduces identically to $c_w L_{\text{hit}}(w) / R_{\text{ref}}$.
- On a **3× straggler**, uncached suffix tokens incur a 3× penalty, automatically steering traffic away from degraded nodes!

Combined with convex KV utilization pressure $P_{\text{kv}}(u_w) = 10 u_w + 100 \max(0, u_w - u_{\text{soft}})^2$ and a hard OOM barrier above $u_{\text{hard}} = 0.92$:
$$\text{Score}(w) = \alpha \cdot \Delta\text{TTFT}_{\text{net}}(w) - \beta \cdot \text{QueueWait}(w) - \gamma \cdot P_{\text{kv}}(u_w) - \mathbb{I}[u_w \ge u_{\text{hard}}] \cdot M$$

Under Zipfian skew, once a hot prefix's owner builds queue wait $\beta \cdot \text{QueueWait}(w^*) > \alpha \cdot \Delta\text{TTFT}_{\text{net}}(w^*)$, overflow requests **automatically shed onto a cool worker**, dynamically replicating the hot prefix across the exact number of GPUs needed by live demand.

---

## 4. Analytical Crossover Prompt Length $L^*$ (Prefetch vs. Recompute)

When a long-context prefix has been demoted to **Tier 2 NVMe** (at bandwidth $BW_{\text{tier}}$ and fixed I/O latency $t_{\text{io}}$), should we fetch it from SSD or recompute prefill on the GPU?

- **Fetch latency** scales **linearly** in prompt length $L$:
  $$T_{\text{fetch}}(L) = t_{\text{io}} + \frac{N_L \cdot B_{\text{tok,layer}} \cdot L}{BW_{\text{tier}}}$$
- **Recompute latency** scales **quadratically** due to causal self-attention:
  $$T_{\text{recompute}}(L) = t_{\text{comp}} + \frac{2 P_{\text{active}} L + 2 N_L d_{\text{model}} L^2}{F_{\text{gpu}}}$$

Solving $T_{\text{recompute}}(L^*) = T_{\text{fetch}}(L^*)$ yields the closed-form quadratic $a L^2 + b L + c = 0$:
$$a = \frac{2 N_L d_{\text{model}}}{F_{\text{gpu}}}, \qquad b = \frac{2 P_{\text{active}}}{F_{\text{gpu}}} - \frac{N_L B_{\text{tok,layer}}}{BW_{\text{tier}}}, \qquad c = t_{\text{comp}} - t_{\text{io}}$$
$$L^* = \max\!\left(0,\; \frac{-b + \sqrt{b^2 - 4ac}}{2a}\right)$$

**Two Physical Regimes (validated against measured 853.3 MB/s single-thread `F_NOCACHE` NVMe on M5 Pro vs. 300 TF/s GPU):**
1. **Large Models (`Llama-3-70B`, $b > 0$):** Linear projection recompute FLOPs ($140\text{ GFLOP/tok}$) already overwhelm NVMe read cost ($328\text{ KB/tok}$). Fetch beats recompute almost immediately: **$L^* = 1.94$ tokens**.
2. **Small Models (`Qwen2.5-1.5B`, $b < 0$):** Linear projection FLOPs ($3.08\text{ GFLOP/tok}$) are so fast on a 300 TF/s GPU that recomputing beats single-thread 853 MB/s NVMe until $O(L^2)$ attention crosses over at **$L^* = 81,387$ tokens** (dropping to $L^* = 14,225$ at 2 GB/s NVMe or $< 100$ tokens from Tier 1 Host RAM at 50+ GB/s PCIe/Unified memory!).

When **async lookahead prefetch** overlaps Tier 2 → Tier 0 loading behind scheduling/network lead time, effective critical-path fetch latency drops from $180.04\text{ µs}$ to **$3.71\text{ µs}$ (48.6× faster)**, making KV reuse profitable even at short prompt lengths.

---

## 5. Lock-Free SPSC Memory Ordering & Closed-Loop Goodput Control

### 5.1 Zero-Contention Telemetry Ring (`LockFreeSpscRing`)
Each worker thread owns a dedicated `alignas(64)` single-producer single-consumer ring of 64-byte `LineageEvent` structs:
- Producer owns `head_` and a producer-private shadow `cached_tail_` on separate 64B cache lines.
- On the common (non-full) path, `try_push()` performs **zero cross-core atomic reads** (only `head_.load(relaxed)` + slot write + `head_.store(head + 1, release)`).
- Ring pages are **prefaulted once at construction**, eliminating minor VM page faults during live traffic and achieving **1.80 ns/op** and **0.217% relative overhead** inside `PrefixLocalityRouter::route()`.

### 5.2 Goodput-per-GPU-\$ Control Law (`GoodputAutoTuner`)
For a fleet of $N = N_P + N_D$ GPUs costing $C_{\text{hr}}$ USD/GPU-hr delivering $\lambda_{\text{good}}$ requests/sec that simultaneously satisfy $\text{TTFT} \le \text{SLO}_{\text{TTFT}}$ and $\text{TPOT} \le \text{SLO}_{\text{TPOT}}$:
$$\text{Goodput/\$} = \frac{\lambda_{\text{good}}}{(N_P + N_D) \cdot C_{\text{hr}} / 3600}$$
`GoodputAutoTuner` shifts GPUs between Prefill and Decode pools subject to three stability invariants:
1. **Deadband Hysteresis:** Ignores utilization imbalances $|\rho_P - \rho_D| \le 12\%$ when both SLOs are met.
2. **Cooldown Window:** Enforces $\Delta t \ge T_{\text{cooldown}}$ between topology mutations to allow KV caches to warm after a replica role flip.
3. **Donor-Pool Headroom Veto:** Refuses to borrow GPUs from a pool whose p99 latency already exceeds $85\%$ of its SLO ceiling, preventing oscillation from one SLO cliff straight into the opposite cliff.
