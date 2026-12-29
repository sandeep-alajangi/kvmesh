#include "kvmesh/cluster_sim.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <list>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace kvmesh {

namespace {

struct FastRng {
  uint64_t state;
  explicit FastRng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

  uint64_t next_u64() noexcept {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
  }

  double next_unit() noexcept {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  uint32_t next_range(uint32_t lo, uint32_t hi) noexcept {
    if (hi <= lo) {
      return lo;
    }
    return lo + static_cast<uint32_t>(next_u64() % (hi - lo + 1));
  }
};

double percentile(std::vector<double> v, double p) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// Per-worker LRU KV block cache modeling real HBM KV block residency & evictions.
class WorkerKvCache {
 public:
  explicit WorkerKvCache(size_t max_blocks) : max_blocks_(std::max<size_t>(max_blocks, 64)) {}

  // Returns how many contiguous prefix blocks from `blocks` are resident in HBM.
  uint32_t count_prefix_hits(const std::vector<uint64_t>& blocks) {
    uint32_t hits = 0;
    for (uint64_t bh : blocks) {
      auto it = map_.find(bh);
      if (it == map_.end()) {
        break;
      }
      lru_.splice(lru_.begin(), lru_, it->second);
      ++hits;
    }
    return hits;
  }

  // Inserts all blocks into the worker's LRU KV cache, returning any evicted block keys.
  std::vector<uint64_t> insert_blocks(const std::vector<uint64_t>& blocks) {
    std::vector<uint64_t> evicted;
    for (uint64_t bh : blocks) {
      auto it = map_.find(bh);
      if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        continue;
      }
      lru_.push_front(bh);
      map_.emplace(bh, lru_.begin());
      while (map_.size() > max_blocks_) {
        const uint64_t victim = lru_.back();
        lru_.pop_back();
        map_.erase(victim);
        evicted.push_back(victim);
      }
    }
    return evicted;
  }

  [[nodiscard]] double utilization() const noexcept {
    return std::min(1.0, static_cast<double>(map_.size()) / static_cast<double>(max_blocks_));
  }

 private:
  size_t max_blocks_;
  std::list<uint64_t> lru_;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> map_;
};

// Roofline prefill latency (ms) for computing `uncached_tokens` attending over
// `cached_tokens + uncached_tokens` context.
double compute_prefill_ms(const GpuHardwareSpec& gpu,
                          const ModelServingSpec& model,
                          uint32_t cached_tokens,
                          uint32_t uncached_tokens) noexcept {
  if (uncached_tokens == 0) {
    return gpu.kernel_launch_ms;
  }
  const double f_sust = std::max(gpu.peak_bf16_flops * gpu.prefill_mfu, 1e9);
  const double l_miss = static_cast<double>(uncached_tokens);
  const double l_total = static_cast<double>(cached_tokens + uncached_tokens);

  // Linear projection FLOPs: 2 * P_active * L_miss
  // Causal self-attention FLOPs across N_L layers:
  //   2 * N_L * d_model * L_miss * (2 * L_hit + L_miss) / 2
  const double linear_flops = 2.0 * model.active_params * l_miss;
  const double attn_flops =
      2.0 * static_cast<double>(model.kv_geometry.num_layers) *
      static_cast<double>(model.d_model) * l_miss * (0.5 * (l_total + static_cast<double>(cached_tokens)));

  // Reading weights once + KV of cached prefix once (memory bound floor).
  const double cached_kv_bytes =
      static_cast<double>(model.kv_geometry.total_kv_bytes(cached_tokens));
  const double mem_s = (model.weight_bytes + cached_kv_bytes) / gpu.hbm_bandwidth_bps;
  const double comp_s = (linear_flops + attn_flops) / f_sust;
  return gpu.kernel_launch_ms + std::max(mem_s, comp_s) * 1e3;
}

// Roofline single decode step latency (ms) for a batch of active decode
// sequences sharing HBM bandwidth on a single GPU.
double compute_decode_step_ms(const GpuHardwareSpec& gpu,
                              const ModelServingSpec& model,
                              uint32_t batch_size,
                              uint64_t active_batch_tokens) noexcept {
  const uint32_t b = std::max<uint32_t>(1u, batch_size);
  const double kv_read_bytes =
      static_cast<double>(model.kv_geometry.num_layers) *
      static_cast<double>(model.kv_geometry.bytes_per_token_per_layer()) *
      static_cast<double>(active_batch_tokens);
  const double mem_s = (model.weight_bytes + kv_read_bytes) / gpu.hbm_bandwidth_bps;
  const double comp_s = (2.0 * model.active_params * static_cast<double>(b)) /
                        std::max(gpu.peak_bf16_flops * 0.45, 1e9);
  return gpu.kernel_launch_ms + std::max(mem_s, comp_s) * 1e3;
}

}  // namespace

std::vector<SimulatedRequest> generate_agentic_trace(const WorkloadTraceConfig& cfg) {
  FastRng rng(cfg.seed);

  // Build Zipfian CDF over shared system prompt templates.
  const uint32_t K = std::max<uint32_t>(1u, cfg.num_shared_system_prompts);
  std::vector<double> zipf_cdf(K);
  double norm = 0.0;
  for (uint32_t i = 0; i < K; ++i) {
    norm += 1.0 / std::pow(static_cast<double>(i + 1), cfg.zipf_skew);
    zipf_cdf[i] = norm;
  }
  for (double& v : zipf_cdf) {
    v /= norm;
  }

  auto sample_zipf = [&]() -> uint32_t {
    const double u = rng.next_unit();
    auto it = std::lower_bound(zipf_cdf.begin(), zipf_cdf.end(), u);
    return static_cast<uint32_t>(std::min<ptrdiff_t>(it - zipf_cdf.begin(), K - 1));
  };

  // Pre-build deterministic system prompt token sequences (16-token blocks).
  constexpr uint32_t kBlockSize = 16;
  std::vector<std::vector<uint32_t>> system_templates(K);
  for (uint32_t p = 0; p < K; ++p) {
    system_templates[p].resize(cfg.system_prompt_tokens);
    for (uint32_t i = 0; i < cfg.system_prompt_tokens; ++i) {
      system_templates[p][i] = (p + 1u) * 100000u + i;
    }
  }

  // Active multi-turn sessions accumulate conversation history across turns.
  struct SessionState {
    uint32_t session_id = 0;
    uint32_t turn = 0;
    uint32_t max_turns = 1;
    std::vector<uint32_t> tokens;
  };
  std::vector<SessionState> active_sessions;
  uint32_t next_session_id = 1;

  std::vector<SimulatedRequest> trace;
  trace.reserve(cfg.num_requests);
  double t_ms = 0.0;
  const double mean_interarrival_ms = 1000.0 / std::max(cfg.arrival_rps, 0.1);

  for (uint32_t i = 0; i < cfg.num_requests; ++i) {
    // Exponential inter-arrival time (Poisson arrival process).
    const double u = std::clamp(rng.next_unit(), 1e-9, 1.0 - 1e-9);
    t_ms += -std::log(1.0 - u) * mean_interarrival_ms;

    SessionState* sess = nullptr;
    if (!active_sessions.empty() && rng.next_unit() < 0.72) {
      const size_t idx = static_cast<size_t>(rng.next_u64() % active_sessions.size());
      sess = &active_sessions[idx];
    } else {
      SessionState s{};
      s.session_id = next_session_id++;
      s.turn = 0;
      s.max_turns = rng.next_range(2, std::max<uint32_t>(2, cfg.max_turns_per_session));
      const uint32_t tmpl = sample_zipf();
      s.tokens = system_templates[tmpl];
      active_sessions.push_back(std::move(s));
      sess = &active_sessions.back();
    }

    const uint32_t turn_add =
        rng.next_range(cfg.user_turn_tokens_min, cfg.user_turn_tokens_max);
    for (uint32_t t = 0; t < turn_add; ++t) {
      sess->tokens.push_back(50000000u + sess->session_id * 10000u + sess->turn * 1024u + t);
    }

    SimulatedRequest req{};
    req.request_id = i + 1;
    req.arrival_ms = t_ms;
    req.prompt_tokens = static_cast<uint32_t>(sess->tokens.size());
    req.output_tokens = rng.next_range(cfg.output_tokens_min, cfg.output_tokens_max);
    req.session_id = sess->session_id;
    req.turn_index = sess->turn;
    req.prefix_block_hashes = compute_prefix_block_hashes(sess->tokens, kBlockSize);
    trace.push_back(std::move(req));

    sess->turn += 1;
    if (sess->turn >= sess->max_turns || active_sessions.size() > 128) {
      const size_t idx = static_cast<size_t>(sess - active_sessions.data());
      if (idx < active_sessions.size()) {
        active_sessions.erase(active_sessions.begin() + static_cast<ptrdiff_t>(idx));
      }
    }
  }

  return trace;
}

ClusterSimResult run_cluster_simulation(const ClusterSimConfig& cfg,
                                        const std::vector<SimulatedRequest>& trace) {
  ClusterSimResult res{};
  res.total_gpus = cfg.total_gpus;
  res.mode = cfg.mode;
  res.routing = cfg.routing;
  if (trace.empty() || cfg.total_gpus == 0 || cfg.model.kv_geometry.num_layers == 0) {
    return res;
  }

  const uint32_t num_p =
      (cfg.mode == ClusterMode::kDisaggregated) ? cfg.prefill_gpus : cfg.total_gpus;
  const uint32_t num_d =
      (cfg.mode == ClusterMode::kDisaggregated) ? cfg.decode_gpus : cfg.total_gpus;
  if (num_p == 0 || num_d == 0 ||
      (cfg.mode == ClusterMode::kDisaggregated && num_p + num_d > cfg.total_gpus)) {
    return res;
  }
  res.prefill_gpus = num_p;
  res.decode_gpus = num_d;

  // Compute per-GPU KV block capacity from HBM budget.
  const uint32_t block_tokens = cfg.dir_cfg.block_size_tokens;
  const double bytes_per_block =
      static_cast<double>(cfg.model.kv_geometry.total_kv_bytes(block_tokens));
  const size_t blocks_per_gpu = static_cast<size_t>(
      (cfg.gpu.hbm_kv_capacity_gb * 1e9) / std::max(bytes_per_block, 1.0));

  // Roofline prefill throughput (tokens/ms) used by PrefixLocalityRouter scoring.
  const double est_prefill_1k_ms =
      compute_prefill_ms(cfg.gpu, cfg.model, 0, 1024);
  const double prefill_tok_per_ms = 1024.0 / std::max(est_prefill_1k_ms, 0.1);

  DistributedRadixDirectory directory(cfg.dir_cfg);
  std::unique_ptr<IRouter> router;
  PrefixLocalityRouter* locality_ptr = nullptr;
  switch (cfg.routing) {
    case RoutingPolicy::kRoundRobin:
      router = std::make_unique<RoundRobinRouter>();
      break;
    case RoutingPolicy::kPowerOfTwoChoices:
      router = std::make_unique<PowerOfTwoChoicesRouter>();
      break;
    case RoutingPolicy::kPrefixLocality: {
      auto loc = std::make_unique<PrefixLocalityRouter>(directory, cfg.locality_cfg);
      locality_ptr = loc.get();
      router = std::move(loc);
      break;
    }
  }

  struct ActiveDecode {
    double finish_ms = 0.0;
    uint32_t total_tokens = 0;
  };

  struct SimWorker {
    uint32_t id = 0;
    WorkerRole role = WorkerRole::kPrefill;
    double prefill_busy_until_ms = 0.0;
    double busy_prefill_total_ms = 0.0;
    double busy_decode_total_ms = 0.0;
    double decode_load_end_ms = 0.0;
    std::vector<ActiveDecode> active_decodes;
    std::vector<std::pair<double, double>> prefill_intervals;  // [start_ms, end_ms] for colocated interference
    WorkerKvCache kv_cache;

    SimWorker(uint32_t wid, WorkerRole r, size_t max_blocks)
        : id(wid), role(r), kv_cache(max_blocks) {}

    void prune_finished_decodes(double now_ms) {
      active_decodes.erase(
          std::remove_if(active_decodes.begin(), active_decodes.end(),
                         [now_ms](const ActiveDecode& d) { return d.finish_ms <= now_ms; }),
          active_decodes.end());
    }

    uint64_t active_decode_tokens() const noexcept {
      uint64_t sum = 0;
      for (const auto& d : active_decodes) {
        sum += d.total_tokens;
      }
      return sum;
    }
  };

  std::vector<SimWorker> workers;
  std::vector<WorkerLoadState> load_states;

  if (cfg.mode == ClusterMode::kColocated) {
    workers.reserve(cfg.total_gpus);
    load_states.resize(cfg.total_gpus);
    for (uint32_t i = 0; i < cfg.total_gpus; ++i) {
      workers.emplace_back(i, WorkerRole::kColocated, blocks_per_gpu);
    }
  } else {
    workers.reserve(num_p + num_d);
    load_states.resize(num_p + num_d);
    for (uint32_t i = 0; i < num_p; ++i) {
      workers.emplace_back(i, WorkerRole::kPrefill, blocks_per_gpu);
    }
    for (uint32_t i = 0; i < num_d; ++i) {
      workers.emplace_back(num_p + i, WorkerRole::kDecode, blocks_per_gpu);
    }
  }

  std::vector<double> ttft_samples;
  std::vector<double> tpot_samples;
  ttft_samples.reserve(trace.size());
  tpot_samples.reserve(trace.size());

  uint64_t total_prompt_tokens = 0;
  uint64_t total_hit_tokens = 0;
  double max_finish_ms = 0.0;

  // Process arrivals in chronological order (discrete-event timeline).
  for (const auto& req : trace) {
    const double now_ms = req.arrival_ms;

    // Refresh worker load telemetry at event time `now_ms`.
    for (size_t i = 0; i < workers.size(); ++i) {
      auto& w = workers[i];
      w.prune_finished_decodes(now_ms);
      auto& st = load_states[i];
      st.worker_id = w.id;
      st.role = w.role;
      st.healthy = true;
      st.prefill_tokens_per_ms = prefill_tok_per_ms;
      st.last_heartbeat_ms = static_cast<uint64_t>(now_ms);

      if (w.role == WorkerRole::kPrefill) {
        st.estimated_queue_wait_ms = std::max(0.0, w.prefill_busy_until_ms - now_ms);
        st.kv_cache_utilization = w.kv_cache.utilization();
      } else if (w.role == WorkerRole::kDecode) {
        const uint32_t active_b = static_cast<uint32_t>(w.active_decodes.size());
        const double step_ms =
            compute_decode_step_ms(cfg.gpu, cfg.model, active_b + 1,
                                   w.active_decode_tokens() + req.prompt_tokens);
        st.estimated_queue_wait_ms = step_ms * (1.0 + 0.08 * static_cast<double>(active_b));
        const double active_kv_gb =
            static_cast<double>(cfg.model.kv_geometry.total_kv_bytes(
                static_cast<uint32_t>(std::min<uint64_t>(w.active_decode_tokens(), 10000000ULL)))) *
            1e-9;
        st.kv_cache_utilization = std::min(0.99, active_kv_gb / std::max(cfg.gpu.hbm_kv_capacity_gb, 1.0));
      } else {
        // Colocated worker bears BOTH prefill queue wait and active decode KV occupancy!
        const double p_wait = std::max(0.0, w.prefill_busy_until_ms - now_ms);
        const double active_kv_gb =
            static_cast<double>(cfg.model.kv_geometry.total_kv_bytes(
                static_cast<uint32_t>(std::min<uint64_t>(w.active_decode_tokens(), 10000000ULL)))) *
            1e-9;
        const double decode_kv_util = active_kv_gb / std::max(cfg.gpu.hbm_kv_capacity_gb, 1.0);
        st.estimated_queue_wait_ms =
            p_wait + 1.5 * static_cast<double>(w.active_decodes.size());
        st.kv_cache_utilization = std::min(0.99, std::max(w.kv_cache.utilization() * 0.5, decode_kv_util));
      }
    }

    // 1. Route prefill (or colocated) request.
    RoutingRequest rreq{};
    rreq.request_id = req.request_id;
    rreq.prefix_block_hashes = req.prefix_block_hashes;
    rreq.prompt_tokens = req.prompt_tokens;
    rreq.now_ms = static_cast<uint64_t>(now_ms);
    rreq.target_role = (cfg.mode == ClusterMode::kDisaggregated) ? WorkerRole::kPrefill
                                                                 : WorkerRole::kColocated;

    const RoutingDecision p_dec = router->route(rreq, load_states);
    if (!p_dec.valid || p_dec.selected_worker_id >= workers.size()) {
      continue;
    }
    SimWorker& p_worker = workers[p_dec.selected_worker_id];

    // Check actual HBM prefix residency on the selected prefill worker!
    const uint32_t hit_blocks = p_worker.kv_cache.count_prefix_hits(req.prefix_block_hashes);
    const uint32_t hit_tokens = std::min(req.prompt_tokens, hit_blocks * block_tokens);
    const uint32_t miss_tokens = req.prompt_tokens - hit_tokens;

    // Report stale directory index misses when local LRU evicted prefix blocks
    // that the router expected to be resident on `p_worker`.
    if (locality_ptr != nullptr && p_dec.matched_prefix_tokens > hit_tokens &&
        hit_blocks < req.prefix_block_hashes.size()) {
      locality_ptr->report_stale_prefix_miss(p_worker.id, req.prefix_block_hashes, hit_blocks);
    }

    total_prompt_tokens += req.prompt_tokens;
    total_hit_tokens += hit_tokens;

    const double prefill_exec_ms =
        compute_prefill_ms(cfg.gpu, cfg.model, hit_tokens, miss_tokens);
    const double prefill_start_ms = std::max(now_ms, p_worker.prefill_busy_until_ms);
    const double prefill_end_ms = prefill_start_ms + prefill_exec_ms;
    p_worker.prefill_busy_until_ms = prefill_end_ms;
    p_worker.busy_prefill_total_ms += prefill_exec_ms;

    // Update worker KV cache & distributed radix directory.
    (void)p_worker.kv_cache.insert_blocks(req.prefix_block_hashes);
    directory.insert_prefix(p_worker.id, req.prefix_block_hashes,
                            static_cast<uint64_t>(prefill_end_ms));

    double exposed_xfer_ms = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double finish_ms = 0.0;

    if (cfg.mode == ClusterMode::kDisaggregated) {
      // 2. P -> D KV transfer (layer-wise pipelined hides (N_L - 1) / N_L layers behind prefill).
      const uint64_t kv_bytes = cfg.model.kv_geometry.total_kv_bytes(req.prompt_tokens);
      const double total_xfer_ms =
          static_cast<double>(kv_bytes) / (std::max(cfg.gpu.p2d_link_gbps, 0.1) * 1e6);
      const double single_layer_xfer_ms =
          total_xfer_ms / static_cast<double>(cfg.model.kv_geometry.num_layers);

      if (cfg.enable_pipelined_transfer) {
        const double overlap_budget_ms =
            prefill_exec_ms *
            (static_cast<double>(cfg.model.kv_geometry.num_layers - 1) /
             static_cast<double>(cfg.model.kv_geometry.num_layers));
        exposed_xfer_ms = std::max(single_layer_xfer_ms, total_xfer_ms - overlap_budget_ms);
      } else {
        exposed_xfer_ms = total_xfer_ms;
      }

      // 3. Select least-loaded Decode GPU (by lowest active KV + batch step latency).
      SimWorker* best_d = &workers[num_p];
      double best_d_load = 1e18;
      for (uint32_t d = num_p; d < num_p + num_d; ++d) {
        workers[d].prune_finished_decodes(prefill_end_ms + exposed_xfer_ms);
        const uint32_t b = static_cast<uint32_t>(workers[d].active_decodes.size());
        const double step = compute_decode_step_ms(
            cfg.gpu, cfg.model, b + 1,
            workers[d].active_decode_tokens() + req.prompt_tokens);
        if (step < best_d_load) {
          best_d_load = step;
          best_d = &workers[d];
        }
      }

      const double decode_start_ms = prefill_end_ms + exposed_xfer_ms;
      const uint32_t active_b = static_cast<uint32_t>(best_d->active_decodes.size()) + 1;
      const uint64_t batch_toks =
          best_d->active_decode_tokens() + req.prompt_tokens + req.output_tokens / 2;
      tpot_ms = compute_decode_step_ms(cfg.gpu, cfg.model, active_b, batch_toks);
      ttft_ms = (decode_start_ms - now_ms) + tpot_ms;
      const double decode_dur_ms = tpot_ms * static_cast<double>(req.output_tokens);
      finish_ms = decode_start_ms + decode_dur_ms;

      best_d->active_decodes.push_back(
          ActiveDecode{.finish_ms = finish_ms, .total_tokens = req.prompt_tokens + req.output_tokens});
      // Account wall-clock busy time (merging overlapping decode intervals cleanly).
      const double added_busy =
          std::max(0.0, finish_ms - std::max(decode_start_ms, best_d->decode_load_end_ms));
      best_d->busy_decode_total_ms += added_busy;
      best_d->decode_load_end_ms = std::max(best_d->decode_load_end_ms, finish_ms);
    } else {
      // Colocated mode: decode runs on the SAME GPU as incoming prefills!
      // Quantify real prefill-decode interference: concurrent prefills arriving
      // on this GPU steal compute cycles from decode iterations!
      const uint32_t active_b = static_cast<uint32_t>(p_worker.active_decodes.size()) + 1;
      const uint64_t batch_toks =
          p_worker.active_decode_tokens() + req.prompt_tokens + req.output_tokens / 2;
      const double clean_tpot_ms =
          compute_decode_step_ms(cfg.gpu, cfg.model, active_b, batch_toks);

      // Expected prefill duty cycle on this colocated GPU directly inflates ITL/TPOT
      // (plus head-of-line burst stall from incoming full-prompt prefills).
      const double elapsed_ms = std::max(prefill_end_ms, 1.0);
      const double prefill_duty =
          std::min(0.85, p_worker.busy_prefill_total_ms / elapsed_ms);
      // Prefill interference: average ITL stretched by 1/(1 - duty) plus burst
      // chunk stall proportional to active concurrent load.
      const double hol_stall_ms =
          (prefill_duty > 0.05) ? (prefill_exec_ms * prefill_duty * 0.45) : 0.0;
      tpot_ms = clean_tpot_ms / std::max(0.20, 1.0 - prefill_duty) + hol_stall_ms;

      ttft_ms = (prefill_end_ms - now_ms) + tpot_ms;
      const double decode_dur_ms = tpot_ms * static_cast<double>(req.output_tokens);
      finish_ms = prefill_end_ms + decode_dur_ms;

      p_worker.active_decodes.push_back(
          ActiveDecode{.finish_ms = finish_ms, .total_tokens = req.prompt_tokens + req.output_tokens});
      const double added_busy =
          std::max(0.0, finish_ms - std::max(prefill_end_ms, p_worker.decode_load_end_ms));
      p_worker.busy_decode_total_ms += added_busy;
      p_worker.decode_load_end_ms = std::max(p_worker.decode_load_end_ms, finish_ms);
    }

    max_finish_ms = std::max(max_finish_ms, finish_ms);
    ttft_samples.push_back(ttft_ms);
    tpot_samples.push_back(tpot_ms);
    res.completed_requests += 1;
    if (ttft_ms <= cfg.ttft_slo_ms && tpot_ms <= cfg.tpot_slo_ms) {
      res.slo_met_requests += 1;
    }
  }

  const double trace_span_s =
      std::max(1e-3, (trace.back().arrival_ms - trace.front().arrival_ms) * 1e-3);
  res.sim_duration_s = std::max(trace_span_s, max_finish_ms * 1e-3);
  res.achieved_rps = static_cast<double>(res.completed_requests) / trace_span_s;
  res.goodput_rps = static_cast<double>(res.slo_met_requests) / trace_span_s;
  res.slo_attainment_pct =
      100.0 * static_cast<double>(res.slo_met_requests) /
      static_cast<double>(std::max<uint32_t>(1, res.completed_requests));
  res.goodput_per_gpu_dollar = GoodputAutoTuner::compute_goodput_per_gpu_dollar(
      res.goodput_rps, cfg.total_gpus, cfg.gpu.gpu_hourly_cost_usd);

  res.ttft_p50_ms = percentile(ttft_samples, 0.50);
  res.ttft_p99_ms = percentile(ttft_samples, 0.99);
  res.tpot_p50_ms = percentile(tpot_samples, 0.50);
  res.tpot_p99_ms = percentile(tpot_samples, 0.99);

  if (total_prompt_tokens > 0) {
    res.prefix_cache_hit_rate =
        static_cast<double>(total_hit_tokens) / static_cast<double>(total_prompt_tokens);
  }

  const double sim_ms = std::max(max_finish_ms, 1.0);
  double p_util_sum = 0.0;
  double d_util_sum = 0.0;
  for (const auto& w : workers) {
    if (w.role == WorkerRole::kPrefill || w.role == WorkerRole::kColocated) {
      p_util_sum += std::min(1.0, w.busy_prefill_total_ms / sim_ms);
    }
    if (w.role == WorkerRole::kDecode || w.role == WorkerRole::kColocated) {
      d_util_sum += std::min(1.0, w.busy_decode_total_ms / sim_ms);
    }
  }
  res.avg_prefill_util = p_util_sum / static_cast<double>(std::max<uint32_t>(1, num_p));
  res.avg_decode_util = d_util_sum / static_cast<double>(std::max<uint32_t>(1, num_d));
  if (locality_ptr != nullptr) {
    res.hotspot_sheds = locality_ptr->hotspot_sheds();
  }
  return res;
}

}  // namespace kvmesh
