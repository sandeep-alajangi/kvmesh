#include "chaos/chaos_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>
#include <vector>

#include "kvmesh/kv_transport.hpp"
#include "kvmesh/lineage_sidecar.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/prefix_router.hpp"
#include "kvmesh/tiered_kv_store.hpp"

namespace kvmesh {

namespace {

double percentile_vec(std::vector<double> v, double p) {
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

std::vector<uint8_t> make_kv_snapshot(uint64_t req_id, uint32_t step, size_t bytes) {
  std::vector<uint8_t> out(bytes);
  uint64_t x = (req_id << 20) ^ static_cast<uint64_t>(step) ^ 0x9E3779B97F4A7C15ULL;
  for (size_t i = 0; i < bytes; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    out[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56);
  }
  return out;
}

}  // namespace

WorkerKillMigrationReport run_worker_kill_migration_chaos(uint32_t num_streams,
                                                          uint32_t tokens_per_stream) {
  WorkerKillMigrationReport rep{};
  rep.total_requests = num_streams;
  rep.expected_tokens = static_cast<uint64_t>(num_streams) * tokens_per_stream;

  // Shared TieredKvStore serves as durable Host-RAM + NVMe checkpoint tier across
  // workers so a surviving decode worker can hydrate an evicted/killed worker's
  // KV state mid-stream with zero dropped responses.
  constexpr size_t kKvBlockBytes = 32 * 1024;
  TieredKvConfig tcfg{};
  tcfg.kv_block_bytes = kKvBlockBytes;
  tcfg.tier0_capacity_bytes = 8 * kKvBlockBytes;
  tcfg.tier1_capacity_bytes = 32 * kKvBlockBytes;
  tcfg.tier2_capacity_bytes = 128 * kKvBlockBytes;
  tcfg.bypass_os_page_cache = false;
  tcfg.remove_nvme_dir_on_destroy = true;
  TieredKvStore checkpoint_store(tcfg);

  DistributedRadixDirectory dir(RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 60000});

  // Two decode workers (worker 0 gets killed mid-stream; worker 1 takes over).
  std::atomic<bool> worker0_alive{true};
  std::atomic<uint32_t> streams_checkpointed{0};
  std::atomic<uint32_t> migrated{0};
  std::atomic<uint32_t> completed{0};
  std::atomic<uint64_t> total_tokens{0};
  std::atomic<bool> kv_all_exact{true};

  std::mutex mig_mu;
  std::vector<double> mig_latencies_ms;

  // Launch concurrent streaming decode sessions assigned to worker 0.
  const uint32_t kill_step = std::max<uint32_t>(1, tokens_per_stream / 2);
  std::vector<std::thread> streams;
  streams.reserve(num_streams);

  for (uint32_t s = 0; s < num_streams; ++s) {
    streams.emplace_back([&, s]() {
      const uint64_t req_id = s + 1;
      const uint64_t kv_key = 0xC0000000ULL + req_id;
      std::vector<uint64_t> prefix_blocks = {kv_key, kv_key + 1};
      dir.insert_prefix(/*worker_id=*/0, prefix_blocks, 100);

      uint32_t emitted = 0;
      uint32_t active_worker = 0;
      std::vector<uint8_t> last_checkpoint;

      while (emitted < tokens_per_stream) {
        // Check worker health before each decode step once initial checkpoint exists.
        if (emitted > 0 && active_worker == 0 && !worker0_alive.load(std::memory_order_acquire)) {
          // Fault detected -> migrate in-flight stream to surviving worker 1!
          const auto m0 = std::chrono::steady_clock::now();
          dir.evict_worker(0);

          // Hydrate KV checkpoint from shared TieredKvStore onto worker 1.
          const auto fetched = checkpoint_store.get(kv_key, /*promote_to_tier0=*/true);
          if (!fetched.found || fetched.data != last_checkpoint) {
            kv_all_exact.store(false, std::memory_order_relaxed);
          }
          active_worker = 1;
          dir.insert_prefix(/*worker_id=*/1, prefix_blocks, 200);

          const auto m1 = std::chrono::steady_clock::now();
          const double mig_ms =
              std::chrono::duration<double, std::milli>(m1 - m0).count();
          {
            std::lock_guard<std::mutex> lock(mig_mu);
            mig_latencies_ms.push_back(mig_ms);
          }
          migrated.fetch_add(1, std::memory_order_relaxed);
        }

        // Execute one decode step and periodically checkpoint KV state.
        ++emitted;
        if (emitted == 1 || (emitted % 4 == 0) || emitted == kill_step) {
          last_checkpoint = make_kv_snapshot(req_id, emitted, kKvBlockBytes);
          (void)checkpoint_store.put(kv_key, last_checkpoint);
          if (emitted == 1) {
            streams_checkpointed.fetch_add(1, std::memory_order_release);
          }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(150));
      }

      total_tokens.fetch_add(emitted, std::memory_order_relaxed);
      completed.fetch_add(1, std::memory_order_relaxed);
    });
  }

  // Wait until all streams have emitted & checkpointed at least once, then hard-kill worker 0!
  while (streams_checkpointed.load(std::memory_order_acquire) < num_streams) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  worker0_alive.store(false, std::memory_order_release);

  for (auto& t : streams) {
    t.join();
  }

  rep.completed_requests = completed.load();
  rep.lost_responses = rep.total_requests - rep.completed_requests;
  rep.migrated_requests = migrated.load();
  rep.total_tokens_emitted = total_tokens.load();
  rep.bit_exact_kv_restored = kv_all_exact.load();

  if (!mig_latencies_ms.empty()) {
    double sum = 0.0;
    double mx = 0.0;
    for (double x : mig_latencies_ms) {
      sum += x;
      mx = std::max(mx, x);
    }
    rep.avg_migration_ms = sum / static_cast<double>(mig_latencies_ms.size());
    rep.max_migration_ms = mx;
  }
  return rep;
}

StragglerChaosReport run_straggler_injection_chaos(uint32_t num_requests,
                                                   double slowdown_factor) {
  StragglerChaosReport rep{};
  rep.straggler_slowdown_factor = slowdown_factor;

  constexpr uint32_t kNumWorkers = 4;
  constexpr uint32_t kStragglerId = 0;
  constexpr double kHealthyPrefillMs = 24.0;

  // Build 4 shared prefixes, with prefix 0 initially cached on straggler worker 0.
  std::vector<std::vector<uint64_t>> prefixes(4);
  for (uint32_t p = 0; p < 4; ++p) {
    std::vector<uint32_t> toks(1024);
    for (uint32_t i = 0; i < 1024; ++i) {
      toks[i] = (p + 1u) * 10000u + i;
    }
    prefixes[p] = compute_prefix_block_hashes(toks, 16);
  }

  auto run_policy = [&](bool use_locality,
                        std::vector<double>& out_latencies,
                        uint32_t& out_straggler_hits,
                        uint64_t& out_sheds) {
    DistributedRadixDirectory dir(RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 60000});
    for (uint32_t w = 0; w < kNumWorkers; ++w) {
      dir.insert_prefix(w, prefixes[w], 0);
    }

    RoundRobinRouter rr;
    PrefixLocalityConfig lcfg{};
    lcfg.alpha_ttft_saving = 1.0;
    lcfg.beta_queue_wait = 1.4;
    lcfg.gamma_kv_pressure = 1.5;
    PrefixLocalityRouter loc(dir, lcfg);

    std::vector<double> busy_until(kNumWorkers, 0.0);
    std::vector<WorkerLoadState> states(kNumWorkers);

    double now_ms = 0.0;
    for (uint32_t r = 0; r < num_requests; ++r) {
      now_ms += 4.0;  // 250 RPS steady arrival stream saturating any 3x straggler
      const uint32_t p = (r % 2 == 0) ? 0u : (r % 4u);  // Heavy skew onto prefix 0 (on straggler!)

      for (uint32_t w = 0; w < kNumWorkers; ++w) {
        states[w].worker_id = w;
        states[w].role = WorkerRole::kPrefill;
        states[w].healthy = true;
        states[w].estimated_queue_wait_ms = std::max(0.0, busy_until[w] - now_ms);
        states[w].kv_cache_utilization = std::min(0.95, 0.25 + states[w].estimated_queue_wait_ms / 150.0);
        states[w].prefill_tokens_per_ms = (w == kStragglerId) ? (40.0 / slowdown_factor) : 40.0;
      }

      RoutingRequest req{};
      req.request_id = r + 1;
      req.prefix_block_hashes = prefixes[p];
      req.prompt_tokens = 1280;  // 1024 shared prefix + 256 new user turn tokens
      req.now_ms = static_cast<uint64_t>(now_ms);
      req.target_role = WorkerRole::kPrefill;

      const RoutingDecision d = use_locality ? loc.route(req, states) : rr.route(req, states);
      const uint32_t w = d.selected_worker_id;
      if (w == kStragglerId) {
        ++out_straggler_hits;
      }

      // Compute latency with 3x slowdown on worker 0 and prefix cache saving when cached!
      const auto matches = dir.lookup_matches(prefixes[p], static_cast<uint64_t>(now_ms));
      bool has_prefix = false;
      for (const auto& m : matches) {
        if (m.worker_id == w && m.matched_tokens >= 1024) {
          has_prefix = true;
          break;
        }
      }
      const double base_exec = has_prefix ? (kHealthyPrefillMs * 0.25) : kHealthyPrefillMs;
      const double exec_ms = (w == kStragglerId) ? (base_exec * slowdown_factor) : base_exec;

      const double start_ms = std::max(now_ms, busy_until[w]);
      const double end_ms = start_ms + exec_ms;
      busy_until[w] = end_ms;
      out_latencies.push_back(end_ms - now_ms);

      // Warm prefix on newly chosen worker so future shed requests get prefix hits too!
      dir.insert_prefix(w, prefixes[p], static_cast<uint64_t>(end_ms));
    }
    out_sheds = loc.hotspot_sheds();
  };

  std::vector<double> rr_lats;
  std::vector<double> loc_lats;
  uint64_t unused_sheds = 0;
  run_policy(false, rr_lats, rep.rr_requests_to_straggler, unused_sheds);
  run_policy(true, loc_lats, rep.locality_requests_to_straggler, rep.locality_hotspot_sheds);

  rep.rr_p99_ms = percentile_vec(rr_lats, 0.99);
  rep.locality_p99_ms = percentile_vec(loc_lats, 0.99);
  return rep;
}

InterconnectThrottleReport run_interconnect_throttle_chaos(uint32_t healthy_reqs,
                                                           uint32_t throttled_reqs) {
  InterconnectThrottleReport rep{};
  rep.total_requests = healthy_reqs + throttled_reqs;

  ShmTransportConfig shm_cfg{};
  shm_cfg.shm_name = make_unique_shm_name("chaos");
  shm_cfg.slot_count = 32;
  shm_cfg.slot_capacity = 128 * 1024;
  // Isolate ThrottledTransport link bandwidth from Debug+TSan software CRC32 overhead.
  shm_cfg.verify_crc = false;
  auto shm = PosixShmTransport::create(shm_cfg);

  // Start with healthy link (0.20 GB/s), then throttle 25x down to 0.008 GB/s!
  ThrottledTransport link(*shm, 0.20);
  BackpressureConfig bp{};
  bp.initial_link_gbps = 0.20;
  bp.ewma_alpha = 0.6;
  bp.budget_headroom_ratio = 0.85;
  PipelinedTransferEngine engine(link, bp);

  ModelKvGeometry geom{};
  geom.num_layers = 8;
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = 2;  // 1024 B/tok/layer

  // Consumer thread drains any chunks sent over the link until closed.
  std::atomic<bool> stop_rx{false};
  std::thread rx_thread([&]() {
    KvChunkPacket pkt{};
    while (!stop_rx.load(std::memory_order_acquire)) {
      const auto st = shm->recv_chunk(pkt, std::chrono::milliseconds(20));
      if (st == TransportStatus::kClosed) {
        break;
      }
    }
  });

  auto compute_fn = [](uint32_t layer_id, std::span<uint8_t> dst) {
    if (!dst.empty()) {
      dst[0] = static_cast<uint8_t>(layer_id);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(600));
  };

  // Phase 1: Healthy interconnect -> pipelined disaggregated transfer succeeds.
  double healthy_sum_ms = 0.0;
  for (uint32_t i = 0; i < healthy_reqs; ++i) {
    TransferRequestSpec spec{};
    spec.request_id = i + 1;
    spec.geometry = geom;
    spec.prompt_tokens = 64;  // 512 KiB total -> ~2.5ms over 0.20 GB/s link
    spec.ttft_budget_ms = 65.0;
    spec.estimated_prefill_ms = 5.0;
    spec.mode = TransferMode::kLayerWisePipelined;

    const auto r = engine.execute(spec, compute_fn);
    if (!r.fell_back_to_colocated) {
      ++rep.healthy_pipelined_count;
      healthy_sum_ms += r.total_wall_ms;
    }
  }
  if (rep.healthy_pipelined_count > 0) {
    rep.healthy_avg_ttft_ms = healthy_sum_ms / static_cast<double>(rep.healthy_pipelined_count);
  }

  // Phase 2: Inject severe link degradation (0.006 GB/s = 6 MB/s -> 512 KiB takes ~85 ms!).
  link.set_max_gbps(0.006);
  // Let one probe observe the degraded link bandwidth (with generous budget) so
  // the backpressure EWMA updates from live transport telemetry.
  {
    TransferRequestSpec probe{};
    probe.request_id = 9999;
    probe.geometry = geom;
    probe.prompt_tokens = 16;  // 128 KiB -> ~21ms probe
    probe.ttft_budget_ms = 500.0;
    probe.estimated_prefill_ms = 5.0;
    probe.mode = TransferMode::kLayerWisePipelined;
    (void)engine.execute(probe, compute_fn);
  }

  double fb_sum_ms = 0.0;
  for (uint32_t i = 0; i < throttled_reqs; ++i) {
    TransferRequestSpec spec{};
    spec.request_id = 100 + i;
    spec.geometry = geom;
    spec.prompt_tokens = 64;  // 512 KiB -> would take ~85ms over 6 MB/s > 65ms TTFT budget!
    spec.ttft_budget_ms = 65.0;
    spec.estimated_prefill_ms = 5.0;
    spec.mode = TransferMode::kLayerWisePipelined;

    const auto r = engine.execute(spec, compute_fn);
    if (r.fell_back_to_colocated) {
      ++rep.throttled_fallback_count;
      fb_sum_ms += r.total_wall_ms;
    }
  }
  if (rep.throttled_fallback_count > 0) {
    rep.throttled_fallback_avg_ttft_ms =
        fb_sum_ms / static_cast<double>(rep.throttled_fallback_count);
  }
  // Analytical latency without saturation fallback: 512 KiB / 6 MB/s ~= 87.4 ms + prefill.
  rep.throttled_without_fallback_est_ms = (512.0 * 1024.0) / (0.006 * 1e6) + 5.0;

  engine.shutdown();
  shm->close();
  stop_rx.store(true, std::memory_order_release);
  rx_thread.join();
  return rep;
}

}  // namespace kvmesh
