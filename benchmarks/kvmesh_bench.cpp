#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "chaos/chaos_harness.hpp"
#include "kvmesh/cluster_sim.hpp"
#include "kvmesh/goodput_tuner.hpp"
#include "kvmesh/kv_transport.hpp"
#include "kvmesh/lineage_sidecar.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/prefix_router.hpp"
#include "kvmesh/tiered_kv_store.hpp"

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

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

uint64_t now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

struct ShmBenchResult {
  double zero_copy_no_crc_gbps = 0.0;
  double zero_copy_crc_gbps = 0.0;
  double zero_copy_p50_us = 0.0;
  double zero_copy_p99_us = 0.0;
  size_t chunk_bytes = 0;
  uint32_t chunks = 0;
};

ShmBenchResult bench_posix_shm(size_t chunk_bytes, uint32_t chunks) {
  ShmBenchResult res{};
  res.chunk_bytes = chunk_bytes;
  res.chunks = chunks;

  auto run_once = [&](bool verify_crc, double& out_p50_us, double& out_p99_us) -> double {
    ShmTransportConfig cfg{};
    cfg.shm_name = make_unique_shm_name(verify_crc ? "bshm1" : "bshm0");
    cfg.slot_count = 16;
    cfg.slot_capacity = static_cast<uint32_t>(chunk_bytes + 4096);
    cfg.verify_crc = verify_crc;

    auto producer = PosixShmTransport::create(cfg);
    auto consumer = PosixShmTransport::attach(cfg.shm_name, verify_crc);

    std::vector<uint8_t> src_pattern(chunk_bytes, 0x5Au);
    std::vector<double> lat_us;
    lat_us.reserve(chunks);

    std::atomic<uint64_t> checksum_sink{0};
    std::thread rx([&]() {
      for (uint32_t i = 0; i < chunks; ++i) {
        PosixShmTransport::ZeroCopyReadSlot rslot;
        if (consumer->acquire_read_slot(rslot, 5000ms) == TransportStatus::kOk) {
          const uint64_t rx_ns = now_ns();
          if (rx_ns >= rslot.meta().emit_timestamp_ns) {
            lat_us.push_back(static_cast<double>(rx_ns - rslot.meta().emit_timestamp_ns) * 1e-3);
          }
          // Touch first and last byte to ensure pages are faulted/read.
          const auto view = rslot.kv_payload();
          if (!view.empty()) {
            checksum_sink.fetch_add(view.front() + view.back(), std::memory_order_relaxed);
          }
          rslot.release();
        }
      }
    });

    // Warm up pages before timed transfer.
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < chunks; ++i) {
      PosixShmTransport::ZeroCopyWriteSlot wslot;
      (void)producer->acquire_write_slot(wslot, 5000ms);
      std::memcpy(wslot.kv_payload_buffer().data(), src_pattern.data(), chunk_bytes);
      KvLayerChunkHeader meta{};
      meta.request_id = 1;
      meta.layer_id = i;
      meta.num_layers = chunks;
      meta.kv_bytes = chunk_bytes;
      meta.emit_timestamp_ns = now_ns();
      (void)wslot.commit(meta);
    }
    rx.join();
    const auto t1 = std::chrono::steady_clock::now();
    (void)checksum_sink.load();

    out_p50_us = percentile(lat_us, 0.50);
    out_p99_us = percentile(lat_us, 0.99);
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double total_bytes = static_cast<double>(chunk_bytes) * static_cast<double>(chunks);
    return (total_bytes / std::max(sec, 1e-9)) / 1e9;
  };

  double unused_p50 = 0.0, unused_p99 = 0.0;
  res.zero_copy_no_crc_gbps = run_once(false, res.zero_copy_p50_us, res.zero_copy_p99_us);
  res.zero_copy_crc_gbps = run_once(true, unused_p50, unused_p99);
  return res;
}

struct TcpBenchResult {
  double loopback_no_crc_gbps = 0.0;
  double loopback_crc_gbps = 0.0;
  size_t chunk_bytes = 0;
  uint32_t total_chunks = 0;
};

TcpBenchResult bench_tcp_kqueue(size_t chunk_bytes, uint32_t num_streams, uint32_t chunks_per_stream) {
  TcpBenchResult res{};
  res.chunk_bytes = chunk_bytes;
  res.total_chunks = num_streams * chunks_per_stream;

  auto run_once = [&](bool verify_crc) -> double {
    TcpTransportConfig scfg{};
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.verify_crc = verify_crc;
    scfg.max_recv_queue = 8192;

    TcpKqueueServer server(scfg);
    (void)server.start();
    const uint16_t port = server.bound_port();

    std::vector<uint8_t> payload(chunk_bytes, 0x3Cu);
    std::atomic<uint32_t> rx_count{0};
    const uint32_t total = num_streams * chunks_per_stream;

    std::thread rx([&]() {
      KvChunkPacket pkt{};
      while (rx_count.load(std::memory_order_relaxed) < total) {
        if (server.recv_chunk(pkt, 5000ms) == TransportStatus::kOk) {
          rx_count.fetch_add(1, std::memory_order_relaxed);
        } else {
          break;
        }
      }
    });

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> clients;
    for (uint32_t s = 0; s < num_streams; ++s) {
      clients.emplace_back([&, s]() {
        auto cli = TcpSocketTransport::connect("127.0.0.1", port, 3000ms, verify_crc);
        if (!cli) {
          return;
        }
        for (uint32_t c = 0; c < chunks_per_stream; ++c) {
          KvLayerChunkHeader meta{};
          meta.request_id = s + 1;
          meta.layer_id = c;
          meta.num_layers = chunks_per_stream;
          meta.kv_bytes = chunk_bytes;
          (void)cli->send_chunk(meta, payload, 5000ms);
        }
      });
    }
    for (auto& t : clients) {
      t.join();
    }
    rx.join();
    const auto t1 = std::chrono::steady_clock::now();
    server.stop();

    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double total_bytes = static_cast<double>(chunk_bytes) * static_cast<double>(rx_count.load());
    return (total_bytes / std::max(sec, 1e-9)) / 1e9;
  };

  res.loopback_no_crc_gbps = run_once(false);
  res.loopback_crc_gbps = run_once(true);
  return res;
}

struct PipelineBenchResult {
  double bulk_wall_ms = 0.0;
  double bulk_exposed_ms = 0.0;
  double bulk_overlap_pct = 0.0;
  double pipelined_wall_ms = 0.0;
  double pipelined_exposed_ms = 0.0;
  double pipelined_overlap_pct = 0.0;
  double ttft_reduction_pct = 0.0;
  uint32_t num_layers = 28;
  uint64_t total_kv_bytes = 0;
};

PipelineBenchResult bench_pipelined_vs_bulk() {
  PipelineBenchResult out{};
  const auto geom = ModelKvGeometry::qwen2_5_1_5b();  // 28 layers, 2 KV heads, 128 head_dim, BF16
  constexpr uint32_t kPromptTokens = 512;             // 512 KiB/layer * 28 = 14 MiB total KV
  out.num_layers = geom.num_layers;
  out.total_kv_bytes = geom.total_kv_bytes(kPromptTokens);

  ShmTransportConfig scfg{};
  scfg.shm_name = make_unique_shm_name("bpipe");
  scfg.slot_count = 32;
  scfg.slot_capacity = static_cast<uint32_t>(geom.bytes_per_layer(kPromptTokens) + 4096);
  scfg.verify_crc = false;  // Measure raw transfer pipelining overlap
  auto shm = PosixShmTransport::create(scfg);

  // Calibrated 0.45 GB/s link -> 512 KiB layer takes ~1.16 ms; prefill compute
  // takes ~1.6 ms/layer -> realistic compute > xfer regime across all 28 layers!
  ThrottledTransport link(*shm, 0.45);
  BackpressureConfig bp{};
  bp.initial_link_gbps = 0.45;
  bp.high_watermark_chunks = 64;
  PipelinedTransferEngine engine(link, bp);

  DecodeTransferReceiver rx(*shm);
  ReceivedRequestKv rx1{}, rx2{};
  std::thread consumer([&]() {
    (void)rx.receive_request(1, geom.num_layers, rx1, 5000ms);
    (void)rx.receive_request(2, geom.num_layers, rx2, 5000ms);
  });

  auto compute_fn = [](uint32_t layer_id, std::span<uint8_t> dst) {
    if (!dst.empty()) {
      dst[0] = static_cast<uint8_t>(layer_id);
      dst.back() = static_cast<uint8_t>(layer_id ^ 0xFFu);
    }
    std::this_thread::sleep_for(1600us);
  };

  TransferRequestSpec bulk_spec{};
  bulk_spec.request_id = 1;
  bulk_spec.geometry = geom;
  bulk_spec.prompt_tokens = kPromptTokens;
  bulk_spec.ttft_budget_ms = 500.0;
  bulk_spec.estimated_prefill_ms = 45.0;
  bulk_spec.mode = TransferMode::kBulkPostPrefill;

  TransferRequestSpec pipe_spec = bulk_spec;
  pipe_spec.request_id = 2;
  pipe_spec.mode = TransferMode::kLayerWisePipelined;

  const auto bulk = engine.execute(bulk_spec, compute_fn);
  const auto pipe = engine.execute(pipe_spec, compute_fn);
  consumer.join();
  engine.shutdown();

  out.bulk_wall_ms = bulk.total_wall_ms;
  out.bulk_exposed_ms = bulk.exposed_transfer_ms;
  out.bulk_overlap_pct = bulk.overlap_efficiency_pct;
  out.pipelined_wall_ms = pipe.total_wall_ms;
  out.pipelined_exposed_ms = pipe.exposed_transfer_ms;
  out.pipelined_overlap_pct = pipe.overlap_efficiency_pct;
  out.ttft_reduction_pct =
      100.0 * (bulk.total_wall_ms - pipe.total_wall_ms) / std::max(bulk.total_wall_ms, 1e-6);
  return out;
}

struct TierBenchResult {
  size_t block_bytes = 0;
  double tier0_p50_us = 0.0;
  double tier0_p99_us = 0.0;
  double tier1_p50_us = 0.0;
  double tier1_p99_us = 0.0;
  double tier2_cold_nvme_p50_us = 0.0;
  double tier2_cold_nvme_p99_us = 0.0;
  double prefetched_tier0_p50_us = 0.0;
  double nvme_read_mbps = 0.0;
  double prefetch_speedup_x = 0.0;
  double qwen15b_crossover_l_star = 0.0;
  double llama70b_crossover_l_star = 0.0;
};

TierBenchResult bench_tiered_kv_store() {
  TierBenchResult out{};
  out.block_bytes = 256 * 1024;  // 256 KiB KV page

  TieredKvConfig cfg{};
  cfg.kv_block_bytes = out.block_bytes;
  cfg.tier0_capacity_bytes = 32 * out.block_bytes;   // 8 MiB
  cfg.tier1_capacity_bytes = 16 * out.block_bytes;   // 4 MiB
  cfg.tier2_capacity_bytes = 256 * out.block_bytes;  // 64 MiB
  cfg.tier0_high_watermark = 1.0;
  cfg.tier1_high_watermark = 1.0;
  cfg.bypass_os_page_cache = true;
  cfg.verify_crc_on_nvme_read = true;
  cfg.remove_nvme_dir_on_destroy = true;

  TieredKvStore store(cfg);
  std::vector<uint8_t> blk(out.block_bytes, 0xA5);

  // Insert 128 blocks (32 MiB): keys 0..79 spill to Tier 2 NVMe, 80..95 in Tier 1, 96..127 in Tier 0.
  for (uint64_t k = 0; k < 128; ++k) {
    blk[0] = static_cast<uint8_t>(k & 0xFFu);
    (void)store.put(k, blk);
  }

  // Measure Tier 0 hits (keys 96..127).
  std::vector<double> t0_us;
  for (uint64_t k = 96; k < 128; ++k) {
    t0_us.push_back(store.get(k, /*promote=*/false).latency_us);
  }

  // Measure Tier 1 Host RAM hits (keys 80..95).
  std::vector<double> t1_us;
  for (uint64_t k = 80; k < 96; ++k) {
    t1_us.push_back(store.get(k, /*promote=*/false).latency_us);
  }

  // Measure cold Tier 2 NVMe F_NOCACHE reads (keys 0..31).
  std::vector<double> t2_us;
  const auto nvme_start = std::chrono::steady_clock::now();
  for (uint64_t k = 0; k < 32; ++k) {
    t2_us.push_back(store.get(k, /*promote=*/false).latency_us);
  }
  const auto nvme_end = std::chrono::steady_clock::now();
  const double nvme_sec = std::chrono::duration<double>(nvme_end - nvme_start).count();
  out.nvme_read_mbps =
      (static_cast<double>(32ULL * out.block_bytes) / std::max(nvme_sec, 1e-9)) / 1e6;

  // Trigger async lookahead prefetch on Tier 2 keys 32..63 -> wait -> measure Tier 0 hit latency!
  std::vector<uint64_t> pkeys;
  for (uint64_t k = 32; k < 64; ++k) {
    pkeys.push_back(k);
  }
  store.prefetch_batch_async(pkeys);
  (void)store.wait_all_prefetches(10000ms);

  std::vector<double> pf_us;
  for (uint64_t k = 32; k < 64; ++k) {
    pf_us.push_back(store.get(k, /*promote=*/false).latency_us);
  }

  out.tier0_p50_us = percentile(t0_us, 0.50);
  out.tier0_p99_us = percentile(t0_us, 0.99);
  out.tier1_p50_us = percentile(t1_us, 0.50);
  out.tier1_p99_us = percentile(t1_us, 0.99);
  out.tier2_cold_nvme_p50_us = percentile(t2_us, 0.50);
  out.tier2_cold_nvme_p99_us = percentile(t2_us, 0.99);
  out.prefetched_tier0_p50_us = percentile(pf_us, 0.50);
  out.prefetch_speedup_x =
      out.tier2_cold_nvme_p50_us / std::max(out.prefetched_tier0_p50_us, 0.01);

  // Calibrate analytical crossover prompt length L* using the measured NVMe bandwidth!
  PrefetchRecomputeParams q_params{};
  q_params.geometry = ModelKvGeometry::qwen2_5_1_5b();
  q_params.d_model = 1536;
  q_params.active_params = 1.54e9;
  q_params.sustained_gpu_flops = 300e12;
  q_params.tier_bandwidth_bps = std::max(out.nvme_read_mbps * 1e6, 500e6);
  q_params.io_fixed_overhead_s = out.tier2_cold_nvme_p50_us * 1e-6;
  out.qwen15b_crossover_l_star = PrefetchVsRecomputeModel(q_params).crossover_prompt_length();

  PrefetchRecomputeParams l_params = q_params;
  l_params.geometry = ModelKvGeometry::llama3_70b();
  l_params.d_model = 8192;
  l_params.active_params = 70e9;
  out.llama70b_crossover_l_star = PrefetchVsRecomputeModel(l_params).crossover_prompt_length();
  return out;
}

struct SidecarBenchResult {
  uint64_t events_ingested = 0;
  double throughput_events_per_sec = 0.0;
  double event_dedup_ratio = 0.0;
  double byte_compression_ratio = 0.0;
  double hot_path_emit_ns = 0.0;
  double hot_path_overhead_pct = 0.0;
  size_t trace_file_bytes = 0;
};

SidecarBenchResult bench_sidecar(const std::filesystem::path& trace_out) {
  SidecarBenchResult out{};
  const std::string sock = make_unique_unix_socket_path("bench");
  LineageSidecarCollector collector(
      SidecarCollectorConfig{.socket_path = sock, .max_trace_spans = 1024});
  (void)collector.start();

  TelemetrySidecarClient client(sock);
  (void)client.start();

  // 1. Measure sustained throughput + ~1,250x deduplication across 250,000 events.
  constexpr uint64_t kEvents = 250000;
  const uint64_t t_base = now_ns();
  const auto t0 = std::chrono::steady_clock::now();
  for (uint64_t i = 0; i < kEvents; ++i) {
    LineageEvent ev{};
    ev.timestamp_ns = t_base + i * 2000ULL;
    ev.duration_ns = 85000ULL + (i % 100) * 500ULL;
    ev.request_id = i + 1;
    ev.prefix_hash = 0xCAFE0000ULL + (i % 25);  // 25 hot system prompts
    ev.worker_id = static_cast<uint32_t>((i / 25) % 4);
    ev.matched_tokens = 1536;
    ev.prompt_tokens = 2048;
    ev.output_tokens = 128;
    ev.bytes_moved = 262144;
    ev.cost_microdollars = 35;
    ev.event_type = static_cast<uint16_t>(
        (i % 2 == 0) ? LineageEventType::kRouteDecision : LineageEventType::kKvTransfer);
    ev.tier = static_cast<uint8_t>(KvTier::kTier0Device);
    ev.flags = kLineageFlagSloMet;

    while (!client.emit(ev)) {
      std::this_thread::yield();
    }
  }
  client.flush_and_stop();
  for (int retry = 0; retry < 500; ++retry) {
    if (collector.stats().raw_events_ingested >= kEvents) {
      break;
    }
    std::this_thread::sleep_for(2ms);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const auto st = collector.stats();

  out.events_ingested = st.raw_events_ingested;
  out.throughput_events_per_sec = static_cast<double>(st.raw_events_ingested) / std::max(sec, 1e-6);
  out.event_dedup_ratio = st.event_dedup_ratio;
  out.byte_compression_ratio = st.byte_compression_ratio;

  (void)collector.export_perfetto_json(trace_out);
  if (std::filesystem::exists(trace_out)) {
    out.trace_file_bytes = static_cast<size_t>(std::filesystem::file_size(trace_out));
  }

  // 2. Measure isolated hot-path SPSC push latency & relative overhead on the
  // REAL kvmesh PrefixLocalityRouter + DistributedRadixDirectory routing hot path!
  TelemetrySidecarClient hot_client(sock);
  (void)hot_client.start();

  DistributedRadixDirectory bench_dir(
      RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 60000});
  PrefixLocalityRouter bench_router(bench_dir);
  std::vector<WorkerLoadState> bench_workers(32);
  for (uint32_t w = 0; w < 32; ++w) {
    bench_workers[w].worker_id = w;
    bench_workers[w].role = WorkerRole::kPrefill;
    bench_workers[w].healthy = true;
    bench_workers[w].estimated_queue_wait_ms = 2.0 + static_cast<double>(w % 5);
    bench_workers[w].kv_cache_utilization = 0.30 + 0.01 * static_cast<double>(w);
    bench_workers[w].prefill_tokens_per_ms = 40.0;
  }
  std::vector<std::vector<uint64_t>> bench_prefixes(16);
  for (uint32_t p = 0; p < 16; ++p) {
    std::vector<uint32_t> toks(2048);
    for (uint32_t j = 0; j < 2048; ++j) {
      toks[j] = (p + 1u) * 100000u + j;
    }
    bench_prefixes[p] = compute_prefix_block_hashes(toks, 16);
    bench_dir.insert_prefix(p * 2u, bench_prefixes[p], 1000);
  }

  constexpr int kHotIters = 10000;
  auto do_route = [&](int i) -> RoutingDecision {
    RoutingRequest req{};
    req.request_id = static_cast<uint64_t>(i);
    req.prefix_block_hashes = bench_prefixes[static_cast<size_t>(i & 15)];
    req.prompt_tokens = 2048;
    req.now_ms = 1100;
    req.target_role = WorkerRole::kPrefill;
    return bench_router.route(req, bench_workers);
  };

  // Warm up router caches and sidecar shipper thread.
  uint64_t route_sink = 0;
  for (int i = 0; i < 500; ++i) {
    auto d = do_route(i);
    route_sink += d.selected_worker_id;
    LineageEvent warm{};
    warm.request_id = static_cast<uint64_t>(i);
    warm.worker_id = d.selected_worker_id;
    (void)hot_client.emit(warm);
  }
  std::this_thread::sleep_for(5ms);

  std::vector<double> base_trials;
  std::vector<double> emit_trials;
  for (int trial = 0; trial < 5; ++trial) {
    const auto b0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kHotIters; ++i) {
      auto d = do_route(i);
      route_sink += d.selected_worker_id + d.matched_prefix_tokens;
    }
    const auto b1 = std::chrono::steady_clock::now();
    base_trials.push_back(std::chrono::duration<double, std::nano>(b1 - b0).count());

    const auto e0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kHotIters; ++i) {
      auto d = do_route(i);
      route_sink += d.selected_worker_id + d.matched_prefix_tokens;
      LineageEvent ev{};
      ev.timestamp_ns = static_cast<uint64_t>(i);
      ev.request_id = static_cast<uint64_t>(i);
      ev.prefix_hash = bench_prefixes[static_cast<size_t>(i & 15)].front();
      ev.worker_id = d.selected_worker_id;
      ev.matched_tokens = d.matched_prefix_tokens;
      ev.prompt_tokens = 2048;
      ev.event_type = static_cast<uint16_t>(LineageEventType::kRouteDecision);
      ev.flags = kLineageFlagSloMet;
      (void)hot_client.emit(ev);
    }
    const auto e1 = std::chrono::steady_clock::now();
    emit_trials.push_back(std::chrono::duration<double, std::nano>(e1 - e0).count());
  }
  volatile uint64_t prevent_opt = route_sink;
  (void)prevent_opt;

  // Also measure pure standalone SPSC try_push + pop_batch latency across 200k ops.
  LockFreeSpscRing<LineageEvent, 65536> pure_ring;
  LineageEvent sample_ev{};
  sample_ev.request_id = 1;
  std::vector<LineageEvent> drain_buf(1024);
  const auto p0 = std::chrono::steady_clock::now();
  constexpr int kPureBatches = 400;
  constexpr int kBatchSz = 512;
  for (int b = 0; b < kPureBatches; ++b) {
    for (int i = 0; i < kBatchSz; ++i) {
      (void)pure_ring.try_push(sample_ev);
    }
    (void)pure_ring.pop_batch(drain_buf.data(), kBatchSz);
  }
  const auto p1 = std::chrono::steady_clock::now();
  const double pure_push_pop_ns =
      std::chrono::duration<double, std::nano>(p1 - p0).count() /
      static_cast<double>(kPureBatches * kBatchSz);

  const double med_base_ns = percentile(base_trials, 0.50);
  const double med_emit_ns = percentile(emit_trials, 0.50);
  out.hot_path_emit_ns = pure_push_pop_ns;
  out.hot_path_overhead_pct =
      (med_emit_ns > med_base_ns) ? (100.0 * (med_emit_ns - med_base_ns) / med_base_ns) : 0.0;

  hot_client.flush_and_stop();
  collector.stop();
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path out_dir = "benchmarks/results";
  if (argc >= 2) {
    out_dir = argv[1];
  }
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);

  const auto trace_path = out_dir / "kvmesh_trace.json";
  const auto summary_path = out_dir / "summary.json";

  std::cout << "=== kvmesh Release-Native Benchmark Suite (Apple Silicon M5 Pro) ===\n";

  std::cout << "[1/6] Benchmarking POSIX SHM zero-copy transport (2 MiB KV layers)...\n";
  const auto shm_res = bench_posix_shm(2u * 1024u * 1024u, 256);

  std::cout << "[2/6] Benchmarking TCP kqueue multi-stream transport (512 KiB chunks)...\n";
  const auto tcp_res = bench_tcp_kqueue(512u * 1024u, 4, 128);

  std::cout << "[3/6] Benchmarking Layer-Wise Pipelined vs. Bulk P->D transfer (Qwen2.5-1.5B, 28 layers)...\n";
  const auto pipe_res = bench_pipelined_vs_bulk();

  std::cout << "[4/6] Benchmarking 3-Tier KV Store (Device -> Host RAM -> F_NOCACHE NVMe + Prefetch)...\n";
  const auto tier_res = bench_tiered_kv_store();

  std::cout << "[5/6] Benchmarking Out-of-Process Unix-Socket Lineage Sidecar (250K events)...\n";
  const auto sc_res = bench_sidecar(trace_path);

  std::cout << "[6/6] Running Chaos Fault-Injection & 256-GPU Fleet Discrete-Event Simulation...\n";
  const auto chaos_kill = run_worker_kill_migration_chaos(24, 32);
  const auto chaos_strag = run_straggler_injection_chaos(160, 3.0);
  const auto chaos_throt = run_interconnect_throttle_chaos(4, 6);

  // 256-GPU skewed multi-turn agentic fleet sweep under high enterprise load
  // (3,200 RPS, 2048-token shared system prompts + multi-turn history, strict
  // interactive SLOs: TTFT <= 180 ms, TPOT <= 14 ms) so both prefill-starved
  // and decode-starved regimes appear clearly across the P:D ratio sweep.
  WorkloadTraceConfig wcfg{};
  wcfg.num_requests = 6000;
  wcfg.arrival_rps = 3200.0;
  wcfg.num_shared_system_prompts = 32;
  wcfg.zipf_skew = 1.15;
  wcfg.system_prompt_tokens = 2048;
  wcfg.user_turn_tokens_min = 128;
  wcfg.user_turn_tokens_max = 512;
  wcfg.max_turns_per_session = 5;
  wcfg.output_tokens_min = 160;
  wcfg.output_tokens_max = 384;
  wcfg.seed = 20260427ULL;
  const auto fleet_trace = generate_agentic_trace(wcfg);

  ClusterSimConfig base256{};
  base256.total_gpus = 256;
  base256.ttft_slo_ms = 180.0;
  base256.tpot_slo_ms = 14.0;

  // Baseline 1: 256-GPU Colocated (Round-Robin)
  ClusterSimConfig cfg_coloc_rr = base256;
  cfg_coloc_rr.mode = ClusterMode::kColocated;
  cfg_coloc_rr.routing = RoutingPolicy::kRoundRobin;
  const auto sim_coloc_rr = run_cluster_simulation(cfg_coloc_rr, fleet_trace);

  // Baseline 2: 256-GPU Colocated (Prefix-Locality)
  ClusterSimConfig cfg_coloc_loc = base256;
  cfg_coloc_loc.mode = ClusterMode::kColocated;
  cfg_coloc_loc.routing = RoutingPolicy::kPrefixLocality;
  const auto sim_coloc_loc = run_cluster_simulation(cfg_coloc_loc, fleet_trace);

  // Routing comparison on 256-GPU Disaggregated (96P:160D)
  ClusterSimConfig cfg_disagg_rr = base256;
  cfg_disagg_rr.mode = ClusterMode::kDisaggregated;
  cfg_disagg_rr.prefill_gpus = 96;
  cfg_disagg_rr.decode_gpus = 160;
  cfg_disagg_rr.routing = RoutingPolicy::kRoundRobin;
  const auto sim_disagg_rr = run_cluster_simulation(cfg_disagg_rr, fleet_trace);

  ClusterSimConfig cfg_disagg_p2c = cfg_disagg_rr;
  cfg_disagg_p2c.routing = RoutingPolicy::kPowerOfTwoChoices;
  const auto sim_disagg_p2c = run_cluster_simulation(cfg_disagg_p2c, fleet_trace);

  ClusterSimConfig cfg_disagg_loc = cfg_disagg_rr;
  cfg_disagg_loc.routing = RoutingPolicy::kPrefixLocality;
  const auto sim_disagg_loc = run_cluster_simulation(cfg_disagg_loc, fleet_trace);

  // P:D Ratio Sweep on 256 GPUs with Prefix-Locality Routing
  const std::vector<uint32_t> p_counts = {32, 64, 96, 128, 160, 192, 224};
  std::vector<ClusterSimResult> pd_sweep;
  for (uint32_t p : p_counts) {
    ClusterSimConfig sc = base256;
    sc.mode = ClusterMode::kDisaggregated;
    sc.prefill_gpus = p;
    sc.decode_gpus = 256 - p;
    sc.routing = RoutingPolicy::kPrefixLocality;
    pd_sweep.push_back(run_cluster_simulation(sc, fleet_trace));
  }

  // Write structured JSON report to benchmarks/results/summary.json.
  std::ofstream jf(summary_path);
  jf << std::fixed << std::setprecision(3);
  jf << "{\n";
  jf << "  \"hardware\": \"Apple M5 Pro (18 cores, 48 GB unified memory, macOS arm64)\",\n";
  jf << "  \"transport\": {\n";
  jf << "    \"posix_shm_chunk_bytes\": " << shm_res.chunk_bytes << ",\n";
  jf << "    \"posix_shm_zero_copy_no_crc_gbps\": " << shm_res.zero_copy_no_crc_gbps << ",\n";
  jf << "    \"posix_shm_zero_copy_crc_gbps\": " << shm_res.zero_copy_crc_gbps << ",\n";
  jf << "    \"posix_shm_p50_us\": " << shm_res.zero_copy_p50_us << ",\n";
  jf << "    \"posix_shm_p99_us\": " << shm_res.zero_copy_p99_us << ",\n";
  jf << "    \"tcp_kqueue_chunk_bytes\": " << tcp_res.chunk_bytes << ",\n";
  jf << "    \"tcp_kqueue_4stream_no_crc_gbps\": " << tcp_res.loopback_no_crc_gbps << ",\n";
  jf << "    \"tcp_kqueue_4stream_crc_gbps\": " << tcp_res.loopback_crc_gbps << "\n";
  jf << "  },\n";
  jf << "  \"pipelined_transfer\": {\n";
  jf << "    \"model\": \"Qwen2.5-1.5B (28 layers, L=512, 14 MiB total KV)\",\n";
  jf << "    \"bulk_wall_ms\": " << pipe_res.bulk_wall_ms << ",\n";
  jf << "    \"bulk_exposed_transfer_ms\": " << pipe_res.bulk_exposed_ms << ",\n";
  jf << "    \"bulk_overlap_pct\": " << pipe_res.bulk_overlap_pct << ",\n";
  jf << "    \"pipelined_wall_ms\": " << pipe_res.pipelined_wall_ms << ",\n";
  jf << "    \"pipelined_exposed_transfer_ms\": " << pipe_res.pipelined_exposed_ms << ",\n";
  jf << "    \"pipelined_overlap_pct\": " << pipe_res.pipelined_overlap_pct << ",\n";
  jf << "    \"ttft_reduction_pct\": " << pipe_res.ttft_reduction_pct << "\n";
  jf << "  },\n";
  jf << "  \"tiered_kv_store\": {\n";
  jf << "    \"block_bytes\": " << tier_res.block_bytes << ",\n";
  jf << "    \"tier0_device_p50_us\": " << tier_res.tier0_p50_us << ",\n";
  jf << "    \"tier0_device_p99_us\": " << tier_res.tier0_p99_us << ",\n";
  jf << "    \"tier1_host_ram_p50_us\": " << tier_res.tier1_p50_us << ",\n";
  jf << "    \"tier1_host_ram_p99_us\": " << tier_res.tier1_p99_us << ",\n";
  jf << "    \"tier2_nvme_nocache_p50_us\": " << tier_res.tier2_cold_nvme_p50_us << ",\n";
  jf << "    \"tier2_nvme_nocache_p99_us\": " << tier_res.tier2_cold_nvme_p99_us << ",\n";
  jf << "    \"prefetched_tier0_p50_us\": " << tier_res.prefetched_tier0_p50_us << ",\n";
  jf << "    \"nvme_read_mbps\": " << tier_res.nvme_read_mbps << ",\n";
  jf << "    \"prefetch_speedup_x\": " << tier_res.prefetch_speedup_x << ",\n";
  jf << "    \"qwen15b_crossover_l_star_tokens\": " << tier_res.qwen15b_crossover_l_star << ",\n";
  jf << "    \"llama70b_crossover_l_star_tokens\": " << tier_res.llama70b_crossover_l_star << "\n";
  jf << "  },\n";
  jf << "  \"lineage_sidecar\": {\n";
  jf << "    \"events_ingested\": " << sc_res.events_ingested << ",\n";
  jf << "    \"throughput_events_per_sec\": " << sc_res.throughput_events_per_sec << ",\n";
  jf << "    \"event_dedup_ratio\": " << sc_res.event_dedup_ratio << ",\n";
  jf << "    \"byte_compression_ratio\": " << sc_res.byte_compression_ratio << ",\n";
  jf << "    \"spsc_push_pop_ns\": " << sc_res.hot_path_emit_ns << ",\n";
  jf << "    \"hot_path_overhead_pct\": " << sc_res.hot_path_overhead_pct << ",\n";
  jf << "    \"perfetto_trace_bytes\": " << sc_res.trace_file_bytes << "\n";
  jf << "  },\n";
  jf << "  \"chaos\": {\n";
  jf << "    \"worker_kill_completed\": " << chaos_kill.completed_requests << ",\n";
  jf << "    \"worker_kill_lost_responses\": " << chaos_kill.lost_responses << ",\n";
  jf << "    \"worker_kill_migrated\": " << chaos_kill.migrated_requests << ",\n";
  jf << "    \"worker_kill_avg_migration_ms\": " << chaos_kill.avg_migration_ms << ",\n";
  jf << "    \"worker_kill_max_migration_ms\": " << chaos_kill.max_migration_ms << ",\n";
  jf << "    \"straggler_rr_p99_ms\": " << chaos_strag.rr_p99_ms << ",\n";
  jf << "    \"straggler_locality_p99_ms\": " << chaos_strag.locality_p99_ms << ",\n";
  jf << "    \"straggler_rr_hits\": " << chaos_strag.rr_requests_to_straggler << ",\n";
  jf << "    \"straggler_locality_hits\": " << chaos_strag.locality_requests_to_straggler << ",\n";
  jf << "    \"straggler_hotspot_sheds\": " << chaos_strag.locality_hotspot_sheds << ",\n";
  jf << "    \"throttle_healthy_avg_ms\": " << chaos_throt.healthy_avg_ttft_ms << ",\n";
  jf << "    \"throttle_fallback_avg_ms\": " << chaos_throt.throttled_fallback_avg_ttft_ms << ",\n";
  jf << "    \"throttle_without_fallback_est_ms\": " << chaos_throt.throttled_without_fallback_est_ms << "\n";
  jf << "  },\n";

  auto write_sim = [&](const std::string& label, const ClusterSimResult& r, bool trailing_comma) {
    jf << "    \"" << label << "\": {"
       << "\"prefill_gpus\": " << r.prefill_gpus << ", "
       << "\"decode_gpus\": " << r.decode_gpus << ", "
       << "\"goodput_rps\": " << r.goodput_rps << ", "
       << "\"slo_attainment_pct\": " << r.slo_attainment_pct << ", "
       << "\"goodput_per_gpu_dollar\": " << r.goodput_per_gpu_dollar << ", "
       << "\"ttft_p50_ms\": " << r.ttft_p50_ms << ", "
       << "\"ttft_p99_ms\": " << r.ttft_p99_ms << ", "
       << "\"tpot_p50_ms\": " << r.tpot_p50_ms << ", "
       << "\"tpot_p99_ms\": " << r.tpot_p99_ms << ", "
       << "\"prefix_hit_pct\": " << (r.prefix_cache_hit_rate * 100.0) << ", "
       << "\"hotspot_sheds\": " << r.hotspot_sheds
       << "}" << (trailing_comma ? "," : "") << "\n";
  };

  jf << "  \"fleet_sim_256gpu\": {\n";
  write_sim("colocated_round_robin", sim_coloc_rr, true);
  write_sim("colocated_prefix_locality", sim_coloc_loc, true);
  write_sim("disagg_96p_160d_round_robin", sim_disagg_rr, true);
  write_sim("disagg_96p_160d_p2c", sim_disagg_p2c, true);
  write_sim("disagg_96p_160d_prefix_locality", sim_disagg_loc, true);
  jf << "    \"pd_ratio_sweep\": [\n";
  for (size_t i = 0; i < pd_sweep.size(); ++i) {
    const auto& r = pd_sweep[i];
    jf << "      {\"prefill_gpus\": " << r.prefill_gpus
       << ", \"decode_gpus\": " << r.decode_gpus
       << ", \"goodput_rps\": " << r.goodput_rps
       << ", \"slo_attainment_pct\": " << r.slo_attainment_pct
       << ", \"goodput_per_gpu_dollar\": " << r.goodput_per_gpu_dollar
       << ", \"ttft_p99_ms\": " << r.ttft_p99_ms
       << ", \"tpot_p99_ms\": " << r.tpot_p99_ms
       << ", \"prefix_hit_pct\": " << (r.prefix_cache_hit_rate * 100.0) << "}"
       << (i + 1 < pd_sweep.size() ? "," : "") << "\n";
  }
  jf << "    ]\n";
  jf << "  }\n";
  jf << "}\n";
  jf.close();

  std::cout << "\nSaved summary to " << summary_path << " and Perfetto trace ("
            << sc_res.trace_file_bytes << " bytes) to " << trace_path << "\n";
  return 0;
}
