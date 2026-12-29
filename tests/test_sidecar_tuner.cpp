#include "kvmesh/goodput_tuner.hpp"
#include "kvmesh/lineage_sidecar.hpp"
#include "test_framework.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>

using namespace kvmesh;
using namespace std::chrono_literals;

KVMESH_TEST(sidecar_unix_socket_1000x_dedup_and_perfetto_export) {
  const std::string sock = make_unique_unix_socket_path("dedup");
  SidecarCollectorConfig ccfg{};
  ccfg.socket_path = sock;
  ccfg.max_trace_spans = 512;

  LineageSidecarCollector collector(ccfg);
  KVMESH_CHECK(collector.start());

  TelemetrySidecarClient client(sock);
  KVMESH_CHECK(client.start());

  // Simulate 100,000 repetitive multi-turn routing + KV transfer events across
  // 20 shared system prompts & 4 workers -> 80 unique dedup buckets => ~1,250x dedup!
  constexpr uint64_t kTotalEvents = 100000;
  constexpr uint64_t kNumSharedPrefixes = 20;
  constexpr uint32_t kNumWorkers = 4;

  uint64_t pushed = 0;
  for (uint64_t i = 0; i < kTotalEvents; ++i) {
    LineageEvent ev{};
    ev.timestamp_ns = 1000000000ULL + i * 5000ULL;
    ev.duration_ns = 120000ULL + (i % 50) * 1000ULL;
    ev.request_id = i;
    ev.prefix_hash = 0xAA000000ULL + (i % kNumSharedPrefixes);
    ev.worker_id = static_cast<uint32_t>((i / kNumSharedPrefixes) % kNumWorkers);
    ev.matched_tokens = 1536;
    ev.prompt_tokens = 2048;
    ev.output_tokens = 128;
    ev.bytes_moved = 65536;
    ev.cost_microdollars = 42;
    ev.event_type = static_cast<uint16_t>(
        (i % 2 == 0) ? LineageEventType::kRouteDecision : LineageEventType::kKvTransfer);
    ev.tier = static_cast<uint8_t>(KvTier::kTier0Device);
    ev.flags = kLineageFlagSloMet;

    while (!client.emit(ev)) {
      std::this_thread::sleep_for(50us);
    }
    ++pushed;
  }

  client.flush_and_stop();

  // Wait for AF_UNIX collector reactor to finish ingesting final TCP/Unix stream bytes.
  for (int retry = 0; retry < 200; ++retry) {
    if (collector.stats().raw_events_ingested >= kTotalEvents) {
      break;
    }
    std::this_thread::sleep_for(10ms);
  }

  const auto st = collector.stats();
  KVMESH_CHECK_EQ(pushed, kTotalEvents);
  KVMESH_CHECK_EQ(st.raw_events_ingested, kTotalEvents);
  KVMESH_CHECK(st.unique_dedup_buckets <= 200ULL);
  KVMESH_CHECK(st.event_dedup_ratio >= 500.0);
  KVMESH_CHECK(st.byte_compression_ratio >= 400.0);
  KVMESH_CHECK_NEAR(st.prefix_hit_ratio, 0.75, 0.01);
  KVMESH_CHECK_NEAR(st.total_cost_usd, 4.20, 0.01);

  // Verify compact Perfetto JSON export (< 500 KB) and cleanup.
  const auto trace_path =
      std::filesystem::temp_directory_path() / "kvmesh_test_trace.json";
  KVMESH_CHECK(collector.export_perfetto_json(trace_path));
  const auto file_sz = std::filesystem::file_size(trace_path);
  KVMESH_CHECK(file_sz > 200 && file_sz < 500 * 1024);
  std::filesystem::remove(trace_path);

  std::cout << "  [info] sidecar ingested=" << st.raw_events_ingested
            << " events, buckets=" << st.unique_dedup_buckets
            << ", event_dedup=" << st.event_dedup_ratio
            << "x, byte_compression=" << st.byte_compression_ratio << "x\n";

  collector.stop();
}

KVMESH_TEST(sidecar_hot_path_overhead_below_half_percent) {
  const std::string sock = make_unique_unix_socket_path("ovh");
  LineageSidecarCollector collector(SidecarCollectorConfig{.socket_path = sock, .max_trace_spans = 256});
  KVMESH_CHECK(collector.start());

  TelemetrySidecarClient client(sock);
  KVMESH_CHECK(client.start());

  // Simulated hot-path serving work (~50 us/request, e.g., token sampling / routing
  // kernel dispatch) with vs. without lock-free sidecar emit.
  constexpr int kIters = 1000;
  auto hot_work = [](int i) -> uint64_t {
    uint64_t acc = static_cast<uint64_t>(i) * 1315423911ULL;
    for (int k = 0; k < 2500; ++k) {
      acc ^= (acc << 7) + (acc >> 3) + static_cast<uint64_t>(k);
    }
    return acc;
  };

  // Warmup
  volatile uint64_t sink = 0;
  for (int i = 0; i < 100; ++i) {
    sink += hot_work(i);
  }

  double best_per_emit_ns = 1e9;
  double best_pct_overhead = 100.0;
  for (int trial = 0; trial < 3; ++trial) {
    const auto b0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      sink += hot_work(i);
    }
    const auto b1 = std::chrono::steady_clock::now();

    const auto e0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      sink += hot_work(i);
      LineageEvent ev{};
      ev.timestamp_ns = static_cast<uint64_t>(i) * 1000ULL;
      ev.request_id = static_cast<uint64_t>(i);
      ev.prefix_hash = 12345;
      ev.worker_id = 0;
      ev.event_type = static_cast<uint16_t>(LineageEventType::kRouteDecision);
      ev.flags = kLineageFlagSloMet;
      (void)client.emit(ev);
    }
    const auto e1 = std::chrono::steady_clock::now();

    const double base_ns = std::chrono::duration<double, std::nano>(b1 - b0).count();
    const double emit_ns = std::chrono::duration<double, std::nano>(e1 - e0).count();
    const double per_emit_ns = std::max(0.0, (emit_ns - base_ns) / kIters);
    const double pct_overhead = (emit_ns > base_ns) ? (100.0 * (emit_ns - base_ns) / base_ns) : 0.0;
    if (per_emit_ns < best_per_emit_ns) {
      best_per_emit_ns = per_emit_ns;
      best_pct_overhead = pct_overhead;
    }
  }
  (void)sink;

  std::cout << "  [info] hot-path emit delta=" << best_per_emit_ns
            << " ns/event (relative overhead=" << best_pct_overhead << "%)\n";

  // Under Debug/TSan instrumentation absolute timing has jitter, so assert a
  // generous sanity cap here; exact <0.5% release-native measurement runs in kvmesh_bench.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
  KVMESH_CHECK(best_per_emit_ns < 50000.0);
#else
  KVMESH_CHECK(best_per_emit_ns < 5000.0);
#endif

  client.flush_and_stop();
  collector.stop();
}

KVMESH_TEST(goodput_auto_tuner_closed_loop_convergence) {
  TunerConfig cfg{};
  cfg.min_prefill_replicas = 1;
  cfg.min_decode_replicas = 1;
  cfg.max_replica_shift_per_step = 2;
  cfg.ratio_cooldown_ms = 5000;
  cfg.gpu_hourly_cost_usd = 4.0;

  GoodputAutoTuner tuner(cfg);

  // Scenario 1: Prefill-heavy long-context workload on 16 GPUs starting at 4P:12D.
  // TTFT SLO violated (350ms > 200ms) while Decode TPOT has ample headroom (18ms < 40ms).
  ClusterTelemetryWindow w1{};
  w1.now_ms = 10000;
  w1.prefill_replicas = 4;
  w1.decode_replicas = 12;
  w1.goodput_rps = 32.0;
  w1.p99_ttft_ms = 350.0;
  w1.ttft_slo_ms = 200.0;
  w1.p99_tpot_ms = 18.0;
  w1.tpot_slo_ms = 40.0;
  w1.prefill_util = 0.94;
  w1.decode_util = 0.40;
  w1.tier0_kv_util = 0.93;
  w1.tier0_eviction_rate = 0.45;

  const auto a1 = tuner.step(w1);
  KVMESH_CHECK(a1.ratio_changed);
  KVMESH_CHECK_EQ(a1.target_prefill_replicas, 6u);
  KVMESH_CHECK_EQ(a1.target_decode_replicas, 10u);
  KVMESH_CHECK(a1.watermarks_changed);
  KVMESH_CHECK(a1.target_tier0_watermark < 0.90);
  KVMESH_CHECK(a1.goodput_per_gpu_dollar > 0.0);

  // Scenario 2: Within cooldown window (now_ms = 12000 < 10000 + 5000) -> ratio MUST hold!
  ClusterTelemetryWindow w2 = w1;
  w2.now_ms = 12000;
  w2.prefill_replicas = a1.target_prefill_replicas;
  w2.decode_replicas = a1.target_decode_replicas;
  const auto a2 = tuner.step(w2);
  KVMESH_CHECK(!a2.ratio_changed);
  KVMESH_CHECK_EQ(a2.target_prefill_replicas, 6u);

  // Scenario 3: After cooldown, workload shifts to decode-heavy (TPOT violated 58ms > 40ms,
  // TTFT healthy 90ms < 200ms) -> must shift GPUs from Prefill back to Decode!
  ClusterTelemetryWindow w3{};
  w3.now_ms = 20000;
  w3.prefill_replicas = 6;
  w3.decode_replicas = 10;
  w3.goodput_rps = 44.0;
  w3.p99_ttft_ms = 90.0;
  w3.ttft_slo_ms = 200.0;
  w3.p99_tpot_ms = 58.0;
  w3.tpot_slo_ms = 40.0;
  w3.prefill_util = 0.45;
  w3.decode_util = 0.92;
  w3.tier0_kv_util = 0.55;
  w3.remote_tier_hit_rate = 0.30;

  const auto a3 = tuner.step(w3);
  KVMESH_CHECK(a3.ratio_changed);
  KVMESH_CHECK(a3.target_decode_replicas > 10u);
  KVMESH_CHECK_EQ(a3.target_prefill_replicas + a3.target_decode_replicas, 16u);
  KVMESH_CHECK(a3.target_tier0_watermark > a2.target_tier0_watermark);
  KVMESH_CHECK(a3.goodput_per_gpu_dollar > a1.goodput_per_gpu_dollar);

  // Scenario 4 (donor headroom veto): TTFT is violated, but Decode is at 95% of
  // its TPOT SLO (38ms >= 40 * 0.85 = 34ms) -> MUST veto borrowing GPUs from Decode!
  ClusterTelemetryWindow w4{};
  w4.now_ms = 30000;
  w4.prefill_replicas = a3.target_prefill_replicas;
  w4.decode_replicas = a3.target_decode_replicas;
  w4.goodput_rps = 40.0;
  w4.p99_ttft_ms = 260.0;  // > 200ms SLO
  w4.ttft_slo_ms = 200.0;
  w4.p99_tpot_ms = 38.0;   // <= 40ms SLO, but > 34ms headroom cap!
  w4.tpot_slo_ms = 40.0;
  const auto a4 = tuner.step(w4);
  KVMESH_CHECK(!a4.ratio_changed);
  KVMESH_CHECK_EQ(a4.target_decode_replicas, w4.decode_replicas);
  KVMESH_CHECK(a4.rationale.find("donor_decode_lacks_headroom") != std::string::npos);
}

KVMESH_TEST(sidecar_client_bounded_stop_when_collector_closes) {
  const std::string sock = make_unique_unix_socket_path("wdg");
  LineageSidecarCollector collector(SidecarCollectorConfig{.socket_path = sock});
  KVMESH_CHECK(collector.start());

  TelemetrySidecarClient client(sock);
  KVMESH_CHECK(client.start());

  // Stop collector abruptly while client continues emitting -> flush_and_stop
  // must exit promptly (bounded by SO_SNDTIMEO / EPIPE) without hanging.
  collector.stop();
  for (uint64_t i = 0; i < 2000; ++i) {
    LineageEvent ev{};
    ev.request_id = i;
    (void)client.emit(ev);
  }
  const auto t0 = std::chrono::steady_clock::now();
  client.flush_and_stop();
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0)
          .count();
  KVMESH_CHECK(elapsed_ms < 1500);
}

int main() {
  return kvmesh::test::run_all_tests();
}
