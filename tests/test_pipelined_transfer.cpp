#include "kvmesh/kv_transport.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

void fill_layer_pattern(uint32_t layer_id, std::span<uint8_t> dst) {
  const uint8_t tag = static_cast<uint8_t>((layer_id * 37u + 13u) & 0xFFu);
  std::memset(dst.data(), tag, dst.size());
  if (dst.size() >= 8) {
    encode_le32(dst.data(), layer_id);
    encode_le32(dst.data() + 4, static_cast<uint32_t>(dst.size()));
  }
}

}  // namespace

KVMESH_TEST(kv_geometry_exact_formulas) {
  const auto qwen = ModelKvGeometry::qwen2_5_1_5b();
  // 2 * 2 * 128 * 2 = 1024 bytes / token / layer.
  KVMESH_CHECK_EQ(qwen.bytes_per_token_per_layer(), 1024ULL);
  // L = 2048 -> 2 MiB / layer, 56 MiB total across 28 layers.
  KVMESH_CHECK_EQ(qwen.bytes_per_layer(2048), 2ULL * 1024ULL * 1024ULL);
  KVMESH_CHECK_EQ(qwen.total_kv_bytes(2048), 56ULL * 1024ULL * 1024ULL);
  KVMESH_CHECK_NEAR(qwen.theoretical_max_overlap_pct(), 100.0 * 27.0 / 28.0, 1e-6);

  const auto llama70 = ModelKvGeometry::llama3_70b();
  // 2 * 8 * 128 * 2 = 4096 bytes / token / layer -> 80 layers * 4096 = 327,680 B/tok.
  KVMESH_CHECK_EQ(llama70.bytes_per_token_per_layer(), 4096ULL);
  KVMESH_CHECK_EQ(llama70.total_kv_bytes(4096), 80ULL * 16ULL * 1024ULL * 1024ULL);
  KVMESH_CHECK_NEAR(llama70.theoretical_max_overlap_pct(), 98.75, 1e-6);
}

KVMESH_TEST(pipelined_overlap_beats_bulk_post_prefill) {
  ShmTransportConfig shm_cfg{};
  shm_cfg.shm_name = make_unique_shm_name("pipe");
  shm_cfg.slot_count = 32;
  shm_cfg.slot_capacity = 128 * 1024;
  shm_cfg.verify_crc = true;

  auto shm = PosixShmTransport::create(shm_cfg);
  KVMESH_CHECK(shm != nullptr);

  // Throttle link to 0.032 GB/s (32 MB/s): each 32 KiB layer takes ~1.0 ms to
  // transmit, while prefill compute takes ~2.5 ms/layer -> even under TSan
  // instrumentation, t_xfer < t_comp so the pipeline hides ~15/16 layers.
  ThrottledTransport link(*shm, 0.032);
  BackpressureConfig bp{};
  bp.initial_link_gbps = 0.032;
  bp.high_watermark_chunks = 64;
  PipelinedTransferEngine engine(link, bp);

  ModelKvGeometry geom{};
  geom.num_layers = 16;
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = 2;  // 1024 bytes/token/layer -> 32 tokens = 32 KiB/layer

  TransferRequestSpec bulk_spec{};
  bulk_spec.request_id = 100;
  bulk_spec.geometry = geom;
  bulk_spec.prompt_tokens = 32;
  bulk_spec.ttft_budget_ms = 500.0;
  bulk_spec.estimated_prefill_ms = 40.0;
  bulk_spec.mode = TransferMode::kBulkPostPrefill;

  TransferRequestSpec pipe_spec = bulk_spec;
  pipe_spec.request_id = 101;
  pipe_spec.mode = TransferMode::kLayerWisePipelined;

  auto compute_fn = [](uint32_t layer_id, std::span<uint8_t> dst) {
    fill_layer_pattern(layer_id, dst);
    std::this_thread::sleep_for(4500us);
  };

  // Decode consumer thread receives both requests and verifies bit-exact layers.
  DecodeTransferReceiver receiver(*shm);
  ReceivedRequestKv rx_bulk{};
  ReceivedRequestKv rx_pipe{};
  std::atomic<bool> recv_ok{true};
  std::thread decode_worker([&]() {
    if (receiver.receive_request(100, geom.num_layers, rx_bulk, 3000ms) != TransportStatus::kOk) {
      recv_ok.store(false);
      return;
    }
    if (receiver.receive_request(101, geom.num_layers, rx_pipe, 3000ms) != TransportStatus::kOk) {
      recv_ok.store(false);
      return;
    }
  });

  const auto bulk_rep = engine.execute(bulk_spec, compute_fn);
  const auto pipe_rep = engine.execute(pipe_spec, compute_fn);
  decode_worker.join();

  KVMESH_CHECK(recv_ok.load());
  KVMESH_CHECK(!bulk_rep.fell_back_to_colocated);
  KVMESH_CHECK(!pipe_rep.fell_back_to_colocated);
  KVMESH_CHECK_EQ(bulk_rep.layers_transferred, geom.num_layers);
  KVMESH_CHECK_EQ(pipe_rep.layers_transferred, geom.num_layers);
  KVMESH_CHECK(rx_bulk.complete());
  KVMESH_CHECK(rx_pipe.complete());

  // Verify bit-exact layer contents on decode worker.
  for (uint32_t l = 0; l < geom.num_layers; ++l) {
    KVMESH_CHECK_EQ(decode_le32(rx_pipe.layer_blobs[l].data()), l);
    KVMESH_CHECK_EQ(rx_pipe.layer_blobs[l].size(), 32768u);
  }

  // Pipelined mode must drastically reduce exposed transfer latency vs bulk!
  KVMESH_CHECK(pipe_rep.exposed_transfer_ms < bulk_rep.exposed_transfer_ms * 0.45);
  KVMESH_CHECK(pipe_rep.overlap_efficiency_pct > 60.0);
  KVMESH_CHECK(bulk_rep.overlap_efficiency_pct < 20.0);
  KVMESH_CHECK(pipe_rep.total_wall_ms < bulk_rep.total_wall_ms);

  std::cout << "  [info] bulk_wall=" << bulk_rep.total_wall_ms
            << "ms (exposed=" << bulk_rep.exposed_transfer_ms
            << "ms, overlap=" << bulk_rep.overlap_efficiency_pct
            << "%) vs pipe_wall=" << pipe_rep.total_wall_ms
            << "ms (exposed=" << pipe_rep.exposed_transfer_ms
            << "ms, overlap=" << pipe_rep.overlap_efficiency_pct << "%)\n";

  engine.shutdown();
}

KVMESH_TEST(link_throttle_triggers_automatic_colocated_fallback) {
  ShmTransportConfig shm_cfg{};
  shm_cfg.shm_name = make_unique_shm_name("sat");
  shm_cfg.slot_count = 16;
  shm_cfg.slot_capacity = 128 * 1024;

  auto shm = PosixShmTransport::create(shm_cfg);
  KVMESH_CHECK(shm != nullptr);

  // Severely throttled link (10 MB/s = 0.01 GB/s): 1 MiB KV takes ~100 ms.
  ThrottledTransport slow_link(*shm, 0.01);
  BackpressureConfig bp{};
  bp.initial_link_gbps = 0.5;
  bp.ewma_alpha = 0.5;
  bp.budget_headroom_ratio = 0.90;
  PipelinedTransferEngine engine(slow_link, bp);

  ModelKvGeometry geom{};
  geom.num_layers = 8;
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = 2;

  // Step 1: Run one request with generous TTFT budget so EWMA observes link saturation.
  DecodeTransferReceiver receiver(*shm);
  ReceivedRequestKv rx_probe{};
  std::thread drain([&]() {
    (void)receiver.receive_request(200, geom.num_layers, rx_probe, 5000ms);
  });

  TransferRequestSpec probe{};
  probe.request_id = 200;
  probe.geometry = geom;
  probe.prompt_tokens = 32;  // 32 KiB/layer * 8 = 256 KiB (~25 ms over 10 MB/s link)
  probe.ttft_budget_ms = 500.0;
  probe.estimated_prefill_ms = 5.0;
  probe.mode = TransferMode::kLayerWisePipelined;

  auto fast_compute = [](uint32_t layer_id, std::span<uint8_t> dst) {
    fill_layer_pattern(layer_id, dst);
  };

  const auto probe_rep = engine.execute(probe, fast_compute);
  drain.join();
  KVMESH_CHECK(!probe_rep.fell_back_to_colocated);
  KVMESH_CHECK(engine.backpressure_stats().ewma_link_gbps < 0.05);

  // Step 2: Now send a larger prompt with tight TTFT budget (30 ms).
  // Estimated transfer wait exceeds TTFT budget -> must auto-fallback to colocated decode!
  TransferRequestSpec tight{};
  tight.request_id = 201;
  tight.geometry = geom;
  tight.prompt_tokens = 128;  // 1 MiB total -> ~100 ms over saturated link > 30 ms budget
  tight.ttft_budget_ms = 30.0;
  tight.estimated_prefill_ms = 8.0;
  tight.mode = TransferMode::kLayerWisePipelined;

  const auto fb_rep = engine.execute(tight, fast_compute);
  KVMESH_CHECK(fb_rep.fell_back_to_colocated);
  KVMESH_CHECK(fb_rep.fallback_reason == FallbackReason::kTtftBudgetExceeded);
  KVMESH_CHECK_EQ(fb_rep.layers_computed, geom.num_layers);
  KVMESH_CHECK_EQ(fb_rep.layers_transferred, 0u);
  KVMESH_CHECK_EQ(engine.backpressure_stats().total_fallbacks, 1ULL);

  // Step 3: Verify queue high-watermark fallback path directly on monitor.
  TransferBackpressureMonitor mon(BackpressureConfig{.high_watermark_chunks = 4});
  for (int i = 0; i < 4; ++i) {
    mon.on_enqueue(1024);
  }
  KVMESH_CHECK(mon.evaluate_admission(1000.0, 10.0, 1024) ==
               FallbackReason::kQueueHighWatermark);

  engine.shutdown();
}

KVMESH_TEST(backpressure_no_double_count_and_interleaved_decode_rx) {
  // Verify evaluate_admission does NOT double-count pending_bytes_.
  BackpressureConfig bcfg{};
  bcfg.initial_link_gbps = 1.0;  // 1 GB/s -> 10 MB takes 10 ms
  bcfg.high_watermark_chunks = 64;
  bcfg.high_watermark_bytes = 100ULL * 1024ULL * 1024ULL;
  bcfg.budget_headroom_ratio = 0.90;
  TransferBackpressureMonitor mon(bcfg);

  mon.on_enqueue(10ULL * 1000ULL * 1000ULL);  // 10 MB pending = 10 ms
  // 10 MB pending + 10 MB new = 20 ms total. With budget 25 ms * 0.9 = 22.5 ms:
  // If pending_bytes_ were double-counted (30 ms), this would wrongly fallback!
  KVMESH_CHECK(mon.evaluate_admission(/*ttft_budget_ms=*/25.0, /*prefill=*/5.0,
                                      10ULL * 1000ULL * 1000ULL) == FallbackReason::kNone);

  // Failed on_complete must decrement pending counters WITHOUT polluting EWMA or transferred count.
  const double ewma_before = mon.snapshot().ewma_link_gbps;
  mon.on_complete(10ULL * 1000ULL * 1000ULL, 100.0, /*ok=*/false);
  KVMESH_CHECK_EQ(mon.snapshot().pending_chunks, 0u);
  KVMESH_CHECK_EQ(mon.snapshot().pending_bytes, 0ULL);
  KVMESH_CHECK_EQ(mon.snapshot().total_chunks_transferred, 0ULL);
  KVMESH_CHECK_NEAR(mon.snapshot().ewma_link_gbps, ewma_before, 1e-9);

  // Verify DecodeTransferReceiver buffers interleaved chunks from concurrent request_ids.
  ShmTransportConfig scfg{};
  scfg.shm_name = make_unique_shm_name("intlv");
  scfg.slot_count = 16;
  scfg.slot_capacity = 8192;
  auto shm = PosixShmTransport::create(scfg);
  KVMESH_CHECK(shm != nullptr);

  auto send_layer = [&](uint64_t req_id, uint32_t layer_id, uint8_t tag) {
    std::vector<uint8_t> buf(1024, tag);
    KvLayerChunkHeader h{};
    h.request_id = req_id;
    h.layer_id = layer_id;
    h.num_layers = 2;
    h.kv_bytes = buf.size();
    KVMESH_CHECK(shm->send_chunk(h, buf, 500ms) == TransportStatus::kOk);
  };

  // Interleave req 10 and req 20 layers!
  send_layer(10, 0, 0x10);
  send_layer(20, 0, 0x20);
  send_layer(20, 1, 0x21);
  send_layer(10, 1, 0x11);

  DecodeTransferReceiver rx(*shm);
  ReceivedRequestKv kv10{}, kv20{};
  KVMESH_CHECK(rx.receive_request(10, 2, kv10, 500ms) == TransportStatus::kOk);
  KVMESH_CHECK(kv10.complete());
  KVMESH_CHECK_EQ(kv10.layer_blobs[0][0], 0x10u);
  KVMESH_CHECK_EQ(kv10.layer_blobs[1][0], 0x11u);
  // Both packets for req 20 must have been buffered cleanly, not dropped!
  KVMESH_CHECK_EQ(rx.buffered_packet_count(), 2u);
  KVMESH_CHECK(rx.receive_request(20, 2, kv20, 500ms) == TransportStatus::kOk);
  KVMESH_CHECK(kv20.complete());
  KVMESH_CHECK_EQ(kv20.layer_blobs[0][0], 0x20u);
  KVMESH_CHECK_EQ(kv20.layer_blobs[1][0], 0x21u);
}

int main() {
  return kvmesh::test::run_all_tests();
}
