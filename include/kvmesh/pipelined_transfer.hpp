#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kvmesh/kv_transport.hpp"
#include "kvmesh/wire_protocol.hpp"

namespace kvmesh {

// ============================================================================
// Exact Transformer KV Cache Geometry & Roofline Transfer Equations
// ============================================================================
// For a Grouped-Query Attention (GQA) transformer:
//   KV bytes per token per layer = 2 * n_kv_heads * head_dim * dtype_bytes
//   KV bytes per layer (seq L)   = 2 * n_kv_heads * head_dim * L * dtype_bytes
//   Total KV bytes (seq L)       = num_layers * KV bytes per layer
//
// Layer-wise pipeline timing vs. bulk post-prefill copy:
//   T_bulk = N_L * t_comp + N_L * t_xfer
//   T_pipe = t_comp + (N_L - 1) * max(t_comp, t_xfer) + t_xfer
//
// When t_xfer <= t_comp, (N_L - 1) layer transfers hide behind compute and
// only the final layer's t_xfer is exposed on the TTFT critical path,
// yielding theoretical overlap efficiency = (N_L - 1) / N_L.
struct ModelKvGeometry {
  uint32_t num_layers = 28;
  uint16_t n_kv_heads = 2;
  uint16_t head_dim = 128;
  uint16_t dtype_bytes = 2;  // BF16/FP16 = 2, FP8 = 1

  [[nodiscard]] constexpr uint64_t bytes_per_token_per_layer() const noexcept {
    return 2ULL * static_cast<uint64_t>(n_kv_heads) *
           static_cast<uint64_t>(head_dim) *
           static_cast<uint64_t>(dtype_bytes);
  }

  [[nodiscard]] constexpr uint64_t bytes_per_layer(uint32_t seq_len) const noexcept {
    return bytes_per_token_per_layer() * static_cast<uint64_t>(seq_len);
  }

  [[nodiscard]] constexpr uint64_t total_kv_bytes(uint32_t seq_len) const noexcept {
    return bytes_per_layer(seq_len) * static_cast<uint64_t>(num_layers);
  }

  [[nodiscard]] constexpr double theoretical_max_overlap_pct() const noexcept {
    if (num_layers <= 1) {
      return 0.0;
    }
    return 100.0 * static_cast<double>(num_layers - 1) /
           static_cast<double>(num_layers);
  }

  static constexpr ModelKvGeometry qwen2_5_1_5b() noexcept {
    return ModelKvGeometry{.num_layers = 28, .n_kv_heads = 2, .head_dim = 128, .dtype_bytes = 2};
  }

  static constexpr ModelKvGeometry llama3_8b() noexcept {
    return ModelKvGeometry{.num_layers = 32, .n_kv_heads = 8, .head_dim = 128, .dtype_bytes = 2};
  }

  static constexpr ModelKvGeometry llama3_70b() noexcept {
    return ModelKvGeometry{.num_layers = 80, .n_kv_heads = 8, .head_dim = 128, .dtype_bytes = 2};
  }
};

enum class TransferMode : uint8_t {
  kBulkPostPrefill = 0,
  kLayerWisePipelined = 1,
};

enum class FallbackReason : uint8_t {
  kNone = 0,
  kQueueHighWatermark,
  kTtftBudgetExceeded,
  kTransportError,
};

std::string_view to_string(FallbackReason reason) noexcept;

// ============================================================================
// Optional Bandwidth-Throttled Transport Decorator (for Saturation Testing)
// ============================================================================
// Wraps any IKvTransport and enforces a configurable bandwidth cap in GB/s
// (0.0 = unlimited) so saturation fallback and chaos throttling can be tested
// deterministically over real POSIX SHM or TCP transports.
class ThrottledTransport final : public IKvTransport {
 public:
  explicit ThrottledTransport(IKvTransport& inner, double max_gbps = 0.0);

  void set_max_gbps(double max_gbps) noexcept {
    max_gbps_.store(max_gbps, std::memory_order_release);
  }
  [[nodiscard]] double max_gbps() const noexcept {
    return max_gbps_.load(std::memory_order_acquire);
  }

  MemoryRegionHandle register_memory_region(void* ptr, size_t size_bytes) override;
  TransportStatus send_chunk(const KvLayerChunkHeader& meta,
                             std::span<const uint8_t> kv_payload,
                             std::chrono::milliseconds timeout) override;
  TransportStatus recv_chunk(KvChunkPacket& out_packet,
                             std::chrono::milliseconds timeout) override;
  TransportStatsSnapshot stats() const noexcept override;
  std::string_view name() const noexcept override { return inner_.name(); }
  void close() noexcept override { inner_.close(); }

 private:
  IKvTransport& inner_;
  std::atomic<double> max_gbps_{0.0};
  std::mutex pace_mu_;
  std::chrono::steady_clock::time_point next_allowed_time_{};
};

// ============================================================================
// Backpressure Monitor & Saturation Fallback Controller
// ============================================================================
struct BackpressureConfig {
  uint32_t max_queued_chunks = 64;
  uint32_t high_watermark_chunks = 24;
  uint64_t high_watermark_bytes = 64ULL * 1024ULL * 1024ULL;
  double initial_link_gbps = 10.0;
  double ewma_alpha = 0.25;
  // Trigger colocated fallback if estimated (prefill + transfer_wait) exceeds
  // ttft_budget_ms * budget_headroom_ratio.
  double budget_headroom_ratio = 0.90;
};

struct BackpressureSnapshot {
  uint32_t pending_chunks = 0;
  uint64_t pending_bytes = 0;
  double ewma_link_gbps = 0.0;
  uint64_t total_fallbacks = 0;
  uint64_t total_chunks_transferred = 0;
};

class TransferBackpressureMonitor {
 public:
  explicit TransferBackpressureMonitor(BackpressureConfig cfg = {});

  void on_enqueue(uint64_t bytes) noexcept;
  void on_complete(uint64_t bytes, double transfer_seconds, bool ok = true) noexcept;

  [[nodiscard]] double estimated_transfer_ms(uint64_t additional_bytes) const noexcept;
  [[nodiscard]] FallbackReason evaluate_admission(double ttft_budget_ms,
                                                  double estimated_prefill_ms,
                                                  uint64_t total_request_kv_bytes) const noexcept;
  void record_fallback() noexcept;
  [[nodiscard]] BackpressureSnapshot snapshot() const noexcept;

  // Exposed for testing/controller calibration.
  void override_link_gbps(double gbps) noexcept;

 private:
  BackpressureConfig cfg_;
  std::atomic<uint32_t> pending_chunks_{0};
  std::atomic<uint64_t> pending_bytes_{0};
  std::atomic<double> ewma_link_gbps_{10.0};
  std::atomic<uint64_t> total_fallbacks_{0};
  std::atomic<uint64_t> total_chunks_transferred_{0};
};

// ============================================================================
// Layer-Wise Pipelined P -> D KV Transfer Engine
// ============================================================================
struct TransferRequestSpec {
  uint64_t request_id = 0;
  ModelKvGeometry geometry = ModelKvGeometry::qwen2_5_1_5b();
  uint32_t prompt_tokens = 2048;
  double ttft_budget_ms = 200.0;
  double estimated_prefill_ms = 20.0;
  TransferMode mode = TransferMode::kLayerWisePipelined;
  WirePrecision wire_precision = WirePrecision::kFP32;
  uint32_t quant_group_size = 128;
  std::chrono::milliseconds send_timeout = std::chrono::milliseconds(2000);
};

struct TransferExecutionReport {
  uint64_t request_id = 0;
  TransferMode mode = TransferMode::kLayerWisePipelined;
  WirePrecision wire_precision = WirePrecision::kFP32;
  uint32_t layers_computed = 0;
  uint32_t layers_transferred = 0;
  uint64_t total_kv_bytes = 0;
  uint64_t wire_bytes_transferred = 0;
  double wire_compression_ratio = 1.0;

  double pure_prefill_ms = 0.0;
  double cumulative_transfer_ms = 0.0;
  double total_wall_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double overlap_efficiency_pct = 0.0;
  double effective_link_gbps = 0.0;

  bool fell_back_to_colocated = false;
  FallbackReason fallback_reason = FallbackReason::kNone;
  TransportStatus last_status = TransportStatus::kOk;
};

// Callback invoked by the engine to compute layer `layer_id` and populate the
// caller-owned KV buffer `dst_kv` (size == geometry.bytes_per_layer(prompt_tokens)).
using LayerComputeCallback =
    std::function<void(uint32_t layer_id, std::span<uint8_t> dst_kv)>;

class PipelinedTransferEngine {
 public:
  PipelinedTransferEngine(IKvTransport& transport, BackpressureConfig bp_cfg = {});
  ~PipelinedTransferEngine();

  PipelinedTransferEngine(const PipelinedTransferEngine&) = delete;
  PipelinedTransferEngine& operator=(const PipelinedTransferEngine&) = delete;

  TransferExecutionReport execute(const TransferRequestSpec& spec,
                                  const LayerComputeCallback& compute_layer);

  [[nodiscard]] BackpressureSnapshot backpressure_stats() const noexcept {
    return monitor_.snapshot();
  }

  [[nodiscard]] TransferBackpressureMonitor& monitor() noexcept { return monitor_; }

  void shutdown();

 private:
  struct BatchCompletion {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t remaining = 0;
    uint32_t transferred = 0;
    uint64_t wire_bytes_sent = 0;
    double cumulative_send_ns = 0.0;
    TransportStatus error_status = TransportStatus::kOk;
    std::atomic<bool> failed{false};
  };

  struct PendingLayerJob {
    KvLayerChunkHeader meta{};
    std::vector<uint8_t> kv_payload;
    WirePrecision wire_precision = WirePrecision::kFP32;
    uint32_t quant_group_size = 128;
    bool quantize_on_wire = false;
    uint64_t accounted_bytes = 0;
    std::chrono::milliseconds timeout{2000};
    std::shared_ptr<BatchCompletion> completion;
  };

  void transfer_worker_loop();
  TransferExecutionReport execute_bulk(const TransferRequestSpec& spec,
                                       const LayerComputeCallback& compute_layer);
  TransferExecutionReport execute_pipelined(const TransferRequestSpec& spec,
                                            const LayerComputeCallback& compute_layer);
  TransferExecutionReport execute_colocated_fallback(const TransferRequestSpec& spec,
                                                     const LayerComputeCallback& compute_layer,
                                                     FallbackReason reason);

  IKvTransport& transport_;
  BackpressureConfig bp_cfg_;
  TransferBackpressureMonitor monitor_;

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::condition_variable space_cv_;
  std::deque<PendingLayerJob> queue_;
  std::vector<std::vector<uint8_t>> buffer_pool_;
  bool stop_ = false;
  std::thread worker_;
};

// ============================================================================
// Decode-Side Receiver Reassembling Per-Request Layer Streams
// ============================================================================
struct ReceivedRequestKv {
  uint64_t request_id = 0;
  uint32_t expected_layers = 0;
  uint32_t received_layers = 0;
  uint64_t total_bytes = 0;
  uint64_t wire_bytes = 0;
  WirePrecision wire_precision = WirePrecision::kFP32;
  std::vector<std::vector<uint8_t>> layer_blobs;
  bool complete() const noexcept {
    return expected_layers > 0 && received_layers == expected_layers;
  }
};

class DecodeTransferReceiver {
 public:
  explicit DecodeTransferReceiver(IKvTransport& transport,
                                  size_t max_buffered_packets = 1024);

  // Receives layers until the specified request_id has received all its layers
  // (or timeout/error occurs). Interleaved packets belonging to other
  // concurrent request_ids are buffered cleanly rather than dropped.
  // When `dequantize_to_f32` is true, chunks marked kChunkFlagWireQuantized are
  // transparently dequantized back to FP32 into `out_kv.layer_blobs`.
  TransportStatus receive_request(uint64_t request_id,
                                  uint32_t expected_layers,
                                  ReceivedRequestKv& out_kv,
                                  std::chrono::milliseconds per_chunk_timeout,
                                  bool dequantize_to_f32 = false);

  [[nodiscard]] size_t buffered_packet_count() const noexcept { return total_buffered_; }

 private:
  IKvTransport& transport_;
  size_t max_buffered_packets_ = 1024;
  size_t total_buffered_ = 0;
  std::unordered_map<uint64_t, std::deque<KvChunkPacket>> buffered_by_req_;
};

}  // namespace kvmesh
