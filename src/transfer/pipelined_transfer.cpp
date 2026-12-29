#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/kv_quant.hpp"

#include <algorithm>
#include <cmath>

namespace kvmesh {

namespace {

uint64_t monotonic_now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

std::string_view to_string(FallbackReason reason) noexcept {
  switch (reason) {
    case FallbackReason::kNone:
      return "none";
    case FallbackReason::kQueueHighWatermark:
      return "queue_high_watermark";
    case FallbackReason::kTtftBudgetExceeded:
      return "ttft_budget_exceeded";
    case FallbackReason::kTransportError:
      return "transport_error";
  }
  return "unknown";
}

// ============================================================================
// ThrottledTransport
// ============================================================================
ThrottledTransport::ThrottledTransport(IKvTransport& inner, double max_gbps)
    : inner_(inner), max_gbps_(max_gbps), next_allowed_time_(std::chrono::steady_clock::now()) {}

MemoryRegionHandle ThrottledTransport::register_memory_region(void* ptr, size_t size_bytes) {
  return inner_.register_memory_region(ptr, size_bytes);
}

TransportStatus ThrottledTransport::send_chunk(const KvLayerChunkHeader& meta,
                                               std::span<const uint8_t> kv_payload,
                                               std::chrono::milliseconds timeout) {
  const double cap_gbps = max_gbps_.load(std::memory_order_acquire);
  if (cap_gbps > 0.0) {
    const double bytes = static_cast<double>(kFrameHeaderSize + kKvLayerChunkHeaderSize +
                                             kv_payload.size());
    const double wire_sec = bytes / (cap_gbps * 1e9);
    const auto wire_dur =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(wire_sec));

    std::chrono::steady_clock::time_point sleep_until;
    {
      std::lock_guard<std::mutex> lock(pace_mu_);
      const auto now = std::chrono::steady_clock::now();
      if (next_allowed_time_ < now) {
        next_allowed_time_ = now;
      }
      next_allowed_time_ += wire_dur;
      sleep_until = next_allowed_time_;
    }
    const auto now = std::chrono::steady_clock::now();
    if (sleep_until > now) {
      std::this_thread::sleep_until(sleep_until);
    }
  }
  return inner_.send_chunk(meta, kv_payload, timeout);
}

TransportStatus ThrottledTransport::recv_chunk(KvChunkPacket& out_packet,
                                               std::chrono::milliseconds timeout) {
  return inner_.recv_chunk(out_packet, timeout);
}

TransportStatsSnapshot ThrottledTransport::stats() const noexcept {
  return inner_.stats();
}

// ============================================================================
// TransferBackpressureMonitor
// ============================================================================
TransferBackpressureMonitor::TransferBackpressureMonitor(BackpressureConfig cfg)
    : cfg_(cfg), ewma_link_gbps_(cfg.initial_link_gbps) {}

void TransferBackpressureMonitor::on_enqueue(uint64_t bytes) noexcept {
  pending_chunks_.fetch_add(1, std::memory_order_acq_rel);
  pending_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
}

void TransferBackpressureMonitor::on_complete(uint64_t bytes,
                                              double transfer_seconds,
                                              bool ok) noexcept {
  // Saturating decrements prevent unsigned underflow on error/cleanup paths.
  uint32_t prev_c = pending_chunks_.load(std::memory_order_acquire);
  while (prev_c > 0 &&
         !pending_chunks_.compare_exchange_weak(prev_c, prev_c - 1,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed)) {
  }
  uint64_t prev_b = pending_bytes_.load(std::memory_order_acquire);
  while (prev_b > 0) {
    const uint64_t next_b = (prev_b > bytes) ? (prev_b - bytes) : 0ULL;
    if (pending_bytes_.compare_exchange_weak(prev_b, next_b,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      break;
    }
  }

  if (!ok) {
    return;
  }

  total_chunks_transferred_.fetch_add(1, std::memory_order_relaxed);
  if (bytes > 0 && transfer_seconds > 1e-9) {
    const double sample_gbps = (static_cast<double>(bytes) / transfer_seconds) / 1e9;
    const double clamped = std::clamp(sample_gbps, 1e-4, 1000.0);
    double prev = ewma_link_gbps_.load(std::memory_order_relaxed);
    while (true) {
      const double next = cfg_.ewma_alpha * clamped + (1.0 - cfg_.ewma_alpha) * prev;
      if (ewma_link_gbps_.compare_exchange_weak(prev, next, std::memory_order_release,
                                                std::memory_order_relaxed)) {
        break;
      }
    }
  }
}

double TransferBackpressureMonitor::estimated_transfer_ms(
    uint64_t additional_bytes) const noexcept {
  const uint64_t total_bytes =
      pending_bytes_.load(std::memory_order_acquire) + additional_bytes;
  const double gbps = std::max(ewma_link_gbps_.load(std::memory_order_acquire), 1e-4);
  // bytes / (gbps * 1e9 bytes/s) * 1e3 ms/s = bytes / (gbps * 1e6)
  return static_cast<double>(total_bytes) / (gbps * 1e6);
}

FallbackReason TransferBackpressureMonitor::evaluate_admission(
    double ttft_budget_ms,
    double estimated_prefill_ms,
    uint64_t total_request_kv_bytes) const noexcept {
  const uint32_t p_chunks = pending_chunks_.load(std::memory_order_acquire);
  const uint64_t p_bytes = pending_bytes_.load(std::memory_order_acquire);
  if (p_chunks >= cfg_.high_watermark_chunks || p_bytes >= cfg_.high_watermark_bytes) {
    return FallbackReason::kQueueHighWatermark;
  }

  // Pipelined transfer overlaps up to (N_L - 1) layers behind prefill compute.
  // Note: estimated_transfer_ms(total_request_kv_bytes) ALREADY includes
  // pending_bytes_ + total_request_kv_bytes (queue drain + new request bytes).
  const double est_drain_and_xfer_ms = estimated_transfer_ms(total_request_kv_bytes);
  const double est_ttft_ms = std::max(estimated_prefill_ms, est_drain_and_xfer_ms);
  if (ttft_budget_ms > 0.0 && est_ttft_ms > ttft_budget_ms * cfg_.budget_headroom_ratio) {
    return FallbackReason::kTtftBudgetExceeded;
  }
  return FallbackReason::kNone;
}

void TransferBackpressureMonitor::record_fallback() noexcept {
  total_fallbacks_.fetch_add(1, std::memory_order_relaxed);
}

void TransferBackpressureMonitor::override_link_gbps(double gbps) noexcept {
  ewma_link_gbps_.store(std::max(gbps, 1e-4), std::memory_order_release);
}

BackpressureSnapshot TransferBackpressureMonitor::snapshot() const noexcept {
  BackpressureSnapshot s{};
  s.pending_chunks = pending_chunks_.load(std::memory_order_acquire);
  s.pending_bytes = pending_bytes_.load(std::memory_order_acquire);
  s.ewma_link_gbps = ewma_link_gbps_.load(std::memory_order_acquire);
  s.total_fallbacks = total_fallbacks_.load(std::memory_order_relaxed);
  s.total_chunks_transferred = total_chunks_transferred_.load(std::memory_order_relaxed);
  return s;
}

// ============================================================================
// PipelinedTransferEngine
// ============================================================================
PipelinedTransferEngine::PipelinedTransferEngine(IKvTransport& transport,
                                                 BackpressureConfig bp_cfg)
    : transport_(transport), bp_cfg_(bp_cfg), monitor_(bp_cfg) {
  worker_ = std::thread([this]() { transfer_worker_loop(); });
}

PipelinedTransferEngine::~PipelinedTransferEngine() {
  shutdown();
}

void PipelinedTransferEngine::shutdown() {
  {
    std::lock_guard<std::mutex> lock(queue_mu_);
    if (stop_) {
      return;
    }
    stop_ = true;
  }
  queue_cv_.notify_all();
  space_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void PipelinedTransferEngine::transfer_worker_loop() {
  std::vector<uint8_t> quant_scratch;
  while (true) {
    PendingLayerJob job;
    {
      std::unique_lock<std::mutex> lock(queue_mu_);
      queue_cv_.wait(lock, [&]() { return stop_ || !queue_.empty(); });
      if (stop_ && queue_.empty()) {
        return;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    space_cv_.notify_one();

    const auto t0 = std::chrono::steady_clock::now();
    std::span<const uint8_t> send_span(job.kv_payload);
    if (job.quantize_on_wire) {
      const size_t n_elems = job.kv_payload.size() / sizeof(float);
      const size_t q_bytes =
          quantized_wire_bytes(n_elems, job.wire_precision, job.quant_group_size);
      quant_scratch.resize(q_bytes);
      const size_t written = quantize_f32_bytes_to_wire(
          job.kv_payload, job.wire_precision, quant_scratch, job.quant_group_size);
      if (written == q_bytes) {
        job.meta.dtype_bytes = wire_precision_dtype_bytes(job.wire_precision);
        job.meta.chunk_flags = make_quant_chunk_flags(job.wire_precision, true);
        job.meta.kv_bytes = written;
        send_span = std::span<const uint8_t>(quant_scratch.data(), written);
      }
    }

    const TransportStatus st = transport_.send_chunk(job.meta, send_span, job.timeout);
    const auto t1 = std::chrono::steady_clock::now();
    const double send_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();

    monitor_.on_complete(job.accounted_bytes, send_ns * 1e-9,
                         /*ok=*/st == TransportStatus::kOk);

    // Return payload buffer to reusable pool to avoid steady-state malloc churn.
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      if (buffer_pool_.size() < bp_cfg_.max_queued_chunks) {
        buffer_pool_.push_back(std::move(job.kv_payload));
      }
    }

    if (job.completion) {
      std::lock_guard<std::mutex> clock(job.completion->mu);
      job.completion->cumulative_send_ns += send_ns;
      if (st == TransportStatus::kOk) {
        job.completion->transferred += 1;
        job.completion->wire_bytes_sent += send_span.size();
      } else {
        job.completion->failed.store(true, std::memory_order_release);
        if (job.completion->error_status == TransportStatus::kOk) {
          job.completion->error_status = st;
        }
      }
      if (job.completion->remaining > 0) {
        job.completion->remaining -= 1;
      }
      if (job.completion->remaining == 0) {
        // Notify while holding completion->mu so the waiter cannot return and
        // race condition-variable teardown.
        job.completion->cv.notify_one();
      }
    }
  }
}

namespace {

bool should_quantize_on_wire(const TransferRequestSpec& spec) noexcept {
  return spec.wire_precision != WirePrecision::kFP32 && spec.geometry.dtype_bytes == sizeof(float);
}

uint64_t expected_layer_wire_bytes(const TransferRequestSpec& spec) noexcept {
  const uint64_t raw_layer_bytes = spec.geometry.bytes_per_layer(spec.prompt_tokens);
  if (!should_quantize_on_wire(spec)) {
    return raw_layer_bytes;
  }
  const size_t n_elems = static_cast<size_t>(raw_layer_bytes / sizeof(float));
  return static_cast<uint64_t>(
      quantized_wire_bytes(n_elems, spec.wire_precision, spec.quant_group_size));
}

}  // namespace

TransferExecutionReport PipelinedTransferEngine::execute(
    const TransferRequestSpec& spec, const LayerComputeCallback& compute_layer) {
  const uint64_t total_wire_kv =
      static_cast<uint64_t>(spec.geometry.num_layers) * expected_layer_wire_bytes(spec);
  const FallbackReason fallback = monitor_.evaluate_admission(
      spec.ttft_budget_ms, spec.estimated_prefill_ms, total_wire_kv);
  if (fallback != FallbackReason::kNone) {
    monitor_.record_fallback();
    return execute_colocated_fallback(spec, compute_layer, fallback);
  }

  if (spec.mode == TransferMode::kBulkPostPrefill) {
    return execute_bulk(spec, compute_layer);
  }
  return execute_pipelined(spec, compute_layer);
}

TransferExecutionReport PipelinedTransferEngine::execute_colocated_fallback(
    const TransferRequestSpec& spec,
    const LayerComputeCallback& compute_layer,
    FallbackReason reason) {
  TransferExecutionReport report{};
  report.request_id = spec.request_id;
  report.mode = spec.mode;
  report.wire_precision = spec.wire_precision;
  report.fell_back_to_colocated = true;
  report.fallback_reason = reason;
  report.total_kv_bytes = spec.geometry.total_kv_bytes(spec.prompt_tokens);
  report.wire_bytes_transferred = 0;
  report.wire_compression_ratio = 1.0;

  const size_t layer_bytes = static_cast<size_t>(spec.geometry.bytes_per_layer(spec.prompt_tokens));
  std::vector<uint8_t> local_kv(layer_bytes);

  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t l = 0; l < spec.geometry.num_layers; ++l) {
    compute_layer(l, local_kv);
    report.layers_computed += 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  report.pure_prefill_ms = ms;
  report.total_wall_ms = ms;
  report.exposed_transfer_ms = 0.0;
  report.layers_transferred = 0;
  return report;
}

TransferExecutionReport PipelinedTransferEngine::execute_bulk(
    const TransferRequestSpec& spec, const LayerComputeCallback& compute_layer) {
  TransferExecutionReport report{};
  report.request_id = spec.request_id;
  report.mode = TransferMode::kBulkPostPrefill;
  report.wire_precision = spec.wire_precision;
  const uint32_t num_layers = spec.geometry.num_layers;
  const size_t layer_bytes = static_cast<size_t>(spec.geometry.bytes_per_layer(spec.prompt_tokens));
  const bool quantize_wire = should_quantize_on_wire(spec);
  report.total_kv_bytes = static_cast<uint64_t>(num_layers) * layer_bytes;

  std::vector<std::vector<uint8_t>> all_layers(num_layers);
  const auto wall_start = std::chrono::steady_clock::now();

  // Stage 1: Complete all prefill layers before transmitting any KV cache.
  for (uint32_t l = 0; l < num_layers; ++l) {
    all_layers[l].resize(layer_bytes);
    compute_layer(l, all_layers[l]);
    report.layers_computed += 1;
  }
  const auto prefill_end = std::chrono::steady_clock::now();

  // Stage 2: Bulk copy all layers sequentially over transport (quantizing on wire if configured).
  double send_ns_total = 0.0;
  std::vector<uint8_t> quant_buf;
  for (uint32_t l = 0; l < num_layers; ++l) {
    KvLayerChunkHeader meta{};
    meta.request_id = spec.request_id;
    meta.layer_id = l;
    meta.num_layers = num_layers;
    meta.token_start = 0;
    meta.num_tokens = spec.prompt_tokens;
    meta.n_kv_heads = spec.geometry.n_kv_heads;
    meta.head_dim = spec.geometry.head_dim;
    meta.dtype_bytes = spec.geometry.dtype_bytes;
    meta.chunk_flags = make_quant_chunk_flags(spec.wire_precision, quantize_wire);
    meta.kv_bytes = layer_bytes;
    meta.emit_timestamp_ns = monotonic_now_ns();

    const auto s0 = std::chrono::steady_clock::now();
    std::span<const uint8_t> send_span(all_layers[l]);
    if (quantize_wire) {
      const size_t n_elems = layer_bytes / sizeof(float);
      const size_t q_bytes =
          quantized_wire_bytes(n_elems, spec.wire_precision, spec.quant_group_size);
      quant_buf.resize(q_bytes);
      const size_t written = quantize_f32_bytes_to_wire(
          all_layers[l], spec.wire_precision, quant_buf, spec.quant_group_size);
      if (written == q_bytes) {
        meta.dtype_bytes = wire_precision_dtype_bytes(spec.wire_precision);
        meta.kv_bytes = written;
        send_span = std::span<const uint8_t>(quant_buf.data(), written);
      }
    }

    monitor_.on_enqueue(send_span.size());
    const TransportStatus st = transport_.send_chunk(meta, send_span, spec.send_timeout);
    const auto s1 = std::chrono::steady_clock::now();
    const double sns = std::chrono::duration<double, std::nano>(s1 - s0).count();
    monitor_.on_complete(send_span.size(), sns * 1e-9, /*ok=*/st == TransportStatus::kOk);
    send_ns_total += sns;

    if (st != TransportStatus::kOk) {
      report.last_status = st;
      break;
    }
    report.layers_transferred += 1;
    report.wire_bytes_transferred += send_span.size();
  }

  const auto wall_end = std::chrono::steady_clock::now();
  report.pure_prefill_ms =
      std::chrono::duration<double, std::milli>(prefill_end - wall_start).count();
  report.total_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  report.cumulative_transfer_ms = send_ns_total * 1e-6;
  report.exposed_transfer_ms = std::max(0.0, report.total_wall_ms - report.pure_prefill_ms);
  if (report.wire_bytes_transferred > 0) {
    report.wire_compression_ratio = static_cast<double>(report.total_kv_bytes) /
                                    static_cast<double>(report.wire_bytes_transferred);
  }
  if (report.cumulative_transfer_ms > 1e-6) {
    const double hidden =
        std::max(0.0, report.cumulative_transfer_ms - report.exposed_transfer_ms);
    report.overlap_efficiency_pct =
        std::clamp(100.0 * hidden / report.cumulative_transfer_ms, 0.0, 100.0);
    report.effective_link_gbps =
        (static_cast<double>(report.wire_bytes_transferred) /
         (report.cumulative_transfer_ms * 1e-3)) /
        1e9;
  }
  return report;
}

TransferExecutionReport PipelinedTransferEngine::execute_pipelined(
    const TransferRequestSpec& spec, const LayerComputeCallback& compute_layer) {
  TransferExecutionReport report{};
  report.request_id = spec.request_id;
  report.mode = TransferMode::kLayerWisePipelined;
  report.wire_precision = spec.wire_precision;
  const uint32_t num_layers = spec.geometry.num_layers;
  const size_t layer_bytes = static_cast<size_t>(spec.geometry.bytes_per_layer(spec.prompt_tokens));
  const bool quantize_wire = should_quantize_on_wire(spec);
  const uint64_t layer_wire_bytes = expected_layer_wire_bytes(spec);
  report.total_kv_bytes = static_cast<uint64_t>(num_layers) * layer_bytes;

  auto completion = std::make_shared<BatchCompletion>();
  completion->remaining = num_layers;

  const auto wall_start = std::chrono::steady_clock::now();
  double pure_compute_ns = 0.0;

  // Overlap: as soon as layer l finishes compute, enqueue it to the background
  // transfer thread (which also overlaps wire quantization + DMA) while the
  // prefill thread immediately begins layer l + 1.
  for (uint32_t l = 0; l < num_layers; ++l) {
    if (completion->failed.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> clock(completion->mu);
      completion->remaining -= (num_layers - l);
      break;
    }

    std::vector<uint8_t> layer_buf;
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      if (!buffer_pool_.empty()) {
        layer_buf = std::move(buffer_pool_.back());
        buffer_pool_.pop_back();
      }
    }
    if (layer_buf.size() != layer_bytes) {
      layer_buf.resize(layer_bytes);
    }

    const auto c0 = std::chrono::steady_clock::now();
    compute_layer(l, layer_buf);
    const auto c1 = std::chrono::steady_clock::now();
    pure_compute_ns += std::chrono::duration<double, std::nano>(c1 - c0).count();
    report.layers_computed += 1;

    KvLayerChunkHeader meta{};
    meta.request_id = spec.request_id;
    meta.layer_id = l;
    meta.num_layers = num_layers;
    meta.token_start = 0;
    meta.num_tokens = spec.prompt_tokens;
    meta.n_kv_heads = spec.geometry.n_kv_heads;
    meta.head_dim = spec.geometry.head_dim;
    meta.dtype_bytes = spec.geometry.dtype_bytes;
    meta.chunk_flags = make_quant_chunk_flags(spec.wire_precision, quantize_wire);
    meta.kv_bytes = layer_bytes;
    meta.emit_timestamp_ns = monotonic_now_ns();

    PendingLayerJob job{};
    job.meta = meta;
    job.kv_payload = std::move(layer_buf);
    job.wire_precision = spec.wire_precision;
    job.quant_group_size = spec.quant_group_size;
    job.quantize_on_wire = quantize_wire;
    job.accounted_bytes = layer_wire_bytes;
    job.timeout = spec.send_timeout;
    job.completion = completion;

    {
      std::unique_lock<std::mutex> lock(queue_mu_);
      space_cv_.wait(lock, [&]() {
        return stop_ || queue_.size() < bp_cfg_.max_queued_chunks;
      });
      if (stop_) {
        report.last_status = TransportStatus::kClosed;
        // Adjust remaining count for unsubmitted layers so wait won't hang.
        std::lock_guard<std::mutex> clock(completion->mu);
        completion->remaining -= (num_layers - l);
        break;
      }
      monitor_.on_enqueue(layer_wire_bytes);
      queue_.push_back(std::move(job));
    }
    queue_cv_.notify_one();
  }

  // Wait for the final in-flight layer(s) to finish transmitting.
  {
    std::unique_lock<std::mutex> clock(completion->mu);
    completion->cv.wait(clock, [&]() { return completion->remaining == 0; });
    report.layers_transferred = completion->transferred;
    report.wire_bytes_transferred = completion->wire_bytes_sent;
    report.cumulative_transfer_ms = completion->cumulative_send_ns * 1e-6;
    if (report.last_status == TransportStatus::kOk) {
      report.last_status = completion->error_status;
    }
  }

  const auto wall_end = std::chrono::steady_clock::now();
  report.pure_prefill_ms = pure_compute_ns * 1e-6;
  report.total_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  report.exposed_transfer_ms = std::max(0.0, report.total_wall_ms - report.pure_prefill_ms);
  if (report.wire_bytes_transferred > 0) {
    report.wire_compression_ratio = static_cast<double>(report.total_kv_bytes) /
                                    static_cast<double>(report.wire_bytes_transferred);
  }

  if (report.cumulative_transfer_ms > 1e-6) {
    const double hidden =
        std::max(0.0, report.cumulative_transfer_ms - report.exposed_transfer_ms);
    report.overlap_efficiency_pct =
        std::clamp(100.0 * hidden / report.cumulative_transfer_ms, 0.0, 100.0);
    report.effective_link_gbps =
        (static_cast<double>(report.wire_bytes_transferred) /
         (report.cumulative_transfer_ms * 1e-3)) /
        1e9;
  }
  return report;
}

// ============================================================================
// DecodeTransferReceiver
// ============================================================================
DecodeTransferReceiver::DecodeTransferReceiver(IKvTransport& transport,
                                               size_t max_buffered_packets)
    : transport_(transport), max_buffered_packets_(std::max<size_t>(max_buffered_packets, 16)) {}

TransportStatus DecodeTransferReceiver::receive_request(
    uint64_t request_id,
    uint32_t expected_layers,
    ReceivedRequestKv& out_kv,
    std::chrono::milliseconds per_chunk_timeout,
    bool dequantize_to_f32) {
  out_kv = ReceivedRequestKv{};
  out_kv.request_id = request_id;
  out_kv.expected_layers = expected_layers;
  out_kv.layer_blobs.resize(expected_layers);
  std::vector<uint8_t> seen(expected_layers, 0);

  auto consume_packet = [&](KvChunkPacket&& pkt) -> TransportStatus {
    if (pkt.meta.layer_id >= expected_layers) {
      return TransportStatus::kOk;
    }
    if (seen[pkt.meta.layer_id] == 0) {
      seen[pkt.meta.layer_id] = 1;
      const size_t wire_sz = pkt.kv_data.size();
      out_kv.wire_bytes += wire_sz;
      const WirePrecision prec = extract_wire_precision(pkt.meta.chunk_flags);
      out_kv.wire_precision = prec;

      if (dequantize_to_f32 && is_wire_quantized(pkt.meta.chunk_flags) &&
          prec != WirePrecision::kFP32) {
        std::vector<uint8_t> decoded_f32;
        if (!dequantize_wire_to_f32_bytes(pkt.kv_data, prec, decoded_f32)) {
          return TransportStatus::kCorruptFrame;
        }
        out_kv.total_bytes += decoded_f32.size();
        out_kv.layer_blobs[pkt.meta.layer_id] = std::move(decoded_f32);
      } else {
        out_kv.total_bytes += wire_sz;
        out_kv.layer_blobs[pkt.meta.layer_id] = std::move(pkt.kv_data);
      }
      out_kv.received_layers += 1;
    }
    return TransportStatus::kOk;
  };

  // First drain any already-buffered packets belonging to `request_id`.
  if (auto it = buffered_by_req_.find(request_id); it != buffered_by_req_.end()) {
    auto& dq = it->second;
    while (!dq.empty() && out_kv.received_layers < expected_layers) {
      KvChunkPacket pkt = std::move(dq.front());
      dq.pop_front();
      if (total_buffered_ > 0) {
        --total_buffered_;
      }
      const TransportStatus cst = consume_packet(std::move(pkt));
      if (cst != TransportStatus::kOk) {
        return cst;
      }
    }
    if (dq.empty()) {
      buffered_by_req_.erase(it);
    }
  }

  while (out_kv.received_layers < expected_layers) {
    KvChunkPacket pkt{};
    const TransportStatus st = transport_.recv_chunk(pkt, per_chunk_timeout);
    if (st != TransportStatus::kOk) {
      return st;
    }
    if (pkt.meta.request_id == request_id) {
      const TransportStatus cst = consume_packet(std::move(pkt));
      if (cst != TransportStatus::kOk) {
        return cst;
      }
    } else if (total_buffered_ < max_buffered_packets_) {
      // Buffer interleaved chunks belonging to concurrent request_ids.
      buffered_by_req_[pkt.meta.request_id].push_back(std::move(pkt));
      ++total_buffered_;
    }
  }
  return TransportStatus::kOk;
}

}  // namespace kvmesh
