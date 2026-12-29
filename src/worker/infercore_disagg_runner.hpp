#pragma once

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/transformer.hpp"
#include "kvmesh/kv_quant.hpp"
#include "kvmesh/kv_transport.hpp"
#include "kvmesh/wire_protocol.hpp"

namespace kvmesh::e2e {

inline uint64_t monotonic_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline bool write_all_fd(int fd, const void* buf, size_t len) noexcept {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

inline bool read_all_fd(int fd, void* buf, size_t len) noexcept {
  auto* p = static_cast<uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, p + off, len - off);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

struct DisaggJobSpec {
  uint64_t request_id = 1;
  std::string label;
  std::vector<int32_t> prompt_tokens;
  int32_t max_new_tokens = 16;
  bool pipelined = true;
  WirePrecision wire_precision = WirePrecision::kFP32;
  uint32_t quant_group_size = kDefaultQuantGroupSize;
};

struct PrefillMetrics {
  uint64_t request_id = 0;
  int32_t pid = 0;
  uint32_t prompt_tokens = 0;
  uint32_t num_layers = 0;
  uint64_t total_kv_bytes = 0;
  uint64_t crc_errors = 0;
  int32_t first_token = 0;
  bool pipelined = true;
  bool ok = false;

  double mmap_ms = 0.0;
  double pack_ms = 0.0;
  double prefill_compute_ms = 0.0;
  double cumulative_shm_send_ms = 0.0;
  double total_wall_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double overlap_efficiency_pct = 0.0;
  double shm_send_gbps = 0.0;
  uint64_t start_ns = 0;
  uint64_t compute_end_ns = 0;
  uint64_t send_end_ns = 0;
};

struct DecodeMetrics {
  uint64_t request_id = 0;
  int32_t pid = 0;
  uint32_t layers_received = 0;
  uint64_t kv_bytes_received = 0;
  uint64_t crc_errors = 0;
  bool ok = false;

  double mmap_ms = 0.0;
  double pack_ms = 0.0;
  double kv_recv_wall_ms = 0.0;
  double first_decode_step_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_per_sec = 0.0;
  uint64_t first_layer_recv_ns = 0;
  uint64_t last_layer_recv_ns = 0;
  uint64_t decode_done_ns = 0;

  std::vector<int32_t> generated_tokens;
  std::vector<float> prefill_logits;
  std::vector<float> step1_logits;
  std::vector<float> last_logits;
};

struct DisaggJobResult {
  PrefillMetrics prefill;
  DecodeMetrics decode;
  double e2e_ttft_ms = 0.0;   // Process P start -> Process D ready with KV + first token
  double e2e_total_ms = 0.0;  // Process P start -> Process D finished all N tokens
};

// ============================================================================
// Process P: Real Layer-Wise Prefill Worker (F32 AMX + Async POSIX SHM Stream)
// ============================================================================
class LayerwisePrefillWorker {
 public:
  LayerwisePrefillWorker(const infercore::TransformerModel& model,
                         infercore::ComputeBackend& backend,
                         double mmap_ms)
      : model_(model), backend_(backend), mmap_ms_(mmap_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = model_.config();
    const size_t n_layers = static_cast<size_t>(cfg.num_hidden_layers);
    layers_.resize(n_layers);

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t num_workers = std::min<size_t>(hw, n_layers + 1);
    std::vector<std::thread> workers;

    std::thread lm_t([this]() {
      final_norm_ = model_.final_norm().to_f32_vector();
      lm_head_ = model_.lm_head().to_f32_vector();
      lm_rows_ = model_.lm_head().dim(0);
      lm_cols_ = model_.lm_head().dim(1);
    });

    const size_t layer_workers = std::max<size_t>(1, num_workers - 1);
    const size_t chunk = (n_layers + layer_workers - 1) / layer_workers;
    for (size_t w = 0; w < layer_workers; ++w) {
      const size_t l0 = w * chunk;
      const size_t l1 = std::min(n_layers, l0 + chunk);
      if (l0 < l1) {
        workers.emplace_back([this, l0, l1]() {
          for (size_t l = l0; l < l1; ++l) {
            const auto& src = model_.layer(static_cast<int64_t>(l));
            auto& dst = layers_[l];
            dst.input_norm = src.input_layernorm.to_f32_vector();
            dst.post_attn_norm = src.post_attention_layernorm.to_f32_vector();
            dst.q_w = src.q_weight.to_f32_vector();
            if (src.q_bias) dst.q_b = src.q_bias->to_f32_vector();
            dst.k_w = src.k_weight.to_f32_vector();
            if (src.k_bias) dst.k_b = src.k_bias->to_f32_vector();
            dst.v_w = src.v_weight.to_f32_vector();
            if (src.v_bias) dst.v_b = src.v_bias->to_f32_vector();
            dst.o_w = src.o_weight.to_f32_vector();
            dst.gate_w = src.gate_weight.to_f32_vector();
            dst.up_w = src.up_weight.to_f32_vector();
            dst.down_w = src.down_weight.to_f32_vector();
          }
        });
      }
    }
    for (auto& th : workers) th.join();
    lm_t.join();

    pack_ms_ = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
  }

  PrefillMetrics run_job(const DisaggJobSpec& spec, PosixShmTransport& shm) const {
    PrefillMetrics m{};
    m.request_id = spec.request_id;
    m.pid = static_cast<int32_t>(::getpid());
    m.prompt_tokens = static_cast<uint32_t>(spec.prompt_tokens.size());
    m.pipelined = spec.pipelined;
    m.mmap_ms = mmap_ms_;
    m.pack_ms = pack_ms_;

    const auto& cfg = model_.config();
    const int64_t L = cfg.num_hidden_layers;
    const int64_t S = static_cast<int64_t>(spec.prompt_tokens.size());
    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.q_dim();
    const int64_t KV = cfg.kv_dim();
    m.num_layers = static_cast<uint32_t>(L);

    const size_t half_elems = static_cast<size_t>(S * KV);
    const size_t half_bytes = half_elems * sizeof(float);
    const size_t layer_kv_bytes = 2u * half_bytes;
    const bool use_quant = (spec.wire_precision != WirePrecision::kFP32);
    const size_t layer_wire_bytes =
        use_quant ? quantized_wire_bytes(2u * half_elems, spec.wire_precision, spec.quant_group_size)
                  : layer_kv_bytes;
    m.total_kv_bytes = static_cast<uint64_t>(L) * layer_wire_bytes;

    infercore::ContiguousKVCache kv(cfg, S + 1);
    std::vector<float> h(static_cast<size_t>(S * H));
    std::vector<float> norm_buf(static_cast<size_t>(S * H));
    std::vector<float> q_buf(static_cast<size_t>(S * Q));
    std::vector<float> attn_out(static_cast<size_t>(S * Q));
    std::vector<float> proj_out(static_cast<size_t>(S * H));
    std::vector<float> gate_buf(static_cast<size_t>(S * I));
    std::vector<float> up_buf(static_cast<size_t>(S * I));

    auto linear_batch = [&](const float* x, int64_t rows, int64_t out_dim, int64_t in_dim,
                            const std::vector<float>& w, const std::vector<float>& bias,
                            float* y) {
      backend_.gemm_f32(x, w.data(), y, rows, out_dim, in_dim);
      if (!bias.empty()) {
        for (int64_t r = 0; r < rows; ++r) {
          float* yr = y + r * out_dim;
          for (int64_t i = 0; i < out_dim; ++i) {
            yr[i] += bias[static_cast<size_t>(i)];
          }
        }
      }
    };

    // Helper: write one layer's [K | V] zero-copy directly into mmap'd POSIX SHM slot
    // (optionally quantizing FP32 -> FP16 / BF16 / FP8_E4M3 on the wire).
    std::vector<float> fp8_pack_scratch;
    auto send_kv_layer_shm = [&](uint32_t layer_idx, const float* k_ptr,
                                 const float* v_ptr, double& out_send_ns) -> bool {
      const auto s0 = std::chrono::steady_clock::now();
      PosixShmTransport::ZeroCopyWriteSlot slot;
      if (shm.acquire_write_slot(slot, std::chrono::milliseconds(15000)) != TransportStatus::kOk) {
        return false;
      }
      auto dst = slot.kv_payload_buffer();
      if (dst.size() < layer_wire_bytes) {
        return false;
      }

      size_t written_bytes = 0;
      if (!use_quant) {
        std::memcpy(dst.data(), k_ptr, half_bytes);
        std::memcpy(dst.data() + half_bytes, v_ptr, half_bytes);
        written_bytes = layer_kv_bytes;
      } else if (spec.wire_precision == WirePrecision::kFP16 ||
                 spec.wire_precision == WirePrecision::kBF16) {
        const size_t half_wire = quantized_wire_bytes(half_elems, spec.wire_precision);
        const size_t w0 = quantize_kv_to_wire(std::span<const float>(k_ptr, half_elems),
                                              spec.wire_precision, dst.subspan(0, half_wire));
        const size_t w1 = quantize_kv_to_wire(std::span<const float>(v_ptr, half_elems),
                                              spec.wire_precision, dst.subspan(half_wire, half_wire));
        if (w0 != half_wire || w1 != half_wire) {
          return false;
        }
        written_bytes = w0 + w1;
      } else {
        fp8_pack_scratch.resize(2u * half_elems);
        std::memcpy(fp8_pack_scratch.data(), k_ptr, half_bytes);
        std::memcpy(fp8_pack_scratch.data() + half_elems, v_ptr, half_bytes);
        written_bytes = quantize_kv_to_wire(fp8_pack_scratch, spec.wire_precision, dst,
                                            spec.quant_group_size);
        if (written_bytes != layer_wire_bytes) {
          return false;
        }
      }

      KvLayerChunkHeader hdr{};
      hdr.request_id = spec.request_id;
      hdr.layer_id = layer_idx;
      hdr.num_layers = static_cast<uint32_t>(L);
      hdr.token_start = 0;
      hdr.num_tokens = static_cast<uint32_t>(S);
      hdr.n_kv_heads = static_cast<uint16_t>(cfg.num_key_value_heads);
      hdr.head_dim = static_cast<uint16_t>(cfg.head_dim);
      hdr.dtype_bytes = wire_precision_dtype_bytes(spec.wire_precision);
      hdr.chunk_flags = make_quant_chunk_flags(spec.wire_precision, use_quant);
      hdr.kv_bytes = written_bytes;
      hdr.emit_timestamp_ns = monotonic_ns();

      const bool ok = (slot.commit(hdr) == TransportStatus::kOk);
      const auto s1 = std::chrono::steady_clock::now();
      out_send_ns += std::chrono::duration<double, std::nano>(s1 - s0).count();
      return ok;
    };

    // Helper: send final handoff frame (layer_id == L) carrying first_tok + first_logits.
    auto send_handoff_shm = [&](int32_t first_tok, const std::vector<float>& logits,
                                double& out_send_ns) -> bool {
      const auto s0 = std::chrono::steady_clock::now();
      PosixShmTransport::ZeroCopyWriteSlot slot;
      if (shm.acquire_write_slot(slot, std::chrono::milliseconds(15000)) != TransportStatus::kOk) {
        return false;
      }
      const size_t logit_bytes = logits.size() * sizeof(float);
      auto dst = slot.kv_payload_buffer();
      if (dst.size() < logit_bytes) {
        return false;
      }
      std::memcpy(dst.data(), logits.data(), logit_bytes);

      KvLayerChunkHeader hdr{};
      hdr.request_id = spec.request_id;
      hdr.layer_id = static_cast<uint32_t>(L);  // Sentinel: final prefill handoff
      hdr.num_layers = static_cast<uint32_t>(L);
      hdr.token_start = static_cast<uint32_t>(first_tok);
      hdr.num_tokens = static_cast<uint32_t>(S);
      hdr.dtype_bytes = sizeof(float);
      hdr.kv_bytes = logit_bytes;
      hdr.emit_timestamp_ns = monotonic_ns();

      const bool ok = (slot.commit(hdr, kFrameFlagFinalLayer) == TransportStatus::kOk);
      const auto s1 = std::chrono::steady_clock::now();
      out_send_ns += std::chrono::duration<double, std::nano>(s1 - s0).count();
      return ok;
    };

    // Async SHM sender thread for layer-wise pipelined mode.
    struct LayerTask {
      uint32_t layer_idx = 0;
      const float* k_ptr = nullptr;
      const float* v_ptr = nullptr;
    };
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<LayerTask> q;
    bool q_done = false;
    double async_send_ns = 0.0;
    std::atomic<bool> send_ok{true};
    std::thread sender_thread;

    if (spec.pipelined) {
      sender_thread = std::thread([&]() {
        while (true) {
          LayerTask task{};
          {
            std::unique_lock<std::mutex> lock(q_mu);
            q_cv.wait(lock, [&]() { return q_done || !q.empty(); });
            if (q.empty() && q_done) {
              break;
            }
            task = q.front();
            q.pop_front();
          }
          if (!send_kv_layer_shm(task.layer_idx, task.k_ptr, task.v_ptr, async_send_ns)) {
            send_ok.store(false, std::memory_order_release);
          }
        }
      });
    }

    m.start_ns = monotonic_ns();
    const auto wall_t0 = std::chrono::steady_clock::now();

    for (int64_t t = 0; t < S; ++t) {
      model_.embed_tokens().decode_row_to_f32(spec.prompt_tokens[static_cast<size_t>(t)],
                                              h.data() + t * H);
    }

    for (int64_t l = 0; l < L; ++l) {
      const auto& pl = layers_[static_cast<size_t>(l)];

      backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);

      float* k_dst = kv.k_at(l, 0);
      float* v_dst = kv.v_at(l, 0);
      linear_batch(norm_buf.data(), S, Q, H, pl.q_w, pl.q_b, q_buf.data());
      linear_batch(norm_buf.data(), S, KV, H, pl.k_w, pl.k_b, k_dst);
      linear_batch(norm_buf.data(), S, KV, H, pl.v_w, pl.v_b, v_dst);

      for (int64_t t = 0; t < S; ++t) {
        infercore::ops::apply_rope_inplace(q_buf.data() + t * Q, cfg.num_attention_heads,
                                           cfg.head_dim, t, cfg.rope_theta);
        infercore::ops::apply_rope_inplace(k_dst + t * KV, cfg.num_key_value_heads,
                                           cfg.head_dim, t, cfg.rope_theta);
      }

      // Layer l's K and V tensors are now finalized and immutable: stream them
      // immediately to Process D while layer l's FlashAttention, MLP, and layer l+1 compute!
      if (spec.pipelined) {
        {
          std::lock_guard<std::mutex> lock(q_mu);
          q.push_back(LayerTask{static_cast<uint32_t>(l), k_dst, v_dst});
        }
        q_cv.notify_one();
      }

      backend_.flash_attention_causal(q_buf.data(), kv.k_layer(l), kv.v_layer(l),
                                      attn_out.data(), /*seq_q=*/S, /*seq_kv=*/S,
                                      cfg.num_attention_heads, cfg.num_key_value_heads,
                                      cfg.head_dim, /*query_pos_offset=*/0);

      linear_batch(attn_out.data(), S, H, Q, pl.o_w, {}, proj_out.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];

      backend_.rms_norm(h.data(), pl.post_attn_norm.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);
      linear_batch(norm_buf.data(), S, I, H, pl.gate_w, {}, gate_buf.data());
      linear_batch(norm_buf.data(), S, I, H, pl.up_w, {}, up_buf.data());
      infercore::ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), S * I);
      linear_batch(gate_buf.data(), S, H, I, pl.down_w, {}, proj_out.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
    }

    // Final norm + LM head for last prompt token -> first generated token.
    const float* last_h = h.data() + (S - 1) * H;
    std::vector<float> last_norm(static_cast<size_t>(H));
    backend_.rms_norm(last_h, final_norm_.data(), last_norm.data(), 1, H, cfg.rms_norm_eps);
    std::vector<float> first_logits(static_cast<size_t>(lm_rows_));
    backend_.gemm_f32(last_norm.data(), lm_head_.data(), first_logits.data(), 1, lm_rows_, lm_cols_);
    m.first_token = infercore::Sampler::argmax(first_logits);

    const auto compute_t1 = std::chrono::steady_clock::now();
    m.compute_end_ns = monotonic_ns();

    double total_send_ns = 0.0;
    if (spec.pipelined) {
      {
        std::lock_guard<std::mutex> lock(q_mu);
        q_done = true;
      }
      q_cv.notify_one();
      sender_thread.join();
      total_send_ns = async_send_ns;
      double handoff_ns = 0.0;
      if (!send_handoff_shm(m.first_token, first_logits, handoff_ns)) {
        send_ok.store(false, std::memory_order_release);
      }
      total_send_ns += handoff_ns;
    } else {
      // Bulk post-prefill copy baseline: transmit all 28 layers sequentially after prefill!
      for (int64_t l = 0; l < L; ++l) {
        if (!send_kv_layer_shm(static_cast<uint32_t>(l), kv.k_at(l, 0), kv.v_at(l, 0),
                               total_send_ns)) {
          send_ok.store(false, std::memory_order_release);
          break;
        }
      }
      if (!send_handoff_shm(m.first_token, first_logits, total_send_ns)) {
        send_ok.store(false, std::memory_order_release);
      }
    }

    const auto wall_t1 = std::chrono::steady_clock::now();
    m.send_end_ns = monotonic_ns();

    m.prefill_compute_ms =
        std::chrono::duration<double, std::milli>(compute_t1 - wall_t0).count();
    m.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    m.cumulative_shm_send_ms = total_send_ns * 1e-6;
    m.exposed_transfer_ms = std::max(0.0, m.total_wall_ms - m.prefill_compute_ms);
    if (m.cumulative_shm_send_ms > 1e-6) {
      const double hidden = std::max(0.0, m.cumulative_shm_send_ms - m.exposed_transfer_ms);
      m.overlap_efficiency_pct =
          std::clamp(100.0 * hidden / m.cumulative_shm_send_ms, 0.0, 100.0);
      const double wire_bytes =
          static_cast<double>(m.total_kv_bytes + first_logits.size() * sizeof(float));
      m.shm_send_gbps = (wire_bytes / (m.cumulative_shm_send_ms * 1e-3)) / 1e9;
    }
    m.crc_errors = shm.stats().crc_errors;
    m.ok = send_ok.load(std::memory_order_acquire);
    return m;
  }

 private:
  struct PackedF32Layer {
    std::vector<float> input_norm;
    std::vector<float> post_attn_norm;
    std::vector<float> q_w, q_b;
    std::vector<float> k_w, k_b;
    std::vector<float> v_w, v_b;
    std::vector<float> o_w;
    std::vector<float> gate_w, up_w, down_w;
  };

  const infercore::TransformerModel& model_;
  infercore::ComputeBackend& backend_;
  double mmap_ms_ = 0.0;
  double pack_ms_ = 0.0;
  std::vector<PackedF32Layer> layers_;
  std::vector<float> final_norm_;
  std::vector<float> lm_head_;
  int64_t lm_rows_ = 0;
  int64_t lm_cols_ = 0;
};

// ============================================================================
// Process D: Decode Worker Hydrating ContiguousKVCache Live From POSIX SHM
// ============================================================================
inline DecodeMetrics run_decode_job_from_shm(const infercore::AcceleratedEngine& engine,
                                             const DisaggJobSpec& spec,
                                             PosixShmTransport& shm,
                                             double mmap_ms) {
  DecodeMetrics dm{};
  dm.request_id = spec.request_id;
  dm.pid = static_cast<int32_t>(::getpid());
  dm.mmap_ms = mmap_ms;
  dm.pack_ms = engine.pack_time_ms();

  const auto& cfg = engine.config();
  const int64_t L = cfg.num_hidden_layers;
  const int64_t S = static_cast<int64_t>(spec.prompt_tokens.size());
  const int64_t KV = cfg.kv_dim();
  const size_t half_elems = static_cast<size_t>(S * KV);
  const size_t half_bytes = half_elems * sizeof(float);

  infercore::ContiguousKVCache kv(cfg, S + spec.max_new_tokens + 2);
  std::vector<float> dequant_scratch;
  std::vector<uint8_t> seen(static_cast<size_t>(L), 0);
  int32_t first_token = -1;
  bool got_handoff = false;

  std::chrono::steady_clock::time_point rx_t0{};
  bool started_rx = false;

  // Receive all L KV layers + final handoff token/logits directly via zero-copy SHM.
  while (dm.layers_received < static_cast<uint32_t>(L) || !got_handoff) {
    PosixShmTransport::ZeroCopyReadSlot slot;
    const auto st = shm.acquire_read_slot(slot, std::chrono::milliseconds(30000));
    if (st != TransportStatus::kOk) {
      dm.crc_errors = shm.stats().crc_errors;
      dm.ok = false;
      return dm;
    }
    if (!started_rx) {
      started_rx = true;
      rx_t0 = std::chrono::steady_clock::now();
      dm.first_layer_recv_ns = monotonic_ns();
    }

    const auto& hdr = slot.meta();
    const auto payload = slot.kv_payload();

    if (hdr.request_id == spec.request_id && hdr.layer_id < static_cast<uint32_t>(L)) {
      if (seen[hdr.layer_id] == 0) {
        const WirePrecision prec = extract_wire_precision(hdr.chunk_flags);
        if (is_wire_quantized(hdr.chunk_flags) && prec != WirePrecision::kFP32) {
          dequant_scratch.resize(2u * half_elems);
          if (dequantize_kv_from_wire(payload, prec, dequant_scratch)) {
            std::memcpy(kv.k_at(hdr.layer_id, 0), dequant_scratch.data(), half_bytes);
            std::memcpy(kv.v_at(hdr.layer_id, 0), dequant_scratch.data() + half_elems, half_bytes);
            seen[hdr.layer_id] = 1;
            dm.layers_received += 1;
            dm.kv_bytes_received += payload.size();
          }
        } else if (payload.size() == 2u * half_bytes) {
          std::memcpy(kv.k_at(hdr.layer_id, 0), payload.data(), half_bytes);
          std::memcpy(kv.v_at(hdr.layer_id, 0), payload.data() + half_bytes, half_bytes);
          seen[hdr.layer_id] = 1;
          dm.layers_received += 1;
          dm.kv_bytes_received += payload.size();
        }
      }
    } else if (hdr.request_id == spec.request_id && hdr.layer_id == static_cast<uint32_t>(L)) {
      first_token = static_cast<int32_t>(hdr.token_start);
      const size_t n_floats = payload.size() / sizeof(float);
      dm.prefill_logits.resize(n_floats);
      if (n_floats > 0) {
        std::memcpy(dm.prefill_logits.data(), payload.data(), n_floats * sizeof(float));
      }
      got_handoff = true;
    }
    slot.release();
  }

  const auto rx_t1 = std::chrono::steady_clock::now();
  dm.last_layer_recv_ns = monotonic_ns();
  dm.kv_recv_wall_ms = std::chrono::duration<double, std::milli>(rx_t1 - rx_t0).count();

  // Zero prompt recomputation! Advance ContiguousKVCache directly to S and start decoding.
  kv.advance_to(S);
  dm.generated_tokens.push_back(first_token);

  int32_t cur_tok = first_token;
  int64_t pos = S;
  int32_t decode_steps = 0;
  std::vector<float> logits;

  const auto dec_t0 = std::chrono::steady_clock::now();
  for (int32_t step = 1; step < spec.max_new_tokens; ++step) {
    if (cur_tok == cfg.eos_token_id) {
      break;
    }
    const auto s0 = std::chrono::steady_clock::now();
    engine.forward_token(cur_tok, pos, kv, logits);
    const auto s1 = std::chrono::steady_clock::now();
    if (step == 1) {
      dm.first_decode_step_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
      dm.step1_logits = logits;
    }
    ++pos;
    ++decode_steps;
    cur_tok = infercore::Sampler::argmax(logits);
    dm.generated_tokens.push_back(cur_tok);
  }
  const auto dec_t1 = std::chrono::steady_clock::now();
  dm.decode_done_ns = monotonic_ns();
  dm.last_logits = std::move(logits);

  dm.decode_ms = std::chrono::duration<double, std::milli>(dec_t1 - dec_t0).count();
  dm.decode_tok_per_sec =
      (dm.decode_ms > 0.0 && decode_steps > 0)
          ? (static_cast<double>(decode_steps) * 1000.0 / dm.decode_ms)
          : 0.0;
  dm.crc_errors = shm.stats().crc_errors;
  dm.ok = (dm.layers_received == static_cast<uint32_t>(L)) && got_handoff && (dm.crc_errors == 0);
  return dm;
}

// ============================================================================
// IPC Serialization Helpers for Returning Process P & D Metrics Over Pipes
// ============================================================================
inline bool send_prefill_metrics(int fd, const PrefillMetrics& m) noexcept {
  return write_all_fd(fd, &m, sizeof(m));
}

inline bool recv_prefill_metrics(int fd, PrefillMetrics& m) noexcept {
  return read_all_fd(fd, &m, sizeof(m));
}

inline bool send_decode_metrics(int fd, const DecodeMetrics& d) noexcept {
  struct PodHeader {
    uint64_t request_id;
    int32_t pid;
    uint32_t layers_received;
    uint64_t kv_bytes_received;
    uint64_t crc_errors;
    uint8_t ok;
    double mmap_ms, pack_ms, kv_recv_wall_ms, first_decode_step_ms, decode_ms, decode_tok_per_sec;
    uint64_t first_layer_recv_ns, last_layer_recv_ns, decode_done_ns;
    uint64_t n_tokens, n_prefill_logits, n_step1_logits, n_last_logits;
  } h{
      d.request_id,       d.pid,                d.layers_received,    d.kv_bytes_received,
      d.crc_errors,       static_cast<uint8_t>(d.ok ? 1 : 0),
      d.mmap_ms,          d.pack_ms,            d.kv_recv_wall_ms,    d.first_decode_step_ms,
      d.decode_ms,        d.decode_tok_per_sec, d.first_layer_recv_ns, d.last_layer_recv_ns,
      d.decode_done_ns,   d.generated_tokens.size(), d.prefill_logits.size(),
      d.step1_logits.size(), d.last_logits.size(),
  };
  if (!write_all_fd(fd, &h, sizeof(h))) return false;
  if (!d.generated_tokens.empty() &&
      !write_all_fd(fd, d.generated_tokens.data(), d.generated_tokens.size() * sizeof(int32_t)))
    return false;
  if (!d.prefill_logits.empty() &&
      !write_all_fd(fd, d.prefill_logits.data(), d.prefill_logits.size() * sizeof(float)))
    return false;
  if (!d.step1_logits.empty() &&
      !write_all_fd(fd, d.step1_logits.data(), d.step1_logits.size() * sizeof(float)))
    return false;
  if (!d.last_logits.empty() &&
      !write_all_fd(fd, d.last_logits.data(), d.last_logits.size() * sizeof(float)))
    return false;
  return true;
}

inline bool recv_decode_metrics(int fd, DecodeMetrics& d) noexcept {
  struct PodHeader {
    uint64_t request_id;
    int32_t pid;
    uint32_t layers_received;
    uint64_t kv_bytes_received;
    uint64_t crc_errors;
    uint8_t ok;
    double mmap_ms, pack_ms, kv_recv_wall_ms, first_decode_step_ms, decode_ms, decode_tok_per_sec;
    uint64_t first_layer_recv_ns, last_layer_recv_ns, decode_done_ns;
    uint64_t n_tokens, n_prefill_logits, n_step1_logits, n_last_logits;
  } h{};
  if (!read_all_fd(fd, &h, sizeof(h))) return false;
  d.request_id = h.request_id;
  d.pid = h.pid;
  d.layers_received = h.layers_received;
  d.kv_bytes_received = h.kv_bytes_received;
  d.crc_errors = h.crc_errors;
  d.ok = (h.ok != 0);
  d.mmap_ms = h.mmap_ms;
  d.pack_ms = h.pack_ms;
  d.kv_recv_wall_ms = h.kv_recv_wall_ms;
  d.first_decode_step_ms = h.first_decode_step_ms;
  d.decode_ms = h.decode_ms;
  d.decode_tok_per_sec = h.decode_tok_per_sec;
  d.first_layer_recv_ns = h.first_layer_recv_ns;
  d.last_layer_recv_ns = h.last_layer_recv_ns;
  d.decode_done_ns = h.decode_done_ns;

  d.generated_tokens.resize(static_cast<size_t>(h.n_tokens));
  d.prefill_logits.resize(static_cast<size_t>(h.n_prefill_logits));
  d.step1_logits.resize(static_cast<size_t>(h.n_step1_logits));
  d.last_logits.resize(static_cast<size_t>(h.n_last_logits));

  if (!d.generated_tokens.empty() &&
      !read_all_fd(fd, d.generated_tokens.data(), d.generated_tokens.size() * sizeof(int32_t)))
    return false;
  if (!d.prefill_logits.empty() &&
      !read_all_fd(fd, d.prefill_logits.data(), d.prefill_logits.size() * sizeof(float)))
    return false;
  if (!d.step1_logits.empty() &&
      !read_all_fd(fd, d.step1_logits.data(), d.step1_logits.size() * sizeof(float)))
    return false;
  if (!d.last_logits.empty() &&
      !read_all_fd(fd, d.last_logits.data(), d.last_logits.size() * sizeof(float)))
    return false;
  return true;
}

// ============================================================================
// Single-Threaded Fork Orchestrator Spawning Real Process P & Process D
// ============================================================================
// MUST be invoked BEFORE calling Apple Accelerate / Metal / spawning threads in
// the parent process so macOS fork() safety invariants hold 100%.
struct TwoProcessSessionConfig {
  std::filesystem::path model_dir;            // Empty => use synthetic_cfg
  infercore::ModelConfig synthetic_cfg{};
  uint64_t synthetic_seed = 1337;
  infercore::WeightPrecision decode_precision = infercore::WeightPrecision::F32_AMX;
  uint32_t shm_slot_count = 32;
  uint32_t shm_slot_capacity = 1024u * 1024u;  // 1 MiB/slot (>= max KV layer or logit handoff)
  bool verify_crc = true;
};

inline std::vector<DisaggJobResult> run_two_process_disagg_session(
    const TwoProcessSessionConfig& cfg,
    const std::vector<DisaggJobSpec>& jobs) {
  std::vector<DisaggJobResult> results;
  if (jobs.empty()) {
    return results;
  }

  ShmTransportConfig scfg{};
  scfg.shm_name = make_unique_shm_name("e2e");
  scfg.slot_count = cfg.shm_slot_count;
  scfg.slot_capacity = cfg.shm_slot_capacity;
  scfg.verify_crc = cfg.verify_crc;

  auto shm_owner = PosixShmTransport::create(scfg);
  if (!shm_owner) {
    throw std::runtime_error("Failed to create PosixShmTransport for two-process E2E session");
  }

  int p_ready_pipe[2] = {-1, -1};
  int d_ready_pipe[2] = {-1, -1};
  int p_go_pipe[2] = {-1, -1};
  int d_go_pipe[2] = {-1, -1};
  int p_res_pipe[2] = {-1, -1};
  int d_res_pipe[2] = {-1, -1};
  if (::pipe(p_ready_pipe) != 0 || ::pipe(d_ready_pipe) != 0 ||
      ::pipe(p_go_pipe) != 0 || ::pipe(d_go_pipe) != 0 ||
      ::pipe(p_res_pipe) != 0 || ::pipe(d_res_pipe) != 0) {
    throw std::runtime_error("pipe() failed in two-process E2E orchestrator");
  }

  auto load_model = [&](double& out_mmap_ms) -> infercore::TransformerModel {
    const auto t0 = std::chrono::steady_clock::now();
    auto mdl = cfg.model_dir.empty()
                   ? infercore::TransformerModel::create_synthetic(cfg.synthetic_cfg,
                                                                   cfg.synthetic_seed,
                                                                   infercore::DType::F32)
                   : infercore::TransformerModel::load_from_directory(cfg.model_dir);
    out_mmap_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    return mdl;
  };

  // --- Fork Process P (Prefill Worker) ---
  const pid_t pid_p = ::fork();
  if (pid_p == 0) {
    ::close(p_ready_pipe[0]);
    ::close(p_go_pipe[1]);
    ::close(p_res_pipe[0]);
    ::close(d_ready_pipe[0]);
    ::close(d_ready_pipe[1]);
    ::close(d_go_pipe[0]);
    ::close(d_go_pipe[1]);
    ::close(d_res_pipe[0]);
    ::close(d_res_pipe[1]);

    try {
      double mmap_ms = 0.0;
      auto model = load_model(mmap_ms);
      auto backend = infercore::create_cpu_backend();
      LayerwisePrefillWorker prefill_worker(model, *backend, mmap_ms);
      auto shm = PosixShmTransport::attach(scfg.shm_name, cfg.verify_crc);
      if (!shm) _exit(2);

      const uint8_t ready_byte = 1;
      (void)write_all_fd(p_ready_pipe[1], &ready_byte, 1);

      for (const auto& job : jobs) {
        uint8_t go = 0;
        if (!read_all_fd(p_go_pipe[0], &go, 1)) break;
        const auto pm = prefill_worker.run_job(job, *shm);
        if (!send_prefill_metrics(p_res_pipe[1], pm)) _exit(3);
      }
      _exit(0);
    } catch (...) {
      _exit(4);
    }
  }

  // --- Fork Process D (Decode Worker) ---
  const pid_t pid_d = ::fork();
  if (pid_d == 0) {
    ::close(d_ready_pipe[0]);
    ::close(d_go_pipe[1]);
    ::close(d_res_pipe[0]);
    ::close(p_ready_pipe[0]);
    ::close(p_ready_pipe[1]);
    ::close(p_go_pipe[0]);
    ::close(p_go_pipe[1]);
    ::close(p_res_pipe[0]);
    ::close(p_res_pipe[1]);

    try {
      double mmap_ms = 0.0;
      auto model = load_model(mmap_ms);
      auto backend = infercore::create_cpu_backend();
      infercore::AcceleratedEngine decode_engine(model, *backend, cfg.decode_precision);
      auto shm = PosixShmTransport::attach(scfg.shm_name, cfg.verify_crc);
      if (!shm) _exit(2);

      const uint8_t ready_byte = 1;
      (void)write_all_fd(d_ready_pipe[1], &ready_byte, 1);

      for (const auto& job : jobs) {
        uint8_t go = 0;
        if (!read_all_fd(d_go_pipe[0], &go, 1)) break;
        const auto dm = run_decode_job_from_shm(decode_engine, job, *shm, mmap_ms);
        if (!send_decode_metrics(d_res_pipe[1], dm)) _exit(3);
      }
      _exit(0);
    } catch (...) {
      _exit(4);
    }
  }

  // --- Parent Coordinator ---
  ::close(p_ready_pipe[1]);
  ::close(d_ready_pipe[1]);
  ::close(p_go_pipe[0]);
  ::close(d_go_pipe[0]);
  ::close(p_res_pipe[1]);
  ::close(d_res_pipe[1]);

  uint8_t r_p = 0, r_d = 0;
  const bool both_ready =
      read_all_fd(p_ready_pipe[0], &r_p, 1) && read_all_fd(d_ready_pipe[0], &r_d, 1);

  if (both_ready) {
    results.reserve(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
      const uint8_t go = 1;
      // Release Decode worker first so it is actively awaiting Layer 0 on SHM.
      (void)write_all_fd(d_go_pipe[1], &go, 1);
      (void)write_all_fd(p_go_pipe[1], &go, 1);

      DisaggJobResult jr{};
      const bool p_ok = recv_prefill_metrics(p_res_pipe[0], jr.prefill);
      const bool d_ok = recv_decode_metrics(d_res_pipe[0], jr.decode);
      if (p_ok && d_ok && jr.decode.last_layer_recv_ns >= jr.prefill.start_ns) {
        jr.e2e_ttft_ms =
            static_cast<double>(jr.decode.last_layer_recv_ns - jr.prefill.start_ns) * 1e-6;
        jr.e2e_total_ms =
            static_cast<double>(jr.decode.decode_done_ns - jr.prefill.start_ns) * 1e-6;
      }
      results.push_back(std::move(jr));
    }
  }

  ::close(p_ready_pipe[0]);
  ::close(d_ready_pipe[0]);
  ::close(p_go_pipe[1]);
  ::close(d_go_pipe[1]);
  ::close(p_res_pipe[0]);
  ::close(d_res_pipe[0]);

  int st_p = 0, st_d = 0;
  (void)::waitpid(pid_p, &st_p, 0);
  (void)::waitpid(pid_d, &st_d, 0);
  return results;
}

// ============================================================================
// Single-Process Colocated infercore Reference (for Bit-Exact Verification)
// ============================================================================
struct ColocatedRefResult {
  std::vector<int32_t> generated_tokens;
  std::vector<float> prefill_logits;
  std::vector<float> step1_logits;
  std::vector<float> last_logits;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  double decode_tok_per_sec = 0.0;
};

inline ColocatedRefResult run_colocated_reference(const infercore::AcceleratedEngine& engine,
                                                  const DisaggJobSpec& spec) {
  ColocatedRefResult r{};
  const auto& cfg = engine.config();
  const int64_t S = static_cast<int64_t>(spec.prompt_tokens.size());
  infercore::ContiguousKVCache kv(cfg, S + spec.max_new_tokens + 2);

  const auto t0 = std::chrono::steady_clock::now();
  engine.forward_prefill(spec.prompt_tokens, 0, kv, r.prefill_logits);
  const auto t1 = std::chrono::steady_clock::now();
  r.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  int32_t cur_tok = infercore::Sampler::argmax(r.prefill_logits);
  r.generated_tokens.push_back(cur_tok);

  std::vector<float> logits;
  int64_t pos = S;
  int32_t decode_steps = 0;
  const auto d0 = std::chrono::steady_clock::now();
  for (int32_t step = 1; step < spec.max_new_tokens; ++step) {
    if (cur_tok == cfg.eos_token_id) break;
    engine.forward_token(cur_tok, pos, kv, logits);
    if (step == 1) {
      r.step1_logits = logits;
    }
    ++pos;
    ++decode_steps;
    cur_tok = infercore::Sampler::argmax(logits);
    r.generated_tokens.push_back(cur_tok);
  }
  const auto d1 = std::chrono::steady_clock::now();
  r.last_logits = std::move(logits);
  r.decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
  r.total_ms = std::chrono::duration<double, std::milli>(d1 - t0).count();
  r.decode_tok_per_sec =
      (r.decode_ms > 0.0 && decode_steps > 0)
          ? (static_cast<double>(decode_steps) * 1000.0 / r.decode_ms)
          : 0.0;
  return r;
}

inline double max_abs_diff(std::span<const float> a, std::span<const float> b) noexcept {
  if (a.size() != b.size() || a.empty()) return 1e9;
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return mx;
}

}  // namespace kvmesh::e2e
