#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "kvmesh/lineage_sidecar.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/prefix_router.hpp"
#include "kvmesh/tiered_kv_store.hpp"

namespace kvmesh {

// ============================================================================
// Worker Integration Adapter for `infercore` (or any Paged-KV Inference Engine)
// ============================================================================
// Defines a clean, zero-dependency ABI boundary between a local single-node
// inference engine (e.g., `infercore` executing Qwen2.5 / Llama-3 prefill and
// paged-attention decode) and `kvmesh`'s distributed disaggregated mesh.
//
// Responsibilities:
//   1. Exposes per-layer prefill KV export hooks for layer-wise P->D streaming.
//   2. Imports received KV layer tensors into the local paged KV cache on Decode.
//   3. Bridges block-level prefix hashes with DistributedRadixDirectory & TieredKvStore.
//   4. Emits 64B lock-free LineageEvents to the out-of-process telemetry sidecar.
struct WorkerRuntimeSpec {
  uint32_t worker_id = 0;
  WorkerRole role = WorkerRole::kPrefill;
  ModelKvGeometry geometry = ModelKvGeometry::qwen2_5_1_5b();
  uint32_t page_block_tokens = 16;
};

struct PrefillExecutionRequest {
  uint64_t request_id = 0;
  std::vector<uint32_t> token_ids;
  double ttft_budget_ms = 200.0;
  uint64_t now_ms = 0;
};

class IInferCoreEngine {
 public:
  virtual ~IInferCoreEngine() = default;

  virtual const ModelKvGeometry& geometry() const noexcept = 0;

  // Executes prefill for layer `layer_id` over `uncached_tokens` and writes the
  // contiguous K+V slice for `[0 .. total_tokens)` into `out_kv_slice`.
  virtual void run_prefill_layer(uint64_t request_id,
                                 uint32_t layer_id,
                                 std::span<const uint32_t> token_ids,
                                 uint32_t cached_prefix_tokens,
                                 std::span<uint8_t> out_kv_slice) = 0;

  // Imports a received KV layer tensor on a Decode worker into its paged KV pool.
  virtual bool import_decode_kv_layer(uint64_t request_id,
                                      uint32_t layer_id,
                                      std::span<const uint8_t> kv_slice) = 0;

  // Reports current GPU KV occupancy [0.0, 1.0] and active decode queue depth.
  virtual double kv_utilization() const noexcept = 0;
  virtual uint32_t active_sequences() const noexcept = 0;
};

// Bridges an IInferCoreEngine instance into a kvmesh Prefill/Decode mesh node.
class InferCoreMeshWorkerAdapter {
 public:
  InferCoreMeshWorkerAdapter(WorkerRuntimeSpec spec,
                             IInferCoreEngine& engine,
                             PipelinedTransferEngine* transfer_engine,
                             DistributedRadixDirectory* directory,
                             TieredKvStore* tiered_store,
                             TelemetrySidecarClient* sidecar = nullptr)
      : spec_(spec),
        engine_(engine),
        transfer_engine_(transfer_engine),
        directory_(directory),
        tiered_store_(tiered_store),
        sidecar_(sidecar) {}

  // Prefill node entry point: computes uncached layers via `infercore`, streams
  // each completed layer asynchronously to the paired Decode worker, updates the
  // DistributedRadixDirectory, and emits lock-free lineage telemetry.
  TransferExecutionReport handle_prefill(const PrefillExecutionRequest& req,
                                         uint32_t cached_prefix_tokens = 0) {
    TransferRequestSpec tspec{};
    tspec.request_id = req.request_id;
    tspec.geometry = spec_.geometry;
    tspec.prompt_tokens = static_cast<uint32_t>(req.token_ids.size());
    tspec.ttft_budget_ms = req.ttft_budget_ms;
    tspec.mode = TransferMode::kLayerWisePipelined;

    auto compute_cb = [&](uint32_t layer_id, std::span<uint8_t> dst_kv) {
      engine_.run_prefill_layer(req.request_id, layer_id, req.token_ids,
                                cached_prefix_tokens, dst_kv);
    };

    TransferExecutionReport rep{};
    if (transfer_engine_ != nullptr) {
      rep = transfer_engine_->execute(tspec, compute_cb);
    }

    const auto block_hashes =
        compute_prefix_block_hashes(req.token_ids, spec_.page_block_tokens);
    if (directory_ != nullptr && !block_hashes.empty()) {
      directory_->insert_prefix(spec_.worker_id, block_hashes, req.now_ms);
    }

    if (sidecar_ != nullptr) {
      LineageEvent ev{};
      ev.timestamp_ns = req.now_ms * 1000000ULL;
      ev.duration_ns = static_cast<uint64_t>(rep.total_wall_ms * 1e6);
      ev.request_id = req.request_id;
      ev.prefix_hash = block_hashes.empty() ? 0ULL : block_hashes.front();
      ev.bytes_moved = rep.total_kv_bytes;
      ev.worker_id = spec_.worker_id;
      ev.matched_tokens = cached_prefix_tokens;
      ev.prompt_tokens = static_cast<uint32_t>(req.token_ids.size());
      ev.event_type = static_cast<uint16_t>(
          rep.fell_back_to_colocated ? LineageEventType::kFallbackColocated
                                     : LineageEventType::kKvTransfer);
      ev.tier = static_cast<uint8_t>(KvTier::kTier0Device);
      ev.flags = (rep.total_wall_ms <= req.ttft_budget_ms) ? kLineageFlagSloMet
                                                           : kLineageFlagSloViolated;
      (void)sidecar_->emit(ev);
    }
    return rep;
  }

  // Decode node entry point: receives all layers of `request_id` over `transport`
  // and imports them directly into the local `infercore` paged KV pool.
  TransportStatus handle_decode_ingest(IKvTransport& transport,
                                       uint64_t request_id,
                                       std::chrono::milliseconds timeout) {
    DecodeTransferReceiver rx(transport);
    ReceivedRequestKv received{};
    const TransportStatus st =
        rx.receive_request(request_id, spec_.geometry.num_layers, received, timeout);
    if (st != TransportStatus::kOk) {
      return st;
    }
    for (uint32_t l = 0; l < received.expected_layers; ++l) {
      if (!engine_.import_decode_kv_layer(request_id, l, received.layer_blobs[l])) {
        return TransportStatus::kBufferTooSmall;
      }
      if (tiered_store_ != nullptr && !received.layer_blobs[l].empty() &&
          received.layer_blobs[l].size() <= 64 * 1024) {
        const uint64_t key = (request_id << 16) ^ l;
        (void)tiered_store_->put(key, received.layer_blobs[l]);
      }
    }
    return TransportStatus::kOk;
  }

  [[nodiscard]] WorkerLoadState build_load_state(uint64_t now_ms,
                                                 double est_queue_wait_ms,
                                                 double prefill_tok_per_ms) const noexcept {
    WorkerLoadState st{};
    st.worker_id = spec_.worker_id;
    st.role = spec_.role;
    st.healthy = true;
    st.active_queue_depth = engine_.active_sequences();
    st.estimated_queue_wait_ms = est_queue_wait_ms;
    st.kv_cache_utilization = engine_.kv_utilization();
    st.prefill_tokens_per_ms = prefill_tok_per_ms;
    st.last_heartbeat_ms = now_ms;
    return st;
  }

 private:
  WorkerRuntimeSpec spec_;
  IInferCoreEngine& engine_;
  PipelinedTransferEngine* transfer_engine_ = nullptr;
  DistributedRadixDirectory* directory_ = nullptr;
  TieredKvStore* tiered_store_ = nullptr;
  TelemetrySidecarClient* sidecar_ = nullptr;
};

}  // namespace kvmesh
