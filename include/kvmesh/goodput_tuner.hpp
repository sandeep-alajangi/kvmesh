#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kvmesh {

// ============================================================================
// Closed-Loop Goodput-per-GPU-$ Auto-Tuner
// ============================================================================
// Objective: maximize SLO-compliant throughput per unit compute cost:
//   Goodput_per_GPU_$ = goodput_rps / (total_gpus * gpu_hourly_cost_usd / 3600)
//
// Controls two levers using metrics aggregated by LineageSidecarCollector:
//   1. Prefill:Decode replica split (N_P : N_D) under a fixed GPU fleet budget,
//      with deadband hysteresis and cooldown to prevent oscillation.
//   2. 3-tier KV cache demotion watermarks (Tier 0 Device / Tier 1 Host RAM)
//      to balance prefix hit retention against OOM/eviction stalls.
struct TunerConfig {
  uint32_t min_prefill_replicas = 1;
  uint32_t min_decode_replicas = 1;
  uint32_t max_replica_shift_per_step = 4;
  uint64_t ratio_cooldown_ms = 5000;

  double util_deadband = 0.12;          // Ignore |P_util - D_util| smaller than 12%
  double headroom_ratio = 0.85;         // Require opposite pool < 85% of SLO to borrow GPUs
  double gpu_hourly_cost_usd = 4.00;    // Reference H100/H200 cloud hourly rate ($/GPU-hr)

  double min_tier0_watermark = 0.72;
  double max_tier0_watermark = 0.94;
  double min_tier1_watermark = 0.75;
  double max_tier1_watermark = 0.95;
};

struct ClusterTelemetryWindow {
  uint64_t now_ms = 0;
  uint32_t prefill_replicas = 1;
  uint32_t decode_replicas = 1;

  double total_rps = 0.0;
  double goodput_rps = 0.0;       // Requests meeting BOTH TTFT and TPOT SLOs
  double p99_ttft_ms = 0.0;
  double ttft_slo_ms = 200.0;
  double p99_tpot_ms = 0.0;
  double tpot_slo_ms = 40.0;

  double prefill_util = 0.0;      // [0, 1]
  double decode_util = 0.0;       // [0, 1]

  double tier0_kv_util = 0.0;     // [0, 1]
  double tier1_kv_util = 0.0;     // [0, 1]
  double tier0_eviction_rate = 0.0;  // Evictions / sec normalized [0, 1+]
  double remote_tier_hit_rate = 0.0; // Fraction of hits served from Tier 1/2
};

struct TunerAction {
  uint32_t target_prefill_replicas = 1;
  uint32_t target_decode_replicas = 1;
  bool ratio_changed = false;

  double target_tier0_watermark = 0.90;
  double target_tier1_watermark = 0.90;
  bool watermarks_changed = false;

  double goodput_per_gpu_dollar = 0.0;
  std::string rationale;
};

class GoodputAutoTuner {
 public:
  explicit GoodputAutoTuner(TunerConfig cfg = {});

  TunerAction step(const ClusterTelemetryWindow& w);

  [[nodiscard]] double current_tier0_watermark() const noexcept { return tier0_wm_; }
  [[nodiscard]] double current_tier1_watermark() const noexcept { return tier1_wm_; }
  [[nodiscard]] uint64_t total_ratio_adjustments() const noexcept { return ratio_adjustments_; }
  [[nodiscard]] const std::vector<TunerAction>& history() const noexcept { return history_; }

  static double compute_goodput_per_gpu_dollar(double goodput_rps,
                                               uint32_t total_gpus,
                                               double gpu_hourly_cost_usd) noexcept;

 private:
  TunerConfig cfg_;
  double tier0_wm_ = 0.90;
  double tier1_wm_ = 0.90;
  uint64_t last_ratio_change_ms_ = 0;
  bool has_changed_ratio_ = false;
  uint64_t ratio_adjustments_ = 0;
  std::vector<TunerAction> history_;
};

}  // namespace kvmesh
