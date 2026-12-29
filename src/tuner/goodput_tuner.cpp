#include "kvmesh/goodput_tuner.hpp"

#include <algorithm>
#include <cmath>

namespace kvmesh {

GoodputAutoTuner::GoodputAutoTuner(TunerConfig cfg) : cfg_(cfg) {}

double GoodputAutoTuner::compute_goodput_per_gpu_dollar(double goodput_rps,
                                                        uint32_t total_gpus,
                                                        double gpu_hourly_cost_usd) noexcept {
  if (total_gpus == 0 || gpu_hourly_cost_usd <= 0.0) {
    return 0.0;
  }
  const double dollars_per_sec =
      (static_cast<double>(total_gpus) * gpu_hourly_cost_usd) / 3600.0;
  return goodput_rps / dollars_per_sec;
}

TunerAction GoodputAutoTuner::step(const ClusterTelemetryWindow& w) {
  TunerAction act{};
  const uint32_t total_gpus = w.prefill_replicas + w.decode_replicas;
  act.target_prefill_replicas = w.prefill_replicas;
  act.target_decode_replicas = w.decode_replicas;
  act.target_tier0_watermark = tier0_wm_;
  act.target_tier1_watermark = tier1_wm_;
  act.goodput_per_gpu_dollar =
      compute_goodput_per_gpu_dollar(w.goodput_rps, total_gpus, cfg_.gpu_hourly_cost_usd);

  const bool cooldown_ready =
      !has_changed_ratio_ ||
      (w.now_ms >= last_ratio_change_ms_ + cfg_.ratio_cooldown_ms);

  const bool ttft_violated = (w.ttft_slo_ms > 0.0) && (w.p99_ttft_ms > w.ttft_slo_ms);
  const bool tpot_violated = (w.tpot_slo_ms > 0.0) && (w.p99_tpot_ms > w.tpot_slo_ms);
  const bool decode_has_headroom =
      (w.tpot_slo_ms <= 0.0) || (w.p99_tpot_ms < w.tpot_slo_ms * cfg_.headroom_ratio);
  const bool prefill_has_headroom =
      (w.ttft_slo_ms <= 0.0) || (w.p99_ttft_ms < w.ttft_slo_ms * cfg_.headroom_ratio);

  const double util_diff = w.prefill_util - w.decode_util;

  // --------------------------------------------------------------------------
  // 1. P:D Replica Ratio Control (with hysteresis deadband & cooldown)
  // --------------------------------------------------------------------------
  if (cooldown_ready && total_gpus > cfg_.min_prefill_replicas + cfg_.min_decode_replicas) {
    int32_t delta_prefill = 0;

    if (ttft_violated && !tpot_violated) {
      if (decode_has_headroom) {
        const double overshoot = (w.p99_ttft_ms - w.ttft_slo_ms) / std::max(w.ttft_slo_ms, 1.0);
        const int32_t raw_step =
            std::max<int32_t>(1, static_cast<int32_t>(std::ceil(overshoot * 2.0)));
        delta_prefill = std::min<int32_t>(
            raw_step, static_cast<int32_t>(cfg_.max_replica_shift_per_step));
        act.rationale = "shift_D_to_P: ttft_slo_violated";
      } else {
        act.rationale = "hold_ratio: donor_decode_lacks_headroom";
      }
    } else if (tpot_violated && !ttft_violated) {
      if (prefill_has_headroom) {
        const double overshoot = (w.p99_tpot_ms - w.tpot_slo_ms) / std::max(w.tpot_slo_ms, 1.0);
        const int32_t raw_step =
            std::max<int32_t>(1, static_cast<int32_t>(std::ceil(overshoot * 2.0)));
        delta_prefill = -std::min<int32_t>(
            raw_step, static_cast<int32_t>(cfg_.max_replica_shift_per_step));
        act.rationale = "shift_P_to_D: tpot_slo_violated";
      } else {
        act.rationale = "hold_ratio: donor_prefill_lacks_headroom";
      }
    } else if (util_diff > cfg_.util_deadband && decode_has_headroom) {
      delta_prefill = 1;
      act.rationale = "shift_D_to_P: prefill_util_imbalance";
    } else if (util_diff < -cfg_.util_deadband && prefill_has_headroom) {
      delta_prefill = -1;
      act.rationale = "shift_P_to_D: decode_util_imbalance";
    } else {
      act.rationale = "hold_ratio: within_deadband_and_slo";
    }

    if (delta_prefill != 0) {
      const int32_t min_p = static_cast<int32_t>(cfg_.min_prefill_replicas);
      const int32_t max_p =
          static_cast<int32_t>(total_gpus - cfg_.min_decode_replicas);
      const int32_t next_p = std::clamp(
          static_cast<int32_t>(w.prefill_replicas) + delta_prefill, min_p, max_p);
      if (static_cast<uint32_t>(next_p) != w.prefill_replicas) {
        act.target_prefill_replicas = static_cast<uint32_t>(next_p);
        act.target_decode_replicas = total_gpus - act.target_prefill_replicas;
        act.ratio_changed = true;
        last_ratio_change_ms_ = w.now_ms;
        has_changed_ratio_ = true;
        ++ratio_adjustments_;
      }
    }
  } else {
    act.rationale = "hold_ratio: cooldown_active";
  }

  // --------------------------------------------------------------------------
  // 2. 3-Tier KV Watermark Control
  // --------------------------------------------------------------------------
  double next_t0 = tier0_wm_;
  double next_t1 = tier1_wm_;

  if (w.tier0_kv_util > 0.88 || w.tier0_eviction_rate > 0.25) {
    // Proactively lower Tier 0 watermark so background demotion opens HBM headroom.
    next_t0 = std::max(cfg_.min_tier0_watermark, tier0_wm_ - 0.04);
  } else if (w.tier0_kv_util < 0.70 && w.remote_tier_hit_rate > 0.15) {
    // Plenty of Tier 0 headroom while traffic hits Tier 1/2 -> retain more hot KV in Tier 0.
    next_t0 = std::min(cfg_.max_tier0_watermark, tier0_wm_ + 0.03);
  }

  if (w.tier1_kv_util > 0.90) {
    next_t1 = std::max(cfg_.min_tier1_watermark, tier1_wm_ - 0.04);
  } else if (w.tier1_kv_util < 0.65 && w.remote_tier_hit_rate > 0.20) {
    next_t1 = std::min(cfg_.max_tier1_watermark, tier1_wm_ + 0.03);
  }

  if (std::fabs(next_t0 - tier0_wm_) > 1e-4 || std::fabs(next_t1 - tier1_wm_) > 1e-4) {
    tier0_wm_ = next_t0;
    tier1_wm_ = next_t1;
    act.target_tier0_watermark = tier0_wm_;
    act.target_tier1_watermark = tier1_wm_;
    act.watermarks_changed = true;
  }

  history_.push_back(act);
  return act;
}

}  // namespace kvmesh
