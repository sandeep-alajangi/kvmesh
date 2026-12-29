#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kvmesh/goodput_tuner.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/prefix_router.hpp"

namespace kvmesh {

// ============================================================================
// Roofline-Calibrated GPU Hardware & Workload Profile
// ============================================================================
struct GpuHardwareSpec {
  std::string name = "H100-80GB-SXM5";
  double peak_bf16_flops = 989e12;       // 989 TFLOP/s dense BF16
  double prefill_mfu = 0.48;             // Sustained prefill MFU (~475 TF/s)
  double hbm_bandwidth_bps = 3.35e12;    // 3.35 TB/s HBM3
  double hbm_kv_capacity_gb = 48.0;      // Free HBM for KV after weights & activations
  double p2d_link_gbps = 50.0;           // 400 Gbps InfiniBand / RoCE = 50 GB/s
  double gpu_hourly_cost_usd = 4.00;
  double kernel_launch_ms = 0.08;
};

struct ModelServingSpec {
  std::string name = "Llama-3-8B-BF16";
  ModelKvGeometry kv_geometry = ModelKvGeometry::llama3_8b();
  uint32_t d_model = 4096;
  double active_params = 8.03e9;
  double weight_bytes = 16.06e9;  // BF16 weights on 1 GPU
};

enum class ClusterMode : uint8_t {
  kColocated = 0,
  kDisaggregated = 1,
};

enum class RoutingPolicy : uint8_t {
  kRoundRobin = 0,
  kPowerOfTwoChoices = 1,
  kPrefixLocality = 2,
};

struct WorkloadTraceConfig {
  uint32_t num_requests = 4000;
  double arrival_rps = 160.0;
  uint32_t num_shared_system_prompts = 32;
  double zipf_skew = 1.15;             // Heavy-tailed agentic prefix reuse
  uint32_t system_prompt_tokens = 2048;
  uint32_t user_turn_tokens_min = 128;
  uint32_t user_turn_tokens_max = 512;
  uint32_t max_turns_per_session = 5;
  uint32_t output_tokens_min = 96;
  uint32_t output_tokens_max = 256;
  uint64_t seed = 20260427ULL;
};

struct SimulatedRequest {
  uint64_t request_id = 0;
  double arrival_ms = 0.0;
  uint32_t prompt_tokens = 0;
  uint32_t output_tokens = 0;
  uint32_t session_id = 0;
  uint32_t turn_index = 0;
  std::vector<uint64_t> prefix_block_hashes;
};

struct ClusterSimConfig {
  uint32_t total_gpus = 64;
  uint32_t prefill_gpus = 24;   // Used in kDisaggregated mode
  uint32_t decode_gpus = 40;    // Used in kDisaggregated mode
  ClusterMode mode = ClusterMode::kDisaggregated;
  RoutingPolicy routing = RoutingPolicy::kPrefixLocality;
  bool enable_pipelined_transfer = true;

  double ttft_slo_ms = 250.0;
  double tpot_slo_ms = 35.0;

  GpuHardwareSpec gpu{};
  ModelServingSpec model{};
  PrefixLocalityConfig locality_cfg{};
  RadixDirectoryConfig dir_cfg{};
};

struct ClusterSimResult {
  uint32_t total_gpus = 0;
  uint32_t prefill_gpus = 0;
  uint32_t decode_gpus = 0;
  ClusterMode mode = ClusterMode::kDisaggregated;
  RoutingPolicy routing = RoutingPolicy::kPrefixLocality;

  uint32_t completed_requests = 0;
  uint32_t slo_met_requests = 0;
  double sim_duration_s = 0.0;

  double achieved_rps = 0.0;
  double goodput_rps = 0.0;
  double slo_attainment_pct = 0.0;
  double goodput_per_gpu_dollar = 0.0;

  double ttft_p50_ms = 0.0;
  double ttft_p99_ms = 0.0;
  double tpot_p50_ms = 0.0;
  double tpot_p99_ms = 0.0;

  double prefix_cache_hit_rate = 0.0;
  double avg_prefill_util = 0.0;
  double avg_decode_util = 0.0;
  uint64_t hotspot_sheds = 0;
};

// Generates a deterministic skewed multi-turn agentic request trace.
std::vector<SimulatedRequest> generate_agentic_trace(const WorkloadTraceConfig& cfg);

// Runs a roofline-calibrated discrete-event simulation over `trace`.
ClusterSimResult run_cluster_simulation(const ClusterSimConfig& cfg,
                                        const std::vector<SimulatedRequest>& trace);

}  // namespace kvmesh
