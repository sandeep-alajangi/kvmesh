#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kvmesh {

// ============================================================================
// Chaos & Fault-Injection Harness Reports
// ============================================================================
struct WorkerKillMigrationReport {
  uint32_t total_requests = 0;
  uint32_t completed_requests = 0;
  uint32_t lost_responses = 0;
  uint32_t migrated_requests = 0;
  uint64_t total_tokens_emitted = 0;
  uint64_t expected_tokens = 0;
  double avg_migration_ms = 0.0;
  double max_migration_ms = 0.0;
  bool bit_exact_kv_restored = false;
};

struct StragglerChaosReport {
  double straggler_slowdown_factor = 3.0;
  double rr_p99_ms = 0.0;
  double locality_p99_ms = 0.0;
  uint32_t rr_requests_to_straggler = 0;
  uint32_t locality_requests_to_straggler = 0;
  uint64_t locality_hotspot_sheds = 0;
};

struct InterconnectThrottleReport {
  uint32_t total_requests = 0;
  uint32_t healthy_pipelined_count = 0;
  uint32_t throttled_fallback_count = 0;
  double healthy_avg_ttft_ms = 0.0;
  double throttled_fallback_avg_ttft_ms = 0.0;
  double throttled_without_fallback_est_ms = 0.0;
};

// Fault 1: Live worker-kill mid-stream migration with zero lost responses.
WorkerKillMigrationReport run_worker_kill_migration_chaos(uint32_t num_streams = 16,
                                                          uint32_t tokens_per_stream = 32);

// Fault 2: 3x straggler delay injection comparing RoundRobin vs PrefixLocality.
StragglerChaosReport run_straggler_injection_chaos(uint32_t num_requests = 120,
                                                   double slowdown_factor = 3.0);

// Fault 3: Interconnect bandwidth throttling triggering automatic colocated fallback.
InterconnectThrottleReport run_interconnect_throttle_chaos(uint32_t healthy_reqs = 4,
                                                           uint32_t throttled_reqs = 6);

}  // namespace kvmesh
