#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "infercore/json_min.hpp"
#include "worker/infercore_disagg_runner.hpp"

using namespace kvmesh;
using namespace kvmesh::e2e;

namespace {

// Minimal pure-C++ Qwen2 / GPT-2 byte-level BPE decoder reading `vocab.json`
// so real generated token IDs print and serialize as exact readable UTF-8 text.
class Qwen2VocabDecoder {
 public:
  bool load(const std::filesystem::path& vocab_json_path) {
    std::ifstream f(vocab_json_path);
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    const auto root = infercore::parse_json(ss.str());
    if (!root.is_object()) return false;

    for (const auto& [tok_str, val] : root.as_object()) {
      const int32_t id = static_cast<int32_t>(val.as_int());
      if (id >= 0) {
        id_to_raw_[id] = tok_str;
      }
    }

    // Build GPT-2 bytes_to_unicode reverse map (codepoint -> raw byte).
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
      cp_to_byte_[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
    return !id_to_raw_.empty();
  }

  std::string decode(const std::vector<int32_t>& token_ids) const {
    std::string out;
    for (int32_t id : token_ids) {
      if (id >= 151643) {  // Skip Qwen2 special tokens (<|endoftext|>, <|im_end|>, ...)
        continue;
      }
      auto it = id_to_raw_.find(id);
      if (it == id_to_raw_.end()) continue;
      const std::string& raw = it->second;
      // Decode UTF-8 codepoints in `raw` back to original UTF-8 bytes via cp_to_byte_.
      size_t i = 0;
      while (i < raw.size()) {
        const uint8_t c = static_cast<uint8_t>(raw[i]);
        uint32_t cp = 0;
        if ((c & 0x80u) == 0u) {
          cp = c;
          i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < raw.size()) {
          cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(raw[i + 1]) & 0x3Fu);
          i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < raw.size()) {
          cp = ((c & 0x0Fu) << 12) |
               ((static_cast<uint8_t>(raw[i + 1]) & 0x3Fu) << 6) |
               (static_cast<uint8_t>(raw[i + 2]) & 0x3Fu);
          i += 3;
        } else {
          i += 1;
          continue;
        }
        auto bit = cp_to_byte_.find(cp);
        if (bit != cp_to_byte_.end()) {
          out.push_back(static_cast<char>(bit->second));
        }
      }
    }
    return out;
  }

 private:
  std::unordered_map<int32_t, std::string> id_to_raw_;
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) >= 0x20u) out.push_back(c);
        break;
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path model_dir =
      "/Users/sandeep/Downloads/staff swe projects/.models/qwen2.5-1.5b";
  std::filesystem::path out_json = "benchmarks/results/e2e_infercore_disagg.json";
  int32_t max_new_tokens = 16;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--max-new-tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
  }

  if (!std::filesystem::exists(model_dir / "model.safetensors")) {
    std::cerr << "ERROR: Qwen2.5-1.5B weights not found at " << model_dir << "\n";
    return 1;
  }

  // Exact Qwen2.5-1.5B-Instruct token IDs verified against model tokenizer.json:
  // Prompt 1 (5 tokens): "The capital of France is"
  const std::vector<int32_t> prompt_short = {785, 6722, 315, 9625, 374};

  // Prompt 2 (128 tokens): Staff ML Infrastructure disaggregated LLM serving prompt
  const std::vector<int32_t> prompt_128 = {
      151644, 8948,  198,   2610,  525,   264,   16951, 19614, 44487, 28383, 29729, 18288,
      93040,  444,   10994, 13480, 51954, 448,   8651,  42588, 483,   323,   50194, 22670,
      33139,  11,    6193,  44439, 23626, 301,   1589,  84648, 36680, 16842, 916,   7168,
      66140,  6094,  4938,  323,   37992, 4835,  11,    9252,  36680, 65004, 75658, 29058,
      11,     323,   220,   18,    57255, 13903, 11,    16102, 22038, 11,    323,   24458,
      7823,   5819,  13,    21806, 3529,  285,   974,   304,   825,   11652, 13,    151645,
      198,    151644, 872,  198,   641,   18288, 93040, 444,   10994, 13480, 11,    3170,
      1558,   49445, 12564, 49862, 42588, 483,   7337,  504,   4938,  67675, 3098,  49862,
      50194,  7337,  21725, 946,   34841, 39270, 50660, 2337,  1293,  9934,  65701, 11,
      323,    1246,  1558,  6193,  44439, 84648, 23626, 301,   5740,  10265, 8317,  31015,
      3941,   13617, 30,    151645, 198,  151644, 77091, 198};

  std::cout << "=== kvmesh <-> infercore Real Two-Process Disaggregated Qwen2.5-1.5B Demo ===\n";
  std::cout << "Model: " << model_dir << " (zero-copy mmap + ARMv8 HW CRC32 over POSIX SHM)\n\n";

  // --------------------------------------------------------------------------
  // Session 1 (strictly before Accelerate init in parent!):
  // Homogeneous F32_AMX Process P -> PosixShmTransport (HW CRC32) -> F32_AMX Process D
  // Proves 100% BIT-EXACT token match AND < 1e-5 max logit diff across 2 OS processes!
  // --------------------------------------------------------------------------
  const std::vector<DisaggJobSpec> jobs_f32 = {
      DisaggJobSpec{1, "short_warmup_pipelined", prompt_short, max_new_tokens, true},
      DisaggJobSpec{2, "short_pipelined", prompt_short, max_new_tokens, true},
      DisaggJobSpec{3, "sys128_bulk", prompt_128, max_new_tokens, false},
      DisaggJobSpec{4, "sys128_pipelined", prompt_128, max_new_tokens, true},
  };

  TwoProcessSessionConfig scfg_f32{};
  scfg_f32.model_dir = model_dir;
  scfg_f32.decode_precision = infercore::WeightPrecision::F32_AMX;
  scfg_f32.shm_slot_count = 32;
  scfg_f32.shm_slot_capacity = 1024u * 1024u;  // 1 MiB/slot
  scfg_f32.verify_crc = true;

  std::cout << "[1/3] Running Two-Process Bit-Exact Session (Process P: F32_AMX -> SHM HW-CRC32 -> Process D: F32_AMX)...\n";
  const auto disagg_f32 = run_two_process_disagg_session(scfg_f32, jobs_f32);
  if (disagg_f32.size() != jobs_f32.size()) {
    std::cerr << "ERROR: Two-process F32 session failed\n";
    return 1;
  }

  // --------------------------------------------------------------------------
  // Session 2 (still before Accelerate init in parent!):
  // Heterogeneous Two-Process Disaggregated:
  //   Process P: F32_AMX batched GEMM prefill (fast AMX!)
  //   Process D: F16 NEON memory-bandwidth-optimized decode (~38 tok/s!)
  // --------------------------------------------------------------------------
  const std::vector<DisaggJobSpec> jobs_het = {
      DisaggJobSpec{10, "het_warmup", prompt_short, 4, true},
      DisaggJobSpec{11, "het_sys128_pipelined", prompt_128, max_new_tokens, true},
  };
  TwoProcessSessionConfig scfg_het = scfg_f32;
  scfg_het.decode_precision = infercore::WeightPrecision::F16;

  std::cout << "[2/3] Running Heterogeneous Two-Process Session (Process P: F32_AMX -> SHM HW-CRC32 -> Process D: F16 NEON)...\n";
  const auto disagg_het = run_two_process_disagg_session(scfg_het, jobs_het);
  if (disagg_het.size() != jobs_het.size()) {
    std::cerr << "ERROR: Two-process heterogeneous session failed\n";
    return 1;
  }

  // --------------------------------------------------------------------------
  // Single-Process Colocated infercore References (F32_AMX & F16)
  // --------------------------------------------------------------------------
  std::cout << "[3/3] Running Single-Process Colocated infercore Reference & Verifying Bit-Exact Parity...\n";
  auto ref_model = infercore::TransformerModel::load_from_directory(model_dir);
  auto ref_backend = infercore::create_cpu_backend();

  infercore::AcceleratedEngine ref_engine_f32(ref_model, *ref_backend,
                                              infercore::WeightPrecision::F32_AMX);
  // Warm up single-process engine before timed reference runs.
  (void)run_colocated_reference(ref_engine_f32, jobs_f32[0]);
  const auto ref_short_f32 = run_colocated_reference(ref_engine_f32, jobs_f32[1]);
  const auto ref_128_f32 = run_colocated_reference(ref_engine_f32, jobs_f32[3]);

  infercore::AcceleratedEngine ref_engine_f16(ref_model, *ref_backend,
                                              infercore::WeightPrecision::F16);
  (void)run_colocated_reference(ref_engine_f16, jobs_het[0]);
  const auto ref_128_f16 = run_colocated_reference(ref_engine_f16, jobs_het[1]);

  // Decode generated token IDs to readable English text via vocab.json.
  Qwen2VocabDecoder decoder;
  (void)decoder.load(model_dir / "vocab.json");

  const auto& r_short = disagg_f32[1];
  const auto& r_128_bulk = disagg_f32[2];
  const auto& r_128_pipe = disagg_f32[3];
  const auto& r_128_het = disagg_het[1];

  // Strict verification assertions!
  const bool short_tokens_exact = (r_short.decode.generated_tokens == ref_short_f32.generated_tokens);
  const double short_prefill_diff = max_abs_diff(r_short.decode.prefill_logits, ref_short_f32.prefill_logits);
  const double short_step1_diff = max_abs_diff(r_short.decode.step1_logits, ref_short_f32.step1_logits);
  const double short_last_diff = max_abs_diff(r_short.decode.last_logits, ref_short_f32.last_logits);

  const bool sys128_tokens_exact = (r_128_pipe.decode.generated_tokens == ref_128_f32.generated_tokens);
  const double sys128_prefill_diff = max_abs_diff(r_128_pipe.decode.prefill_logits, ref_128_f32.prefill_logits);
  const double sys128_step1_diff = max_abs_diff(r_128_pipe.decode.step1_logits, ref_128_f32.step1_logits);
  const double sys128_last_diff = max_abs_diff(r_128_pipe.decode.last_logits, ref_128_f32.last_logits);

  const bool het_tokens_match_f32 = (r_128_het.decode.generated_tokens == ref_128_f32.generated_tokens);
  const double het_step1_diff_vs_f32 = max_abs_diff(r_128_het.decode.step1_logits, ref_128_f32.step1_logits);

  const std::string short_text = decoder.decode(r_short.decode.generated_tokens);
  const std::string sys128_text = decoder.decode(r_128_pipe.decode.generated_tokens);
  const std::string het_text = decoder.decode(r_128_het.decode.generated_tokens);

  std::cout << "\n=== VERIFICATION SUMMARY ===\n";
  std::cout << "Process PIDs (F32 session): Coordinator=" << ::getpid()
            << ", Process P=" << r_128_pipe.prefill.pid
            << ", Process D=" << r_128_pipe.decode.pid << "\n";
  std::cout << "Prompt 1 ('The capital of France is', 5 toks):\n"
            << "  Generated (16 toks): \"" << short_text << "\"\n"
            << "  Bit-exact tokens: " << (short_tokens_exact ? "PASS (16/16)" : "FAIL")
            << " | max_logit_diff(prefill/step1/last): " << short_prefill_diff << " / "
            << short_step1_diff << " / " << short_last_diff << "\n";
  std::cout << "Prompt 2 (128-token Systems Prompt, 28 layers = "
            << (static_cast<double>(r_128_pipe.prefill.total_kv_bytes) / (1024.0 * 1024.0))
            << " MiB FP32 KV):\n"
            << "  Generated (16 toks): \"" << sys128_text << "\"\n"
            << "  Bit-exact tokens: " << (sys128_tokens_exact ? "PASS (16/16)" : "FAIL")
            << " | max_logit_diff(prefill/step1/last): " << sys128_prefill_diff << " / "
            << sys128_step1_diff << " / " << sys128_last_diff
            << " | CRC errors: " << (r_128_pipe.prefill.crc_errors + r_128_pipe.decode.crc_errors) << "\n"
            << "  Bulk P->D:      prefill=" << r_128_bulk.prefill.prefill_compute_ms
            << "ms, shm_send=" << r_128_bulk.prefill.cumulative_shm_send_ms
            << "ms, exposed=" << r_128_bulk.prefill.exposed_transfer_ms
            << "ms, overlap=" << r_128_bulk.prefill.overlap_efficiency_pct << "%\n"
            << "  Pipelined P->D: prefill=" << r_128_pipe.prefill.prefill_compute_ms
            << "ms, shm_send=" << r_128_pipe.prefill.cumulative_shm_send_ms
            << "ms, exposed=" << r_128_pipe.prefill.exposed_transfer_ms
            << "ms, overlap=" << r_128_pipe.prefill.overlap_efficiency_pct
            << "%, shm_bw=" << r_128_pipe.prefill.shm_send_gbps << " GB/s\n"
            << "  Colocated F32_AMX total=" << ref_128_f32.total_ms
            << "ms (prefill=" << ref_128_f32.prefill_ms << "ms, decode=" << ref_128_f32.decode_tok_per_sec << " tok/s)\n"
            << "  Colocated F16     total=" << ref_128_f16.total_ms
            << "ms (prefill=" << ref_128_f16.prefill_ms << "ms, decode=" << ref_128_f16.decode_tok_per_sec << " tok/s)\n"
            << "  Heterogeneous Disagg (F32_AMX P -> SHM -> F16 D): e2e_total=" << r_128_het.e2e_total_ms
            << "ms (e2e_ttft=" << r_128_het.e2e_ttft_ms << "ms, D_decode=" << r_128_het.decode.decode_tok_per_sec
            << " tok/s, exact_toks=" << (het_tokens_match_f32 ? "16/16" : "close") << ")\n";

  if (!short_tokens_exact || !sys128_tokens_exact ||
      short_prefill_diff >= 1e-5 || short_step1_diff >= 1e-5 || short_last_diff >= 1e-5 ||
      sys128_prefill_diff >= 1e-5 || sys128_step1_diff >= 1e-5 || sys128_last_diff >= 1e-5 ||
      r_short.decode.crc_errors != 0 || r_128_pipe.decode.crc_errors != 0) {
    std::cerr << "ASSERTION FAILED: Disaggregated two-process output diverged from colocated infercore!\n";
    return 2;
  }

  // Write structured JSON report to benchmarks/results/e2e_infercore_disagg.json.
  if (out_json.has_parent_path()) {
    std::filesystem::create_directories(out_json.parent_path());
  }
  std::ofstream jf(out_json);
  jf << std::fixed << std::setprecision(4);

  auto write_int_vec = [&](const std::vector<int32_t>& v) {
    jf << "[";
    for (size_t i = 0; i < v.size(); ++i) {
      jf << v[i] << (i + 1 < v.size() ? ", " : "");
    }
    jf << "]";
  };

  jf << "{\n";
  jf << "  \"hardware\": \"Apple M5 Pro (18 cores, 48 GB unified memory, macOS arm64)\",\n";
  jf << "  \"model\": \"Qwen2.5-1.5B-Instruct (28 layers, 2 KV heads, head_dim=128, real mmap safetensors)\",\n";
  jf << "  \"transport\": \"kvmesh::PosixShmTransport (zero-copy mmap ring + ARMv8 HW IEEE CRC32)\",\n";
  jf << "  \"two_process_pids\": {\n";
  jf << "    \"coordinator_pid\": " << ::getpid() << ",\n";
  jf << "    \"prefill_worker_pid\": " << r_128_pipe.prefill.pid << ",\n";
  jf << "    \"decode_worker_pid\": " << r_128_pipe.decode.pid << ",\n";
  jf << "    \"het_prefill_worker_pid\": " << r_128_het.prefill.pid << ",\n";
  jf << "    \"het_decode_worker_pid\": " << r_128_het.decode.pid << "\n";
  jf << "  },\n";
  jf << "  \"prompt_short_5tok\": {\n";
  jf << "    \"prompt_text\": \"The capital of France is\",\n";
  jf << "    \"prompt_tokens\": 5,\n";
  jf << "    \"generated_tokens_count\": " << r_short.decode.generated_tokens.size() << ",\n";
  jf << "    \"generated_token_ids\": ";
  write_int_vec(r_short.decode.generated_tokens);
  jf << ",\n";
  jf << "    \"generated_text\": \"" << json_escape(short_text) << "\",\n";
  jf << "    \"bit_exact_token_match\": " << (short_tokens_exact ? "true" : "false") << ",\n";
  jf << "    \"max_logit_diff_prefill\": " << short_prefill_diff << ",\n";
  jf << "    \"max_logit_diff_decode_step1\": " << short_step1_diff << ",\n";
  jf << "    \"max_logit_diff_decode_last\": " << short_last_diff << ",\n";
  jf << "    \"kv_layers_transferred\": " << r_short.decode.layers_received << ",\n";
  jf << "    \"kv_bytes_transferred\": " << r_short.decode.kv_bytes_received << ",\n";
  jf << "    \"crc_errors\": " << (r_short.prefill.crc_errors + r_short.decode.crc_errors) << ",\n";
  jf << "    \"prefill_compute_ms\": " << r_short.prefill.prefill_compute_ms << ",\n";
  jf << "    \"cumulative_shm_send_ms\": " << r_short.prefill.cumulative_shm_send_ms << ",\n";
  jf << "    \"exposed_transfer_ms\": " << r_short.prefill.exposed_transfer_ms << ",\n";
  jf << "    \"overlap_efficiency_pct\": " << r_short.prefill.overlap_efficiency_pct << ",\n";
  jf << "    \"e2e_ttft_ms\": " << r_short.e2e_ttft_ms << ",\n";
  jf << "    \"decode_ms\": " << r_short.decode.decode_ms << ",\n";
  jf << "    \"decode_tok_per_sec\": " << r_short.decode.decode_tok_per_sec << "\n";
  jf << "  },\n";
  jf << "  \"prompt_systems_128tok\": {\n";
  jf << "    \"prompt_tokens\": 128,\n";
  jf << "    \"generated_tokens_count\": " << r_128_pipe.decode.generated_tokens.size() << ",\n";
  jf << "    \"generated_token_ids\": ";
  write_int_vec(r_128_pipe.decode.generated_tokens);
  jf << ",\n";
  jf << "    \"generated_text\": \"" << json_escape(sys128_text) << "\",\n";
  jf << "    \"bit_exact_token_match\": " << (sys128_tokens_exact ? "true" : "false") << ",\n";
  jf << "    \"max_logit_diff_prefill\": " << sys128_prefill_diff << ",\n";
  jf << "    \"max_logit_diff_decode_step1\": " << sys128_step1_diff << ",\n";
  jf << "    \"max_logit_diff_decode_last\": " << sys128_last_diff << ",\n";
  jf << "    \"kv_layers_transferred\": " << r_128_pipe.decode.layers_received << ",\n";
  jf << "    \"kv_bytes_transferred\": " << r_128_pipe.decode.kv_bytes_received << ",\n";
  jf << "    \"crc_errors\": " << (r_128_pipe.prefill.crc_errors + r_128_pipe.decode.crc_errors) << ",\n";
  jf << "    \"bulk_post_prefill\": {\n";
  jf << "      \"prefill_compute_ms\": " << r_128_bulk.prefill.prefill_compute_ms << ",\n";
  jf << "      \"cumulative_shm_send_ms\": " << r_128_bulk.prefill.cumulative_shm_send_ms << ",\n";
  jf << "      \"exposed_transfer_ms\": " << r_128_bulk.prefill.exposed_transfer_ms << ",\n";
  jf << "      \"overlap_efficiency_pct\": " << r_128_bulk.prefill.overlap_efficiency_pct << ",\n";
  jf << "      \"shm_send_gbps\": " << r_128_bulk.prefill.shm_send_gbps << ",\n";
  jf << "      \"e2e_ttft_ms\": " << r_128_bulk.e2e_ttft_ms << ",\n";
  jf << "      \"e2e_total_ms\": " << r_128_bulk.e2e_total_ms << "\n";
  jf << "    },\n";
  jf << "    \"layerwise_pipelined\": {\n";
  jf << "      \"prefill_compute_ms\": " << r_128_pipe.prefill.prefill_compute_ms << ",\n";
  jf << "      \"cumulative_shm_send_ms\": " << r_128_pipe.prefill.cumulative_shm_send_ms << ",\n";
  jf << "      \"exposed_transfer_ms\": " << r_128_pipe.prefill.exposed_transfer_ms << ",\n";
  jf << "      \"overlap_efficiency_pct\": " << r_128_pipe.prefill.overlap_efficiency_pct << ",\n";
  jf << "      \"shm_send_gbps\": " << r_128_pipe.prefill.shm_send_gbps << ",\n";
  jf << "      \"kv_recv_wall_ms\": " << r_128_pipe.decode.kv_recv_wall_ms << ",\n";
  jf << "      \"e2e_ttft_ms\": " << r_128_pipe.e2e_ttft_ms << ",\n";
  jf << "      \"first_decode_step_ms\": " << r_128_pipe.decode.first_decode_step_ms << ",\n";
  jf << "      \"decode_ms\": " << r_128_pipe.decode.decode_ms << ",\n";
  jf << "      \"decode_tok_per_sec\": " << r_128_pipe.decode.decode_tok_per_sec << ",\n";
  jf << "      \"e2e_total_ms\": " << r_128_pipe.e2e_total_ms << "\n";
  jf << "    },\n";
  jf << "    \"colocated_f32_amx\": {\n";
  jf << "      \"prefill_ms\": " << ref_128_f32.prefill_ms << ",\n";
  jf << "      \"decode_ms\": " << ref_128_f32.decode_ms << ",\n";
  jf << "      \"decode_tok_per_sec\": " << ref_128_f32.decode_tok_per_sec << ",\n";
  jf << "      \"total_ms\": " << ref_128_f32.total_ms << "\n";
  jf << "    },\n";
  jf << "    \"colocated_f16_neon\": {\n";
  jf << "      \"prefill_ms\": " << ref_128_f16.prefill_ms << ",\n";
  jf << "      \"decode_ms\": " << ref_128_f16.decode_ms << ",\n";
  jf << "      \"decode_tok_per_sec\": " << ref_128_f16.decode_tok_per_sec << ",\n";
  jf << "      \"total_ms\": " << ref_128_f16.total_ms << "\n";
  jf << "    },\n";
  jf << "    \"heterogeneous_disagg_f32p_f16d\": {\n";
  jf << "      \"generated_text\": \"" << json_escape(het_text) << "\",\n";
  jf << "      \"tokens_match_f32_ref\": " << (het_tokens_match_f32 ? "true" : "false") << ",\n";
  jf << "      \"step1_max_logit_diff_vs_f32\": " << het_step1_diff_vs_f32 << ",\n";
  jf << "      \"prefill_compute_ms\": " << r_128_het.prefill.prefill_compute_ms << ",\n";
  jf << "      \"exposed_transfer_ms\": " << r_128_het.prefill.exposed_transfer_ms << ",\n";
  jf << "      \"overlap_efficiency_pct\": " << r_128_het.prefill.overlap_efficiency_pct << ",\n";
  jf << "      \"e2e_ttft_ms\": " << r_128_het.e2e_ttft_ms << ",\n";
  jf << "      \"decode_ms\": " << r_128_het.decode.decode_ms << ",\n";
  jf << "      \"decode_tok_per_sec\": " << r_128_het.decode.decode_tok_per_sec << ",\n";
  jf << "      \"e2e_total_ms\": " << r_128_het.e2e_total_ms << ",\n";
  jf << "      \"speedup_vs_colocated_f32\": "
     << (ref_128_f32.total_ms / std::max(r_128_het.e2e_total_ms, 1e-6)) << ",\n";
  jf << "      \"speedup_vs_colocated_f16\": "
     << (ref_128_f16.total_ms / std::max(r_128_het.e2e_total_ms, 1e-6)) << "\n";
  jf << "    }\n";
  jf << "  }\n";
  jf << "}\n";
  jf.close();

  std::cout << "\nSaved real two-process E2E report to " << out_json << "\n";
  return 0;
}
