#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kvmesh/wire_protocol.hpp"

namespace kvmesh {

// ============================================================================
// Wire KV Quantization (FP32 <-> IEEE-754 FP16 / BF16 / OCP FP8 E4M3FN)
// ============================================================================
// Compresses FP32 KV layer tensors on the wire inside PipelinedTransferEngine
// and LayerwisePrefillWorker to cut cross-node / cross-process interconnect
// traffic by 2.00x (FP16 / BF16) or ~3.88x–3.94x (FP8 E4M3 per-head/per-block
// symmetric quantization) for 32K-128K long-context prompts.
//
// Binary wire layout by WirePrecision:
//   - kFP32     : raw little-endian float32 [N * 4 B]
//   - kFP16     : raw little-endian IEEE-754 binary16 [N * 2 B] (exact 2.00x)
//   - kBF16     : raw little-endian bfloat16 [N * 2 B]          (exact 2.00x)
//   - kFP8_E4M3 : [Fp8BlockHeader (16 B) | float32 scales[num_blocks] | uint8_t fp8[N]]
//                 where num_blocks = ceil(N / group_size). With group_size=128
//                 (matching head_dim=128), wire size is ~1.03125 B/elem (~3.88x).
inline constexpr uint32_t kFp8QuantMagic = 0x3850464Bu;  // "KFP8"
inline constexpr size_t kFp8QuantHeaderBytes = 16u;
inline constexpr uint32_t kDefaultQuantGroupSize = 128u;
inline constexpr float kFp16MaxFinite = 65504.0f;
inline constexpr float kFp8E4M3MaxFinite = 448.0f;

// Scalar IEEE-754 / OCP conversion primitives (UB-free, portable, RNE rounding).
[[nodiscard]] uint16_t f32_to_fp16(float value) noexcept;
[[nodiscard]] float fp16_to_f32(uint16_t bits) noexcept;

[[nodiscard]] uint16_t f32_to_bf16(float value) noexcept;
[[nodiscard]] float bf16_to_f32(uint16_t bits) noexcept;

// OCP FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa; no Inf; 0x7F/0xFF=NaN;
// max finite magnitude = 448.0). Saturates finite out-of-range inputs to +-448.0.
[[nodiscard]] uint8_t f32_to_fp8_e4m3(float value) noexcept;
[[nodiscard]] float fp8_e4m3_to_f32(uint8_t bits) noexcept;

// Computes exact serialized wire byte count for `num_elements` FP32 values.
[[nodiscard]] size_t quantized_wire_bytes(size_t num_elements,
                                          WirePrecision precision,
                                          uint32_t group_size = kDefaultQuantGroupSize) noexcept;

// Quantizes FP32 values into a pre-sized wire buffer (`dst.size() >= quantized_wire_bytes`).
// Returns exact bytes written, or 0 on invalid arguments / insufficient buffer.
[[nodiscard]] size_t quantize_kv_to_wire(std::span<const float> src,
                                         WirePrecision precision,
                                         std::span<uint8_t> dst,
                                         uint32_t group_size = kDefaultQuantGroupSize) noexcept;

// Convenience vector-returning overload.
[[nodiscard]] std::vector<uint8_t> quantize_kv_to_wire_vec(
    std::span<const float> src,
    WirePrecision precision,
    uint32_t group_size = kDefaultQuantGroupSize);

// Dequantizes wire payload bytes back into FP32 values (`dst`).
// Returns true on success; false if wire payload is truncated, corrupt, or size-mismatched.
[[nodiscard]] bool dequantize_kv_from_wire(std::span<const uint8_t> wire_bytes,
                                           WirePrecision precision,
                                           std::span<float> dst) noexcept;

// Queries how many FP32 elements are encoded in a quantized wire payload.
// Returns 0 on invalid/corrupt header.
[[nodiscard]] size_t quantized_wire_element_count(std::span<const uint8_t> wire_bytes,
                                                  WirePrecision precision) noexcept;

// Raw-byte wrappers (reinterpret aligned/unaligned byte spans containing float32
// without strict-aliasing UB) for integration with byte-oriented transports.
[[nodiscard]] size_t quantize_f32_bytes_to_wire(
    std::span<const uint8_t> f32_src_bytes,
    WirePrecision precision,
    std::span<uint8_t> dst,
    uint32_t group_size = kDefaultQuantGroupSize) noexcept;

[[nodiscard]] bool dequantize_wire_to_f32_bytes(std::span<const uint8_t> wire_bytes,
                                                WirePrecision precision,
                                                std::vector<uint8_t>& out_f32_bytes);

struct QuantErrorMetrics {
  double max_abs_err = 0.0;
  double mean_abs_err = 0.0;
  double rmse = 0.0;
  double cosine_similarity = 1.0;
  double compression_ratio = 1.0;
  size_t raw_f32_bytes = 0;
  size_t wire_bytes = 0;
};

[[nodiscard]] QuantErrorMetrics compute_quant_error(std::span<const float> reference,
                                                    std::span<const float> reconstructed,
                                                    size_t wire_bytes) noexcept;

}  // namespace kvmesh
