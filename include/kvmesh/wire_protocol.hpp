#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace kvmesh {

// ============================================================================
// Wire Protocol Constants
// ============================================================================
// Binary little-endian framing for disaggregated Prefill -> Decode KV transfer
// and control-plane messages. Every integer is encoded explicitly in little-
// endian byte order without unaligned casts so the wire format is portable and
// free of undefined behavior.
inline constexpr uint32_t kWireMagic = 0x4B564D31u;  // "KVM1"
inline constexpr uint16_t kWireVersion = 1u;
inline constexpr size_t kFrameHeaderSize = 32u;
inline constexpr size_t kKvLayerChunkHeaderSize = 48u;
inline constexpr size_t kRequestHeaderSize = 40u;
inline constexpr size_t kControlHeaderSize = 32u;
inline constexpr uint32_t kMaxFramePayloadBytes = 64u * 1024u * 1024u;  // 64 MiB

enum class MessageType : uint8_t {
  kKvLayerChunk = 1,
  kRequestHeader = 2,
  kControlAck = 3,
  kControlBackpressure = 4,
  kHeartbeat = 5,
  kMigrationTransfer = 6,
  kRdmaRkeyExchange = 7,
};

enum FrameFlags : uint8_t {
  kFrameFlagNone = 0x00,
  kFrameFlagVerifyCrc = 0x01,
  kFrameFlagZeroCopy = 0x02,
  kFrameFlagFinalLayer = 0x04,
  kFrameFlagFallbackColocated = 0x08,
};

enum class WirePrecision : uint8_t {
  kFP32 = 0,
  kFP16 = 1,
  kBF16 = 2,
  kFP8_E4M3 = 3,
};

std::string_view to_string(WirePrecision precision) noexcept;

[[nodiscard]] constexpr uint16_t wire_precision_dtype_bytes(WirePrecision precision) noexcept {
  switch (precision) {
    case WirePrecision::kFP32:
      return 4u;
    case WirePrecision::kFP16:
    case WirePrecision::kBF16:
      return 2u;
    case WirePrecision::kFP8_E4M3:
      return 1u;
  }
  return 4u;
}

// Bitfield layout inside KvLayerChunkHeader::chunk_flags (backward-compatible;
// legacy chunks have chunk_flags == 0).
enum ChunkFlags : uint16_t {
  kChunkFlagNone = 0x0000u,
  kChunkFlagPrecisionMask = 0x0007u,    // Bits [0..2]: WirePrecision
  kChunkFlagWireQuantized = 0x0008u,    // Bit 3: payload quantized from FP32 on wire
};

[[nodiscard]] constexpr uint16_t make_quant_chunk_flags(WirePrecision precision,
                                                        bool wire_quantized) noexcept {
  return static_cast<uint16_t>(
      (static_cast<uint16_t>(precision) & kChunkFlagPrecisionMask) |
      (wire_quantized ? kChunkFlagWireQuantized : kChunkFlagNone));
}

[[nodiscard]] constexpr WirePrecision extract_wire_precision(uint16_t chunk_flags) noexcept {
  const uint8_t bits = static_cast<uint8_t>(chunk_flags & kChunkFlagPrecisionMask);
  if (bits <= static_cast<uint8_t>(WirePrecision::kFP8_E4M3)) {
    return static_cast<WirePrecision>(bits);
  }
  return WirePrecision::kFP32;
}

[[nodiscard]] constexpr bool is_wire_quantized(uint16_t chunk_flags) noexcept {
  return (chunk_flags & kChunkFlagWireQuantized) != 0u;
}

enum class WireStatus : uint8_t {
  kOk = 0,
  kTruncated,
  kBadMagic,
  kUnsupportedVersion,
  kPayloadTooLarge,
  kHeaderCrcMismatch,
  kPayloadCrcMismatch,
  kInvalidMetadata,
  kBufferTooSmall,
};

std::string_view to_string(WireStatus status) noexcept;

// ============================================================================
// Little-Endian Serialization Primitives (UB-free, alignment-safe)
// ============================================================================
inline void encode_le16(uint8_t* dst, uint16_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void encode_le32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void encode_le64(uint8_t* dst, uint64_t v) noexcept {
  for (size_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
  }
}

inline uint16_t decode_le16(const uint8_t* src) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(src[0]) |
                               (static_cast<uint16_t>(src[1]) << 8u));
}

inline uint32_t decode_le32(const uint8_t* src) noexcept {
  return static_cast<uint32_t>(src[0]) |
         (static_cast<uint32_t>(src[1]) << 8u) |
         (static_cast<uint32_t>(src[2]) << 16u) |
         (static_cast<uint32_t>(src[3]) << 24u);
}

inline uint64_t decode_le64(const uint8_t* src) noexcept {
  uint64_t v = 0;
  for (size_t i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(src[i]) << (i * 8u);
  }
  return v;
}

// ============================================================================
// IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320)
// ============================================================================
uint32_t crc32_update(uint32_t running_crc, std::span<const uint8_t> data) noexcept;
uint32_t crc32_compute(std::span<const uint8_t> data) noexcept;

// ============================================================================
// Structured Wire Headers
// ============================================================================
// 32-byte outer frame header:
//   [0..4)   magic         (0x4B564D31 "KVM1")
//   [4..6)   version       (1)
//   [6]      msg_type      (MessageType)
//   [7]      flags         (FrameFlags bitmask)
//   [8..12)  payload_len   (bytes following FrameHeader)
//   [12..16) reserved      (0)
//   [16..24) seq_id        (monotonic frame sequence ID)
//   [24..28) header_crc32  (IEEE CRC32 over bytes [0..24))
//   [28..32) payload_crc32 (IEEE CRC32 over payload if kFrameFlagVerifyCrc)
struct FrameHeader {
  uint32_t magic = kWireMagic;
  uint16_t version = kWireVersion;
  MessageType msg_type = MessageType::kKvLayerChunk;
  uint8_t flags = kFrameFlagVerifyCrc;
  uint32_t payload_len = 0;
  uint32_t reserved = 0;
  uint64_t seq_id = 0;
  uint32_t header_crc32 = 0;
  uint32_t payload_crc32 = 0;
};

// 48-byte KV layer chunk sub-header carried at the start of a kKvLayerChunk
// frame payload. Combined FrameHeader (32B) + KvLayerChunkHeader (48B) = 80B,
// keeping the raw KV tensor payload 16-byte aligned inside 64-byte-aligned
// transport slots.
//
// Exact KV bytes per layer for grouped-query attention (GQA):
//   kv_bytes = 2 * n_kv_heads * head_dim * num_tokens * dtype_bytes
struct KvLayerChunkHeader {
  uint64_t request_id = 0;
  uint32_t layer_id = 0;
  uint32_t num_layers = 0;
  uint32_t token_start = 0;
  uint32_t num_tokens = 0;
  uint16_t n_kv_heads = 0;
  uint16_t head_dim = 0;
  uint16_t dtype_bytes = 2;  // FP16/BF16 = 2, FP8 = 1
  uint16_t chunk_flags = 0;
  uint64_t kv_bytes = 0;
  uint64_t emit_timestamp_ns = 0;

  [[nodiscard]] constexpr uint64_t expected_kv_bytes() const noexcept {
    return 2ULL * static_cast<uint64_t>(n_kv_heads) *
           static_cast<uint64_t>(head_dim) *
           static_cast<uint64_t>(num_tokens) *
           static_cast<uint64_t>(dtype_bytes);
  }
};

// 40-byte request routing/admission header.
struct RequestHeader {
  uint64_t request_id = 0;
  uint64_t prefix_hash = 0;
  uint32_t prompt_tokens = 0;
  uint32_t max_output_tokens = 0;
  uint32_t ttft_slo_ms = 0;
  uint32_t tpot_slo_ms = 0;
  uint32_t priority = 0;
  uint32_t reserved = 0;
};

// 32-byte control-plane / backpressure / ack header.
struct ControlHeader {
  uint64_t request_id = 0;
  uint32_t control_code = 0;
  uint32_t queue_depth = 0;
  uint64_t available_bytes = 0;
  uint64_t arg0 = 0;
};

// ============================================================================
// Frame & Header Encode / Decode APIs
// ============================================================================
WireStatus encode_frame_header(std::span<uint8_t> dst, FrameHeader& hdr) noexcept;
WireStatus decode_frame_header(std::span<const uint8_t> src, FrameHeader& out_hdr) noexcept;

WireStatus encode_frame(std::span<uint8_t> dst,
                        MessageType msg_type,
                        uint8_t flags,
                        uint64_t seq_id,
                        std::span<const uint8_t> payload,
                        size_t& out_written) noexcept;

WireStatus decode_frame_view(std::span<const uint8_t> raw,
                             FrameHeader& out_hdr,
                             std::span<const uint8_t>& out_payload,
                             bool enforce_payload_crc = true) noexcept;

WireStatus encode_kv_layer_chunk_header(std::span<uint8_t> dst,
                                        const KvLayerChunkHeader& meta) noexcept;
WireStatus decode_kv_layer_chunk_header(std::span<const uint8_t> src,
                                        KvLayerChunkHeader& out_meta) noexcept;

WireStatus encode_request_header(std::span<uint8_t> dst,
                                 const RequestHeader& req) noexcept;
WireStatus decode_request_header(std::span<const uint8_t> src,
                                 RequestHeader& out_req) noexcept;

WireStatus encode_control_header(std::span<uint8_t> dst,
                                 const ControlHeader& ctrl) noexcept;
WireStatus decode_control_header(std::span<const uint8_t> src,
                                 ControlHeader& out_ctrl) noexcept;

}  // namespace kvmesh
