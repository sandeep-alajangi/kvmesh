#include "kvmesh/wire_protocol.hpp"

#include <algorithm>
#include <cstring>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace kvmesh {

#if !defined(__ARM_FEATURE_CRC32)
namespace {

// Slicing-by-8 IEEE 802.3 CRC32 lookup tables (reflected polynomial 0xEDB88320)
// for high-throughput portable software fallback on CPUs without ARM CRC32.
constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_slice8_tables() noexcept {
  std::array<std::array<uint32_t, 256>, 8> tables{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int bit = 0; bit < 8; ++bit) {
      c = ((c & 1u) != 0u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
    }
    tables[0][i] = c;
  }
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = tables[0][i];
    for (size_t t = 1; t < 8; ++t) {
      c = tables[0][c & 0xFFu] ^ (c >> 8u);
      tables[t][i] = c;
    }
  }
  return tables;
}

inline constexpr auto kCrc32Slice8 = make_crc32_slice8_tables();

}  // namespace
#endif

std::string_view to_string(WirePrecision precision) noexcept {
  switch (precision) {
    case WirePrecision::kFP32:
      return "fp32";
    case WirePrecision::kFP16:
      return "fp16";
    case WirePrecision::kBF16:
      return "bf16";
    case WirePrecision::kFP8_E4M3:
      return "fp8_e4m3";
  }
  return "unknown";
}

std::string_view to_string(WireStatus status) noexcept {
  switch (status) {
    case WireStatus::kOk:
      return "ok";
    case WireStatus::kTruncated:
      return "truncated";
    case WireStatus::kBadMagic:
      return "bad_magic";
    case WireStatus::kUnsupportedVersion:
      return "unsupported_version";
    case WireStatus::kPayloadTooLarge:
      return "payload_too_large";
    case WireStatus::kHeaderCrcMismatch:
      return "header_crc_mismatch";
    case WireStatus::kPayloadCrcMismatch:
      return "payload_crc_mismatch";
    case WireStatus::kInvalidMetadata:
      return "invalid_metadata";
    case WireStatus::kBufferTooSmall:
      return "buffer_too_small";
  }
  return "unknown";
}

uint32_t crc32_update(uint32_t running_crc, std::span<const uint8_t> data) noexcept {
  uint32_t c = running_crc ^ 0xFFFFFFFFu;
  const uint8_t* ptr = data.data();
  size_t len = data.size();

#if defined(__ARM_FEATURE_CRC32)
  // Hardware-accelerated IEEE 802.3 CRC32 on ARMv8/Apple Silicon (20+ GB/s).
  // Uses memcpy into aligned locals so strict-aliasing & alignment are UB-free.
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    c = __crc32d(c, v);
    ptr += 8;
    len -= 8;
  }
  if (len >= 4) {
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    c = __crc32w(c, v);
    ptr += 4;
    len -= 4;
  }
  if (len >= 2) {
    uint16_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    c = __crc32h(c, v);
    ptr += 2;
    len -= 2;
  }
  if (len == 1) {
    c = __crc32b(c, *ptr);
  }
#else
  while (len >= 8) {
    const uint32_t lo = decode_le32(ptr) ^ c;
    const uint32_t hi = decode_le32(ptr + 4);
    c = kCrc32Slice8[7][lo & 0xFFu] ^
        kCrc32Slice8[6][(lo >> 8u) & 0xFFu] ^
        kCrc32Slice8[5][(lo >> 16u) & 0xFFu] ^
        kCrc32Slice8[4][(lo >> 24u) & 0xFFu] ^
        kCrc32Slice8[3][hi & 0xFFu] ^
        kCrc32Slice8[2][(hi >> 8u) & 0xFFu] ^
        kCrc32Slice8[1][(hi >> 16u) & 0xFFu] ^
        kCrc32Slice8[0][(hi >> 24u) & 0xFFu];
    ptr += 8;
    len -= 8;
  }
  while (len > 0) {
    c = kCrc32Slice8[0][(c ^ *ptr) & 0xFFu] ^ (c >> 8u);
    ++ptr;
    --len;
  }
#endif
  return c ^ 0xFFFFFFFFu;
}

uint32_t crc32_compute(std::span<const uint8_t> data) noexcept {
  return crc32_update(0u, data);
}

WireStatus encode_frame_header(std::span<uint8_t> dst, FrameHeader& hdr) noexcept {
  if (dst.size() < kFrameHeaderSize) {
    return WireStatus::kBufferTooSmall;
  }
  if (hdr.payload_len > kMaxFramePayloadBytes) {
    return WireStatus::kPayloadTooLarge;
  }
  hdr.magic = kWireMagic;
  hdr.version = kWireVersion;

  encode_le32(dst.data() + 0, hdr.magic);
  encode_le16(dst.data() + 4, hdr.version);
  dst[6] = static_cast<uint8_t>(hdr.msg_type);
  dst[7] = hdr.flags;
  encode_le32(dst.data() + 8, hdr.payload_len);
  encode_le32(dst.data() + 12, hdr.reserved);
  encode_le64(dst.data() + 16, hdr.seq_id);

  hdr.header_crc32 = crc32_compute(std::span<const uint8_t>(dst.data(), 24));
  encode_le32(dst.data() + 24, hdr.header_crc32);
  encode_le32(dst.data() + 28, hdr.payload_crc32);
  return WireStatus::kOk;
}

WireStatus decode_frame_header(std::span<const uint8_t> src, FrameHeader& out_hdr) noexcept {
  if (src.size() < kFrameHeaderSize) {
    return WireStatus::kTruncated;
  }
  const uint32_t magic = decode_le32(src.data() + 0);
  if (magic != kWireMagic) {
    return WireStatus::kBadMagic;
  }
  const uint16_t version = decode_le16(src.data() + 4);
  if (version != kWireVersion) {
    return WireStatus::kUnsupportedVersion;
  }
  const uint32_t expected_hdr_crc = decode_le32(src.data() + 24);
  const uint32_t computed_hdr_crc = crc32_compute(src.subspan(0, 24));
  if (expected_hdr_crc != computed_hdr_crc) {
    return WireStatus::kHeaderCrcMismatch;
  }
  const uint32_t payload_len = decode_le32(src.data() + 8);
  if (payload_len > kMaxFramePayloadBytes) {
    return WireStatus::kPayloadTooLarge;
  }

  out_hdr.magic = magic;
  out_hdr.version = version;
  out_hdr.msg_type = static_cast<MessageType>(src[6]);
  out_hdr.flags = src[7];
  out_hdr.payload_len = payload_len;
  out_hdr.reserved = decode_le32(src.data() + 12);
  out_hdr.seq_id = decode_le64(src.data() + 16);
  out_hdr.header_crc32 = expected_hdr_crc;
  out_hdr.payload_crc32 = decode_le32(src.data() + 28);
  return WireStatus::kOk;
}

WireStatus encode_frame(std::span<uint8_t> dst,
                        MessageType msg_type,
                        uint8_t flags,
                        uint64_t seq_id,
                        std::span<const uint8_t> payload,
                        size_t& out_written) noexcept {
  out_written = 0;
  if (payload.size() > kMaxFramePayloadBytes) {
    return WireStatus::kPayloadTooLarge;
  }
  const size_t total = kFrameHeaderSize + payload.size();
  if (dst.size() < total) {
    return WireStatus::kBufferTooSmall;
  }

  FrameHeader hdr{};
  hdr.msg_type = msg_type;
  hdr.flags = flags;
  hdr.payload_len = static_cast<uint32_t>(payload.size());
  hdr.seq_id = seq_id;
  hdr.payload_crc32 =
      ((flags & kFrameFlagVerifyCrc) != 0u) ? crc32_compute(payload) : 0u;

  const WireStatus st = encode_frame_header(dst.subspan(0, kFrameHeaderSize), hdr);
  if (st != WireStatus::kOk) {
    return st;
  }
  if (!payload.empty()) {
    std::memcpy(dst.data() + kFrameHeaderSize, payload.data(), payload.size());
  }
  out_written = total;
  return WireStatus::kOk;
}

WireStatus decode_frame_view(std::span<const uint8_t> raw,
                             FrameHeader& out_hdr,
                             std::span<const uint8_t>& out_payload,
                             bool enforce_payload_crc) noexcept {
  out_payload = {};
  const WireStatus hdr_st = decode_frame_header(raw, out_hdr);
  if (hdr_st != WireStatus::kOk) {
    return hdr_st;
  }
  const size_t total = kFrameHeaderSize + static_cast<size_t>(out_hdr.payload_len);
  if (raw.size() < total) {
    return WireStatus::kTruncated;
  }
  const std::span<const uint8_t> payload = raw.subspan(kFrameHeaderSize, out_hdr.payload_len);
  if (enforce_payload_crc && ((out_hdr.flags & kFrameFlagVerifyCrc) != 0u)) {
    const uint32_t actual_crc = crc32_compute(payload);
    if (actual_crc != out_hdr.payload_crc32) {
      return WireStatus::kPayloadCrcMismatch;
    }
  }
  out_payload = payload;
  return WireStatus::kOk;
}

WireStatus encode_kv_layer_chunk_header(std::span<uint8_t> dst,
                                        const KvLayerChunkHeader& meta) noexcept {
  if (dst.size() < kKvLayerChunkHeaderSize) {
    return WireStatus::kBufferTooSmall;
  }
  encode_le64(dst.data() + 0, meta.request_id);
  encode_le32(dst.data() + 8, meta.layer_id);
  encode_le32(dst.data() + 12, meta.num_layers);
  encode_le32(dst.data() + 16, meta.token_start);
  encode_le32(dst.data() + 20, meta.num_tokens);
  encode_le16(dst.data() + 24, meta.n_kv_heads);
  encode_le16(dst.data() + 26, meta.head_dim);
  encode_le16(dst.data() + 28, meta.dtype_bytes);
  encode_le16(dst.data() + 30, meta.chunk_flags);
  encode_le64(dst.data() + 32, meta.kv_bytes);
  encode_le64(dst.data() + 40, meta.emit_timestamp_ns);
  return WireStatus::kOk;
}

WireStatus decode_kv_layer_chunk_header(std::span<const uint8_t> src,
                                        KvLayerChunkHeader& out_meta) noexcept {
  if (src.size() < kKvLayerChunkHeaderSize) {
    return WireStatus::kTruncated;
  }
  out_meta.request_id = decode_le64(src.data() + 0);
  out_meta.layer_id = decode_le32(src.data() + 8);
  out_meta.num_layers = decode_le32(src.data() + 12);
  out_meta.token_start = decode_le32(src.data() + 16);
  out_meta.num_tokens = decode_le32(src.data() + 20);
  out_meta.n_kv_heads = decode_le16(src.data() + 24);
  out_meta.head_dim = decode_le16(src.data() + 26);
  out_meta.dtype_bytes = decode_le16(src.data() + 28);
  out_meta.chunk_flags = decode_le16(src.data() + 30);
  out_meta.kv_bytes = decode_le64(src.data() + 32);
  out_meta.emit_timestamp_ns = decode_le64(src.data() + 40);
  return WireStatus::kOk;
}

WireStatus encode_request_header(std::span<uint8_t> dst,
                                 const RequestHeader& req) noexcept {
  if (dst.size() < kRequestHeaderSize) {
    return WireStatus::kBufferTooSmall;
  }
  encode_le64(dst.data() + 0, req.request_id);
  encode_le64(dst.data() + 8, req.prefix_hash);
  encode_le32(dst.data() + 16, req.prompt_tokens);
  encode_le32(dst.data() + 20, req.max_output_tokens);
  encode_le32(dst.data() + 24, req.ttft_slo_ms);
  encode_le32(dst.data() + 28, req.tpot_slo_ms);
  encode_le32(dst.data() + 32, req.priority);
  encode_le32(dst.data() + 36, req.reserved);
  return WireStatus::kOk;
}

WireStatus decode_request_header(std::span<const uint8_t> src,
                                 RequestHeader& out_req) noexcept {
  if (src.size() < kRequestHeaderSize) {
    return WireStatus::kTruncated;
  }
  out_req.request_id = decode_le64(src.data() + 0);
  out_req.prefix_hash = decode_le64(src.data() + 8);
  out_req.prompt_tokens = decode_le32(src.data() + 16);
  out_req.max_output_tokens = decode_le32(src.data() + 20);
  out_req.ttft_slo_ms = decode_le32(src.data() + 24);
  out_req.tpot_slo_ms = decode_le32(src.data() + 28);
  out_req.priority = decode_le32(src.data() + 32);
  out_req.reserved = decode_le32(src.data() + 36);
  return WireStatus::kOk;
}

WireStatus encode_control_header(std::span<uint8_t> dst,
                                 const ControlHeader& ctrl) noexcept {
  if (dst.size() < kControlHeaderSize) {
    return WireStatus::kBufferTooSmall;
  }
  encode_le64(dst.data() + 0, ctrl.request_id);
  encode_le32(dst.data() + 8, ctrl.control_code);
  encode_le32(dst.data() + 12, ctrl.queue_depth);
  encode_le64(dst.data() + 16, ctrl.available_bytes);
  encode_le64(dst.data() + 24, ctrl.arg0);
  return WireStatus::kOk;
}

WireStatus decode_control_header(std::span<const uint8_t> src,
                                 ControlHeader& out_ctrl) noexcept {
  if (src.size() < kControlHeaderSize) {
    return WireStatus::kTruncated;
  }
  out_ctrl.request_id = decode_le64(src.data() + 0);
  out_ctrl.control_code = decode_le32(src.data() + 8);
  out_ctrl.queue_depth = decode_le32(src.data() + 12);
  out_ctrl.available_bytes = decode_le64(src.data() + 16);
  out_ctrl.arg0 = decode_le64(src.data() + 24);
  return WireStatus::kOk;
}

}  // namespace kvmesh
