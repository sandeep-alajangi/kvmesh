#include "kvmesh/kv_quant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>

#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace kvmesh {

namespace {

// Precomputed 256-entry OCP FP8 E4M3FN -> FP32 lookup table (1 sign, 4 exp bias=7, 3 mantissa).
// 0x7F and 0xFF are NaN; 0x7E = +448.0, 0xFE = -448.0; no +/-Inf in E4M3FN.
constexpr std::array<uint32_t, 256> make_fp8_e4m3_to_f32_bits_table() noexcept {
  std::array<uint32_t, 256> tbl{};
  for (uint32_t b = 0; b < 256u; ++b) {
    const uint32_t sign = (b >> 7u) & 1u;
    const uint32_t exp = (b >> 3u) & 0xFu;
    const uint32_t mant = b & 0x7u;

    if (exp == 0xFu && mant == 0x7u) {
      // Quiet NaN
      tbl[b] = (sign << 31u) | 0x7FC00000u;
    } else if (exp == 0u) {
      if (mant == 0u) {
        tbl[b] = sign << 31u;  // +-0.0
      } else {
        // Subnormal: mant * 2^-9. Normalize into IEEE-754 FP32.
        uint32_t m = mant;
        int32_t e = -9;
        while ((m & 0x8u) == 0u) {
          m <<= 1u;
          --e;
        }
        // Now bit 3 (value 8 = 2^3) is the implicit 1; shift mantissa by 3 -> exponent += 3.
        const uint32_t f32_exp = static_cast<uint32_t>(e + 3 + 127);
        const uint32_t f32_mant = (m & 0x7u) << 20u;
        tbl[b] = (sign << 31u) | (f32_exp << 23u) | f32_mant;
      }
    } else {
      // Normal: (1 + mant/8) * 2^(exp - 7)
      const uint32_t f32_exp = (exp - 7u + 127u) & 0xFFu;
      const uint32_t f32_mant = mant << 20u;
      tbl[b] = (sign << 31u) | (f32_exp << 23u) | f32_mant;
    }
  }
  return tbl;
}

inline constexpr auto kFp8E4M3ToF32Bits = make_fp8_e4m3_to_f32_bits_table();

inline uint16_t f32_to_fp16_scalar(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const uint32_t exp = (bits >> 23u) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant != 0u) {
      // Preserve quiet NaN
      return static_cast<uint16_t>(sign | 0x7E00u | ((mant >> 13u) ? (mant >> 13u) : 1u));
    }
    // Saturate Inf to max finite FP16 (+-65504.0) so KV attention never sees Inf.
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }

  int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) {
    // Overflow -> saturate cleanly to +-65504.0 (0x7BFF).
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return static_cast<uint16_t>(sign);  // Underflow to signed zero
    }
    // Subnormal FP16 with round-to-nearest-even.
    const uint32_t full_mant = mant | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    uint32_t rounded = full_mant >> shift;
    if (rem > half || (rem == half && (rounded & 1u) != 0u)) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
  }

  // Normal FP16 with round-to-nearest-even.
  const uint32_t round_bias = 0x0FFFu + ((mant >> 13u) & 1u);
  uint32_t rounded_mant = mant + round_bias;
  if ((rounded_mant & 0x800000u) != 0u) {
    rounded_mant = 0u;
    ++new_exp;
    if (new_exp >= 31) {
      return static_cast<uint16_t>(sign | 0x7BFFu);  // Saturate
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10u) |
                               (rounded_mant >> 13u));
}

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;

  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      // Subnormal FP16 -> normalize to FP32
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1u;
        --e;
      }
      const uint32_t f32_exp = static_cast<uint32_t>(e + 127);
      const uint32_t f32_mant = (m & 0x3FFu) << 13u;
      out = sign | (f32_exp << 23u) | f32_mant;
    }
  } else if (exp == 0x1Fu) {
    if (mant == 0u) {
      out = sign | 0x7F800000u;  // +-Inf
    } else {
      out = sign | 0x7FC00000u | (mant << 13u);  // NaN
    }
  } else {
    const uint32_t f32_exp = exp - 15u + 127u;
    out = sign | (f32_exp << 23u) | (mant << 13u);
  }
  return std::bit_cast<float>(out);
}

void quantize_fp16_block(const float* src, size_t n, uint8_t* dst) noexcept {
  size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
  const __m256 v_max = _mm256_set1_ps(kFp16MaxFinite);
  const __m256 v_min = _mm256_set1_ps(-kFp16MaxFinite);
  for (; i + 8 <= n; i += 8) {
    __m256 v = _mm256_loadu_ps(src + i);
    // Saturate finite/Inf values to [-65504, 65504] while preserving NaNs.
    const __m256 not_nan = _mm256_cmp_ps(v, v, _CMP_ORD_Q);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(v, v_min), v_max);
    v = _mm256_blendv_ps(v, clamped, not_nan);
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2), h);
  }
#endif
  for (; i < n; ++i) {
    encode_le16(dst + i * 2, f32_to_fp16_scalar(src[i]));
  }
}

void dequantize_fp16_block(const uint8_t* src, size_t n, float* dst) noexcept {
  size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
    const __m256 v = _mm256_cvtph_ps(h);
    _mm256_storeu_ps(dst + i, v);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = fp16_to_f32_scalar(decode_le16(src + i * 2));
  }
}

void quantize_bf16_block(const float* src, size_t n, uint8_t* dst) noexcept {
  size_t i = 0;
#if defined(__AVX2__)
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256i v_round = _mm256_set1_epi32(0x7FFF);
  const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i v_mant_mask = _mm256_set1_epi32(0x007FFFFF);
  const __m256i v_qnan = _mm256_set1_epi32(0x7FC0);
  const __m256i v_zero = _mm256_setzero_si256();
  for (; i + 8 <= n; i += 8) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i is_exp_all1 = _mm256_cmpeq_epi32(_mm256_and_si256(bits, v_exp_mask), v_exp_mask);
    const __m256i mant_nonzero =
        _mm256_xor_si256(_mm256_cmpeq_epi32(_mm256_and_si256(bits, v_mant_mask), v_zero),
                         _mm256_set1_epi32(-1));
    const __m256i is_nan = _mm256_and_si256(is_exp_all1, mant_nonzero);

    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), v_one);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(v_round, lsb)), 16);
    const __m256i nan_bf16 = _mm256_or_si256(_mm256_srli_epi32(bits, 16), v_qnan);
    const __m256i bf32 = _mm256_blendv_epi8(rounded, nan_bf16, is_nan);

    // Pack 8x uint32 (low 16 bits valid) into 8x uint16 in order [0..7].
    const __m128i lo = _mm256_castsi256_si128(bf32);
    const __m128i hi = _mm256_extracti128_si256(bf32, 1);
    const __m128i packed = _mm_packus_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2), packed);
  }
#endif
  for (; i < n; ++i) {
    encode_le16(dst + i * 2, f32_to_bf16(src[i]));
  }
}

void dequantize_bf16_block(const uint8_t* src, size_t n, float* dst) noexcept {
  size_t i = 0;
#if defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    const __m128i bf16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
    const __m256i widened = _mm256_cvtepu16_epi32(bf16);
    const __m256i f32_bits = _mm256_slli_epi32(widened, 16);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32_bits);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = bf16_to_f32(decode_le16(src + i * 2));
  }
}

float block_amax(const float* src, size_t len) noexcept {
  float amax = 0.0f;
  size_t i = 0;
#if defined(__AVX2__)
  const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 vmax = _mm256_setzero_ps();
  for (; i + 8 <= len; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m256 av = _mm256_and_ps(v, sign_clear);
    // Ignore NaNs when tracking finite amax.
    const __m256 is_ord = _mm256_cmp_ps(av, av, _CMP_ORD_Q);
    const __m256 clean = _mm256_and_ps(av, is_ord);
    vmax = _mm256_max_ps(vmax, clean);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, vmax);
  for (int k = 0; k < 8; ++k) {
    if (std::isfinite(tmp[k]) && tmp[k] > amax) {
      amax = tmp[k];
    }
  }
#endif
  for (; i < len; ++i) {
    const float a = std::fabs(src[i]);
    if (std::isfinite(a) && a > amax) {
      amax = a;
    }
  }
  return amax;
}

void quantize_fp8_e4m3_scaled_block(const float* src,
                                    size_t len,
                                    float inv_scale,
                                    uint8_t* dst) noexcept {
  size_t i = 0;
#if defined(__AVX2__)
  const __m256 v_inv = _mm256_set1_ps(inv_scale);
  const __m256 v_512 = _mm256_set1_ps(512.0f);
  const __m256i v_sign_mask = _mm256_set1_epi32(0x80);
  const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i v_inf_bits = _mm256_set1_epi32(0x7F800000);
  const __m256i v_sat_thresh = _mm256_set1_epi32(0x43DFFFFF);  // > this => >= 448.0
  const __m256i v_min_norm = _mm256_set1_epi32(0x3C800000);    // 2^-6
  const __m256i v_exp_bias = _mm256_set1_epi32(0x3C000000);    // 120 << 23
  const __m256i v_round_half = _mm256_set1_epi32(0x7FFFF);
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256i v_max_code = _mm256_set1_epi32(0x7E);
  const __m256i v_nan_code = _mm256_set1_epi32(0x7F);

  for (; i + 8 <= len; i += 8) {
    const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), v_inv);
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i sign = _mm256_and_si256(_mm256_srli_epi32(bits, 24), v_sign_mask);
    const __m256i abs_bits = _mm256_and_si256(bits, v_abs_mask);

    // Normal path: ((abs_bits - 0x3C000000) + 0x7FFFF + ((abs_bits >> 20) & 1)) >> 20
    const __m256i shifted = _mm256_sub_epi32(abs_bits, v_exp_bias);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(abs_bits, 20), v_one);
    const __m256i norm_raw =
        _mm256_srli_epi32(_mm256_add_epi32(shifted, _mm256_add_epi32(v_round_half, lsb)), 20);
    const __m256i norm_code = _mm256_min_epi32(norm_raw, v_max_code);

    // Subnormal path (|v| < 2^-6): rint(|v| * 2^9)
    const __m256 v_abs = _mm256_castsi256_ps(abs_bits);
    const __m256i sub_code = _mm256_cvtps_epi32(_mm256_mul_ps(v_abs, v_512));

    const __m256i is_sub = _mm256_cmpgt_epi32(v_min_norm, abs_bits);
    const __m256i is_sat = _mm256_cmpgt_epi32(abs_bits, v_sat_thresh);
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_bits, v_inf_bits);

    __m256i mag = _mm256_blendv_epi8(norm_code, sub_code, is_sub);
    mag = _mm256_blendv_epi8(mag, v_max_code, is_sat);
    mag = _mm256_blendv_epi8(mag, v_nan_code, is_nan);
    const __m256i code32 = _mm256_or_si256(sign, mag);

    const __m128i lo = _mm256_castsi256_si128(code32);
    const __m128i hi = _mm256_extracti128_si256(code32, 1);
    const __m128i packed16 = _mm_packus_epi32(lo, hi);
    const __m128i packed8 = _mm_packus_epi16(packed16, packed16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), packed8);
  }
#endif
  for (; i < len; ++i) {
    dst[i] = f32_to_fp8_e4m3(src[i] * inv_scale);
  }
}

}  // namespace

uint16_t f32_to_fp16(float value) noexcept {
  return f32_to_fp16_scalar(value);
}

float fp16_to_f32(uint16_t bits) noexcept {
  return fp16_to_f32_scalar(bits);
}

uint16_t f32_to_bf16(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u && mant != 0u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);  // Quiet NaN
  }
  const uint32_t lsb = (bits >> 16u) & 1u;
  const uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16u);
}

float bf16_to_f32(uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16u);
}

uint8_t f32_to_fp8_e4m3(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24u) & 0x80u);
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;

  // NaN -> 0x7F | sign
  if (abs_bits > 0x7F800000u) {
    return static_cast<uint8_t>(sign | 0x7Fu);
  }
  // Saturate >= 448.0 (including +Inf) to 0x7E | sign
  if (abs_bits >= 0x43E00000u) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  // Below half of min subnormal (2^-10 = 0x3A800000): underflow to signed zero
  if (abs_bits <= 0x3A800000u) {
    return sign;
  }

  const uint32_t exp = (abs_bits >> 23u) & 0xFFu;
  const uint32_t mant = abs_bits & 0x7FFFFFu;
  int32_t fp8_exp = static_cast<int32_t>(exp) - 127 + 7;

  if (fp8_exp <= 0) {
    // Subnormal E4M3: value = mant3 * 2^-9.
    const uint32_t full_mant = mant | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(21 - fp8_exp);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    uint32_t q = full_mant >> shift;
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
      ++q;
    }
    if (q >= 8u) {
      // Rounded up into smallest normal (exp=1, mant=0).
      return static_cast<uint8_t>(sign | 0x08u);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }

  // Normal E4M3 with round-to-nearest-even across 20 dropped mantissa bits.
  const uint32_t lsb = (mant >> 20u) & 1u;
  const uint32_t round_bias = 0x7FFFFu + lsb;
  uint32_t rounded_mant = mant + round_bias;
  if ((rounded_mant & 0x800000u) != 0u) {
    rounded_mant = 0u;
    ++fp8_exp;
  }
  const uint32_t m3 = rounded_mant >> 20u;
  if (fp8_exp > 15 || (fp8_exp == 15 && m3 >= 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);  // Saturate to max finite 448.0
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(fp8_exp) << 3u) | m3);
}

float fp8_e4m3_to_f32(uint8_t bits) noexcept {
  return std::bit_cast<float>(kFp8E4M3ToF32Bits[bits]);
}

size_t quantized_wire_bytes(size_t num_elements,
                            WirePrecision precision,
                            uint32_t group_size) noexcept {
  switch (precision) {
    case WirePrecision::kFP32:
      return num_elements * sizeof(float);
    case WirePrecision::kFP16:
    case WirePrecision::kBF16:
      return num_elements * sizeof(uint16_t);
    case WirePrecision::kFP8_E4M3: {
      const uint32_t gs = (group_size == 0u) ? kDefaultQuantGroupSize : group_size;
      const size_t num_blocks = (num_elements == 0u) ? 0u : ((num_elements + gs - 1u) / gs);
      return kFp8QuantHeaderBytes + num_blocks * sizeof(float) + num_elements;
    }
  }
  return 0u;
}

size_t quantize_kv_to_wire(std::span<const float> src,
                           WirePrecision precision,
                           std::span<uint8_t> dst,
                           uint32_t group_size) noexcept {
  const uint32_t gs = (group_size == 0u) ? kDefaultQuantGroupSize : group_size;
  const size_t needed = quantized_wire_bytes(src.size(), precision, gs);
  if (dst.size() < needed) {
    return 0u;
  }

  switch (precision) {
    case WirePrecision::kFP32: {
      if (!src.empty()) {
        std::memcpy(dst.data(), src.data(), needed);
      }
      return needed;
    }
    case WirePrecision::kFP16: {
      quantize_fp16_block(src.data(), src.size(), dst.data());
      return needed;
    }
    case WirePrecision::kBF16: {
      quantize_bf16_block(src.data(), src.size(), dst.data());
      return needed;
    }
    case WirePrecision::kFP8_E4M3: {
      const size_t n = src.size();
      const size_t num_blocks = (n == 0u) ? 0u : ((n + gs - 1u) / gs);

      // Header (16 bytes): [magic(4) | group_size(4) | num_elements(8)]
      encode_le32(dst.data() + 0, kFp8QuantMagic);
      encode_le32(dst.data() + 4, gs);
      encode_le64(dst.data() + 8, static_cast<uint64_t>(n));

      uint8_t* scales_dst = dst.data() + kFp8QuantHeaderBytes;
      uint8_t* codes_dst = scales_dst + num_blocks * sizeof(float);

      for (size_t b = 0; b < num_blocks; ++b) {
        const size_t off = b * gs;
        const size_t len = std::min<size_t>(gs, n - off);
        const float* blk = src.data() + off;
        const float amax = block_amax(blk, len);
        const float scale = (amax > 0.0f) ? (amax / kFp8E4M3MaxFinite) : 1.0f;
        const float inv_scale = (amax > 0.0f) ? (kFp8E4M3MaxFinite / amax) : 0.0f;

        encode_le32(scales_dst + b * sizeof(float), std::bit_cast<uint32_t>(scale));
        quantize_fp8_e4m3_scaled_block(blk, len, inv_scale, codes_dst + off);
      }
      return needed;
    }
  }
  return 0u;
}

std::vector<uint8_t> quantize_kv_to_wire_vec(std::span<const float> src,
                                             WirePrecision precision,
                                             uint32_t group_size) {
  std::vector<uint8_t> out(quantized_wire_bytes(src.size(), precision, group_size));
  const size_t written = quantize_kv_to_wire(src, precision, out, group_size);
  out.resize(written);
  return out;
}

size_t quantized_wire_element_count(std::span<const uint8_t> wire_bytes,
                                    WirePrecision precision) noexcept {
  switch (precision) {
    case WirePrecision::kFP32:
      return (wire_bytes.size() % sizeof(float) == 0u) ? (wire_bytes.size() / sizeof(float)) : 0u;
    case WirePrecision::kFP16:
    case WirePrecision::kBF16:
      return (wire_bytes.size() % sizeof(uint16_t) == 0u) ? (wire_bytes.size() / sizeof(uint16_t))
                                                          : 0u;
    case WirePrecision::kFP8_E4M3: {
      if (wire_bytes.size() < kFp8QuantHeaderBytes) {
        return 0u;
      }
      if (decode_le32(wire_bytes.data() + 0) != kFp8QuantMagic) {
        return 0u;
      }
      const uint32_t gs = decode_le32(wire_bytes.data() + 4);
      const uint64_t n64 = decode_le64(wire_bytes.data() + 8);
      if (gs == 0u || n64 > (1ULL << 34)) {
        return 0u;
      }
      const size_t n = static_cast<size_t>(n64);
      if (quantized_wire_bytes(n, WirePrecision::kFP8_E4M3, gs) != wire_bytes.size()) {
        return 0u;
      }
      return n;
    }
  }
  return 0u;
}

bool dequantize_kv_from_wire(std::span<const uint8_t> wire_bytes,
                             WirePrecision precision,
                             std::span<float> dst) noexcept {
  switch (precision) {
    case WirePrecision::kFP32: {
      if (wire_bytes.size() != dst.size() * sizeof(float)) {
        return false;
      }
      if (!dst.empty()) {
        std::memcpy(dst.data(), wire_bytes.data(), wire_bytes.size());
      }
      return true;
    }
    case WirePrecision::kFP16: {
      if (wire_bytes.size() != dst.size() * sizeof(uint16_t)) {
        return false;
      }
      dequantize_fp16_block(wire_bytes.data(), dst.size(), dst.data());
      return true;
    }
    case WirePrecision::kBF16: {
      if (wire_bytes.size() != dst.size() * sizeof(uint16_t)) {
        return false;
      }
      dequantize_bf16_block(wire_bytes.data(), dst.size(), dst.data());
      return true;
    }
    case WirePrecision::kFP8_E4M3: {
      if (wire_bytes.size() < kFp8QuantHeaderBytes) {
        return false;
      }
      if (decode_le32(wire_bytes.data() + 0) != kFp8QuantMagic) {
        return false;
      }
      const uint32_t gs = decode_le32(wire_bytes.data() + 4);
      const uint64_t n64 = decode_le64(wire_bytes.data() + 8);
      if (gs == 0u || n64 != dst.size()) {
        return false;
      }
      const size_t n = dst.size();
      const size_t expected = quantized_wire_bytes(n, WirePrecision::kFP8_E4M3, gs);
      if (wire_bytes.size() != expected) {
        return false;
      }
      const size_t num_blocks = (n == 0u) ? 0u : ((n + gs - 1u) / gs);
      const uint8_t* scales_src = wire_bytes.data() + kFp8QuantHeaderBytes;
      const uint8_t* codes_src = scales_src + num_blocks * sizeof(float);

      for (size_t b = 0; b < num_blocks; ++b) {
        const size_t off = b * gs;
        const size_t len = std::min<size_t>(gs, n - off);
        const float scale = std::bit_cast<float>(decode_le32(scales_src + b * sizeof(float)));
        float* out = dst.data() + off;
        const uint8_t* codes = codes_src + off;

        size_t i = 0;
#if defined(__AVX2__)
        const __m256 vscale = _mm256_set1_ps(scale);
        for (; i + 8 <= len; i += 8) {
          alignas(32) uint32_t fbits[8] = {
              kFp8E4M3ToF32Bits[codes[i + 0]], kFp8E4M3ToF32Bits[codes[i + 1]],
              kFp8E4M3ToF32Bits[codes[i + 2]], kFp8E4M3ToF32Bits[codes[i + 3]],
              kFp8E4M3ToF32Bits[codes[i + 4]], kFp8E4M3ToF32Bits[codes[i + 5]],
              kFp8E4M3ToF32Bits[codes[i + 6]], kFp8E4M3ToF32Bits[codes[i + 7]],
          };
          const __m256 vf = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(fbits)));
          _mm256_storeu_ps(out + i, _mm256_mul_ps(vf, vscale));
        }
#endif
        for (; i < len; ++i) {
          out[i] = std::bit_cast<float>(kFp8E4M3ToF32Bits[codes[i]]) * scale;
        }
      }
      return true;
    }
  }
  return false;
}

size_t quantize_f32_bytes_to_wire(std::span<const uint8_t> f32_src_bytes,
                                  WirePrecision precision,
                                  std::span<uint8_t> dst,
                                  uint32_t group_size) noexcept {
  if ((f32_src_bytes.size() % sizeof(float)) != 0u) {
    return 0u;
  }
  const size_t n = f32_src_bytes.size() / sizeof(float);
  if (precision == WirePrecision::kFP32) {
    if (dst.size() < f32_src_bytes.size()) {
      return 0u;
    }
    if (!f32_src_bytes.empty()) {
      std::memcpy(dst.data(), f32_src_bytes.data(), f32_src_bytes.size());
    }
    return f32_src_bytes.size();
  }

  const uint32_t gs = (group_size == 0u) ? kDefaultQuantGroupSize : group_size;
  const size_t needed = quantized_wire_bytes(n, precision, gs);
  if (dst.size() < needed) {
    return 0u;
  }

  if (precision == WirePrecision::kFP16 || precision == WirePrecision::kBF16) {
    constexpr size_t kChunkElems = 1024u;
    alignas(32) float chunk[kChunkElems];
    size_t offset = 0u;
    while (offset < n) {
      const size_t cnt = std::min(kChunkElems, n - offset);
      std::memcpy(chunk, f32_src_bytes.data() + offset * sizeof(float), cnt * sizeof(float));
      if (precision == WirePrecision::kFP16) {
        quantize_fp16_block(chunk, cnt, dst.data() + offset * sizeof(uint16_t));
      } else {
        quantize_bf16_block(chunk, cnt, dst.data() + offset * sizeof(uint16_t));
      }
      offset += cnt;
    }
    return needed;
  }

  // FP8_E4M3 per-block symmetric quantization without strict-aliasing UB or heap allocation.
  const size_t num_blocks = (n == 0u) ? 0u : ((n + gs - 1u) / gs);
  encode_le32(dst.data() + 0, kFp8QuantMagic);
  encode_le32(dst.data() + 4, gs);
  encode_le64(dst.data() + 8, static_cast<uint64_t>(n));

  uint8_t* scales_dst = dst.data() + kFp8QuantHeaderBytes;
  uint8_t* codes_dst = scales_dst + num_blocks * sizeof(float);

  constexpr size_t kChunk = 256u;
  alignas(32) float chunk[kChunk];

  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t off = b * gs;
    const size_t len = std::min<size_t>(gs, n - off);

    if (len <= kChunk) {
      std::memcpy(chunk, f32_src_bytes.data() + off * sizeof(float), len * sizeof(float));
      const float amax = block_amax(chunk, len);
      const float scale = (amax > 0.0f) ? (amax / kFp8E4M3MaxFinite) : 1.0f;
      const float inv_scale = (amax > 0.0f) ? (kFp8E4M3MaxFinite / amax) : 0.0f;
      encode_le32(scales_dst + b * sizeof(float), std::bit_cast<uint32_t>(scale));
      quantize_fp8_e4m3_scaled_block(chunk, len, inv_scale, codes_dst + off);
      continue;
    }

    float amax = 0.0f;
    for (size_t sub = 0; sub < len; sub += kChunk) {
      const size_t cnt = std::min(kChunk, len - sub);
      std::memcpy(chunk, f32_src_bytes.data() + (off + sub) * sizeof(float), cnt * sizeof(float));
      const float cmax = block_amax(chunk, cnt);
      if (cmax > amax) {
        amax = cmax;
      }
    }

    const float scale = (amax > 0.0f) ? (amax / kFp8E4M3MaxFinite) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (kFp8E4M3MaxFinite / amax) : 0.0f;
    encode_le32(scales_dst + b * sizeof(float), std::bit_cast<uint32_t>(scale));

    for (size_t sub = 0; sub < len; sub += kChunk) {
      const size_t cnt = std::min(kChunk, len - sub);
      std::memcpy(chunk, f32_src_bytes.data() + (off + sub) * sizeof(float), cnt * sizeof(float));
      quantize_fp8_e4m3_scaled_block(chunk, cnt, inv_scale, codes_dst + off + sub);
    }
  }
  return needed;
}

bool dequantize_wire_to_f32_bytes(std::span<const uint8_t> wire_bytes,
                                  WirePrecision precision,
                                  std::vector<uint8_t>& out_f32_bytes) {
  const size_t n = quantized_wire_element_count(wire_bytes, precision);
  if (n == 0u && !wire_bytes.empty()) {
    // Allow valid 0-element FP8 header (16B) only when header matches n=0.
    if (!(precision == WirePrecision::kFP8_E4M3 && wire_bytes.size() == kFp8QuantHeaderBytes &&
          decode_le32(wire_bytes.data()) == kFp8QuantMagic &&
          decode_le64(wire_bytes.data() + 8) == 0u)) {
      return false;
    }
  }
  std::vector<float> tmp(n);
  if (!dequantize_kv_from_wire(wire_bytes, precision, tmp)) {
    return false;
  }
  out_f32_bytes.resize(n * sizeof(float));
  if (n > 0u) {
    std::memcpy(out_f32_bytes.data(), tmp.data(), out_f32_bytes.size());
  }
  return true;
}

QuantErrorMetrics compute_quant_error(std::span<const float> reference,
                                      std::span<const float> reconstructed,
                                      size_t wire_bytes) noexcept {
  QuantErrorMetrics m{};
  const size_t n = std::min(reference.size(), reconstructed.size());
  m.raw_f32_bytes = n * sizeof(float);
  m.wire_bytes = wire_bytes;
  if (wire_bytes > 0u) {
    m.compression_ratio = static_cast<double>(m.raw_f32_bytes) / static_cast<double>(wire_bytes);
  }
  if (n == 0u) {
    return m;
  }

  double sum_abs = 0.0;
  double sum_sq_err = 0.0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;
  double max_abs = 0.0;

  for (size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(reference[i]);
    const double b = static_cast<double>(reconstructed[i]);
    const double err = std::fabs(a - b);
    if (err > max_abs) {
      max_abs = err;
    }
    sum_abs += err;
    sum_sq_err += err * err;
    dot += a * b;
    norm_a += a * a;
    norm_b += b * b;
  }

  m.max_abs_err = max_abs;
  m.mean_abs_err = sum_abs / static_cast<double>(n);
  m.rmse = std::sqrt(sum_sq_err / static_cast<double>(n));
  const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
  m.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;
  return m;
}

}  // namespace kvmesh
