#include "kvmesh/kv_transport.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <new>

namespace kvmesh {

namespace {

inline constexpr uint32_t kShmControlMagic = 0x4B565348u;  // "KVSH"
inline constexpr uint32_t kShmControlVersion = 1u;
inline constexpr size_t kShmControlPageSize = 4096u;
inline constexpr size_t kCombinedHeaderBytes = kFrameHeaderSize + kKvLayerChunkHeaderSize;  // 80B
inline constexpr uint32_t kMaxShmSlotCapacity = kFrameHeaderSize + kMaxFramePayloadBytes;

constexpr bool is_power_of_two(uint32_t v) noexcept {
  return v >= 2u && ((v & (v - 1u)) == 0u);
}

constexpr uint32_t align_up_64(uint32_t v) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(v) + 63ULL) & ~63ULL);
}

bool is_valid_shm_name(const std::string& name) noexcept {
  // macOS Darwin enforces PSHMNAMLEN <= 31 bytes (including leading '/').
  return name.size() >= 2 && name.size() <= 30 && name[0] == '/' &&
         name.find('/', 1) == std::string::npos;
}

}  // namespace

std::string_view to_string(TransportStatus status) noexcept {
  switch (status) {
    case TransportStatus::kOk:
      return "ok";
    case TransportStatus::kWouldBlock:
      return "would_block";
    case TransportStatus::kTimeout:
      return "timeout";
    case TransportStatus::kClosed:
      return "closed";
    case TransportStatus::kCorruptFrame:
      return "corrupt_frame";
    case TransportStatus::kBufferTooSmall:
      return "buffer_too_small";
    case TransportStatus::kInvalidArgument:
      return "invalid_argument";
    case TransportStatus::kSystemError:
      return "system_error";
  }
  return "unknown";
}

std::string make_unique_shm_name(std::string_view tag) {
  static std::atomic<uint64_t> counter{1};
  const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
  const uint32_t pid = static_cast<uint32_t>(::getpid()) % 100000u;
  std::string clean_tag;
  clean_tag.reserve(8);
  for (char ch : tag) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
        (ch >= '0' && ch <= '9') || ch == '_') {
      clean_tag.push_back(ch);
      if (clean_tag.size() == 6) {
        break;
      }
    }
  }
  if (clean_tag.empty()) {
    clean_tag = "ch";
  }
  return "/kvm_" + clean_tag + "_" + std::to_string(pid) + "_" + std::to_string(seq);
}

// Placed at offset 0 of the mmap'd POSIX shared memory segment.
// Producer and consumer sequence counters are isolated onto distinct 64-byte
// cache lines to eliminate false sharing across CPU cores.
struct PosixShmTransport::ShmControlBlock {
  uint32_t magic = kShmControlMagic;
  uint32_t version = kShmControlVersion;
  uint32_t slot_count = 0;
  uint32_t slot_capacity = 0;
  uint64_t creator_pid = 0;

  alignas(64) std::atomic<uint32_t> ready{0};
  alignas(64) std::atomic<uint64_t> write_seq{0};
  alignas(64) std::atomic<uint64_t> read_seq{0};
  alignas(64) std::atomic<uint32_t> closed{0};
};

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "PosixShmTransport requires lock-free 64-bit atomics");

// ============================================================================
// ZeroCopyWriteSlot
// ============================================================================
PosixShmTransport::ZeroCopyWriteSlot::ZeroCopyWriteSlot(PosixShmTransport* owner,
                                                        uint64_t seq,
                                                        uint8_t* slot_base,
                                                        size_t slot_cap) noexcept
    : owner_(owner),
      seq_(seq),
      slot_base_(slot_base),
      slot_cap_(slot_cap),
      kv_buf_(slot_base + kCombinedHeaderBytes, slot_cap - kCombinedHeaderBytes),
      committed_(false) {}

PosixShmTransport::ZeroCopyWriteSlot::ZeroCopyWriteSlot(ZeroCopyWriteSlot&& other) noexcept
    : owner_(other.owner_),
      seq_(other.seq_),
      slot_base_(other.slot_base_),
      slot_cap_(other.slot_cap_),
      kv_buf_(other.kv_buf_),
      committed_(other.committed_) {
  other.owner_ = nullptr;
  other.committed_ = true;
}

PosixShmTransport::ZeroCopyWriteSlot& PosixShmTransport::ZeroCopyWriteSlot::operator=(
    ZeroCopyWriteSlot&& other) noexcept {
  if (this != &other) {
    owner_ = other.owner_;
    seq_ = other.seq_;
    slot_base_ = other.slot_base_;
    slot_cap_ = other.slot_cap_;
    kv_buf_ = other.kv_buf_;
    committed_ = other.committed_;
    other.owner_ = nullptr;
    other.committed_ = true;
  }
  return *this;
}

TransportStatus PosixShmTransport::ZeroCopyWriteSlot::commit(
    const KvLayerChunkHeader& meta, uint8_t extra_flags) noexcept {
  return commit_internal(meta, extra_flags, /*count_zero_copy=*/true);
}

TransportStatus PosixShmTransport::ZeroCopyWriteSlot::commit_internal(
    const KvLayerChunkHeader& meta, uint8_t extra_flags, bool count_zero_copy) noexcept {
  if (!valid()) {
    return TransportStatus::kInvalidArgument;
  }
  if (meta.kv_bytes > kv_buf_.size()) {
    return TransportStatus::kBufferTooSmall;
  }

  // Encode KvLayerChunkHeader directly into slot[32..80).
  const WireStatus meta_st = encode_kv_layer_chunk_header(
      std::span<uint8_t>(slot_base_ + kFrameHeaderSize, kKvLayerChunkHeaderSize), meta);
  if (meta_st != WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  const size_t payload_len = kKvLayerChunkHeaderSize + static_cast<size_t>(meta.kv_bytes);
  uint8_t flags = static_cast<uint8_t>((count_zero_copy ? kFrameFlagZeroCopy : kFrameFlagNone) |
                                       extra_flags);
  if (owner_->verify_crc_) {
    flags = static_cast<uint8_t>(flags | kFrameFlagVerifyCrc);
  }

  FrameHeader hdr{};
  hdr.msg_type = MessageType::kKvLayerChunk;
  hdr.flags = flags;
  hdr.payload_len = static_cast<uint32_t>(payload_len);
  hdr.seq_id = seq_;
  hdr.payload_crc32 = owner_->verify_crc_
                          ? crc32_compute(std::span<const uint8_t>(
                                slot_base_ + kFrameHeaderSize, payload_len))
                          : 0u;

  const WireStatus hdr_st =
      encode_frame_header(std::span<uint8_t>(slot_base_, kFrameHeaderSize), hdr);
  if (hdr_st != WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  committed_ = true;
  owner_->commit_write_seq(seq_ + 1, kFrameHeaderSize + payload_len, count_zero_copy);
  owner_ = nullptr;
  return TransportStatus::kOk;
}

// ============================================================================
// ZeroCopyReadSlot
// ============================================================================
PosixShmTransport::ZeroCopyReadSlot::ZeroCopyReadSlot(PosixShmTransport* owner,
                                                      uint64_t ring_seq,
                                                      KvLayerChunkHeader meta,
                                                      std::span<const uint8_t> kv_data,
                                                      uint64_t seq_id,
                                                      uint8_t frame_flags) noexcept
    : owner_(owner),
      ring_seq_(ring_seq),
      meta_(meta),
      kv_data_(kv_data),
      seq_id_(seq_id),
      frame_flags_(frame_flags),
      released_(false) {}

PosixShmTransport::ZeroCopyReadSlot::~ZeroCopyReadSlot() {
  release();
}

PosixShmTransport::ZeroCopyReadSlot::ZeroCopyReadSlot(ZeroCopyReadSlot&& other) noexcept
    : owner_(other.owner_),
      ring_seq_(other.ring_seq_),
      meta_(other.meta_),
      kv_data_(other.kv_data_),
      seq_id_(other.seq_id_),
      frame_flags_(other.frame_flags_),
      released_(other.released_) {
  other.owner_ = nullptr;
  other.released_ = true;
}

PosixShmTransport::ZeroCopyReadSlot& PosixShmTransport::ZeroCopyReadSlot::operator=(
    ZeroCopyReadSlot&& other) noexcept {
  if (this != &other) {
    release();
    owner_ = other.owner_;
    ring_seq_ = other.ring_seq_;
    meta_ = other.meta_;
    kv_data_ = other.kv_data_;
    seq_id_ = other.seq_id_;
    frame_flags_ = other.frame_flags_;
    released_ = other.released_;
    other.owner_ = nullptr;
    other.released_ = true;
  }
  return *this;
}

void PosixShmTransport::ZeroCopyReadSlot::release() noexcept {
  release_internal(/*count_zero_copy=*/true);
}

void PosixShmTransport::ZeroCopyReadSlot::release_internal(bool count_zero_copy) noexcept {
  if (owner_ != nullptr && !released_) {
    const size_t total = kCombinedHeaderBytes + kv_data_.size();
    released_ = true;
    owner_->commit_read_seq(ring_seq_ + 1, total, count_zero_copy);
    owner_ = nullptr;
  }
}

// ============================================================================
// PosixShmTransport Lifecycle
// ============================================================================
std::unique_ptr<PosixShmTransport> PosixShmTransport::create(
    const ShmTransportConfig& cfg, TransportStatus* out_status) {
  static_assert(sizeof(ShmControlBlock) <= kShmControlPageSize,
                "ShmControlBlock must fit in a single 4KB page");
  auto set_status = [&](TransportStatus s) {
    if (out_status != nullptr) {
      *out_status = s;
    }
  };

  if (!is_valid_shm_name(cfg.shm_name) || !is_power_of_two(cfg.slot_count) ||
      cfg.slot_capacity <= kCombinedHeaderBytes ||
      cfg.slot_capacity > kMaxShmSlotCapacity) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }

  const uint32_t aligned_slot_cap = align_up_64(cfg.slot_capacity);
  if (aligned_slot_cap < cfg.slot_capacity || (aligned_slot_cap & 63u) != 0u ||
      aligned_slot_cap > kMaxShmSlotCapacity + 64u) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }
  const uint64_t slots_bytes =
      static_cast<uint64_t>(cfg.slot_count) * static_cast<uint64_t>(aligned_slot_cap);
  if (slots_bytes > (1ULL << 34)) {  // Guard against absurd/overflowing segment sizes
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }
  const size_t total_bytes = kShmControlPageSize + static_cast<size_t>(slots_bytes);

  // Clean up any stale segment with the same name before exclusive creation.
  ::shm_unlink(cfg.shm_name.c_str());

  const int fd = ::shm_open(cfg.shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0) {
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
    ::close(fd);
    ::shm_unlink(cfg.shm_name.c_str());
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    ::shm_unlink(cfg.shm_name.c_str());
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  std::memset(ptr, 0, kShmControlPageSize);
  auto* ctrl = std::construct_at(static_cast<ShmControlBlock*>(ptr));
  ctrl->magic = kShmControlMagic;
  ctrl->version = kShmControlVersion;
  ctrl->slot_count = cfg.slot_count;
  ctrl->slot_capacity = aligned_slot_cap;
  ctrl->creator_pid = static_cast<uint64_t>(::getpid());
  ctrl->write_seq.store(0, std::memory_order_relaxed);
  ctrl->read_seq.store(0, std::memory_order_relaxed);
  ctrl->closed.store(0, std::memory_order_relaxed);
  // Release fence ensures all geometry & sequence fields are visible on weakly
  // ordered architectures (ARM64) before attach() observes ready == 1.
  ctrl->ready.store(1u, std::memory_order_release);

  auto transport = std::unique_ptr<PosixShmTransport>(new PosixShmTransport());
  transport->shm_name_ = cfg.shm_name;
  transport->fd_ = fd;
  transport->is_owner_ = true;
  transport->verify_crc_ = cfg.verify_crc;
  transport->mapped_ptr_ = ptr;
  transport->mapped_bytes_ = total_bytes;
  transport->ctrl_ = ctrl;
  transport->slots_base_ = static_cast<uint8_t*>(ptr) + kShmControlPageSize;
  transport->slot_count_ = cfg.slot_count;
  transport->slot_capacity_ = aligned_slot_cap;

  set_status(TransportStatus::kOk);
  return transport;
}

std::unique_ptr<PosixShmTransport> PosixShmTransport::attach(
    const std::string& shm_name, bool verify_crc, TransportStatus* out_status) {
  auto set_status = [&](TransportStatus s) {
    if (out_status != nullptr) {
      *out_status = s;
    }
  };

  if (!is_valid_shm_name(shm_name)) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }

  const int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
  if (fd < 0) {
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  // Verify the backing file is sized to at least the control page before mmap
  // so an early attach() racing ftruncate() cannot trigger SIGBUS.
  struct stat st_buf {};
  if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(kShmControlPageSize)) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  // Map control page first to inspect ring geometry safely.
  void* ctrl_ptr = ::mmap(nullptr, kShmControlPageSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ctrl_ptr == MAP_FAILED) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  const auto* probe = static_cast<const ShmControlBlock*>(ctrl_ptr);
  bool is_ready = false;
  for (int spin = 0; spin < 200; ++spin) {
    if (probe->ready.load(std::memory_order_acquire) == 1u) {
      is_ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  const uint32_t magic = probe->magic;
  const uint32_t version = probe->version;
  const uint32_t slot_count = probe->slot_count;
  const uint32_t slot_capacity = probe->slot_capacity;
  ::munmap(ctrl_ptr, kShmControlPageSize);

  if (!is_ready || magic != kShmControlMagic || version != kShmControlVersion ||
      !is_power_of_two(slot_count) || slot_capacity <= kCombinedHeaderBytes ||
      slot_capacity > kMaxShmSlotCapacity + 64u || (slot_capacity & 63u) != 0u) {
    ::close(fd);
    set_status(TransportStatus::kCorruptFrame);
    return nullptr;
  }

  const uint64_t total_bytes_u64 =
      static_cast<uint64_t>(kShmControlPageSize) +
      static_cast<uint64_t>(slot_count) * static_cast<uint64_t>(slot_capacity);
  if (::fstat(fd, &st_buf) != 0 ||
      static_cast<uint64_t>(st_buf.st_size) < total_bytes_u64) {
    ::close(fd);
    set_status(TransportStatus::kCorruptFrame);
    return nullptr;
  }

  const size_t total_bytes = static_cast<size_t>(total_bytes_u64);
  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  auto transport = std::unique_ptr<PosixShmTransport>(new PosixShmTransport());
  transport->shm_name_ = shm_name;
  transport->fd_ = fd;
  transport->is_owner_ = false;
  transport->verify_crc_ = verify_crc;
  transport->mapped_ptr_ = ptr;
  transport->mapped_bytes_ = total_bytes;
  transport->ctrl_ = static_cast<ShmControlBlock*>(ptr);
  transport->slots_base_ = static_cast<uint8_t*>(ptr) + kShmControlPageSize;
  transport->slot_count_ = slot_count;
  transport->slot_capacity_ = slot_capacity;

  set_status(TransportStatus::kOk);
  return transport;
}

PosixShmTransport::~PosixShmTransport() {
  close();
  if (mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED) {
    ::munmap(mapped_ptr_, mapped_bytes_);
    mapped_ptr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  if (is_owner_ && !shm_name_.empty()) {
    ::shm_unlink(shm_name_.c_str());
  }
}

void PosixShmTransport::close() noexcept {
  if (ctrl_ != nullptr) {
    ctrl_->closed.store(1u, std::memory_order_release);
  }
}

size_t PosixShmTransport::max_kv_payload_bytes() const noexcept {
  return slot_capacity_ > kCombinedHeaderBytes ? (slot_capacity_ - kCombinedHeaderBytes) : 0u;
}

uint64_t PosixShmTransport::queued_slots() const noexcept {
  if (ctrl_ == nullptr) {
    return 0;
  }
  const uint64_t w = ctrl_->write_seq.load(std::memory_order_acquire);
  const uint64_t r = ctrl_->read_seq.load(std::memory_order_acquire);
  return (w >= r) ? (w - r) : 0;
}

uint8_t* PosixShmTransport::slot_ptr(uint64_t seq) noexcept {
  const uint64_t idx = seq & static_cast<uint64_t>(slot_count_ - 1u);
  return slots_base_ + idx * slot_capacity_;
}

const uint8_t* PosixShmTransport::slot_ptr(uint64_t seq) const noexcept {
  const uint64_t idx = seq & static_cast<uint64_t>(slot_count_ - 1u);
  return slots_base_ + idx * slot_capacity_;
}

std::span<uint8_t> PosixShmTransport::raw_slot_bytes_for_testing(uint32_t slot_index) noexcept {
  if (slots_base_ == nullptr || slot_index >= slot_count_) {
    return {};
  }
  return std::span<uint8_t>(slots_base_ + static_cast<size_t>(slot_index) * slot_capacity_,
                            slot_capacity_);
}

void PosixShmTransport::commit_write_seq(uint64_t next_seq,
                                         size_t bytes_written,
                                         bool zero_copy) noexcept {
  ctrl_->write_seq.store(next_seq, std::memory_order_release);
  chunks_sent_.fetch_add(1, std::memory_order_relaxed);
  bytes_sent_.fetch_add(bytes_written, std::memory_order_relaxed);
  if (zero_copy) {
    zero_copy_sends_.fetch_add(1, std::memory_order_relaxed);
  }
}

void PosixShmTransport::commit_read_seq(uint64_t next_seq,
                                        size_t bytes_read,
                                        bool zero_copy) noexcept {
  ctrl_->read_seq.store(next_seq, std::memory_order_release);
  chunks_recv_.fetch_add(1, std::memory_order_relaxed);
  bytes_recv_.fetch_add(bytes_read, std::memory_order_relaxed);
  if (zero_copy) {
    zero_copy_recvs_.fetch_add(1, std::memory_order_relaxed);
  }
}

MemoryRegionHandle PosixShmTransport::register_memory_region(void* ptr, size_t size_bytes) {
  MemoryRegionHandle handle{};
  handle.region_id = next_region_id_.fetch_add(1, std::memory_order_relaxed);
  handle.base_ptr = ptr;
  handle.size_bytes = size_bytes;
  handle.is_registered = (ptr != nullptr && size_bytes > 0);
  return handle;
}

TransportStatus PosixShmTransport::acquire_write_slot(ZeroCopyWriteSlot& out_slot,
                                                      std::chrono::milliseconds timeout) {
  if (ctrl_ == nullptr) {
    return TransportStatus::kClosed;
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  uint32_t spins = 0;

  while (true) {
    if (ctrl_->closed.load(std::memory_order_acquire) != 0u) {
      return TransportStatus::kClosed;
    }
    const uint64_t w = ctrl_->write_seq.load(std::memory_order_relaxed);
    const uint64_t r = ctrl_->read_seq.load(std::memory_order_acquire);
    if ((w - r) < slot_count_) {
      out_slot = ZeroCopyWriteSlot(this, w, slot_ptr(w), slot_capacity_);
      return TransportStatus::kOk;
    }
    if (timeout.count() == 0) {
      return TransportStatus::kWouldBlock;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return TransportStatus::kTimeout;
    }
    if (spins == 0) {
      backpressure_waits_.fetch_add(1, std::memory_order_relaxed);
    }
    ++spins;
    if (spins < 64) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(25));
    }
  }
}

TransportStatus PosixShmTransport::acquire_read_slot(ZeroCopyReadSlot& out_slot,
                                                     std::chrono::milliseconds timeout) {
  if (ctrl_ == nullptr) {
    return TransportStatus::kClosed;
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  uint32_t spins = 0;

  while (true) {
    const uint64_t r = ctrl_->read_seq.load(std::memory_order_relaxed);
    const uint64_t w = ctrl_->write_seq.load(std::memory_order_acquire);
    if (w > r) {
      const uint8_t* raw_slot = slot_ptr(r);
      FrameHeader hdr{};
      std::span<const uint8_t> payload{};
      const WireStatus wst = decode_frame_view(
          std::span<const uint8_t>(raw_slot, slot_capacity_), hdr, payload, verify_crc_);
      if (wst != WireStatus::kOk || hdr.msg_type != MessageType::kKvLayerChunk) {
        // Consume the corrupted slot so the ring never deadlocks permanently.
        ctrl_->read_seq.store(r + 1, std::memory_order_release);
        crc_errors_.fetch_add(1, std::memory_order_relaxed);
        return TransportStatus::kCorruptFrame;
      }

      KvLayerChunkHeader meta{};
      const WireStatus mst = decode_kv_layer_chunk_header(payload, meta);
      if (mst != WireStatus::kOk ||
          payload.size() != kKvLayerChunkHeaderSize + static_cast<size_t>(meta.kv_bytes)) {
        ctrl_->read_seq.store(r + 1, std::memory_order_release);
        crc_errors_.fetch_add(1, std::memory_order_relaxed);
        return TransportStatus::kCorruptFrame;
      }

      const std::span<const uint8_t> kv_view = payload.subspan(kKvLayerChunkHeaderSize);
      out_slot = ZeroCopyReadSlot(this, r, meta, kv_view, hdr.seq_id, hdr.flags);
      return TransportStatus::kOk;
    }

    if (ctrl_->closed.load(std::memory_order_acquire) != 0u) {
      return TransportStatus::kClosed;
    }
    if (timeout.count() == 0) {
      return TransportStatus::kWouldBlock;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return TransportStatus::kTimeout;
    }
    ++spins;
    if (spins < 64) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(25));
    }
  }
}

TransportStatus PosixShmTransport::send_chunk(const KvLayerChunkHeader& meta,
                                              std::span<const uint8_t> kv_payload,
                                              std::chrono::milliseconds timeout) {
  if (kv_payload.size() > max_kv_payload_bytes()) {
    return TransportStatus::kBufferTooSmall;
  }
  ZeroCopyWriteSlot slot;
  const TransportStatus st = acquire_write_slot(slot, timeout);
  if (st != TransportStatus::kOk) {
    return st;
  }

  KvLayerChunkHeader adjusted = meta;
  adjusted.kv_bytes = kv_payload.size();
  if (!kv_payload.empty()) {
    std::memcpy(slot.kv_payload_buffer().data(), kv_payload.data(), kv_payload.size());
  }
  return slot.commit_internal(adjusted, kFrameFlagNone, /*count_zero_copy=*/false);
}

TransportStatus PosixShmTransport::recv_chunk(KvChunkPacket& out_packet,
                                              std::chrono::milliseconds timeout) {
  ZeroCopyReadSlot slot;
  const TransportStatus st = acquire_read_slot(slot, timeout);
  if (st != TransportStatus::kOk) {
    return st;
  }

  out_packet.meta = slot.meta();
  out_packet.seq_id = slot.seq_id();
  out_packet.frame_flags = slot.frame_flags();
  out_packet.kv_data.assign(slot.kv_payload().begin(), slot.kv_payload().end());
  slot.release_internal(/*count_zero_copy=*/false);
  return TransportStatus::kOk;
}

TransportStatsSnapshot PosixShmTransport::stats() const noexcept {
  TransportStatsSnapshot snap{};
  snap.chunks_sent = chunks_sent_.load(std::memory_order_relaxed);
  snap.chunks_recv = chunks_recv_.load(std::memory_order_relaxed);
  snap.bytes_sent = bytes_sent_.load(std::memory_order_relaxed);
  snap.bytes_recv = bytes_recv_.load(std::memory_order_relaxed);
  snap.crc_errors = crc_errors_.load(std::memory_order_relaxed);
  snap.zero_copy_sends = zero_copy_sends_.load(std::memory_order_relaxed);
  snap.zero_copy_recvs = zero_copy_recvs_.load(std::memory_order_relaxed);
  snap.backpressure_waits = backpressure_waits_.load(std::memory_order_relaxed);
  return snap;
}

}  // namespace kvmesh
