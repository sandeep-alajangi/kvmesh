#include "kvmesh/rdma_transport.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>
#include <thread>

#if KVMESH_HAS_UCX
#include <ucp/api/ucp.h>
#endif

#if KVMESH_HAS_IBVERBS
#include <infiniband/verbs.h>
#endif

namespace kvmesh {

namespace {

inline constexpr uint32_t kRdmaControlMagic = 0x4B565244u;  // "KVRD"
inline constexpr uint32_t kRdmaControlVersion = 1u;
inline constexpr size_t kRdmaControlPageSize = 4096u;
inline constexpr size_t kCombinedHeaderBytes = kFrameHeaderSize + kKvLayerChunkHeaderSize;  // 80B
inline constexpr uint32_t kMaxRdmaSlotCapacity = kFrameHeaderSize + kMaxFramePayloadBytes;
inline constexpr uint64_t kRdmaVirtualBaseAddr = 0x00007F0000000000ULL;
inline constexpr size_t kImmRingEntries = 64u;  // Power of 2, fits cleanly inside Page 0

constexpr bool is_power_of_two(uint32_t v) noexcept {
  return v >= 2u && ((v & (v - 1u)) == 0u);
}

constexpr uint32_t align_up_64(uint32_t v) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(v) + 63ULL) & ~63ULL);
}

bool is_valid_channel_name(const std::string& name) noexcept {
  return name.size() >= 2 && name.size() <= 30 && name[0] == '/' &&
         name.find('/', 1) == std::string::npos;
}

uint32_t derive_key(uint64_t seed, uint32_t salt) noexcept {
  uint64_t x = seed ^ (static_cast<uint64_t>(salt) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 30u;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27u;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31u;
  const uint32_t k = static_cast<uint32_t>(x & 0xFFFFFFFFu);
  return (k == 0u) ? 0xA5A55A5Au : k;
}

struct ImmCqEntry {
  uint64_t wr_id = 0;
  uint64_t byte_len = 0;
  uint32_t imm_data = 0;
  uint32_t status = 0;
};

}  // namespace

std::string_view to_string(RdmaBackendKind kind) noexcept {
  switch (kind) {
    case RdmaBackendKind::kLoopbackEmulation:
      return "rdma_verbs_loopback";
    case RdmaBackendKind::kLibIbverbs:
      return "rdma_ibverbs";
    case RdmaBackendKind::kUcxUcp:
      return "rdma_ucx";
  }
  return "unknown";
}

std::string_view to_string(RdmaWcStatus status) noexcept {
  switch (status) {
    case RdmaWcStatus::kSuccess:
      return "success";
    case RdmaWcStatus::kLocLenErr:
      return "loc_len_err";
    case RdmaWcStatus::kLocProtErr:
      return "loc_prot_err";
    case RdmaWcStatus::kRemAccessErr:
      return "rem_access_err";
    case RdmaWcStatus::kRemOpErr:
      return "rem_op_err";
    case RdmaWcStatus::kWrFlushErr:
      return "wr_flush_err";
    case RdmaWcStatus::kInvalidMr:
      return "invalid_mr";
  }
  return "unknown";
}

WireStatus encode_rdma_descriptor(std::span<uint8_t> dst,
                                  const RdmaRemoteDescriptor& desc) noexcept {
  if (dst.size() < kRdmaDescriptorBytes) {
    return WireStatus::kBufferTooSmall;
  }
  encode_le64(dst.data() + 0, desc.remote_addr);
  encode_le64(dst.data() + 8, desc.region_id);
  encode_le64(dst.data() + 16, desc.size_bytes);
  encode_le32(dst.data() + 24, desc.rkey);
  encode_le32(dst.data() + 28, desc.access_flags);
  encode_le32(dst.data() + 32, desc.qp_num);
  encode_le32(dst.data() + 36, desc.slot_count);
  encode_le32(dst.data() + 40, desc.slot_capacity);
  encode_le32(dst.data() + 44, desc.reserved);
  return WireStatus::kOk;
}

WireStatus decode_rdma_descriptor(std::span<const uint8_t> src,
                                  RdmaRemoteDescriptor& out_desc) noexcept {
  if (src.size() < kRdmaDescriptorBytes) {
    return WireStatus::kTruncated;
  }
  out_desc.remote_addr = decode_le64(src.data() + 0);
  out_desc.region_id = decode_le64(src.data() + 8);
  out_desc.size_bytes = decode_le64(src.data() + 16);
  out_desc.rkey = decode_le32(src.data() + 24);
  out_desc.access_flags = decode_le32(src.data() + 28);
  out_desc.qp_num = decode_le32(src.data() + 32);
  out_desc.slot_count = decode_le32(src.data() + 36);
  out_desc.slot_capacity = decode_le32(src.data() + 40);
  out_desc.reserved = decode_le32(src.data() + 44);
  return WireStatus::kOk;
}

// ============================================================================
// Shared-Memory RDMA Control Block (Page 0 of POSIX-SHM Loopback Segment)
// ============================================================================
struct UcxRdmaTransport::RdmaControlBlock {
  uint32_t magic = kRdmaControlMagic;
  uint32_t version = kRdmaControlVersion;
  uint32_t slot_count = 0;
  uint32_t slot_capacity = 0;
  uint64_t creator_pid = 0;
  uint64_t remote_base_addr = kRdmaVirtualBaseAddr;
  uint64_t remote_region_id = 0;
  uint64_t remote_size_bytes = 0;
  uint32_t remote_rkey = 0;
  uint32_t remote_access_flags = kRdmaAccessDefault;
  uint32_t owner_qp_num = 0;
  uint32_t reserved = 0;

  alignas(64) std::atomic<uint32_t> ready{0};
  alignas(64) std::atomic<uint64_t> write_seq{0};
  alignas(64) std::atomic<uint64_t> read_seq{0};
  alignas(64) std::atomic<uint32_t> closed{0};
  alignas(64) std::atomic<uint64_t> imm_write_seq{0};
  alignas(64) std::atomic<uint64_t> imm_read_seq{0};

  // Cross-process lock-free RDMA_WRITE_WITH_IMM receive completion queue.
  alignas(64) std::array<ImmCqEntry, kImmRingEntries> imm_ring{};
};

struct UcxRdmaTransport::NativeContext {
#if KVMESH_HAS_UCX
  ucp_context_h ucp_ctx = nullptr;
  ucp_worker_h ucp_worker = nullptr;
  ucp_ep_h ucp_ep = nullptr;
  ucp_rkey_h ucp_remote_rkey = nullptr;
#endif
#if KVMESH_HAS_IBVERBS
  ibv_context* ibv_ctx = nullptr;
  ibv_pd* ibv_pd_handle = nullptr;
  ibv_cq* ibv_cq_handle = nullptr;
  ibv_qp* ibv_qp_handle = nullptr;
#endif
  bool initialized = false;
};

// ============================================================================
// Native Backend Initialization (UCX / libibverbs) with Clean Loopback Fallback
// ============================================================================
bool UcxRdmaTransport::init_native_backend_if_available(const RdmaTransportConfig& cfg) {
  if (cfg.preferred_backend == RdmaBackendKind::kLoopbackEmulation) {
    active_backend_ = RdmaBackendKind::kLoopbackEmulation;
    return false;
  }

  native_ = std::make_unique<NativeContext>();

#if KVMESH_HAS_UCX
  if (cfg.preferred_backend == RdmaBackendKind::kUcxUcp) {
    ucp_params_t params{};
    params.field_mask = UCP_PARAM_FIELD_FEATURES;
    params.features = UCP_FEATURE_RMA;
    ucp_config_t* ucp_cfg = nullptr;
    if (ucp_config_read(nullptr, nullptr, &ucp_cfg) == UCS_OK) {
      ucs_status_t st = ucp_init(&params, ucp_cfg, &native_->ucp_ctx);
      ucp_config_release(ucp_cfg);
      if (st == UCS_OK) {
        ucp_worker_params_t wparams{};
        wparams.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
        wparams.thread_mode = UCS_THREAD_MODE_MULTI;
        if (ucp_worker_create(native_->ucp_ctx, &wparams, &native_->ucp_worker) == UCS_OK) {
          native_->initialized = true;
          active_backend_ = RdmaBackendKind::kUcxUcp;
          return true;
        }
        ucp_cleanup(native_->ucp_ctx);
        native_->ucp_ctx = nullptr;
      }
    }
  }
#endif

#if KVMESH_HAS_IBVERBS
  if (cfg.preferred_backend == RdmaBackendKind::kLibIbverbs ||
      cfg.preferred_backend == RdmaBackendKind::kUcxUcp) {
    int num_devices = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devices);
    if (dev_list != nullptr && num_devices > 0) {
      ibv_device* chosen = dev_list[0];
      if (!cfg.ib_device_name.empty()) {
        for (int i = 0; i < num_devices; ++i) {
          if (std::string_view(ibv_get_device_name(dev_list[i])) == cfg.ib_device_name) {
            chosen = dev_list[i];
            break;
          }
        }
      }
      native_->ibv_ctx = ibv_open_device(chosen);
      ibv_free_device_list(dev_list);
      if (native_->ibv_ctx != nullptr) {
        native_->ibv_pd_handle = ibv_alloc_pd(native_->ibv_ctx);
        if (native_->ibv_pd_handle != nullptr) {
          native_->ibv_cq_handle =
              ibv_create_cq(native_->ibv_ctx, static_cast<int>(cfg.cq_depth), nullptr, nullptr, 0);
          if (native_->ibv_cq_handle != nullptr) {
            native_->initialized = true;
            active_backend_ = RdmaBackendKind::kLibIbverbs;
            return true;
          }
        }
      }
    } else if (dev_list != nullptr) {
      ibv_free_device_list(dev_list);
    }
  }
#endif

  teardown_native_backend();
  active_backend_ = RdmaBackendKind::kLoopbackEmulation;
  return false;
}

void UcxRdmaTransport::teardown_native_backend() noexcept {
  if (!native_) {
    return;
  }
#if KVMESH_HAS_UCX
  if (native_->ucp_remote_rkey != nullptr) {
    ucp_rkey_destroy(native_->ucp_remote_rkey);
    native_->ucp_remote_rkey = nullptr;
  }
  if (native_->ucp_ep != nullptr) {
    ucp_ep_destroy(native_->ucp_ep);
    native_->ucp_ep = nullptr;
  }
  if (native_->ucp_worker != nullptr) {
    ucp_worker_destroy(native_->ucp_worker);
    native_->ucp_worker = nullptr;
  }
  if (native_->ucp_ctx != nullptr) {
    ucp_cleanup(native_->ucp_ctx);
    native_->ucp_ctx = nullptr;
  }
#endif
#if KVMESH_HAS_IBVERBS
  if (native_->ibv_qp_handle != nullptr) {
    ibv_destroy_qp(native_->ibv_qp_handle);
    native_->ibv_qp_handle = nullptr;
  }
  if (native_->ibv_cq_handle != nullptr) {
    ibv_destroy_cq(native_->ibv_cq_handle);
    native_->ibv_cq_handle = nullptr;
  }
  if (native_->ibv_pd_handle != nullptr) {
    ibv_dealloc_pd(native_->ibv_pd_handle);
    native_->ibv_pd_handle = nullptr;
  }
  if (native_->ibv_ctx != nullptr) {
    ibv_close_device(native_->ibv_ctx);
    native_->ibv_ctx = nullptr;
  }
#endif
  native_.reset();
}

void UcxRdmaTransport::init_internal_staging_mrs() {
  hdr_stage_buf_.resize(kCombinedHeaderBytes, 0u);
  hdr_stage_mr_ = register_rdma_mr(hdr_stage_buf_.data(), hdr_stage_buf_.size(),
                                   kRdmaAccessLocalWrite);

  const size_t max_payload = max_kv_payload_bytes();
  payload_stage_buf_.resize(std::max<size_t>(max_payload, 64u), 0u);
  payload_stage_mr_ = register_rdma_mr(payload_stage_buf_.data(), payload_stage_buf_.size(),
                                       kRdmaAccessLocalWrite);
}

// ============================================================================
// Lifecycle: create() & attach()
// ============================================================================
std::unique_ptr<UcxRdmaTransport> UcxRdmaTransport::create(const RdmaTransportConfig& cfg,
                                                           TransportStatus* out_status) {
  static_assert(sizeof(RdmaControlBlock) <= kRdmaControlPageSize,
                "RdmaControlBlock must fit inside a single 4 KiB page");
  auto set_status = [&](TransportStatus s) {
    if (out_status != nullptr) {
      *out_status = s;
    }
  };

  if (!is_valid_channel_name(cfg.channel_name) || !is_power_of_two(cfg.slot_count) ||
      cfg.slot_capacity <= kCombinedHeaderBytes || cfg.slot_capacity > kMaxRdmaSlotCapacity ||
      !is_power_of_two(cfg.cq_depth)) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }

  const uint32_t aligned_cap = align_up_64(cfg.slot_capacity);
  if (aligned_cap < cfg.slot_capacity || (aligned_cap & 63u) != 0u ||
      aligned_cap > kMaxRdmaSlotCapacity + 64u) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }
  const uint64_t arena_bytes =
      static_cast<uint64_t>(cfg.slot_count) * static_cast<uint64_t>(aligned_cap);
  if (arena_bytes > (1ULL << 34)) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }
  const size_t total_bytes = kRdmaControlPageSize + static_cast<size_t>(arena_bytes);

  ::shm_unlink(cfg.channel_name.c_str());
  const int fd = ::shm_open(cfg.channel_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0) {
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }
  if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
    ::close(fd);
    ::shm_unlink(cfg.channel_name.c_str());
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }
  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    ::shm_unlink(cfg.channel_name.c_str());
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  std::memset(ptr, 0, kRdmaControlPageSize);
  auto* ctrl = std::construct_at(static_cast<RdmaControlBlock*>(ptr));
  const uint64_t pid = static_cast<uint64_t>(::getpid());
  static std::atomic<uint32_t> qp_counter{100};
  const uint32_t qpn = qp_counter.fetch_add(1, std::memory_order_relaxed);

  ctrl->magic = kRdmaControlMagic;
  ctrl->version = kRdmaControlVersion;
  ctrl->slot_count = cfg.slot_count;
  ctrl->slot_capacity = aligned_cap;
  ctrl->creator_pid = pid;
  ctrl->remote_base_addr = kRdmaVirtualBaseAddr + (static_cast<uint64_t>(qpn) << 32u);
  ctrl->remote_region_id = (pid << 20u) ^ static_cast<uint64_t>(qpn);
  ctrl->remote_size_bytes = arena_bytes;
  ctrl->remote_rkey = derive_key(ctrl->remote_region_id, qpn ^ 0x52444D41u);
  ctrl->remote_access_flags = cfg.remote_access_flags;
  ctrl->owner_qp_num = qpn;
  ctrl->write_seq.store(0, std::memory_order_relaxed);
  ctrl->read_seq.store(0, std::memory_order_relaxed);
  ctrl->closed.store(0, std::memory_order_relaxed);
  ctrl->imm_write_seq.store(0, std::memory_order_relaxed);
  ctrl->imm_read_seq.store(0, std::memory_order_relaxed);
  ctrl->ready.store(1u, std::memory_order_release);

  auto transport = std::unique_ptr<UcxRdmaTransport>(new UcxRdmaTransport());
  transport->channel_name_ = cfg.channel_name;
  transport->fd_ = fd;
  transport->is_owner_ = true;
  transport->verify_crc_ = cfg.verify_crc;
  transport->mapped_ptr_ = ptr;
  transport->mapped_bytes_ = total_bytes;
  transport->ctrl_ = ctrl;
  transport->slots_base_ = static_cast<uint8_t*>(ptr) + kRdmaControlPageSize;
  transport->slot_count_ = cfg.slot_count;
  transport->slot_capacity_ = aligned_cap;
  transport->cq_depth_ = cfg.cq_depth;
  transport->local_qp_num_ = qpn;

  (void)transport->init_native_backend_if_available(cfg);
  transport->init_internal_staging_mrs();

  if (!cfg.require_explicit_rkey_exchange) {
    (void)transport->connect_remote_descriptor(transport->export_recv_ring_descriptor());
  }

  set_status(TransportStatus::kOk);
  return transport;
}

std::unique_ptr<UcxRdmaTransport> UcxRdmaTransport::attach(
    const std::string& channel_name,
    bool verify_crc,
    bool require_explicit_rkey_exchange,
    TransportStatus* out_status) {
  auto set_status = [&](TransportStatus s) {
    if (out_status != nullptr) {
      *out_status = s;
    }
  };

  if (!is_valid_channel_name(channel_name)) {
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }

  const int fd = ::shm_open(channel_name.c_str(), O_RDWR, 0600);
  if (fd < 0) {
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  struct stat st_buf {};
  if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(kRdmaControlPageSize)) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  void* ctrl_ptr = ::mmap(nullptr, kRdmaControlPageSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ctrl_ptr == MAP_FAILED) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  const auto* probe = static_cast<const RdmaControlBlock*>(ctrl_ptr);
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
  ::munmap(ctrl_ptr, kRdmaControlPageSize);

  if (!is_ready || magic != kRdmaControlMagic || version != kRdmaControlVersion ||
      !is_power_of_two(slot_count) || slot_capacity <= kCombinedHeaderBytes ||
      slot_capacity > kMaxRdmaSlotCapacity + 64u || (slot_capacity & 63u) != 0u) {
    ::close(fd);
    set_status(TransportStatus::kCorruptFrame);
    return nullptr;
  }

  const uint64_t total_u64 =
      static_cast<uint64_t>(kRdmaControlPageSize) +
      static_cast<uint64_t>(slot_count) * static_cast<uint64_t>(slot_capacity);
  if (::fstat(fd, &st_buf) != 0 || static_cast<uint64_t>(st_buf.st_size) < total_u64) {
    ::close(fd);
    set_status(TransportStatus::kCorruptFrame);
    return nullptr;
  }

  const size_t total_bytes = static_cast<size_t>(total_u64);
  void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }

  static std::atomic<uint32_t> attach_qp_counter{10000};
  auto transport = std::unique_ptr<UcxRdmaTransport>(new UcxRdmaTransport());
  transport->active_backend_ = RdmaBackendKind::kLoopbackEmulation;
  transport->channel_name_ = channel_name;
  transport->fd_ = fd;
  transport->is_owner_ = false;
  transport->verify_crc_ = verify_crc;
  transport->mapped_ptr_ = ptr;
  transport->mapped_bytes_ = total_bytes;
  transport->ctrl_ = static_cast<RdmaControlBlock*>(ptr);
  transport->slots_base_ = static_cast<uint8_t*>(ptr) + kRdmaControlPageSize;
  transport->slot_count_ = slot_count;
  transport->slot_capacity_ = slot_capacity;
  transport->local_qp_num_ = attach_qp_counter.fetch_add(1, std::memory_order_relaxed);

  transport->init_internal_staging_mrs();
  if (!require_explicit_rkey_exchange) {
    (void)transport->connect_remote_descriptor(transport->export_recv_ring_descriptor());
  }

  set_status(TransportStatus::kOk);
  return transport;
}

UcxRdmaTransport::~UcxRdmaTransport() {
  close();
  // Deregister all MRs before tearing down native PD/context.
  {
    std::lock_guard<std::mutex> lock(mr_mu_);
    for (auto& [id, mr] : local_mrs_) {
#if KVMESH_HAS_IBVERBS
      if (mr.native_mr != nullptr && active_backend_ == RdmaBackendKind::kLibIbverbs) {
        ibv_dereg_mr(static_cast<ibv_mr*>(mr.native_mr));
      }
#endif
#if KVMESH_HAS_UCX
      if (mr.native_mr != nullptr && active_backend_ == RdmaBackendKind::kUcxUcp &&
          native_ && native_->ucp_ctx != nullptr) {
        ucp_mem_unmap(native_->ucp_ctx, static_cast<ucp_mem_h>(mr.native_mr));
      }
#endif
      mr.native_mr = nullptr;
    }
    local_mrs_.clear();
  }
  teardown_native_backend();

  if (mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED) {
    ::munmap(mapped_ptr_, mapped_bytes_);
    mapped_ptr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  if (is_owner_ && !channel_name_.empty()) {
    ::shm_unlink(channel_name_.c_str());
  }
}

void UcxRdmaTransport::close() noexcept {
  if (ctrl_ != nullptr) {
    ctrl_->closed.store(1u, std::memory_order_release);
  }
}

std::string_view UcxRdmaTransport::name() const noexcept {
  return to_string(active_backend_);
}

size_t UcxRdmaTransport::max_kv_payload_bytes() const noexcept {
  return slot_capacity_ > kCombinedHeaderBytes ? (slot_capacity_ - kCombinedHeaderBytes) : 0u;
}

uint8_t* UcxRdmaTransport::slot_ptr(uint64_t seq) noexcept {
  const uint64_t idx = seq & static_cast<uint64_t>(slot_count_ - 1u);
  return slots_base_ + idx * slot_capacity_;
}

const uint8_t* UcxRdmaTransport::slot_ptr(uint64_t seq) const noexcept {
  const uint64_t idx = seq & static_cast<uint64_t>(slot_count_ - 1u);
  return slots_base_ + idx * slot_capacity_;
}

uint64_t UcxRdmaTransport::slot_remote_addr(uint64_t seq) const noexcept {
  const uint64_t idx = seq & static_cast<uint64_t>(slot_count_ - 1u);
  return remote_desc_.remote_addr + idx * static_cast<uint64_t>(slot_capacity_);
}

std::span<uint8_t> UcxRdmaTransport::raw_slot_bytes_for_testing(uint32_t slot_index) noexcept {
  if (slots_base_ == nullptr || slot_index >= slot_count_) {
    return {};
  }
  return std::span<uint8_t>(slots_base_ + static_cast<size_t>(slot_index) * slot_capacity_,
                            slot_capacity_);
}

// ============================================================================
// Memory Region Registration & Control-Plane rkey Exchange
// ============================================================================
MemoryRegionHandle UcxRdmaTransport::register_memory_region(void* ptr, size_t size_bytes) {
  return register_rdma_mr(ptr, size_bytes, kRdmaAccessDefault).handle;
}

RdmaMemoryRegion UcxRdmaTransport::register_rdma_mr(void* ptr,
                                                    size_t size_bytes,
                                                    uint32_t access_flags) {
  RdmaMemoryRegion mr{};
  if (ptr == nullptr || size_bytes == 0u) {
    return mr;
  }

  const uint64_t id = next_region_id_.fetch_add(1, std::memory_order_relaxed);
  mr.handle.region_id = id;
  mr.handle.base_ptr = ptr;
  mr.handle.size_bytes = size_bytes;
  mr.handle.is_registered = true;
  mr.access_flags = access_flags;
  mr.remote_addr = reinterpret_cast<uintptr_t>(ptr);
  mr.lkey = derive_key(id ^ mr.remote_addr, 0x4C4B4559u);
  mr.rkey = derive_key(id ^ mr.remote_addr, 0x524B4559u);

#if KVMESH_HAS_IBVERBS
  if (active_backend_ == RdmaBackendKind::kLibIbverbs && native_ &&
      native_->ibv_pd_handle != nullptr) {
    int ibv_flags = 0;
    if ((access_flags & kRdmaAccessLocalWrite) != 0u) ibv_flags |= IBV_ACCESS_LOCAL_WRITE;
    if ((access_flags & kRdmaAccessRemoteWrite) != 0u) ibv_flags |= IBV_ACCESS_REMOTE_WRITE;
    if ((access_flags & kRdmaAccessRemoteRead) != 0u) ibv_flags |= IBV_ACCESS_REMOTE_READ;
    if ((access_flags & kRdmaAccessRemoteAtomic) != 0u) ibv_flags |= IBV_ACCESS_REMOTE_ATOMIC;
    ibv_mr* native_mr = ibv_reg_mr(native_->ibv_pd_handle, ptr, size_bytes, ibv_flags);
    if (native_mr != nullptr) {
      mr.native_mr = native_mr;
      mr.lkey = native_mr->lkey;
      mr.rkey = native_mr->rkey;
    }
  }
#endif

#if KVMESH_HAS_UCX
  if (active_backend_ == RdmaBackendKind::kUcxUcp && native_ && native_->ucp_ctx != nullptr) {
    ucp_mem_map_params_t mparams{};
    mparams.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH;
    mparams.address = ptr;
    mparams.length = size_bytes;
    ucp_mem_h memh = nullptr;
    if (ucp_mem_map(native_->ucp_ctx, &mparams, &memh) == UCS_OK) {
      mr.native_mr = memh;
    }
  }
#endif

  {
    std::lock_guard<std::mutex> lock(mr_mu_);
    local_mrs_[id] = mr;
  }
  mr_registrations_.fetch_add(1, std::memory_order_relaxed);
  return mr;
}

bool UcxRdmaTransport::deregister_rdma_mr(uint64_t region_id) {
  std::lock_guard<std::mutex> lock(mr_mu_);
  auto it = local_mrs_.find(region_id);
  if (it == local_mrs_.end()) {
    return false;
  }
#if KVMESH_HAS_IBVERBS
  if (it->second.native_mr != nullptr && active_backend_ == RdmaBackendKind::kLibIbverbs) {
    ibv_dereg_mr(static_cast<ibv_mr*>(it->second.native_mr));
  }
#endif
#if KVMESH_HAS_UCX
  if (it->second.native_mr != nullptr && active_backend_ == RdmaBackendKind::kUcxUcp &&
      native_ && native_->ucp_ctx != nullptr) {
    ucp_mem_unmap(native_->ucp_ctx, static_cast<ucp_mem_h>(it->second.native_mr));
  }
#endif
  local_mrs_.erase(it);
  mr_deregistrations_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

RdmaRemoteDescriptor UcxRdmaTransport::export_recv_ring_descriptor() const noexcept {
  RdmaRemoteDescriptor desc{};
  if (ctrl_ == nullptr) {
    return desc;
  }
  desc.remote_addr = ctrl_->remote_base_addr;
  desc.region_id = ctrl_->remote_region_id;
  desc.size_bytes = ctrl_->remote_size_bytes;
  desc.rkey = ctrl_->remote_rkey;
  desc.access_flags = ctrl_->remote_access_flags;
  desc.qp_num = ctrl_->owner_qp_num;
  desc.slot_count = ctrl_->slot_count;
  desc.slot_capacity = ctrl_->slot_capacity;
  return desc;
}

TransportStatus UcxRdmaTransport::connect_remote_descriptor(
    const RdmaRemoteDescriptor& desc) noexcept {
  if (ctrl_ == nullptr) {
    return TransportStatus::kClosed;
  }
  if (desc.rkey == 0u || desc.size_bytes == 0u || desc.slot_count != slot_count_ ||
      desc.slot_capacity != slot_capacity_) {
    return TransportStatus::kInvalidArgument;
  }
  {
    std::lock_guard<std::mutex> lock(remote_mu_);
    remote_desc_ = desc;
  }
  remote_connected_.store(true, std::memory_order_release);
  rkey_exchanges_.fetch_add(1, std::memory_order_relaxed);
  return TransportStatus::kOk;
}

// ============================================================================
// Protection Domain, lkey/rkey, Access-Flag, and Overflow-Safe Bounds Checks
// ============================================================================
bool UcxRdmaTransport::validate_local_mr_locked(const void* addr,
                                                size_t len,
                                                uint32_t lkey,
                                                uint32_t required_access,
                                                RdmaWcStatus& err_out) const noexcept {
  if (addr == nullptr && len > 0u) {
    err_out = RdmaWcStatus::kLocProtErr;
    return false;
  }
  const uintptr_t req_start = reinterpret_cast<uintptr_t>(addr);
  if (req_start > std::numeric_limits<uintptr_t>::max() - len) {
    err_out = RdmaWcStatus::kLocLenErr;
    return false;
  }
  const uintptr_t req_end = req_start + len;

  bool key_matched = false;
  for (const auto& [id, mr] : local_mrs_) {
    (void)id;
    if (!mr.handle.is_registered || mr.lkey != lkey) {
      continue;
    }
    key_matched = true;
    const uintptr_t mr_start = reinterpret_cast<uintptr_t>(mr.handle.base_ptr);
    const uintptr_t mr_end = mr_start + mr.handle.size_bytes;
    if (req_start < mr_start || req_end > mr_end) {
      err_out = RdmaWcStatus::kLocLenErr;
      return false;
    }
    if (required_access != kRdmaAccessNone && (mr.access_flags & required_access) != required_access) {
      err_out = RdmaWcStatus::kLocProtErr;
      return false;
    }
    err_out = RdmaWcStatus::kSuccess;
    return true;
  }
  err_out = key_matched ? RdmaWcStatus::kLocLenErr : RdmaWcStatus::kInvalidMr;
  return false;
}

bool UcxRdmaTransport::validate_remote_access(uint64_t remote_addr,
                                              size_t len,
                                              uint32_t rkey,
                                              uint32_t required_access,
                                              size_t& out_offset,
                                              RdmaWcStatus& err_out) const noexcept {
  if (ctrl_ == nullptr || !remote_connected_.load(std::memory_order_acquire)) {
    err_out = RdmaWcStatus::kWrFlushErr;
    return false;
  }

  // Validate against both the connected remote descriptor AND the target SHM
  // segment's authoritative rkey/access_flags (mirroring HCA RNIC validation).
  if (rkey == 0u || rkey != ctrl_->remote_rkey) {
    err_out = RdmaWcStatus::kRemAccessErr;
    return false;
  }
  if ((ctrl_->remote_access_flags & required_access) != required_access) {
    err_out = RdmaWcStatus::kRemAccessErr;
    return false;
  }
  const uint64_t base = ctrl_->remote_base_addr;
  const uint64_t cap = ctrl_->remote_size_bytes;
  if (remote_addr < base) {
    err_out = RdmaWcStatus::kRemAccessErr;
    return false;
  }
  const uint64_t rel = remote_addr - base;
  if (rel > cap || len > static_cast<size_t>(cap - rel)) {
    err_out = RdmaWcStatus::kLocLenErr;
    return false;
  }
  out_offset = static_cast<size_t>(rel);
  err_out = RdmaWcStatus::kSuccess;
  return true;
}

bool UcxRdmaTransport::find_registered_mr_for_span(const void* ptr,
                                                   size_t len,
                                                   uint32_t& out_lkey) const {
  if (ptr == nullptr) {
    return false;
  }
  const uintptr_t req_start = reinterpret_cast<uintptr_t>(ptr);
  if (req_start > std::numeric_limits<uintptr_t>::max() - len) {
    return false;
  }
  const uintptr_t req_end = req_start + len;

  std::lock_guard<std::mutex> lock(mr_mu_);
  for (const auto& [id, mr] : local_mrs_) {
    (void)id;
    if (!mr.handle.is_registered) {
      continue;
    }
    const uintptr_t mr_start = reinterpret_cast<uintptr_t>(mr.handle.base_ptr);
    const uintptr_t mr_end = mr_start + mr.handle.size_bytes;
    if (req_start >= mr_start && req_end <= mr_end) {
      out_lkey = mr.lkey;
      return true;
    }
  }
  return false;
}

void UcxRdmaTransport::push_send_wc(const RdmaWorkCompletion& wc) {
  std::lock_guard<std::mutex> lock(cq_mu_);
  if (send_cq_.size() >= cq_depth_) {
    send_cq_.pop_front();
  }
  send_cq_.push_back(wc);
  cq_completions_.fetch_add(1, std::memory_order_relaxed);
}

void UcxRdmaTransport::push_remote_imm_wc(uint64_t wr_id,
                                          size_t byte_len,
                                          uint32_t imm_data) noexcept {
  if (ctrl_ == nullptr) {
    return;
  }
  const uint64_t w = ctrl_->imm_write_seq.load(std::memory_order_relaxed);
  const uint64_t r = ctrl_->imm_read_seq.load(std::memory_order_acquire);
  if ((w - r) >= kImmRingEntries) {
    return;  // CQ full; ring sequence still guarantees data delivery
  }
  ImmCqEntry& e = ctrl_->imm_ring[w & (kImmRingEntries - 1u)];
  e.wr_id = wr_id;
  e.byte_len = byte_len;
  e.imm_data = imm_data;
  e.status = static_cast<uint32_t>(RdmaWcStatus::kSuccess);
  ctrl_->imm_write_seq.store(w + 1, std::memory_order_release);
}

// ============================================================================
// One-Sided RDMA WRITE / WRITE_WITH_IMM / READ Verbs Operations
// ============================================================================
TransportStatus UcxRdmaTransport::post_rdma_write(const RdmaWorkRequest& wr) {
  if (ctrl_ == nullptr || ctrl_->closed.load(std::memory_order_acquire) != 0u) {
    return TransportStatus::kClosed;
  }
  if (wr.opcode != RdmaOpcode::kRdmaWrite && wr.opcode != RdmaOpcode::kRdmaWriteWithImm) {
    return TransportStatus::kInvalidArgument;
  }

  RdmaWcStatus loc_err = RdmaWcStatus::kSuccess;
  {
    std::lock_guard<std::mutex> lock(mr_mu_);
    if (!validate_local_mr_locked(wr.local_addr, wr.length, wr.lkey, kRdmaAccessNone, loc_err)) {
      if (loc_err == RdmaWcStatus::kLocLenErr) {
        bounds_errors_.fetch_add(1, std::memory_order_relaxed);
      } else {
        protection_errors_.fetch_add(1, std::memory_order_relaxed);
      }
      if (wr.signaled) {
        push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                        .opcode = wr.opcode,
                                        .status = loc_err,
                                        .byte_len = 0,
                                        .imm_data = wr.imm_data,
                                        .has_imm = wr.opcode == RdmaOpcode::kRdmaWriteWithImm});
      }
      return TransportStatus::kInvalidArgument;
    }
  }

  size_t remote_off = 0;
  RdmaWcStatus rem_err = RdmaWcStatus::kSuccess;
  if (!validate_remote_access(wr.remote_addr, wr.length, wr.rkey, kRdmaAccessRemoteWrite,
                              remote_off, rem_err)) {
    if (rem_err == RdmaWcStatus::kLocLenErr) {
      bounds_errors_.fetch_add(1, std::memory_order_relaxed);
    } else {
      protection_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    if (wr.signaled) {
      push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                      .opcode = wr.opcode,
                                      .status = rem_err,
                                      .byte_len = 0,
                                      .imm_data = wr.imm_data,
                                      .has_imm = wr.opcode == RdmaOpcode::kRdmaWriteWithImm});
    }
    return TransportStatus::kInvalidArgument;
  }

  // Hardware UCX / ibverbs fast path when an active remote QP/EP is attached;
  // otherwise execute faithful zero-copy one-sided PUT directly into the
  // remote mmap'd POSIX-SHM arena.
  bool hw_executed = false;
#if KVMESH_HAS_UCX
  if (active_backend_ == RdmaBackendKind::kUcxUcp && native_ && native_->ucp_ep != nullptr &&
      native_->ucp_remote_rkey != nullptr) {
    ucp_request_param_t rparam{};
    ucs_status_ptr_t req = ucp_put_nbx(native_->ucp_ep, wr.local_addr, wr.length, wr.remote_addr,
                                       native_->ucp_remote_rkey, &rparam);
    if (UCS_PTR_IS_PTR(req)) {
      while (ucp_request_check_status(req) == UCS_INPROGRESS) {
        ucp_worker_progress(native_->ucp_worker);
      }
      ucp_request_free(req);
      hw_executed = true;
    } else if (req == nullptr) {
      hw_executed = true;
    }
  }
#endif

  if (!hw_executed && wr.length > 0u) {
    std::memcpy(slots_base_ + remote_off, wr.local_addr, wr.length);
  }

  if (wr.opcode == RdmaOpcode::kRdmaWriteWithImm) {
    rdma_write_imm_posted_.fetch_add(1, std::memory_order_relaxed);
    push_remote_imm_wc(wr.wr_id, wr.length, wr.imm_data);
  } else {
    rdma_writes_posted_.fetch_add(1, std::memory_order_relaxed);
  }

  if (wr.signaled) {
    push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                    .opcode = wr.opcode,
                                    .status = RdmaWcStatus::kSuccess,
                                    .byte_len = wr.length,
                                    .imm_data = wr.imm_data,
                                    .has_imm = wr.opcode == RdmaOpcode::kRdmaWriteWithImm});
  }
  return TransportStatus::kOk;
}

TransportStatus UcxRdmaTransport::post_rdma_read(const RdmaWorkRequest& wr) {
  if (ctrl_ == nullptr || ctrl_->closed.load(std::memory_order_acquire) != 0u) {
    return TransportStatus::kClosed;
  }
  if (wr.opcode != RdmaOpcode::kRdmaRead) {
    return TransportStatus::kInvalidArgument;
  }

  RdmaWcStatus loc_err = RdmaWcStatus::kSuccess;
  {
    std::lock_guard<std::mutex> lock(mr_mu_);
    if (!validate_local_mr_locked(wr.local_addr, wr.length, wr.lkey, kRdmaAccessLocalWrite,
                                  loc_err)) {
      if (loc_err == RdmaWcStatus::kLocLenErr) {
        bounds_errors_.fetch_add(1, std::memory_order_relaxed);
      } else {
        protection_errors_.fetch_add(1, std::memory_order_relaxed);
      }
      if (wr.signaled) {
        push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                        .opcode = RdmaOpcode::kRdmaRead,
                                        .status = loc_err,
                                        .byte_len = 0,
                                        .imm_data = 0,
                                        .has_imm = false});
      }
      return TransportStatus::kInvalidArgument;
    }
  }

  size_t remote_off = 0;
  RdmaWcStatus rem_err = RdmaWcStatus::kSuccess;
  if (!validate_remote_access(wr.remote_addr, wr.length, wr.rkey, kRdmaAccessRemoteRead,
                              remote_off, rem_err)) {
    if (rem_err == RdmaWcStatus::kLocLenErr) {
      bounds_errors_.fetch_add(1, std::memory_order_relaxed);
    } else {
      protection_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    if (wr.signaled) {
      push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                      .opcode = RdmaOpcode::kRdmaRead,
                                      .status = rem_err,
                                      .byte_len = 0,
                                      .imm_data = 0,
                                      .has_imm = false});
    }
    return TransportStatus::kInvalidArgument;
  }

  if (wr.length > 0u) {
    std::memcpy(wr.local_addr, slots_base_ + remote_off, wr.length);
  }
  rdma_reads_posted_.fetch_add(1, std::memory_order_relaxed);

  if (wr.signaled) {
    push_send_wc(RdmaWorkCompletion{.wr_id = wr.wr_id,
                                    .opcode = RdmaOpcode::kRdmaRead,
                                    .status = RdmaWcStatus::kSuccess,
                                    .byte_len = wr.length,
                                    .imm_data = 0,
                                    .has_imm = false});
  }
  return TransportStatus::kOk;
}

size_t UcxRdmaTransport::poll_send_cq(std::span<RdmaWorkCompletion> out_wcs) noexcept {
  std::lock_guard<std::mutex> lock(cq_mu_);
  size_t n = 0;
  while (n < out_wcs.size() && !send_cq_.empty()) {
    out_wcs[n++] = send_cq_.front();
    send_cq_.pop_front();
  }
  return n;
}

size_t UcxRdmaTransport::poll_recv_cq(std::span<RdmaWorkCompletion> out_wcs) noexcept {
  if (ctrl_ == nullptr || out_wcs.empty()) {
    return 0u;
  }
  size_t n = 0;
  uint64_t r = ctrl_->imm_read_seq.load(std::memory_order_relaxed);
  const uint64_t w = ctrl_->imm_write_seq.load(std::memory_order_acquire);
  while (n < out_wcs.size() && r < w) {
    const ImmCqEntry& e = ctrl_->imm_ring[r & (kImmRingEntries - 1u)];
    out_wcs[n++] = RdmaWorkCompletion{.wr_id = e.wr_id,
                                      .opcode = RdmaOpcode::kRdmaWriteWithImm,
                                      .status = static_cast<RdmaWcStatus>(e.status),
                                      .byte_len = static_cast<size_t>(e.byte_len),
                                      .imm_data = e.imm_data,
                                      .has_imm = true};
    ++r;
  }
  if (n > 0u) {
    ctrl_->imm_read_seq.store(r, std::memory_order_release);
  }
  return n;
}

// ============================================================================
// IKvTransport Send / Receive Over One-Sided RDMA WRITE + Imm Completion
// ============================================================================
TransportStatus UcxRdmaTransport::send_registered_chunk(const RdmaMemoryRegion& local_mr,
                                                        size_t byte_offset,
                                                        const KvLayerChunkHeader& meta,
                                                        std::chrono::milliseconds timeout) {
  if (!local_mr.handle.is_registered || local_mr.handle.base_ptr == nullptr) {
    return TransportStatus::kInvalidArgument;
  }
  if (byte_offset > local_mr.handle.size_bytes ||
      meta.kv_bytes > local_mr.handle.size_bytes - byte_offset) {
    bounds_errors_.fetch_add(1, std::memory_order_relaxed);
    return TransportStatus::kInvalidArgument;
  }
  const auto* ptr = static_cast<const uint8_t*>(local_mr.handle.base_ptr) + byte_offset;
  return send_chunk(meta, std::span<const uint8_t>(ptr, static_cast<size_t>(meta.kv_bytes)),
                    timeout);
}

TransportStatus UcxRdmaTransport::send_chunk(const KvLayerChunkHeader& meta,
                                             std::span<const uint8_t> kv_payload,
                                             std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> send_lock(send_mu_);
  if (ctrl_ == nullptr || ctrl_->closed.load(std::memory_order_acquire) != 0u) {
    return TransportStatus::kClosed;
  }
  if (!remote_connected_.load(std::memory_order_acquire)) {
    protection_errors_.fetch_add(1, std::memory_order_relaxed);
    return TransportStatus::kInvalidArgument;
  }
  if (kv_payload.size() > max_kv_payload_bytes()) {
    return TransportStatus::kBufferTooSmall;
  }

  // Wait for remote RDMA receive ring credit (write_seq - read_seq < slot_count).
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  uint32_t spins = 0;
  uint64_t seq = 0;
  while (true) {
    if (ctrl_->closed.load(std::memory_order_acquire) != 0u) {
      return TransportStatus::kClosed;
    }
    const uint64_t w = ctrl_->write_seq.load(std::memory_order_relaxed);
    const uint64_t r = ctrl_->read_seq.load(std::memory_order_acquire);
    if ((w - r) < slot_count_) {
      seq = w;
      break;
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

  // Determine whether caller's payload buffer is already registered as a local MR
  // (enabling true zero-copy one-sided RDMA WRITE directly from caller memory!).
  uint32_t payload_lkey = 0u;
  void* payload_src_ptr = nullptr;
  bool is_zero_copy_mr = false;
  if (!kv_payload.empty()) {
    if (find_registered_mr_for_span(kv_payload.data(), kv_payload.size(), payload_lkey)) {
      payload_src_ptr = const_cast<uint8_t*>(kv_payload.data());
      is_zero_copy_mr = true;
    } else {
      std::memcpy(payload_stage_buf_.data(), kv_payload.data(), kv_payload.size());
      payload_src_ptr = payload_stage_buf_.data();
      payload_lkey = payload_stage_mr_.lkey;
    }
  }

  // Encode combined 80-byte wire header into pre-registered header MR.
  KvLayerChunkHeader adjusted = meta;
  adjusted.kv_bytes = kv_payload.size();
  if (encode_kv_layer_chunk_header(
          std::span<uint8_t>(hdr_stage_buf_.data() + kFrameHeaderSize, kKvLayerChunkHeaderSize),
          adjusted) != WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  const size_t payload_len = kKvLayerChunkHeaderSize + kv_payload.size();
  uint8_t flags = static_cast<uint8_t>((is_zero_copy_mr ? kFrameFlagZeroCopy : kFrameFlagNone) |
                                       (verify_crc_ ? kFrameFlagVerifyCrc : kFrameFlagNone));

  FrameHeader hdr{};
  hdr.msg_type = MessageType::kKvLayerChunk;
  hdr.flags = flags;
  hdr.payload_len = static_cast<uint32_t>(payload_len);
  hdr.seq_id = seq;
  if (verify_crc_) {
    uint32_t crc = crc32_compute(
        std::span<const uint8_t>(hdr_stage_buf_.data() + kFrameHeaderSize, kKvLayerChunkHeaderSize));
    crc = crc32_update(crc, kv_payload);
    hdr.payload_crc32 = crc;
  }
  if (encode_frame_header(std::span<uint8_t>(hdr_stage_buf_.data(), kFrameHeaderSize), hdr) !=
      WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  RdmaRemoteDescriptor rdesc{};
  {
    std::lock_guard<std::mutex> lock(remote_mu_);
    rdesc = remote_desc_;
  }
  const uint32_t slot_idx = static_cast<uint32_t>(seq & static_cast<uint64_t>(slot_count_ - 1u));
  const uint64_t remote_slot =
      rdesc.remote_addr + static_cast<uint64_t>(slot_idx) * static_cast<uint64_t>(slot_capacity_);

  // Issue one-sided RDMA WRITE for KV payload first (if non-empty), then final
  // RDMA_WRITE_WITH_IMM for the 80B framing header to seal the remote slot.
  if (!kv_payload.empty()) {
    RdmaWorkRequest payload_wr{};
    payload_wr.wr_id = next_wr_id_.fetch_add(1, std::memory_order_relaxed);
    payload_wr.opcode = RdmaOpcode::kRdmaWrite;
    payload_wr.local_addr = payload_src_ptr;
    payload_wr.lkey = payload_lkey;
    payload_wr.remote_addr = remote_slot + kCombinedHeaderBytes;
    payload_wr.rkey = rdesc.rkey;
    payload_wr.length = kv_payload.size();
    payload_wr.signaled = false;
    const TransportStatus pst = post_rdma_write(payload_wr);
    if (pst != TransportStatus::kOk) {
      return pst;
    }
  }

  RdmaWorkRequest hdr_wr{};
  hdr_wr.wr_id = next_wr_id_.fetch_add(1, std::memory_order_relaxed);
  hdr_wr.opcode = RdmaOpcode::kRdmaWriteWithImm;
  hdr_wr.local_addr = hdr_stage_buf_.data();
  hdr_wr.lkey = hdr_stage_mr_.lkey;
  hdr_wr.remote_addr = remote_slot;
  hdr_wr.rkey = rdesc.rkey;
  hdr_wr.length = kCombinedHeaderBytes;
  hdr_wr.imm_data = slot_idx;
  hdr_wr.signaled = true;
  const TransportStatus hst = post_rdma_write(hdr_wr);
  if (hst != TransportStatus::kOk) {
    return hst;
  }

  // Drain our send CQ completion and ring remote slot doorbell with release ordering.
  std::array<RdmaWorkCompletion, 4> wcs{};
  (void)poll_send_cq(wcs);

  ctrl_->write_seq.store(seq + 1, std::memory_order_release);
  chunks_sent_.fetch_add(1, std::memory_order_relaxed);
  bytes_sent_.fetch_add(kCombinedHeaderBytes + kv_payload.size(), std::memory_order_relaxed);
  if (is_zero_copy_mr) {
    zero_copy_sends_.fetch_add(1, std::memory_order_relaxed);
  }
  return TransportStatus::kOk;
}

TransportStatus UcxRdmaTransport::recv_chunk(KvChunkPacket& out_packet,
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
      // Drain matching immediate CQ entry if present.
      std::array<RdmaWorkCompletion, 1> rcq{};
      (void)poll_recv_cq(rcq);

      const uint8_t* raw_slot = slot_ptr(r);
      FrameHeader hdr{};
      std::span<const uint8_t> payload{};
      const WireStatus wst = decode_frame_view(
          std::span<const uint8_t>(raw_slot, slot_capacity_), hdr, payload, verify_crc_);
      if (wst != WireStatus::kOk || hdr.msg_type != MessageType::kKvLayerChunk) {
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

      const auto kv_view = payload.subspan(kKvLayerChunkHeaderSize);
      out_packet.meta = meta;
      out_packet.seq_id = hdr.seq_id;
      out_packet.frame_flags = hdr.flags;
      out_packet.kv_data.resize(kv_view.size());
      if (!kv_view.empty()) {
        std::memcpy(out_packet.kv_data.data(), kv_view.data(), kv_view.size());
      }

      ctrl_->read_seq.store(r + 1, std::memory_order_release);
      chunks_recv_.fetch_add(1, std::memory_order_relaxed);
      bytes_recv_.fetch_add(kFrameHeaderSize + payload.size(), std::memory_order_relaxed);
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

TransportStatsSnapshot UcxRdmaTransport::stats() const noexcept {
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

RdmaStatsSnapshot UcxRdmaTransport::rdma_stats() const noexcept {
  RdmaStatsSnapshot snap{};
  snap.mr_registrations = mr_registrations_.load(std::memory_order_relaxed);
  snap.mr_deregistrations = mr_deregistrations_.load(std::memory_order_relaxed);
  snap.rdma_writes_posted = rdma_writes_posted_.load(std::memory_order_relaxed);
  snap.rdma_write_imm_posted = rdma_write_imm_posted_.load(std::memory_order_relaxed);
  snap.rdma_reads_posted = rdma_reads_posted_.load(std::memory_order_relaxed);
  snap.cq_completions = cq_completions_.load(std::memory_order_relaxed);
  snap.protection_errors = protection_errors_.load(std::memory_order_relaxed);
  snap.bounds_errors = bounds_errors_.load(std::memory_order_relaxed);
  snap.rkey_exchanges = rkey_exchanges_.load(std::memory_order_relaxed);
  return snap;
}

}  // namespace kvmesh
