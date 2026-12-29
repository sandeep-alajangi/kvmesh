#include "kvmesh/tiered_kv_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "kvmesh/wire_protocol.hpp"

namespace kvmesh {

namespace {

inline constexpr size_t kPageAlignment = 4096u;

constexpr size_t align_up_page(size_t n) noexcept {
  return (n == 0) ? kPageAlignment : ((n + kPageAlignment - 1u) & ~(kPageAlignment - 1u));
}

bool pwrite_all(int fd, const uint8_t* buf, size_t len, off_t offset) noexcept {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, buf + done, len - done, offset + static_cast<off_t>(done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

bool pread_all(int fd, uint8_t* buf, size_t len, off_t offset) noexcept {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, buf + done, len - done, offset + static_cast<off_t>(done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

std::string_view to_string(KvTier tier) noexcept {
  switch (tier) {
    case KvTier::kTier0Device:
      return "tier0_device";
    case KvTier::kTier1HostRam:
      return "tier1_host_ram";
    case KvTier::kTier2Nvme:
      return "tier2_nvme";
    case KvTier::kMiss:
      return "miss";
  }
  return "unknown";
}

// ============================================================================
// PrefetchVsRecomputeModel
// ============================================================================
PrefetchVsRecomputeModel::PrefetchVsRecomputeModel(PrefetchRecomputeParams params)
    : p_(params) {}

double PrefetchVsRecomputeModel::fetch_time_ms(uint32_t prompt_tokens) const noexcept {
  const double kv_bytes = static_cast<double>(p_.geometry.total_kv_bytes(prompt_tokens));
  const double bw = std::max(p_.tier_bandwidth_bps, 1.0);
  return (p_.io_fixed_overhead_s + kv_bytes / bw) * 1e3;
}

double PrefetchVsRecomputeModel::recompute_time_ms(uint32_t prompt_tokens) const noexcept {
  const double L = static_cast<double>(prompt_tokens);
  const double linear_flops = 2.0 * p_.active_params * L;
  const double attn_flops =
      2.0 * static_cast<double>(p_.geometry.num_layers) * static_cast<double>(p_.d_model) * L * L;
  const double flops_rate = std::max(p_.sustained_gpu_flops, 1.0);
  return (p_.comp_fixed_overhead_s + (linear_flops + attn_flops) / flops_rate) * 1e3;
}

double PrefetchVsRecomputeModel::crossover_prompt_length() const noexcept {
  const double flops_rate = std::max(p_.sustained_gpu_flops, 1.0);
  const double bw = std::max(p_.tier_bandwidth_bps, 1.0);
  const double bytes_per_tok =
      static_cast<double>(p_.geometry.num_layers) *
      static_cast<double>(p_.geometry.bytes_per_token_per_layer());

  // Solve a*L^2 + b*L + c = 0 where T_recompute(L) - T_fetch(L) = 0.
  const double a =
      2.0 * static_cast<double>(p_.geometry.num_layers) * static_cast<double>(p_.d_model) /
      flops_rate;
  const double b = (2.0 * p_.active_params / flops_rate) - (bytes_per_tok / bw);
  const double c = p_.comp_fixed_overhead_s - p_.io_fixed_overhead_s;

  if (a <= 0.0) {
    if (b <= 0.0) {
      return 1e9;
    }
    return std::max(0.0, -c / b);
  }

  const double disc = b * b - 4.0 * a * c;
  if (disc < 0.0) {
    return 0.0;  // Recompute is always slower -> prefetch wins for all L.
  }
  const double root = (-b + std::sqrt(disc)) / (2.0 * a);
  return std::max(0.0, root);
}

// ============================================================================
// TieredKvStore::AlignedBuffer
// ============================================================================
TieredKvStore::AlignedBuffer::AlignedBuffer(size_t bytes) {
  logical_size = bytes;
  capacity = align_up_page(bytes);
  void* raw = nullptr;
  if (::posix_memalign(&raw, kPageAlignment, capacity) != 0 || raw == nullptr) {
    throw std::bad_alloc();
  }
  ptr = static_cast<uint8_t*>(raw);
  std::memset(ptr, 0, capacity);
}

TieredKvStore::AlignedBuffer::~AlignedBuffer() {
  if (ptr != nullptr) {
    std::free(ptr);
    ptr = nullptr;
  }
}

TieredKvStore::AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr(other.ptr), capacity(other.capacity), logical_size(other.logical_size) {
  other.ptr = nullptr;
  other.capacity = 0;
  other.logical_size = 0;
}

TieredKvStore::AlignedBuffer& TieredKvStore::AlignedBuffer::operator=(
    AlignedBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr != nullptr) {
      std::free(ptr);
    }
    ptr = other.ptr;
    capacity = other.capacity;
    logical_size = other.logical_size;
    other.ptr = nullptr;
    other.capacity = 0;
    other.logical_size = 0;
  }
  return *this;
}

// ============================================================================
// TieredKvStore Implementation
// ============================================================================
TieredKvStore::TieredKvStore(TieredKvConfig cfg)
    : cfg_(std::move(cfg)), aligned_block_stride_(align_up_page(cfg_.kv_block_bytes)) {
  init_nvme_backing();
  prefetch_thread_ = std::thread([this]() { prefetch_worker_loop(); });
}

TieredKvStore::~TieredKvStore() {
  shutdown();
  if (nvme_fd_ >= 0) {
    ::close(nvme_fd_);
    nvme_fd_ = -1;
  }
  if (cfg_.remove_nvme_dir_on_destroy && !nvme_dir_.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(nvme_dir_, ec);
  }
}

void TieredKvStore::init_nvme_backing() {
  static std::atomic<uint64_t> dir_seq{1};
  if (cfg_.nvme_dir.empty()) {
    const uint64_t seq = dir_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string name =
        "kvmesh_nvme_" + std::to_string(static_cast<uint64_t>(::getpid())) + "_" +
        std::to_string(seq);
    nvme_dir_ = std::filesystem::temp_directory_path() / name;
  } else {
    nvme_dir_ = cfg_.nvme_dir;
  }

  std::error_code ec;
  std::filesystem::create_directories(nvme_dir_, ec);
  nvme_file_path_ = nvme_dir_ / "kv_tier2_blocks.dat";

  nvme_fd_ = ::open(nvme_file_path_.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
  if (nvme_fd_ < 0) {
    throw std::runtime_error("TieredKvStore: failed to open NVMe backing file: " +
                             nvme_file_path_.string());
  }

#if defined(__APPLE__) && defined(F_NOCACHE)
  if (cfg_.bypass_os_page_cache) {
    (void)::fcntl(nvme_fd_, F_NOCACHE, 1);
  }
#endif
}

void TieredKvStore::shutdown() {
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    if (stop_prefetch_) {
      return;
    }
    stop_prefetch_ = true;
  }
  prefetch_cv_.notify_all();
  prefetch_idle_cv_.notify_all();
  if (prefetch_thread_.joinable()) {
    prefetch_thread_.join();
  }
}

void TieredKvStore::pin_nvme_slot_locked(uint64_t slot_index) {
  nvme_slot_pins_[slot_index].readers += 1;
}

void TieredKvStore::unpin_nvme_slot_locked(uint64_t slot_index) {
  auto it = nvme_slot_pins_.find(slot_index);
  if (it == nvme_slot_pins_.end()) {
    return;
  }
  if (it->second.readers > 0) {
    it->second.readers -= 1;
  }
  if (it->second.readers == 0) {
    const bool recycle = it->second.deferred_free;
    nvme_slot_pins_.erase(it);
    if (recycle) {
      free_nvme_slots_.push_back(slot_index);
    }
  }
}

void TieredKvStore::release_nvme_slot_locked(uint64_t slot_index) {
  auto it = nvme_slot_pins_.find(slot_index);
  if (it != nvme_slot_pins_.end() && it->second.readers > 0) {
    it->second.deferred_free = true;
    return;
  }
  free_nvme_slots_.push_back(slot_index);
}

bool TieredKvStore::write_to_nvme_locked(uint64_t key, const AlignedBuffer& buf) {
  if (nvme_fd_ < 0 || buf.capacity > aligned_block_stride_) {
    return false;
  }

  // If key already existed in Tier 2, recycle its old slot first.
  auto existing = tier2_map_.find(key);
  if (existing != tier2_map_.end()) {
    release_nvme_slot_locked(existing->second.meta.slot_index);
    tier2_lru_.erase(existing->second.lru_it);
    tier2_used_bytes_ -= existing->second.meta.logical_size;
    tier2_map_.erase(existing);
  }

  enforce_tier2_capacity_locked(buf.logical_size);

  uint64_t slot_idx = 0;
  if (!free_nvme_slots_.empty()) {
    slot_idx = free_nvme_slots_.back();
    free_nvme_slots_.pop_back();
  } else {
    slot_idx = next_nvme_slot_++;
  }

  const off_t offset = static_cast<off_t>(slot_idx * aligned_block_stride_);
  if (!pwrite_all(nvme_fd_, buf.ptr, buf.capacity, offset)) {
    free_nvme_slots_.push_back(slot_idx);
    return false;
  }

  Tier2SlotMeta meta{};
  meta.slot_index = slot_idx;
  meta.generation = next_nvme_generation_++;
  meta.logical_size = buf.logical_size;
  meta.crc32 = crc32_compute(std::span<const uint8_t>(buf.ptr, buf.logical_size));

  tier2_lru_.push_front(key);
  tier2_map_.emplace(key, Tier2Entry{.meta = meta, .lru_it = tier2_lru_.begin()});
  tier2_used_bytes_ += meta.logical_size;
  return true;
}

bool TieredKvStore::read_from_nvme_slot(const Tier2SlotMeta& meta, AlignedBuffer& out_buf) {
  if (nvme_fd_ < 0) {
    return false;
  }
  AlignedBuffer tmp(meta.logical_size);
  const off_t offset = static_cast<off_t>(meta.slot_index * aligned_block_stride_);
  if (!pread_all(nvme_fd_, tmp.ptr, tmp.capacity, offset)) {
    return false;
  }
  if (cfg_.verify_crc_on_nvme_read) {
    const uint32_t actual = crc32_compute(std::span<const uint8_t>(tmp.ptr, meta.logical_size));
    if (actual != meta.crc32) {
      nvme_crc_errors_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  }
  out_buf = std::move(tmp);
  return true;
}

void TieredKvStore::enforce_tier2_capacity_locked(size_t incoming_bytes) {
  while (!tier2_lru_.empty() &&
         tier2_used_bytes_ + incoming_bytes > cfg_.tier2_capacity_bytes) {
    const uint64_t victim_key = tier2_lru_.back();
    tier2_lru_.pop_back();
    auto it = tier2_map_.find(victim_key);
    if (it != tier2_map_.end()) {
      release_nvme_slot_locked(it->second.meta.slot_index);
      tier2_used_bytes_ -= it->second.meta.logical_size;
      tier2_map_.erase(it);
      evictions_from_tier2_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void TieredKvStore::enforce_tier1_watermark_locked() {
  const size_t limit = static_cast<size_t>(
      static_cast<double>(cfg_.tier1_capacity_bytes) *
      std::clamp(cfg_.tier1_high_watermark, 0.1, 1.0));
  while (!tier1_lru_.empty() && tier1_used_bytes_ > limit) {
    const uint64_t victim_key = tier1_lru_.back();
    tier1_lru_.pop_back();
    auto it = tier1_map_.find(victim_key);
    if (it == tier1_map_.end()) {
      continue;
    }
    AlignedBuffer victim_buf = std::move(it->second.buf);
    tier1_used_bytes_ -= victim_buf.logical_size;
    tier1_map_.erase(it);

    if (write_to_nvme_locked(victim_key, victim_buf)) {
      demotions_1_to_2_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void TieredKvStore::enforce_tier0_watermark_locked() {
  const size_t limit = static_cast<size_t>(
      static_cast<double>(cfg_.tier0_capacity_bytes) *
      std::clamp(cfg_.tier0_high_watermark, 0.1, 1.0));
  while (!tier0_lru_.empty() && tier0_used_bytes_ > limit) {
    const uint64_t victim_key = tier0_lru_.back();
    tier0_lru_.pop_back();
    auto it = tier0_map_.find(victim_key);
    if (it == tier0_map_.end()) {
      continue;
    }
    AlignedBuffer victim_buf = std::move(it->second.buf);
    tier0_used_bytes_ -= victim_buf.logical_size;
    tier0_map_.erase(it);

    // Demote victim into Tier 1 (removing any stale copy in Tier 1 first).
    auto old1 = tier1_map_.find(victim_key);
    if (old1 != tier1_map_.end()) {
      tier1_lru_.erase(old1->second.lru_it);
      tier1_used_bytes_ -= old1->second.buf.logical_size;
      tier1_map_.erase(old1);
    }
    const size_t sz = victim_buf.logical_size;
    tier1_lru_.push_front(victim_key);
    tier1_map_.emplace(victim_key,
                       Tier1Entry{.buf = std::move(victim_buf), .lru_it = tier1_lru_.begin()});
    tier1_used_bytes_ += sz;
    demotions_0_to_1_.fetch_add(1, std::memory_order_relaxed);
    enforce_tier1_watermark_locked();
  }
}

void TieredKvStore::promote_entry_into_tier0_locked(uint64_t key, AlignedBuffer&& buf) {
  // Remove any stale copies from Tier 0/1/2 so every key lives in exactly one tier.
  if (auto it0 = tier0_map_.find(key); it0 != tier0_map_.end()) {
    tier0_lru_.erase(it0->second.lru_it);
    tier0_used_bytes_ -= it0->second.buf.logical_size;
    tier0_map_.erase(it0);
  }
  if (auto it1 = tier1_map_.find(key); it1 != tier1_map_.end()) {
    tier1_lru_.erase(it1->second.lru_it);
    tier1_used_bytes_ -= it1->second.buf.logical_size;
    tier1_map_.erase(it1);
  }
  if (auto it2 = tier2_map_.find(key); it2 != tier2_map_.end()) {
    release_nvme_slot_locked(it2->second.meta.slot_index);
    tier2_lru_.erase(it2->second.lru_it);
    tier2_used_bytes_ -= it2->second.meta.logical_size;
    tier2_map_.erase(it2);
  }

  const size_t sz = buf.logical_size;
  tier0_lru_.push_front(key);
  tier0_map_.emplace(key, Tier0Entry{.buf = std::move(buf), .lru_it = tier0_lru_.begin()});
  tier0_used_bytes_ += sz;
  enforce_tier0_watermark_locked();
}

bool TieredKvStore::put(uint64_t block_key, std::span<const uint8_t> data) {
  if (data.empty() || data.size() > aligned_block_stride_) {
    return false;
  }
  AlignedBuffer buf(data.size());
  std::memcpy(buf.ptr, data.data(), data.size());

  std::lock_guard<std::mutex> lock(mu_);
  promote_entry_into_tier0_locked(block_key, std::move(buf));
  return true;
}

KvFetchResult TieredKvStore::get(uint64_t block_key, bool promote_to_tier0) {
  const auto t0 = std::chrono::steady_clock::now();
  KvFetchResult res{};

  Tier2SlotMeta nvme_meta{};
  bool need_nvme_read = false;

  {
    std::lock_guard<std::mutex> lock(mu_);
    // Fast path: Tier 0 Device hit.
    if (auto it0 = tier0_map_.find(block_key); it0 != tier0_map_.end()) {
      tier0_lru_.splice(tier0_lru_.begin(), tier0_lru_, it0->second.lru_it);
      res.found = true;
      res.hit_tier = KvTier::kTier0Device;
      res.data.assign(it0->second.buf.ptr,
                      it0->second.buf.ptr + it0->second.buf.logical_size);
      tier0_hits_.fetch_add(1, std::memory_order_relaxed);
      const auto t1 = std::chrono::steady_clock::now();
      res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      return res;
    }

    // Tier 1 Host RAM hit.
    if (auto it1 = tier1_map_.find(block_key); it1 != tier1_map_.end()) {
      res.found = true;
      res.hit_tier = KvTier::kTier1HostRam;
      res.data.assign(it1->second.buf.ptr,
                      it1->second.buf.ptr + it1->second.buf.logical_size);
      tier1_hits_.fetch_add(1, std::memory_order_relaxed);
      if (promote_to_tier0) {
        AlignedBuffer promoted = std::move(it1->second.buf);
        tier1_lru_.erase(it1->second.lru_it);
        tier1_used_bytes_ -= promoted.logical_size;
        tier1_map_.erase(it1);
        promote_entry_into_tier0_locked(block_key, std::move(promoted));
        promotions_to_tier0_.fetch_add(1, std::memory_order_relaxed);
      } else {
        tier1_lru_.splice(tier1_lru_.begin(), tier1_lru_, it1->second.lru_it);
      }
      const auto t1 = std::chrono::steady_clock::now();
      res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      return res;
    }

    // Tier 2 NVMe hit: pin slot metadata and release lock during pread!
    if (auto it2 = tier2_map_.find(block_key); it2 != tier2_map_.end()) {
      nvme_meta = it2->second.meta;
      need_nvme_read = true;
      pin_nvme_slot_locked(nvme_meta.slot_index);
      tier2_lru_.splice(tier2_lru_.begin(), tier2_lru_, it2->second.lru_it);
    }
  }

  if (!need_nvme_read) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    const auto t1 = std::chrono::steady_clock::now();
    res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return res;
  }

  AlignedBuffer loaded;
  const bool read_ok = read_from_nvme_slot(nvme_meta, loaded);

  {
    std::lock_guard<std::mutex> lock(mu_);
    unpin_nvme_slot_locked(nvme_meta.slot_index);
    // Guard against ABA stale-data overwrite: only promote `loaded` if the
    // exact (slot_index, generation) we read is still the authoritative entry
    // in Tier 2 and the key has not been concurrently updated in Tier 0/1/2.
    if (read_ok && promote_to_tier0) {
      auto it2 = tier2_map_.find(block_key);
      const bool same_generation =
          (it2 != tier2_map_.end() &&
           it2->second.meta.slot_index == nvme_meta.slot_index &&
           it2->second.meta.generation == nvme_meta.generation &&
           tier0_map_.find(block_key) == tier0_map_.end() &&
           tier1_map_.find(block_key) == tier1_map_.end());
      if (same_generation) {
        res.data.assign(loaded.ptr, loaded.ptr + loaded.logical_size);
        promote_entry_into_tier0_locked(block_key, std::move(loaded));
        promotions_to_tier0_.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  if (!read_ok) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    const auto t1 = std::chrono::steady_clock::now();
    res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return res;
  }

  res.found = true;
  res.hit_tier = KvTier::kTier2Nvme;
  if (res.data.empty() && loaded.ptr != nullptr) {
    res.data.assign(loaded.ptr, loaded.ptr + loaded.logical_size);
  }
  tier2_hits_.fetch_add(1, std::memory_order_relaxed);

  const auto t1 = std::chrono::steady_clock::now();
  res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  return res;
}

KvTier TieredKvStore::locate(uint64_t block_key) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (tier0_map_.find(block_key) != tier0_map_.end()) {
    return KvTier::kTier0Device;
  }
  if (tier1_map_.find(block_key) != tier1_map_.end()) {
    return KvTier::kTier1HostRam;
  }
  if (tier2_map_.find(block_key) != tier2_map_.end()) {
    return KvTier::kTier2Nvme;
  }
  return KvTier::kMiss;
}

bool TieredKvStore::demote_once(uint64_t block_key) {
  std::lock_guard<std::mutex> lock(mu_);
  if (auto it0 = tier0_map_.find(block_key); it0 != tier0_map_.end()) {
    AlignedBuffer buf = std::move(it0->second.buf);
    tier0_lru_.erase(it0->second.lru_it);
    tier0_used_bytes_ -= buf.logical_size;
    tier0_map_.erase(it0);

    const size_t sz = buf.logical_size;
    tier1_lru_.push_front(block_key);
    tier1_map_.emplace(block_key,
                       Tier1Entry{.buf = std::move(buf), .lru_it = tier1_lru_.begin()});
    tier1_used_bytes_ += sz;
    demotions_0_to_1_.fetch_add(1, std::memory_order_relaxed);
    enforce_tier1_watermark_locked();
    return true;
  }
  if (auto it1 = tier1_map_.find(block_key); it1 != tier1_map_.end()) {
    // Persist to NVMe BEFORE removing from Tier 1 so an I/O failure never
    // drops the block silently.
    if (!write_to_nvme_locked(block_key, it1->second.buf)) {
      return false;
    }
    tier1_lru_.erase(it1->second.lru_it);
    tier1_used_bytes_ -= it1->second.buf.logical_size;
    tier1_map_.erase(it1);
    demotions_1_to_2_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  return false;
}

void TieredKvStore::prefetch_async(uint64_t block_key) {
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    if (stop_prefetch_) {
      return;
    }
    if (!prefetch_inflight_.insert(block_key).second) {
      async_prefetch_dedups_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    prefetch_queue_.push_back(block_key);
  }
  prefetch_cv_.notify_one();
}

void TieredKvStore::prefetch_batch_async(std::span<const uint64_t> block_keys) {
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    if (stop_prefetch_) {
      return;
    }
    for (uint64_t key : block_keys) {
      if (!prefetch_inflight_.insert(key).second) {
        async_prefetch_dedups_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      prefetch_queue_.push_back(key);
    }
  }
  prefetch_cv_.notify_all();
}

bool TieredKvStore::wait_all_prefetches(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(prefetch_mu_);
  return prefetch_idle_cv_.wait_for(lock, timeout, [&]() {
    return (prefetch_queue_.empty() && active_prefetch_jobs_ == 0) || stop_prefetch_;
  });
}

void TieredKvStore::prefetch_worker_loop() {
  while (true) {
    uint64_t key = 0;
    {
      std::unique_lock<std::mutex> lock(prefetch_mu_);
      prefetch_cv_.wait(lock, [&]() { return stop_prefetch_ || !prefetch_queue_.empty(); });
      if (stop_prefetch_ && prefetch_queue_.empty()) {
        return;
      }
      key = prefetch_queue_.front();
      prefetch_queue_.pop_front();
      ++active_prefetch_jobs_;
    }

    // Perform promotion from Tier 1 or Tier 2 into Tier 0 without touching hit stats.
    Tier2SlotMeta nvme_meta{};
    bool do_nvme = false;
    bool promoted = false;

    {
      std::lock_guard<std::mutex> lock(mu_);
      if (tier0_map_.find(key) != tier0_map_.end()) {
        // Already hot in Tier 0.
      } else if (auto it1 = tier1_map_.find(key); it1 != tier1_map_.end()) {
        AlignedBuffer buf = std::move(it1->second.buf);
        tier1_lru_.erase(it1->second.lru_it);
        tier1_used_bytes_ -= buf.logical_size;
        tier1_map_.erase(it1);
        promote_entry_into_tier0_locked(key, std::move(buf));
        promoted = true;
      } else if (auto it2 = tier2_map_.find(key); it2 != tier2_map_.end()) {
        nvme_meta = it2->second.meta;
        pin_nvme_slot_locked(nvme_meta.slot_index);
        do_nvme = true;
      }
    }

    if (do_nvme) {
      AlignedBuffer loaded;
      const bool read_ok = read_from_nvme_slot(nvme_meta, loaded);
      std::lock_guard<std::mutex> lock(mu_);
      unpin_nvme_slot_locked(nvme_meta.slot_index);
      if (read_ok) {
        auto it2 = tier2_map_.find(key);
        const bool same_generation =
            (it2 != tier2_map_.end() &&
             it2->second.meta.slot_index == nvme_meta.slot_index &&
             it2->second.meta.generation == nvme_meta.generation &&
             tier0_map_.find(key) == tier0_map_.end() &&
             tier1_map_.find(key) == tier1_map_.end());
        if (same_generation) {
          promote_entry_into_tier0_locked(key, std::move(loaded));
          promoted = true;
        }
      }
    }

    if (promoted) {
      promotions_to_tier0_.fetch_add(1, std::memory_order_relaxed);
      async_prefetches_completed_.fetch_add(1, std::memory_order_relaxed);
    }

    {
      std::lock_guard<std::mutex> lock(prefetch_mu_);
      prefetch_inflight_.erase(key);
      --active_prefetch_jobs_;
      if (prefetch_queue_.empty() && active_prefetch_jobs_ == 0) {
        prefetch_idle_cv_.notify_all();
      }
    }
  }
}

void TieredKvStore::set_watermarks(double tier0_high_wm, double tier1_high_wm) {
  std::lock_guard<std::mutex> lock(mu_);
  cfg_.tier0_high_watermark = std::clamp(tier0_high_wm, 0.2, 1.0);
  cfg_.tier1_high_watermark = std::clamp(tier1_high_wm, 0.2, 1.0);
  enforce_tier0_watermark_locked();
  enforce_tier1_watermark_locked();
}

TieredStoreStats TieredKvStore::stats() const {
  TieredStoreStats s{};
  s.tier0_hits = tier0_hits_.load(std::memory_order_relaxed);
  s.tier1_hits = tier1_hits_.load(std::memory_order_relaxed);
  s.tier2_hits = tier2_hits_.load(std::memory_order_relaxed);
  s.misses = misses_.load(std::memory_order_relaxed);
  s.demotions_0_to_1 = demotions_0_to_1_.load(std::memory_order_relaxed);
  s.demotions_1_to_2 = demotions_1_to_2_.load(std::memory_order_relaxed);
  s.evictions_from_tier2 = evictions_from_tier2_.load(std::memory_order_relaxed);
  s.promotions_to_tier0 = promotions_to_tier0_.load(std::memory_order_relaxed);
  s.async_prefetches_completed = async_prefetches_completed_.load(std::memory_order_relaxed);
  s.async_prefetch_dedups = async_prefetch_dedups_.load(std::memory_order_relaxed);
  s.nvme_crc_errors = nvme_crc_errors_.load(std::memory_order_relaxed);

  std::lock_guard<std::mutex> lock(mu_);
  s.tier0_used_bytes = tier0_used_bytes_;
  s.tier1_used_bytes = tier1_used_bytes_;
  s.tier2_used_bytes = tier2_used_bytes_;
  s.tier0_blocks = tier0_map_.size();
  s.tier1_blocks = tier1_map_.size();
  s.tier2_blocks = tier2_map_.size();
  return s;
}

}  // namespace kvmesh
