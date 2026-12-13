#include "model/ExpertStore.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"

#include "metal/abi/MoE.h"
#include "model/ExpertChunkLayout.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Model.hpp"
#include "model/SlotRecycler.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kNoSlot = UINT32_MAX;
// The most bytes one read of a read-ahead reads (Impl::Piece), and the
// readers that read ahead: what the round that stops a read-ahead waits for
// is the pieces its readers took. Four readers of such pieces reach nearly
// the SSD's full bandwidth, and a piece takes about 280 us, a quarter of
// what it takes on eighteen.
// Most routed expert projections (Q4_K 576 KiB, IQ4_XS 544 KiB, Q5_K 704 KiB,
// Q6_K 840 KiB) fit in one aligned 1 MiB read, halving NVMe IOPS vs 512 KiB
// tail splits; 6 readers pull two whole 3-projection experts in parallel inside
// the inter-layer GPU compute window.
constexpr uint64_t kAheadPieceBytes = 1024 << 10;
constexpr unsigned kAheadReaders = 6;
// Decode read-ahead only starts the likeliest missing experts of the next
// block that can finish inside one layer's GPU window without clogging the
// NVMe queue with low-probability tail predictions.
constexpr size_t kAheadMaxPredicted = 1;
constexpr float kAheadMinRowWeight = 0.08F;
// The rows a load stages its experts for in one round (Impl::cycleLoad),
// predicting the next block's and keeping the GPU awake as a decode step's
// load does: four lanes of a draft's block. On a 48 GB M5 Pro, staging for
// 64 rows took 192 places of an expert from Qwen3.8-Flash-Next's expert
// cache, and 2.4-3.8% more time a token at one and two lanes and 5-6% more
// at three and four lanes' steps of 32 rows; a step of more rows loads in
// two rounds, 29% more GPU a step at 48 rows and 19% more at 64.
constexpr uint32_t kCycleRows = 32;
// A load's rows are a long chunk when they route at least this many times as
// many experts as a block has: routed evenly, that many routes leave about
// e^-3, 5%, of the experts unrouted, so it routes nearly every expert.
constexpr uint64_t kLongChunkRoutes = 3;

// What a load serves, which ExpertStoreStats::uses and Impl::stepTimes hold a
// use for, at its value: a prompt's chunks, or a decode step, whose steps
// route their lanes' verify rows (ops::MoeBuffers::lanes).
enum class LoadUse : size_t { Prefill, Decode };

// One projection of an expert of some size: rows x columns in format, its
// native rows rowBytes each, and the bytes of its planes. Its staged rows
// are those native rows, or, where the file stores the planes the GPU builds
// them from (storedPlanes), those planes as stored, stored[p] bytes a row.
struct ProjectionLayout final {
  uint32_t format = 0;
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t rowBytes = 0;
  std::array<uint64_t, 3> planes{}; // plane0, plane1, meta
  std::array<uint64_t, 3> stored{}; // codes, scales, biases; none for native rows
  // The bytes of an expert's staged plane p; the native rows are plane 0.
  [[nodiscard]] uint64_t stagedBytes(size_t p) const noexcept {
    return rows * (stored[0] ? stored[p] : p ? 0 : rowBytes);
  }
  // A place of it in the staging: each staged plane widened to whole pages
  // and a page more, so that the plane's rows of a run of consecutive
  // experts in consecutive places, read widened to whole pages, fit in them
  // (Impl::Run), and every plane starts on a page.
  [[nodiscard]] uint64_t placeBytes() const noexcept {
    uint64_t bytes = 0;
    for (size_t p = 0; p < 3; ++p)
      if (stagedBytes(p)) bytes += alignUp(stagedBytes(p)) + kHostPageBytes;
    return bytes;
  }
  bool operator==(const ProjectionLayout &) const = default;
};
using ExpertLayout = std::array<ProjectionLayout, 3>; // gate, up, down

ExpertLayout expertLayout(const gguf::StreamedExperts &experts, ops::MoeShape shape) {
  const uint64_t intermediate = shape.expertIntermediateSize, hidden = shape.hiddenSize;
  const std::array<uint64_t, 3> rows{intermediate, intermediate, hidden}, columns{hidden, hidden, intermediate};
  ExpertLayout layout;
  for (size_t z = 0; z < layout.size(); ++z) {
    const gguf::Repack &repack = experts.projections[z];
    if (repack.format >= GGUF_FMT_COUNT || repack.rows != shape.experts * rows[z] || repack.columns != columns[z])
      throw std::invalid_argument("streamed experts do not match the MoE shape");
    const QuantFormat &format = kQuantFormats[repack.format];
    const GgufPlaneBytes planes = ggufPlaneBytes(format, rows[z], columns[z]);
    layout[z] = {repack.format, rows[z], columns[z], ggufRowBytes(format, columns[z]),
                 {planes.plane0, planes.plane1, planes.meta}, {}};
    if (const auto stored = storedPlanes(repack))
      for (size_t p = 0; p < 3; ++p) layout[z].stored[p] = (*stored)[p].rowBytes;
  }
  return layout;
}

// The bytes of a chunk of `slots` experts of a layout: each projection's
// planes in a region of their own. A size's chunks take the bytes of one
// chunk of all its slots (ExpertChunkLayout).
uint64_t arenaBytes(const ExpertLayout &layout, uint64_t slots) noexcept {
  uint64_t bytes = 0;
  for (const ProjectionLayout &projection : layout)
    for (const uint64_t plane : projection.planes) bytes += alignWeightOffset(slots * plane);
  return bytes;
}

// Places of experts in the staging: place p's rows of projection z from
// at(p, z) on, in width[z] bytes (ProjectionLayout::placeBytes), projection
// after projection, place after place.
struct Places final {
  std::array<uint64_t, 3> base{}, width{};
  uint32_t count = 0;

  Places() = default;
  Places(const std::array<uint64_t, 3> &placeBytes, uint32_t places) : count(places) {
    uint64_t at = 0;
    for (size_t z = 0; z < 3; ++z) {
      base[z] = at;
      width[z] = placeBytes[z];
      at += uint64_t{places} * width[z];
    }
  }
  [[nodiscard]] uint64_t at(uint32_t place, uint32_t z) const noexcept { return base[z] + place * width[z]; }
  [[nodiscard]] uint64_t bytes() const noexcept { return base[2] + uint64_t{count} * width[2]; }
};

// What a store's blocks alone decide (the store and ExpertStore::
// fixedBytes): each block's layout, the layouts and their blocks, the bytes
// of each projection of a place, the most of a streamed layout's expert (of
// any layout's when none streams: the staging then only reads the sizes of
// one block, Impl::fill), and the staged planes of a job's projection
// (sources), 3 where any layout stages stored planes.
struct Geometry final {
  std::vector<uint32_t> layoutOf;
  std::vector<ExpertLayout> layouts;
  std::vector<uint32_t> blocks;
  std::array<uint64_t, 3> placeBytes{};
  uint32_t sourcePlanes = 1;

  // A layout of several blocks streams; one of one block holds every expert.
  [[nodiscard]] bool streams(uint32_t layout) const noexcept { return blocks[layout] > 1; }
};

Geometry geometryOf(const StreamedBlocks &streamed, ops::MoeShape shape) {
  if (!shape.valid() || streamed.blocks.empty()) throw std::invalid_argument("invalid expert store");
  Geometry g;
  for (const gguf::StreamedExperts &experts : streamed.blocks) {
    const ExpertLayout layout = expertLayout(experts, shape);
    const auto found = std::ranges::find(g.layouts, layout);
    const uint32_t index = static_cast<uint32_t>(found - g.layouts.begin());
    if (found == g.layouts.end()) {
      g.layouts.push_back(layout);
      g.blocks.push_back(0);
    }
    ++g.blocks[index];
    g.layoutOf.push_back(index);
  }
  const bool streaming = std::ranges::any_of(g.blocks, [](uint32_t blocks) { return blocks > 1; });
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout)
    for (size_t z = 0; z < 3; ++z) {
      if (g.streams(layout) || !streaming)
        g.placeBytes[z] = std::max(g.placeBytes[z], g.layouts[layout][z].placeBytes());
      if (g.layouts[layout][z].stored[0]) g.sourcePlanes = 3;
    }
  return g;
}

// The staging: the experts of a block kCycleRows rows may route, and at
// least two places, of which a round of a load of more rows than those
// stages one half.
constexpr char kPackedMagic[8] = {'S', 'P', 'L', 'X', 'P', 'K', '0', '1'};
constexpr uint32_t kPackedVersion = 1;
constexpr uint64_t kPackedMinTotalBytes = 1ULL << 30;
constexpr uint64_t kPackedFreeMarginBytes = 4ULL << 30;
constexpr uint64_t kGpuCacheLineBytes = 128;
constexpr uint32_t kDefaultPackedAheadPlaces = 1;
constexpr uint32_t kPackedPrefillDirectCap = 96;

enum class PackedMode : uint8_t { Disabled, Auto, Force };

PackedMode packedModeFromEnv() noexcept {
  const char *env = std::getenv("SPLASH_PACKED_EXPERTS");
  if (!env || !*env) return PackedMode::Auto;
  const std::string_view v(env);
  if (v == "0" || v == "off" || v == "false" || v == "no") return PackedMode::Disabled;
  if (v == "force" || v == "always") return PackedMode::Force;
  return PackedMode::Auto;
}

uint32_t packedAheadPlacesFromEnv() noexcept {
  const char *env = std::getenv("SPLASH_PACKED_AHEAD_PLACES");
  if (!env || !*env) return kDefaultPackedAheadPlaces;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0' || parsed < 1 || parsed > 128) return kDefaultPackedAheadPlaces;
  return static_cast<uint32_t>(parsed);
}

std::filesystem::path packedCacheDir() {
  if (const char *env = std::getenv("SPLASH_PACKED_EXPERTS_DIR"); env && *env) return std::filesystem::path(env);
  if (const char *home = std::getenv("HOME"); home && *home)
    return std::filesystem::path(home) / "Library/Application Support/Splash/cache/packed-experts";
  return {};
}

struct PackedFileHeader final {
  char magic[8];
  uint32_t version;
  uint32_t blockCount;
  uint32_t expertsPerBlock;
  uint32_t reserved;
  uint64_t keyLo;
  uint64_t keyHi;
  uint64_t totalFileBytes;
  uint64_t headerBytes;
};

struct PackedBlockEntry final {
  uint64_t blockOffset;
  uint64_t expertStride;
  uint64_t payloadBytes;
  uint64_t reserved;
};

struct PackedSpec final {
  std::filesystem::path path;
  uint64_t keyLo = 0;
  uint64_t keyHi = 0;
  uint64_t headerBytes = 0;
  uint64_t totalFileBytes = 0;
  uint64_t maxExpertStride = 0;
  uint32_t aheadPlaces = kDefaultPackedAheadPlaces;
  std::vector<PackedBlockEntry> blocks;
};

struct Hash128 final {
  uint64_t lo = 14695981039346656037ULL;
  uint64_t hi = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
  void mixBytes(const void *data, size_t size) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
      lo ^= p[i];
      lo *= 1099511628211ULL;
      hi ^= static_cast<uint64_t>(p[i]) + (lo >> 32);
      hi *= 1099511628211ULL;
    }
  }
  template <class T>
  void mix(const T &value) noexcept {
    mixBytes(&value, sizeof(T));
  }
  [[nodiscard]] std::string hex() const {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << hi << std::setw(16) << lo;
    return out.str();
  }
};

std::optional<uint64_t> availableDiskBytes(const std::filesystem::path &path) {
  std::error_code ec;
  std::filesystem::path probe = path;
  while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
    const std::filesystem::path parent = probe.parent_path();
    if (parent == probe) break;
    probe = parent;
  }
  if (probe.empty()) return std::nullopt;
  struct statvfs vfs{};
  if (statvfs(probe.c_str(), &vfs) != 0) return std::nullopt;
  return static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
}

std::optional<PackedSpec> packedCacheSpec(const StreamedBlocks &streamed, const Geometry &g, ops::MoeShape shape) {
  const PackedMode mode = packedModeFromEnv();
  if (mode == PackedMode::Disabled) return std::nullopt;
  const std::filesystem::path dir = packedCacheDir();
  if (dir.empty()) return std::nullopt;
  const bool anyStream = std::ranges::any_of(g.blocks, [](uint32_t count) { return count > 1; });
  if (!anyStream) return std::nullopt;

  // Require every streamed plane to be a multiple of the GPU cache line (128 B)
  // so CPU writes into newly claimed slots never share a cache line with
  // concurrent beside reads of resident slots.
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout) {
    if (!g.streams(layout)) continue;
    for (size_t z = 0; z < 3; ++z)
      for (size_t p = 0; p < 3; ++p)
        if (g.layouts[layout][z].planes[p] % kGpuCacheLineBytes != 0) return std::nullopt;
  }

  Hash128 hash;
  hash.mixBytes(kPackedMagic, sizeof(kPackedMagic));
  hash.mix(kPackedVersion);
  hash.mix(shape.experts);
  hash.mix(shape.hiddenSize);
  hash.mix(shape.expertIntermediateSize);
  const uint64_t blockCount = streamed.blocks.size();
  hash.mix(blockCount);

  PackedSpec spec;
  spec.aheadPlaces = packedAheadPlacesFromEnv();
  spec.headerBytes = alignUp(sizeof(PackedFileHeader) + blockCount * sizeof(PackedBlockEntry));
  spec.blocks.resize(blockCount);

  uint64_t offset = spec.headerBytes;
  for (uint32_t b = 0; b < blockCount; ++b) {
    const uint32_t layoutIndex = g.layoutOf[b];
    const ExpertLayout &layout = g.layouts[layoutIndex];
    const bool streamsBlock = g.streams(layoutIndex);
    hash.mix(layoutIndex);
    hash.mix(streamsBlock);
    if (!streamsBlock) continue;

    uint64_t payload = 0;
    for (size_t z = 0; z < 3; ++z) {
      const ProjectionLayout &proj = layout[z];
      hash.mix(proj.format);
      hash.mix(proj.rows);
      hash.mix(proj.columns);
      hash.mix(proj.rowBytes);
      hash.mix(proj.planes);
      hash.mix(proj.stored);
      for (size_t p = 0; p < 3; ++p) payload += proj.planes[p];

      const gguf::Repack &repack = streamed.blocks[b].projections[z];
      const uint64_t srcCount = repack.sources.size();
      hash.mix(srcCount);
      if (srcCount == 0) return std::nullopt;
      for (const gguf::TensorRows &src : repack.sources) {
        if (!src.file) return std::nullopt;
        hash.mix(src.file->identity());
        hash.mix(src.file->dataOffset());
        hash.mix(src.type);
        hash.mix(src.offset);
        hash.mix(src.rows);
        hash.mix(src.rowBytes);
        hash.mix(src.order.from);
        hash.mix(src.order.headRows);
        hash.mix(src.order.keyHeads);
        hash.mix(src.order.valueHeadsPerKey);
        hash.mix(src.order.reversed);
        hash.mix(src.ggufNvfp4RowBytes);
        hash.mix(src.float16Type);
        hash.mix(src.float16RowBytes);
        hash.mix(src.float8RowBytes);
        hash.mix(src.first);
        hash.mix(src.windows);
        hash.mix(src.window);
        const bool hasScale = src.scale.file != nullptr;
        hash.mix(hasScale);
        if (hasScale) {
          hash.mix(src.scale.file->identity());
          hash.mix(src.scale.file->dataOffset());
          hash.mix(src.scale.offset);
          hash.mix(src.scale.bytes);
          hash.mix(src.scale.rowsPerValue);
          hash.mix(src.scale.bfloat16);
          hash.mix(src.scale.reciprocal);
          hash.mix(src.scale.divisor);
        }
      }
    }
    const uint64_t stride = alignUp(payload);
    spec.blocks[b] = {offset, stride, payload, 0};
    spec.maxExpertStride = std::max(spec.maxExpertStride, stride);
    offset += uint64_t{shape.experts} * stride;
  }

  spec.totalFileBytes = offset;
  if (mode == PackedMode::Auto && spec.totalFileBytes < kPackedMinTotalBytes) return std::nullopt;
  spec.keyLo = hash.lo;
  spec.keyHi = hash.hi;
  spec.path = dir / ("experts-" + hash.hex() + ".splx");

  // If cache file does not already exist at expected size, verify sufficient free disk space.
  struct stat st{};
  const bool existsSameSize = (stat(spec.path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                               static_cast<uint64_t>(st.st_size) == spec.totalFileBytes);
  if (!existsSameSize) {
    const std::optional<uint64_t> freeBytes = availableDiskBytes(dir);
    if (!freeBytes || *freeBytes < spec.totalFileBytes + kPackedFreeMarginBytes) return std::nullopt;
  }
  return spec;
}

void preadAll(int fd, uint8_t *dst, uint64_t size, uint64_t offset) {
  while (size > 0) {
    const ssize_t n = ::pread(fd, dst, size, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::system_error(errno, std::generic_category(), "pread packed expert cache");
    if (n == 0) throw std::runtime_error("truncated packed expert cache");
    dst += n;
    offset += static_cast<uint64_t>(n);
    size -= static_cast<uint64_t>(n);
  }
}

void pwriteAll(int fd, const uint8_t *src, uint64_t size, uint64_t offset) {
  while (size > 0) {
    const ssize_t n = ::pwrite(fd, src, size, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::system_error(errno, std::generic_category(), "pwrite packed expert cache");
    if (n == 0) throw std::runtime_error("short pwrite to packed expert cache");
    src += n;
    offset += static_cast<uint64_t>(n);
    size -= static_cast<uint64_t>(n);
  }
}

void preadvAll(int fd, struct iovec *iov, int count, uint64_t offset) {
  int idx = 0;
  while (idx < count) {
    const ssize_t n = ::preadv(fd, iov + idx, count - idx, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::system_error(errno, std::generic_category(), "preadv packed expert cache");
    if (n == 0) throw std::runtime_error("truncated packed expert cache");
    offset += static_cast<uint64_t>(n);
    size_t rem = static_cast<size_t>(n);
    while (idx < count && rem > 0) {
      if (rem >= iov[idx].iov_len) {
        rem -= iov[idx].iov_len;
        ++idx;
      } else {
        iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
        iov[idx].iov_len -= rem;
        rem = 0;
      }
    }
  }
}

int tryOpenPackedCache(const PackedSpec &spec, ops::MoeShape shape) {
  const int fd = ::open(spec.path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || static_cast<uint64_t>(st.st_size) != spec.totalFileBytes) {
    ::close(fd);
    return -1;
  }
  try {
    std::vector<uint8_t> headerBuf(spec.headerBytes);
    preadAll(fd, headerBuf.data(), headerBuf.size(), 0);
    PackedFileHeader hdr{};
    std::memcpy(&hdr, headerBuf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kPackedMagic, sizeof(kPackedMagic)) != 0 || hdr.version != kPackedVersion ||
        hdr.blockCount != spec.blocks.size() || hdr.expertsPerBlock != shape.experts || hdr.keyLo != spec.keyLo ||
        hdr.keyHi != spec.keyHi || hdr.totalFileBytes != spec.totalFileBytes || hdr.headerBytes != spec.headerBytes) {
      ::close(fd);
      return -1;
    }
    const auto *entries = reinterpret_cast<const PackedBlockEntry *>(headerBuf.data() + sizeof(PackedFileHeader));
    for (size_t b = 0; b < spec.blocks.size(); ++b) {
      if (entries[b].blockOffset != spec.blocks[b].blockOffset ||
          entries[b].expertStride != spec.blocks[b].expertStride ||
          entries[b].payloadBytes != spec.blocks[b].payloadBytes) {
        ::close(fd);
        return -1;
      }
    }
  } catch (...) {
    ::close(fd);
    return -1;
  }
  (void)::fcntl(fd, F_NOCACHE, 1);
  return fd;
}

uint32_t effectiveCycleRows(uint32_t cycleRows) noexcept {
  return cycleRows ? std::min(cycleRows, kCycleRows) : kCycleRows;
}

Places stagingOf(const Geometry &g, ops::MoeShape shape, uint32_t cycleRows) {
  const uint32_t rows = effectiveCycleRows(cycleRows);
  return {g.placeBytes,
          static_cast<uint32_t>(std::max<uint64_t>(
              2, std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken)))};
}

uint64_t stagingBytesOf(const Geometry &g, ops::MoeShape shape, uint32_t cycleRows,
                        const std::optional<PackedSpec> &packed) {
  if (!packed) return stagingOf(g, shape, cycleRows).bytes();
  uint64_t onePlaceMin = 0;
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout) {
    std::array<uint64_t, 3> pb{};
    for (size_t z = 0; z < 3; ++z) pb[z] = g.layouts[layout][z].placeBytes();
    onePlaceMin = std::max(onePlaceMin, Places(pb, 1).bytes());
  }
  return std::max<uint64_t>(uint64_t{packed->aheadPlaces} * packed->maxExpertStride, onePlaceMin);
}

uint64_t fixedBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape, uint32_t cycleRows,
                      const std::optional<PackedSpec> &packed = std::nullopt) {
  const uint32_t rows = effectiveCycleRows(cycleRows);
  const uint64_t prediction =
      uint64_t{rows} * (shape.routerWidth() + 2ULL * shape.routesPerToken()) * sizeof(float);
  return stagingBytesOf(g, shape, rows, packed) + 2 * uint64_t{blocks} * shape.experts * sizeof(uint32_t) +
         uint64_t{shape.experts} * (sizeof(uint32_t) + 3 * g.sourcePlanes * sizeof(uint64_t)) + 4 * sizeof(uint32_t) +
         prediction;
}

// The smallest store (ExpertStore::minimumBytes): its fixed bytes and the
// chunks of each layout of a block's experts, which for a layout of one block
// are all of its experts.
uint64_t minimumBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape, uint32_t cycleRows,
                        const std::optional<PackedSpec> &packed = std::nullopt) {
  uint64_t bytes = fixedBytesOf(g, blocks, shape, cycleRows, packed);
  for (const ExpertLayout &layout : g.layouts)
    bytes += arenaBytes(layout, shape.experts);
  return bytes;
}

} // namespace

struct ExpertStore::Impl {
  // A run of a staged plane of projection z (ProjectionLayout::stagedBytes)
  // of consecutive experts in consecutive places, from staging byte `at` on:
  // read straight from `file` that stores it, `bytes` of it from `offset` on
  // (widened to whole pages), the first expert's `inPage` bytes in; or,
  // without a file, native rows built by readRepackRows into `bytes` bytes.
  struct Run final {
    const WeightSource *file = nullptr;
    uint64_t at = 0, offset = 0, bytes = 0, inPage = 0;
  };
  // `count` consecutive experts of block `block` from `expert` on, in
  // consecutive places from `place` on, and each projection's runs of them,
  // a run of each staged plane.
  struct Group final {
    uint32_t block = 0, expert = 0, count = 0, place = 0;
    std::array<std::array<Run, 3>, 3> runs;
  };
  // A read of bytes [from, to) of group `group`'s run of plane p of
  // projection z.
  struct Piece final {
    uint32_t group = 0, z = 0, p = 0;
    uint64_t from = 0, to = 0;
  };
  struct Reads final {
    std::vector<Group> groups;
    std::vector<Piece> pieces;
  };
  // The experts of one layout: their slots, a streamed size's recycled in
  // its order (SlotRecycler), in its floor chunk and elastic chunks
  // (streamedExpertChunkLayout), or a size of one block's in its floor chunk
  // alone (wholeExpertChunkLayout), each a buffer of the layout's regions
  // over its own slots. The first chunks.liveChunks() of them are live and
  // the recycler holds their slots; the others are released.
  struct Size final {
    ExpertLayout layout;
    uint32_t blocks = 0;
    // Whether its layout is of several blocks (Geometry::streams).
    bool streams = false;
    // Its slots at the cap, which its blocks' segments, owners and slot
    // tables count, and where its chunks hold them.
    uint32_t slots = 0;
    ExpertChunkLayout chunkLayout;
    // Its blocks' routed segments, of its slots' format and size and no
    // planes (bind), the chunks' buffers, and their regions as the expert
    // kernels reach them, checked for those segments, which its blocks share.
    std::array<ops::QuantizedSegment, 3> routed;
    std::vector<metal::MetalBuffer> buffers;
    ops::ExpertChunks chunks;
    // The repack of its staged rows into slots.
    MoeExpertLoadParams load{};
    uint32_t loadGroups = 0;
    // Which slot a load's missing expert takes.
    SlotRecycler recycling{0};
    std::vector<uint32_t> ownerBlock, ownerExpert; // kNoSlot when free

    // Its slots above its floor, as many as its live chunks hold, or `live`.
    [[nodiscard]] uint32_t aboveFloor() const noexcept { return aboveFloor(chunks.liveChunks()); }
    [[nodiscard]] uint32_t aboveFloor(uint32_t live) const noexcept {
      return chunkLayout.first(live) - chunkLayout.first(chunkLayout.floorChunks);
    }
  };
  struct Block final {
    uint32_t size = 0;
    gguf::StreamedExperts experts;
    std::vector<uint32_t> slot; // each expert's, kNoSlot when not resident
    uint32_t resident = 0;      // the experts that have a slot
    // Its router, shared-expert gate and selection bias (bind), which
    // predict its routes.
    ops::QuantizedSegment router, scalarGate;
    metal::MetalBuffer selectionBias;
  };
  // A step's tiles (ops::MoeLoadPart): the grouping's descriptors and count.
  struct PartTiles final {
    metal::MetalBuffer descriptors, count;
  };
  // The rows a predicting step routes (ops::MoeBuffers::laneRows): a decode
  // step's lanes' rows, which the selector wrote before the step's GPU work
  // ran up to its load, and no row of no lane; a prompt chunk's every row.
  struct RoutedRows final {
    uint32_t lanes = 0;
    metal::MetalBuffer laneRows;

    [[nodiscard]] bool routes(uint32_t row) const noexcept {
      if (!lanes)
        return true;
      const auto *layout = static_cast<const SplashLaneRows *>(laneRows.contents());
      for (uint32_t lane = 0; lane < lanes; ++lane)
        if (row - layout[lane].first < layout[lane].rows)
          return true;
      return false;
    }
  };

  Impl(metal::MetalBackend &backend, ops::MoeShape shape, Geometry geometry, std::shared_ptr<SsdReaders> readers,
       uint32_t cycleRows, uint32_t prefillChunks)
      : backend(backend), shape(shape), geometry(std::move(geometry)), cycleRows(effectiveCycleRows(cycleRows)),
        prefillGroupChunks(prefillChunks), readers(std::move(readers)) {}
  // The readers of a read-ahead read into this store's memory: they end the
  // pieces they took before it goes.
  ~Impl() {
    if (ahead.batch) readers->stop(*ahead.batch);
    if (packedAhead.batch) readers->stop(*packedAhead.batch);
    if (packedDirect.batch) readers->stop(*packedDirect.batch);
    if (packedFd >= 0) ::close(packedFd);
  }

  // Round `round` of the `rounds` of block `block`'s load (addLoad) of `rows`
  // rows in the tiles of `parts`, for `use`; `predicted` when the step
  // predicted the next block's routes (predictionRoutes and
  // predictionWeights), from the rows it routes (RoutedRows).
  void load(uint32_t block, LoadUse use, uint32_t rows, bool predicted, std::span<const PartTiles> parts,
            uint32_t round, uint32_t rounds, const RoutedRows &routed);
  void route(uint32_t block, std::span<const std::span<const MoeTileDescriptor>> parts, uint32_t rows,
             ExpertStoreStats::Use &use);
  // Whether a load of `rows` rows is at most kCycleRows: the staging
  // holds the experts they may route (stagingOf), the prediction's buffers
  // their rows, and the reads of so few experts end within about a
  // millisecond.
  [[nodiscard]] bool cycleLoad(uint32_t rows) const noexcept { return rows <= cycleRows; }
  // Whether a load of `rows` rows is a long chunk's, which routes nearly
  // every expert of its block.
  [[nodiscard]] bool longChunk(uint32_t rows) const noexcept {
    return uint64_t{rows} * shape.expertsPerToken >= kLongChunkRoutes * shape.experts;
  }
  // The experts a load of `rows` rows may route.
  [[nodiscard]] uint64_t routable(uint32_t rows) const noexcept {
    return std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken);
  }
  // The places a round of a load of `rows` rows stages: every place for a
  // cycle's load, which they hold, else half of them.
  [[nodiscard]] uint32_t roundPlaces(uint32_t rows) const noexcept {
    return cycleLoad(rows) ? places.count : places.count / 2;
  }
  [[nodiscard]] bool streams(uint32_t block) const noexcept { return sizes[blocks[block].size].streams; }
  // Adds to `reads` a group of the experts from `expert` on at the places
  // from `place` on of `staged`, `count` of them, read in pieces of at most
  // pieceBytes (whole pages, or whole rows for a built run), and returns it.
  const Group &addGroup(Reads &reads, uint32_t block, uint32_t expert, uint32_t count, uint32_t place,
                        const Places &staged, uint64_t pieceBytes) const;
  // Where expert k of `group` starts in the staging, its projection z's
  // staged plane p.
  [[nodiscard]] uint64_t expertAt(const Group &group, uint32_t k, uint32_t z, uint32_t p) const noexcept {
    const Run &run = group.runs[z][p];
    return run.at + run.inPage + k * sizes[blocks[group.block].size].layout[z].stagedBytes(p);
  }
  // Writes job `job`'s sources (MoE::addExpertLoad): where expert k of
  // `group` starts in the staging, each staged plane of each projection.
  void setSources(size_t job, const Group &group, uint32_t k) const {
    auto *at = static_cast<uint64_t *>(sources.contents()) + job * 3 * geometry.sourcePlanes;
    for (uint32_t z = 0; z < 3; ++z)
      for (uint32_t p = 0; p < geometry.sourcePlanes; ++p) at[z * geometry.sourcePlanes + p] = expertAt(group, k, z, p);
  }
  void readPieceInto(uint8_t *base, const Group &group, const Piece &piece) const;
  void readPiece(const Group &group, const Piece &piece) const;
  void stage(uint32_t block, uint32_t capacity, ExpertStoreStats::Use &use);
  void loadPacked(uint32_t block, LoadUse use, uint32_t rows, bool predicted, std::span<const PartTiles> parts,
                  const RoutedRows &routed);
  void preadvSlot(const Size &size, uint32_t slot, uint64_t fileOffset, uint64_t payloadBytes,
                  uint64_t expertStride) const;
  void scatterPackedToSlot(const Size &size, uint32_t slot, const uint8_t *src) const noexcept;
  void gatherSlotToPacked(const Size &size, uint32_t slot, uint8_t *dst, uint64_t expertStride) const noexcept;
  void buildPackedCache(const PackedSpec &spec);
  std::span<const uint32_t> predictedExperts(uint32_t rows, const RoutedRows &routed);
  void planAhead(uint32_t block, std::span<const uint32_t> experts, ExpertStoreStats::Use &use);
  void startAhead();
  void startAheadPacked();
  // The host step after a long chunk's load for `use`: block `block`'s
  // experts that are not resident read ahead into the whole staging.
  void readBlockAhead(uint32_t block, LoadUse use);
  void countAhead(size_t group, size_t from, size_t to);
  void countPackedAhead(size_t idx);
  void countPackedDirect(size_t idx);
  void clearPlanDirect();
  void retireDirectAhead();
  void retireAhead();
  void evict(Size &size, uint32_t slot);
  void abandon();
  void fill();
  // The streamed size whose last live elastic chunk goes next, the one with
  // the largest share of its slots above its floor, and the size whose next
  // elastic chunk comes back next, the one with the smallest; kNoSlot when
  // none has such a chunk; the first of them also at `live` chunks of each
  // size (publish: the chunks in the order they go).
  [[nodiscard]] uint32_t shrinkingSize() const;
  [[nodiscard]] uint32_t shrinkingSize(std::span<const uint32_t> live) const noexcept;
  // Whether the store may give chunks back now: it holds its memory, no
  // command is in flight, no load failed, and no routed expert waits to be
  // staged. A command that failed after a load's last round staged leaves
  // nothing the store knows of, but a failed command ends the engine before
  // any shrink (ExpertStore.hpp): these guards are a defence.
  [[nodiscard]] bool mayShrink() const {
    return !released && failure.empty() && pending.empty() && !backend.commandInFlight();
  }
  [[nodiscard]] uint32_t growingSize(uint64_t maxLiveBytes = 0) const noexcept;
  // Gives size `index`'s live chunks from `live` on back (releaseAboveFloor,
  // releaseToFloor); returns their bytes.
  uint64_t shrink(uint32_t index, uint32_t live, bool quiet = false);
  // Takes size `index`'s next chunk back under `admit`, its slots free.
  [[nodiscard]] metal::AllocationResult grow(uint32_t index, const metal::AllocationAdmission &admit);
  // The expert in slot `from` of `size` moves to its free slot `to`: its
  // planes, its owner, and its block's slot and table entry.
  void move(Size &size, uint32_t from, uint32_t to);
  // Before size `index`'s slots from `boundary` on are given back: no block
  // of it names them, every table entry of its blocks is the block's slot of
  // the expert (MOE_SLOT_ABSENT for one not resident), no slot from it on
  // has an owner, and its recycler holds the slots below it alone. Throws
  // std::logic_error otherwise.
  void requireBelow(uint32_t index, uint32_t boundary) const;
  // No repack names a slot: a load's host step that does not run (one
  // before it threw, or the command before it failed) leaves the repack
  // after it no job, rather than the last round's, whose slots a shrink may
  // have moved or given back; no slot is staged, as no load is under way;
  // and every load table entry names slot 0, inside every size's floor.
  void forgetRepack();
  // The live chunks' count, bytes and slots in the counters, none while the
  // store is released.
  void countLive();
  void publish();
  void publishCounters();

  metal::MetalBackend &backend;
  const ops::MoeShape shape;
  const Geometry geometry;
  const uint32_t cycleRows;
  const uint32_t prefillGroupChunks;
  const std::shared_ptr<SsdReaders> readers;
  // What holds the sources open, and their checks (StreamedBlocks).
  std::shared_ptr<const void> files;
  std::vector<std::function<void()>> checks;
  std::vector<Size> sizes;
  std::vector<Block> blocks;
  // The staging's places, and which of them the round being staged holds.
  Places places;
  std::vector<uint8_t> taken;
  // Slot tables (blocks x experts), their copies for the passes after a
  // load (ops::BlockMoeWeights::loadSlotTable), the staging, a round's jobs'
  // slots and their projections' sources (MoE::addExpertLoad's), and its
  // grid (MTLDispatchThreadgroupsIndirectArguments), all Shared.
  metal::MetalBuffer tables, loadTables, staging, jobs, sources, grid;
  // A cycle's load's prediction of the next block's routes (addLoad): its
  // router's fp32 scores of this block's input, then each row's experts and
  // routing weights as the routing selects them (ops::MoE::addRoutes), for
  // up to a cycle's rows; each expert's summed weight over the rows (negative
  // when none) orders the experts it names (predictedExperts).
  metal::MetalBuffer predictionScores, predictionRoutes, predictionWeights;
  std::vector<float> predictionSum;
  std::vector<uint32_t> everyExpert, predictionOrder;
  // A read-ahead (startAhead) of block `block`'s experts, one a group, on the
  // readers (`batch`), until the next round halts it (stage takes what it
  // read) and the next read-ahead retires it (retireAhead); its use counts
  // each group once (`counted`). And the read-ahead a step plans
  // (planAhead), which its `then` starts: block `block`'s experts, most
  // likely first, counted in `use`.
  std::optional<PackedSpec> packed;
  int packedFd = -1;
  struct PackedAhead final {
    uint32_t block = kNoSlot;
    uint64_t expertStride = 0;
    std::vector<uint32_t> experts;
    std::shared_ptr<SsdReaders::Batch> batch;
    ExpertStoreStats::Use *use = nullptr;
    std::vector<uint8_t> counted;
  } packedAhead;
  struct DirectEntry final {
    uint32_t expert;
    uint32_t slot;
  };
  struct PackedDirect final {
    uint32_t block = kNoSlot;
    uint32_t sizeIndex = kNoSlot;
    uint64_t expertStride = 0;
    std::vector<DirectEntry> entries;
    std::shared_ptr<SsdReaders::Batch> batch;
    ExpertStoreStats::Use *use = nullptr;
    std::vector<uint8_t> counted;
  } packedDirect;
  struct PlanDirect final {
    uint32_t block = kNoSlot;
    uint32_t sizeIndex = kNoSlot;
    std::vector<DirectEntry> entries;
    ExpertStoreStats::Use *use = nullptr;
  } planDirect;
  struct Ahead final {
    uint32_t block = kNoSlot;
    Reads reads;
    std::shared_ptr<SsdReaders::Batch> batch;
    ExpertStoreStats::Use *use = nullptr;
    std::vector<uint8_t> counted;
  } ahead;
  struct Plan final {
    uint32_t block = kNoSlot;
    std::vector<uint32_t> experts;
    ExpertStoreStats::Use *use = nullptr;
  } plan;

  // A load and release(), restore(), releaseAboveFloor() or growTowardCap(),
  // which never overlap (no command is in flight while the store gives its
  // memory back or takes it again), hand the state below and the sizes'
  // slots between their threads under `mutex`. stats() reads `published`, a
  // copy of the counters each of them leaves under statsMutex, and released()
  // the engine thread's own flag: neither waits for a load's reads.
  mutable std::mutex mutex;
  uint64_t serial = 0;
  // The routed experts of block pendingBlock's load that were not resident
  // and are not staged yet (`waiting`), in expert order, with the slots they
  // claimed, and those the round being staged stages: their slots hold no
  // expert until its repack ran.
  std::vector<std::pair<uint32_t, uint32_t>> pending, staged;
  std::vector<uint8_t> waiting;
  uint32_t pendingBlock = kNoSlot;
  // A round's reads.
  Reads now;
  // The tiles of the load being routed, one span per step it serves.
  std::vector<std::span<const MoeTileDescriptor>> partTiles;
  // The load that last routed each expert of the block being loaded.
  std::vector<uint64_t> routedIn;
  std::string failure;
  ExpertStoreStats counters;
  // The staging and tables (fixedBytes), which counters' bytes count.
  uint64_t fixedBytes = 0;
  // Cap bytes backed by releasable external memory (e.g. PrefillArena) and the
  // currently active cap ceiling (capBytes - deferredCapBytes + borrowed).
  uint64_t deferredCapBytes = 0;
  uint64_t activeCapBytes = 0;
  uint64_t borrowedBytes = 0;
  // Reusable scratch buffers for loadPacked() to eliminate per-layer heap churn.
  struct ReadyHit final {
    uint32_t slot;
    size_t idx;
  };
  struct InFlightHit final {
    uint32_t expert;
    uint32_t slot;
    size_t idx;
  };
  struct DirectInFlight final {
    uint32_t expert;
    uint32_t slot;
    size_t idx;
  };
  std::vector<ReadyHit> scratchReadyHits;
  std::vector<InFlightHit> scratchInFlightHits;
  std::vector<DirectInFlight> scratchDirectInFlight;
  std::vector<std::pair<uint32_t, uint32_t>> scratchDemandMisses;
  std::vector<std::pair<uint32_t, uint32_t>> scratchRetries;
  std::vector<uint8_t> scratchDirectAdopted;
  std::vector<uint32_t> scratchDirectIdxOf;
  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  bool released = false;
  // Per LoadUse, the round trips of the loads' host steps, which their
  // commands' completions add from Metal's thread.
  struct StepTimes final {
    LatencyHistogram pickup, work, resume;
  };
  std::array<StepTimes, 2> stepTimes;
};

// The expert in a slot, if any, is no longer resident.
void ExpertStore::Impl::evict(Size &size, uint32_t slot) {
  const uint32_t owner = size.ownerBlock[slot];
  if (owner == kNoSlot) return;
  const uint32_t expert = size.ownerExpert[slot];
  blocks[owner].slot[expert] = kNoSlot;
  --blocks[owner].resident;
  // A table entry of no resident expert is MOE_SLOT_ABSENT, which only the
  // grouping reads: it puts the expert's tiles past the resident ones, whose
  // passes run after the load that gives it a slot and read the load table.
  static_cast<uint32_t *>(tables.contents())[uint64_t{owner} * shape.experts + expert] = MOE_SLOT_ABSENT;
  size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
  --counters.resident;
}

// Routes block `index`'s load: the experts its tiles name, each once; those
// resident keep their slots, and the others claim one each, in expert order
// (stage reads consecutive experts together).
void ExpertStore::Impl::route(uint32_t index, std::span<const std::span<const MoeTileDescriptor>> parts,
                              uint32_t rows, ExpertStoreStats::Use &use) {
  Block &block = blocks[index];
  Size &size = sizes[block.size];
  const bool chunk = longChunk(rows);
  ++serial;
  pendingBlock = index;
  // Every routed expert's slot, for the passes after the load.
  uint32_t *loadTable = static_cast<uint32_t *>(loadTables.contents()) + uint64_t{index} * shape.experts;
  for (std::span<const MoeTileDescriptor> tiles : parts)
    for (const MoeTileDescriptor &tile : tiles) {
      // The shared expert's tiles (ids experts on) route nothing.
      const uint32_t expert = tile.expert;
      if (expert >= shape.experts || routedIn[expert] == serial) continue;
      routedIn[expert] = serial;
      ++use.routed;
      if (const uint32_t slot = block.slot[expert]; slot != kNoSlot) {
        size.recycling.touch(slot, serial, chunk);
        loadTable[expert] = slot;
        continue;
      }
      pending.push_back({expert, kNoSlot});
    }
  // Consecutive experts read together (stage).
  std::ranges::sort(pending);
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
  for (auto &[expert, slot] : pending) {
    slot = size.recycling.claim(uint64_t{index} << 32 | expert, serial, chunk);
    evict(size, slot);
    size.ownerBlock[slot] = index;
    size.ownerExpert[slot] = expert;
    block.slot[expert] = slot;
    table[expert] = loadTable[expert] = slot;
    waiting[expert] = 1;
    ++block.resident;
    ++counters.resident;
  }
  use.read += pending.size();
}

const ExpertStore::Impl::Group &ExpertStore::Impl::addGroup(Reads &reads, uint32_t index, uint32_t expert,
                                                            uint32_t count, uint32_t place, const Places &staged,
                                                            uint64_t pieceBytes) const {
  const Block &block = blocks[index];
  Group &group = reads.groups.emplace_back(Group{index, expert, count, place, {}});
  for (uint32_t z = 0; z < 3; ++z) {
    const ProjectionLayout &projection = sizes[block.size].layout[z];
    const gguf::Repack &repack = block.experts.projections[z];
    const uint64_t first = uint64_t{expert} * projection.rows;
    // Where the file stores each staged plane of the experts' rows: the
    // planes the GPU builds their native rows from (the layout's), or their
    // native rows as stored; else none, and the rows are built.
    std::array<std::optional<FileRows>, 3> stored;
    if (projection.stored[0]) {
      const std::array<PlaneRows, 3> planes = storedPlanes(repack).value();
      for (size_t p = 0; p < 3; ++p)
        if (planes[p].rowBytes) stored[p] = FileRows{planes[p].file, planes[p].offset + first * planes[p].rowBytes};
    } else {
      stored[0] = storedRepackRows(repack, first, uint64_t{count} * projection.rows);
    }
    uint64_t at = staged.at(place, z);
    for (uint32_t p = 0; p < 3; ++p) {
      const uint64_t bytes = count * projection.stagedBytes(p);
      if (!bytes) continue;
      Run &run = group.runs[z][p];
      run.at = at;
      run.bytes = bytes;
      uint64_t piece = std::max(pieceBytes / projection.rowBytes, uint64_t{1}) * projection.rowBytes;
      if (stored[p]) {
        // Widened to whole host pages: an uncached (F_NOCACHE) read skips the
        // buffer cache only when it starts and ends on them, in the file and
        // in memory. Through the cache, reads take about twice the CPU per GB.
        const uint64_t start = stored[p]->offset / kHostPageBytes * kHostPageBytes;
        run.file = stored[p]->file;
        run.offset = start;
        run.inPage = stored[p]->offset - start;
        run.bytes = std::min(alignUp(stored[p]->offset + bytes), stored[p]->file->bytes()) - start;
        piece = pieceBytes;
      }
      at += alignUp(run.bytes);
      for (uint64_t from = 0; from < run.bytes; from += piece)
        reads.pieces.push_back(
            {static_cast<uint32_t>(reads.groups.size() - 1), z, p, from, std::min(from + piece, run.bytes)});
    }
  }
  return group;
}

void ExpertStore::Impl::readPieceInto(uint8_t *base, const Group &group, const Piece &piece) const {
  const Run &run = group.runs[piece.z][piece.p];
  const std::span<uint8_t> to{base + run.at + piece.from, piece.to - piece.from};
  if (run.file) return run.file->readFile(run.offset + piece.from, to);
  const ProjectionLayout &projection = sizes[blocks[group.block].size].layout[piece.z];
  readRepackRows(blocks[group.block].experts.projections[piece.z],
                 uint64_t{group.expert} * projection.rows + piece.from / projection.rowBytes,
                 to.size() / projection.rowBytes, to.data());
}

void ExpertStore::Impl::readPiece(const Group &group, const Piece &piece) const {
  readPieceInto(static_cast<uint8_t *>(staging.contents()), group, piece);
}

void ExpertStore::Impl::preadvSlot(const Size &size, uint32_t slot, uint64_t fileOffset, uint64_t payloadBytes,
                                   uint64_t expertStride) const {
  const std::vector<metal::MetalBuffer> &regions = *size.chunks.planes();
  const uint32_t chunk = size.chunkLayout.chunkOf(slot);
  const uint64_t local = slot - size.chunkLayout.first(chunk);
  struct iovec iov[10];
  int iovCount = 0;
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t plane = 0; plane < 3; ++plane) {
      const uint64_t bytes = size.layout[z].planes[plane];
      if (!bytes) continue;
      const uint64_t region = z * 3 + plane;
      iov[iovCount].iov_base =
          static_cast<uint8_t *>(regions[chunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) + local * bytes;
      iov[iovCount].iov_len = bytes;
      ++iovCount;
    }
  alignas(kHostPageBytes) thread_local uint8_t padBuf[kHostPageBytes];
  if (expertStride > payloadBytes) {
    iov[iovCount].iov_base = padBuf;
    iov[iovCount].iov_len = expertStride - payloadBytes;
    ++iovCount;
  }
  preadvAll(packedFd, iov, iovCount, fileOffset);
}

void ExpertStore::Impl::scatterPackedToSlot(const Size &size, uint32_t slot, const uint8_t *src) const noexcept {
  const std::vector<metal::MetalBuffer> &regions = *size.chunks.planes();
  const uint32_t chunk = size.chunkLayout.chunkOf(slot);
  const uint64_t local = slot - size.chunkLayout.first(chunk);
  uint64_t off = 0;
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t plane = 0; plane < 3; ++plane) {
      const uint64_t bytes = size.layout[z].planes[plane];
      if (!bytes) continue;
      const uint64_t region = z * 3 + plane;
      std::memcpy(
          static_cast<uint8_t *>(regions[chunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) + local * bytes,
          src + off, bytes);
      off += bytes;
    }
}

void ExpertStore::Impl::gatherSlotToPacked(const Size &size, uint32_t slot, uint8_t *dst,
                                           uint64_t expertStride) const noexcept {
  const std::vector<metal::MetalBuffer> &regions = *size.chunks.planes();
  const uint32_t chunk = size.chunkLayout.chunkOf(slot);
  const uint64_t local = slot - size.chunkLayout.first(chunk);
  uint64_t off = 0;
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t plane = 0; plane < 3; ++plane) {
      const uint64_t bytes = size.layout[z].planes[plane];
      if (!bytes) continue;
      const uint64_t region = z * 3 + plane;
      std::memcpy(
          dst + off,
          static_cast<const uint8_t *>(regions[chunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) + local * bytes,
          bytes);
      off += bytes;
    }
  if (off < expertStride) std::memset(dst + off, 0, expertStride - off);
}

void ExpertStore::Impl::buildPackedCache(const PackedSpec &spec) {
  std::filesystem::create_directories(spec.path.parent_path());
  const std::filesystem::path tmpPath = spec.path.string() + ".tmp." + std::to_string(::getpid());
  int tmpFd = ::open(tmpPath.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
  if (tmpFd < 0)
    throw std::system_error(errno, std::generic_category(), "create packed expert cache " + tmpPath.string());
  (void)::fcntl(tmpFd, F_NOCACHE, 1);

  const auto started = AwakeClock::now();
  logLine("Building pre-repacked expert cache (", spec.totalFileBytes >> 20, " MiB) at ", spec.path.string(),
          " (one-time)...");

  try {
    std::vector<uint8_t> headerBuf(spec.headerBytes, 0);
    pwriteAll(tmpFd, headerBuf.data(), headerBuf.size(), 0);

    constexpr uint32_t kBuildBatch = 16;
    metal::MetalBuffer tempStaging;
    const metal::MetalBuffer *stageBuf = &staging;
    const uint32_t wantedPlaces = std::min<uint32_t>(shape.experts, kBuildBatch);
    const uint64_t wantedBytes = Places(geometry.placeBytes, wantedPlaces).bytes();
    if (wantedBytes > staging.sizeBytes()) {
      try {
        tempStaging = backend.allocateBuffer(wantedBytes, metal::BufferStorage::Shared, "experts/packed-build-staging");
        stageBuf = &tempStaging;
      } catch (const metal::MetalAllocationError &) {
        stageBuf = &staging;
      }
    }

    const uint64_t writeBufBytes = uint64_t{wantedPlaces} * spec.maxExpertStride;
    void *rawWrite = nullptr;
    if (posix_memalign(&rawWrite, kHostPageBytes, writeBufBytes) != 0) throw std::bad_alloc();
    std::unique_ptr<uint8_t, decltype(&std::free)> writeBuf(static_cast<uint8_t *>(rawWrite), &std::free);

    for (uint32_t index = 0; index < blocks.size(); ++index) {
      if (!streams(index)) continue;
      const Block &block = blocks[index];
      const Size &size = sizes[block.size];
      const PackedBlockEntry &entry = spec.blocks[index];
      std::array<uint64_t, 3> placeBytes;
      for (size_t z = 0; z < 3; ++z) placeBytes[z] = size.layout[z].placeBytes();
      const uint64_t onePlace = Places(placeBytes, 1).bytes();
      const uint32_t floorSlots = size.chunkLayout.first(size.chunkLayout.floorChunks);
      const uint32_t count = static_cast<uint32_t>(
          std::min<uint64_t>({shape.experts, floorSlots, wantedPlaces, stageBuf->sizeBytes() / onePlace}));
      if (!count) throw std::invalid_argument("packed expert cache staging holds less than one expert");
      const Places batch(placeBytes, count);
      uint8_t *stagePtr = static_cast<uint8_t *>(stageBuf->contents());

      for (uint32_t expert = 0; expert < shape.experts; expert += batch.count) {
        const uint32_t experts = std::min(batch.count, shape.experts - expert);
        now.groups.clear();
        now.pieces.clear();
        const Group &group = addGroup(now, index, expert, experts, 0, batch, kLoadStepBytes);
        readers->run(now.pieces.size(), [&](size_t task) { readPieceInto(stagePtr, group, now.pieces[task]); });
        for (const std::function<void()> &check : checks) check();

        auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
        for (uint32_t k = 0; k < experts; ++k) {
          jobSlots[k] = k;
          setSources(k, group, k);
        }
        auto *threadgroups = static_cast<uint32_t *>(grid.contents());
        threadgroups[0] = size.loadGroups;
        threadgroups[1] = experts;
        threadgroups[2] = 3;
        metal::CommandGraph graph;
        ops::MoE::addExpertLoad(graph, *stageBuf, size.chunks, jobs, sources, size.load, experts,
                                metal::IndirectGrid{grid, 0});
        static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

        for (uint32_t k = 0; k < experts; ++k)
          gatherSlotToPacked(size, k, writeBuf.get() + uint64_t{k} * entry.expertStride, entry.expertStride);
        pwriteAll(tmpFd, writeBuf.get(), uint64_t{experts} * entry.expertStride,
                  entry.blockOffset + uint64_t{expert} * entry.expertStride);
      }
    }
    forgetRepack();

    PackedFileHeader hdr{};
    std::memcpy(hdr.magic, kPackedMagic, sizeof(kPackedMagic));
    hdr.version = kPackedVersion;
    hdr.blockCount = static_cast<uint32_t>(spec.blocks.size());
    hdr.expertsPerBlock = shape.experts;
    hdr.keyLo = spec.keyLo;
    hdr.keyHi = spec.keyHi;
    hdr.totalFileBytes = spec.totalFileBytes;
    hdr.headerBytes = spec.headerBytes;
    std::memcpy(headerBuf.data(), &hdr, sizeof(hdr));
    std::memcpy(headerBuf.data() + sizeof(hdr), spec.blocks.data(),
                spec.blocks.size() * sizeof(PackedBlockEntry));
    pwriteAll(tmpFd, headerBuf.data(), headerBuf.size(), 0);
    if (::fsync(tmpFd) != 0) throw std::system_error(errno, std::generic_category(), "fsync packed expert cache");
    ::close(tmpFd);
    tmpFd = -1;
    if (::rename(tmpPath.c_str(), spec.path.c_str()) != 0)
      throw std::system_error(errno, std::generic_category(), "rename packed expert cache");

    const double elapsed = std::chrono::duration<double>(AwakeClock::now() - started).count();
    logLine("Pre-repacked expert cache ready in ", std::fixed, std::setprecision(1), elapsed, " s (",
            spec.totalFileBytes >> 20, " MiB).");
  } catch (...) {
    if (tmpFd >= 0) ::close(tmpFd);
    ::unlink(tmpPath.c_str());
    forgetRepack();
    throw;
  }
}

// Stages a round of block `index`'s load: first the experts it routes that
// the read-ahead began, where they are, reading what the readers had not or
// failed to; then the others waiting, in expert order, in the lowest places
// left, up to `capacity` in all, each projection's runs of consecutive
// experts in consecutive places in reads of at most kLoadStepBytes. It
// writes their repack's jobs and grid.
void ExpertStore::Impl::stage(uint32_t index, uint32_t capacity, ExpertStoreStats::Use &use) {
  std::ranges::fill(taken, uint8_t{0});
  now.groups.clear();
  now.pieces.clear();
  auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
  const auto addJob = [&](const Group &group, uint32_t k) {
    const uint32_t expert = group.expert + k;
    const size_t job = staged.size();
    jobSlots[job] = blocks[index].slot[expert];
    setSources(job, group, k);
    staged.push_back({expert, jobSlots[job]});
    waiting[expert] = 0;
  };
  // A read-ahead's group is one expert, and its pieces follow one another.
  // Of the pieces its readers still read (it is halted), the round waits for
  // those of an expert it stages, a few hundred us at most, and keeps the
  // places of the others.
  const std::vector<Piece> &aheadPieces = ahead.reads.pieces;
  const SsdReaders::Batch *batch = ahead.batch.get();
  const auto reading = [&](size_t piece) { return piece < batch->taken() && !batch->ended(piece); };
  struct InFlightAhead final {
    uint32_t nowGroup;
    uint32_t aheadGroup;
    size_t piece;
    size_t end;
    bool hadUnread;
  };
  std::vector<InFlightAhead> inFlight;
  for (size_t piece = 0, end = 0; batch && piece < aheadPieces.size(); piece = end) {
    const uint32_t at = aheadPieces[piece].group;
    const Group &group = ahead.reads.groups[at];
    while (end < aheadPieces.size() && aheadPieces[end].group == at) ++end;
    const bool routed = ahead.block == index && waiting[group.expert];
    bool ended = true;
    for (size_t rest = piece; rest < end; ++rest) ended = ended && !reading(rest);
    if (!routed) {
      if (!ended) {
        taken[group.place] = 1;
      } else {
        countAhead(at, piece, end);
      }
      continue;
    }
    taken[group.place] = 1;
    now.groups.push_back(group);
    const uint32_t nowGroup = static_cast<uint32_t>(now.groups.size() - 1);
    bool hadUnread = false;
    for (size_t rest = piece; rest < end; ++rest)
      if (rest >= batch->taken() || (batch->ended(rest) && batch->failed(rest))) {
        const Piece &unread = aheadPieces[rest];
        now.pieces.push_back({nowGroup, unread.z, unread.p, unread.from, unread.to});
        hadUnread = true;
      }
    addJob(now.groups.back(), 0);
    if (ended) {
      countAhead(at, piece, end);
      use.prefetched += !hadUnread;
    } else {
      // Overlap any in-flight ahead piece with the demand reads below instead
      // of spinning before readers->run().
      inFlight.push_back({nowGroup, at, piece, end, hadUnread});
    }
  }
  const uint64_t left = std::ranges::count_if(pending, [&](const auto &entry) { return waiting[entry.first]; });
  const uint64_t due = std::max<uint64_t>(staged.size(), std::min<uint64_t>(capacity, staged.size() + left));
  uint32_t place = 0;
  for (size_t at = 0; at < pending.size() && staged.size() < due;) {
    if (!waiting[pending[at].first]) {
      ++at;
      continue;
    }
    while (place < places.count && taken[place]) ++place;
    if (place == places.count) throw std::logic_error("an expert load's round has fewer places than experts due");
    // Consecutive experts waiting, in consecutive free places, read together.
    uint32_t count = 1;
    while (at + count < pending.size() && staged.size() + count < due &&
           pending[at + count].first == pending[at].first + count && waiting[pending[at + count].first] &&
           place + count < places.count && !taken[place + count])
      ++count;
    const Group &group = addGroup(now, index, pending[at].first, count, place, places, kLoadStepBytes);
    for (uint32_t k = 0; k < count; ++k) {
      taken[place + k] = 1;
      addJob(group, k);
    }
    at += count;
  }
  std::atomic<uint64_t> bytes = 0;
  if (!now.pieces.empty()) {
    readers->run(now.pieces.size(), [&](size_t task) {
      const Piece &piece = now.pieces[task];
      readPiece(now.groups[piece.group], piece);
      bytes += piece.to - piece.from;
    });
  }
  if (!inFlight.empty()) {
    std::vector<Piece> retries;
    for (const InFlightAhead &entry : inFlight) {
      bool whole = !entry.hadUnread;
      for (size_t rest = entry.piece; rest < entry.end; ++rest) {
        while (reading(rest)) std::this_thread::yield();
        if (rest < batch->taken() && batch->failed(rest)) {
          const Piece &failed = aheadPieces[rest];
          retries.push_back({entry.nowGroup, failed.z, failed.p, failed.from, failed.to});
          whole = false;
        }
      }
      countAhead(entry.aheadGroup, entry.piece, entry.end);
      use.prefetched += whole;
    }
    if (!retries.empty()) {
      readers->run(retries.size(), [&](size_t task) {
        const Piece &piece = retries[task];
        readPiece(now.groups[piece.group], piece);
        bytes += piece.to - piece.from;
      });
    }
  }
  use.readBytes += bytes;
  // What the load read is the sources' as they were opened.
  if (!staged.empty())
    for (const std::function<void()> &check : checks) check();
  std::erase_if(pending, [&](const auto &entry) { return !waiting[entry.first]; });
  auto *threadgroups = static_cast<uint32_t *>(grid.contents());
  threadgroups[0] = sizes[blocks[index].size].loadGroups;
  threadgroups[1] = static_cast<uint32_t>(staged.size());
  threadgroups[2] = 3;
}

// The next block's experts a step's prediction names for those of its `rows`
// rows it routes, by their summed routing weights, the largest first.
std::span<const uint32_t> ExpertStore::Impl::predictedExperts(uint32_t rows, const RoutedRows &routed) {
  const auto *selected = static_cast<const uint32_t *>(predictionRoutes.contents());
  const auto *weights = static_cast<const float *>(predictionWeights.contents());
  const uint32_t routes = shape.routesPerToken();
  predictionOrder.clear();
  uint32_t activeRows = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    if (!routed.routes(row)) continue;
    ++activeRows;
    for (uint32_t route = 0; route < shape.expertsPerToken; ++route) {
      const uint64_t at = uint64_t{row} * routes + route;
      const uint32_t expert = selected[at];
      if (expert >= shape.experts) continue;
      float &sum = predictionSum[expert];
      if (sum < 0) {
        sum = 0;
        predictionOrder.push_back(expert);
      }
      sum += weights[at];
    }
  }
  std::ranges::stable_sort(predictionOrder, std::ranges::greater{},
                           [&](uint32_t expert) { return predictionSum[expert]; });
  // Drop low-confidence tail predictions that waste SSD bandwidth and clog the
  // NVMe queue when the next layer arrives, while always keeping the top-k
  // experts of a single-row step.
  const float minWeight = activeRows > 1 ? kAheadMinRowWeight * static_cast<float>(activeRows) : 0.0F;
  size_t kept = 0;
  for (const uint32_t expert : predictionOrder) {
    if (kept < predictionOrder.size() && predictionSum[expert] >= minWeight) ++kept;
    predictionSum[expert] = -1;
  }
  predictionOrder.resize(kept);
  return predictionOrder;
}

// Plans a read-ahead of block `index`'s experts `experts` (most likely
// first), which the step's `then` starts (startAhead).
void ExpertStore::Impl::planAhead(uint32_t index, std::span<const uint32_t> experts, ExpertStoreStats::Use &use) {
  plan.block = index;
  plan.experts.assign(experts.begin(), experts.end());
  plan.use = &use;
}

// Once the GPU went on (readers that start reading as the step ends hold its
// release back, 30-60 us a decode step), retires the last read-ahead and
// reads the planned experts ahead, in that order, into the places the round
// just staged left free, as many as there are. A release forgets the plan.
// It runs after the step let the GPU go on, where a throw would outlive the
// command, so it does not throw: an error becomes the store's failure, which
// the next load reports.
void ExpertStore::Impl::clearPlanDirect() {
  if (planDirect.block != kNoSlot && planDirect.sizeIndex < sizes.size()) {
    Size &sz = sizes[planDirect.sizeIndex];
    for (const DirectEntry &e : planDirect.entries) sz.recycling.free(e.slot);
  }
  planDirect.entries.clear();
  planDirect.block = kNoSlot;
  planDirect.sizeIndex = kNoSlot;
  planDirect.use = nullptr;
}

void ExpertStore::Impl::countPackedDirect(size_t idx) {
  if (packedDirect.counted[idx]) return;
  packedDirect.counted[idx] = 1;
  const SsdReaders::Batch &batch = *packedDirect.batch;
  if (idx < batch.taken() && !batch.failed(idx)) {
    packedDirect.use->readBytes += packedDirect.expertStride;
    ++packedDirect.use->readAhead;
  }
}

void ExpertStore::Impl::startAheadPacked() {
  std::lock_guard lock(mutex);
  const bool hasDirect = planDirect.block != kNoSlot;
  const bool hasStaged = plan.block != kNoSlot;
  if (!hasDirect && !hasStaged) return;
  try {
    // Move planDirect out before retireAhead() (which clears un-started planDirect).
    PlanDirect launchDirect;
    if (hasDirect) {
      launchDirect = std::move(planDirect);
      planDirect.block = kNoSlot;
      planDirect.sizeIndex = kNoSlot;
      planDirect.entries.clear();
      planDirect.use = nullptr;
    }
    retireAhead();
    if (!failure.empty() || released) {
      plan.block = kNoSlot;
      if (launchDirect.block != kNoSlot && launchDirect.sizeIndex < sizes.size()) {
        Size &sz = sizes[launchDirect.sizeIndex];
        for (const DirectEntry &e : launchDirect.entries) sz.recycling.free(e.slot);
      }
      return;
    }
    if (launchDirect.block != kNoSlot && !launchDirect.entries.empty()) {
      plan.block = kNoSlot;
      const uint32_t blockIndex = launchDirect.block;
      const uint32_t sizeIndex = launchDirect.sizeIndex;
      const PackedBlockEntry &entry = packed->blocks[blockIndex];
      packedDirect.block = blockIndex;
      packedDirect.sizeIndex = sizeIndex;
      packedDirect.expertStride = entry.expertStride;
      packedDirect.entries = std::move(launchDirect.entries);
      packedDirect.use = launchDirect.use;
      packedDirect.counted.assign(packedDirect.entries.size(), 0);
      const uint64_t blockOffset = entry.blockOffset;
      const uint64_t payloadBytes = entry.payloadBytes;
      const uint64_t stride = entry.expertStride;
      packedDirect.batch = readers->start(
          packedDirect.entries.size(),
          [this, sizeIndex, blockOffset, payloadBytes, stride](size_t idx) {
            const DirectEntry &e = packedDirect.entries[idx];
            preadvSlot(sizes[sizeIndex], e.slot, blockOffset + uint64_t{e.expert} * stride, payloadBytes, stride);
          },
          kAheadReaders);
      return;
    }
    if (plan.block == kNoSlot || plan.experts.empty()) {
      plan.block = kNoSlot;
      return;
    }
    const uint32_t blockIndex = std::exchange(plan.block, kNoSlot);
    const PackedBlockEntry &entry = packed->blocks[blockIndex];
    packedAhead.experts.clear();
    for (const uint32_t expert : plan.experts) {
      if (blocks[blockIndex].slot[expert] != kNoSlot) continue;
      packedAhead.experts.push_back(expert);
      if (packedAhead.experts.size() == packed->aheadPlaces) break;
    }
    if (packedAhead.experts.empty()) return;
    packedAhead.block = blockIndex;
    packedAhead.expertStride = entry.expertStride;
    packedAhead.use = plan.use;
    packedAhead.counted.assign(packedAhead.experts.size(), 0);
    uint8_t *base = static_cast<uint8_t *>(staging.contents());
    const uint64_t maxStride = packed->maxExpertStride;
    const uint64_t blockOffset = entry.blockOffset;
    const uint64_t stride = entry.expertStride;
    packedAhead.batch = readers->start(
        packedAhead.experts.size(),
        [this, base, maxStride, blockOffset, stride](size_t idx) {
          const uint32_t expert = packedAhead.experts[idx];
          preadAll(packedFd, base + uint64_t{idx} * maxStride, stride, blockOffset + uint64_t{expert} * stride);
        },
        kAheadReaders);
  } catch (const std::exception &error) {
    plan.block = kNoSlot;
    clearPlanDirect();
    if (failure.empty()) failure = std::string("reading packed experts ahead failed: ") + error.what();
    publish();
  }
}

void ExpertStore::Impl::countPackedAhead(size_t idx) {
  if (packedAhead.counted[idx]) return;
  packedAhead.counted[idx] = 1;
  const SsdReaders::Batch &batch = *packedAhead.batch;
  if (idx < batch.taken() && !batch.failed(idx)) {
    packedAhead.use->readBytes += packedAhead.expertStride;
    ++packedAhead.use->readAhead;
  }
}

void ExpertStore::Impl::startAhead() {
  if (packedFd >= 0) {
    startAheadPacked();
    return;
  }
  std::lock_guard lock(mutex);
  if (plan.block == kNoSlot) return;
  try {
    retireAhead();
    uint32_t place = 0;
    for (const uint32_t expert : plan.experts) {
      while (place < places.count && taken[place]) ++place;
      if (place == places.count) break;
      // Expert after expert, so that the experts a round finds read whole
      // are the likeliest; a piece starts on a page and so ends on one.
      addGroup(ahead.reads, plan.block, expert, 1, place++, places, kAheadPieceBytes);
    }
    const uint32_t block = std::exchange(plan.block, kNoSlot);
    if (ahead.reads.groups.empty()) return;
    ahead.block = block;
    ahead.use = plan.use;
    ahead.counted.assign(ahead.reads.groups.size(), 0);
    ahead.batch = readers->start(
        ahead.reads.pieces.size(),
        [this](size_t task) {
          const Piece &piece = ahead.reads.pieces[task];
          readPiece(ahead.reads.groups[piece.group], piece);
        },
        kAheadReaders);
  } catch (const std::exception &error) {
    plan.block = kNoSlot;
    if (failure.empty()) failure = std::string("reading experts ahead failed: ") + error.what();
    publish();
  }
}

// Counts group `group` of the read-ahead, its pieces [from, to), which
// ended or were never taken, once: the bytes its readers read, and its
// expert if they read all of it.
void ExpertStore::Impl::countAhead(size_t group, size_t from, size_t to) {
  if (ahead.counted[group]) return;
  ahead.counted[group] = 1;
  const SsdReaders::Batch &batch = *ahead.batch;
  bool whole = true;
  for (size_t p = from; p < to; ++p) {
    const Piece &piece = ahead.reads.pieces[p];
    if (p < batch.taken() && !batch.failed(p)) {
      ahead.use->readBytes += piece.to - piece.from;
    } else {
      whole = false;
    }
  }
  ahead.use->readAhead += whole;
}

// Ends the read-ahead once its readers ended the pieces they took; what it
// read that no round counted counts in its use.
void ExpertStore::Impl::retireAhead() {
  if (ahead.batch) {
    readers->stop(*ahead.batch);
    const std::vector<Piece> &pieces = ahead.reads.pieces;
    for (size_t piece = 0, end = 0; piece < pieces.size(); piece = end) {
      while (end < pieces.size() && pieces[end].group == pieces[piece].group) ++end;
      countAhead(pieces[piece].group, piece, end);
    }
    ahead.batch.reset();
  }
  ahead.reads.groups.clear();
  ahead.reads.pieces.clear();
  ahead.block = kNoSlot;
  if (packedAhead.batch) {
    readers->stop(*packedAhead.batch);
    for (size_t idx = 0; idx < packedAhead.experts.size(); ++idx) countPackedAhead(idx);
    packedAhead.batch.reset();
  }
  packedAhead.experts.clear();
  packedAhead.counted.clear();
  packedAhead.block = kNoSlot;
  retireDirectAhead();
}

void ExpertStore::Impl::retireDirectAhead() {
  if (packedDirect.batch) {
    readers->stop(*packedDirect.batch);
    for (size_t idx = 0; idx < packedDirect.entries.size(); ++idx) countPackedDirect(idx);
    packedDirect.batch.reset();
  }
  if (packedDirect.block != kNoSlot && packedDirect.sizeIndex < sizes.size()) {
    Size &sz = sizes[packedDirect.sizeIndex];
    for (const DirectEntry &e : packedDirect.entries) sz.recycling.free(e.slot);
  }
  packedDirect.entries.clear();
  packedDirect.counted.clear();
  packedDirect.block = kNoSlot;
  packedDirect.sizeIndex = kNoSlot;
  clearPlanDirect();
}

// Frees the slots of the experts a failed load had not repacked: those
// waiting and those its last round staged.
void ExpertStore::Impl::abandon() {
  if (pendingBlock == kNoSlot) return;
  Block &block = blocks[pendingBlock];
  Size &size = sizes[block.size];
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{pendingBlock} * shape.experts;
  for (const std::vector<std::pair<uint32_t, uint32_t>> *list : {&pending, &staged})
    for (const auto &[expert, slot] : *list) {
      waiting[expert] = 0;
      if (slot == kNoSlot || block.slot[expert] != slot) continue;
      block.slot[expert] = kNoSlot;
      table[expert] = MOE_SLOT_ABSENT;
      size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
      size.recycling.free(slot);
      --block.resident;
      --counters.resident;
    }
  pending.clear();
  staged.clear();
  pendingBlock = kNoSlot;
}

// Reads every expert of each size of one block into its slot, expert e into
// slot e, through the staging, as many a command as it places; its last
// repack's jobs are forgotten once it ran.
void ExpertStore::Impl::fill() {
  for (uint32_t index = 0; index < blocks.size(); ++index) {
    if (streams(index)) continue;
    Block &block = blocks[index];
    Size &size = sizes[block.size];
    std::array<uint64_t, 3> placeBytes;
    for (size_t z = 0; z < 3; ++z) placeBytes[z] = size.layout[z].placeBytes();
    const uint64_t count = std::min<uint64_t>(shape.experts, staging.sizeBytes() / Places(placeBytes, 1).bytes());
    if (!count) throw std::invalid_argument("the expert staging holds less than one expert");
    const Places batch(placeBytes, static_cast<uint32_t>(count));
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
    for (uint32_t expert = 0; expert < shape.experts; expert += batch.count) {
      const uint32_t experts = std::min(batch.count, shape.experts - expert);
      now.groups.clear();
      now.pieces.clear();
      const Group &group = addGroup(now, index, expert, experts, 0, batch, kLoadStepBytes);
      readers->run(now.pieces.size(), [&](size_t task) { readPiece(group, now.pieces[task]); });
      for (const std::function<void()> &check : checks) check();
      auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
      for (uint32_t k = 0; k < experts; ++k) {
        const uint32_t slot = expert + k;
        jobSlots[k] = slot;
        setSources(k, group, k);
        size.ownerBlock[slot] = index;
        size.ownerExpert[slot] = slot;
        block.slot[slot] = slot;
        table[slot] = slot;
      }
      auto *threadgroups = static_cast<uint32_t *>(grid.contents());
      threadgroups[0] = size.loadGroups;
      threadgroups[1] = experts;
      threadgroups[2] = 3;
      metal::CommandGraph graph;
      ops::MoE::addExpertLoad(graph, staging, size.chunks, jobs, sources, size.load, experts,
                              metal::IndirectGrid{grid, 0});
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    }
    block.resident = shape.experts;
    counters.resident += shape.experts;
  }
  forgetRepack();
}

uint32_t ExpertStore::Impl::shrinkingSize() const {
  std::vector<uint32_t> live;
  for (const Size &size : sizes) live.push_back(size.chunks.liveChunks());
  return shrinkingSize(live);
}

uint32_t ExpertStore::Impl::shrinkingSize(std::span<const uint32_t> live) const noexcept {
  uint32_t chosen = kNoSlot;
  for (uint32_t index = 0; index < sizes.size(); ++index) {
    const Size &size = sizes[index];
    if (live[index] <= size.chunkLayout.floorChunks) continue;
    if (chosen == kNoSlot || uint64_t{size.aboveFloor(live[index])} * sizes[chosen].slots >
                                 uint64_t{sizes[chosen].aboveFloor(live[chosen])} * size.slots)
      chosen = index;
  }
  return chosen;
}

uint32_t ExpertStore::Impl::growingSize(uint64_t maxLiveBytes) const noexcept {
  const uint64_t capLimit = maxLiveBytes ? (activeCapBytes ? std::min(activeCapBytes, maxLiveBytes) : maxLiveBytes)
                                         : activeCapBytes;
  uint32_t chosen = kNoSlot;
  for (uint32_t index = 0; index < sizes.size(); ++index) {
    const Size &size = sizes[index];
    const uint32_t live = size.chunks.liveChunks();
    if (live == size.chunks.chunks()) continue;
    if (capLimit && counters.liveBytes + size.buffers[live].sizeBytes() > capLimit) continue;
    if (chosen == kNoSlot ||
        uint64_t{size.aboveFloor()} * sizes[chosen].slots < uint64_t{sizes[chosen].aboveFloor()} * size.slots)
      chosen = index;
  }
  return chosen;
}

// The experts of the chunks that go that fit move below them, after the
// recycler evicted those its order recycles first until they fit
// (SlotRecycler::compact), in one compaction, so that each moves once; once
// the slot tables are checked, no address table names those chunks from the
// next command on, and their memory goes, the last first. The slots claimed
// by a load in flight could move under it, so no command is in flight, and
// every command before succeeded (ExpertStore.hpp): no load is unfinished.
// Logs a line with what moved and what the store holds after.
uint64_t ExpertStore::Impl::shrink(uint32_t index, uint32_t live, bool quiet) {
  // Only stop direct-to-arena read-ahead (which holds pre-claimed arena slots);
  // staged read-ahead writes into `staging` alone and safely survives a shrink.
  retireDirectAhead();
  const AwakeClock::time_point started = AwakeClock::now();
  Size &size = sizes[index];
  const uint32_t chunks = size.chunks.liveChunks();
  const uint32_t boundary = size.chunkLayout.first(live);
  uint32_t evicted = 0, moved = 0;
  size.recycling.compact(
      boundary,
      [&](uint32_t slot) {
        evict(size, slot);
        ++evicted;
      },
      [&](uint32_t from, uint32_t to) {
        move(size, from, to);
        ++moved;
      });
  requireBelow(index, boundary);
  forgetRepack();
  size.chunks.keep(live);
  uint64_t bytes = 0;
  for (uint32_t chunk = chunks; chunk-- > live;) {
    backend.releaseMemory(size.buffers[chunk]);
    bytes += size.buffers[chunk].sizeBytes();
  }
  counters.shrinks += chunks - live;
  countLive();
  const double took = millisecondsSince(started);
  publish();
  if (!quiet)
    logLine("Expert store gave back ", chunks - live == 1 ? "a chunk" : std::to_string(chunks - live) + " chunks",
            " of ", bytes >> 20, " MiB while memory is short, in ", std::fixed, std::setprecision(1), took,
            " ms: ", moved, " experts moved below ", chunks - live == 1 ? "it" : "them", " and ", evicted,
            " evicted; ", counters.chunks, " of ", counters.capChunks, " chunks hold ", counters.slots, " slots.");
  return bytes;
}

metal::AllocationResult ExpertStore::Impl::grow(uint32_t index, const metal::AllocationAdmission &admit) {
  Size &size = sizes[index];
  const uint32_t chunk = size.chunks.liveChunks();
  const metal::MetalBuffer &buffer = size.buffers[chunk];
  if (const metal::AllocationResult admitted = admit(buffer.sizeBytes(), [&] { backend.restoreMemory(buffer); });
      !admitted)
    return admitted;
  size.recycling.resize(size.chunkLayout.first(chunk + 1));
  size.chunks.keep(chunk + 1);
  return {};
}

void ExpertStore::Impl::move(Size &size, uint32_t from, uint32_t to) {
  // A slot's planes are one run in each of its chunk's nine regions (plane1's
  // region is meta's for a format without one, which has no run of its own).
  const std::vector<metal::MetalBuffer> &regions = *size.chunks.planes();
  const uint32_t fromChunk = size.chunkLayout.chunkOf(from), toChunk = size.chunkLayout.chunkOf(to);
  const uint64_t fromLocal = from - size.chunkLayout.first(fromChunk), toLocal = to - size.chunkLayout.first(toChunk);
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t plane = 0; plane < 3; ++plane) {
      const uint64_t bytes = size.layout[z].planes[plane];
      if (!bytes) continue;
      const uint64_t region = z * 3 + plane;
      std::memcpy(
          static_cast<uint8_t *>(regions[toChunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) + toLocal * bytes,
          static_cast<const uint8_t *>(regions[fromChunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) +
              fromLocal * bytes,
          bytes);
    }
  const uint32_t owner = std::exchange(size.ownerBlock[from], kNoSlot);
  const uint32_t expert = std::exchange(size.ownerExpert[from], kNoSlot);
  size.ownerBlock[to] = owner;
  size.ownerExpert[to] = expert;
  if (owner == kNoSlot) return;
  blocks[owner].slot[expert] = to;
  static_cast<uint32_t *>(tables.contents())[uint64_t{owner} * shape.experts + expert] = to;
}

void ExpertStore::Impl::requireBelow(uint32_t index, uint32_t boundary) const {
  const Size &size = sizes[index];
  const auto *table = static_cast<const uint32_t *>(tables.contents());
  for (uint32_t block = 0; block < blocks.size(); ++block) {
    if (blocks[block].size != index) continue;
    for (uint32_t expert = 0; expert < shape.experts; ++expert) {
      const uint32_t slot = blocks[block].slot[expert];
      if ((slot != kNoSlot && slot >= boundary) ||
          table[uint64_t{block} * shape.experts + expert] != (slot == kNoSlot ? MOE_SLOT_ABSENT : slot))
        throw std::logic_error("block " + std::to_string(block) + "'s expert " + std::to_string(expert) +
                               " is in slot " + std::to_string(slot) + " past the expert slots kept, " +
                               std::to_string(boundary) + ", or its slot table names another");
    }
  }
  for (uint32_t slot = boundary; slot < size.slots; ++slot)
    if (size.ownerBlock[slot] != kNoSlot)
      throw std::logic_error("expert slot " + std::to_string(slot) + " past the slots kept, " +
                             std::to_string(boundary) + ", holds an expert");
  if (size.recycling.size() != boundary)
    throw std::logic_error("an expert size's recycler holds " + std::to_string(size.recycling.size()) +
                           " slots, not the " + std::to_string(boundary) + " kept");
}

void ExpertStore::Impl::forgetRepack() {
  static_cast<uint32_t *>(grid.contents())[1] = 0;
  staged.clear();
  std::memset(loadTables.contents(), 0, loadTables.sizeBytes());
}

void ExpertStore::Impl::countLive() {
  counters.chunks = counters.arenaBytes = counters.slots = counters.liveBytes = 0;
  if (released) return;
  for (const Size &size : sizes) {
    const uint32_t live = size.chunks.liveChunks();
    counters.chunks += live;
    for (uint32_t chunk = 0; chunk < live; ++chunk) counters.arenaBytes += size.buffers[chunk].sizeBytes();
    counters.slots += size.chunkLayout.first(live);
  }
  counters.liveBytes = fixedBytes + counters.arenaBytes;
}

// Leaves a copy of the counters and the failure for stats(), with what the
// next shrink and growth take.
void ExpertStore::Impl::publish() {
  const bool resizes = !released && failure.empty();
  const uint32_t shrinking = resizes ? shrinkingSize() : kNoSlot, growing = resizes ? growingSize() : kNoSlot;
  counters.releaseUnitBytes =
      shrinking == kNoSlot ? 0 : sizes[shrinking].buffers[sizes[shrinking].chunks.liveChunks() - 1].sizeBytes();
  // Every chunk above the floors, in the order releaseAboveFloor() gives
  // them back: their sizes differ (the last of a size is the rest of it).
  counters.releaseUnits.clear();
  if (shrinking != kNoSlot) {
    std::vector<uint32_t> live;
    for (const Size &size : sizes) live.push_back(size.chunks.liveChunks());
    for (uint32_t index = shrinking; index != kNoSlot; index = shrinkingSize(live))
      counters.releaseUnits.push_back(sizes[index].buffers[--live[index]].sizeBytes());
  }
  counters.growUnitBytes =
      growing == kNoSlot ? 0 : sizes[growing].buffers[sizes[growing].chunks.liveChunks()].sizeBytes();
  const std::lock_guard lock(statsMutex);
  published = counters;
  published.failure = failure;
}

void ExpertStore::Impl::publishCounters() {
  const std::lock_guard lock(statsMutex);
  published.resident = counters.resident;
  published.uses[0] = counters.uses[0];
  published.uses[1] = counters.uses[1];
}

void ExpertStore::Impl::load(uint32_t index, LoadUse loadUse, uint32_t rows, bool predicted,
                             std::span<const PartTiles> parts, uint32_t round, uint32_t rounds,
                             const RoutedRows &routed) {
  std::lock_guard lock(mutex);
  // No job runs until the round's are staged; the last round's ran.
  static_cast<uint32_t *>(grid.contents())[1] = 0;
  staged.clear();
  if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  ExpertStoreStats::Use &use = counters.uses[static_cast<size_t>(loadUse)];
  try {
    if (round == 0) {
      // A load whose later rounds did not run (its command failed, which ends
      // the engine) left routed experts in slots the slot table names but no
      // repack wrote, which the grouping before this load took as resident.
      if (!pending.empty()) throw std::logic_error("an expert load follows one whose later rounds did not run");
      partTiles.clear();
      for (const PartTiles &part : parts) {
        const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
        const auto *descriptors = static_cast<const MoeTileDescriptor *>(part.descriptors.contents());
        const uint64_t bound = part.descriptors.sizeBytes() / sizeof(MoeTileDescriptor);
        if (!counted || !descriptors || counted->tiles > bound)
          throw std::runtime_error("a MoE block's tiles are out of bounds");
        partTiles.push_back({descriptors, counted->tiles});
      }
      route(index, partTiles, rows, use);
      ++use.loads;
    } else if (pendingBlock != index) {
      throw std::logic_error("an expert load's round follows another block's load");
    } else if (pending.empty()) {
      // An earlier round staged every expert, and the read-ahead of the next
      // block runs on.
      return;
    }
    // The read-ahead halts: its readers take no more pieces.
    if (ahead.batch) readers->halt(*ahead.batch);
    if (!pending.empty()) {
      stage(index, roundPlaces(rows), use);
    } else {
      std::ranges::fill(taken, uint8_t{0});
    }
    // Once the round is staged, what comes next is read ahead while the GPU
    // repacks it: the load's experts still waiting, else the next block's
    // likely experts.
    ahead.block = kNoSlot;
    if (!pending.empty()) {
      if (round + 1 == rounds) throw std::logic_error("an expert load routes more experts than its rounds stage");
      std::vector<uint32_t> waitingExperts;
      for (const auto &entry : pending) waitingExperts.push_back(entry.first);
      planAhead(index, waitingExperts, use);
      return;
    }
    // A long chunk's next block is read ahead by the host step after its
    // last repack (readBlockAhead).
    if (predicted) {
      std::vector<uint32_t> experts;
      experts.reserve(kAheadMaxPredicted);
      for (const uint32_t expert : predictedExperts(rows, routed)) {
        if (blocks[index + 1].slot[expert] == kNoSlot) {
          experts.push_back(expert);
          if (experts.size() == kAheadMaxPredicted) break;
        }
      }
      planAhead(index + 1, experts, use);
    }
  } catch (const std::exception &error) {
    abandon();
    failure = error.what();
    publish();
    throw;
  }
  publish();
}

void ExpertStore::Impl::loadPacked(uint32_t index, LoadUse loadUse, uint32_t rows, bool predicted,
                                   std::span<const PartTiles> parts, const RoutedRows &routed) {
  std::lock_guard lock(mutex);
  if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  ExpertStoreStats::Use &use = counters.uses[static_cast<size_t>(loadUse)];
  try {
    if (!pending.empty()) throw std::logic_error("an expert load follows one whose later rounds did not run");
    clearPlanDirect();
    if (packedAhead.batch) readers->halt(*packedAhead.batch);
    if (packedDirect.batch) readers->halt(*packedDirect.batch);

    // If a direct-to-arena read-ahead is active for another block, retire it now.
    if (packedDirect.block != kNoSlot && packedDirect.block != index) {
      if (packedDirect.batch) {
        readers->stop(*packedDirect.batch);
        for (size_t idx = 0; idx < packedDirect.entries.size(); ++idx) countPackedDirect(idx);
        packedDirect.batch.reset();
      }
      if (packedDirect.sizeIndex < sizes.size()) {
        Size &oldSz = sizes[packedDirect.sizeIndex];
        for (const DirectEntry &e : packedDirect.entries) oldSz.recycling.free(e.slot);
      }
      packedDirect.entries.clear();
      packedDirect.counted.clear();
      packedDirect.block = kNoSlot;
      packedDirect.sizeIndex = kNoSlot;
    }

    partTiles.clear();
    for (const PartTiles &part : parts) {
      const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
      const auto *descriptors = static_cast<const MoeTileDescriptor *>(part.descriptors.contents());
      const uint64_t bound = part.descriptors.sizeBytes() / sizeof(MoeTileDescriptor);
      if (!counted || !descriptors || counted->tiles > bound)
        throw std::runtime_error("a MoE block's tiles are out of bounds");
      partTiles.push_back({descriptors, counted->tiles});
    }

    Block &block = blocks[index];
    Size &size = sizes[block.size];
    const PackedBlockEntry &entry = packed->blocks[index];
    const bool chunk = longChunk(rows);

    // Detach matching direct-to-arena read-ahead state for this block.
    std::shared_ptr<SsdReaders::Batch> directBatch;
    std::vector<DirectEntry> directEntries;
    ExpertStoreStats::Use *directUse = nullptr;
    uint64_t directStride = 0;
    const bool hasDirect = packedDirect.block == index;
    if (hasDirect) {
      directBatch = std::move(packedDirect.batch);
      directEntries = std::move(packedDirect.entries);
      directUse = packedDirect.use;
      directStride = packedDirect.expertStride;
      packedDirect.counted.clear();
      packedDirect.block = kNoSlot;
      packedDirect.sizeIndex = kNoSlot;
      scratchDirectAdopted.assign(directEntries.size(), 0);
      scratchDirectIdxOf.assign(shape.experts, kNoSlot);
      for (size_t i = 0; i < directEntries.size(); ++i)
        scratchDirectIdxOf[directEntries[i].expert] = static_cast<uint32_t>(i);
    }

    // Route block `index`: touch resident slots and pin direct-ahead slots first,
    // then adopt direct-ahead slots or claim fresh slots for remaining misses.
    ++serial;
    pendingBlock = index;
    for (const DirectEntry &de : directEntries) size.recycling.touch(de.slot, serial, /*chunk=*/true);

    uint32_t *loadTable = static_cast<uint32_t *>(loadTables.contents()) + uint64_t{index} * shape.experts;
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
    for (std::span<const MoeTileDescriptor> tiles : partTiles)
      for (const MoeTileDescriptor &tile : tiles) {
        const uint32_t expert = tile.expert;
        if (expert >= shape.experts || routedIn[expert] == serial) continue;
        routedIn[expert] = serial;
        ++use.routed;
        if (const uint32_t slot = block.slot[expert]; slot != kNoSlot) {
          size.recycling.touch(slot, serial, chunk);
          loadTable[expert] = slot;
          continue;
        }
        pending.push_back({expert, kNoSlot});
      }
    ++use.loads;

    // Fast path: 0 misses and no active read-ahead state for this block.
    if (!pending.empty() || hasDirect || packedAhead.batch) {
      if (pending.size() > 1) std::ranges::sort(pending);

      scratchDirectInFlight.clear();
      for (auto &[expert, slot] : pending) {
        const uint32_t dIdx = hasDirect ? scratchDirectIdxOf[expert] : kNoSlot;
        if (dIdx != kNoSlot) {
          scratchDirectAdopted[dIdx] = 1;
          slot = directEntries[dIdx].slot;
          size.ownerBlock[slot] = index;
          size.ownerExpert[slot] = expert;
          block.slot[expert] = slot;
          table[expert] = loadTable[expert] = slot;
          ++block.resident;
          ++counters.resident;
          const bool taken = directBatch && dIdx < directBatch->taken();
          const bool ended = !taken || directBatch->ended(dIdx);
          if (taken && ended && !directBatch->failed(dIdx)) {
            if (directUse) {
              directUse->readBytes += directStride;
              ++directUse->readAhead;
            }
            ++use.prefetched;
            waiting[expert] = 0; // Already resident directly in arena slot!
          } else if (taken && !ended) {
            waiting[expert] = 0;
            scratchDirectInFlight.push_back({expert, slot, dIdx});
          } else {
            waiting[expert] = 1; // Slot already claimed; read as demand miss below.
          }
          continue;
        }
        slot = size.recycling.claim(uint64_t{index} << 32 | expert, serial, chunk);
        evict(size, slot);
        size.ownerBlock[slot] = index;
        size.ownerExpert[slot] = expert;
        block.slot[expert] = slot;
        table[expert] = loadTable[expert] = slot;
        waiting[expert] = 1;
        ++block.resident;
        ++counters.resident;
      }
      use.read += pending.size();

      // Inspect staged decode read-ahead (packedAhead).
      const uint8_t *stageBase = static_cast<const uint8_t *>(staging.contents());
      const uint64_t maxStride = packed->maxExpertStride;
      scratchReadyHits.clear();
      scratchInFlightHits.clear();

      const SsdReaders::Batch *batch = packedAhead.batch.get();
      if (batch) {
        for (size_t idx = 0; idx < packedAhead.experts.size(); ++idx) {
          const uint32_t expert = packedAhead.experts[idx];
          const bool taken = idx < batch->taken();
          const bool ended = !taken || batch->ended(idx);
          const bool routedHere = packedAhead.block == index && waiting[expert];
          if (!routedHere) {
            if (ended) countPackedAhead(idx);
            continue;
          }
          const uint32_t slot = block.slot[expert];
          if (taken && ended && !batch->failed(idx)) {
            countPackedAhead(idx);
            ++use.prefetched;
            waiting[expert] = 0;
            scratchReadyHits.push_back({slot, idx});
          } else if (taken && !ended) {
            waiting[expert] = 0;
            scratchInFlightHits.push_back({expert, slot, idx});
          }
        }
      }

      scratchDemandMisses.clear();
      for (const auto &item : pending)
        if (waiting[item.first]) scratchDemandMisses.push_back(item);

      if (scratchDemandMisses.size() == 1) {
        // Direct single-miss read on the HostStepRunner thread avoids
        // SsdReaders threadpool wakeup/join overhead.
        const auto [expert, slot] = scratchDemandMisses[0];
        preadvSlot(size, slot, entry.blockOffset + uint64_t{expert} * entry.expertStride, entry.payloadBytes,
                   entry.expertStride);
        use.readBytes += entry.expertStride;
      } else if (!scratchDemandMisses.empty()) {
        readers->run(scratchDemandMisses.size(), [&](size_t task) {
          const auto [expert, slot] = scratchDemandMisses[task];
          preadvSlot(size, slot, entry.blockOffset + uint64_t{expert} * entry.expertStride, entry.payloadBytes,
                     entry.expertStride);
        });
        use.readBytes += uint64_t{scratchDemandMisses.size()} * entry.expertStride;
      }

      for (const ReadyHit &hit : scratchReadyHits)
        scatterPackedToSlot(size, hit.slot, stageBase + uint64_t{hit.idx} * maxStride);

      scratchRetries.clear();
      if (!scratchInFlightHits.empty()) {
        for (const InFlightHit &hit : scratchInFlightHits) {
          while (!batch->ended(hit.idx)) std::this_thread::yield();
          countPackedAhead(hit.idx);
          if (!batch->failed(hit.idx)) {
            scatterPackedToSlot(size, hit.slot, stageBase + uint64_t{hit.idx} * maxStride);
            ++use.prefetched;
          } else {
            scratchRetries.push_back({hit.expert, hit.slot});
          }
        }
      }
      if (!scratchDirectInFlight.empty()) {
        for (const DirectInFlight &hit : scratchDirectInFlight) {
          while (!directBatch->ended(hit.idx)) std::this_thread::yield();
          if (!directBatch->failed(hit.idx)) {
            if (directUse) {
              directUse->readBytes += directStride;
              ++directUse->readAhead;
            }
            ++use.prefetched;
          } else {
            scratchRetries.push_back({hit.expert, hit.slot});
          }
        }
      }
      if (!scratchRetries.empty()) {
        readers->run(scratchRetries.size(), [&](size_t task) {
          const auto [expert, slot] = scratchRetries[task];
          preadvSlot(size, slot, entry.blockOffset + uint64_t{expert} * entry.expertStride, entry.payloadBytes,
                     entry.expertStride);
        });
        use.readBytes += uint64_t{scratchRetries.size()} * entry.expertStride;
      }

      // Free any un-adopted direct-ahead slots (not routed in this block).
      if (!directEntries.empty()) {
        for (size_t i = 0; i < directEntries.size(); ++i) {
          if (scratchDirectAdopted[i]) continue;
          if (directBatch && i < directBatch->taken()) {
            while (!directBatch->ended(i)) std::this_thread::yield();
            if (!directBatch->failed(i) && directUse) {
              directUse->readBytes += directStride;
              ++directUse->readAhead;
            }
          }
          size.recycling.free(directEntries[i].slot);
        }
        if (directBatch) readers->stop(*directBatch);
      }

      for (const auto &[expert, slot] : pending) waiting[expert] = 0;
      pending.clear();
    }
    pendingBlock = kNoSlot;
    packedAhead.block = kNoSlot;

    if (predicted) {
      std::vector<uint32_t> experts;
      experts.reserve(kAheadMaxPredicted);
      for (const uint32_t expert : predictedExperts(rows, routed)) {
        if (blocks[index + 1].slot[expert] == kNoSlot) {
          experts.push_back(expert);
          if (experts.size() == kAheadMaxPredicted) break;
        }
      }
      planAhead(index + 1, experts, use);
    } else if (chunk && index + 1 < blocks.size() && streams(index + 1)) {
      // Long prefill chunk: pre-claim up to kPackedPrefillDirectCap slots for
      // block `index + 1` and stream directly into the arena (zero staging, zero copy)
      // while the GPU executes this block's MoE and the next block's mixer.
      const uint32_t nextBlock = index + 1;
      const uint32_t nextSizeIndex = blocks[nextBlock].size;
      Size &nextSize = sizes[nextSizeIndex];
      const uint32_t liveSlots = nextSize.recycling.size();
      const uint32_t headroom = liveSlots > 2 * shape.experts ? liveSlots - 2 * shape.experts : 0;
      const uint32_t cap = std::min<uint32_t>(kPackedPrefillDirectCap, headroom);
      if (cap > 0) {
        // Pin nextBlock's currently resident slots with `serial` so we never
        // evict any expert of block `index` or block `index + 1`.
        for (uint32_t e = 0; e < shape.experts; ++e)
          if (const uint32_t s = blocks[nextBlock].slot[e]; s != kNoSlot)
            nextSize.recycling.touch(s, serial, /*chunk=*/true);
        planDirect.entries.clear();
        planDirect.entries.reserve(cap);
        for (const uint32_t e : everyExpert) {
          if (blocks[nextBlock].slot[e] != kNoSlot) continue;
          const uint32_t slot = nextSize.recycling.claim(uint64_t{nextBlock} << 32 | e, serial, /*chunk=*/true);
          evict(nextSize, slot);
          planDirect.entries.push_back({e, slot});
          if (planDirect.entries.size() == cap) break;
        }
        if (!planDirect.entries.empty()) {
          planDirect.block = nextBlock;
          planDirect.sizeIndex = nextSizeIndex;
          planDirect.use = &use;
        }
      } else {
        std::vector<uint32_t> experts;
        experts.reserve(packed->aheadPlaces);
        for (const uint32_t expert : everyExpert) {
          if (blocks[nextBlock].slot[expert] == kNoSlot) {
            experts.push_back(expert);
            if (experts.size() == packed->aheadPlaces) break;
          }
        }
        planAhead(nextBlock, experts, use);
      }
    }
  } catch (const std::exception &error) {
    abandon();
    clearPlanDirect();
    failure = error.what();
    publish();
    throw;
  }
  publishCounters();
}

void ExpertStore::Impl::readBlockAhead(uint32_t index, LoadUse use) {
  std::lock_guard lock(mutex);
  if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  // The GPU repacked the load's last round: no place is taken.
  std::ranges::fill(taken, uint8_t{0});
  std::vector<uint32_t> experts;
  for (const uint32_t expert : everyExpert)
    if (blocks[index].slot[expert] == kNoSlot) experts.push_back(expert);
  planAhead(index, experts, counters.uses[static_cast<size_t>(use)]);
}

ExpertStore::ExpertStore(metal::MetalBackend &backend, StreamedBlocks streamed, ops::MoeShape shape,
                         ExpertStoreOptions options)
    : impl_(std::make_shared<Impl>(backend, shape, geometryOf(streamed, shape), std::move(options.readers),
                                   options.cycleRows, options.prefillGroupChunks)) {
  Impl &impl = *impl_;
  const Geometry &geometry = impl.geometry;
  if (!options.memoryBytes || !impl.readers) throw std::invalid_argument("invalid expert store");
  impl.files = std::move(streamed.sources);
  impl.checks = std::move(streamed.checks);
  impl.packed = packedCacheSpec(streamed, geometry, shape);
  for (uint32_t block = 0; block < streamed.blocks.size(); ++block)
    impl.blocks.push_back(
        {.experts = std::move(streamed.blocks[block]), .slot = std::vector<uint32_t>(shape.experts, kNoSlot)});
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  const uint64_t minimum = minimumBytesOf(geometry, blocks, shape, impl.cycleRows, impl.packed);
  if (options.memoryBytes < minimum)
    throw std::invalid_argument("expert memory of " + std::to_string(options.memoryBytes >> 20) +
                                " MiB holds fewer slots than the smallest store (" + std::to_string(minimum >> 20) +
                                " MiB): a block's experts of each size and every expert of a size of one block, "
                                "beside the staging and tables");
  if (options.floorBytes && (options.floorBytes < minimum || options.floorBytes > options.memoryBytes))
    throw std::invalid_argument("an expert floor of " + std::to_string(options.floorBytes >> 20) +
                                " MiB lies outside the smallest store and the store's " +
                                std::to_string(options.memoryBytes >> 20) + " MiB");
  const uint64_t fixed = fixedBytesOf(geometry, blocks, shape, impl.cycleRows, impl.packed);
  const uint64_t largest = options.bufferBytes && options.bufferBytes < backend.capabilities().maxBufferLengthBytes
                               ? options.bufferBytes
                               : backend.capabilities().maxBufferLengthBytes;
  for (uint32_t layout = 0; layout < geometry.layouts.size(); ++layout)
    impl.sizes.push_back(
        {.layout = geometry.layouts[layout], .blocks = geometry.blocks[layout], .streams = geometry.streams(layout)});
  for (uint32_t block = 0; block < blocks; ++block) impl.blocks[block].size = geometry.layoutOf[block];
  // Every streamed size holds the same share of its experts, but at least a
  // block's (a prefill chunk may route them all) and at most all of them; a
  // size of one block all of its: the largest share the chunks hold at the
  // cap, and as its floor the largest share the floor's bytes hold (or the
  // floor share of its slots). The minimum above holds a block's experts of
  // each size.
  const auto slotsAt = [&](uint32_t size, double share) {
    const uint64_t all = uint64_t{impl.sizes[size].blocks} * shape.experts;
    if (!impl.sizes[size].streams) return all;
    return std::clamp<uint64_t>(static_cast<uint64_t>(share * double(all)), shape.experts, all);
  };
  const auto bytesAt = [&](double share) {
    uint64_t bytes = 0;
    for (uint32_t size = 0; size < impl.sizes.size(); ++size)
      bytes += arenaBytes(impl.sizes[size].layout, slotsAt(size, share));
    return bytes;
  };
  // The largest share whose slots the memory beside the fixed bytes holds.
  const auto shareOf = [&](uint64_t memoryBytes) {
    const uint64_t budget = memoryBytes > fixed ? memoryBytes - fixed : 0;
    double low = 0.0, high = 1.0;
    if (bytesAt(high) <= budget) low = high;
    for (int step = 0; step < 64 && low < high; ++step) {
      const double middle = (low + high) / 2;
      (bytesAt(middle) <= budget ? low : high) = middle;
    }
    return low;
  };
  const double capShare = shareOf(options.memoryBytes);
  const double floorShare = options.floorBytes ? shareOf(options.floorBytes) : 0.0;
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    Impl::Size &size = impl.sizes[index];
    size.slots = static_cast<uint32_t>(slotsAt(index, capShare));
    const uint32_t floorSlots = options.floorBytes ? static_cast<uint32_t>(slotsAt(index, floorShare)) : 0;
    for (size_t z = 0; z < 3; ++z) {
      const ProjectionLayout &projection = size.layout[z];
      size.load.projections[z] = {projection.format,
                                  static_cast<uint32_t>(projection.rows),
                                  static_cast<uint32_t>(projection.columns),
                                  static_cast<uint32_t>(projection.rowBytes),
                                  {static_cast<uint32_t>(projection.stored[0]),
                                   static_cast<uint32_t>(projection.stored[1]),
                                   static_cast<uint32_t>(projection.stored[2])},
                                  0,
                                  {projection.planes[0], projection.planes[1], projection.planes[2]}};
      size.load.source_planes = geometry.sourcePlanes;
      size.routed[z] =
          ops::QuantizedSegment::planes(projection.format, static_cast<uint32_t>(size.slots * projection.rows),
                                        static_cast<uint32_t>(projection.columns), {}, {}, {});
    }
    size.loadGroups = ops::MoE::expertLoadGroups(size.load);
    // Each chunk's regions over its own slots, in the expert kernels' order
    // (ops::ExpertChunks): plane1's is meta's for a format without one. The
    // floor's chunks take their memory now, the elastic chunks as
    // growTowardCap takes them.
    const ExpertSlotPlanes slotPlanes{size.layout[0].planes, size.layout[1].planes, size.layout[2].planes};
    if (size.streams)
      impl.counters.slotBytes.push_back(detail::expertSlotGroup(slotPlanes).bytes /
                                        detail::expertSlotGroup(slotPlanes).slots);
    const uint64_t chunkBytes =
        options.deferredCapBytes ? std::min(options.elasticChunkBytes, uint64_t{32ULL << 20}) : options.elasticChunkBytes;
    size.chunkLayout = size.streams ? streamedExpertChunkLayout(slotPlanes, size.slots, floorSlots, shape.experts,
                                                                largest, chunkBytes, options.floorShare)
                                    : wholeExpertChunkLayout(slotPlanes, size.slots, largest);
    const ExpertChunkLayout &chunks = size.chunkLayout;
    std::vector<metal::MetalBuffer> planes;
    for (uint32_t chunk = 0; chunk < chunks.chunks; ++chunk) {
      const uint64_t held = chunks.held(chunk);
      std::array<std::array<uint64_t, 3>, 3> regions{};
      uint64_t bytes = 0;
      for (size_t z = 0; z < 3; ++z)
        for (size_t plane = 0; plane < 3; ++plane) {
          regions[z][plane] = bytes;
          bytes += alignWeightOffset(held * size.layout[z].planes[plane]);
        }
      const std::string label = "experts/arena-" + std::to_string(index) + "-" + std::to_string(chunk);
      const metal::MetalBuffer &buffer = size.buffers.emplace_back(
          chunk < chunks.floorChunks ? backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label)
                                     : backend.reserveBuffer(bytes, metal::BufferStorage::Shared, label));
      for (size_t z = 0; z < 3; ++z) {
        const std::array<uint64_t, 3> &regionBytes = size.layout[z].planes;
        const metal::MetalBuffer meta = backend.view(buffer, regions[z][2], held * regionBytes[2]);
        planes.push_back(backend.view(buffer, regions[z][0], held * regionBytes[0]));
        planes.push_back(regionBytes[1] ? backend.view(buffer, regions[z][1], held * regionBytes[1]) : meta);
        planes.push_back(meta);
      }
      impl.counters.capBytes += bytes;
      if (chunk < chunks.floorChunks) impl.counters.floorBytes += bytes;
    }
    size.chunks = ops::ExpertChunks::of(std::move(planes), chunks.floorSlots, chunks.chunkSlots, size.slots,
                                        size.routed[0], size.routed[1], size.routed[2]);
    size.chunks.keep(chunks.floorChunks);
    size.recycling = SlotRecycler(chunks.first(chunks.floorChunks));
    size.ownerBlock.assign(size.slots, kNoSlot);
    size.ownerExpert.assign(size.slots, kNoSlot);
  }
  impl.places = stagingOf(geometry, shape, impl.cycleRows);
  impl.taken.assign(impl.places.count, 0);
  const uint64_t stageBytes = stagingBytesOf(geometry, shape, impl.cycleRows, impl.packed);
  impl.staging = backend.allocateBuffer(stageBytes, metal::BufferStorage::Shared, "experts/staging");
  const uint64_t tableBytes = uint64_t{shape.experts} * impl.blocks.size() * sizeof(uint32_t);
  impl.tables = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared, "experts/slot-tables");
  std::fill_n(static_cast<uint32_t *>(impl.tables.contents()), tableBytes / sizeof(uint32_t), MOE_SLOT_ABSENT);
  impl.loadTables = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared, "experts/load-slot-tables");
  std::memset(impl.loadTables.contents(), 0, tableBytes);
  const auto predictionBuffer = [&](uint64_t perRow, const char *label) {
    return backend.allocateBuffer(uint64_t{impl.cycleRows} * perRow * sizeof(float),
                                  metal::BufferStorage::Shared, label);
  };
  impl.predictionScores = predictionBuffer(shape.routerWidth(), "experts/prediction-scores");
  impl.predictionRoutes = predictionBuffer(shape.routesPerToken(), "experts/prediction-routes");
  impl.predictionWeights = predictionBuffer(shape.routesPerToken(), "experts/prediction-weights");
  impl.predictionSum.assign(shape.experts, -1);
  impl.everyExpert.resize(shape.experts);
  for (uint32_t expert = 0; expert < shape.experts; ++expert) impl.everyExpert[expert] = expert;
  impl.jobs = backend.allocateBuffer(uint64_t{shape.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
                                     "experts/jobs");
  impl.sources = backend.allocateBuffer(uint64_t{shape.experts} * 3 * geometry.sourcePlanes * sizeof(uint64_t),
                                        metal::BufferStorage::Shared,
                                        "experts/sources");
  impl.grid = backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "experts/grid");
  std::memset(impl.grid.contents(), 0, 4 * sizeof(uint32_t));
  impl.routedIn.assign(shape.experts, 0);
  impl.waiting.assign(shape.experts, 0);
  impl.scratchReadyHits.reserve(shape.experts);
  impl.scratchInFlightHits.reserve(shape.experts);
  impl.scratchDirectInFlight.reserve(shape.experts);
  impl.scratchDemandMisses.reserve(shape.experts);
  impl.scratchRetries.reserve(shape.experts);
  impl.scratchDirectAdopted.reserve(shape.experts);
  impl.scratchDirectIdxOf.reserve(shape.experts);
  impl.fixedBytes = fixed;
  impl.counters.capBytes += fixed;
  impl.counters.floorBytes += fixed;
  const uint64_t elasticBytes =
      impl.counters.capBytes > impl.counters.floorBytes ? impl.counters.capBytes - impl.counters.floorBytes : 0;
  impl.deferredCapBytes = std::min(options.deferredCapBytes, elasticBytes);
  impl.activeCapBytes = impl.counters.capBytes - impl.deferredCapBytes;
  impl.counters.stagingBytes = impl.staging.sizeBytes();
  for (const Impl::Size &size : impl.sizes) {
    impl.counters.capChunks += size.chunkLayout.chunks;
    impl.counters.experts += uint64_t{size.blocks} * shape.experts;
  }
  if (impl.packed) {
    impl.packedFd = tryOpenPackedCache(*impl.packed, shape);
    if (impl.packedFd < 0) {
      impl.buildPackedCache(*impl.packed);
      impl.packedFd = tryOpenPackedCache(*impl.packed, shape);
      if (impl.packedFd < 0)
        throw std::runtime_error("unable to open newly built packed expert cache: " + impl.packed->path.string());
    }
    logLine("Expert store using pre-repacked cache (", impl.packed->totalFileBytes >> 20, " MiB, staging ",
            impl.staging.sizeBytes() >> 20, " MiB, ahead ", impl.packed->aheadPlaces, "): ",
            impl.packed->path.string());
  }
  impl.countLive();
  impl.fill();
  impl.publish();
}

ExpertStore::~ExpertStore() = default;

uint32_t ExpertStore::cycleRows() noexcept { return kCycleRows; }
uint32_t ExpertStore::storeCycleRows() const noexcept { return impl_->cycleRows; }
uint32_t ExpertStore::prefillGroupChunks() const noexcept { return impl_->prefillGroupChunks; }
uint64_t ExpertStore::deferredCapBytes() const noexcept { return impl_->deferredCapBytes; }

uint64_t ExpertStore::borrowBudget(uint64_t bytes, std::string_view source) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!bytes || !impl.deferredCapBytes || impl.released || !impl.failure.empty() || impl.backend.commandInFlight())
    return 0;
  const uint64_t nextCap = std::min(impl.counters.capBytes, impl.activeCapBytes + bytes);
  if (nextCap <= impl.activeCapBytes) return 0;
  impl.activeCapBytes = nextCap;
  // Strictly zero-sum: never grow by more bytes than the lender just released.
  const uint64_t maxLiveBytes = std::min(impl.activeCapBytes, impl.counters.liveBytes + bytes);
  const metal::AllocationAdmission directAdmit = [](uint64_t, const std::function<void()> &allocate) {
    allocate();
    return metal::AllocationResult{};
  };
  uint64_t grownBytes = 0;
  uint32_t grownChunks = 0;
  for (uint32_t index = impl.growingSize(maxLiveBytes); index != kNoSlot; index = impl.growingSize(maxLiveBytes)) {
    const uint64_t chunkBytes = impl.sizes[index].buffers[impl.sizes[index].chunks.liveChunks()].sizeBytes();
    if (!impl.grow(index, directAdmit)) break;
    ++impl.counters.regrows;
    ++grownChunks;
    grownBytes += chunkBytes;
    impl.countLive();
  }
  impl.borrowedBytes += grownBytes;
  impl.publish();
  if (grownChunks) {
    logLine("Expert store borrowed ", grownBytes >> 20, " MiB (", grownChunks,
            grownChunks == 1 ? " chunk" : " chunks", ") from ", source, "; ",
            impl.counters.chunks, " of ", impl.counters.capChunks, " chunks hold ", impl.counters.slots, " slots.");
  }
  return grownBytes;
}

void ExpertStore::returnBudget(uint64_t bytes) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!bytes || !impl.deferredCapBytes) return;
  const uint64_t baseCap = impl.counters.capBytes - impl.deferredCapBytes;
  impl.activeCapBytes = impl.activeCapBytes > baseCap + bytes ? impl.activeCapBytes - bytes : baseCap;
  const uint64_t toReturn = std::min(impl.borrowedBytes, bytes);
  impl.borrowedBytes -= toReturn;
  if (impl.released || !impl.failure.empty() || impl.backend.commandInFlight()) {
    impl.publish();
    return;
  }
  // Compute target live chunk counts across all sizes first so each size runs
  // at most ONE compaction pass instead of shrinking one chunk at a time.
  std::vector<uint32_t> targetLive;
  targetLive.reserve(impl.sizes.size());
  for (const Impl::Size &size : impl.sizes) targetLive.push_back(size.chunks.liveChunks());
  uint64_t plannedReturn = 0;
  uint64_t projectedLive = impl.counters.liveBytes;
  while (plannedReturn < toReturn || projectedLive > impl.activeCapBytes) {
    const uint32_t index = impl.shrinkingSize(targetLive);
    if (index == kNoSlot) break;
    const uint32_t nextLive = --targetLive[index];
    const uint64_t chunkBytes = impl.sizes[index].buffers[nextLive].sizeBytes();
    plannedReturn += chunkBytes;
    projectedLive = projectedLive > chunkBytes ? projectedLive - chunkBytes : 0;
  }
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    if (targetLive[index] < impl.sizes[index].chunks.liveChunks())
      impl.shrink(index, targetLive[index], /*quiet=*/true);
  }
  impl.publish();
}

void ExpertStore::bind(uint32_t block, ops::BlockMoeWeights &weights) {
  Impl &impl = *impl_;
  Impl::Block &streamed = impl.blocks.at(block);
  streamed.router = weights.router;
  streamed.scalarGate = weights.sharedScalarGate;
  streamed.selectionBias = weights.selectionBias;
  const Impl::Size &size = impl.sizes[streamed.size];
  // The routed segments give the slots' format and size; their planes are
  // the chunks'.
  weights.gate.routed = size.routed[0];
  weights.up.routed = size.routed[1];
  weights.down.routed = size.routed[2];
  weights.chunks = size.chunks;
  weights.slotTable = impl.backend.view(impl.tables, uint64_t{block} * impl.shape.experts * sizeof(uint32_t),
                                        uint64_t{impl.shape.experts} * sizeof(uint32_t));
  weights.loadSlotTable = impl.backend.view(impl.loadTables,
                                            uint64_t{block} * impl.shape.experts * sizeof(uint32_t),
                                            uint64_t{impl.shape.experts} * sizeof(uint32_t));
  weights.slots = size.slots;
  // The experts of a size of one block stay in their slots: nothing loads
  // them.
  weights.stream = impl.streams(block) ? this : nullptr;
  weights.streamBlock = block;
}

void ExpertStore::addLoad(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts, uint32_t block,
                          const std::function<void()> &beside) const {
  const Impl &impl = *impl_;
  const Impl::Size &size = impl.sizes[impl.blocks.at(block).size];
  const ops::MoeShape shape = impl.shape;
  if (parts.empty()) throw std::invalid_argument("an expert load serves no step");
  if (!impl.streams(block)) throw std::invalid_argument("a block of a size of one block does not load");
  // A load serves a decode step when its steps route lanes' verify rows.
  LoadUse use = LoadUse::Prefill;
  uint32_t rows = 0;
  std::vector<Impl::PartTiles> tiles;
  tiles.reserve(parts.size());
  for (const ops::MoeLoadPart &part : parts) {
    if (part.buffers->lanes) use = LoadUse::Decode;
    rows += part.plan->rows();
    tiles.push_back({part.buffers->scratch.tileDescriptors, part.buffers->scratch.tileCount});
  }
  const uint64_t routable = impl.routable(rows);
  const uint64_t perRound = impl.roundPlaces(rows);
  const uint32_t rounds = static_cast<uint32_t>((routable + perRound - 1) / perRound);
  // A cycle's load predicts the next block's routes, when its experts
  // stream: that block's routing of this block's input, over the rows the
  // step routes.
  const bool cycle = impl.cycleLoad(rows);
  const bool predicted =
      impl.packedFd < 0 && cycle && block + 1 < impl.blocks.size() && impl.streams(block + 1);
  Impl::RoutedRows routed;
  if (predicted) {
    // Only prompts of more than a chunk's rows, which a cycle's load never
    // holds, take more than one step.
    if (parts.size() != 1) throw std::invalid_argument("an expert load that predicts serves one step");
    const ops::MoeBuffers &step = *parts.front().buffers;
    routed = {step.lanes, step.laneRows};
    const Impl::Block &next = impl.blocks[block + 1];
    ops::MoE::addRoutes(graph, step.input, next.router, next.scalarGate, next.selectionBias, impl.predictionScores,
                        impl.predictionRoutes, impl.predictionWeights, rows, shape,
                        parts.front().plan->configuration().ggufRouterTile);
  }
  // A cycle's loads keep the GPU awake: a decode step's come about every
  // millisecond and most end within one, about as long as an idle GPU takes
  // to come back to full speed; a longer prefill chunk's read for tens of ms.
  const metal::HostStepGpu gpu = cycle ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle;
  const auto timed = [impl = impl_, use](const metal::HostStepTiming &timing) {
    Impl::StepTimes &times = impl->stepTimes[static_cast<size_t>(use)];
    const auto nanoseconds = [](double seconds) { return uint64_t(seconds * 1e9); };
    times.pickup.add(nanoseconds(timing.pickupSeconds));
    times.work.add(nanoseconds(timing.workSeconds));
    times.resume.add(nanoseconds(timing.resumeSeconds));
  };
  // Each step's read-ahead starts once the GPU went on (startAhead).
  const auto startAhead = [impl = impl_] { impl->startAhead(); };
  // The first round's step runs beside the passes over the experts resident
  // before it, whose slots route() leaves as they are (it touches every routed
  // resident slot before it claims any): they read the grouping's copy of the
  // slot table, no line of what a load's step writes.
  if (impl.packedFd >= 0) {
    graph.host(
        [impl = impl_, block, use, rows, predicted, tiles, routed] {
          impl->loadPacked(block, use, rows, predicted, tiles, routed);
        },
        timed, gpu, startAhead, beside,
        {impl.tables, impl.loadTables, impl.staging});
    return;
  }
  for (uint32_t round = 0; round < rounds; ++round) {
    graph.host(
        [impl = impl_, block, use, rows, predicted, tiles, round, rounds, routed] {
          impl->load(block, use, rows, predicted, tiles, round, rounds, routed);
        },
        timed, gpu, startAhead, round ? std::function<void()>{} : beside,
        {impl.tables, impl.loadTables, impl.staging, impl.jobs, impl.sources, impl.grid});
    ops::MoE::addExpertLoad(graph, impl.staging, size.chunks, impl.jobs, impl.sources, size.load,
                            static_cast<uint32_t>(std::min<uint64_t>(routable, impl.places.count)),
                            metal::IndirectGrid{impl.grid, 0});
  }
  // A long chunk routes nearly every expert of the next block too: once the
  // GPU has repacked the last round, the next block's experts are read ahead
  // into the whole staging, while the GPU runs this block's experts and the
  // next block's mixing, as many as the next load would otherwise read
  // with the GPU waiting.
  if (impl.longChunk(rows) && block + 1 < impl.blocks.size() && impl.streams(block + 1))
    graph.host([impl = impl_, block, use] { impl->readBlockAhead(block + 1, use); }, timed,
               metal::HostStepGpu::Idle, startAhead);
}

ExpertStoreStats ExpertStore::stats() const {
  ExpertStoreStats result;
  {
    const std::lock_guard lock(impl_->statsMutex);
    result = impl_->published;
  }
  for (size_t use = 0; use < impl_->stepTimes.size(); ++use) {
    const Impl::StepTimes &times = impl_->stepTimes[use];
    result.uses[use].pickup = times.pickup.snapshot();
    result.uses[use].work = times.work.snapshot();
    result.uses[use].resume = times.resume.snapshot();
  }
  return result;
}

uint64_t ExpertStore::readBytes() const {
  const std::lock_guard lock(impl_->statsMutex);
  return impl_->published.uses[0].readBytes + impl_->published.uses[1].readBytes;
}

bool ExpertStore::released() const noexcept { return impl_->released; }

void ExpertStore::release() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released) return;
  // A read-ahead in flight writes into the memory released below: its
  // readers end the pieces they took, and it is forgotten.
  impl.retireAhead();
  impl.ahead.block = impl.plan.block = kNoSlot;
  for (Impl::Block &block : impl.blocks) {
    std::ranges::fill(block.slot, kNoSlot);
    block.resident = 0;
  }
  std::fill_n(static_cast<uint32_t *>(impl.tables.contents()), impl.tables.sizeBytes() / sizeof(uint32_t),
              MOE_SLOT_ABSENT);
  // The chunks past the live ones were given back already.
  for (Impl::Size &size : impl.sizes) {
    for (uint32_t chunk = 0; chunk < size.chunks.liveChunks(); ++chunk) impl.backend.releaseMemory(size.buffers[chunk]);
    std::ranges::fill(size.ownerBlock, kNoSlot);
    std::ranges::fill(size.ownerExpert, kNoSlot);
    size.recycling.reset();
  }
  impl.backend.releaseMemory(impl.staging);
  impl.forgetRepack();
  impl.counters.resident = 0;
  impl.released = true;
  impl.countLive();
  impl.publish();
}

bool ExpertStore::restore(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.released) throw std::logic_error("expert memory is not released");
  // The floor chunks and the staging come back in one part, or none of them.
  std::vector<const metal::MetalBuffer *> floor{&impl.staging};
  for (const Impl::Size &size : impl.sizes)
    for (uint32_t chunk = 0; chunk < size.chunkLayout.floorChunks; ++chunk) floor.push_back(&size.buffers[chunk]);
  uint64_t bytes = 0;
  for (const metal::MetalBuffer *buffer : floor) bytes += buffer->sizeBytes();
  std::vector<const metal::MetalBuffer *> restored;
  const metal::AllocationResult admitted = admit(bytes, [&] {
    try {
      for (const metal::MetalBuffer *buffer : floor) {
        impl.backend.restoreMemory(*buffer);
        restored.push_back(buffer);
      }
    } catch (const metal::MetalAllocationError &) {
      // A buffer the driver refused leaves them all released.
      for (const metal::MetalBuffer *buffer : restored) impl.backend.releaseMemory(*buffer);
      throw;
    }
  });
  if (!admitted)
    throw metal::MetalAllocationError(std::string("unable to restore the expert chunks: ") +
                                          metal::allocationFailureName(admitted.failure),
                                      admitted.failure);
  // The elastic chunks stay released: growTowardCap() takes them back, their
  // slots free, as memory allows.
  for (Impl::Size &size : impl.sizes) {
    size.chunks.keep(size.chunkLayout.floorChunks);
    size.recycling.resize(size.chunkLayout.first(size.chunkLayout.floorChunks));
    // Every slot free, the lowest claimed first.
    size.recycling.reset();
  }
  impl.released = false;
  impl.countLive();
  impl.fill();
  impl.publish();
  return true;
}

uint64_t ExpertStore::releaseAboveFloor() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.mayShrink()) return 0;
  const uint32_t index = impl.shrinkingSize();
  if (index == kNoSlot) return 0;
  const uint64_t released = impl.shrink(index, impl.sizes[index].chunks.liveChunks() - 1);
  impl.borrowedBytes = impl.borrowedBytes > released ? impl.borrowedBytes - released : 0;
  return released;
}

uint64_t ExpertStore::releaseToFloor() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.mayShrink()) return 0;
  uint64_t bytes = 0;
  for (uint32_t index = 0; index < impl.sizes.size(); ++index)
    if (const uint32_t floor = impl.sizes[index].chunkLayout.floorChunks;
        impl.sizes[index].chunks.liveChunks() > floor)
      bytes += impl.shrink(index, floor);
  impl.borrowedBytes = impl.borrowedBytes > bytes ? impl.borrowedBytes - bytes : 0;
  return bytes;
}

metal::AllocationResult ExpertStore::growTowardCap(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released || !impl.failure.empty() || impl.backend.commandInFlight()) return {};
  const uint32_t index = impl.growingSize();
  if (index == kNoSlot) return {};
  if (const metal::AllocationResult admitted = impl.grow(index, admit); !admitted) return admitted;
  ++impl.counters.regrows;
  impl.countLive();
  impl.publish();
  const Impl::Size &size = impl.sizes[index];
  logLine("Expert store took back a chunk of ", size.buffers[size.chunks.liveChunks() - 1].sizeBytes() >> 20,
          " MiB, its slots empty; ", impl.counters.chunks, " of ", impl.counters.capChunks, " chunks hold ",
          impl.counters.slots, " slots.");
  return {};
}

uint64_t ExpertStore::fixedBytes(const StreamedBlocks &blocks, ops::MoeShape shape, uint32_t cycleRows) {
  const Geometry g = geometryOf(blocks, shape);
  const std::optional<PackedSpec> packed = packedCacheSpec(blocks, g, shape);
  return fixedBytesOf(g, static_cast<uint32_t>(blocks.blocks.size()), shape, cycleRows, packed);
}

uint64_t ExpertStore::minimumBytes(const StreamedBlocks &blocks, ops::MoeShape shape, uint32_t cycleRows) {
  const Geometry g = geometryOf(blocks, shape);
  const std::optional<PackedSpec> packed = packedCacheSpec(blocks, g, shape);
  return minimumBytesOf(g, static_cast<uint32_t>(blocks.blocks.size()), shape, cycleRows, packed);
}

metal::MetalBuffer residentExpertSlots(metal::MetalBackend &backend, uint32_t experts) {
  metal::MetalBuffer table =
      backend.allocateBuffer(residentExpertSlotsBytes(experts), metal::BufferStorage::Shared,
                             "experts/resident-slots");
  auto *slot = static_cast<uint32_t *>(table.contents());
  for (uint32_t expert = 0; expert < experts; ++expert) slot[expert] = expert;
  return table;
}

} // namespace splash::model
