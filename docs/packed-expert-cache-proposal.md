# RFC / Issue Proposal: Pre-Repacked Native Expert Cache (`.splx`) & Direct-to-Arena `preadv` for Streamed MoE

> Related upstream issues: [#598](https://github.com/incoai/splash/issues/598), [#1057](https://github.com/incoai/splash/issues/1057)  
> Prototype branch: `pr/packed-expert-cache` (`runtime/model/ExpertStore.cpp`, `dev/tests/engine/expert_store_test.mm`)

---

## 1. Motivation & Problem Statement

When a large Mixture-of-Experts model (such as `Qwen4-35B-A3B` GGUF in `UD-Q4_K_M` or `UD-IQ3_XXS`) runs out-of-core on 16–36 GiB Apple Silicon Macs, `ExpertStore` streams missed routed experts from SSD on every layer.

In the current GGUF streaming path, every missed expert goes through three overheads:

1. **Multi-step host staging + GPU repack**: Expert projections (`gate`, `up`, `down`) are read from GGUF into a large host staging buffer (`~55 MiB` on Qwen4-35B-A3B), and then a GPU repack kernel scatters them into the arena's Metal-native plane layout (`plane0`, `plane1`, `meta`).
2. **Staging memory eats expert residency**: Those `~55 MiB` of staging buffers come directly out of the fixed store overhead (`ExpertStore::fixedBytes`), permanently reducing resident expert slots.
3. **Host-step latency & copy overhead**: On decode steps with few misses (1–4 experts/layer), staging + GPU repack round-trips add per-layer latency and extra memory traffic; on long prefill chunks, read-ahead must stage and copy rather than land directly in the arena.

---

## 2. Proposed Architecture

Introduce an optional, content-addressed **pre-repacked expert cache (`.splx`)** built once per quantized MoE checkpoint and read directly into Metal arena slots via zero-copy `preadv` (`F_NOCACHE`):

### 2.1 File Format (`SPLXPK01`)
- **Header + Block Table**: Fixed magic (`SPLXPK01`), version (`1`), block count, experts per block, 128-bit content key (`keyLo`/`keyHi`), total file size, header size, and per-block `{blockOffset, expertStride, payloadBytes}`.
- **Content Key**: 128-bit digest computed over every streamed block's source file identity, byte offsets, tensor formats, projection dimensions, and Metal plane sizes. Any checkpoint or layout change produces a new key automatically.
- **Native Metal Layout**: Each expert is stored contiguously in its exact Metal-native plane layout (`gate`/`up`/`down` × `plane0`/`plane1`/`meta`), padded to host page alignment (`16 KiB` on Apple Silicon) so every expert read is a single page-aligned `preadv` directly into the destination arena chunk's plane buffers (`preadvSlot()`).

### 2.2 One-Time Build & Disk Safety Guards
- **Opt-in / Automatic activation (`SPLASH_PACKED_EXPERTS`)**:
  - `auto` (default): enabled only when total streamed expert bytes `>= 1 GiB` and the cache volume has at least `totalFileBytes + 4 GiB` free (`statvfs`).
  - `0` / `off`: disables packed cache cleanly, falling back to the standard GGUF staging + repack path.
  - `force`: forces packed cache creation regardless of the `1 GiB` threshold (used by unit tests).
- **Atomic creation**: Built via a temporary file and atomically renamed into place so an interrupted startup never leaves a corrupt cache.
- **Header & size validation on reopen**: Validates magic, version, block count, experts/block, 128-bit key, and exact `fstat` size before opening with `F_NOCACHE`.

### 2.3 Runtime Fast Paths
- **Staging reduction**: Staging shrinks from `~55 MiB` (full cycle repack buffer) to `~1–2 MiB` (`1` ahead place by default), returning `~53 MiB` straight to resident expert slots.
- **Zero-copy decode loads**: Demand misses `preadv` directly into their assigned arena chunk planes (no staging buffer, no GPU repack dispatch).
- **Zero-copy prefill read-ahead (`packedDirect`)**: During long prefill chunks, pre-claims arena slots for the next block and streams directly into them asynchronously on `SsdReaders` while the GPU executes the current layer's MoE and the next layer's mixer. Un-routed slots are cleanly freed without leaks.

---

## 3. Verification & Benchmarks

### 3.1 Correctness & Unit Tests
- Added `streamedPackedCache` in `dev/tests/engine/expert_store_test.mm` covering:
  - Cold build of `.splx` cache + warm reopen
  - Staging reduction (`55,341 KiB -> 333 KiB`)
  - Decode & prefill bitwise parity against resident reference weights
  - Direct prefill read-ahead (`packedDirect`)
  - Shrink-to-floor & regrow parity while packed cache is active
- End-to-end deterministic `--verify-rows all` checks on `Qwen4-35B-A3B` (`UD-Q4_K_M` and `UD-IQ3_XXS`): **4/4 SHA-256 bit-exact output parity** vs stock staging/repack path.

### 3.2 Measured Performance (Apple M4 Pro, 20-core GPU, 24 GiB RAM, ~5.0 GB/s NVMe)

| Metric | Standard GGUF Staging/Repack | With `.splx` Packed Cache | Notes |
|---|---:|---:|---|
| `ExpertStore` staging memory | ~55 MiB | **1–2 MiB** | Reclaims ~53 MiB directly to resident slots |
| Decode SSD effective throughput (`UD-Q4_K_M`) | ~3.6–4.0 GB/s (CPU/repack-limited) | **4.95 GB/s** | ~99% of M4 Pro NVMe physical read ceiling |
| GPU repack passes per decode cycle | up to 40 / cycle | **0** | Eliminates repack dispatches & host-to-GPU sync |
| End-to-end decode (`UD-Q4_K_M`, 13G 512K nvfp4, auto) | ~48–50 tok/s | **58–60 tok/s** (with full elastic stack: 60–71 tok/s) | Zero output drift (4/4 SHA-256 exact under `--verify-rows all`) |
| End-to-end decode (`UD-IQ3_XXS`, 13G 512K/1M, auto) | — | **89–96 tok/s** (coding 100–113 tok/s) | Zero-copy reads keep 0-miss/1-miss layers sub-ms |

*(One-time `.splx` build takes ~12–18 s for a 14–19 GiB MoE model on internal NVMe and is reused instantly across subsequent restarts.)*

---

## 4. Open Design Questions for Maintainers

Before turning this prototype into a production PR, feedback on the following design choices would be very helpful:

1. **Cache location & lifecycle**: Should `.splx` files live alongside Splash's persistent cache directory (`--cache-dir` / `CacheDirectory`) with LRU eviction / quota accounting, or in a dedicated `packed-experts/` subdirectory under `Application Support/Splash/cache/`?
2. **CLI / configuration surface**: Should this be controlled by a first-class CLI flag (e.g., `--packed-experts auto|on|off` or `--expert-cache`) rather than an environment variable?
3. **Format scope**: Currently supports all GGUF quantized routed-expert layouts (`Q4_K`, `Q5_K`, `IQ3_XXS`, `IQ2_*`, `Q8_0`, etc.) and MLX layouts whose plane layout is fixed per block. Should the header also encode Splash's `QuantFormat` ABI version so shader/ABI changes invalidate caches automatically?
4. **Prefill read-ahead cap**: `kPackedPrefillDirectCap` balances async SSD overlap against pre-claimed slot evictions; feedback on whether to size it dynamically from `kAheadReaders` / block count is welcome.
