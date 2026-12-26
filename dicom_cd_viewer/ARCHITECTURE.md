# SpeedyPACS (`speedypacs`) — Architecture & Engineering Design

## 1. CEO Review & Premise Challenge

### The User Experience Problem
Clinicians and patients routinely receive diagnostic imaging (CT, MRI, X-ray) on optical CDs/DVDs burned by hospital PACS stations. Existing viewers fail the first-10-seconds experience:
- Bundled hospital Java/Windows-only viewers either refuse to launch on modern macOS/Windows or crawl through every `.dcm` file before showing a menu.
- Heavy desktop PACS workstations (Horos, OsiriX, RadiAnt, MicroDicom) either require installation, are OS-locked, or thrash optical drives by spawning parallel file readers.

**Product Bar:** Insert CD → launch SpeedyPACS → optical volume name appears immediately (<50 ms) → `DICOMDIR` auto-indexes inside the Launcher card → click desired series → first slice renders on GPU immediately while the active series streams sequentially and remaining series prefetch silently in the background with zero UI stutter.

### Premise Challenge: Why Rust + `egui`/`wgpu` + Pure-Rust `dicom-rs`?

| Alternative | Why It Loses for Cold-Start Optical CD Viewing |
| :--- | :--- |
| **Electron / Tauri + CornerstoneJS** | 150–300 MB bundle or WebView cold-start latency (500 ms–2 s), JS heap copies and GC pauses when scrubbing 500-slice CT stacks, no direct low-level control over optical sequential I/O without native sidecars. |
| **Python + PySide/Qt + pydicom** | Slow interpreter startup, painful single-binary distribution on locked-down clinical machines, GIL contention during parallel JPEG/JPEG2000 pixel decompression, large bundled runtime. |
| **C++ + Qt + DCMTK/GDCM** | Heavy cross-platform CMake/vcpkg dependency matrix, fragile build reproducibility between macOS Apple Silicon and Windows, memory-safety risk when parsing malformed vendor DICOM files from unknown hospital burners. |
| **Rust + `eframe`/`egui` + `wgpu` + `dicom-rs`** | Single native binary (~15–25 MB), ~20–50 ms cold start, zero GC pauses, native Metal (macOS) / DX12 (Windows) GPU pipeline via `wgpu`, memory-safe pure-Rust DICOM parsing & pixel decoding (`dicom-object`, `dicom-pixeldata` with `jpeg`, `rle`, `deflate`, `openjp2`), and deterministic OS-thread control for sequential optical I/O + `rayon` CPU decode. |

---

## 2. Current-State Audit (Baseline Diagnosis)

Baseline `cargo check` produces **22 compiler warnings** and reveals that the MVP is currently a non-functional skeleton with critical runtime and correctness defects:

| Module | Observed Defects in Current Code |
| :--- | :--- |
| `Cargo.toml` | Missing all DICOM crates, missing `rfd`, `walkdir`, `libc`, `windows-sys`, `tempfile`; missing `bytemuck/derive`; includes unused direct deps (`egui-winit`, `winit`). |
| `src/app.rs` | Calls `CdInfo::detect_all()` inside `eframe::App::update()` **on every frame** (blocking UI + log spam). "Apri cartella / CD..." ignores user selection and reads `std::env::current_dir()`. `AppState::new()` immediately drops `_rx_job` and `_tx_result`; `IoScheduler` is never instantiated. `renderer` is always `None` — no viewport, no slice navigation, no W/L interaction. |
| `src/cd_detector.rs` | Windows code references non-existent `windows` crate and invalid `.as_pcwstr()`/`.as_mut_pcwstr()` helpers, and reads `filesystem_name` instead of the volume label buffer. macOS uses fragile volume-name substring heuristics (`contains("cd")`) instead of filesystem type inspection (`statfs` `cd9660`/`udf`). |
| `src/dicom_index.rs` | `parse_dicomdir` is a stub searching raw bytes for `"CT"`/`"MR"` and hardcoding `STUDIO_1`, `slice_count: 128`, `relative_paths: Vec::new()`. Fallback `scan_dcm_file` searches binary DICOM headers for ASCII tag names (`"PatientName"`), which do not exist in binary DICOM, and only scans top-level `*.dcm` files (missing nested folders and extensionless hospital files like `DICOM/IM00001`). |
| `src/io_scheduler.rs` | Never instantiated. Uses a single FIFO `crossbeam_channel` — `IoPriority` is ignored with zero preemption. `rayon` is initialized globally and never used. `extract_pixel_data` searches for the wrong byte sequence `[0xFE, 0x7F, 0x10, 0x00]` (actual PixelData tag is `(7FE0,0010)` = `[0xE0, 0x7F, 0x10, 0x00]`) and skips all transfer syntax / rescale / photometric decoding. |
| `src/cache.rs` | Entirely unused (dead code). Refuses inserts when full instead of evicting LRU entries; `temp_dir` field is unused. |
| `src/renderer.rs` | Entirely unused (dead code). WGSL uses obsolete pre-2022 attribute syntax (`[[stage(vertex)]]`, `[[group(0), binding(0)]]`) rejected by `wgpu 22` / `naga`. Uniform buffer is 12 bytes (`[f32; 3]`) vs. 16-byte WGSL `Uniforms` struct. Declares `R32Float` as `filterable: true` with `FilterMode::Linear` without `FLOAT32_FILTERABLE` feature (fails validation on Metal/DX12/Vulkan). Not wired to `egui_wgpu::Callback`. Ignores signed pixels, `RescaleSlope`/`Intercept`, and `MONOCHROME1`. |

---

## 3. Deep-Module Architecture

Every module owns one deep subsystem and communicates strictly through `src/domain.rs`. No module imports another module's internal types.

```
                         ┌────────────────────────┐
                         │      src/domain.rs     │
                         │  (pure types, zero I/O)│
                         └───────────┬────────────┘
                                     │ imported by all
     ┌──────────────┬────────────────┼────────────────┬──────────────┐
     ▼              ▼                ▼                ▼              ▼
┌──────────┐  ┌───────────┐   ┌─────────────┐   ┌──────────┐  ┌────────────┐
│cd_detector│ │dicom_index│   │io_scheduler │   │  cache   │  │  renderer  │
│OS media   │ │DICOMDIR + │   │Preemptive   │   │Bounded   │  │egui_wgpu   │
│detection  │ │header scan│   │seq I/O +    │   │LRU RAM   │  │R32Float    │
│(async)    │ │(<50 ms)   │   │rayon decode │   │SliceCache│  │WGSL W/L    │
└─────┬────┘  └─────┬─────┘   └──────┬──────┘   └────┬─────┘  └─────┬──────┘
      │             │                │               │              │
      └─────────────┴────────────────┴───────┬───────┴──────────────┘
                                             ▼
                                   ┌───────────────────┐
                                   │     src/app.rs    │
                                   │   + src/main.rs   │
                                   │ QuickDICOM UI &   │
                                   │  viewport state   │
                                   └───────────────────┘
```

### Module Contracts (Wave 2 Ownership Boundaries)

| Module | Responsibility (Hidden Complexity) | Narrow Interface |
| :--- | :--- | :--- |
| `domain.rs` | Single-source-of-truth value types, `CT_PRESETS`, invariants. Zero I/O, zero UI. | `MediaKind`, `VolumeSource`, `SliceRef`, `SeriesSummary`, `StudyGroup`, `IndexResult`, `DecodedSlice`, `WindowPreset`, `CT_PRESETS`, `SeriesLoadProgress`, `IoStats`, `SliceKey`/`CacheKey`, `LoadEvent`. |
| `cd_detector.rs` | OS-native optical/removable drive detection (`windows-sys` on Windows, `libc::statfs` + `/Volumes` + `cd9660`/`udf` check on macOS/Unix), non-blocking background watcher thread so UI never stalls. | `detect_volumes() -> Vec<VolumeSource>`, `classify_path(&Path) -> MediaKind`, background poller handle emitting updated `Vec<VolumeSource>`. |
| `dicom_index.rs` | Fast-path `DICOMDIR` parser via `dicom-object` (`DirectoryRecordSequence` tree + case-insensitive path resolution) and header-only fallback (`OpenFileOptions::read_until(tags::PIXEL_DATA)` via `walkdir`), sorting slices by `SliceLocation` / `InstanceNumber`. | `index_directory(path: &Path, media_kind: MediaKind) -> anyhow::Result<IndexResult>`. |
| `io_scheduler.rs` | Preemptive optical-safe I/O + `rayon` CPU decode (`dicom-object` + `dicom-pixeldata`, applying `RescaleSlope`/`Intercept`, extracting default WW/WL, `MONOCHROME1` flag, pixel spacing). | `IoScheduler::new(media_kind, cache, event_tx)`, `prioritize_series(series, start_index, remaining_series)`, `prioritize_slice(series_uid, slice_index)`, `cancel_all()`. |
| `cache.rs` | Thread-safe bounded LRU cache (`Arc<DecodedSlice>`) keyed by `SliceKey`, byte-budget accounting via `DecodedSlice::byte_size()`, active-series protection against background eviction. | `SliceCache::new(max_bytes)`, `get(&SliceKey)`, `insert(SliceKey, Arc<DecodedSlice>)`, `contains(&SliceKey)`, `set_protected_series(Option<String>)`, `used_bytes()`, `len()`, `clear()`. |
| `renderer.rs` | Modern WGSL (`@group`, `@binding`, `@vertex`, `@fragment`) `R32Float` viewport integrated via `egui_wgpu::Callback`, aspect-ratio-preserving quad, GPU WW/WL + `invert_monochrome` + zoom/pan, universal non-filtering `R32Float` shader sampling. | Shared `GpuSliceResources` registered in `egui_wgpu::RenderState::callback_resources`, `upload_slice(&DecodedSlice)`, `paint_callback(rect, params)`. |
| `app.rs` & `main.rs` | QuickDICOM dark charcoal UI, launcher + optical media cards + `rfd` folder picker, series sidebar with live progress bars, interactive viewer (wheel/arrow scrub, right-drag W/L, `1`–`5` CT presets, `R` reset, zoom/pan, HUD metadata + `IoStats` bar). | `DcmApp::new(&eframe::CreationContext)`, `eframe::App::update`. |

---

## 4. Core Flows (ASCII Diagrams)

### 4.1 Startup & Indexing Flow (<50 ms Fast Path)

```
App Launch (main.rs)
   │
   ├─► Init eframe + wgpu RenderState + register GpuSliceResources
   ├─► Spawn async cd_detector poller (immediate scan + periodic 2s refresh)
   │      ├─ macOS: /Volumes + statfs(cd9660/udf -> OpticalCdDvd) + has_dicomdir
   │      └─ Windows: GetLogicalDrives + GetDriveTypeW(DRIVE_CDROM) + GetVolumeInformationW
   │
   ▼
[Launcher UI]  (instant render, zero blocking I/O on UI thread)
   ├─ Shows detected VolumeSource cards (Emerald ready badge + volume label)
   ├─ "Apri cartella / CD..." button ─► rfd::FileDialog::pick_folder() (off-blocking)
   └─ User clicks VolumeSource or picks directory
          │
          ▼ (background indexing thread)
     dicom_index::index_directory(path, media_kind)
          │
          ├── DICOMDIR exists? ── YES ──► Parse single DICOMDIR via dicom-object (<50ms)
          │                               Resolve ReferencedFileID (case-insensitive)
          │                               Group Patient -> Study -> Series -> SliceRef
          │
          └── NO (or DICOMDIR corrupt) ─► Emit warning + Walk directory via walkdir
                                          Open each candidate with read_until(PIXEL_DATA)
                                          Skip non-DICOM files silently; group & sort slices
          │
          ▼
     IndexResult delivered to UI ─► Transition to Series Picker / Viewer
```

### 4.2 Preemptive I/O + Rayon Decode Pipeline

```
UI Thread (app.rs)
   │
   │ User selects Series A (or scrubs to slice k)
   │ ──► scheduler.prioritize_series(Series A, start=k, bg=[Series B, C])
   │     bumps atomic generation: G -> G+1
   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   Preemptive Priority Queue (Mutex+Condvar)          │
│  Tier 0 (Urgent):  Active slice k, then k+1..end, then k-1..0        │
│  Tier 1 (BG):      Remaining series B, C in sequential file order    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
         ┌─────────────────────────┴──────────────────────────┐
         │ MediaKind::OpticalCdDvd (prefer_sequential_io)     │ MediaKind::LocalDirectory / Removable
         ▼                                                    ▼
┌────────────────────────────┐                     ┌────────────────────────────┐
│ SINGLE Reader Thread       │                     │ Bounded Parallel Readers   │
│ - Checks cache.contains()  │                     │ (e.g., rayon / small pool) │
│ - Checks generation == cur │                     │ - Checks cache.contains()  │
│ - Sequential fs::read(path)│                     │ - Fast NVMe/SSD reads      │
│   (zero head thrashing!)   │                     └────────────┬───────────────┘
└─────────────┬──────────────┘                                  │
              │ Bounded raw-bytes handoff (backpressure, e.g. 16–32 slices)
              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                       Rayon CPU Decode Pool                          │
│  1. dicom_object::from_reader (in-memory Cursor<&[u8]>)              │
│  2. dicom_pixeldata::PixelDecoder::decode_pixel_data()               │
│     (Uncompressed / JPEG / RLE / Deflate / JPEG2000 pure-Rust)       │
│  3. Apply RescaleSlope/Intercept -> Arc<[f32]>                       │
│  4. Compute min/max, extract default WW/WL, MONOCHROME1, spacing     │
│  5. Insert into SliceCache (Arc<DecodedSlice>)                       │
│  6. Send LoadEvent::SliceReady + SeriesProgress + StatsUpdated       │
│     + ctx.request_repaint()                                          │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
                         UI Thread (app.rs)
                 Drains LoadEvent -> updates progress,
                 uploads active Arc<DecodedSlice> to GPU
```

### 4.3 UI State Machine

```
                      ┌─────────────────────────────────┐
                      │            Launcher             │
                      │ - Detected CDs (VolumeSource)   │
                      │ - "Apri cartella / CD..." (rfd) │
                      │ - Inline error banner if failed │
                      └────────────────┬────────────────┘
                                       │ user opens CD / folder
                                       ▼
                      ┌─────────────────────────────────┐
                      │            Indexing             │
                      │ - Non-blocking spinner          │
                      │ - "Lettura DICOMDIR..."         │
                      └────────────────┬────────────────┘
                                       │ IndexResult received
                           ┌───────────┴───────────┐
                           │ empty studies         │ >= 1 series
                           ▼                       ▼
               [Error Banner in Launcher]  ┌──────────────────────────────────┐
                                           │          Series / Viewer         │
                                           │ Left rail: Study/Series list     │
                                           │  + per-series progress bars      │
                                           │ Center: GPU wgpu DICOM viewport  │
                                           │  - Scroll/keys: slice nav        │
                                           │  - Right-drag: WW/WL (120 fps)   │
                                           │  - Keys 1..5: CT_PRESETS         │
                                           │  - Zoom/Pan + Reset (R)          │
                                           │ Bottom bar: WW/WL, HU, IoStats   │
                                           │ Top: "Cambia sorgente" -> Launch │
                                           └──────────────────────────────────┘
```

---

## 5. Optical CD Physics & Priority Scheduling Strategy

An optical CD/DVD drive is fundamentally asymmetric:
- **Sequential throughput:** ~3–10 MB/s (~6–20 uncompressed 512×512 16-bit CT slices/sec).
- **Random seek latency:** 80–150 ms per laser-head reposition.

If two threads read different series simultaneously from a CD, every file open incurs a ~100 ms seek, collapsing effective throughput by 5–10× and causing audible drive thrashing.

### Design Invariants
1. **Single-Thread Optical I/O:** Whenever `media_kind.prefer_sequential_io()` is `true` (`MediaKind::OpticalCdDvd`), **exactly one OS thread** touches the optical filesystem.
2. **Sequential Track Order:** Within a series, slices are read monotonically (`start_index, start_index + 1, ..., N - 1`, then wrapping `0..start_index` or outward for scrub responsiveness) rather than jumping randomly across files.
3. **Instant Generation Preemption:** Every user action (`prioritize_series` or `prioritize_slice`) increments an `AtomicU64` generation and replaces the pending queue under a `Mutex + Condvar`. At most one in-flight `fs::read` (~50–150 ms for a 512 KB slice) completes before the reader immediately pivots to the user's new target.
4. **I/O–CPU Decoupling with Backpressure:** The optical reader hands raw `Vec<u8>` bytes into a bounded channel/semaphore feeding the `rayon` decode pool. This prevents CPU decompression (especially JPEG 2000) from stalling the optical drive while bounding peak in-flight raw RAM (~16–32 slices max).
5. **Cache-Before-Disk:** Before issuing `fs::read`, the scheduler checks `cache.contains(&SliceKey)`. Already-decoded slices are served from RAM in <0.1 ms with zero optical seeks.
6. **Active-Series Cache Protection:** `SliceCache` uses LRU eviction up to its byte budget (default 1.5 GB) and marks the currently viewed `series_uid` as protected so background prefetching of other series never evicts the series the clinician is actively inspecting.

---

## 6. GPU Rendering Strategy (`wgpu 22` + `egui_wgpu 0.29`)

To guarantee 120 fps Window/Level and 100% compatibility across macOS (Metal) and Windows (DX12/Vulkan):
1. **Native `egui_wgpu::Callback` Integration:** The DICOM viewport renders inside the central `egui` panel via `egui::PaintCallback` + `egui_wgpu::CallbackTrait`, sharing `eframe`'s `wgpu::Device`, `wgpu::Queue`, and surface `TextureFormat` directly.
2. **Universal `R32Float` Compatibility (No `FLOAT32_FILTERABLE` Assumption):** WebGPU / `wgpu 22` does **not** guarantee hardware linear filtering for `R32Float` textures without the optional `FLOAT32_FILTERABLE` feature (which fails on some Metal/Vulkan/DX12 configurations). Therefore:
   - Bind the slice texture as `TextureSampleType::Float { filterable: false }`.
   - Perform **manual bilinear interpolation in WGSL using `textureLoad`** on the 4 neighboring texels (with clamped coordinates). This delivers crisp smooth zoom/pan at full 32-bit float precision on **every** GPU adapter with zero feature-request failures.
3. **16-Byte Aligned Uniform Buffer (`#[repr(C)]` + `bytemuck::Pod`):**
   - `window_width: f32`, `window_level: f32`, `invert_monochrome: f32` (0.0 or 1.0), `pad: f32`, plus viewport aspect/zoom/pan transform uniforms (properly 16-byte aligned).
4. **Modern WGSL Syntax:** Uses `@group(0) @binding(N)`, `@vertex`, `@fragment`, `@builtin(position)`, `@location(N)` compliant with `wgpu 22` / `naga`.

---

## 7. Error & Rescue Map (Zero Silent Failures)

Every failure mode has a defined recovery path and visible user feedback — no `unwrap()` panics on external media or untrusted DICOM bytes, and no silent swallowing of errors.

| Failure Scenario | Detection Point | Recovery / Rescue Behavior | User Feedback |
| :--- | :--- | :--- | :--- |
| **Unreadable / scratched CD or permission denied** | `cd_detector` or `dicom_index` | Return `Err` with OS path + reason; keep app in Launcher state. | Non-modal error banner in Launcher with retry / "Apri cartella / CD..." fallback. |
| **Missing `DICOMDIR`** | `dicom_index` | Automatically fall back to recursive `walkdir` header-only scan (`read_until(PIXEL_DATA)`). | Info badge ("Indicizzato via scansione header") + elapsed time. |
| **Corrupt or unreadable `DICOMDIR`** | `dicom_index` | Log warning, append to `IndexResult::warnings`, seamlessly fall back to header-only scan. | Subtle warning indicator with tooltip/details; study still opens. |
| **Case mismatch in `ReferencedFileID`** (e.g. `DICOM/IM001` vs `dicom/im001`) | `dicom_index` | Resolve path components case-insensitively against actual mounted directory entries. | Transparent to user; warning only if referenced file is genuinely missing. |
| **Extensionless DICOM files** (e.g. `IM00001`) | `dicom_index` fallback | Probe files by checking `"DICM"` magic at offset 128 or attempting header parse, not by `.dcm` extension alone. | All valid hospital CD images discovered. |
| **Empty folder / no valid DICOM files** | `dicom_index` | Return `IndexResult` with empty `studies` (or clear error). | Clear message: "Nessun file DICOM valido trovato in questa cartella." |
| **Single corrupt slice / truncated file** | `io_scheduler` decode | Emit `LoadEvent::SliceFailed`, increment `IoStats::decode_errors` and `SeriesLoadProgress::failed`, continue remaining slices without stalling series completion. | Viewport placeholder message on that slice index; series still reaches 100%. |
| **Unsupported Transfer Syntax** (e.g., JPEG-LS / HTJ2K) | `dicom_pixeldata` decode | Catch decode error, emit `LoadEvent::SliceFailed` with transfer syntax name. | Clear diagnostic overlay on affected slice; rest of study remains usable. |
| **Missing WW/WL or Rescale tags** | `io_scheduler` decode | Default `RescaleSlope = 1.0`, `RescaleIntercept = 0.0`; compute fallback WW/WL from decoded slice `[min_val, max_val]` (with guard `ww >= 1.0`). | Image renders immediately with valid contrast instead of all-black/white. |
| **`MONOCHROME1` polarity (X-ray/CR/DX)** | `io_scheduler` + `renderer` | Set `DecodedSlice::invert_monochrome = true`; fragment shader outputs `1.0 - clamped`. | Correct clinical grayscale polarity out of the box. |
| **GPU `R32Float` non-filterable adapter** | `renderer` | Use `filterable: false` + `textureLoad` bilinear interpolation in WGSL. | Works across all Metal / DX12 / Vulkan GPUs without feature mismatch. |
| **Channel disconnect / app shutdown** | `io_scheduler` / `cd_detector` | Threads exit cleanly on `Disconnected` / shutdown flag; no zombie threads or panics. | Clean instant app exit. |
