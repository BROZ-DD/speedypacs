# SpeedyPACS Glossary

Shared terminology for codebase design and DICOM medical imaging across all modules of `speedypacs`.

---

## 1. Codebase-Design Vocabulary

| Term | Definition | Concrete Role in QuickDICOM |
| :--- | :--- | :--- |
| **Module** | A cohesive unit of code (`src/<name>.rs`) with one clear responsibility and private internal state. | Each file in `src/` (`domain`, `cd_detector`, `dicom_index`, `io_scheduler`, `cache`, `renderer`, `app`) owns a single subsystem with zero circular dependencies. |
| **Interface** | The narrow, stable public surface (types, functions, channels) a module exposes to callers. | `src/domain.rs` defines every cross-module data shape (`VolumeSource`, `IndexResult`, `DecodedSlice`, `LoadEvent`, `SliceKey`); each Wave 2 module exposes a handful of methods taking and returning those types. |
| **Depth** | The ratio of hidden implementation complexity to interface simplicity. A *deep* module hides significant work behind a small API; a *shallow* module is pass-through boilerplate. | `dicom_index::index_directory(path, kind) -> Result<IndexResult>` hides `DICOMDIR` binary parsing, case-insensitive path resolution, fallback recursive scanning, and slice sorting behind one call. |
| **Seam** | A clean boundary where behavior can be substituted, tested in isolation, or evolved independently without rippling across callers. | `src/domain.rs` is the primary type seam; `crossbeam_channel::Receiver<LoadEvent>` is the async seam between `io_scheduler` and `app`; `egui_wgpu::Callback` is the GPU seam between `app` and `renderer`. |
| **Adapter** | Thin platform- or library-specific glue that translates an external API into domain types without leaking external types upward. | `cd_detector` adapts Win32 `windows-sys` (`GetLogicalDrives`/`GetDriveTypeW`/`GetVolumeInformationW`) and Unix `libc::statfs` + macOS `/Volumes` probing into `Vec<VolumeSource>`. |
| **Leverage** | High-impact design decisions where a small amount of well-placed code eliminates an entire class of bugs or performance bottlenecks. | Single-thread sequential optical I/O + generation-based preemption eliminates CD head-seek thrashing; GPU fragment-shader Window/Level eliminates CPU pixel reconversion on every drag event. |
| **Locality** | Keeping data, invariants, and related logic physically close in code and in memory/storage so changes and reads stay cheap and predictable. | Domain invariants live exclusively in `src/domain.rs`; optical reads preserve sequential disk-track locality; `DecodedSlice::pixels` is a contiguous `Arc<[f32]>` ready for direct GPU upload. |

---

## 2. DICOM & Medical Imaging Terms

| Term | Definition |
| :--- | :--- |
| **DICOM (Part 10)** | Digital Imaging and Communications in Medicine file format: 128-byte preamble, 4-byte `"DICM"` magic, File Meta Information header, and tagged binary dataset elements `(Group, Element)`. |
| **DICOMDIR** | Standard root directory index file on hospital CDs/DVDs storing a `DirectoryRecordSequence` (`(0004,1220)`) tree (`PATIENT -> STUDY -> SERIES -> IMAGE`) with `ReferencedFileID` (`(0004,1500)`) relative paths. Enables sub-50 ms indexing without opening individual `.dcm` files. |
| **ReferencedFileID** | Multi-valued DICOM tag `(0004,1500)` inside a `DICOMDIR` `IMAGE` record giving path components relative to the CD root (e.g., `["DICOM", "ST00001", "SE00002", "IM00015"]`). Often differs in ASCII case from the mounted filesystem on macOS/Linux. |
| **StudyInstanceUID / SeriesInstanceUID** | Globally unique dotted-OID identifiers (`(0020,000D)` and `(0020,000E)`) grouping images into clinical studies and series. |
| **Modality** | Acquisition equipment code (`(0008,0060)`), e.g., `CT` (Computed Tomography), `MR` (Magnetic Resonance), `CR`/`DX` (Radiography), `US` (Ultrasound), `OT` (Other). |
| **Transfer Syntax** | UID (`(0002,0010)`) specifying byte ordering, Value Representation (VR) encoding (Explicit vs. Implicit), and pixel compression (Uncompressed, JPEG Baseline/Lossless, RLE Lossless, Deflate, JPEG 2000). |
| **PixelData** | Tag `(7FE0,0010)` holding raw or encapsulated compressed image pixel samples. |
| **RescaleSlope / RescaleIntercept** | Tags `(0028,1053)` and `(0028,1052)` defining the linear transform `output = stored_pixel * slope + intercept`, mapping stored CT integers into physical **Hounsfield Units (HU)**. |
| **Hounsfield Unit (HU)** | Standardized CT radiodensity scale (Air ≈ `-1000`, Water = `0`, Soft Tissue ≈ `+40`, Bone ≈ `+400` to `+3000`). |
| **Window Width / Window Level (WW / WL)** | Display contrast mapping (`(0028,1051)` / `(0028,1050)`): maps `[WL - WW/2, WL + WW/2]` linearly onto `[0.0, 1.0]` display luminance. Applied in the GPU fragment shader at 120 fps. |
| **PhotometricInterpretation** | Tag `(0028,0004)` defining pixel polarity. `MONOCHROME2` maps low values to black and high values to white; `MONOCHROME1` (common in X-ray/CR/DX) inverts polarity (`1.0 - normalized`). |
| **PixelSpacing** | Tag `(0028,0030)` giving physical row and column spacing `[row_mm, col_mm]` used for aspect-ratio fidelity and future measurement overlays. |
| **SliceLocation / InstanceNumber** | Ordering keys (`(0020,1041)` and `(0020,0013)`) used to sort slices anatomically along a series stack. |

---

## 3. Storage Physics & Pipeline Terms

| Term | Definition |
| :--- | :--- |
| **Optical Seek Thrashing** | Severe throughput collapse on CD/DVD drives caused by concurrent readers bouncing the optical pickup head across distant tracks (80–150 ms latency per random seek vs. 3–10 MB/s sequential reads). |
| **LBA (Logical Block Addressing)** | Sequential sector order on optical discs (ISO 9660 / UDF). Reading a series's slices in sequential file order minimizes laser head movement. |
| **Preemptive Priority Scheduling** | Scheduling policy where user interaction (selecting a series or scrubbing to an uncached slice) increments a generation token and immediately takes precedence over background prefetching before the next disk read. |
| **Zero-Copy GPU Upload** | Uploading modality-rescaled `f32` pixels directly into a `wgpu::TextureFormat::R32Float` texture once per slice so Window/Level adjustments update only a tiny 16-byte GPU uniform buffer with zero CPU pixel reconversion. |

---

## 4. SpeedyPACS Domain Types (`src/domain.rs`)

| Type | Purpose |
| :--- | :--- |
| `MediaKind` | Classifies source storage (`OpticalCdDvd`, `Removable`, `LocalDirectory`) and exposes `is_optical()` and `prefer_sequential_io()`. |
| `VolumeSource` | Detected optical disc, removable volume, or user-chosen folder (`mount_path`, `label`, `kind`, `has_dicomdir`). |
| `SliceRef` | Lightweight file pointer (`instance_number`, `slice_location`, `relative_path`, `full_path`) created during indexing without reading pixel bytes. |
| `SeriesSummary` | Metadata and ordered `Vec<SliceRef>` for one DICOM series; provides `slice_count()` and `display_title()`. |
| `StudyGroup` | Groups related `SeriesSummary` entries under one `study_uid`. |
| `IndexResult` | Complete indexing output (`source_path`, `media_kind`, `used_dicomdir`, `elapsed_ms`, `studies`, `warnings`) with `find_series()`, `all_series()`, and `total_slices()`. |
| `DecodedSlice` | Ready-to-render 2D slice (`width`, `height`, `Arc<[f32]>`, min/max, default WW/WL, `invert_monochrome`, metadata) with `byte_size()`. |
| `WindowPreset` / `CT_PRESETS` | Clinical WW/WL presets (`Soft Tissue`, `Lung`, `Bone`, `Brain`, `Abdomen`) with keyboard shortcuts `1`–`5`. |
| `SeriesLoadProgress` | Per-series counters (`loaded`, `total`, `failed`) with `fraction()` and `is_complete()`. |
| `IoStats` | Telemetry snapshot (`files_read`, `bytes_read`, `decode_errors`, `first_slice_ms`, `active_series_ms`, `elapsed_ms`). |
| `SliceKey` (`CacheKey`) | Typed `(series_uid, slice_index)` hash key for the bounded LRU slice cache. |
| `LoadEvent` | Async pipeline events (`SliceReady`, `SliceFailed`, `SeriesProgress`, `StatsUpdated`) consumed by the UI thread. |
