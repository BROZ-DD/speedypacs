# Changelog

All notable changes to SpeedyPACS are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-26

First public stable release of **SpeedyPACS** for **macOS (Apple Silicon)** and **Windows (x86_64)**.

### Added
- **Fast-path `DICOMDIR` indexing (< 50 ms)**: Case-insensitive resolution of hospital CD/DVD `DICOMDIR` directories with automatic background detection via OS-native volume watchers (`statfs` on macOS/Unix, Win32 `GetDriveTypeW` / `GetVolumeInformationW` on Windows).
- **Resilient header-only fallback scanner**: Walks extensionless ISO-9660/local trees stopping strictly before `PixelData`, correctly handling undefined-length sequences (`SQ`, `0xFFFF_FFFF`), nested items, and series ordering via `ImagePositionPatient` (IPP) / `ImageOrientationPatient` (IOP) normal projection when `SliceLocation` is omitted.
- **Zero-copy pure-Rust pixel decoding with `HighBit` support**: Fast path for uncompressed monochrome studies preserving non-standard `HighBit` bit-shifts (e.g., MSB-aligned 12-bit in 16-bit), alongside pure-Rust codecs via `dicom-pixeldata` (JPEG, JPEG 2000 via `openjp2`, RLE, Deflate).
- **Optical-drive-aware preemptive I/O scheduler**: Strictly sequential single-thread reads on optical CD/DVD drives to prevent 80–150 ms seek thrashing, multi-worker parallel reads on SSD/NVMe, Rayon CPU decode overlap, and immediate preemption when switching series or scrubbing slices.
- **Bounded LRU RAM cache**: Thread-safe `SliceCache` (1.5 GiB default) with exact byte accounting for instant scrubbing and smooth Cine playback.
- **Launcher center preview thumbnails**: Background generation of representative mid-series preview thumbnails directly inside the Launcher series picker before committing to a full series load (2 previews on optical media, 3 on local folders).
- **3-Plane MPR Reconstruction (`M`)**: Pure-Rust contiguous 3D `f32` volume builder with interactive **Axial**, **Coronal**, and **Sagittal** orthogonal views, synchronized color-coded crosshairs (blue/emerald/amber), and physical voxel spacing (`PixelSpacing` + median Z-delta).
- **GPU Window/Level renderer (`wgpu` `R32Float`)**: Real-time multi-pane (`1×1`, `1×2`, `2×2`) diagnostic workspace with synchronized slice scrolling, CT presets (`1`–`5`), Auto W/L (`0`), grayscale invert (`I`), and CPU fallback.
- **Dynamic Window/Level sliders**: Smooth custom sliders in the `WL/WW` popover adapting cleanly to both CT Hounsfield Unit ranges and MR/CR/US dynamic ranges.
- **Viewport-only screenshot export**: Captures only the right diagnostic viewport region (excluding toolbar/sidebar UI) and saves to PNG via a native OS save dialog.
- **Cross-platform packaging & CI**: Ad-hoc signed macOS `.app` bundle (`SpeedyPACS-macOS-arm64.zip`), standalone statically-linked-libgcc Windows GUI binary (`SpeedyPACS-Windows-x64.exe`), SHA-256 checksums, and GitHub Actions CI (`macos-latest`, `windows-latest`).

### Verified Release Benchmarks
Dataset: synthetic 72-slice DICOM CD phantom (`24.82 MB` on disk → `49.5 MB` decoded `f32` in cache; CT Scout, 40-slice CT Chest, 30-slice MR Brain; release build):
- `DICOMDIR` fast-path index: **1.09 ms**
- Header-only fallback scan: **1.04 ms** (SSD parallel) / **1.88 ms** (optical sequential)
- First-slice decode latency: **1.39 ms** (SSD parallel) / **2.95 ms** (optical sequential + Rayon)
- Full 72-slice pipeline throughput: **1,732.2 MB/s** (`14.32 ms`, SSD parallel) / **1,103.0 MB/s** (`22.49 ms`, optical sequential) — **>300× faster than a 24× CD-ROM (~3.6 MB/s)**, keeping CPU decode completely hidden behind optical I/O.

### Known Notes
- Release binaries are community builds without Apple notarization or Windows EV code signing; see [`SECURITY.md`](./SECURITY.md) for first-launch instructions.
- SpeedyPACS is **not** a certified medical device (not CE/FDA cleared) and must not be used for primary clinical diagnosis.
