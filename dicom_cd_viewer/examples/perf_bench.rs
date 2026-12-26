//! Rigorous release-mode benchmark and profiling harness for SpeedyPACS.
//!
//! Designed to satisfy every check in `benchmark-checklist`:
//! - Deterministic 300-slice (~138 MB) synthetic hospital study (CT Scout + 250-slice CT Chest + 48-slice MR Brain)
//! - Non-trivial pixel checksums + exact slice/dimension/error counts on every measured stage (Q4, Q7)
//! - Single-iteration mode (`--run-one`) so an external driver can interleave A/B binaries (Q5)
//! - Separate non-reported breakdown mode (`--profile`) to identify exact limiters (Q1)
//!
//! Usage:
//!   cargo run --release --example perf_bench -- --generate /tmp/speedypacs_bench_300
//!   cargo run --release --example perf_bench -- --profile /tmp/speedypacs_bench_300
//!   cargo run --release --example perf_bench -- --run-one /tmp/speedypacs_bench_300

#[allow(dead_code)]
#[path = "../src/domain.rs"]
mod domain;
#[allow(dead_code)]
#[path = "../src/cd_detector.rs"]
mod cd_detector;
#[allow(dead_code)]
#[path = "../src/dicom_index.rs"]
mod dicom_index;
#[allow(dead_code)]
#[path = "../src/dicom_decode.rs"]
mod dicom_decode;
#[allow(dead_code)]
#[path = "../src/cache.rs"]
mod cache;
#[allow(dead_code)]
#[path = "../src/io_scheduler.rs"]
mod io_scheduler;
#[allow(dead_code)]
#[path = "../src/renderer.rs"]
mod renderer;
#[allow(dead_code)]
#[path = "../src/mpr.rs"]
mod mpr;

use std::collections::HashMap;
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use dicom_core::header::VR;
use dicom_core::value::{DataSetSequence, PrimitiveValue};
use dicom_core::DataElement;
use dicom_dictionary_std::{tags, uids};
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, InMemDicomObject, OpenFileOptions};
use dicom_pixeldata::PixelDecoder;

use crate::cache::SliceCache;
use crate::domain::{DecodedSlice, IndexResult, LoadEvent, MediaKind, SliceKey};
use crate::io_scheduler::StudyLoader;
use crate::mpr::MprVolume;

const PATIENT_NAME: &str = "ROSSI^MARIO";
const PATIENT_ID: &str = "SP-BENCH-300";
const STUDY_UID: &str = "1.2.826.0.1.3680043.10.9100.1";
const STUDY_DESC: &str = "TC TORACE HD + RM ENCEFALO BENCH";
const STUDY_DATE: &str = "20261226";

const SERIES_SCOUT_UID: &str = "1.2.826.0.1.3680043.10.9100.1.1";
const SERIES_CHEST_UID: &str = "1.2.826.0.1.3680043.10.9100.1.2";
const SERIES_BRAIN_UID: &str = "1.2.826.0.1.3680043.10.9100.1.3";

const SCOUT_SLICES: usize = 2;
const CHEST_SLICES: usize = 250;
const BRAIN_SLICES: usize = 48;
const TOTAL_SLICES: usize = SCOUT_SLICES + CHEST_SLICES + BRAIN_SLICES;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        bail!(
            "Usage:\n  perf_bench --generate <dir>\n  perf_bench --profile <dir>\n  perf_bench --run-one <dir>"
        );
    }

    let mode = args[0].as_str();
    let dir = PathBuf::from(&args[1]);

    match mode {
        "--generate" => {
            let t0 = Instant::now();
            let bytes = generate_bench_dataset(&dir)?;
            println!(
                "Generated {} slices ({:.2} MB) at {} in {:.1} ms",
                TOTAL_SLICES,
                bytes as f64 / (1024.0 * 1024.0),
                dir.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        "--profile" => {
            run_profile_breakdown(&dir)?;
        }
        "--run-one" => {
            run_one_measurement(&dir)?;
        }
        other => bail!("Unknown mode: {other}"),
    }

    Ok(())
}

/// Deterministic, non-trivial checksum over a slice's pixel buffer so no work can be elided.
#[inline]
fn slice_checksum(slice: &DecodedSlice) -> u64 {
    let px = &slice.pixels;
    if px.is_empty() {
        return 0;
    }
    let mut acc: u64 = ((slice.width as u64) << 32) ^ (slice.height as u64);
    acc ^= slice.min_val.to_bits() as u64;
    acc = acc.rotate_left(11) ^ (slice.max_val.to_bits() as u64);
    // Stride-sample 1024 deterministic points + first/last to verify pixel content without dominating runtime
    let step = (px.len() / 1024).max(1);
    let mut i = 0;
    while i < px.len() {
        acc = acc
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(px[i].to_bits() as u64);
        i += step;
    }
    acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(px[px.len() - 1].to_bits() as u64);
    acc
}

fn run_one_measurement(root: &Path) -> Result<()> {
    anyhow::ensure!(root.is_dir(), "Benchmark dataset missing at {}", root.display());

    // Warm up rayon threadpool before timing so lazy pool init doesn't distort run 1 vs run N.
    let _warm: usize = rayon::broadcast(|ctx| ctx.index()).into_iter().sum();
    black_box(_warm);

    // ------------------------------------------------------------------
    // [1] DICOMDIR fast-path indexing (300 slices, 3 series)
    // ------------------------------------------------------------------
    let t0 = Instant::now();
    let dir_index = dicom_index::index_directory(root, MediaKind::OpticalCdDvd)?;
    let dicomdir_ms = t0.elapsed().as_secs_f64() * 1000.0;
    anyhow::ensure!(dir_index.used_dicomdir, "Expected DICOMDIR fast path");
    anyhow::ensure!(dir_index.total_slices() == TOTAL_SLICES);
    anyhow::ensure!(dir_index.warnings.is_empty(), "Warnings: {:?}", dir_index.warnings);

    // ------------------------------------------------------------------
    // [2a] Header-only fallback indexing (Sequential CD mode, no DICOMDIR)
    // ------------------------------------------------------------------
    let dicom_subdir = root.join("DICOM");
    let t1 = Instant::now();
    let fb_seq = dicom_index::index_directory(&dicom_subdir, MediaKind::OpticalCdDvd)?;
    let fb_seq_ms = t1.elapsed().as_secs_f64() * 1000.0;
    anyhow::ensure!(!fb_seq.used_dicomdir);
    anyhow::ensure!(fb_seq.total_slices() == TOTAL_SLICES);
    anyhow::ensure!(fb_seq.warnings.is_empty(), "Warnings: {:?}", fb_seq.warnings);

    // ------------------------------------------------------------------
    // [2b] Header-only fallback indexing (Parallel SSD mode, no DICOMDIR)
    // ------------------------------------------------------------------
    let t2 = Instant::now();
    let fb_par = dicom_index::index_directory(&dicom_subdir, MediaKind::LocalDirectory)?;
    let fb_par_ms = t2.elapsed().as_secs_f64() * 1000.0;
    anyhow::ensure!(!fb_par.used_dicomdir);
    anyhow::ensure!(fb_par.total_slices() == TOTAL_SLICES);
    anyhow::ensure!(fb_par.warnings.is_empty(), "Warnings: {:?}", fb_par.warnings);

    // ------------------------------------------------------------------
    // [3] Microbenchmark: single-thread decode_dicom_bytes on 50 CT 512x512 slices
    // ------------------------------------------------------------------
    let chest = dir_index
        .find_series(SERIES_CHEST_UID)
        .context("missing chest series")?;
    let sample_raw: Vec<Vec<u8>> = chest.slices[..50]
        .iter()
        .map(|s| std::fs::read(&s.full_path))
        .collect::<std::io::Result<_>>()?;
    let sample_bytes: usize = sample_raw.iter().map(|b| b.len()).sum();

    let t3 = Instant::now();
    let mut decode_checksum: u64 = 0;
    let mut decode_pixels: usize = 0;
    for raw in &sample_raw {
        let slice = dicom_decode::decode_dicom_bytes(black_box(raw.as_slice()))?;
        decode_pixels += slice.pixels.len();
        decode_checksum ^= slice_checksum(&slice);
    }
    let decode_50_ms = t3.elapsed().as_secs_f64() * 1000.0;
    anyhow::ensure!(decode_pixels == 50 * 512 * 512);
    let decode_single_us = (decode_50_ms * 1000.0) / 50.0;
    let decode_mbs = (sample_bytes as f64 / (1024.0 * 1024.0)) / (decode_50_ms / 1000.0);

    // ------------------------------------------------------------------
    // [4] End-to-End StudyLoader: Optical Sequential + Rayon (300 slices)
    // ------------------------------------------------------------------
    let opt = bench_study_loader(&dir_index)?;

    // ------------------------------------------------------------------
    // [5] End-to-End StudyLoader: Local SSD Parallel (300 slices)
    // ------------------------------------------------------------------
    let mut ssd_index = dir_index.clone();
    ssd_index.media_kind = MediaKind::LocalDirectory;
    let ssd = bench_study_loader(&ssd_index)?;
    anyhow::ensure!(
        opt.checksum == ssd.checksum,
        "Checksum mismatch between Optical ({:#x}) and SSD ({:#x})",
        opt.checksum,
        ssd.checksum
    );

    // ------------------------------------------------------------------
    // [6] MPR 3D Volume Build (250 x 512x512 CT = 250 MB) + Slicing
    // ------------------------------------------------------------------
    let chest_slices: Vec<Arc<DecodedSlice>> = (0..CHEST_SLICES)
        .map(|i| {
            ssd.cache
                .get(&SliceKey::new(SERIES_CHEST_UID, i))
                .context("missing chest slice in cache")
        })
        .collect::<Result<_>>()?;
    let fallback_locs: Vec<Option<f32>> = chest.slices.iter().map(|s| s.slice_location).collect();

    let t6 = Instant::now();
    let volume = MprVolume::from_slices(SERIES_CHEST_UID.to_string(), &chest_slices, &fallback_locs)
        .map_err(|e| anyhow::anyhow!(e))?;
    let mpr_build_ms = t6.elapsed().as_secs_f64() * 1000.0;
    anyhow::ensure!((volume.width, volume.height, volume.depth) == (512, 512, CHEST_SLICES));

    // Extract 16 Axial, 16 Coronal, 16 Sagittal planes across the volume
    let t_ax = Instant::now();
    let mut mpr_checksum: u64 = 0;
    for i in 0..16 {
        let z = (i * volume.depth) / 16;
        let s = volume.extract_axial(black_box(z));
        mpr_checksum ^= slice_checksum(&s);
    }
    let mpr_axial_ms = (t_ax.elapsed().as_secs_f64() * 1000.0) / 16.0;

    let t_cor = Instant::now();
    for i in 0..16 {
        let y = (i * volume.height) / 16;
        let s = volume.extract_coronal(black_box(y));
        mpr_checksum ^= slice_checksum(&s);
    }
    let mpr_coronal_ms = (t_cor.elapsed().as_secs_f64() * 1000.0) / 16.0;

    let t_sag = Instant::now();
    for i in 0..16 {
        let x = (i * volume.width) / 16;
        let s = volume.extract_sagittal(black_box(x));
        mpr_checksum ^= slice_checksum(&s);
    }
    let mpr_sagittal_ms = (t_sag.elapsed().as_secs_f64() * 1000.0) / 16.0;

    // Emit single structured tab-separated metrics line for automated A/B aggregation
    println!(
        "METRIC dicomdir_ms={:.3} fb_seq_ms={:.3} fb_par_ms={:.3} decode_50_ms={:.3} decode_us={:.1} decode_mbs={:.1} opt_first_ms={:.3} opt_active_ms={:.3} opt_total_ms={:.3} opt_mbs={:.1} ssd_first_ms={:.3} ssd_active_ms={:.3} ssd_total_ms={:.3} ssd_mbs={:.1} mpr_build_ms={:.3} mpr_ax_ms={:.3} mpr_cor_ms={:.3} mpr_sag_ms={:.3} errors={} slices={} bytes={} cksum_dec={:#018x} cksum_all={:#018x} cksum_mpr={:#018x}",
        dicomdir_ms,
        fb_seq_ms,
        fb_par_ms,
        decode_50_ms,
        decode_single_us,
        decode_mbs,
        opt.first_ms,
        opt.active_ms,
        opt.total_ms,
        opt.throughput_mbs,
        ssd.first_ms,
        ssd.active_ms,
        ssd.total_ms,
        ssd.throughput_mbs,
        mpr_build_ms,
        mpr_axial_ms,
        mpr_coronal_ms,
        mpr_sagittal_ms,
        opt.errors + ssd.errors,
        ssd.loaded,
        ssd.bytes_read,
        decode_checksum,
        ssd.checksum,
        mpr_checksum,
    );

    Ok(())
}

struct LoaderBenchOut {
    first_ms: f64,
    active_ms: f64,
    total_ms: f64,
    throughput_mbs: f64,
    loaded: usize,
    errors: u64,
    bytes_read: u64,
    checksum: u64,
    cache: Arc<SliceCache>,
}

fn bench_study_loader(index: &IndexResult) -> Result<LoaderBenchOut> {
    let cache = Arc::new(SliceCache::new(1536 * 1024 * 1024));
    let loader = StudyLoader::start(index, Arc::clone(&cache), None);

    // Verify idle-before-selection invariant
    std::thread::sleep(Duration::from_millis(5));
    anyhow::ensure!(loader.stats().files_read == 0, "Loader must be idle before selection");

    let start = Instant::now();
    loader.prioritize_series(SERIES_CHEST_UID, 0);

    let total_expected = index.total_slices();
    let mut first_slice_us: Option<u128> = None;
    let mut chest_complete_us: Option<u128> = None;
    let mut loaded_total = 0usize;
    let mut progress_by_series: HashMap<String, usize> = HashMap::new();
    let mut checksum: u64 = 0;

    let deadline = Instant::now() + Duration::from_secs(60);
    while loaded_total < total_expected && Instant::now() < deadline {
        let events = loader.drain_events();
        if events.is_empty() {
            // Avoid macOS sleep(250us) coalescing spikes; yield so workers get full CPU
            std::thread::yield_now();
            continue;
        }
        for evt in events {
            match evt {
                LoadEvent::SliceReady {
                    series_uid,
                    slice_index,
                    slice,
                } => {
                    loaded_total += 1;
                    if first_slice_us.is_none()
                        && series_uid == SERIES_CHEST_UID
                        && slice_index == 0
                    {
                        first_slice_us = Some(start.elapsed().as_micros());
                    }
                    checksum ^= slice_checksum(&slice).rotate_left((slice_index as u32) & 63);
                    let count = progress_by_series.entry(series_uid.clone()).or_insert(0);
                    *count += 1;
                    if chest_complete_us.is_none()
                        && series_uid == SERIES_CHEST_UID
                        && *count == CHEST_SLICES
                    {
                        chest_complete_us = Some(start.elapsed().as_micros());
                    }
                }
                LoadEvent::SliceFailed {
                    series_uid,
                    slice_index,
                    error,
                } => {
                    bail!("Slice failed: {series_uid}[{slice_index}]: {error}");
                }
                LoadEvent::SeriesProgress { .. } | LoadEvent::StatsUpdated(_) => {}
            }
        }
    }

    let all_done_us = start.elapsed().as_micros();
    let stats = loader.stats();
    loader.shutdown();

    anyhow::ensure!(
        loaded_total == total_expected,
        "Expected {total_expected} slices, got {loaded_total}"
    );
    anyhow::ensure!(cache.len() == total_expected);
    anyhow::ensure!(stats.decode_errors == 0);
    anyhow::ensure!(cache.contains(&SliceKey::new(SERIES_CHEST_UID, 0)));
    anyhow::ensure!(cache.contains(&SliceKey::new(SERIES_BRAIN_UID, BRAIN_SLICES - 1)));

    let first_ms = first_slice_us.unwrap_or(0) as f64 / 1000.0;
    let active_ms = chest_complete_us.unwrap_or(0) as f64 / 1000.0;
    let total_ms = all_done_us as f64 / 1000.0;
    let throughput_mbs =
        (stats.bytes_read as f64 / (1024.0 * 1024.0)) / (total_ms / 1000.0).max(1e-9);

    Ok(LoaderBenchOut {
        first_ms,
        active_ms,
        total_ms,
        throughput_mbs,
        loaded: loaded_total,
        errors: stats.decode_errors,
        bytes_read: stats.bytes_read,
        checksum,
        cache,
    })
}

/// Non-reported breakdown run (benchmark-checklist Q1) to pinpoint exact limiters.
fn run_profile_breakdown(root: &Path) -> Result<()> {
    println!("=== SpeedyPACS Limiter Breakdown Profile (NON-REPORTED) ===");
    println!("Dataset: {} ({TOTAL_SLICES} slices)", root.display());

    // 1. DICOMDIR stage breakdown
    let dicomdir_path = root.join("DICOMDIR");
    let t = Instant::now();
    let obj: DefaultDicomObject = dicom_object::open_file(&dicomdir_path)?;
    let parse_dir_ms = t.elapsed().as_secs_f64() * 1000.0;
    let item_count = obj.element(tags::DIRECTORY_RECORD_SEQUENCE)?.items().map(|s| s.len()).unwrap_or(0);
    let t = Instant::now();
    let dir_index = dicom_index::index_directory(root, MediaKind::OpticalCdDvd)?;
    let total_dir_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[DICOMDIR] total={:.2} ms | open_file(DICOMDIR)={:.2} ms ({:.0}%) | resolve+group={:.2} ms | records={}",
        total_dir_ms,
        parse_dir_ms,
        (parse_dir_ms / total_dir_ms) * 100.0,
        (total_dir_ms - parse_dir_ms).max(0.0),
        item_count
    );

    // 2. Fallback header scan breakdown (sequential on DICOM/)
    let dicom_subdir = root.join("DICOM");
    let t = Instant::now();
    let paths: Vec<PathBuf> = walkdir::WalkDir::new(&dicom_subdir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    let walk_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let mut header_count = 0usize;
    for p in &paths {
        let h = OpenFileOptions::new()
            .read_until(tags::PIXEL_DATA)
            .open_file(p)?;
        black_box(h);
        header_count += 1;
    }
    let open_headers_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Fallback seq] walkdir={:.2} ms | read_until(PIXEL_DATA) x{} = {:.2} ms ({:.1} us/file)",
        walk_ms,
        header_count,
        open_headers_ms,
        (open_headers_ms * 1000.0) / header_count as f64
    );

    // 3. Single-slice decode breakdown (50 CT 512x512 slices, single-threaded)
    let chest = dir_index.find_series(SERIES_CHEST_UID).unwrap();
    let t_read = Instant::now();
    let raws: Vec<Vec<u8>> = chest.slices[..50]
        .iter()
        .map(|s| std::fs::read(&s.full_path))
        .collect::<std::io::Result<_>>()?;
    let read_50_ms = t_read.elapsed().as_secs_f64() * 1000.0;

    let mut parse_ns = 0u128;
    let mut dec_pix_ns = 0u128;
    let mut to_vec_ns = 0u128;
    let mut minmax_ns = 0u128;
    let mut arc_ns = 0u128;

    for raw in &raws {
        let t = Instant::now();
        let obj: DefaultDicomObject = dicom_object::from_reader(Cursor::new(raw.as_slice()))?;
        parse_ns += t.elapsed().as_nanos();

        let t = Instant::now();
        let decoded = obj.decode_pixel_data()?;
        dec_pix_ns += t.elapsed().as_nanos();

        let t = Instant::now();
        let vec_f32: Vec<f32> = decoded.to_vec_frame::<f32>(0)?;
        to_vec_ns += t.elapsed().as_nanos();

        let t = Instant::now();
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &p in &vec_f32 {
            if p.is_finite() {
                if p < mn { mn = p; }
                if p > mx { mx = p; }
            }
        }
        black_box((mn, mx));
        minmax_ns += t.elapsed().as_nanos();

        let t = Instant::now();
        let arc_px: Arc<[f32]> = Arc::from(vec_f32);
        black_box(arc_px);
        arc_ns += t.elapsed().as_nanos();
    }

    let total_dec_ns = (parse_ns + dec_pix_ns + to_vec_ns + minmax_ns + arc_ns) as f64;
    println!(
        "[Decode 50x 512x512 CT] fs::read={:.2} ms | total_decode={:.2} ms ({:.1} us/slice):",
        read_50_ms,
        total_dec_ns / 1e6,
        total_dec_ns / 50e3
    );
    println!(
        "   from_reader (tags+PixelData copy): {:>6.2} ms ({:>4.1}%)",
        parse_ns as f64 / 1e6,
        (parse_ns as f64 / total_dec_ns) * 100.0
    );
    println!(
        "   decode_pixel_data():               {:>6.2} ms ({:>4.1}%)",
        dec_pix_ns as f64 / 1e6,
        (dec_pix_ns as f64 / total_dec_ns) * 100.0
    );
    println!(
        "   to_vec_frame::<f32>(0):            {:>6.2} ms ({:>4.1}%)",
        to_vec_ns as f64 / 1e6,
        (to_vec_ns as f64 / total_dec_ns) * 100.0
    );
    println!(
        "   compute_min_max():                 {:>6.2} ms ({:>4.1}%)",
        minmax_ns as f64 / 1e6,
        (minmax_ns as f64 / total_dec_ns) * 100.0
    );
    println!(
        "   Arc::from(Vec<f32>) copy:          {:>6.2} ms ({:>4.1}%)",
        arc_ns as f64 / 1e6,
        (arc_ns as f64 / total_dec_ns) * 100.0
    );

    // 4. Pure I/O bandwidth ceiling for all 300 slices (1 thread vs rayon)
    let all_paths: Vec<PathBuf> = dir_index
        .all_series()
        .flat_map(|s| s.slices.iter().map(|r| r.full_path.clone()))
        .collect();
    let t = Instant::now();
    let mut seq_bytes = 0usize;
    for p in &all_paths {
        seq_bytes += black_box(std::fs::read(p)?).len();
    }
    let io_seq_ms = t.elapsed().as_secs_f64() * 1000.0;

    use rayon::prelude::*;
    let t = Instant::now();
    let par_bytes: usize = all_paths
        .par_iter()
        .map(|p| black_box(std::fs::read(p).unwrap()).len())
        .sum();
    let io_par_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Pure fs::read ceiling 300 slices ({:.1} MB)] 1-thread={:.2} ms ({:.0} MB/s) | rayon-par={:.2} ms ({:.0} MB/s)",
        seq_bytes as f64 / (1024.0 * 1024.0),
        io_seq_ms,
        (seq_bytes as f64 / (1024.0 * 1024.0)) / (io_seq_ms / 1000.0),
        io_par_ms,
        (par_bytes as f64 / (1024.0 * 1024.0)) / (io_par_ms / 1000.0),
    );

    // 5. Trace arrival timestamps of Optical StudyLoader events
    let cache = Arc::new(SliceCache::new(1536 * 1024 * 1024));
    let loader = StudyLoader::start(&dir_index, Arc::clone(&cache), None);
    std::thread::sleep(Duration::from_millis(5));
    let start = Instant::now();
    loader.prioritize_series(SERIES_CHEST_UID, 0);
    let mut arrivals: Vec<(f64, String, usize)> = Vec::new();
    while arrivals.len() < TOTAL_SLICES {
        let evts = loader.drain_events();
        if evts.is_empty() {
            std::thread::yield_now();
            continue;
        }
        let now_ms = start.elapsed().as_secs_f64() * 1000.0;
        for evt in evts {
            if let LoadEvent::SliceReady { series_uid, slice_index, .. } = evt {
                arrivals.push((now_ms, series_uid, slice_index));
            }
        }
    }
    let stats = loader.stats();
    loader.shutdown();
    println!("[Optical Arrival Trace] stats.first_slice_ms={:?}, stats.active_series_ms={:?}, total_arrivals={}", stats.first_slice_ms, stats.active_series_ms, arrivals.len());
    for (i, (ms, uid, idx)) in arrivals.iter().take(10).enumerate() {
        let tag = uid.rsplit('.').next().unwrap_or(uid);
        println!("   arrival #{:>3}: t={:>7.3} ms | series=.{} slice={}", i + 1, ms, tag, idx);
    }
    println!("   ...");
    for (i, (ms, uid, idx)) in arrivals.iter().enumerate().skip(arrivals.len().saturating_sub(5)) {
        let tag = uid.rsplit('.').next().unwrap_or(uid);
        println!("   arrival #{:>3}: t={:>7.3} ms | series=.{} slice={}", i + 1, ms, tag, idx);
    }

    Ok(())
}

// ============================================================================
// Synthetic 300-Slice Hospital Study Dataset Generator
// ============================================================================

fn generate_bench_dataset(root: &Path) -> Result<u64> {
    if root.exists() {
        std::fs::remove_dir_all(root)?;
    }
    std::fs::create_dir_all(root)?;

    // Realistic non-DICOM hospital CD clutter files (tests fallback skip filters)
    std::fs::write(root.join("README.txt"), b"Hospital DICOM Export CD\n")?;
    std::fs::write(root.join("autorun.inf"), b"[autorun]\nopen=viewer.exe\n")?;
    std::fs::write(root.join("viewer.exe"), b"MZ\x90\x00dummy windows viewer")?;
    std::fs::write(root.join("report.pdf"), b"%PDF-1.4\n%%EOF\n")?;

    let mut dir_items: Vec<InMemDicomObject> = Vec::new();
    let mut total_bytes: u64 = 0;

    let mut patient = dir_record("PATIENT");
    patient.put(DataElement::new(
        tags::PATIENT_NAME,
        VR::PN,
        PrimitiveValue::from(PATIENT_NAME),
    ));
    patient.put(DataElement::new(
        tags::PATIENT_ID,
        VR::LO,
        PrimitiveValue::from(PATIENT_ID),
    ));
    dir_items.push(patient);

    let mut study = dir_record("STUDY");
    study.put(DataElement::new(
        tags::STUDY_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(STUDY_UID),
    ));
    study.put(DataElement::new(
        tags::STUDY_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from(STUDY_DESC),
    ));
    study.put(DataElement::new(
        tags::STUDY_DATE,
        VR::DA,
        PrimitiveValue::from(STUDY_DATE),
    ));
    dir_items.push(study);

    // Precompute compact pattern buffers so generating 300 slices takes < 1s
    let scout_base = make_gradient_pattern(512, 512, 0);
    let chest_base = make_gradient_pattern(512, 512, 100);
    let brain_base = make_gradient_pattern(256, 256, 200);

    // Series 1: Scout (2 x 512x512)
    dir_items.push(series_record(SERIES_SCOUT_UID, 1, "SCOUT AP/LAT", "CT"));
    for idx in 0..SCOUT_SLICES {
        let num = (idx + 1) as i32;
        let loc = idx as f32 * 90.0;
        let sop = format!("{SERIES_SCOUT_UID}.{num}");
        let rel = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00001".to_string(),
            format!("IM{:05}", num),
        ];
        let full = rel.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let mut px = scout_base.clone();
        px[0] = (1024 + idx * 17) as u16;
        total_bytes += write_slice(
            &full,
            uids::CT_IMAGE_STORAGE,
            &sop,
            SERIES_SCOUT_UID,
            1,
            "SCOUT AP/LAT",
            "CT",
            num,
            loc,
            512,
            512,
            "1",
            "-1024",
            "1200",
            "-100",
            "0.75\\0.75",
            &px,
        )?;
        dir_items.push(image_record(&rel, num, loc));
    }

    // Series 2: Chest Axial (250 x 512x512)
    dir_items.push(series_record(SERIES_CHEST_UID, 2, "TORACE 1.25MM AXIAL", "CT"));
    for idx in 0..CHEST_SLICES {
        let num = (idx + 1) as i32;
        let loc = -300.0 + idx as f32 * 1.25;
        let sop = format!("{SERIES_CHEST_UID}.{num}");
        let rel = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00002".to_string(),
            format!("IM{:05}", num),
        ];
        let full = rel.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let mut px = chest_base.clone();
        // Vary several pixels per slice so every slice has distinct HU data & checksum
        let delta = (idx as u16).wrapping_mul(13) & 1023;
        px[0] = (200 + delta).min(4095);
        px[512 * 256 + 256] = (1024 + delta).min(4095);
        px[512 * 512 - 1] = (500 + delta).min(4095);
        total_bytes += write_slice(
            &full,
            uids::CT_IMAGE_STORAGE,
            &sop,
            SERIES_CHEST_UID,
            2,
            "TORACE 1.25MM AXIAL",
            "CT",
            num,
            loc,
            512,
            512,
            "1",
            "-1024",
            "400\\1500",
            "40\\-600",
            "0.68\\0.68",
            &px,
        )?;
        dir_items.push(image_record(&rel, num, loc));
    }

    // Series 3: MR Brain (48 x 256x256)
    dir_items.push(series_record(SERIES_BRAIN_UID, 3, "ENCEFALO T1 AXIAL", "MR"));
    for idx in 0..BRAIN_SLICES {
        let num = (idx + 1) as i32;
        let loc = -60.0 + idx as f32 * 2.5;
        let sop = format!("{SERIES_BRAIN_UID}.{num}");
        let rel = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00003".to_string(),
            format!("IM{:05}", num),
        ];
        let full = rel.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let mut px = brain_base.clone();
        let delta = (idx as u16).wrapping_mul(19) & 511;
        px[0] = (100 + delta).min(4095);
        px[256 * 128 + 128] = (600 + delta).min(4095);
        total_bytes += write_slice(
            &full,
            uids::MR_IMAGE_STORAGE,
            &sop,
            SERIES_BRAIN_UID,
            3,
            "ENCEFALO T1 AXIAL",
            "MR",
            num,
            loc,
            256,
            256,
            "1",
            "0",
            "800",
            "400",
            "0.90\\0.90",
            &px,
        )?;
        dir_items.push(image_record(&rel, num, loc));
    }

    // Write DICOMDIR
    let dicomdir_path = root.join("DICOMDIR");
    let mut dir_obj = InMemDicomObject::new_empty();
    dir_obj.put(DataElement::new(
        tags::DIRECTORY_RECORD_SEQUENCE,
        VR::SQ,
        DataSetSequence::from(dir_items),
    ));
    let dir_meta = FileMetaTableBuilder::new()
        .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(uids::MEDIA_STORAGE_DIRECTORY_STORAGE)
        .media_storage_sop_instance_uid("1.2.826.0.1.3680043.10.9100.0");
    dir_obj
        .with_meta(dir_meta)?
        .write_to_file(&dicomdir_path)?;
    total_bytes += std::fs::metadata(&dicomdir_path)?.len();

    Ok(total_bytes)
}

fn make_gradient_pattern(w: usize, h: usize, seed: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 5 + y * 3 + seed) % 3200) as u16;
            out.push(v);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_slice(
    path: &Path,
    sop_class: &str,
    sop_uid: &str,
    series_uid: &str,
    series_num: i32,
    series_desc: &str,
    modality: &str,
    instance_num: i32,
    slice_loc: f32,
    rows: u16,
    cols: u16,
    slope: &str,
    intercept: &str,
    ww: &str,
    wc: &str,
    spacing: &str,
    pixels_u16: &[u16],
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut obj = InMemDicomObject::new_empty();
    obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from(sop_class)));
    obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from(sop_uid)));
    obj.put(DataElement::new(tags::PATIENT_NAME, VR::PN, PrimitiveValue::from(PATIENT_NAME)));
    obj.put(DataElement::new(tags::PATIENT_ID, VR::LO, PrimitiveValue::from(PATIENT_ID)));
    obj.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from(STUDY_UID)));
    obj.put(DataElement::new(tags::STUDY_DESCRIPTION, VR::LO, PrimitiveValue::from(STUDY_DESC)));
    obj.put(DataElement::new(tags::STUDY_DATE, VR::DA, PrimitiveValue::from(STUDY_DATE)));
    obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from(series_uid)));
    obj.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from(series_num.to_string())));
    obj.put(DataElement::new(tags::SERIES_DESCRIPTION, VR::LO, PrimitiveValue::from(series_desc)));
    obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from(modality)));
    obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from(instance_num.to_string())));
    obj.put(DataElement::new(tags::SLICE_LOCATION, VR::DS, PrimitiveValue::from(format!("{slice_loc:.2}"))));
    obj.put(DataElement::new(tags::PIXEL_SPACING, VR::DS, PrimitiveValue::from(spacing)));
    obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
    obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, PrimitiveValue::from("MONOCHROME2")));
    obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(rows)));
    obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(cols)));
    obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
    obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
    obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
    obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
    obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, PrimitiveValue::from(slope)));
    obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, PrimitiveValue::from(intercept)));
    obj.put(DataElement::new(tags::WINDOW_WIDTH, VR::DS, PrimitiveValue::from(ww)));
    obj.put(DataElement::new(tags::WINDOW_CENTER, VR::DS, PrimitiveValue::from(wc)));

    let mut pixel_bytes = Vec::with_capacity(pixels_u16.len() * 2);
    for &px in pixels_u16 {
        pixel_bytes.extend_from_slice(&px.to_le_bytes());
    }
    obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(pixel_bytes)));

    let file_meta = FileMetaTableBuilder::new()
        .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(sop_class)
        .media_storage_sop_instance_uid(sop_uid);
    obj.with_meta(file_meta)?.write_to_file(path)?;
    Ok(std::fs::metadata(path)?.len())
}

fn dir_record(record_type: &str) -> InMemDicomObject {
    let mut rec = InMemDicomObject::new_empty();
    rec.put(DataElement::new(tags::RECORD_IN_USE_FLAG, VR::US, PrimitiveValue::from(0xFFFFu16)));
    rec.put(DataElement::new(tags::DIRECTORY_RECORD_TYPE, VR::CS, PrimitiveValue::from(record_type)));
    rec
}

fn series_record(uid: &str, num: i32, desc: &str, modality: &str) -> InMemDicomObject {
    let mut rec = dir_record("SERIES");
    rec.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from(uid)));
    rec.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from(num.to_string())));
    rec.put(DataElement::new(tags::SERIES_DESCRIPTION, VR::LO, PrimitiveValue::from(desc)));
    rec.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from(modality)));
    rec
}

fn image_record(rel_parts: &[String], instance_num: i32, slice_loc: f32) -> InMemDicomObject {
    let mut rec = dir_record("IMAGE");
    rec.put(DataElement::new(
        tags::REFERENCED_FILE_ID,
        VR::CS,
        PrimitiveValue::Strs(rel_parts.iter().cloned().collect()),
    ));
    rec.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from(instance_num.to_string())));
    rec.put(DataElement::new(tags::SLICE_LOCATION, VR::DS, PrimitiveValue::from(format!("{slice_loc:.2}"))));
    rec
}
