//! Preemptive priority optical/SSD I/O scheduler and dedicated CPU decode pipeline.
//!
//! Starts completely idle so an optical CD/DVD drive head is never wasted on an
//! unwanted series before the user chooses what to view. Once a series is requested,
//! slices are scheduled strictly in this order:
//! 1. Tier 0: `target_slice` of `active_series` (immediate first image)
//! 2. Tier 1: ±5 halo around `target_slice` (`+1, -1, +2, -2, ..., +5, -5`)
//! 3. Tier 2: remaining unloaded slices of `active_series` in sequential index order
//! 4. Tier 3: remaining unloaded slices of all other series in sequential order
//!
//! On optical media (`prefer_sequential_io() == true`), a single dedicated I/O thread
//! reads raw bytes sequentially and immediately hands them off over a bounded FIFO
//! channel to dedicated CPU decode workers, avoiding nested-`rayon` priority inversion
//! and capping memory spikes. On SSD/NVMe media, up to 4 concurrent workers pull from
//! the exact same priority scheduler.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use log::{debug, warn};

use crate::cache::SliceCache;
use crate::dicom_decode::decode_dicom_bytes;
use crate::domain::{IndexResult, IoStats, LoadEvent, SeriesLoadProgress, SliceKey};

/// Halo radius around the active target slice scheduled immediately after Tier 0.
const HALO_RADIUS: usize = 5;

/// Maximum number of in-flight CPU decode jobs on the optical streaming path.
const MAX_IN_FLIGHT_DECODES: usize = 16;

/// Upper bound on concurrent workers (matches P-core count on hybrid CPUs and avoids
/// OS VM-lock contention on large slice allocations).
const MAX_WORKER_COUNT: usize = 4;

#[inline]
fn parallel_worker_count(total_slices: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    cores.clamp(2, MAX_WORKER_COUNT).min(total_slices.max(1))
}

/// Reads a file into a reusable `Vec<u8>` buffer to avoid repeated large (>128 KB)
/// OS `mmap`/`munmap` allocations and TLB shootdowns across slices.
///
/// Reserves `len + 1` bytes (matching `std::fs::read`) so `read_to_end`'s trailing
/// EOF `read()` probe never triggers a spurious 2x buffer reallocation.
fn read_file_reusing_buf(path: &Path, buf: &mut Vec<u8>) -> std::io::Result<()> {
    const MAX_PREALLOC_BYTES: usize = 256 * 1024 * 1024;
    buf.clear();
    let mut file = File::open(path)?;
    if let Ok(meta) = file.metadata() {
        let len = (meta.len() as usize).min(MAX_PREALLOC_BYTES);
        let needed = len.saturating_add(1);
        if buf.capacity() < needed {
            let _ = buf.try_reserve(needed - buf.len());
        }
    }
    file.read_to_end(buf)?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceState {
    Pending,
    InFlight,
    Loaded,
    Failed,
}

struct SeriesPlan {
    series_uid: String,
    paths: Vec<PathBuf>,
    states: Vec<SliceState>,
    /// Amortized O(1) cursor tracking the lowest index that may still be `Pending`.
    next_pending: usize,
    loaded: usize,
    failed: usize,
}

impl SeriesPlan {
    fn progress(&self) -> SeriesLoadProgress {
        SeriesLoadProgress {
            loaded: self.loaded,
            total: self.paths.len(),
            failed: self.failed,
        }
    }

    fn is_complete(&self) -> bool {
        self.loaded.saturating_add(self.failed) >= self.paths.len()
    }

    /// Returns the first `Pending` slice index in sequential order in amortized O(1) time.
    fn find_next_pending(&mut self) -> Option<usize> {
        let len = self.states.len();
        while self.next_pending < len && self.states[self.next_pending] != SliceState::Pending {
            self.next_pending += 1;
        }
        if self.next_pending < len {
            Some(self.next_pending)
        } else {
            None
        }
    }
}

struct SchedulerState {
    series: Vec<SeriesPlan>,
    series_lookup: HashMap<String, usize>,
    active_series: Option<usize>,
    target_slice: usize,
    shutdown: bool,
    stats: IoStats,
    first_request_at: Option<Instant>,
    active_series_started_at: Option<Instant>,
    active_series_reported_complete: bool,
}

#[derive(Debug, Clone)]
struct SliceJob {
    series_idx: usize,
    slice_idx: usize,
    series_uid: String,
    path: PathBuf,
}

impl SchedulerState {
    fn from_index(index: &IndexResult) -> Self {
        let mut series = Vec::new();
        let mut series_lookup = HashMap::new();

        for summary in index.all_series() {
            let idx = series.len();
            let paths: Vec<PathBuf> = summary.slices.iter().map(|s| s.full_path.clone()).collect();
            let states = vec![SliceState::Pending; paths.len()];
            series_lookup.insert(summary.series_uid.clone(), idx);
            series.push(SeriesPlan {
                series_uid: summary.series_uid.clone(),
                paths,
                states,
                next_pending: 0,
                loaded: 0,
                failed: 0,
            });
        }

        Self {
            series,
            series_lookup,
            active_series: None,
            target_slice: 0,
            shutdown: false,
            stats: IoStats::default(),
            first_request_at: None,
            active_series_started_at: None,
            active_series_reported_complete: false,
        }
    }

    fn elapsed_since_start(&self) -> u64 {
        self.first_request_at
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(self.stats.elapsed_ms)
    }

    /// Selects the highest-priority `Pending` slice according to Tier 0 -> 1 -> 2 -> 3.
    fn pick_next_job(&mut self) -> Option<SliceJob> {
        let active_idx = self.active_series?;
        let target = self.target_slice;

        if let Some(plan) = self.series.get_mut(active_idx) {
            let len = plan.paths.len();
            if len > 0 {
                let clamped_target = target.min(len - 1);

                // Tier 0: active target slice.
                if plan.states[clamped_target] == SliceState::Pending {
                    return Some(self.claim_job(active_idx, clamped_target));
                }

                // Tier 1: ±HALO_RADIUS halo (+1, -1, +2, -2, ..., +5, -5).
                for offset in 1..=HALO_RADIUS {
                    if let Some(next_idx) = clamped_target.checked_add(offset) {
                        if next_idx < len && plan.states[next_idx] == SliceState::Pending {
                            return Some(self.claim_job(active_idx, next_idx));
                        }
                    }
                    if let Some(prev_idx) = clamped_target.checked_sub(offset) {
                        if plan.states[prev_idx] == SliceState::Pending {
                            return Some(self.claim_job(active_idx, prev_idx));
                        }
                    }
                }

                // Tier 2: remaining slices of active series in sequential order.
                if let Some(slice_idx) = plan.find_next_pending() {
                    return Some(self.claim_job(active_idx, slice_idx));
                }
            }
        }

        // Tier 3: remaining slices of all other series in sequential order.
        for s_idx in 0..self.series.len() {
            if s_idx == active_idx {
                continue;
            }
            if let Some(slice_idx) = self.series[s_idx].find_next_pending() {
                return Some(self.claim_job(s_idx, slice_idx));
            }
        }

        None
    }

    fn claim_job(&mut self, series_idx: usize, slice_idx: usize) -> SliceJob {
        let plan = &mut self.series[series_idx];
        plan.states[slice_idx] = SliceState::InFlight;
        if slice_idx == plan.next_pending {
            plan.next_pending += 1;
        }
        SliceJob {
            series_idx,
            slice_idx,
            series_uid: plan.series_uid.clone(),
            path: plan.paths[slice_idx].clone(),
        }
    }

    fn record_read(&mut self, bytes: u64) {
        self.stats.files_read = self.stats.files_read.saturating_add(1);
        self.stats.bytes_read = self.stats.bytes_read.saturating_add(bytes);
        self.stats.elapsed_ms = self.elapsed_since_start();
    }

    fn record_slice_loaded(&mut self, series_idx: usize, slice_idx: usize) -> (SeriesLoadProgress, IoStats) {
        let elapsed = self.elapsed_since_start();
        if self.stats.first_slice_ms.is_none() {
            self.stats.first_slice_ms = Some(elapsed);
        }
        self.stats.elapsed_ms = elapsed;

        let plan = &mut self.series[series_idx];
        plan.states[slice_idx] = SliceState::Loaded;
        plan.loaded = plan.loaded.saturating_add(1);
        let progress = plan.progress();
        let completed = plan.is_complete();

        if self.active_series == Some(series_idx) && completed && !self.active_series_reported_complete {
            self.active_series_reported_complete = true;
            self.stats.active_series_ms = self
                .active_series_started_at
                .map(|t| t.elapsed().as_millis() as u64);
        }

        (progress, self.stats)
    }

    fn record_slice_failed(&mut self, series_idx: usize, slice_idx: usize) -> (SeriesLoadProgress, IoStats) {
        let elapsed = self.elapsed_since_start();
        self.stats.decode_errors = self.stats.decode_errors.saturating_add(1);
        self.stats.elapsed_ms = elapsed;

        let plan = &mut self.series[series_idx];
        plan.states[slice_idx] = SliceState::Failed;
        plan.failed = plan.failed.saturating_add(1);
        let progress = plan.progress();
        let completed = plan.is_complete();

        if self.active_series == Some(series_idx) && completed && !self.active_series_reported_complete {
            self.active_series_reported_complete = true;
            self.stats.active_series_ms = self
                .active_series_started_at
                .map(|t| t.elapsed().as_millis() as u64);
        }

        (progress, self.stats)
    }
}

struct SharedScheduler {
    state: Mutex<SchedulerState>,
    condvar: Condvar,
}

impl SharedScheduler {
    fn new(index: &IndexResult) -> Self {
        Self {
            state: Mutex::new(SchedulerState::from_index(index)),
            condvar: Condvar::new(),
        }
    }
}

/// Asynchronous preemptive study loader for optical CD/DVD and SSD/NVMe media.
pub struct StudyLoader {
    shared: Arc<SharedScheduler>,
    cache: Arc<SliceCache>,
    rx_events: Receiver<LoadEvent>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl StudyLoader {
    /// Constructs a new [`StudyLoader`] from an [`IndexResult`].
    ///
    /// Background workers wait idle until [`prioritize_series`](Self::prioritize_series)
    /// or [`prioritize_slice`](Self::prioritize_slice) is called so optical media stays
    /// ready for the user's first chosen series.
    pub fn start(
        index: &IndexResult,
        cache: Arc<SliceCache>,
        repaint_ctx: Option<egui::Context>,
    ) -> Self {
        let shared = Arc::new(SharedScheduler::new(index));
        let (tx_events, rx_events) = unbounded::<LoadEvent>();
        let mut workers = Vec::new();

        let total_slices = index.total_slices();
        if total_slices > 0 {
            let decode_workers = parallel_worker_count(total_slices);
            if index.media_kind.prefer_sequential_io() {
                // Dedicated bounded FIFO decode pipeline isolates optical priority order from
                // global rayon work-stealing (preventing priority inversion even when decoding
                // JPEG frames whose decoder uses rayon internally), while recycling read buffers.
                let (tx_decode, rx_decode) = bounded::<(SliceJob, Vec<u8>)>(MAX_IN_FLIGHT_DECODES);
                let (tx_recycle, rx_recycle) = bounded::<Vec<u8>>(MAX_IN_FLIGHT_DECODES);

                let s = Arc::clone(&shared);
                let tx = tx_events.clone();
                let ctx = repaint_ctx.clone();
                let io_handle = std::thread::Builder::new()
                    .name("speedypacs-optical-io".to_string())
                    .spawn(move || optical_io_loop(s, tx_decode, rx_recycle, tx, ctx))
                    .expect("failed to spawn optical I/O thread");
                workers.push(io_handle);

                for i in 0..decode_workers {
                    let s = Arc::clone(&shared);
                    let c = Arc::clone(&cache);
                    let rx = rx_decode.clone();
                    let tx_rec = tx_recycle.clone();
                    let tx = tx_events.clone();
                    let ctx = repaint_ctx.clone();
                    let handle = std::thread::Builder::new()
                        .name(format!("speedypacs-optical-dec-{i}"))
                        .spawn(move || optical_decode_worker(s, c, rx, tx_rec, tx, ctx))
                        .expect("failed to spawn optical decode worker");
                    workers.push(handle);
                }
            } else {
                for i in 0..decode_workers {
                    let s = Arc::clone(&shared);
                    let c = Arc::clone(&cache);
                    let tx = tx_events.clone();
                    let ctx = repaint_ctx.clone();
                    let handle = std::thread::Builder::new()
                        .name(format!("speedypacs-ssd-io-{i}"))
                        .spawn(move || ssd_worker_loop(s, c, tx, ctx))
                        .expect("failed to spawn SSD worker thread");
                    workers.push(handle);
                }
            }
        }

        Self {
            shared,
            cache,
            rx_events,
            workers: Mutex::new(workers),
        }
    }

    /// Selects `series_uid` as the active series and immediately preempts subsequent
    /// reads to deliver `target_slice`, its ±5 halo, the rest of the series sequentially,
    /// and finally all other series in the background.
    pub fn prioritize_series(&self, series_uid: &str, target_slice: usize) {
        self.update_priority(series_uid, target_slice, true);
    }

    /// Immediately prioritizes `target_slice` within `series_uid` (switching the active
    /// series if `series_uid` differs from the current one).
    pub fn prioritize_slice(&self, series_uid: &str, target_slice: usize) {
        self.update_priority(series_uid, target_slice, false);
    }

    fn update_priority(&self, series_uid: &str, target_slice: usize, force_reset_timer: bool) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&series_idx) = state.series_lookup.get(series_uid) else {
            warn!("StudyLoader: requested unknown series UID '{series_uid}'");
            return;
        };

        let len = state.series[series_idx].paths.len();
        let clamped_target = if len == 0 { 0 } else { target_slice.min(len - 1) };

        // If LRU cache evicted the target slice or its immediate ±5 halo on a large study,
        // re-queue those indices so navigating back reloads them seamlessly.
        if len > 0 {
            let plan = &mut state.series[series_idx];
            let lo = clamped_target.saturating_sub(HALO_RADIUS);
            let hi = (clamped_target + HALO_RADIUS).min(len - 1);
            for idx in lo..=hi {
                if plan.states[idx] == SliceState::Loaded {
                    let key = SliceKey::new(&plan.series_uid, idx);
                    if !self.cache.contains(&key) {
                        plan.states[idx] = SliceState::Pending;
                        plan.next_pending = plan.next_pending.min(idx);
                        plan.loaded = plan.loaded.saturating_sub(1);
                    }
                }
            }
        }

        let series_changed = state.active_series != Some(series_idx);

        if state.first_request_at.is_none() {
            state.first_request_at = Some(Instant::now());
        }

        if series_changed || force_reset_timer {
            let already_done = state.series[series_idx].is_complete();
            if series_changed {
                state.active_series_started_at = Some(Instant::now());
                state.active_series_reported_complete = already_done;
                if already_done {
                    state.stats.active_series_ms = Some(0);
                } else {
                    state.stats.active_series_ms = None;
                }
            } else if !already_done && state.active_series_started_at.is_none() {
                state.active_series_started_at = Some(Instant::now());
                state.active_series_reported_complete = false;
            }
        }

        state.active_series = Some(series_idx);
        state.target_slice = clamped_target;
        self.shared.condvar.notify_all();
    }

    /// Drains all queued [`LoadEvent`] items without blocking.
    pub fn drain_events(&self) -> Vec<LoadEvent> {
        let mut events = Vec::new();
        while let Ok(evt) = self.rx_events.try_recv() {
            events.push(evt);
        }
        events
    }

    /// Returns a reference to the backing [`SliceCache`].
    pub fn cache(&self) -> &Arc<SliceCache> {
        &self.cache
    }

    /// Returns a snapshot of current cumulative [`IoStats`].
    pub fn stats(&self) -> IoStats {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut stats = state.stats;
        stats.elapsed_ms = state.elapsed_since_start();
        stats
    }

    /// Signals background workers to exit immediately and waits for all I/O and
    /// decode worker threads to finish cleanly.
    pub fn shutdown(&self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            self.shared.condvar.notify_all();
        }

        let handles: Vec<JoinHandle<()>> = {
            let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *workers)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for StudyLoader {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn optical_io_loop(
    shared: Arc<SharedScheduler>,
    tx_decode: Sender<(SliceJob, Vec<u8>)>,
    rx_recycle: Receiver<Vec<u8>>,
    tx: Sender<LoadEvent>,
    repaint_ctx: Option<egui::Context>,
) {
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.pick_next_job() {
                    break job;
                }
                state = shared.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        let mut raw = rx_recycle.try_recv().unwrap_or_default();
        if let Err(err) = read_file_reusing_buf(&job.path, &mut raw) {
            let err_msg = format!("Read error for '{}': {}", job.path.display(), err);
            debug!("{err_msg}");
            let (progress, stats) = {
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.record_slice_failed(job.series_idx, job.slice_idx)
            };
            let _ = tx.send(LoadEvent::SliceFailed {
                series_uid: job.series_uid.clone(),
                slice_index: job.slice_idx,
                error: err_msg,
            });
            let _ = tx.send(LoadEvent::SeriesProgress {
                series_uid: job.series_uid,
                progress,
            });
            let _ = tx.send(LoadEvent::StatsUpdated(stats));
            if let Some(ctx) = &repaint_ctx {
                ctx.request_repaint();
            }
            continue;
        }

        {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.record_read(raw.len() as u64);
        }

        if tx_decode.send((job, raw)).is_err() {
            return;
        }
    }
}

fn optical_decode_worker(
    shared: Arc<SharedScheduler>,
    cache: Arc<SliceCache>,
    rx_decode: Receiver<(SliceJob, Vec<u8>)>,
    tx_recycle: Sender<Vec<u8>>,
    tx: Sender<LoadEvent>,
    repaint_ctx: Option<egui::Context>,
) {
    while let Ok((job, mut raw)) = rx_decode.recv() {
        let shutting_down = shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown;
        if shutting_down {
            // Drain remaining items cleanly so optical_io_loop never blocks in send().
            continue;
        }
        finish_decode(job, &raw, None, &shared, &cache, &tx, repaint_ctx.as_ref());
        // Recycle reasonably-sized buffers (cap at 16 MB so an occasional giant multiframe doesn't stick).
        if raw.capacity() <= 16 * 1024 * 1024 {
            raw.clear();
            let _ = tx_recycle.try_send(raw);
        }
    }
}

fn ssd_worker_loop(
    shared: Arc<SharedScheduler>,
    cache: Arc<SliceCache>,
    tx: Sender<LoadEvent>,
    repaint_ctx: Option<egui::Context>,
) {
    let mut raw = Vec::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.pick_next_job() {
                    break job;
                }
                state = shared.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        if let Err(err) = read_file_reusing_buf(&job.path, &mut raw) {
            let err_msg = format!("Read error for '{}': {}", job.path.display(), err);
            debug!("{err_msg}");
            let (progress, stats) = {
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.record_slice_failed(job.series_idx, job.slice_idx)
            };
            let _ = tx.send(LoadEvent::SliceFailed {
                series_uid: job.series_uid.clone(),
                slice_index: job.slice_idx,
                error: err_msg,
            });
            let _ = tx.send(LoadEvent::SeriesProgress {
                series_uid: job.series_uid,
                progress,
            });
            let _ = tx.send(LoadEvent::StatsUpdated(stats));
            if let Some(ctx) = &repaint_ctx {
                ctx.request_repaint();
            }
            continue;
        }

        finish_decode(
            job,
            &raw,
            Some(raw.len() as u64),
            &shared,
            &cache,
            &tx,
            repaint_ctx.as_ref(),
        );
        if raw.capacity() > 16 * 1024 * 1024 {
            raw = Vec::new();
        }
    }
}

fn finish_decode(
    job: SliceJob,
    raw: &[u8],
    deferred_read_bytes: Option<u64>,
    shared: &SharedScheduler,
    cache: &SliceCache,
    tx: &Sender<LoadEvent>,
    repaint_ctx: Option<&egui::Context>,
) {
    match decode_dicom_bytes(raw) {
        Ok(decoded) => {
            let slice = Arc::new(decoded);
            cache.insert(SliceKey::new(job.series_uid.clone(), job.slice_idx), Arc::clone(&slice));

            let (progress, stats) = {
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(bytes) = deferred_read_bytes {
                    state.record_read(bytes);
                }
                state.record_slice_loaded(job.series_idx, job.slice_idx)
            };

            let _ = tx.send(LoadEvent::SliceReady {
                series_uid: job.series_uid.clone(),
                slice_index: job.slice_idx,
                slice,
            });
            let _ = tx.send(LoadEvent::SeriesProgress {
                series_uid: job.series_uid,
                progress,
            });
            let _ = tx.send(LoadEvent::StatsUpdated(stats));
        }
        Err(err) => {
            let err_msg = format!("Decode error for '{}': {:#}", job.path.display(), err);
            debug!("{err_msg}");
            let (progress, stats) = {
                let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(bytes) = deferred_read_bytes {
                    state.record_read(bytes);
                }
                state.record_slice_failed(job.series_idx, job.slice_idx)
            };
            let _ = tx.send(LoadEvent::SliceFailed {
                series_uid: job.series_uid.clone(),
                slice_index: job.slice_idx,
                error: err_msg,
            });
            let _ = tx.send(LoadEvent::SeriesProgress {
                series_uid: job.series_uid,
                progress,
            });
            let _ = tx.send(LoadEvent::StatsUpdated(stats));
        }
    }

    if let Some(ctx) = repaint_ctx {
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dicom_decode::test_helpers::build_ct_i16_bytes;
    use crate::domain::{MediaKind, SeriesSummary, SliceRef, StudyGroup};
    use std::time::Duration;

    fn make_index(
        dir: &std::path::Path,
        media_kind: MediaKind,
        series_defs: &[(&str, Vec<PathBuf>)],
    ) -> IndexResult {
        let series = series_defs
            .iter()
            .enumerate()
            .map(|(s_i, (uid, paths))| SeriesSummary {
                series_uid: (*uid).to_string(),
                series_number: Some((s_i + 1) as i32),
                description: format!("Series {uid}"),
                modality: "CT".to_string(),
                study_uid: "1.2.3".to_string(),
                study_description: "TEST".to_string(),
                study_date: "20260101".to_string(),
                patient_name: "TEST^PATIENT".to_string(),
                slices: paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| SliceRef {
                        instance_number: (i + 1) as i32,
                        slice_location: Some(i as f32),
                        relative_path: p.strip_prefix(dir).unwrap_or(p).to_path_buf(),
                        full_path: p.clone(),
                    })
                    .collect(),
            })
            .collect();

        IndexResult {
            source_path: dir.to_path_buf(),
            media_kind,
            used_dicomdir: false,
            elapsed_ms: 0,
            studies: vec![StudyGroup {
                study_uid: "1.2.3".to_string(),
                description: "TEST".to_string(),
                study_date: "20260101".to_string(),
                patient_name: "TEST^PATIENT".to_string(),
                series,
            }],
            warnings: Vec::new(),
        }
    }

    fn write_test_dicom(path: &std::path::Path, instance: i32) {
        let bytes = build_ct_i16_bytes(
            2,
            2,
            &[instance as i16, 10, 20, 30],
            "1.0",
            "-1024.0",
            Some("400"),
            Some("40"),
            "MONOCHROME2",
            instance,
            instance as f32,
        );
        std::fs::write(path, bytes).expect("write test dicom");
    }

    #[test]
    fn priority_order_and_preemption_tier_0_1_2_3() {
        let dir = PathBuf::from("/fake");
        let a_paths: Vec<PathBuf> = (0..4).map(|i| dir.join(format!("A_{i}.dcm"))).collect();
        let b_paths: Vec<PathBuf> = (0..9).map(|i| dir.join(format!("B_{i}.dcm"))).collect();
        let index = make_index(&dir, MediaKind::OpticalCdDvd, &[("A", a_paths), ("B", b_paths)]);

        let mut state = SchedulerState::from_index(&index);
        // Idle until prioritized.
        assert!(state.pick_next_job().is_none());

        // Select series B slice 2 -> Tier 0: 2; Tier 1 halo (±5): 3,1,4,0,5,6,7; Tier 2: 8; Tier 3: A 0..3.
        state.active_series = Some(1);
        state.target_slice = 2;

        let mut order = Vec::new();
        while let Some(job) = state.pick_next_job() {
            order.push((job.series_uid, job.slice_idx));
            // Simulate immediate preemption after the first 2 reads: switch to A slice 1.
            if order.len() == 2 {
                state.active_series = Some(0);
                state.target_slice = 1;
            }
        }

        // First 2 were B:2 (Tier 0) and B:3 (Tier 1 +1).
        assert_eq!(&order[0..2], &[("B".to_string(), 2), ("B".to_string(), 3)]);
        // Preemption immediately switches to A:1, then halo A:2, A:0, A:3.
        assert_eq!(
            &order[2..6],
            &[
                ("A".to_string(), 1),
                ("A".to_string(), 2),
                ("A".to_string(), 0),
                ("A".to_string(), 3),
            ]
        );
        // Remaining B slices stream sequentially in background (Tier 3).
        assert_eq!(
            &order[6..],
            &[
                ("B".to_string(), 0),
                ("B".to_string(), 1),
                ("B".to_string(), 4),
                ("B".to_string(), 5),
                ("B".to_string(), 6),
                ("B".to_string(), 7),
                ("B".to_string(), 8),
            ]
        );
    }

    #[test]
    fn streams_active_series_then_background_series_on_optical_mode() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut a_paths = Vec::new();
        let mut b_paths = Vec::new();
        for i in 0..4 {
            let pa = dir.path().join(format!("A_{i}.dcm"));
            write_test_dicom(&pa, i + 1);
            a_paths.push(pa);

            let pb = dir.path().join(format!("B_{i}.dcm"));
            write_test_dicom(&pb, i + 101);
            b_paths.push(pb);
        }

        let index = make_index(
            dir.path(),
            MediaKind::OpticalCdDvd,
            &[("A", a_paths), ("B", b_paths)],
        );
        let cache = Arc::new(SliceCache::new(16 * 1024 * 1024));
        let loader = StudyLoader::start(&index, Arc::clone(&cache), None);

        // Must stay idle before prioritize_series is called.
        std::thread::sleep(Duration::from_millis(25));
        assert!(loader.drain_events().is_empty());
        assert_eq!(loader.stats().files_read, 0);

        loader.prioritize_series("B", 2);

        let mut ready = Vec::new();
        let mut progress_map = HashMap::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while ready.len() < 8 && Instant::now() < deadline {
            for evt in loader.drain_events() {
                match evt {
                    LoadEvent::SliceReady {
                        series_uid,
                        slice_index,
                        slice,
                    } => {
                        assert!(cache.contains(&SliceKey::new(series_uid.clone(), slice_index)));
                        assert_eq!(slice.width, 2);
                        ready.push((series_uid, slice_index));
                    }
                    LoadEvent::SeriesProgress {
                        series_uid,
                        progress,
                    } => {
                        progress_map.insert(series_uid, progress);
                    }
                    LoadEvent::SliceFailed { error, .. } => {
                        panic!("unexpected failure: {error}");
                    }
                    LoadEvent::StatsUpdated(_) => {}
                }
            }
            if ready.len() < 8 {
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        loader.shutdown();
        assert_eq!(ready.len(), 8);
        assert_eq!(progress_map.get("A").unwrap().loaded, 4);
        assert_eq!(progress_map.get("B").unwrap().loaded, 4);
        assert!(progress_map.get("A").unwrap().is_complete());
        assert!(progress_map.get("B").unwrap().is_complete());
        let stats = loader.stats();
        assert_eq!(stats.files_read, 8);
        assert!(stats.bytes_read > 0);
        assert_eq!(stats.decode_errors, 0);
        assert!(stats.first_slice_ms.is_some());
        assert!(stats.active_series_ms.is_some());
    }

    #[test]
    fn emits_slice_failed_for_corrupt_and_missing_files_without_stalling() {
        let dir = tempfile::tempdir().expect("tempdir");
        let valid0 = dir.path().join("valid0.dcm");
        let corrupt = dir.path().join("corrupt.dcm");
        let missing = dir.path().join("missing.dcm");
        let valid3 = dir.path().join("valid3.dcm");

        write_test_dicom(&valid0, 1);
        std::fs::write(&corrupt, b"NOT A REAL DICOM FILE").expect("write corrupt");
        write_test_dicom(&valid3, 4);

        let index = make_index(
            dir.path(),
            MediaKind::LocalDirectory,
            &[("S1", vec![valid0, corrupt, missing, valid3])],
        );
        let cache = Arc::new(SliceCache::new(16 * 1024 * 1024));
        let loader = StudyLoader::start(&index, Arc::clone(&cache), None);
        loader.prioritize_series("S1", 0);

        let mut loaded = Vec::new();
        let mut failed = Vec::new();
        let mut last_progress = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while loaded.len() + failed.len() < 4 && Instant::now() < deadline {
            for evt in loader.drain_events() {
                match evt {
                    LoadEvent::SliceReady { slice_index, .. } => loaded.push(slice_index),
                    LoadEvent::SliceFailed { slice_index, error, .. } => {
                        assert!(!error.is_empty());
                        failed.push(slice_index);
                    }
                    LoadEvent::SeriesProgress { progress, .. } => last_progress = Some(progress),
                    LoadEvent::StatsUpdated(_) => {}
                }
            }
            if loaded.len() + failed.len() < 4 {
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        loader.shutdown();
        loaded.sort();
        failed.sort();
        assert_eq!(loaded, vec![0, 3]);
        assert_eq!(failed, vec![1, 2]);
        let prog = last_progress.expect("series progress emitted");
        assert_eq!(prog.loaded, 2);
        assert_eq!(prog.failed, 2);
        assert_eq!(prog.total, 4);
        assert!(prog.is_complete());
        assert_eq!(loader.stats().decode_errors, 2);
    }

    #[test]
    fn requeues_evicted_slice_when_prioritizing_back() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths: Vec<PathBuf> = (0..4)
            .map(|i| {
                let p = dir.path().join(format!("S_{i}.dcm"));
                write_test_dicom(&p, i + 1);
                p
            })
            .collect();
        let index = make_index(dir.path(), MediaKind::OpticalCdDvd, &[("S1", paths)]);
        // 2x2 f32 slice = 16 bytes; cap at 32 bytes so only 2 slices fit and earlier ones evict.
        let cache = Arc::new(SliceCache::new(32));
        let loader = StudyLoader::start(&index, Arc::clone(&cache), None);
        loader.prioritize_series("S1", 0);

        let mut loaded = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while loaded < 4 && Instant::now() < deadline {
            for evt in loader.drain_events() {
                if matches!(evt, LoadEvent::SliceReady { .. }) {
                    loaded += 1;
                }
            }
            if loaded < 4 {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert_eq!(loaded, 4);
        assert_eq!(cache.len(), 2);
        let evicted_idx = (0..4)
            .find(|&idx| !cache.contains(&SliceKey::new("S1", idx)))
            .expect("at least one slice must have been evicted by LRU");

        // Re-prioritize the evicted slice -> must reload it seamlessly.
        loader.prioritize_slice("S1", evicted_idx);
        let mut reloaded = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !reloaded && Instant::now() < deadline {
            for evt in loader.drain_events() {
                if let LoadEvent::SliceReady { slice_index, .. } = evt {
                    if slice_index == evicted_idx {
                        reloaded = true;
                    }
                }
            }
            if !reloaded {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        loader.shutdown();
        assert!(reloaded);
        assert!(cache.contains(&SliceKey::new("S1", evicted_idx)));
    }

    #[test]
    fn streams_rle_compressed_series_in_optical_mode_without_priority_inversion() {
        use dicom_core::value::{PixelFragmentSequence, PrimitiveValue, Value};
        use dicom_core::{DataElement, VR};
        use dicom_dictionary_std::{tags, uids};
        use dicom_object::{FileMetaTableBuilder, InMemDicomObject};

        let dir = tempfile::tempdir().expect("tempdir");
        let mut paths = Vec::new();
        // Create 24 RLE-compressed 8-bit monochrome 16x16 slices (256 bytes each).
        for i in 0..24usize {
            let p = dir.path().join(format!("RLE_{i:02}.dcm"));
            let val = (i as u8).wrapping_mul(7).wrapping_add(10);
            // DICOM RLE header (64 bytes, 1 segment at offset 64) + 2 replicate runs of 128 bytes
            let mut rle = vec![0u8; 64];
            rle[0..4].copy_from_slice(&1u32.to_le_bytes());
            rle[4..8].copy_from_slice(&64u32.to_le_bytes());
            // Replicate run header byte = 257 - count => for count=128, byte=129 (0x81)
            rle.extend_from_slice(&[129u8, val, 129u8, val]);

            let mut obj = InMemDicomObject::new_empty();
            obj.put(DataElement::new(tags::MODALITY, VR::CS, "CR"));
            obj.put(DataElement::new(
                tags::SOP_CLASS_UID,
                VR::UI,
                uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE,
            ));
            obj.put(DataElement::new(
                tags::SOP_INSTANCE_UID,
                VR::UI,
                format!("1.2.826.0.1.3680043.10.7777.{i}"),
            ));
            obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
            obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
            obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(16u16)));
            obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(16u16)));
            obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(8u16)));
            obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(8u16)));
            obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(7u16)));
            obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
            obj.put(DataElement::new(
                tags::PIXEL_DATA,
                VR::OB,
                Value::PixelSequence(PixelFragmentSequence::new(vec![], vec![rle])),
            ));
            let meta = FileMetaTableBuilder::new()
                .transfer_syntax(uids::RLE_LOSSLESS)
                .media_storage_sop_class_uid(uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE)
                .media_storage_sop_instance_uid(format!("1.2.826.0.1.3680043.10.7777.{i}"));
            obj.with_meta(meta).unwrap().write_to_file(&p).unwrap();
            paths.push(p);
        }

        let index = make_index(dir.path(), MediaKind::OpticalCdDvd, &[("RLE", paths)]);
        let cache = Arc::new(SliceCache::new(16 * 1024 * 1024));
        let loader = StudyLoader::start(&index, Arc::clone(&cache), None);
        loader.prioritize_series("RLE", 10);

        let mut arrival_order = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while arrival_order.len() < 24 && Instant::now() < deadline {
            for evt in loader.drain_events() {
                match evt {
                    LoadEvent::SliceReady { slice_index, slice, .. } => {
                        let expected = ((slice_index as u8).wrapping_mul(7).wrapping_add(10)) as f32;
                        assert_eq!(slice.pixels[0], expected);
                        assert_eq!(slice.pixels[255], expected);
                        arrival_order.push(slice_index);
                    }
                    LoadEvent::SliceFailed { error, .. } => panic!("unexpected RLE failure: {error}"),
                    _ => {}
                }
            }
            if arrival_order.len() < 24 {
                std::thread::yield_now();
            }
        }
        loader.shutdown();
        assert_eq!(arrival_order.len(), 24);
        // Tier 0 target (slice 10) must arrive within the first worker wave (no priority inversion).
        let pos_target = arrival_order.iter().position(|&idx| idx == 10).unwrap();
        assert!(
            pos_target < MAX_WORKER_COUNT * 2,
            "Tier 0 RLE slice arrived too late at position {pos_target}: {arrival_order:?}"
        );
    }
}
