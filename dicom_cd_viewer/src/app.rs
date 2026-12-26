//! SpeedyPACS desktop UI (`eframe` / `egui` + `wgpu`) following the SpeedyPACS design system.
//!
//! Two-screen clinical workflow:
//! - [`AppScreen::Launcher`]: centered dark-charcoal card (`max_width = 760px`) showing
//!   live optical CD detection, auto-indexed `DICOMDIR` summary, drag-and-drop / folder picker,
//!   and an inline series picker so the user chooses which series loads first.
//! - [`AppScreen::Workspace`]: slim unified toolbar (tools, presets + W/L popover, `1×1`/`1×2`/`2×2`
//!   layout switcher, `SYNC`), collapsible thumbnail sidebar with background queue progress,
//!   and pure `#000000` diagnostic GPU viewports with frameless `#9CA3AF` monospace HUD overlays.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, TryRecvError};
use eframe::egui;
use log::{info, warn};
use rayon::prelude::*;

use crate::cache::SliceCache;
use crate::cd_detector::{self, CdWatcher};
use crate::dicom_decode::decode_dicom_file;
use crate::dicom_index;
use crate::domain::{
    DecodedSlice, IndexResult, IoStats, LoadEvent, MediaKind, SeriesLoadProgress, SeriesSummary,
    SliceKey, VolumeSource, CT_PRESETS,
};
use crate::io_scheduler::StudyLoader;
use crate::mpr::{self, MprPlane, MprVolume};
use crate::renderer::{
    apply_window_level, compute_image_aspect, DicomViewportRenderer, ViewTransform,
};

// ============================================================================
// SpeedyPACS Design System Palette (exact Stitch tokens)
// ============================================================================
const DEEP_CHARCOAL: egui::Color32 = egui::Color32::from_rgb(0x0D, 0x0F, 0x12);
const LAUNCHER_CARD_BG: egui::Color32 = egui::Color32::from_rgb(0x11, 0x14, 0x1A);
const ELEVATED_SURFACE: egui::Color32 = egui::Color32::from_rgb(0x16, 0x19, 0x20);
const ELEVATED_HOVER: egui::Color32 = egui::Color32::from_rgb(0x1C, 0x20, 0x29);
const CRISP_BORDER: egui::Color32 = egui::Color32::from_rgb(0x25, 0x2A, 0x34);
const WORKSPACE_BORDER: egui::Color32 = egui::Color32::from_rgb(0x22, 0x26, 0x30);
const OUTLINE_STRONG: egui::Color32 = egui::Color32::from_rgb(0x33, 0x3A, 0x48);
const VIEWPORT_BLACK: egui::Color32 = egui::Color32::BLACK;

const PRIMARY_BLUE: egui::Color32 = egui::Color32::from_rgb(0x25, 0x63, 0xEB);
const CLINICAL_BLUE: egui::Color32 = egui::Color32::from_rgb(0x3B, 0x82, 0xF6);
const PRIMARY_CONTAINER: egui::Color32 = egui::Color32::from_rgb(0x00, 0x2E, 0x6A);
const ON_PRIMARY_CONTAINER: egui::Color32 = egui::Color32::from_rgb(0x81, 0xAA, 0xFF);

const READY_EMERALD: egui::Color32 = egui::Color32::from_rgb(0x10, 0xB9, 0x81);
const SUCCESS_CONTAINER: egui::Color32 = egui::Color32::from_rgb(0x00, 0x38, 0x24);
const ON_SUCCESS_CONTAINER: egui::Color32 = egui::Color32::from_rgb(0x4E, 0xDE, 0xA3);

const NEUTRAL_BADGE: egui::Color32 = egui::Color32::from_rgb(0x23, 0x28, 0x33);
const ON_NEUTRAL_BADGE: egui::Color32 = egui::Color32::from_rgb(0xCB, 0xD5, 0xE1);

const MR_CONTAINER: egui::Color32 = egui::Color32::from_rgb(0x26, 0x1C, 0x47);
const MR_TEXT: egui::Color32 = egui::Color32::from_rgb(0xC4, 0xB5, 0xFD);

const STREAM_CYAN: egui::Color32 = egui::Color32::from_rgb(0x38, 0xBD, 0xF8);
const STREAM_AMBER: egui::Color32 = egui::Color32::from_rgb(0xF5, 0x9E, 0x0B);
const ERROR_RED: egui::Color32 = egui::Color32::from_rgb(0xEF, 0x44, 0x44);

const ON_SURFACE: egui::Color32 = egui::Color32::from_rgb(0xF1, 0xF5, 0xF9);
const ON_SURFACE_VARIANT: egui::Color32 = egui::Color32::from_rgb(0x94, 0xA3, 0xB8);
const OVERLAY_GRAY: egui::Color32 = egui::Color32::from_rgb(0x9C, 0xA3, 0xAF);

// Valid premultiplied translucent tints (r,g,b <= a; avoids E0015 for non-const from_rgba_unmultiplied in egui 0.29).
const BLUE_DROP_TINT: egui::Color32 = egui::Color32::from_rgba_premultiplied(8, 18, 35, 36);
const AMBER_TINT: egui::Color32 = egui::Color32::from_rgba_premultiplied(33, 21, 1, 34);
const RED_TINT: egui::Color32 = egui::Color32::from_rgba_premultiplied(34, 10, 10, 36);

const APP_LOGO_PNG: &[u8] = include_bytes!("../assets/icon_256.png");
const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default slice RAM cache budget: 1.5 GiB.
const DEFAULT_CACHE_MAX_BYTES: usize = 1536 * 1024 * 1024;

/// Minimum trackpad scroll points required to advance one slice.
const TRACKPAD_SCROLL_STEP: f32 = 16.0;

/// Downsampled square thumbnail edge size for series sidebar cards.
const THUMBNAIL_SIZE: usize = 64;

/// Downsampled square preview edge size for Launcher series rows.
const LAUNCHER_PREVIEW_SIZE: usize = 56;

/// Orthogonal crosshair accent colors for the 3-part MPR reconstructor.
const MPR_AXIAL_COLOR: egui::Color32 = CLINICAL_BLUE;
const MPR_CORONAL_COLOR: egui::Color32 = READY_EMERALD;
const MPR_SAGITTAL_COLOR: egui::Color32 = STREAM_AMBER;

// ============================================================================
// Screen & Workspace State Machine
// ============================================================================

enum AppScreen {
    Launcher(LauncherState),
    Workspace(Box<WorkspaceState>),
}

type PreviewPayload = (String, usize, usize, egui::ColorImage);

struct LauncherState {
    indexing: Option<IndexingJob>,
    indexed: Option<IndexResult>,
    last_error: Option<String>,
    hovered_series_uid: Option<String>,
    previews: HashMap<String, Vec<Option<egui::TextureHandle>>>,
    preview_rx: Option<Receiver<PreviewPayload>>,
    preview_cancel: Option<Arc<AtomicBool>>,
    last_refresh_at: Option<Instant>,
}

impl LauncherState {
    fn empty() -> Self {
        Self {
            indexing: None,
            indexed: None,
            last_error: None,
            hovered_series_uid: None,
            previews: HashMap::new(),
            preview_rx: None,
            preview_cancel: None,
            last_refresh_at: None,
        }
    }

    fn cancel_previews(&mut self) {
        if let Some(flag) = self.preview_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.preview_rx = None;
    }

    fn start_previews(&mut self, index: &IndexResult, ctx: &egui::Context) {
        self.cancel_previews();
        let max_previews = if index.media_kind.is_optical() { 2 } else { 3 };
        let tasks: Vec<(String, usize, usize, PathBuf)> = index
            .all_series()
            .flat_map(|s| {
                let indices = pick_center_preview_indices(s.slice_count(), max_previews);
                let total = indices.len();
                let uid = s.series_uid.clone();
                indices
                    .into_iter()
                    .enumerate()
                    .map(move |(slot, idx)| (uid.clone(), slot, total, s.slices[idx].full_path.clone()))
            })
            .collect();

        if tasks.is_empty() {
            return;
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = crossbeam_channel::unbounded();
        let is_optical = index.media_kind.prefer_sequential_io();
        let ctx_clone = ctx.clone();

        self.preview_cancel = Some(cancel);
        self.preview_rx = Some(rx);

        std::thread::Builder::new()
            .name("speedypacs-previews".into())
            .spawn(move || {
                let decode_one = |(uid, slot, total, path): (String, usize, usize, PathBuf)| {
                    if cancel_worker.load(Ordering::Relaxed) {
                        return;
                    }
                    let Ok(slice) = decode_dicom_file(&path) else {
                        return;
                    };
                    if cancel_worker.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Some(img) = build_thumbnail_color_image(&slice, LAUNCHER_PREVIEW_SIZE) {
                        let _ = tx.send((uid, slot, total, img));
                        ctx_clone.request_repaint();
                    }
                };

                if is_optical {
                    for task in tasks {
                        if cancel_worker.load(Ordering::Relaxed) {
                            break;
                        }
                        decode_one(task);
                    }
                } else {
                    tasks.into_par_iter().for_each(decode_one);
                }
            })
            .ok();
    }

    fn poll_previews(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.preview_rx else {
            return;
        };
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok((uid, slot, total, img)) => {
                    let tex = ctx.load_texture(
                        format!("speedypacs_preview_{uid}_{slot}"),
                        img,
                        egui::TextureOptions::LINEAR,
                    );
                    let entry = self
                        .previews
                        .entry(uid)
                        .or_insert_with(|| vec![None; total]);
                    if entry.len() < total {
                        entry.resize(total, None);
                    }
                    if slot < entry.len() {
                        entry[slot] = Some(tex);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            self.preview_rx = None;
            self.preview_cancel = None;
        }
    }
}

struct IndexingJob {
    source_path: PathBuf,
    media_kind: MediaKind,
    started_at: Instant,
    rx: Receiver<anyhow::Result<IndexResult>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointerTool {
    WindowLevel,
    Pan,
    Zoom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewportLayout {
    Single,
    Split1x2,
    Grid2x2,
    Mpr3,
}

impl ViewportLayout {
    fn pane_count(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Split1x2 => 2,
            Self::Grid2x2 => 4,
            Self::Mpr3 => 3,
        }
    }
}

struct MprSession {
    series_uid: String,
    volume: Option<Arc<MprVolume>>,
    error: Option<String>,
    cursor: [usize; 3],
    transforms: [ViewTransform; 3],
    active_preset: Option<usize>,
    active_plane: usize,
    show_crosshairs: bool,
    scroll_accum: [f32; 3],
    cached_planes: [Option<(usize, Arc<DecodedSlice>)>; 3],
}

impl MprSession {
    fn new(series_uid: String) -> Self {
        Self {
            series_uid,
            volume: None,
            error: None,
            cursor: [0, 0, 0],
            transforms: std::array::from_fn(|_| ViewTransform::default()),
            active_preset: None,
            active_plane: 0,
            show_crosshairs: true,
            scroll_accum: [0.0; 3],
            cached_planes: std::array::from_fn(|_| None),
        }
    }

    fn set_volume(&mut self, vol: Arc<MprVolume>) {
        self.cursor = [vol.width / 2, vol.height / 2, vol.depth / 2];
        let base = ViewTransform {
            window_width: vol.default_window_width.max(1.0),
            window_level: vol.default_window_level,
            invert: vol.invert_monochrome,
            zoom: 1.0,
            pan: [0.0, 0.0],
        };
        self.transforms = [base.clone(), base.clone(), base];
        self.active_preset = None;
        self.cached_planes = std::array::from_fn(|_| None);
        self.volume = Some(vol);
        self.error = None;
    }

    fn plane_index(&self, plane: MprPlane) -> usize {
        match plane {
            MprPlane::Axial => self.cursor[2],
            MprPlane::Coronal => self.cursor[1],
            MprPlane::Sagittal => self.cursor[0],
        }
    }

    fn plane_slice(&mut self, plane: MprPlane) -> Option<Arc<DecodedSlice>> {
        let vol = self.volume.as_ref()?;
        let p_idx = plane.index();
        let target_idx = match plane {
            MprPlane::Axial => self.cursor[2].min(vol.depth - 1),
            MprPlane::Coronal => self.cursor[1].min(vol.height - 1),
            MprPlane::Sagittal => self.cursor[0].min(vol.width - 1),
        };
        if let Some((cached_idx, slice)) = &self.cached_planes[p_idx] {
            if *cached_idx == target_idx {
                return Some(Arc::clone(slice));
            }
        }
        let extracted = match plane {
            MprPlane::Axial => vol.extract_axial(target_idx),
            MprPlane::Coronal => vol.extract_coronal(target_idx),
            MprPlane::Sagittal => vol.extract_sagittal(target_idx),
        };
        self.cached_planes[p_idx] = Some((target_idx, Arc::clone(&extracted)));
        Some(extracted)
    }

    fn set_wl_all(&mut self, width: f32, level: f32, preset: Option<usize>) {
        let ww = width.max(1.0);
        for t in &mut self.transforms {
            t.window_width = ww;
            t.window_level = level;
        }
        self.active_preset = preset;
    }

    fn toggle_invert_all(&mut self) {
        let next = !self.transforms[0].invert;
        for t in &mut self.transforms {
            t.invert = next;
        }
    }

    fn apply_auto_wl(&mut self) {
        if let Some(vol) = &self.volume {
            let ww = vol.default_window_width.max(1.0);
            let wl = vol.default_window_level;
            let inv = vol.invert_monochrome;
            for t in &mut self.transforms {
                t.window_width = ww;
                t.window_level = wl;
                t.invert = inv;
            }
            self.active_preset = None;
        }
    }

    fn reset_all(&mut self) {
        if let Some(vol) = &self.volume {
            self.cursor = [vol.width / 2, vol.height / 2, vol.depth / 2];
            let base = ViewTransform {
                window_width: vol.default_window_width.max(1.0),
                window_level: vol.default_window_level,
                invert: vol.invert_monochrome,
                zoom: 1.0,
                pan: [0.0, 0.0],
            };
            self.transforms = [base.clone(), base.clone(), base];
            self.active_preset = None;
        } else {
            for t in &mut self.transforms {
                t.reset_geometry();
            }
        }
    }
}

#[derive(Clone)]
struct ViewportPane {
    series_uid: Option<String>,
    slice_index: usize,
    transform: ViewTransform,
    active_preset: Option<usize>,
    pending_default_wl: bool,
    scroll_accum: f32,
}

impl Default for ViewportPane {
    fn default() -> Self {
        Self {
            series_uid: None,
            slice_index: 0,
            transform: ViewTransform::default(),
            active_preset: None,
            pending_default_wl: false,
            scroll_accum: 0.0,
        }
    }
}

struct WorkspaceState {
    index: IndexResult,
    loader: StudyLoader,
    panes: [ViewportPane; 4],
    layout: ViewportLayout,
    active_pane: usize,
    sync_scroll: bool,
    sidebar_open: bool,
    wl_popover_open: bool,
    show_warnings: bool,
    series_slice_indices: HashMap<String, usize>,
    series_progress: HashMap<String, SeriesLoadProgress>,
    series_thumbnails: HashMap<String, egui::TextureHandle>,
    slice_errors: HashMap<SliceKey, String>,
    stats: IoStats,
    tool: PointerTool,
    mpr: Option<MprSession>,
    pending_screenshot: Option<Instant>,
    last_viewport_rect: Option<egui::Rect>,
    toast: Option<(String, bool, Instant)>,
}

impl WorkspaceState {
    fn new(index: IndexResult, initial_series_uid: &str, ctx: &egui::Context) -> Self {
        let cache = Arc::new(SliceCache::new(DEFAULT_CACHE_MAX_BYTES));
        let loader = StudyLoader::start(&index, cache, Some(ctx.clone()));

        let mut series_progress = HashMap::new();
        for series in index.all_series() {
            series_progress.insert(
                series.series_uid.clone(),
                SeriesLoadProgress {
                    loaded: 0,
                    total: series.slice_count(),
                    failed: 0,
                },
            );
        }

        let stats = loader.stats();
        let mut ws = Self {
            index,
            loader,
            panes: std::array::from_fn(|_| ViewportPane::default()),
            layout: ViewportLayout::Single,
            active_pane: 0,
            sync_scroll: true,
            sidebar_open: true,
            wl_popover_open: false,
            show_warnings: false,
            series_slice_indices: HashMap::new(),
            series_progress,
            series_thumbnails: HashMap::new(),
            slice_errors: HashMap::new(),
            stats,
            tool: PointerTool::WindowLevel,
            mpr: None,
            pending_screenshot: None,
            last_viewport_rect: None,
            toast: None,
        };

        ws.assign_series_to_pane(0, initial_series_uid, None);
        ws
    }

    fn show_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        self.toast = Some((msg.into(), is_error, Instant::now() + Duration::from_secs(3)));
    }

    fn drain_loader_events(&mut self, ctx: &egui::Context) {
        let mut thumb_candidates: Vec<(String, Arc<DecodedSlice>)> = Vec::new();
        for event in self.loader.drain_events() {
            match event {
                LoadEvent::SliceReady {
                    series_uid,
                    slice_index,
                    slice,
                } => {
                    self.slice_errors
                        .remove(&SliceKey::new(&series_uid, slice_index));

                    if !self.series_thumbnails.contains_key(&series_uid)
                        && !thumb_candidates.iter().any(|(u, _)| u == &series_uid)
                    {
                        thumb_candidates.push((series_uid.clone(), Arc::clone(&slice)));
                    }

                    for pane in &mut self.panes {
                        if pane.pending_default_wl
                            && pane.series_uid.as_deref() == Some(series_uid.as_str())
                        {
                            pane.transform = ViewTransform::from_slice(&slice);
                            pane.pending_default_wl = false;
                            pane.active_preset = None;
                        }
                    }
                }
                LoadEvent::SliceFailed {
                    series_uid,
                    slice_index,
                    error,
                } => {
                    self.slice_errors
                        .insert(SliceKey::new(series_uid, slice_index), error);
                }
                LoadEvent::SeriesProgress {
                    series_uid,
                    progress,
                } => {
                    self.series_progress.insert(series_uid, progress);
                }
                LoadEvent::StatsUpdated(stats) => {
                    self.stats = stats;
                }
            }
        }

        for (uid, slice) in thumb_candidates {
            if let Some(tex) = build_series_thumbnail(ctx, &uid, &slice) {
                self.series_thumbnails.insert(uid, tex);
            }
        }

        self.stats = self.loader.stats();
        if self.layout == ViewportLayout::Mpr3 {
            self.try_build_mpr_volume();
        }
    }

    fn activate_mpr_for_active_series(&mut self) {
        let uid = self
            .panes
            .get(self.active_pane)
            .and_then(|p| p.series_uid.clone())
            .or_else(|| self.panes[0].series_uid.clone())
            .or_else(|| self.index.all_series().next().map(|s| s.series_uid.clone()));
        let Some(uid) = uid else {
            return;
        };
        let target_slice = self
            .series_slice_indices
            .get(&uid)
            .copied()
            .unwrap_or(0);
        self.loader.prioritize_series(&uid, target_slice);

        let mut session = MprSession::new(uid.clone());
        let slice_count = self
            .index
            .find_series(&uid)
            .map(SeriesSummary::slice_count)
            .unwrap_or(0);
        if slice_count < 2 {
            session.error = Some("Servono almeno 2 slice per la ricostruzione MPR.".to_string());
        }
        self.layout = ViewportLayout::Mpr3;
        self.mpr = Some(session);
        self.try_build_mpr_volume();
    }

    fn try_build_mpr_volume(&mut self) {
        let Some(mpr) = self.mpr.as_ref() else {
            return;
        };
        if mpr.volume.is_some() || mpr.error.is_some() {
            return;
        }
        let uid = mpr.series_uid.clone();
        let Some(series) = self.index.find_series(&uid) else {
            if let Some(mpr) = self.mpr.as_mut() {
                mpr.error = Some("Serie non trovata nell'indice.".to_string());
            }
            return;
        };
        let total = series.slice_count();
        if total < 2 {
            if let Some(mpr) = self.mpr.as_mut() {
                mpr.error = Some("Servono almeno 2 slice per la ricostruzione MPR.".to_string());
            }
            return;
        }

        let prog = self
            .series_progress
            .get(&uid)
            .copied()
            .unwrap_or(SeriesLoadProgress {
                loaded: 0,
                total,
                failed: 0,
            });
        let all_done = prog.is_complete();
        let cache = self.loader.cache();
        let mut slices = Vec::with_capacity(total);
        let mut fallback_locs = Vec::with_capacity(total);

        for (i, sref) in series.slices.iter().enumerate() {
            let key = SliceKey::new(&uid, i);
            if let Some(slice) = cache.get(&key) {
                slices.push(slice);
                fallback_locs.push(sref.slice_location);
            } else if !all_done {
                return;
            }
        }

        match MprVolume::from_slices(uid, &slices, &fallback_locs) {
            Ok(vol) => {
                if let Some(mpr) = self.mpr.as_mut() {
                    mpr.set_volume(Arc::new(vol));
                }
            }
            Err(err) => {
                if let Some(mpr) = self.mpr.as_mut() {
                    mpr.error = Some(err);
                }
            }
        }
    }

    fn assign_series_to_pane(&mut self, pane_idx: usize, uid: &str, preset_override: Option<usize>) {
        let Some(series) = self.index.find_series(uid) else {
            return;
        };
        let max_idx = series.slice_count().saturating_sub(1);
        let target_slice = self
            .series_slice_indices
            .get(uid)
            .copied()
            .unwrap_or(0)
            .min(max_idx);

        self.series_slice_indices
            .insert(uid.to_string(), target_slice);

        let key = SliceKey::new(uid, target_slice);
        let cached = self.loader.cache().get(&key);

        let pane = &mut self.panes[pane_idx.min(3)];
        pane.series_uid = Some(uid.to_string());
        pane.slice_index = target_slice;
        pane.scroll_accum = 0.0;

        if let Some(preset_idx) = preset_override.filter(|&i| i < CT_PRESETS.len()) {
            let preset = CT_PRESETS[preset_idx];
            if let Some(slice) = &cached {
                pane.transform = ViewTransform::from_slice(slice);
            } else {
                pane.transform.reset_geometry();
            }
            pane.transform.window_width = preset.width;
            pane.transform.window_level = preset.level;
            pane.active_preset = Some(preset_idx);
            pane.pending_default_wl = false;
        } else if let Some(slice) = &cached {
            pane.transform = ViewTransform::from_slice(slice);
            pane.active_preset = None;
            pane.pending_default_wl = false;
        } else {
            pane.transform.reset_geometry();
            pane.active_preset = None;
            pane.pending_default_wl = true;
        }

        info!(
            "Prioritizing series {} in pane {} at slice {}/{}",
            uid,
            pane_idx,
            target_slice + 1,
            series.slice_count()
        );
        self.loader.prioritize_series(uid, target_slice);
    }

    fn set_layout(&mut self, new_layout: ViewportLayout) {
        if new_layout == ViewportLayout::Mpr3 {
            self.activate_mpr_for_active_series();
            return;
        }
        if self.layout == new_layout {
            return;
        }
        self.mpr = None;
        self.layout = new_layout;
        let count = new_layout.pane_count();
        if self.active_pane >= count {
            self.active_pane = 0;
        }

        // Smart-populate additional empty panes with other series (or different CT presets
        // of the active series when fewer series exist, matching Stitch Screen 3).
        let all_uids: Vec<String> = self
            .index
            .all_series()
            .map(|s| s.series_uid.clone())
            .collect();
        if all_uids.is_empty() {
            return;
        }
        let fallback_uid = self.panes[0]
            .series_uid
            .clone()
            .unwrap_or_else(|| all_uids[0].clone());

        for i in 1..count {
            if self.panes[i].series_uid.is_none() {
                if let Some(uid) = all_uids.get(i) {
                    self.assign_series_to_pane(i, uid, None);
                } else {
                    let preset_idx = (i - 1) % CT_PRESETS.len();
                    self.assign_series_to_pane(i, &fallback_uid, Some(preset_idx));
                }
            }
        }
    }

    fn set_pane_slice(&mut self, pane_idx: usize, new_idx: usize) {
        let Some(uid) = self.panes[pane_idx].series_uid.clone() else {
            return;
        };
        let Some(series) = self.index.find_series(&uid) else {
            return;
        };
        let max_idx = series.slice_count().saturating_sub(1);
        let clamped = new_idx.min(max_idx);
        if clamped != self.panes[pane_idx].slice_index {
            self.panes[pane_idx].slice_index = clamped;
            self.series_slice_indices.insert(uid.clone(), clamped);
            self.loader.prioritize_slice(&uid, clamped);
        }
    }

    fn step_active_slices(&mut self, source_pane: usize, delta: isize) {
        if delta == 0 {
            return;
        }
        let pane_count = self.layout.pane_count();
        if self.sync_scroll && pane_count > 1 {
            for i in 0..pane_count {
                self.step_single_pane(i, delta, i == source_pane);
            }
        } else {
            self.step_single_pane(source_pane, delta, true);
        }
    }

    fn step_single_pane(&mut self, pane_idx: usize, delta: isize, prioritize: bool) {
        let Some(uid) = self.panes[pane_idx].series_uid.clone() else {
            return;
        };
        let Some(series) = self.index.find_series(&uid) else {
            return;
        };
        let count = series.slice_count();
        if count == 0 {
            return;
        }
        let current = self.panes[pane_idx].slice_index;
        let next = clamp_slice_step(current, delta, count);
        if next != current {
            self.panes[pane_idx].slice_index = next;
            self.series_slice_indices.insert(uid.clone(), next);
            if prioritize {
                self.loader.prioritize_slice(&uid, next);
            }
        }
    }

    fn active_pane_slice(&self) -> Option<(SliceKey, Arc<DecodedSlice>)> {
        let pane = &self.panes[self.active_pane];
        let uid = pane.series_uid.as_deref()?;
        let key = SliceKey::new(uid, pane.slice_index);
        let slice = self.loader.cache().get(&key)?;
        Some((key, slice))
    }

    fn apply_auto_window_level(&mut self) {
        if self.layout == ViewportLayout::Mpr3 {
            if let Some(mpr) = &mut self.mpr {
                mpr.apply_auto_wl();
            }
            return;
        }
        let cached = self.active_pane_slice();
        let pane = &mut self.panes[self.active_pane];
        pane.active_preset = None;
        if let Some((_, slice)) = cached {
            pane.transform.window_width = slice.default_window_width.max(1.0);
            pane.transform.window_level = slice.default_window_level;
            pane.transform.invert = slice.invert_monochrome;
            pane.pending_default_wl = false;
        } else {
            pane.pending_default_wl = true;
        }
    }

    fn apply_preset(&mut self, preset_idx: usize) {
        if let Some(preset) = CT_PRESETS.get(preset_idx) {
            if self.layout == ViewportLayout::Mpr3 {
                if let Some(mpr) = &mut self.mpr {
                    mpr.set_wl_all(preset.width, preset.level, Some(preset_idx));
                }
                return;
            }
            let pane = &mut self.panes[self.active_pane];
            pane.transform.window_width = preset.width;
            pane.transform.window_level = preset.level;
            pane.pending_default_wl = false;
            pane.active_preset = Some(preset_idx);
        }
    }

    fn reset_active_pane(&mut self) {
        if self.layout == ViewportLayout::Mpr3 {
            if let Some(mpr) = &mut self.mpr {
                mpr.reset_all();
            }
            return;
        }
        let cached = self.active_pane_slice();
        let pane = &mut self.panes[self.active_pane];
        pane.active_preset = None;
        if let Some((_, slice)) = cached {
            pane.transform.reset_all(&slice);
            pane.pending_default_wl = false;
        } else {
            pane.transform.reset_geometry();
            pane.pending_default_wl = true;
        }
    }

    fn current_wl_ww_invert_preset(&self) -> (f32, f32, bool, Option<usize>) {
        if self.layout == ViewportLayout::Mpr3 {
            if let Some(mpr) = &self.mpr {
                let t = &mpr.transforms[0];
                return (t.window_level, t.window_width, t.invert, mpr.active_preset);
            }
        }
        let pane = &self.panes[self.active_pane.min(3)];
        (
            pane.transform.window_level,
            pane.transform.window_width,
            pane.transform.invert,
            pane.active_preset,
        )
    }

    fn current_data_range(&self) -> (f32, f32) {
        if self.layout == ViewportLayout::Mpr3 {
            if let Some(vol) = self.mpr.as_ref().and_then(|m| m.volume.as_ref()) {
                return (vol.min_val, vol.max_val);
            }
        }
        if let Some((_, slice)) = self.active_pane_slice() {
            return (slice.min_val, slice.max_val);
        }
        (-1200.0, 2000.0)
    }
}

// ============================================================================
// Top-Level Application
// ============================================================================

pub struct DcmApp {
    cd_watcher: CdWatcher,
    logo_texture: Option<egui::TextureHandle>,
    retiring_textures: Vec<egui::TextureHandle>,
    retiring_textures_prev: Vec<egui::TextureHandle>,
    auto_indexed_paths: HashSet<PathBuf>,
    screen: AppScreen,
}

impl Drop for DcmApp {
    fn drop(&mut self) {
        match &mut self.screen {
            AppScreen::Workspace(ws) => ws.loader.shutdown(),
            AppScreen::Launcher(st) => st.cancel_previews(),
        }
    }
}

impl DcmApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_dir: Option<PathBuf>) -> Self {
        configure_theme(&cc.egui_ctx);

        let logo_texture = load_logo_texture(&cc.egui_ctx);
        let cd_watcher = CdWatcher::start(Some(cc.egui_ctx.clone()));
        let mut app = Self {
            cd_watcher,
            logo_texture,
            retiring_textures: Vec::new(),
            retiring_textures_prev: Vec::new(),
            auto_indexed_paths: HashSet::new(),
            screen: AppScreen::Launcher(LauncherState::empty()),
        };

        if let Some(path) = initial_dir {
            info!("Opening initial CLI path: {}", path.display());
            app.start_indexing(&cc.egui_ctx, path, None);
        }

        app
    }

    /// Moves any active workspace thumbnails into a one-frame retirement queue before
    /// replacing `self.screen`. Prevents `egui-wgpu 0.29` from freeing a `wgpu::Texture`
    /// inside `textures_delta.free` before `queue.submit()` finishes the current frame.
    fn retire_workspace_textures(&mut self) {
        if let AppScreen::Workspace(ws) = &mut self.screen {
            self.retiring_textures
                .extend(ws.series_thumbnails.drain().map(|(_, tex)| tex));
        }
    }

    fn retire_launcher_textures(&mut self) {
        if let AppScreen::Launcher(st) = &mut self.screen {
            st.cancel_previews();
            for (_, slots) in st.previews.drain() {
                self.retiring_textures.extend(slots.into_iter().flatten());
            }
        }
    }

    fn transition_to_launcher(
        &mut self,
        ctx: Option<&egui::Context>,
        keep_index: Option<IndexResult>,
        error: Option<String>,
    ) {
        if let AppScreen::Workspace(ws) = &self.screen {
            ws.loader.shutdown();
        }
        self.retire_workspace_textures();
        self.retire_launcher_textures();
        let mut st = LauncherState {
            indexing: None,
            indexed: None,
            last_error: error,
            hovered_series_uid: None,
            previews: HashMap::new(),
            preview_rx: None,
            preview_cancel: None,
            last_refresh_at: None,
        };
        if let (Some(idx), Some(ctx)) = (keep_index.as_ref(), ctx) {
            st.start_previews(idx, ctx);
        }
        st.indexed = keep_index;
        self.screen = AppScreen::Launcher(st);
    }

    fn start_indexing(
        &mut self,
        ctx: &egui::Context,
        raw_path: PathBuf,
        explicit_kind: Option<MediaKind>,
    ) {
        let dir = resolve_dropped_directory(&raw_path);
        if !dir.exists() {
            let msg = format!("Il percorso non esiste: {}", dir.display());
            warn!("{msg}");
            self.transition_to_launcher(Some(ctx), None, Some(msg));
            return;
        }
        if !dir.is_dir() {
            let msg = format!("Il percorso selezionato non è una cartella: {}", dir.display());
            warn!("{msg}");
            self.transition_to_launcher(Some(ctx), None, Some(msg));
            return;
        }

        if let AppScreen::Workspace(ws) = &self.screen {
            ws.loader.shutdown();
        }
        self.retire_workspace_textures();
        self.retire_launcher_textures();

        self.auto_indexed_paths.insert(dir.clone());
        let media_kind = explicit_kind.unwrap_or_else(|| cd_detector::classify_directory(&dir));
        info!(
            "Starting background index of {} [{}]",
            dir.display(),
            media_kind.label()
        );

        let (tx, rx) = crossbeam_channel::bounded(1);
        let dir_for_thread = dir.clone();
        let ctx_clone = ctx.clone();

        std::thread::Builder::new()
            .name("speedypacs-indexer".into())
            .spawn(move || {
                let result = dicom_index::index_directory(&dir_for_thread, media_kind);
                let _ = tx.send(result);
                ctx_clone.request_repaint();
            })
            .expect("failed to spawn speedypacs-indexer thread");

        let mut st = LauncherState::empty();
        st.indexing = Some(IndexingJob {
            source_path: dir,
            media_kind,
            started_at: Instant::now(),
            rx,
        });
        self.screen = AppScreen::Launcher(st);
    }

    fn open_workspace(&mut self, ctx: &egui::Context, index: IndexResult, series_uid: &str) {
        self.retire_workspace_textures();
        self.retire_launcher_textures();
        let ws = WorkspaceState::new(index, series_uid, ctx);
        self.screen = AppScreen::Workspace(Box::new(ws));
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let Some(first_path) = dropped.into_iter().next() {
            info!("Dropped path onto window: {}", first_path.display());
            self.start_indexing(ctx, first_path, None);
        }
    }

    fn paint_drop_hover_overlay(ctx: &egui::Context) {
        if !ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            return;
        }
        let screen_rect = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("speedypacs_drop_overlay"),
        ));
        painter.rect_filled(
            screen_rect,
            0.0,
            egui::Color32::from_rgba_unmultiplied(13, 15, 18, 205),
        );
        let inner = screen_rect.shrink(28.0);
        painter.rect(inner, 14.0, BLUE_DROP_TINT, stroke(2.0, CLINICAL_BLUE));
        painter.text(
            inner.center(),
            egui::Align2::CENTER_CENTER,
            "Rilascia una cartella o un file DICOMDIR per aprire lo studio",
            egui::FontId::proportional(20.0),
            ON_SURFACE,
        );
    }

    // ========================================================================
    // Screen 1: Stitch Centered Launcher Card
    // ========================================================================

    fn show_launcher(&mut self, ctx: &egui::Context) {
        let volumes = self.cd_watcher.volumes();

        // Auto-index the first newly inserted optical CD containing DICOMDIR once.
        let auto_target = match &self.screen {
            AppScreen::Launcher(st) if st.indexing.is_none() && st.indexed.is_none() => volumes
                .iter()
                .find(|v| v.has_dicomdir && !self.auto_indexed_paths.contains(&v.mount_path))
                .map(|v| (v.mount_path.clone(), v.kind)),
            _ => None,
        };
        if let Some((path, kind)) = auto_target {
            self.start_indexing(ctx, path, Some(kind));
        }

        // Poll background indexing channel non-blockingly.
        if let AppScreen::Launcher(st) = &mut self.screen {
            if let Some(job) = &st.indexing {
                match job.rx.try_recv() {
                    Ok(Ok(index)) => {
                        if index.studies.is_empty() || index.total_slices() == 0 {
                            let mut msg = format!(
                                "Nessuna immagine DICOM valida trovata in {}.",
                                index.source_path.display()
                            );
                            if !index.warnings.is_empty() {
                                msg.push_str(&format!(" ({})", index.warnings[0]));
                            }
                            st.indexing = None;
                            st.indexed = None;
                            st.last_error = Some(msg);
                        } else {
                            info!(
                                "Indexed {} series ({} slices) in {} ms (used_dicomdir={})",
                                index.all_series().count(),
                                index.total_slices(),
                                index.elapsed_ms,
                                index.used_dicomdir
                            );
                            st.indexing = None;
                            st.start_previews(&index, ctx);
                            st.indexed = Some(index);
                            st.last_error = None;
                        }
                    }
                    Ok(Err(err)) => {
                        let source = job.source_path.display().to_string();
                        let msg = format!("Errore durante l'indicizzazione di {source}: {err:#}");
                        warn!("{msg}");
                        st.indexing = None;
                        st.indexed = None;
                        st.last_error = Some(msg);
                    }
                    Err(TryRecvError::Disconnected) => {
                        st.indexing = None;
                        st.last_error = Some(
                            "Il processo di indicizzazione si è interrotto inaspettatamente."
                                .into(),
                        );
                    }
                    Err(TryRecvError::Empty) => {
                        ctx.request_repaint_after(Duration::from_millis(40));
                    }
                }
            }
            st.poll_previews(ctx);
        }

        let mut action_pick_folder = false;
        let mut action_pick_file = false;
        let mut action_refresh = false;
        let mut action_cancel_index = false;
        let mut action_dismiss_error = false;
        let mut action_open_volume: Option<(PathBuf, MediaKind)> = None;
        let mut action_open_series: Option<String> = None;
        let logo_id = self.logo_texture.as_ref().map(egui::TextureHandle::id);

        let (indexing_info, indexed_snapshot, last_error, prev_hovered, preview_ids, last_refresh_at) =
            match &self.screen {
                AppScreen::Launcher(st) => {
                    let preview_ids: HashMap<String, Vec<Option<egui::TextureId>>> = st
                        .previews
                        .iter()
                        .map(|(uid, slots)| {
                            (
                                uid.clone(),
                                slots
                                    .iter()
                                    .map(|o| o.as_ref().map(egui::TextureHandle::id))
                                    .collect(),
                            )
                        })
                        .collect();
                    (
                        st.indexing.as_ref().map(|j| {
                            (
                                j.source_path.clone(),
                                j.media_kind,
                                j.started_at.elapsed().as_millis(),
                            )
                        }),
                        st.indexed.clone(),
                        st.last_error.clone(),
                        st.hovered_series_uid.clone(),
                        preview_ids,
                        st.last_refresh_at,
                    )
                }
                _ => return,
            };

        let mut next_hovered: Option<String> = None;

        // Launcher keyboard navigation (Up/Down moves highlighted row, Enter opens it).
        if let Some(index) = &indexed_snapshot {
            let uids: Vec<String> = index.all_series().map(|s| s.series_uid.clone()).collect();
            if !uids.is_empty() && !ctx.wants_keyboard_input() {
                let mut cur_idx = prev_hovered
                    .as_deref()
                    .and_then(|u| uids.iter().position(|x| x == u))
                    .unwrap_or(0);
                let mut nav_changed = false;
                let mut enter_pressed = false;
                ctx.input(|i| {
                    if i.key_pressed(egui::Key::ArrowDown) {
                        cur_idx = (cur_idx + 1).min(uids.len() - 1);
                        nav_changed = true;
                    }
                    if i.key_pressed(egui::Key::ArrowUp) {
                        cur_idx = cur_idx.saturating_sub(1);
                        nav_changed = true;
                    }
                    if i.key_pressed(egui::Key::Enter) {
                        enter_pressed = true;
                    }
                });
                if nav_changed {
                    next_hovered = Some(uids[cur_idx].clone());
                }
                if enter_pressed {
                    action_open_series = Some(uids[cur_idx].clone());
                }
            }
        }

        let effective_hovered = next_hovered.clone().or(prev_hovered);

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(DEEP_CHARCOAL))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let avail_w = ui.available_width();
                    let avail_h = ui.available_height();
                    let card_w = (avail_w - 48.0).clamp(320.0, 820.0);
                    let side_pad = ((avail_w - card_w) * 0.5).max(16.0);
                    let est_card_h = if let Some(index) = &indexed_snapshot {
                        let rows = index.all_series().count().min(7) as f32;
                        280.0 + rows * 66.0
                    } else {
                        300.0
                    };
                    let top_pad = ((avail_h - est_card_h) * 0.42).max(28.0);

                    ui.add_space(top_pad);
                    ui.horizontal(|ui| {
                        ui.add_space(side_pad);

                        // Isolate the card in an explicit top-down layout so nested Frames
                        // (header, 1px divider, body, hero card, series list) stack vertically
                        // instead of inheriting `ui.horizontal`'s left-to-right flow.
                        ui.allocate_ui_with_layout(
                            egui::vec2(card_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                egui::Frame::none()
                                    .fill(LAUNCHER_CARD_BG)
                                    .stroke(stroke(1.0, CRISP_BORDER))
                                    .rounding(egui::Rounding::same(14.0))
                                    .show(ui, |ui| {
                                        ui.set_width(card_w);

                                        // --- Card Top Chrome Header ---
                                        egui::Frame::none()
                                            .inner_margin(egui::Margin::symmetric(20.0, 14.0))
                                            .show(ui, |ui| {
                                                ui.set_width(card_w - 40.0);
                                                ui.horizontal(|ui| {
                                            if let Some(tid) = logo_id {
                                                ui.image(egui::load::SizedTexture::new(
                                                    tid,
                                                    egui::vec2(28.0, 28.0),
                                                ));
                                            }
                                            ui.add_space(4.0);
                                            ui.label(
                                                egui::RichText::new("SpeedyPACS")
                                                    .size(16.0)
                                                    .strong()
                                                    .color(ON_SURFACE),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    draw_pill(
                                                        ui,
                                                        &format!("v{APP_VERSION}"),
                                                        NEUTRAL_BADGE,
                                                        CRISP_BORDER,
                                                        ON_NEUTRAL_BADGE,
                                                        true,
                                                    );
                                                },
                                            );
                                        });
                                    });

                                // 1px divider
                                let (sep, _) = ui.allocate_exact_size(
                                    egui::vec2(card_w, 1.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(sep, 0.0, CRISP_BORDER);

                                // --- Card Body ---
                                egui::Frame::none()
                                    .inner_margin(egui::Margin::symmetric(24.0, 22.0))
                                    .show(ui, |ui| {
                                        ui.set_width(card_w - 48.0);

                                        // Explicit Error Banner (zero silent failures)
                                        if let Some(err) = &last_error {
                                            egui::Frame::none()
                                                .fill(RED_TINT)
                                                .stroke(stroke(1.0, ERROR_RED))
                                                .rounding(egui::Rounding::same(8.0))
                                                .inner_margin(egui::Margin::symmetric(14.0, 10.0))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(
                                                                egui::RichText::new(
                                                                    "Impossibile aprire lo studio",
                                                                )
                                                                .size(13.0)
                                                                .strong()
                                                                .color(ERROR_RED),
                                                            );
                                                            ui.label(
                                                                egui::RichText::new(err)
                                                                    .size(12.5)
                                                                    .color(ON_SURFACE),
                                                            );
                                                        });
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if ui
                                                                    .add(
                                                                        egui::Button::new(
                                                                            egui::RichText::new(
                                                                                "Chiudi",
                                                                            )
                                                                            .size(12.0),
                                                                        )
                                                                        .fill(ELEVATED_SURFACE)
                                                                        .stroke(stroke(
                                                                            1.0,
                                                                            CRISP_BORDER,
                                                                        )),
                                                                    )
                                                                    .clicked()
                                                                {
                                                                    action_dismiss_error = true;
                                                                }
                                                            },
                                                        );
                                                    });
                                                });
                                            ui.add_space(16.0);
                                        }

                                        // Hero Optical Media / Source Card
                                        render_hero_media_card(
                                            ui,
                                            indexing_info.as_ref(),
                                            indexed_snapshot.as_ref(),
                                            &volumes,
                                            &mut action_pick_folder,
                                            &mut action_pick_file,
                                            &mut action_cancel_index,
                                        );

                                        // Volume switcher chips if multiple removable/optical drives exist
                                        if volumes.len() > 1 || (indexed_snapshot.is_some() && !volumes.is_empty()) {
                                            let active_root =
                                                indexed_snapshot.as_ref().map(|i| &i.source_path);
                                            let other_vols: Vec<&VolumeSource> = volumes
                                                .iter()
                                                .filter(|v| Some(&v.mount_path) != active_root)
                                                .collect();
                                            if !other_vols.is_empty() {
                                                ui.add_space(10.0);
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.label(
                                                        egui::RichText::new("Altri volumi:")
                                                            .size(12.0)
                                                            .color(ON_SURFACE_VARIANT),
                                                    );
                                                    for vol in other_vols {
                                                        let (btn_bg, btn_border, fg) = if vol.has_dicomdir {
                                                            (SUCCESS_CONTAINER, READY_EMERALD, ON_SUCCESS_CONTAINER)
                                                        } else {
                                                            (ELEVATED_SURFACE, CRISP_BORDER, ON_SURFACE)
                                                        };
                                                        let chip_resp = egui::Frame::none()
                                                            .fill(btn_bg)
                                                            .stroke(stroke(1.0, btn_border))
                                                            .rounding(egui::Rounding::same(6.0))
                                                            .inner_margin(egui::Margin::symmetric(8.0, 4.0))
                                                            .show(ui, |ui| {
                                                                ui.horizontal(|ui| {
                                                                    ui.spacing_mut().item_spacing.x = 5.0;
                                                                    if vol.has_dicomdir {
                                                                        paint_status_dot(ui, READY_EMERALD);
                                                                    }
                                                                    ui.label(
                                                                        egui::RichText::new(&vol.label)
                                                                            .monospace()
                                                                            .size(11.5)
                                                                            .color(fg),
                                                                    );
                                                                });
                                                            })
                                                            .response;
                                                        let interact = ui.interact(
                                                            chip_resp.rect,
                                                            ui.id().with("vol_chip").with(&vol.mount_path),
                                                            egui::Sense::click(),
                                                        );
                                                        if interact.hovered() {
                                                            ui.painter().rect_stroke(
                                                                chip_resp.rect,
                                                                6.0,
                                                                stroke(1.0, CLINICAL_BLUE),
                                                            );
                                                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                                        }
                                                        if interact.clicked() {
                                                            action_open_volume = Some((
                                                                vol.mount_path.clone(),
                                                                vol.kind,
                                                            ));
                                                        }
                                                    }
                                                });
                                            }
                                        }

                                        // Inline Series Picker (Stitch Screen 1) when indexed
                                        if let Some(index) = &indexed_snapshot {
                                            ui.add_space(22.0);
                                            let all_series: Vec<&SeriesSummary> =
                                                index.all_series().collect();
                                            let count = all_series.len();

                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(
                                                        "Seleziona la Prima Serie da Caricare",
                                                    )
                                                    .size(13.0)
                                                    .strong()
                                                    .color(ON_SURFACE_VARIANT),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        ui.label(
                                                            egui::RichText::new(format!(
                                                                "{count} {}",
                                                                if count == 1 {
                                                                    "serie"
                                                                } else {
                                                                    "serie"
                                                                }
                                                            ))
                                                            .monospace()
                                                            .size(12.0)
                                                            .color(ON_SURFACE_VARIANT),
                                                        );
                                                    },
                                                );
                                            });
                                            ui.add_space(10.0);

                                            // Avoid nested ScrollArea collapse when 7 or fewer series exist.
                                            let mut render_rows = |ui: &mut egui::Ui| {
                                                for (i, series) in all_series.iter().enumerate() {
                                                    let show_primary = match &effective_hovered {
                                                        Some(h) => h == &series.series_uid,
                                                        None => i == 0,
                                                    };
                                                    let series_previews = preview_ids
                                                        .get(&series.series_uid)
                                                        .map(Vec::as_slice)
                                                        .unwrap_or(&[]);
                                                    let (clicked, hovered) =
                                                        render_launcher_series_row(
                                                            ui,
                                                            series,
                                                            series_previews,
                                                            show_primary,
                                                        );
                                                    if hovered {
                                                        next_hovered =
                                                            Some(series.series_uid.clone());
                                                    }
                                                    if clicked {
                                                        action_open_series =
                                                            Some(series.series_uid.clone());
                                                    }
                                                    if i + 1 < count {
                                                        ui.add_space(6.0);
                                                    }
                                                }
                                            };

                                            if count > 7 {
                                                egui::ScrollArea::vertical()
                                                    .id_salt("launcher_series_scroll")
                                                    .min_scrolled_height(340.0)
                                                    .max_height(380.0)
                                                    .auto_shrink([false, true])
                                                    .show(ui, &mut render_rows);
                                            } else {
                                                render_rows(ui);
                                            }

                                            ui.add_space(16.0);
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                paint_info_icon(ui, ON_SURFACE_VARIANT);
                                                ui.label(
                                                    egui::RichText::new(
                                                        "Le serie rimanenti verranno caricate automaticamente in background dopo l'apertura.",
                                                    )
                                                    .size(12.0)
                                                    .color(ON_SURFACE_VARIANT),
                                                );
                                            });
                                        } else if indexing_info.is_none() {
                                            // No study loaded yet: show detected non-DICOMDIR volumes if any, else compact refresh hint
                                            if !volumes.is_empty() {
                                                ui.add_space(16.0);
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        egui::RichText::new("Volumi rilevati")
                                                            .size(13.0)
                                                            .strong()
                                                            .color(ON_SURFACE_VARIANT),
                                                    );
                                                    ui.with_layout(
                                                        egui::Layout::right_to_left(
                                                            egui::Align::Center,
                                                        ),
                                                        |ui| {
                                                            if render_refresh_cd_button(
                                                                ui,
                                                                "Aggiorna",
                                                                last_refresh_at,
                                                                volumes.len(),
                                                            ) {
                                                                action_refresh = true;
                                                            }
                                                        },
                                                    );
                                                });
                                                ui.add_space(8.0);
                                                for (i, vol) in volumes.iter().enumerate() {
                                                    if render_launcher_volume_row(ui, vol) {
                                                        action_open_volume = Some((
                                                            vol.mount_path.clone(),
                                                            vol.kind,
                                                        ));
                                                    }
                                                    if i + 1 < volumes.len() {
                                                        ui.add_space(6.0);
                                                    }
                                                }
                                            } else {
                                                ui.add_space(14.0);
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        egui::RichText::new(
                                                            "Supporta DICOMDIR (<50 ms) e file .dcm o senza estensione.",
                                                        )
                                                        .size(12.5)
                                                        .color(ON_SURFACE_VARIANT),
                                                    );
                                                    ui.with_layout(
                                                        egui::Layout::right_to_left(
                                                            egui::Align::Center,
                                                        ),
                                                        |ui| {
                                                            if render_refresh_cd_button(
                                                                ui,
                                                                "Aggiorna CD",
                                                                last_refresh_at,
                                                                volumes.len(),
                                                            ) {
                                                                action_refresh = true;
                                                            }
                                                        },
                                                    );
                                                });
                                            }
                                        }
                                    });
                            });
                            },
                        );
                    });
                    ui.add_space(32.0);
                });
            });

        if let AppScreen::Launcher(st) = &mut self.screen {
            st.hovered_series_uid = next_hovered.or(st.hovered_series_uid.take());
            if action_dismiss_error {
                st.last_error = None;
            }
            if action_cancel_index {
                st.indexing = None;
            }
        }
        if action_refresh {
            self.cd_watcher.refresh_now();
            if let AppScreen::Launcher(st) = &mut self.screen {
                st.last_refresh_at = Some(Instant::now());
            }
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        if let Some(series_uid) = action_open_series {
            if let Some(index) = indexed_snapshot {
                self.open_workspace(ctx, index, &series_uid);
                return;
            }
        }
        if let Some((path, kind)) = action_open_volume {
            self.start_indexing(ctx, path, Some(kind));
        } else if action_pick_folder {
            if let Some(folder) = rfd::FileDialog::new()
                .set_title("Seleziona CD o cartella DICOM")
                .pick_folder()
            {
                self.start_indexing(ctx, folder, None);
            }
        } else if action_pick_file {
            if let Some(file) = rfd::FileDialog::new()
                .set_title("Seleziona un file DICOM o DICOMDIR")
                .pick_file()
            {
                self.start_indexing(ctx, file, None);
            }
        }
    }

    // ========================================================================
    // Screen 2 & 3: Diagnostic Workspace (Toolbar + Thumbnails + Multi-Viewport)
    // ========================================================================

    fn show_workspace(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let mut return_to_launcher = false;
        let logo_id = self.logo_texture.as_ref().map(egui::TextureHandle::id);

        if let AppScreen::Workspace(ws) = &mut self.screen {
            ws.drain_loader_events(ctx);
            handle_workspace_screenshot(ctx, ws);

            if !ctx.wants_keyboard_input() {
                return_to_launcher = handle_workspace_shortcuts(ctx, ws);
            }

            if !return_to_launcher {
                // 1. Unified Slim Top Bar (Stitch Screens 2 & 3)
                let popover_trigger_rect =
                    show_workspace_top_bar(ctx, ws, logo_id, &mut return_to_launcher);

                if !return_to_launcher {
                    // Optional collapsible indexing warnings drawer
                    if ws.show_warnings && !ws.index.warnings.is_empty() {
                        show_warnings_banner(ctx, ws);
                    }

                    // 2. Collapsible Left Thumbnail Sidebar ("Serie e Coda Background")
                    if ws.sidebar_open {
                        show_series_sidebar(ctx, ws);
                    }

                    // 3. Pure #000000 Multi-Viewport Canvas (1×1, 1×2, 2×2, MPR 3-pane)
                    show_viewport_grid(ctx, frame, ws);

                    // 4. Floating W/L Preset & Manual Slider Popover (Stitch Screen 3)
                    if ws.wl_popover_open {
                        show_wl_popover(ctx, ws, popover_trigger_rect);
                    }

                    // 5. Floating Screenshot/Action Toast
                    show_workspace_toast(ctx, ws);
                }
            }
        }

        if return_to_launcher {
            let kept_index = match &self.screen {
                AppScreen::Workspace(ws) => Some(ws.index.clone()),
                _ => None,
            };
            self.transition_to_launcher(Some(ctx), kept_index, None);
            ctx.request_repaint();
        }
    }
}

impl eframe::App for DcmApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Release GPU textures retired two frames ago; current frame keeps previous ones
        // alive until after `egui-wgpu` submits the command buffer.
        self.retiring_textures_prev.clear();
        std::mem::swap(&mut self.retiring_textures_prev, &mut self.retiring_textures);

        self.handle_dropped_files(ctx);

        match &self.screen {
            AppScreen::Launcher(_) => self.show_launcher(ctx),
            AppScreen::Workspace(_) => self.show_workspace(ctx, frame),
        }

        Self::paint_drop_hover_overlay(ctx);
    }
}

// ============================================================================
// Launcher Sub-Components
// ============================================================================

fn render_hero_media_card(
    ui: &mut egui::Ui,
    indexing: Option<&(PathBuf, MediaKind, u128)>,
    indexed: Option<&IndexResult>,
    volumes: &[VolumeSource],
    action_pick_folder: &mut bool,
    action_pick_file: &mut bool,
    action_cancel_index: &mut bool,
) {
    let is_ready = indexed.is_some();
    let is_indexing = indexing.is_some();

    egui::Frame::none()
        .fill(ELEVATED_SURFACE)
        .stroke(stroke(1.0, CRISP_BORDER))
        .rounding(egui::Rounding::same(10.0))
        .inner_margin(egui::Margin::symmetric(18.0, 14.0))
        .show(ui, |ui| {
            let inner_w = ui.available_width();
            let row_h = 86.0;
            let (row, _) =
                ui.allocate_exact_size(egui::vec2(inner_w, row_h), egui::Sense::hover());

            // 1. Left 46x46 optical disc icon box (flush left, exact vertical center)
            let icon_rect = egui::Rect::from_center_size(
                egui::pos2(row.left() + 23.0, row.center().y),
                egui::vec2(46.0, 46.0),
            );
            let (box_bg, box_border, disc_fg) = if is_ready {
                (SUCCESS_CONTAINER, READY_EMERALD, ON_SUCCESS_CONTAINER)
            } else if is_indexing {
                (PRIMARY_CONTAINER, CLINICAL_BLUE, ON_PRIMARY_CONTAINER)
            } else {
                (ELEVATED_HOVER, CRISP_BORDER, ON_SURFACE_VARIANT)
            };
            ui.painter()
                .rect(icon_rect, 10.0, box_bg, stroke(1.0, box_border));
            if is_indexing {
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(icon_rect), |ui| {
                    ui.centered_and_justified(|ui| {
                        ui.add(egui::Spinner::new().size(20.0).color(CLINICAL_BLUE));
                    });
                });
            } else {
                draw_optical_disc_icon(ui.painter(), icon_rect.center(), 13.0, disc_fg);
            }

            // 2. Right action column (flush right, exact vertical center)
            let right_w = 204.0;
            let right_rect = egui::Rect::from_min_max(
                egui::pos2(row.right() - right_w, row.top()),
                row.max,
            );
            ui.allocate_new_ui(
                egui::UiBuilder::new()
                    .max_rect(right_rect)
                    .layout(egui::Layout::top_down(egui::Align::Center)),
                |ui| {
                    ui.set_width(right_w);
                    if is_indexing {
                        ui.add_space(26.0);
                        let cancel = egui::Button::new(
                            egui::RichText::new("Annulla").size(12.5).color(ON_SURFACE),
                        )
                        .fill(ELEVATED_HOVER)
                        .stroke(stroke(1.0, CRISP_BORDER))
                        .rounding(egui::Rounding::same(6.0))
                        .min_size(egui::vec2(128.0, 34.0));
                        let r = ui.add(cancel);
                        if r.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if r.clicked() {
                            *action_cancel_index = true;
                        }
                    } else {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        ui.add_space(4.0);
                        let (btn_bg, btn_border) = if is_ready {
                            (ELEVATED_HOVER, OUTLINE_STRONG)
                        } else {
                            (PRIMARY_BLUE, PRIMARY_BLUE)
                        };
                        let browse = egui::Button::new(
                            egui::RichText::new("Sfoglia Cartella Locale...")
                                .size(12.5)
                                .strong()
                                .color(ON_SURFACE),
                        )
                        .fill(btn_bg)
                        .stroke(stroke(1.0, btn_border))
                        .rounding(egui::Rounding::same(6.0))
                        .min_size(egui::vec2(right_w, 36.0));
                        let r = ui.add(browse);
                        if r.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if r.clicked() {
                            *action_pick_folder = true;
                        }
                        ui.add_space(7.0);
                        let link = ui.add(egui::Link::new(
                            egui::RichText::new("Apri file DICOM / DICOMDIR...")
                                .size(11.0)
                                .color(ON_PRIMARY_CONTAINER),
                        ));
                        if link.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if link.clicked() {
                            *action_pick_file = true;
                        }
                        ui.add_space(1.0);
                        ui.label(
                            egui::RichText::new("oppure trascina qui una cartella")
                                .size(10.5)
                                .color(ON_SURFACE_VARIANT),
                        );
                    }
                },
            );

            // 3. Middle info column (exact vertical center, fills space between icon and actions)
            let mid_rect = egui::Rect::from_min_max(
                egui::pos2(icon_rect.right() + 14.0, row.top()),
                egui::pos2(
                    (right_rect.left() - 16.0).max(icon_rect.right() + 90.0),
                    row.bottom(),
                ),
            );
            ui.allocate_new_ui(
                egui::UiBuilder::new()
                    .max_rect(mid_rect)
                    .layout(egui::Layout::top_down(egui::Align::LEFT)),
                |ui| {
                    ui.set_width(mid_rect.width());
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.add_space(13.0);
                    if let Some((path, kind, elapsed_ms)) = indexing {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            paint_status_dot(ui, CLINICAL_BLUE);
                            ui.label(
                                egui::RichText::new("Indicizzazione in corso...")
                                    .size(12.0)
                                    .strong()
                                    .color(ON_PRIMARY_CONTAINER),
                            );
                        });
                        let name = path_display_name(path);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(name)
                                    .size(17.0)
                                    .strong()
                                    .color(ON_SURFACE),
                            )
                            .truncate(),
                        );
                        ui.label(
                            egui::RichText::new(format!("{} · {} ms", kind.label(), elapsed_ms))
                                .monospace()
                                .size(11.5)
                                .color(ON_SURFACE_VARIANT),
                        );
                    } else if let Some(index) = indexed {
                        let status_text = if index.media_kind.is_optical() {
                            "CD-ROM Rilevato"
                        } else {
                            "Studio DICOM Pronto"
                        };
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            paint_status_dot(ui, READY_EMERALD);
                            ui.label(
                                egui::RichText::new(status_text)
                                    .size(12.0)
                                    .strong()
                                    .color(READY_EMERALD),
                            );
                        });
                        let vol_label = volume_title_for_index(index, volumes);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(vol_label)
                                    .size(17.5)
                                    .strong()
                                    .color(ON_SURFACE),
                            )
                            .truncate(),
                        );
                        let method = if index.used_dicomdir {
                            format!("DICOMDIR indicizzato in {} ms", index.elapsed_ms)
                        } else {
                            format!("Header scan in {} ms", index.elapsed_ms)
                        };
                        let patient_count = count_unique_patients(index);
                        let study_count = index.studies.len();
                        let p_lbl = if patient_count == 1 {
                            "1 Paziente".to_string()
                        } else {
                            format!("{patient_count} Pazienti")
                        };
                        let s_lbl = if study_count == 1 {
                            "1 Studio".to_string()
                        } else {
                            format!("{study_count} Studi")
                        };
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!("{method} · {p_lbl} · {s_lbl}"))
                                    .monospace()
                                    .size(11.5)
                                    .color(ON_SURFACE_VARIANT),
                            )
                            .truncate(),
                        );
                    } else {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            paint_status_dot(ui, ON_SURFACE_VARIANT);
                            ui.label(
                                egui::RichText::new("In attesa di supporto")
                                    .size(12.0)
                                    .strong()
                                    .color(ON_SURFACE_VARIANT),
                            );
                        });
                        ui.label(
                            egui::RichText::new("Nessun CD DICOM inserito")
                                .size(17.0)
                                .strong()
                                .color(ON_SURFACE),
                        );
                        ui.label(
                            egui::RichText::new(
                                "Inserisci un CD/DVD o seleziona una cartella locale.",
                            )
                            .size(12.0)
                            .color(ON_SURFACE_VARIANT),
                        );
                    }
                },
            );
        });
}

fn render_launcher_series_row(
    ui: &mut egui::Ui,
    series: &SeriesSummary,
    previews: &[Option<egui::TextureId>],
    show_primary_cta: bool,
) -> (bool, bool) {
    let row_h = 60.0;
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, row_h), egui::Sense::click());
    // Use rect pointer check so hovering the CTA button never steals row hover/flickers.
    let hovered = ui.rect_contains_pointer(rect);

    let bg = if hovered {
        ELEVATED_HOVER
    } else {
        ELEVATED_SURFACE
    };
    let border = if hovered || show_primary_cta {
        stroke(1.0, CLINICAL_BLUE)
    } else {
        stroke(1.0, CRISP_BORDER)
    };
    ui.painter().rect(rect, 8.0, bg, border);

    let mut cta_clicked = false;
    let inner_rect = rect.shrink2(egui::vec2(14.0, 0.0));
    let right_reserve = 118.0;
    let preview_count = series.slice_count().min(3);
    let preview_size = 42.0;
    let preview_gap = 4.0;
    let show_previews = width >= 540.0 && preview_count > 0;
    let previews_w = if show_previews {
        preview_count as f32 * preview_size + (preview_count.saturating_sub(1)) as f32 * preview_gap
    } else {
        0.0
    };
    let previews_right = inner_rect.right() - right_reserve - 10.0;
    let left_max_x = if show_previews {
        (previews_right - previews_w - 12.0).max(inner_rect.left() + 120.0)
    } else {
        (inner_rect.right() - right_reserve).max(inner_rect.left() + 80.0)
    };

    let left_rect = egui::Rect::from_min_max(inner_rect.min, egui::pos2(left_max_x, inner_rect.max.y));
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.horizontal_centered(|ui| {
            let modality = if series.modality.trim().is_empty() {
                "OT"
            } else {
                series.modality.trim()
            };
            let (m_bg, m_fg) = stitch_modality_colors(modality);
            draw_pill(ui, modality, m_bg, egui::Color32::TRANSPARENT, m_fg, true);

            if let Some(num) = series.series_number {
                ui.label(
                    egui::RichText::new(format!("#{num}"))
                        .monospace()
                        .size(12.0)
                        .color(ON_SURFACE_VARIANT),
                );
            }

            ui.add_space(4.0);
            let desc = series_display_desc(series);
            let count = series.slice_count();
            let count_txt = if count == 1 {
                "1 img".to_string()
            } else {
                format!("{count} img")
            };
            ui.vertical(|ui| {
                ui.add_space(11.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(truncate_chars(&desc, 38))
                            .size(13.0)
                            .strong()
                            .color(ON_SURFACE),
                    )
                    .truncate(),
                );
                ui.label(
                    egui::RichText::new(count_txt)
                        .monospace()
                        .size(11.0)
                        .color(ON_SURFACE_VARIANT),
                );
            });
        });
    });

    if show_previews {
        let start_x = previews_right - previews_w;
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        for slot in 0..preview_count {
            let px = start_x + slot as f32 * (preview_size + preview_gap);
            let thumb_rect = egui::Rect::from_center_size(
                egui::pos2(px + preview_size * 0.5, inner_rect.center().y),
                egui::vec2(preview_size, preview_size),
            );
            ui.painter().rect_filled(thumb_rect, 5.0, VIEWPORT_BLACK);
            if let Some(Some(tid)) = previews.get(slot) {
                ui.painter()
                    .image(*tid, thumb_rect.shrink(1.0), uv, egui::Color32::WHITE);
            } else {
                ui.painter().rect_filled(
                    thumb_rect.shrink(1.0),
                    4.0,
                    egui::Color32::from_rgb(0x13, 0x16, 0x1C),
                );
            }
            ui.painter()
                .rect_stroke(thumb_rect, 5.0, stroke(1.0, WORKSPACE_BORDER));
        }
    }

    if show_primary_cta {
        let cta_rect = egui::Rect::from_center_size(
            egui::pos2(inner_rect.right() - 54.0, inner_rect.center().y),
            egui::vec2(108.0, 30.0),
        );
        let cta_resp = ui.interact(
            cta_rect,
            ui.id().with("cta").with(&series.series_uid),
            egui::Sense::click(),
        );
        let cta_bg = if cta_resp.hovered() {
            CLINICAL_BLUE
        } else {
            PRIMARY_BLUE
        };
        ui.painter().rect_filled(cta_rect, 6.0, cta_bg);
        let galley = ui.painter().layout_no_wrap(
            "Apri Prima".to_string(),
            egui::FontId::proportional(12.5),
            ON_SURFACE,
        );
        let total_w = galley.size().x + 14.0;
        let start_x = cta_rect.center().x - total_w * 0.5;
        ui.painter().galley(
            egui::pos2(start_x, cta_rect.center().y - galley.size().y * 0.5),
            galley,
            ON_SURFACE,
        );
        paint_arrow_right(
            ui.painter(),
            egui::pos2(start_x + total_w - 5.0, cta_rect.center().y),
            9.0,
            ON_SURFACE,
        );
        if cta_resp.clicked() {
            cta_clicked = true;
        }
    }

    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    (resp.clicked() || cta_clicked, hovered)
}

fn render_launcher_volume_row(ui: &mut egui::Ui, vol: &VolumeSource) -> bool {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 48.0), egui::Sense::click());
    let hovered = ui.rect_contains_pointer(rect);
    let bg = if hovered {
        ELEVATED_HOVER
    } else {
        ELEVATED_SURFACE
    };
    let border_col = if hovered {
        CLINICAL_BLUE
    } else if vol.has_dicomdir {
        READY_EMERALD
    } else {
        CRISP_BORDER
    };
    ui.painter().rect(rect, 8.0, bg, stroke(1.0, border_col));

    let inner = rect.shrink2(egui::vec2(14.0, 0.0));
    let cta_rect = egui::Rect::from_center_size(
        egui::pos2(inner.right() - 48.0, inner.center().y),
        egui::vec2(96.0, 30.0),
    );
    let left_rect = egui::Rect::from_min_max(
        inner.min,
        egui::pos2((cta_rect.left() - 8.0).max(inner.left() + 80.0), inner.max.y),
    );

    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.horizontal_centered(|ui| {
            let kind_lbl = if vol.kind.is_optical() {
                "CD/DVD"
            } else {
                "VOL"
            };
            let (bg_b, fg_b) = if vol.has_dicomdir {
                (SUCCESS_CONTAINER, ON_SUCCESS_CONTAINER)
            } else {
                (NEUTRAL_BADGE, ON_NEUTRAL_BADGE)
            };
            draw_pill(ui, kind_lbl, bg_b, egui::Color32::TRANSPARENT, fg_b, true);
            ui.label(
                egui::RichText::new(&vol.label)
                    .size(13.5)
                    .strong()
                    .color(ON_SURFACE),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(vol.mount_path.display().to_string())
                        .monospace()
                        .size(11.5)
                        .color(ON_SURFACE_VARIANT),
                )
                .truncate(),
            );
        });
    });

    let cta_resp = ui.interact(
        cta_rect,
        ui.id().with("vol_cta").with(&vol.mount_path),
        egui::Sense::click(),
    );
    let cta_bg = if cta_resp.hovered() {
        CLINICAL_BLUE
    } else {
        PRIMARY_BLUE
    };
    ui.painter().rect_filled(cta_rect, 6.0, cta_bg);
    let cta_label = if vol.kind.is_optical() {
        "Apri CD"
    } else {
        "Apri"
    };
    let galley = ui.painter().layout_no_wrap(
        cta_label.to_string(),
        egui::FontId::proportional(12.5),
        ON_SURFACE,
    );
    let total_w = galley.size().x + 14.0;
    let start_x = cta_rect.center().x - total_w * 0.5;
    ui.painter().galley(
        egui::pos2(start_x, cta_rect.center().y - galley.size().y * 0.5),
        galley,
        ON_SURFACE,
    );
    paint_arrow_right(
        ui.painter(),
        egui::pos2(start_x + total_w - 5.0, cta_rect.center().y),
        9.0,
        ON_SURFACE,
    );

    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked() || cta_resp.clicked()
}

// ============================================================================
// Workspace Sub-Views (Stitch Screens 2 & 3)
// ============================================================================

fn handle_workspace_shortcuts(ctx: &egui::Context, ws: &mut WorkspaceState) -> bool {
    let mut should_exit = false;
    ctx.input(|i| {
        if i.key_pressed(egui::Key::Escape) {
            if ws.wl_popover_open {
                ws.wl_popover_open = false;
            } else {
                should_exit = true;
            }
            return;
        }
        if i.key_pressed(egui::Key::B) {
            ws.sidebar_open = !ws.sidebar_open;
        }
        if i.key_pressed(egui::Key::M) {
            if ws.layout == ViewportLayout::Mpr3 {
                ws.set_layout(ViewportLayout::Single);
            } else {
                ws.set_layout(ViewportLayout::Mpr3);
            }
        }
        if i.key_pressed(egui::Key::I) {
            if ws.layout == ViewportLayout::Mpr3 {
                if let Some(mpr) = &mut ws.mpr {
                    mpr.toggle_invert_all();
                }
            } else {
                let active = ws.active_pane;
                if ws.panes[active].series_uid.is_some() {
                    ws.panes[active].transform.invert = !ws.panes[active].transform.invert;
                }
            }
        }
        if i.key_pressed(egui::Key::R) {
            ws.reset_active_pane();
        }
        if i.key_pressed(egui::Key::Num0) {
            ws.apply_auto_window_level();
        }
        let preset_keys = [
            egui::Key::Num1,
            egui::Key::Num2,
            egui::Key::Num3,
            egui::Key::Num4,
            egui::Key::Num5,
        ];
        for (idx, key) in preset_keys.iter().enumerate() {
            if i.key_pressed(*key) {
                ws.apply_preset(idx);
            }
        }
        if ws.layout == ViewportLayout::Mpr3 {
            if let Some(mpr) = &mut ws.mpr {
                if let Some(vol) = &mpr.volume {
                    let plane = MprPlane::from_index(mpr.active_plane);
                    let max_idx = vol.slice_count(plane).saturating_sub(1);
                    let axis = match plane {
                        MprPlane::Axial => 2,
                        MprPlane::Coronal => 1,
                        MprPlane::Sagittal => 0,
                    };
                    if i.key_pressed(egui::Key::ArrowUp) || i.key_pressed(egui::Key::ArrowRight) {
                        mpr.cursor[axis] = (mpr.cursor[axis] + 1).min(max_idx);
                    }
                    if i.key_pressed(egui::Key::ArrowDown) || i.key_pressed(egui::Key::ArrowLeft) {
                        mpr.cursor[axis] = mpr.cursor[axis].saturating_sub(1);
                    }
                    if i.key_pressed(egui::Key::Home) {
                        mpr.cursor[axis] = 0;
                    }
                    if i.key_pressed(egui::Key::End) {
                        mpr.cursor[axis] = max_idx;
                    }
                }
            }
            return;
        }
        let active = ws.active_pane;
        if ws.panes[active].series_uid.is_none() {
            return;
        }
        if i.key_pressed(egui::Key::ArrowUp) || i.key_pressed(egui::Key::ArrowRight) {
            ws.step_active_slices(active, 1);
        }
        if i.key_pressed(egui::Key::ArrowDown) || i.key_pressed(egui::Key::ArrowLeft) {
            ws.step_active_slices(active, -1);
        }
        if i.key_pressed(egui::Key::Home) {
            ws.set_pane_slice(active, 0);
        }
        if i.key_pressed(egui::Key::End) {
            if let Some(uid) = &ws.panes[active].series_uid {
                if let Some(series) = ws.index.find_series(uid) {
                    ws.set_pane_slice(active, series.slice_count().saturating_sub(1));
                }
            }
        }
    });
    should_exit
}

fn show_workspace_top_bar(
    ctx: &egui::Context,
    ws: &mut WorkspaceState,
    logo_id: Option<egui::TextureId>,
    return_to_launcher: &mut bool,
) -> Option<egui::Rect> {
    let mut popover_anchor = None;
    let source_label = path_display_name(&ws.index.source_path);
    let warnings_count = ws.index.warnings.len();
    let (current_wl, current_ww, current_invert, active_preset) = ws.current_wl_ww_invert_preset();

    egui::TopBottomPanel::top("speedypacs_top_bar")
        .exact_height(46.0)
        .frame(
            egui::Frame::none()
                .fill(DEEP_CHARCOAL)
                .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                .stroke(stroke(1.0, WORKSPACE_BORDER)),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                // --- Left: Back + Logo + Source Pill ---
                let (back_rect, back_resp) =
                    ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::click());
                ui.painter().rect(
                    back_rect,
                    6.0,
                    if back_resp.hovered() {
                        ELEVATED_HOVER
                    } else {
                        ELEVATED_SURFACE
                    },
                    stroke(
                        1.0,
                        if back_resp.hovered() {
                            OUTLINE_STRONG
                        } else {
                            CRISP_BORDER
                        },
                    ),
                );
                paint_arrow_left(ui.painter(), back_rect.center(), 11.0, ON_SURFACE);
                if back_resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if back_resp
                    .on_hover_text("Torna al Launcher (Esc)")
                    .clicked()
                {
                    *return_to_launcher = true;
                }

                if let Some(tid) = logo_id {
                    ui.image(egui::load::SizedTexture::new(tid, egui::vec2(20.0, 20.0)));
                }

                // Source status pill (emerald dot when optical/DICOMDIR)
                egui::Frame::none()
                    .fill(ELEVATED_SURFACE)
                    .stroke(stroke(1.0, CRISP_BORDER))
                    .rounding(egui::Rounding::same(6.0))
                    .inner_margin(egui::Margin::symmetric(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            paint_status_dot(
                                ui,
                                if ws.index.used_dicomdir || ws.index.media_kind.is_optical() {
                                    READY_EMERALD
                                } else {
                                    CLINICAL_BLUE
                                },
                            );
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(truncate_chars(&source_label, 22))
                                        .monospace()
                                        .size(11.5)
                                        .color(ON_SURFACE),
                                )
                                .truncate(),
                            );
                        });
                    });

                if warnings_count > 0 {
                    let w_text = format!("{warnings_count}");
                    let galley = ui.painter().layout_no_wrap(
                        w_text,
                        egui::FontId::monospace(11.5),
                        STREAM_AMBER,
                    );
                    let w_size = egui::vec2(galley.size().x + 28.0, 26.0);
                    let (w_rect, w_resp) = ui.allocate_exact_size(w_size, egui::Sense::click());
                    ui.painter().rect(
                        w_rect,
                        6.0,
                        AMBER_TINT,
                        stroke(1.0, STREAM_AMBER),
                    );
                    paint_warning_triangle(
                        ui.painter(),
                        egui::pos2(w_rect.left() + 12.0, w_rect.center().y),
                        11.0,
                        STREAM_AMBER,
                    );
                    ui.painter().galley(
                        egui::pos2(w_rect.left() + 21.0, w_rect.center().y - galley.size().y * 0.5),
                        galley,
                        STREAM_AMBER,
                    );
                    if w_resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if w_resp
                        .on_hover_text("Mostra/nascondi avvisi di indicizzazione")
                        .clicked()
                    {
                        ws.show_warnings = !ws.show_warnings;
                    }
                }

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                // --- Center-Left: Tools (all with crisp vector icons) ---
                if icon_toolbar_btn(
                    ui,
                    "W/L",
                    ws.tool == PointerTool::WindowLevel,
                    paint_wl_icon,
                )
                .on_hover_text("Trascina sinistro: Window / Level (Alt = fine)")
                .clicked()
                {
                    ws.tool = PointerTool::WindowLevel;
                }
                if icon_toolbar_btn(ui, "Sposta", ws.tool == PointerTool::Pan, paint_pan_icon)
                    .on_hover_text("Trascina sinistro: Sposta immagine")
                    .clicked()
                {
                    ws.tool = PointerTool::Pan;
                }
                if icon_toolbar_btn(ui, "Zoom", ws.tool == PointerTool::Zoom, paint_zoom_icon)
                    .on_hover_text("Trascina verticale, rotella o pinch: Zoom")
                    .clicked()
                {
                    ws.tool = PointerTool::Zoom;
                }
                if icon_toolbar_btn(ui, "Inverti", current_invert, paint_invert_icon)
                    .on_hover_text("Inverti scala di grigi (I)")
                    .clicked()
                {
                    if ws.layout == ViewportLayout::Mpr3 {
                        if let Some(mpr) = &mut ws.mpr {
                            mpr.toggle_invert_all();
                        }
                    } else {
                        let idx = ws.active_pane;
                        ws.panes[idx].transform.invert = !ws.panes[idx].transform.invert;
                    }
                }
                if icon_toolbar_btn(ui, "Reset", false, paint_reset_icon)
                    .on_hover_text("Reset vista, zoom e W/L (R)")
                    .clicked()
                {
                    ws.reset_active_pane();
                }

                ui.add_space(2.0);
                if icon_toolbar_btn(
                    ui,
                    "MPR",
                    ws.layout == ViewportLayout::Mpr3,
                    paint_mpr_icon,
                )
                .on_hover_text("Ricostruzione MPR a 3 piani della serie selezionata (M)")
                .clicked()
                {
                    if ws.layout == ViewportLayout::Mpr3 {
                        ws.set_layout(ViewportLayout::Single);
                    } else {
                        ws.set_layout(ViewportLayout::Mpr3);
                    }
                }

                if matches!(
                    ws.layout,
                    ViewportLayout::Split1x2 | ViewportLayout::Grid2x2
                ) {
                    if icon_toolbar_btn(ui, "Sincronizza", ws.sync_scroll, paint_sync_icon)
                        .on_hover_text("Sincronizza scorrimento slice tra i pannelli")
                        .clicked()
                    {
                        ws.sync_scroll = !ws.sync_scroll;
                    }
                }

                // --- Right: Screenshot + Layout Switcher + W/L Popover + Quick Presets ---
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Camera Screenshot button (captures full window or falls back to viewport PNG)
                    if icon_only_toolbar_btn(ui, ws.pending_screenshot.is_some(), paint_camera_icon)
                        .on_hover_text("Screenshot (salva immagine PNG)")
                        .clicked()
                    {
                        ws.wl_popover_open = false;
                        ws.pending_screenshot = Some(Instant::now());
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
                    }

                    ui.add_space(2.0);

                    // Layout switcher buttons (2×2, 1×2, 1×1 drawn right-to-left)
                    if draw_layout_icon_btn(
                        ui,
                        ViewportLayout::Grid2x2,
                        ws.layout == ViewportLayout::Grid2x2,
                    )
                    .on_hover_text("Griglia 2×2")
                    .clicked()
                    {
                        ws.set_layout(ViewportLayout::Grid2x2);
                    }
                    if draw_layout_icon_btn(
                        ui,
                        ViewportLayout::Split1x2,
                        ws.layout == ViewportLayout::Split1x2,
                    )
                    .on_hover_text("Comparativa 1×2")
                    .clicked()
                    {
                        ws.set_layout(ViewportLayout::Split1x2);
                    }
                    if draw_layout_icon_btn(
                        ui,
                        ViewportLayout::Single,
                        ws.layout == ViewportLayout::Single,
                    )
                    .on_hover_text("Vista singola 1×1")
                    .clicked()
                    {
                        ws.set_layout(ViewportLayout::Single);
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    // W/L Dropdown trigger (Stitch Screen 3, crisp vector chevron)
                    let dropdown_label = if let Some(idx) = active_preset {
                        let p = CT_PRESETS[idx];
                        format!(
                            "{} {:.0}/{:.0}",
                            preset_display_name(p.name),
                            p.level,
                            p.width
                        )
                    } else {
                        format!("WL {:.0} / WW {:.0}", current_wl, current_ww)
                    };
                    let dd_fg = if ws.wl_popover_open {
                        ON_PRIMARY_CONTAINER
                    } else {
                        ON_SURFACE
                    };
                    let dd_galley = ui.painter().layout_no_wrap(
                        dropdown_label,
                        egui::FontId::monospace(11.5),
                        dd_fg,
                    );
                    let dd_size = egui::vec2(dd_galley.size().x + 30.0, 26.0);
                    let (dd_rect, dd_resp) = ui.allocate_exact_size(dd_size, egui::Sense::click());
                    ui.painter().rect(
                        dd_rect,
                        6.0,
                        if ws.wl_popover_open {
                            PRIMARY_CONTAINER
                        } else if dd_resp.hovered() {
                            ELEVATED_HOVER
                        } else {
                            ELEVATED_SURFACE
                        },
                        stroke(
                            1.0,
                            if ws.wl_popover_open {
                                CLINICAL_BLUE
                            } else if dd_resp.hovered() {
                                OUTLINE_STRONG
                            } else {
                                CRISP_BORDER
                            },
                        ),
                    );
                    ui.painter().galley(
                        egui::pos2(dd_rect.left() + 10.0, dd_rect.center().y - dd_galley.size().y * 0.5),
                        dd_galley,
                        dd_fg,
                    );
                    paint_chevron_down(
                        ui.painter(),
                        egui::pos2(dd_rect.right() - 12.0, dd_rect.center().y),
                        8.0,
                        dd_fg,
                    );
                    if dd_resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    let dd_resp = dd_resp.on_hover_text("Apri menu Preset W/L e regolazione manuale");
                    if dd_resp.clicked() {
                        ws.wl_popover_open = !ws.wl_popover_open;
                    }
                    popover_anchor = Some(dd_resp.rect);

                    // Show quick preset pills on wider windows when in 1×1 mode
                    if ui.available_width() > 380.0 && ws.layout == ViewportLayout::Single {
                        ui.add_space(4.0);
                        // Right-to-left order: Encefalo, Tessuti Molli, Osso, Polmone
                        for &idx in &[3usize, 1, 2, 0] {
                            let p = CT_PRESETS[idx];
                            let is_sel = active_preset == Some(idx);
                            if toolbar_btn(ui, preset_display_name(p.name), is_sel)
                                .on_hover_text(format!(
                                    "WL {:.0} / WW {:.0}  [{}]",
                                    p.level, p.width, p.shortcut
                                ))
                                .clicked()
                            {
                                ws.apply_preset(idx);
                            }
                        }
                    }
                });
            });
        });

    popover_anchor
}

fn show_wl_popover(
    ctx: &egui::Context,
    ws: &mut WorkspaceState,
    anchor: Option<egui::Rect>,
) {
    let pos = anchor
        .map(|r| egui::pos2((r.right() - 280.0).max(12.0), r.bottom() + 6.0))
        .unwrap_or_else(|| egui::pos2(ctx.screen_rect().right() - 296.0, 52.0));

    let mut close = false;
    let active_idx = ws.active_pane;
    let (mut cur_wl, mut cur_ww, _cur_inv, cur_preset) = ws.current_wl_ww_invert_preset();
    let (data_min, data_max) = ws.current_data_range();
    let wl_min = (-1200.0_f32).min(data_min).min(cur_wl - 500.0);
    let wl_max = (2000.0_f32).max(data_max).max(cur_wl + 500.0);
    let ww_max = (4000.0_f32)
        .max((data_max - data_min).abs() * 1.5)
        .max(cur_ww * 1.4);

    let area_resp = egui::Area::new(egui::Id::new("speedypacs_wl_popover"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            egui::Frame::none()
                .fill(ELEVATED_SURFACE)
                .stroke(stroke(1.0, OUTLINE_STRONG))
                .rounding(egui::Rounding::same(10.0))
                .inner_margin(egui::Margin::symmetric(14.0, 12.0))
                .show(ui, |ui| {
                    ui.set_width(256.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Preset Standard")
                                .size(12.0)
                                .strong()
                                .color(ON_SURFACE_VARIANT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("Auto [0]")
                                            .monospace()
                                            .size(10.5)
                                            .color(ON_SURFACE_VARIANT),
                                    )
                                    .fill(DEEP_CHARCOAL)
                                    .stroke(stroke(1.0, CRISP_BORDER)),
                                )
                                .clicked()
                            {
                                ws.apply_auto_window_level();
                                close = true;
                            }
                        });
                    });
                    ui.add_space(6.0);

                    for (idx, preset) in CT_PRESETS.iter().enumerate() {
                        let is_sel = cur_preset == Some(idx);
                        let (row_rect, resp) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 30.0),
                            egui::Sense::click(),
                        );
                        let bg = if is_sel {
                            PRIMARY_CONTAINER
                        } else if resp.hovered() {
                            ELEVATED_HOVER
                        } else {
                            egui::Color32::TRANSPARENT
                        };
                        let border = if is_sel {
                            stroke(1.0, CLINICAL_BLUE)
                        } else {
                            egui::Stroke::NONE
                        };
                        ui.painter().rect(row_rect, 6.0, bg, border);

                        ui.allocate_new_ui(
                            egui::UiBuilder::new().max_rect(row_rect.shrink2(egui::vec2(8.0, 0.0))),
                            |ui| {
                                ui.horizontal_centered(|ui| {
                                    ui.label(
                                        egui::RichText::new(preset_display_name(preset.name))
                                            .size(12.5)
                                            .strong()
                                            .color(ON_SURFACE),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            draw_pill(
                                                ui,
                                                preset.shortcut,
                                                NEUTRAL_BADGE,
                                                CRISP_BORDER,
                                                ON_NEUTRAL_BADGE,
                                                true,
                                            );
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{:.0} / {:.0}",
                                                    preset.level, preset.width
                                                ))
                                                .monospace()
                                                .size(11.5)
                                                .color(ON_SURFACE_VARIANT),
                                            );
                                        },
                                    );
                                });
                            },
                        );

                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if resp.clicked() {
                            ws.apply_preset(idx);
                            close = true;
                        }
                    }

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);

                    ui.label(
                        egui::RichText::new("Regolazione Manuale")
                            .size(12.0)
                            .strong()
                            .color(ON_SURFACE_VARIANT),
                    );
                    ui.add_space(8.0);

                    let mut wl_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Livello (WL)")
                                .size(12.0)
                                .color(ON_SURFACE),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!("{cur_wl:.0}"))
                                    .monospace()
                                    .size(12.0)
                                    .color(ON_SURFACE),
                            );
                        });
                    });
                    ui.add_space(3.0);
                    if draw_stitch_slider(
                        ui,
                        egui::Id::new("wl_slider_track"),
                        &mut cur_wl,
                        wl_min,
                        wl_max,
                        false,
                    ) {
                        wl_changed = true;
                    }

                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Ampiezza (WW)")
                                .size(12.0)
                                .color(ON_SURFACE),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!("{cur_ww:.0}"))
                                    .monospace()
                                    .size(12.0)
                                    .color(ON_SURFACE),
                            );
                        });
                    });
                    ui.add_space(3.0);
                    if draw_stitch_slider(
                        ui,
                        egui::Id::new("ww_slider_track"),
                        &mut cur_ww,
                        1.0,
                        ww_max,
                        true,
                    ) {
                        wl_changed = true;
                    }

                    if wl_changed {
                        if ws.layout == ViewportLayout::Mpr3 {
                            if let Some(mpr) = &mut ws.mpr {
                                mpr.set_wl_all(cur_ww, cur_wl, None);
                            }
                        } else {
                            let pane = &mut ws.panes[active_idx];
                            pane.transform.window_level = cur_wl;
                            pane.transform.window_width = cur_ww.max(1.0);
                            pane.active_preset = None;
                            pane.pending_default_wl = false;
                        }
                    }
                });
        });

    // Close when clicking outside the popover & trigger button
    if ctx.input(|i| i.pointer.any_pressed()) {
        if let Some(pointer_pos) = ctx.input(|i| i.pointer.interact_pos()) {
            let inside_popover = area_resp.response.rect.contains(pointer_pos);
            let inside_anchor = anchor.is_some_and(|r| r.contains(pointer_pos));
            if !inside_popover && !inside_anchor {
                close = true;
            }
        }
    }
    if close {
        ws.wl_popover_open = false;
    }
}

fn show_warnings_banner(ctx: &egui::Context, ws: &mut WorkspaceState) {
    let mut close_clicked = false;
    egui::TopBottomPanel::top("speedypacs_warnings_drawer")
        .frame(
            egui::Frame::none()
                .fill(AMBER_TINT)
                .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                .stroke(stroke(1.0, STREAM_AMBER)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Avvisi di indicizzazione")
                        .strong()
                        .size(12.0)
                        .color(STREAM_AMBER),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("Nascondi").size(11.5))
                                .fill(ELEVATED_SURFACE),
                        )
                        .clicked()
                    {
                        close_clicked = true;
                    }
                });
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .max_height(80.0)
                .show(ui, |ui| {
                    for warning in &ws.index.warnings {
                        ui.label(
                            egui::RichText::new(format!("- {warning}"))
                                .monospace()
                                .size(11.0)
                                .color(ON_SURFACE),
                        );
                    }
                });
        });
    if close_clicked {
        ws.show_warnings = false;
    }
}

fn show_series_sidebar(ctx: &egui::Context, ws: &mut WorkspaceState) {
    let mut clicked_uid: Option<String> = None;
    let active_uid = ws.panes[ws.active_pane].series_uid.clone();
    let is_optical = ws.index.media_kind.is_optical();

    egui::SidePanel::left("speedypacs_series_sidebar")
        .default_width(248.0)
        .min_width(220.0)
        .max_width(340.0)
        .resizable(true)
        .frame(
            egui::Frame::none()
                .fill(DEEP_CHARCOAL)
                .inner_margin(egui::Margin::symmetric(10.0, 10.0))
                .stroke(stroke(1.0, WORKSPACE_BORDER)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Serie e Coda Background")
                        .size(12.5)
                        .strong()
                        .color(ON_SURFACE),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (col_rect, col_resp) =
                        ui.allocate_exact_size(egui::vec2(22.0, 22.0), egui::Sense::click());
                    if col_resp.hovered() {
                        ui.painter().rect_filled(col_rect, 5.0, ELEVATED_HOVER);
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    paint_chevron_horiz(
                        ui.painter(),
                        col_rect.center(),
                        8.0,
                        false,
                        ON_SURFACE_VARIANT,
                    );
                    if col_resp
                        .on_hover_text("Nascondi pannello serie (B)")
                        .clicked()
                    {
                        ws.sidebar_open = false;
                    }
                });
            });

            if let Some(study) = ws.index.studies.first() {
                let patient = format_patient_name(&study.patient_name);
                if !patient.is_empty() {
                    ui.label(
                        egui::RichText::new(patient)
                            .monospace()
                            .size(11.0)
                            .color(ON_SURFACE_VARIANT),
                    );
                }
                let date = format_dicom_date(&study.study_date);
                let idx_info = if ws.index.used_dicomdir {
                    format!("DICOMDIR · {} ms", ws.index.elapsed_ms)
                } else {
                    format!("Header · {} ms", ws.index.elapsed_ms)
                };
                let line = if date.is_empty() {
                    idx_info
                } else {
                    format!("Studio: {date} · {idx_info}")
                };
                ui.label(
                    egui::RichText::new(line)
                        .monospace()
                        .size(10.5)
                        .color(ON_SURFACE_VARIANT),
                );
            }

            ui.add_space(8.0);

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for study in &ws.index.studies {
                        for series in &study.series {
                            let is_active =
                                active_uid.as_deref() == Some(series.series_uid.as_str());
                            let progress = ws
                                .series_progress
                                .get(&series.series_uid)
                                .copied()
                                .unwrap_or(SeriesLoadProgress {
                                    loaded: 0,
                                    total: series.slice_count(),
                                    failed: 0,
                                });
                            let thumb_id = ws
                                .series_thumbnails
                                .get(&series.series_uid)
                                .map(egui::TextureHandle::id);

                            if render_sidebar_series_card(
                                ui, series, progress, thumb_id, is_active, is_optical,
                            ) {
                                clicked_uid = Some(series.series_uid.clone());
                            }
                            ui.add_space(8.0);
                        }
                    }
                });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            let cache_mb = ws.loader.cache().used_bytes() as f64 / (1024.0 * 1024.0);
            ui.label(
                egui::RichText::new(format!(
                    "RAM: {cache_mb:.1} MB · {}/{} slice",
                    ws.loader.cache().len(),
                    ws.index.total_slices()
                ))
                .monospace()
                .size(10.5)
                .color(ON_SURFACE_VARIANT),
            );
        });

    if let Some(uid) = clicked_uid {
        let pane_idx = ws.active_pane;
        ws.assign_series_to_pane(pane_idx, &uid, None);
        if ws.layout == ViewportLayout::Mpr3 {
            ws.activate_mpr_for_active_series();
        }
    }
}

fn render_sidebar_series_card(
    ui: &mut egui::Ui,
    series: &SeriesSummary,
    progress: SeriesLoadProgress,
    thumb_id: Option<egui::TextureId>,
    is_active: bool,
    is_optical: bool,
) -> bool {
    let border = if is_active {
        stroke(1.5, CLINICAL_BLUE)
    } else {
        stroke(1.0, CRISP_BORDER)
    };
    let width = ui.available_width();
    let frame_resp = egui::Frame::none()
        .fill(ELEVATED_SURFACE)
        .stroke(border)
        .rounding(egui::Rounding::same(8.0))
        .inner_margin(egui::Margin::symmetric(8.0, 8.0))
        .show(ui, |ui| {
            ui.set_width((width - 18.0).max(160.0));
            ui.horizontal(|ui| {
                // 48×48 rounded thumbnail
                let (thumb_rect, _) =
                    ui.allocate_exact_size(egui::vec2(48.0, 48.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(thumb_rect, 6.0, VIEWPORT_BLACK);
                if let Some(tid) = thumb_id {
                    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    ui.painter()
                        .image(tid, thumb_rect.shrink(1.0), uv, egui::Color32::WHITE);
                } else {
                    let modality = if series.modality.trim().is_empty() {
                        "OT"
                    } else {
                        series.modality.trim()
                    };
                    ui.painter().text(
                        thumb_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        modality,
                        egui::FontId::monospace(11.5),
                        ON_SURFACE_VARIANT,
                    );
                }
                ui.painter()
                    .rect_stroke(thumb_rect, 6.0, stroke(1.0, WORKSPACE_BORDER));

                ui.add_space(6.0);

                ui.vertical(|ui| {
                    let desc = series_display_desc(series);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(desc)
                                .size(12.0)
                                .strong()
                                .color(ON_SURFACE),
                        )
                        .truncate(),
                    );

                    ui.label(
                        egui::RichText::new(format!(
                            "{} / {}",
                            progress.loaded, progress.total
                        ))
                        .monospace()
                        .size(11.0)
                        .color(ON_SURFACE_VARIANT),
                    );

                    let frac = progress.fraction();
                    if progress.failed > 0 {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} err · {}/{}",
                                progress.failed, progress.loaded, progress.total
                            ))
                            .monospace()
                            .size(10.5)
                            .color(STREAM_AMBER),
                        );
                    } else if progress.is_complete() && progress.total > 0 {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            paint_check_icon(ui, ON_SUCCESS_CONTAINER);
                            ui.label(
                                egui::RichText::new("Pronta")
                                    .size(11.0)
                                    .strong()
                                    .color(ON_SUCCESS_CONTAINER),
                            );
                        });
                    } else if progress.loaded > 0 {
                        let pct = (frac * 100.0).round() as u32;
                        let lbl = if is_optical {
                            format!("{pct}% da CD...")
                        } else {
                            format!("{pct}%...")
                        };
                        ui.label(
                            egui::RichText::new(lbl)
                                .monospace()
                                .size(10.5)
                                .color(STREAM_CYAN),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} immagini · In coda",
                                series.slice_count()
                            ))
                            .monospace()
                            .size(10.5)
                            .color(ON_SURFACE_VARIANT),
                        );
                    }
                });
            });

            // Thin streaming bar only while actively loading or partially failed
            if (!progress.is_complete() && progress.loaded > 0) || progress.failed > 0 {
                ui.add_space(5.0);
                let (bar_rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 3.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(bar_rect, 1.5, CRISP_BORDER);
                let mut fill = bar_rect;
                fill.set_width((bar_rect.width() * progress.fraction()).max(3.0));
                let col = if progress.failed > 0 {
                    STREAM_AMBER
                } else {
                    CLINICAL_BLUE
                };
                ui.painter().rect_filled(fill, 1.5, col);
            }
        });

    let interact = ui.interact(
        frame_resp.response.rect,
        ui.id().with("sb").with(&series.series_uid),
        egui::Sense::click(),
    );
    if interact.hovered() && !is_active {
        ui.painter()
            .rect_stroke(frame_resp.response.rect, 8.0, stroke(1.0, CLINICAL_BLUE));
    }
    if interact.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    interact.clicked()
}

fn show_viewport_grid(ctx: &egui::Context, frame: &mut eframe::Frame, ws: &mut WorkspaceState) {
    // Reopen button float if sidebar is collapsed
    let sidebar_reopen = !ws.sidebar_open;

    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(VIEWPORT_BLACK))
        .show(ctx, |ui| {
            let total_rect = ui.available_rect_before_wrap();
            ws.last_viewport_rect = Some(total_rect);
            ui.painter().rect_filled(total_rect, 0.0, VIEWPORT_BLACK);

            if ws.layout == ViewportLayout::Mpr3 {
                show_mpr_grid(ctx, ui, frame, ws, total_rect);
            } else {
                let (cols, rows) = match ws.layout {
                    ViewportLayout::Single => (1usize, 1usize),
                    ViewportLayout::Split1x2 => (2, 1),
                    ViewportLayout::Grid2x2 => (2, 2),
                    ViewportLayout::Mpr3 => unreachable!(),
                };
                let cell_w = total_rect.width() / cols as f32;
                let cell_h = total_rect.height() / rows as f32;
                let pane_count = ws.layout.pane_count();

                for pane_idx in 0..pane_count {
                    let col = pane_idx % cols;
                    let row = pane_idx / cols;
                    let min = egui::pos2(
                        total_rect.left() + col as f32 * cell_w,
                        total_rect.top() + row as f32 * cell_h,
                    );
                    let pane_rect = egui::Rect::from_min_size(min, egui::vec2(cell_w, cell_h));
                    render_viewport_pane(ctx, ui, frame, ws, pane_idx, pane_rect, pane_count > 1);
                }
            }

            if sidebar_reopen {
                let reopen_rect =
                    egui::Rect::from_min_size(total_rect.min + egui::vec2(8.0, 48.0), egui::vec2(26.0, 32.0));
                let resp = ui.interact(
                    reopen_rect,
                    ui.id().with("reopen_sidebar"),
                    egui::Sense::click(),
                );
                ui.painter().rect(
                    reopen_rect,
                    6.0,
                    if resp.hovered() {
                        ELEVATED_HOVER
                    } else {
                        ELEVATED_SURFACE
                    },
                    stroke(1.0, CRISP_BORDER),
                );
                paint_chevron_horiz(
                    ui.painter(),
                    reopen_rect.center(),
                    9.0,
                    true,
                    ON_SURFACE,
                );
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if resp.on_hover_text("Mostra serie (B)").clicked() {
                    ws.sidebar_open = true;
                }
            }
        });
}

fn render_viewport_pane(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    frame: &mut eframe::Frame,
    ws: &mut WorkspaceState,
    pane_idx: usize,
    pane_rect: egui::Rect,
    is_multi: bool,
) {
    let is_active = ws.active_pane == pane_idx;
    let Some(uid) = ws.panes[pane_idx].series_uid.clone() else {
        ui.painter().rect_filled(pane_rect, 0.0, VIEWPORT_BLACK);
        return;
    };
    let Some(series) = ws.index.find_series(&uid).cloned() else {
        return;
    };
    let total_slices = series.slice_count();

    // Split image and vertical scrollbar regions BEFORE `ui.interact` so scrollbar
    // clicks/drags never accidentally trigger Window/Level drags underneath.
    let (img_rect, scrollbar_hit_rect) = if total_slices > 1 {
        let split_x = (pane_rect.right() - 14.0).max(pane_rect.left() + 40.0);
        (
            egui::Rect::from_min_max(pane_rect.min, egui::pos2(split_x, pane_rect.bottom())),
            Some(egui::Rect::from_min_max(
                egui::pos2(split_x, pane_rect.top()),
                pane_rect.max,
            )),
        )
    } else {
        (pane_rect, None)
    };

    let resp = ui.interact(
        img_rect,
        ui.id().with(("viewport_pane", pane_idx)),
        egui::Sense::click_and_drag(),
    );

    if resp.clicked() || resp.drag_started() {
        ws.active_pane = pane_idx;
    }

    // Double-click resets zoom & pan on this pane
    if resp.double_clicked() {
        ws.panes[pane_idx].transform.reset_geometry();
    }

    // Ignore viewport scroll/drag while the floating W/L popover is open
    if !ws.wl_popover_open {
        // Contextual hover cursor
        if resp.hovered() && !resp.dragged() {
            let cursor = match ws.tool {
                PointerTool::WindowLevel => egui::CursorIcon::Crosshair,
                PointerTool::Pan => egui::CursorIcon::Grab,
                PointerTool::Zoom => egui::CursorIcon::ZoomIn,
            };
            ctx.set_cursor_icon(cursor);
        }

        // Scroll wheel, trackpad scrubbing, and macOS pinch-to-zoom (cursor-anchored)
        if resp.hovered() {
            let mut slice_steps: isize = 0;
            let mut zoom_mult: f32 = 1.0;
            let zoom_tool = ws.tool == PointerTool::Zoom;
            let pointer_pos = ctx.input(|i| i.pointer.hover_pos()).unwrap_or(img_rect.center());

            // Native macOS trackpad pinch gesture
            let pinch = ctx.input(|i| i.zoom_delta());
            if (pinch - 1.0).abs() > 0.001 {
                zoom_mult *= pinch.clamp(0.5, 2.0);
            }

            ctx.input(|i| {
                for event in &i.events {
                    if let egui::Event::MouseWheel {
                        unit,
                        delta,
                        modifiers,
                    } = event
                    {
                        if modifiers.ctrl || modifiers.command || zoom_tool {
                            let scale = match unit {
                                egui::MouseWheelUnit::Point => 0.005,
                                egui::MouseWheelUnit::Line => 0.14,
                                egui::MouseWheelUnit::Page => 0.30,
                            };
                            zoom_mult *= (1.0 + delta.y * scale).clamp(0.5, 2.0);
                        } else {
                            match unit {
                                egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => {
                                    if delta.y < 0.0 {
                                        slice_steps += 1;
                                    } else if delta.y > 0.0 {
                                        slice_steps -= 1;
                                    }
                                }
                                egui::MouseWheelUnit::Point => {
                                    let pane = &mut ws.panes[pane_idx];
                                    pane.scroll_accum += delta.y;
                                    while pane.scroll_accum <= -TRACKPAD_SCROLL_STEP {
                                        pane.scroll_accum += TRACKPAD_SCROLL_STEP;
                                        slice_steps += 1;
                                    }
                                    while pane.scroll_accum >= TRACKPAD_SCROLL_STEP {
                                        pane.scroll_accum -= TRACKPAD_SCROLL_STEP;
                                        slice_steps -= 1;
                                    }
                                }
                            }
                        }
                    }
                }
            });

            if (zoom_mult - 1.0).abs() > f32::EPSILON {
                apply_cursor_anchored_zoom(
                    &mut ws.panes[pane_idx].transform,
                    img_rect,
                    pointer_pos,
                    zoom_mult,
                );
            }
            if slice_steps != 0 {
                ws.active_pane = pane_idx;
                ws.step_active_slices(pane_idx, slice_steps);
            }
        }

        // Drag interactions: W/L (Alt = fine precision), Pan, or Zoom
        let delta = resp.drag_delta();
        if delta != egui::Vec2::ZERO {
            let (shift_held, alt_held) = ctx.input(|i| (i.modifiers.shift, i.modifiers.alt));
            let primary = resp.dragged_by(egui::PointerButton::Primary);
            let secondary = resp.dragged_by(egui::PointerButton::Secondary);
            let middle = resp.dragged_by(egui::PointerButton::Middle);

            let do_pan =
                middle || (primary && shift_held) || (primary && ws.tool == PointerTool::Pan);
            let do_zoom = primary && !shift_held && ws.tool == PointerTool::Zoom;
            let do_wl =
                secondary || (primary && !shift_held && ws.tool == PointerTool::WindowLevel);

            if do_pan {
                let w = img_rect.width().max(1.0);
                let h = img_rect.height().max(1.0);
                ws.panes[pane_idx].transform.pan[0] += delta.x / w;
                ws.panes[pane_idx].transform.pan[1] += delta.y / h;
                ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            } else if do_zoom {
                let factor = (1.0 - delta.y * 0.008).clamp(0.5, 2.0);
                let anchor = ctx
                    .input(|i| i.pointer.press_origin())
                    .unwrap_or(img_rect.center());
                apply_cursor_anchored_zoom(
                    &mut ws.panes[pane_idx].transform,
                    img_rect,
                    anchor,
                    factor,
                );
                ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
            } else if do_wl {
                let pane = &mut ws.panes[pane_idx];
                let base_sens = (pane.transform.window_width.abs() * 0.0035).clamp(0.25, 12.0);
                let sens = if alt_held { base_sens * 0.25 } else { base_sens };
                pane.transform.window_width =
                    (pane.transform.window_width + delta.x * sens).max(1.0);
                pane.transform.window_level += delta.y * sens;
                pane.active_preset = None;
                pane.pending_default_wl = false;
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
    }

    let current_idx = ws.panes[pane_idx].slice_index;
    let slice_key = SliceKey::new(&uid, current_idx);
    let cached_slice = ws.loader.cache().get(&slice_key);

    if let Some(slice) = &cached_slice {
        if ws.panes[pane_idx].pending_default_wl {
            ws.panes[pane_idx].transform = ViewTransform::from_slice(slice);
            ws.panes[pane_idx].pending_default_wl = false;
        }
    }

    if let Some(slice) = &cached_slice {
        DicomViewportRenderer::paint_slice_in_pane(
            ui,
            img_rect,
            pane_idx,
            &slice_key,
            slice,
            &ws.panes[pane_idx].transform,
            frame.wgpu_render_state(),
        );
    } else if let Some(err_msg) = ws.slice_errors.get(&slice_key).cloned() {
        paint_slice_error_overlay(ui, img_rect, current_idx, total_slices, &err_msg);
    } else {
        paint_slice_loading_overlay(
            ui,
            img_rect,
            current_idx,
            total_slices,
            ws.index.media_kind,
        );
        ctx.request_repaint_after(Duration::from_millis(50));
    }

    // Thin interactive vertical slice scrollbar in dedicated non-overlapping gutter
    if let Some(hit_rect) = scrollbar_hit_rect {
        let track_rect = egui::Rect::from_min_max(
            egui::pos2(pane_rect.right() - 8.0, pane_rect.top() + 10.0),
            egui::pos2(pane_rect.right() - 4.0, pane_rect.bottom() - 10.0),
        );
        let sb_resp = ui.interact(
            hit_rect,
            ui.id().with(("slice_scrollbar", pane_idx)),
            egui::Sense::click_and_drag(),
        );
        ui.painter().rect_filled(hit_rect, 0.0, VIEWPORT_BLACK);
        ui.painter().rect_filled(track_rect, 2.0, WORKSPACE_BORDER);

        let frac = current_idx as f32 / (total_slices - 1).max(1) as f32;
        let thumb_h = (track_rect.height() / total_slices as f32).clamp(24.0, 90.0);
        let thumb_y = track_rect.top() + frac * (track_rect.height() - thumb_h);
        let thumb_rect = egui::Rect::from_min_size(
            egui::pos2(track_rect.left(), thumb_y),
            egui::vec2(track_rect.width(), thumb_h),
        );
        ui.painter().rect_filled(
            thumb_rect,
            2.0,
            if sb_resp.hovered() || sb_resp.dragged() {
                CLINICAL_BLUE
            } else {
                PRIMARY_BLUE
            },
        );
        if sb_resp.hovered() || sb_resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
        if (sb_resp.clicked() || sb_resp.dragged()) && sb_resp.interact_pointer_pos().is_some() {
            let py = sb_resp.interact_pointer_pos().unwrap().y;
            let norm = ((py - track_rect.top()) / track_rect.height().max(1.0)).clamp(0.0, 1.0);
            let target = (norm * (total_slices - 1) as f32).round() as usize;
            ws.active_pane = pane_idx;
            ws.set_pane_slice(pane_idx, target);
        }
    }

    // Frameless #9CA3AF monospace corner HUD (Stitch Screens 2 & 3)
    paint_stitch_hud(
        ui.painter(),
        img_rect,
        &series,
        current_idx,
        cached_slice.as_deref(),
        &ws.panes[pane_idx],
        is_multi && ws.sync_scroll,
        is_multi,
        ws.stats,
    );

    // Subtle pane border (clinical blue on focused pane in multi-pane mode)
    if is_multi {
        let border_col = if is_active {
            CLINICAL_BLUE
        } else {
            WORKSPACE_BORDER
        };
        ui.painter().rect_stroke(
            pane_rect.shrink(0.5),
            0.0,
            stroke(if is_active { 1.5 } else { 1.0 }, border_col),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_stitch_hud(
    painter: &egui::Painter,
    rect: egui::Rect,
    series: &SeriesSummary,
    current_idx: usize,
    decoded: Option<&DecodedSlice>,
    pane: &ViewportPane,
    show_sync_badge: bool,
    is_compact: bool,
    stats: IoStats,
) {
    let margin = 12.0;
    let font_size = if is_compact { 10.5 } else { 11.5 };
    let font = egui::FontId::monospace(font_size);
    let line_h = font_size + 4.5;

    // Top-left: Patient / Modality / Series Title
    let mut tl: Vec<String> = Vec::new();
    let patient = format_patient_name(&series.patient_name);
    if !patient.is_empty() && !is_compact {
        tl.push(patient);
    }
    if !is_compact {
        let modality = if series.modality.trim().is_empty() {
            "OT"
        } else {
            series.modality.trim()
        };
        tl.push(format!("Modalità: {modality}"));
    }
    tl.push(series.display_title());
    paint_aligned_lines(
        painter,
        egui::pos2(rect.left() + margin, rect.top() + margin),
        egui::Align::LEFT,
        egui::Align::TOP,
        &tl,
        &font,
        line_h,
        OVERLAY_GRAY,
    );

    // Top-right: SYNC pill (in multi-pane sync) or Study date / Slice dimensions / Inst #
    if show_sync_badge {
        let badge_text = "SYNC";
        let galley = painter.layout_no_wrap(
            badge_text.to_string(),
            egui::FontId::monospace(10.5),
            ON_SUCCESS_CONTAINER,
        );
        let pad = egui::vec2(8.0, 3.0);
        let badge_size = galley.size() + pad * 2.0;
        let badge_rect = egui::Rect::from_min_size(
            egui::pos2(rect.right() - margin - badge_size.x, rect.top() + margin),
            badge_size,
        );
        painter.rect(
            badge_rect,
            5.0,
            SUCCESS_CONTAINER,
            stroke(1.0, READY_EMERALD),
        );
        painter.galley(badge_rect.min + pad, galley, ON_SUCCESS_CONTAINER);
    } else {
        let mut tr: Vec<String> = Vec::new();
        let date = format_dicom_date(&series.study_date);
        if !date.is_empty() {
            tr.push(date);
        }
        if let Some(s) = decoded {
            let mut meta = format!("{}×{}", s.width, s.height);
            if s.instance_number > 0 {
                meta.push_str(&format!(" · Inst #{}", s.instance_number));
            }
            let dec_mod = s.modality.trim();
            if !dec_mod.is_empty() && !dec_mod.eq_ignore_ascii_case(series.modality.trim()) {
                meta.push_str(&format!(" · {dec_mod}"));
            }
            tr.push(meta);
        }
        paint_aligned_lines(
            painter,
            egui::pos2(rect.right() - margin, rect.top() + margin),
            egui::Align::RIGHT,
            egui::Align::TOP,
            &tr,
            &font,
            line_h,
            OVERLAY_GRAY,
        );
    }

    // Bottom-left: WL / WW (with active preset name) + Zoom + Invert
    let mut wl_line = format!(
        "WL: {:.0}  WW: {:.0}",
        pane.transform.window_level, pane.transform.window_width
    );
    if let Some(p_idx) = pane.active_preset.and_then(|i| CT_PRESETS.get(i)) {
        wl_line.push_str(&format!(" ({})", preset_display_name(p_idx.name)));
    }
    if pane.transform.invert {
        wl_line.push_str("  [INV]");
    }
    let mut bl = vec![wl_line];
    if !is_compact {
        let mut z_line = format!("Zoom: {}%", (pane.transform.zoom * 100.0).round() as i32);
        if let Some(ms) = stats.first_slice_ms {
            z_line.push_str(&format!(" · 1a slice: {ms} ms"));
        }
        bl.push(z_line);
    }
    paint_aligned_lines(
        painter,
        egui::pos2(rect.left() + margin, rect.bottom() - margin),
        egui::Align::LEFT,
        egui::Align::BOTTOM,
        &bl,
        &font,
        line_h,
        if pane.transform.invert {
            STREAM_AMBER
        } else {
            OVERLAY_GRAY
        },
    );

    // Bottom-right: Slice N / Total + optional Z position
    let slice_loc = decoded
        .and_then(|s| s.slice_location)
        .or_else(|| series.slices.get(current_idx).and_then(|s| s.slice_location));
    let br_text = match slice_loc {
        Some(z) => format!(
            "Slice {} / {} · Z: {:.1} mm",
            current_idx + 1,
            series.slice_count(),
            z
        ),
        None => format!("Slice {} / {}", current_idx + 1, series.slice_count()),
    };
    paint_aligned_lines(
        painter,
        egui::pos2(rect.right() - margin, rect.bottom() - margin),
        egui::Align::RIGHT,
        egui::Align::BOTTOM,
        &[br_text],
        &font,
        line_h,
        OVERLAY_GRAY,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_aligned_lines(
    painter: &egui::Painter,
    anchor: egui::Pos2,
    h_align: egui::Align,
    v_align: egui::Align,
    lines: &[String],
    font: &egui::FontId,
    line_h: f32,
    color: egui::Color32,
) {
    if lines.is_empty() {
        return;
    }
    let total_h = lines.len() as f32 * line_h;
    let start_y = match v_align {
        egui::Align::TOP => anchor.y,
        egui::Align::Center => anchor.y - total_h * 0.5,
        egui::Align::BOTTOM => anchor.y - total_h,
    };
    for (idx, line) in lines.iter().enumerate() {
        let galley = painter.layout_no_wrap(line.clone(), font.clone(), color);
        let x = match h_align {
            egui::Align::LEFT => anchor.x,
            egui::Align::Center => anchor.x - galley.size().x * 0.5,
            egui::Align::RIGHT => anchor.x - galley.size().x,
        };
        let y = start_y + idx as f32 * line_h;
        painter.galley(egui::pos2(x, y), galley, color);
    }
}

fn paint_slice_loading_overlay(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    current_idx: usize,
    total_slices: usize,
    media_kind: MediaKind,
) {
    let card_rect = egui::Rect::from_center_size(rect.center(), egui::vec2(268.0, 98.0));
    ui.painter()
        .rect(card_rect, 10.0, ELEVATED_SURFACE, stroke(1.0, CRISP_BORDER));
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(card_rect), |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(14.0);
            ui.add(egui::Spinner::new().size(20.0).color(CLINICAL_BLUE));
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(format!(
                    "Caricamento slice {} / {}...",
                    current_idx + 1,
                    total_slices
                ))
                .size(12.5)
                .strong()
                .color(ON_SURFACE),
            );
            let sub = if media_kind.is_optical() {
                "Lettura sequenziale dal CD"
            } else {
                "Decodifica DICOM in corso"
            };
            ui.label(egui::RichText::new(sub).size(11.0).color(ON_SURFACE_VARIANT));
        });
    });
}

fn paint_slice_error_overlay(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    current_idx: usize,
    total_slices: usize,
    error_msg: &str,
) {
    let card_rect = egui::Rect::from_center_size(rect.center(), egui::vec2(400.0, 130.0));
    ui.painter()
        .rect(card_rect, 10.0, RED_TINT, stroke(1.0, ERROR_RED));
    ui.allocate_new_ui(
        egui::UiBuilder::new().max_rect(card_rect.shrink(14.0)),
        |ui| {
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Errore decodifica slice {} / {}",
                        current_idx + 1,
                        total_slices
                    ))
                    .size(13.5)
                    .strong()
                    .color(ERROR_RED),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(error_msg)
                        .monospace()
                        .size(11.0)
                        .color(ON_SURFACE),
                );
            });
        },
    );
}

// ============================================================================
// Theme, Textures & Small Helpers
// ============================================================================

fn configure_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut visuals = egui::Visuals::dark();

    visuals.override_text_color = Some(ON_SURFACE);
    visuals.panel_fill = DEEP_CHARCOAL;
    visuals.window_fill = ELEVATED_SURFACE;
    visuals.faint_bg_color = ELEVATED_SURFACE;
    visuals.extreme_bg_color = DEEP_CHARCOAL;
    visuals.code_bg_color = DEEP_CHARCOAL;

    visuals.widgets.noninteractive.bg_fill = ELEVATED_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = ELEVATED_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = stroke(1.0, CRISP_BORDER);
    visuals.widgets.noninteractive.fg_stroke = stroke(1.0, ON_SURFACE);
    visuals.widgets.noninteractive.rounding = egui::Rounding::same(6.0);

    visuals.widgets.inactive.bg_fill = ELEVATED_SURFACE;
    visuals.widgets.inactive.weak_bg_fill = ELEVATED_SURFACE;
    visuals.widgets.inactive.bg_stroke = stroke(1.0, CRISP_BORDER);
    visuals.widgets.inactive.fg_stroke = stroke(1.0, ON_SURFACE);
    visuals.widgets.inactive.rounding = egui::Rounding::same(6.0);

    visuals.widgets.hovered.bg_fill = ELEVATED_HOVER;
    visuals.widgets.hovered.weak_bg_fill = ELEVATED_HOVER;
    visuals.widgets.hovered.bg_stroke = stroke(1.0, OUTLINE_STRONG);
    visuals.widgets.hovered.fg_stroke = stroke(1.0, ON_SURFACE);
    visuals.widgets.hovered.rounding = egui::Rounding::same(6.0);

    visuals.widgets.active.bg_fill = PRIMARY_BLUE;
    visuals.widgets.active.weak_bg_fill = PRIMARY_BLUE;
    visuals.widgets.active.bg_stroke = stroke(1.0, CLINICAL_BLUE);
    visuals.widgets.active.fg_stroke = stroke(1.0, ON_SURFACE);
    visuals.widgets.active.rounding = egui::Rounding::same(6.0);

    visuals.selection.bg_fill = PRIMARY_BLUE;
    visuals.selection.stroke = stroke(1.0, ON_SURFACE);
    visuals.window_stroke = stroke(1.0, CRISP_BORDER);
    visuals.window_rounding = egui::Rounding::same(10.0);

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    ctx.set_style(style);
}

fn load_logo_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let img = image::load_from_memory(APP_LOGO_PNG).ok()?.into_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    let color_img = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
    Some(ctx.load_texture("speedypacs_logo", color_img, egui::TextureOptions::LINEAR))
}

fn show_mpr_grid(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    frame: &mut eframe::Frame,
    ws: &mut WorkspaceState,
    total_rect: egui::Rect,
) {
    let series_uid = match &ws.mpr {
        Some(m) => m.series_uid.clone(),
        None => return,
    };
    let series_desc = ws
        .index
        .find_series(&series_uid)
        .map(series_display_desc)
        .unwrap_or_else(|| "Serie".to_string());
    let progress = ws
        .series_progress
        .get(&series_uid)
        .copied()
        .unwrap_or(SeriesLoadProgress {
            loaded: 0,
            total: ws
                .index
                .find_series(&series_uid)
                .map(SeriesSummary::slice_count)
                .unwrap_or(0),
            failed: 0,
        });

    let err_opt = ws.mpr.as_ref().and_then(|m| m.error.clone());
    if let Some(err) = err_opt {
        let card = egui::Rect::from_center_size(total_rect.center(), egui::vec2(420.0, 140.0));
        ui.painter()
            .rect(card, 10.0, ELEVATED_SURFACE, stroke(1.0, ERROR_RED));
        let mut exit_mpr = false;
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(card.shrink(16.0)), |ui| {
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new("MPR non disponibile")
                        .size(14.0)
                        .strong()
                        .color(ERROR_RED),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(err)
                        .size(12.0)
                        .color(ON_SURFACE),
                );
                ui.add_space(12.0);
                if toolbar_btn(ui, "Torna a Vista 1x1", true).clicked() {
                    exit_mpr = true;
                }
            });
        });
        if exit_mpr {
            ws.set_layout(ViewportLayout::Single);
        }
        return;
    }

    let has_vol = ws.mpr.as_ref().is_some_and(|m| m.volume.is_some());
    if !has_vol {
        let card = egui::Rect::from_center_size(total_rect.center(), egui::vec2(340.0, 132.0));
        ui.painter()
            .rect(card, 10.0, ELEVATED_SURFACE, stroke(1.0, CRISP_BORDER));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(card.shrink(16.0)), |ui| {
            ui.vertical_centered(|ui| {
                ui.add(egui::Spinner::new().size(22.0).color(CLINICAL_BLUE));
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Ricostruzione MPR: {} / {} slice...",
                        progress.loaded, progress.total
                    ))
                    .size(13.0)
                    .strong()
                    .color(ON_SURFACE),
                );
                ui.label(
                    egui::RichText::new(truncate_chars(&series_desc, 34))
                        .size(11.5)
                        .color(ON_SURFACE_VARIANT),
                );
                ui.add_space(8.0);
                let (bar_rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width() - 24.0, 5.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(bar_rect, 2.5, CRISP_BORDER);
                let mut fill = bar_rect;
                fill.set_width((bar_rect.width() * progress.fraction()).max(4.0));
                ui.painter().rect_filled(fill, 2.5, CLINICAL_BLUE);
            });
        });
        ctx.request_repaint_after(Duration::from_millis(50));
        return;
    }

    // 3-part MPR geometry: Left 55% Axial, Top-Right 45%x50% Coronal, Bottom-Right 45%x50% Sagittal
    let left_w = (total_rect.width() * 0.55).round();
    let right_x = total_rect.left() + left_w;
    let right_w = (total_rect.right() - right_x).max(1.0);
    let half_h = (total_rect.height() * 0.5).round();

    let ax_rect = egui::Rect::from_min_size(total_rect.min, egui::vec2(left_w, total_rect.height()));
    let cor_rect = egui::Rect::from_min_size(egui::pos2(right_x, total_rect.top()), egui::vec2(right_w, half_h));
    let sag_rect = egui::Rect::from_min_size(
        egui::pos2(right_x, total_rect.top() + half_h),
        egui::vec2(right_w, (total_rect.bottom() - (total_rect.top() + half_h)).max(1.0)),
    );

    let tool = ws.tool;
    let popover_open = ws.wl_popover_open;
    let render_state = frame.wgpu_render_state();

    if let Some(mpr) = &mut ws.mpr {
        render_mpr_plane(
            ctx,
            ui,
            mpr,
            MprPlane::Axial,
            ax_rect,
            tool,
            popover_open,
            &series_desc,
            render_state,
        );
        render_mpr_plane(
            ctx,
            ui,
            mpr,
            MprPlane::Coronal,
            cor_rect,
            tool,
            popover_open,
            &series_desc,
            render_state,
        );
        render_mpr_plane(
            ctx,
            ui,
            mpr,
            MprPlane::Sagittal,
            sag_rect,
            tool,
            popover_open,
            &series_desc,
            render_state,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_mpr_plane(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    mpr: &mut MprSession,
    plane: MprPlane,
    pane_rect: egui::Rect,
    tool: PointerTool,
    popover_open: bool,
    series_desc: &str,
    render_state: Option<&egui_wgpu::RenderState>,
) {
    let p_idx = plane.index();
    let accent = match plane {
        MprPlane::Axial => MPR_AXIAL_COLOR,
        MprPlane::Coronal => MPR_CORONAL_COLOR,
        MprPlane::Sagittal => MPR_SAGITTAL_COLOR,
    };

    let (vol_w, vol_h, vol_d, sp_x, sp_y, sp_z) = match &mpr.volume {
        Some(v) => (v.width, v.height, v.depth, v.spacing_x, v.spacing_y, v.spacing_z),
        None => return,
    };
    let total_slices = match plane {
        MprPlane::Axial => vol_d,
        MprPlane::Coronal => vol_h,
        MprPlane::Sagittal => vol_w,
    };
    let axis = match plane {
        MprPlane::Axial => 2,
        MprPlane::Coronal => 1,
        MprPlane::Sagittal => 0,
    };

    let Some(slice) = mpr.plane_slice(plane) else {
        return;
    };
    let img_aspect = compute_image_aspect(&slice);

    let resp = ui.interact(
        pane_rect,
        ui.id().with(("mpr_plane", p_idx)),
        egui::Sense::click_and_drag(),
    );
    if resp.clicked() || resp.drag_started() {
        mpr.active_plane = p_idx;
    }
    if resp.double_clicked() {
        mpr.transforms[p_idx].reset_geometry();
    }

    if !popover_open {
        if resp.hovered() && !resp.dragged() {
            let cursor = match tool {
                PointerTool::WindowLevel => egui::CursorIcon::Crosshair,
                PointerTool::Pan => egui::CursorIcon::Grab,
                PointerTool::Zoom => egui::CursorIcon::ZoomIn,
            };
            ctx.set_cursor_icon(cursor);
        }

        // Scroll wheel / trackpad scrubbing & pinch zoom
        if resp.hovered() {
            let mut slice_steps: isize = 0;
            let mut zoom_mult: f32 = 1.0;
            let zoom_tool = tool == PointerTool::Zoom;
            let pointer_pos = ctx
                .input(|i| i.pointer.hover_pos())
                .unwrap_or(pane_rect.center());

            let pinch = ctx.input(|i| i.zoom_delta());
            if (pinch - 1.0).abs() > 0.001 {
                zoom_mult *= pinch.clamp(0.5, 2.0);
            }

            ctx.input(|i| {
                for event in &i.events {
                    if let egui::Event::MouseWheel {
                        unit,
                        delta,
                        modifiers,
                    } = event
                    {
                        if modifiers.ctrl || modifiers.command || zoom_tool {
                            let scale = match unit {
                                egui::MouseWheelUnit::Point => 0.005,
                                egui::MouseWheelUnit::Line => 0.14,
                                egui::MouseWheelUnit::Page => 0.30,
                            };
                            zoom_mult *= (1.0 + delta.y * scale).clamp(0.5, 2.0);
                        } else {
                            match unit {
                                egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => {
                                    if delta.y < 0.0 {
                                        slice_steps += 1;
                                    } else if delta.y > 0.0 {
                                        slice_steps -= 1;
                                    }
                                }
                                egui::MouseWheelUnit::Point => {
                                    mpr.scroll_accum[p_idx] += delta.y;
                                    while mpr.scroll_accum[p_idx] <= -TRACKPAD_SCROLL_STEP {
                                        mpr.scroll_accum[p_idx] += TRACKPAD_SCROLL_STEP;
                                        slice_steps += 1;
                                    }
                                    while mpr.scroll_accum[p_idx] >= TRACKPAD_SCROLL_STEP {
                                        mpr.scroll_accum[p_idx] -= TRACKPAD_SCROLL_STEP;
                                        slice_steps -= 1;
                                    }
                                }
                            }
                        }
                    }
                }
            });

            if (zoom_mult - 1.0).abs() > f32::EPSILON {
                apply_cursor_anchored_zoom(
                    &mut mpr.transforms[p_idx],
                    pane_rect,
                    pointer_pos,
                    zoom_mult,
                );
            }
            if slice_steps != 0 {
                mpr.active_plane = p_idx;
                mpr.cursor[axis] = clamp_slice_step(mpr.cursor[axis], slice_steps, total_slices);
            }
        }

        // Click moves 3D crosshair to that anatomical coordinate
        let shift_held = ctx.input(|i| i.modifiers.shift);
        let alt_held = ctx.input(|i| i.modifiers.alt);
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if let Some([u, v]) =
                    mpr::screen_to_image_uv(pane_rect, pos, img_aspect, &mpr.transforms[p_idx])
                {
                    match plane {
                        MprPlane::Axial => {
                            mpr.cursor[0] = ((u * (vol_w - 1) as f32).round() as usize).min(vol_w - 1);
                            mpr.cursor[1] = ((v * (vol_h - 1) as f32).round() as usize).min(vol_h - 1);
                        }
                        MprPlane::Coronal => {
                            mpr.cursor[0] = ((u * (vol_w - 1) as f32).round() as usize).min(vol_w - 1);
                            let z = (((1.0 - v) * (vol_d - 1) as f32).round() as usize).min(vol_d - 1);
                            mpr.cursor[2] = z;
                        }
                        MprPlane::Sagittal => {
                            mpr.cursor[1] = ((u * (vol_h - 1) as f32).round() as usize).min(vol_h - 1);
                            let z = (((1.0 - v) * (vol_d - 1) as f32).round() as usize).min(vol_d - 1);
                            mpr.cursor[2] = z;
                        }
                    }
                }
            }
        }

        // Drag interactions
        let delta = resp.drag_delta();
        if delta != egui::Vec2::ZERO {
            let primary = resp.dragged_by(egui::PointerButton::Primary);
            let secondary = resp.dragged_by(egui::PointerButton::Secondary);
            let middle = resp.dragged_by(egui::PointerButton::Middle);

            let do_pan = middle || (primary && shift_held) || (primary && tool == PointerTool::Pan);
            let do_zoom = primary && !shift_held && tool == PointerTool::Zoom;
            let do_wl = secondary || (primary && !shift_held && tool == PointerTool::WindowLevel);

            if do_pan {
                let w = pane_rect.width().max(1.0);
                let h = pane_rect.height().max(1.0);
                mpr.transforms[p_idx].pan[0] += delta.x / w;
                mpr.transforms[p_idx].pan[1] += delta.y / h;
                ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            } else if do_zoom {
                let factor = (1.0 - delta.y * 0.008).clamp(0.5, 2.0);
                let anchor = ctx
                    .input(|i| i.pointer.press_origin())
                    .unwrap_or(pane_rect.center());
                apply_cursor_anchored_zoom(
                    &mut mpr.transforms[p_idx],
                    pane_rect,
                    anchor,
                    factor,
                );
                ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
            } else if do_wl {
                let base_sens =
                    (mpr.transforms[p_idx].window_width.abs() * 0.0035).clamp(0.25, 12.0);
                let sens = if alt_held { base_sens * 0.25 } else { base_sens };
                let ww = (mpr.transforms[p_idx].window_width + delta.x * sens).max(1.0);
                let wl = mpr.transforms[p_idx].window_level + delta.y * sens;
                mpr.set_wl_all(ww, wl, None);
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
    }

    // Re-extract if cursor changed via interaction above
    let slice = match mpr.plane_slice(plane) {
        Some(s) => s,
        None => return,
    };
    let current_slice = mpr.plane_index(plane).min(total_slices.saturating_sub(1));
    let slice_key = SliceKey::new(
        format!("__mpr_{}_{}", plane.tag(), mpr.series_uid),
        current_slice,
    );

    DicomViewportRenderer::paint_slice_in_pane(
        ui,
        pane_rect,
        p_idx,
        &slice_key,
        &slice,
        &mpr.transforms[p_idx],
        render_state,
    );

    // Draw orthogonal color-coded crosshairs with 10px center gap
    if mpr.show_crosshairs {
        let img_aspect = compute_image_aspect(&slice);
        let (u, v, h_color, v_color) = match plane {
            MprPlane::Axial => (
                mpr.cursor[0] as f32 / (vol_w - 1).max(1) as f32,
                mpr.cursor[1] as f32 / (vol_h - 1).max(1) as f32,
                MPR_CORONAL_COLOR,
                MPR_SAGITTAL_COLOR,
            ),
            MprPlane::Coronal => (
                mpr.cursor[0] as f32 / (vol_w - 1).max(1) as f32,
                1.0 - (mpr.cursor[2] as f32 / (vol_d - 1).max(1) as f32),
                MPR_AXIAL_COLOR,
                MPR_SAGITTAL_COLOR,
            ),
            MprPlane::Sagittal => (
                mpr.cursor[1] as f32 / (vol_h - 1).max(1) as f32,
                1.0 - (mpr.cursor[2] as f32 / (vol_d - 1).max(1) as f32),
                MPR_AXIAL_COLOR,
                MPR_CORONAL_COLOR,
            ),
        };
        let cp = mpr::image_uv_to_screen(pane_rect, [u, v], img_aspect, &mpr.transforms[p_idx]);
        let clipped = ui.painter().with_clip_rect(pane_rect.shrink(1.0));
        let gap = 7.0;
        let ch_w = 1.1;
        let h_col = egui::Color32::from_rgba_unmultiplied(h_color.r(), h_color.g(), h_color.b(), 175);
        let v_col = egui::Color32::from_rgba_unmultiplied(v_color.r(), v_color.g(), v_color.b(), 175);

        if cp.y >= pane_rect.top() && cp.y <= pane_rect.bottom() {
            if cp.x - gap > pane_rect.left() {
                clipped.line_segment(
                    [egui::pos2(pane_rect.left(), cp.y), egui::pos2(cp.x - gap, cp.y)],
                    stroke(ch_w, h_col),
                );
            }
            if cp.x + gap < pane_rect.right() {
                clipped.line_segment(
                    [egui::pos2(cp.x + gap, cp.y), egui::pos2(pane_rect.right(), cp.y)],
                    stroke(ch_w, h_col),
                );
            }
        }
        if cp.x >= pane_rect.left() && cp.x <= pane_rect.right() {
            if cp.y - gap > pane_rect.top() {
                clipped.line_segment(
                    [egui::pos2(cp.x, pane_rect.top()), egui::pos2(cp.x, cp.y - gap)],
                    stroke(ch_w, v_col),
                );
            }
            if cp.y + gap < pane_rect.bottom() {
                clipped.line_segment(
                    [egui::pos2(cp.x, cp.y + gap), egui::pos2(cp.x, pane_rect.bottom())],
                    stroke(ch_w, v_col),
                );
            }
        }
    }

    // Minimalist plane badge & HUD
    let badge_rect = egui::Rect::from_min_size(pane_rect.min + egui::vec2(10.0, 10.0), egui::vec2(76.0, 20.0));
    ui.painter().rect(
        badge_rect,
        5.0,
        egui::Color32::from_rgba_premultiplied(12, 14, 18, 210),
        stroke(1.0, accent),
    );
    ui.painter().text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        plane.label_it(),
        egui::FontId::monospace(10.5),
        accent,
    );

    if plane == MprPlane::Axial {
        ui.painter().text(
            egui::pos2(badge_rect.right() + 8.0, badge_rect.center().y),
            egui::Align2::LEFT_CENTER,
            truncate_chars(series_desc, 26),
            egui::FontId::monospace(10.5),
            OVERLAY_GRAY,
        );
    }

    let z_mm = match plane {
        MprPlane::Axial => current_slice as f32 * sp_z,
        MprPlane::Coronal => current_slice as f32 * sp_y,
        MprPlane::Sagittal => current_slice as f32 * sp_x,
    };
    ui.painter().text(
        egui::pos2(pane_rect.right() - 10.0, pane_rect.bottom() - 10.0),
        egui::Align2::RIGHT_BOTTOM,
        format!("{} / {} · {:.1} mm", current_slice + 1, total_slices, z_mm),
        egui::FontId::monospace(10.5),
        OVERLAY_GRAY,
    );

    let border_col = if mpr.active_plane == p_idx {
        accent
    } else {
        WORKSPACE_BORDER
    };
    ui.painter().rect_stroke(
        pane_rect.shrink(0.5),
        0.0,
        stroke(if mpr.active_plane == p_idx { 1.5 } else { 1.0 }, border_col),
    );
}

fn handle_workspace_screenshot(ctx: &egui::Context, ws: &mut WorkspaceState) {
    let Some(requested_at) = ws.pending_screenshot else {
        return;
    };

    let received_image: Option<Arc<egui::ColorImage>> = ctx.input(|i| {
        i.events.iter().find_map(|ev| match ev {
            egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
            _ => None,
        })
    });

    if let Some(color_img) = received_image {
        ws.pending_screenshot = None;
        if let Some(rgba) =
            crop_screenshot_to_viewport(&color_img, ctx.screen_rect(), ws.last_viewport_rect)
        {
            save_screenshot_with_dialog(ws, &rgba, "Screenshot salvato");
        } else {
            ws.show_toast("Errore conversione immagine screenshot", true);
        }
        return;
    }

    if requested_at.elapsed() > Duration::from_millis(350) {
        ws.pending_screenshot = None;
        if let Some(rgba) = capture_workspace_cpu_fallback(ws) {
            save_screenshot_with_dialog(ws, &rgba, "Screenshot viewport salvato");
        } else {
            ws.show_toast("Nessuna immagine disponibile per lo screenshot", true);
        }
    } else {
        ctx.request_repaint_after(Duration::from_millis(40));
    }
}

fn save_screenshot_with_dialog(
    ws: &mut WorkspaceState,
    rgba: &image::RgbaImage,
    success_msg: &str,
) {
    let default_name = default_screenshot_filename();
    let Some(path) = rfd::FileDialog::new()
        .set_title("Salva Screenshot SpeedyPACS")
        .set_file_name(&default_name)
        .add_filter("PNG", &["png"])
        .save_file()
    else {
        return;
    };
    match rgba.save(&path) {
        Ok(()) => {
            info!("Saved screenshot to {}", path.display());
            ws.show_toast(success_msg, false);
        }
        Err(err) => {
            let msg = format!("Errore salvataggio screenshot: {err}");
            warn!("{msg}");
            ws.show_toast(msg, true);
        }
    }
}

fn render_slice_to_rgba(slice: &DecodedSlice, t: &ViewTransform) -> Option<image::RgbaImage> {
    let w = slice.width;
    let h = slice.height;
    if w == 0 || h == 0 || slice.pixels.len() < (w as usize) * (h as usize) {
        return None;
    }
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for &val in &slice.pixels[..(w as usize) * (h as usize)] {
        let g = apply_window_level(val, t.window_width, t.window_level, t.invert);
        let b = (g * 255.0).round().clamp(0.0, 255.0) as u8;
        raw.extend_from_slice(&[b, b, b, 255]);
    }
    image::RgbaImage::from_raw(w, h, raw)
}

fn crop_screenshot_to_viewport(
    color_img: &egui::ColorImage,
    screen_rect: egui::Rect,
    viewport_rect: Option<egui::Rect>,
) -> Option<image::RgbaImage> {
    let img_w = color_img.width();
    let img_h = color_img.height();
    if img_w == 0 || img_h == 0 {
        return None;
    }

    let (x0, y0, x1, y1) = match viewport_rect {
        Some(vp) if screen_rect.width() > 0.0 && screen_rect.height() > 0.0 => {
            let sx = img_w as f32 / screen_rect.width();
            let sy = img_h as f32 / screen_rect.height();
            let x0 = ((vp.left() - screen_rect.left()) * sx)
                .round()
                .clamp(0.0, img_w as f32) as usize;
            let y0 = ((vp.top() - screen_rect.top()) * sy)
                .round()
                .clamp(0.0, img_h as f32) as usize;
            let x1 = ((vp.right() - screen_rect.left()) * sx)
                .round()
                .clamp(0.0, img_w as f32) as usize;
            let y1 = ((vp.bottom() - screen_rect.top()) * sy)
                .round()
                .clamp(0.0, img_h as f32) as usize;
            if x1 > x0 && y1 > y0 {
                (x0, y0, x1, y1)
            } else {
                (0, 0, img_w, img_h)
            }
        }
        _ => (0, 0, img_w, img_h),
    };

    let out_w = (x1 - x0) as u32;
    let out_h = (y1 - y0) as u32;
    let mut raw = Vec::with_capacity((out_w * out_h * 4) as usize);
    for y in y0..y1 {
        let row = &color_img.pixels[y * img_w + x0..y * img_w + x1];
        for px in row {
            raw.extend_from_slice(&px.to_srgba_unmultiplied());
        }
    }
    image::RgbaImage::from_raw(out_w, out_h, raw)
}

fn capture_workspace_cpu_fallback(ws: &mut WorkspaceState) -> Option<image::RgbaImage> {
    if ws.layout == ViewportLayout::Mpr3 {
        let (ax, cor, sag, t0, t1, t2) = {
            let mpr = ws.mpr.as_mut()?;
            let ax = mpr.plane_slice(MprPlane::Axial)?;
            let cor = mpr.plane_slice(MprPlane::Coronal)?;
            let sag = mpr.plane_slice(MprPlane::Sagittal)?;
            (
                ax,
                cor,
                sag,
                mpr.transforms[0].clone(),
                mpr.transforms[1].clone(),
                mpr.transforms[2].clone(),
            )
        };
        let i_ax = render_slice_to_rgba(&ax, &t0)?;
        let i_cor = render_slice_to_rgba(&cor, &t1)?;
        let i_sag = render_slice_to_rgba(&sag, &t2)?;
        let left_w = i_ax.width();
        let right_w = i_cor.width().max(i_sag.width());
        let total_w = left_w + right_w + 4;
        let total_h = i_ax.height().max(i_cor.height() + i_sag.height() + 4);
        let mut canvas = image::RgbaImage::from_pixel(total_w, total_h, image::Rgba([0, 0, 0, 255]));
        image::imageops::overlay(&mut canvas, &i_ax, 0, ((total_h - i_ax.height()) / 2) as i64);
        image::imageops::overlay(&mut canvas, &i_cor, (left_w + 4) as i64, 0);
        image::imageops::overlay(
            &mut canvas,
            &i_sag,
            (left_w + 4) as i64,
            (i_cor.height() + 4) as i64,
        );
        return Some(canvas);
    }

    if matches!(
        ws.layout,
        ViewportLayout::Split1x2 | ViewportLayout::Grid2x2
    ) {
        let (cols, rows) = match ws.layout {
            ViewportLayout::Split1x2 => (2u32, 1u32),
            ViewportLayout::Grid2x2 => (2u32, 2u32),
            _ => unreachable!(),
        };
        let count = ws.layout.pane_count();
        let mut imgs: Vec<Option<image::RgbaImage>> = Vec::with_capacity(count);
        let mut cell_w = 0u32;
        let mut cell_h = 0u32;
        for i in 0..count {
            let rendered = ws.panes[i].series_uid.as_deref().and_then(|uid| {
                let slice = ws
                    .loader
                    .cache()
                    .get(&SliceKey::new(uid, ws.panes[i].slice_index))?;
                render_slice_to_rgba(&slice, &ws.panes[i].transform)
            });
            if let Some(ref im) = rendered {
                cell_w = cell_w.max(im.width());
                cell_h = cell_h.max(im.height());
            }
            imgs.push(rendered);
        }
        if cell_w == 0 || cell_h == 0 {
            return None;
        }
        let gap = 4u32;
        let total_w = cols * cell_w + (cols - 1) * gap;
        let total_h = rows * cell_h + (rows - 1) * gap;
        let mut canvas = image::RgbaImage::from_pixel(total_w, total_h, image::Rgba([0, 0, 0, 255]));
        for (i, img_opt) in imgs.into_iter().enumerate() {
            if let Some(im) = img_opt {
                let col = (i as u32) % cols;
                let row = (i as u32) / cols;
                let ox = col * (cell_w + gap) + (cell_w - im.width()) / 2;
                let oy = row * (cell_h + gap) + (cell_h - im.height()) / 2;
                image::imageops::overlay(&mut canvas, &im, ox as i64, oy as i64);
            }
        }
        return Some(canvas);
    }

    let (_, slice) = ws.active_pane_slice()?;
    let t = ws.panes[ws.active_pane].transform.clone();
    render_slice_to_rgba(&slice, &t)
}

fn default_screenshot_filename() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let hour = tod / 3_600;
    let min = (tod % 3_600) / 60;
    let sec = tod % 60;

    // Howard Hinnant's civil_from_days algorithm (UTC)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("SpeedyPACS_{y:04}{m:02}{d:02}_{hour:02}{min:02}{sec:02}.png")
}

fn show_workspace_toast(ctx: &egui::Context, ws: &mut WorkspaceState) {
    let Some((msg, is_error, expires_at)) = ws.toast.clone() else {
        return;
    };
    if Instant::now() >= expires_at {
        ws.toast = None;
        return;
    }
    let (bg, border, fg) = if is_error {
        (RED_TINT, ERROR_RED, ON_SURFACE)
    } else {
        (SUCCESS_CONTAINER, READY_EMERALD, ON_SUCCESS_CONTAINER)
    };
    let screen = ctx.screen_rect();
    egui::Area::new(egui::Id::new("speedypacs_toast"))
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -24.0))
        .show(ctx, |ui| {
            let _ = screen;
            egui::Frame::none()
                .fill(bg)
                .stroke(stroke(1.0, border))
                .rounding(egui::Rounding::same(8.0))
                .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if !is_error {
                            paint_check_icon(ui, fg);
                        }
                        ui.label(egui::RichText::new(msg).size(12.5).strong().color(fg));
                    });
                });
        });
    ctx.request_repaint_after(Duration::from_millis(120));
}

fn build_thumbnail_color_image(slice: &DecodedSlice, side: usize) -> Option<egui::ColorImage> {
    let w = slice.width as usize;
    let h = slice.height as usize;
    if w == 0 || h == 0 || slice.pixels.len() < w * h {
        return None;
    }

    let mut pixels = vec![egui::Color32::BLACK; side * side];
    let scale = (w.max(h) as f32) / side as f32;
    let draw_w = ((w as f32 / scale).round() as usize).clamp(1, side);
    let draw_h = ((h as f32 / scale).round() as usize).clamp(1, side);
    let off_x = (side - draw_w) / 2;
    let off_y = (side - draw_h) / 2;

    for ty in 0..draw_h {
        let sy = ((ty as f32 + 0.5) * h as f32 / draw_h as f32) as usize;
        let sy = sy.min(h - 1);
        for tx in 0..draw_w {
            let sx = ((tx as f32 + 0.5) * w as f32 / draw_w as f32) as usize;
            let sx = sx.min(w - 1);
            let val = slice.pixels[sy * w + sx];
            let g = apply_window_level(
                val,
                slice.default_window_width,
                slice.default_window_level,
                slice.invert_monochrome,
            );
            let byte = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            pixels[(off_y + ty) * side + (off_x + tx)] = egui::Color32::from_gray(byte);
        }
    }

    Some(egui::ColorImage {
        size: [side, side],
        pixels,
    })
}

fn build_series_thumbnail(
    ctx: &egui::Context,
    series_uid: &str,
    slice: &DecodedSlice,
) -> Option<egui::TextureHandle> {
    let img = build_thumbnail_color_image(slice, THUMBNAIL_SIZE)?;
    Some(ctx.load_texture(
        format!("speedypacs_thumb_{series_uid}"),
        img,
        egui::TextureOptions::LINEAR,
    ))
}

fn pick_center_preview_indices(slice_count: usize, max_previews: usize) -> Vec<usize> {
    if slice_count == 0 || max_previews == 0 {
        return Vec::new();
    }
    if slice_count == 1 || max_previews == 1 {
        return vec![slice_count / 2];
    }
    if slice_count == 2 || max_previews == 2 {
        let a = (slice_count * 40) / 100;
        let b = ((slice_count * 60) / 100).max(a + 1).min(slice_count - 1);
        return if slice_count == 2 {
            vec![0, 1]
        } else {
            vec![a, b]
        };
    }
    if slice_count == 3 {
        return vec![0, 1, 2];
    }
    let mid = slice_count / 2;
    let left = ((slice_count * 35) / 100).min(mid - 1);
    let right = ((slice_count * 65) / 100).max(mid + 1).min(slice_count - 1);
    vec![left, mid, right]
}

fn draw_optical_disc_icon(
    painter: &egui::Painter,
    center: egui::Pos2,
    radius: f32,
    color: egui::Color32,
) {
    painter.circle_stroke(center, radius, stroke(1.8, color));
    painter.circle_stroke(center, radius * 0.36, stroke(1.5, color));
    painter.circle_filled(center, radius * 0.14, color);
}

fn draw_layout_icon_btn(ui: &mut egui::Ui, layout: ViewportLayout, active: bool) -> egui::Response {
    let size = egui::vec2(28.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let bg = if active {
        PRIMARY_BLUE
    } else if resp.hovered() {
        ELEVATED_HOVER
    } else {
        ELEVATED_SURFACE
    };
    let border = if active { PRIMARY_BLUE } else { CRISP_BORDER };
    let fg = if active {
        ON_SURFACE
    } else {
        ON_SURFACE_VARIANT
    };
    ui.painter().rect(rect, 6.0, bg, stroke(1.0, border));

    let inner = rect.shrink2(egui::vec2(6.5, 6.0));
    match layout {
        ViewportLayout::Single => {
            ui.painter().rect_stroke(inner, 1.5, stroke(1.4, fg));
        }
        ViewportLayout::Split1x2 => {
            ui.painter().rect_stroke(inner, 1.5, stroke(1.4, fg));
            let mid_x = inner.center().x;
            ui.painter().line_segment(
                [egui::pos2(mid_x, inner.top()), egui::pos2(mid_x, inner.bottom())],
                stroke(1.3, fg),
            );
        }
        ViewportLayout::Grid2x2 => {
            ui.painter().rect_stroke(inner, 1.5, stroke(1.4, fg));
            let mid_x = inner.center().x;
            let mid_y = inner.center().y;
            ui.painter().line_segment(
                [egui::pos2(mid_x, inner.top()), egui::pos2(mid_x, inner.bottom())],
                stroke(1.3, fg),
            );
            ui.painter().line_segment(
                [egui::pos2(inner.left(), mid_y), egui::pos2(inner.right(), mid_y)],
                stroke(1.3, fg),
            );
        }
        ViewportLayout::Mpr3 => {
            paint_mpr_icon(ui.painter(), inner.center(), inner.height(), fg);
        }
    }
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

fn icon_toolbar_btn(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    draw_icon: fn(&egui::Painter, egui::Pos2, f32, egui::Color32),
) -> egui::Response {
    let font = egui::FontId::proportional(12.0);
    let galley = ui.painter().layout_no_wrap(
        label.to_string(),
        font,
        if active {
            ON_SURFACE
        } else {
            ON_NEUTRAL_BADGE
        },
    );
    let icon_size = 13.0;
    let pad_x = 9.0;
    let gap = 6.0;
    let total_w = pad_x + icon_size + gap + galley.size().x + pad_x;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(total_w, 26.0), egui::Sense::click());
    let bg = if active {
        PRIMARY_BLUE
    } else if resp.hovered() {
        ELEVATED_HOVER
    } else {
        ELEVATED_SURFACE
    };
    let border = if active {
        PRIMARY_BLUE
    } else if resp.hovered() {
        OUTLINE_STRONG
    } else {
        CRISP_BORDER
    };
    let fg = if active {
        ON_SURFACE
    } else {
        ON_NEUTRAL_BADGE
    };
    ui.painter().rect(rect, 6.0, bg, stroke(1.0, border));
    draw_icon(
        ui.painter(),
        egui::pos2(rect.left() + pad_x + icon_size * 0.5, rect.center().y),
        icon_size,
        fg,
    );
    ui.painter().galley(
        egui::pos2(
            rect.left() + pad_x + icon_size + gap,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

fn icon_only_toolbar_btn(
    ui: &mut egui::Ui,
    active: bool,
    draw_icon: fn(&egui::Painter, egui::Pos2, f32, egui::Color32),
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 26.0), egui::Sense::click());
    let bg = if active {
        PRIMARY_BLUE
    } else if resp.hovered() {
        ELEVATED_HOVER
    } else {
        ELEVATED_SURFACE
    };
    let border = if active {
        PRIMARY_BLUE
    } else if resp.hovered() {
        OUTLINE_STRONG
    } else {
        CRISP_BORDER
    };
    let fg = if active {
        ON_SURFACE
    } else {
        ON_NEUTRAL_BADGE
    };
    ui.painter().rect(rect, 6.0, bg, stroke(1.0, border));
    draw_icon(ui.painter(), rect.center(), 13.5, fg);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// Custom Stitch-styled slider with guaranteed visible recessed track (`#0D0F12`),
/// clinical blue (`#3B82F6`) filled progress bar, and crisp ringed circular handle.
fn draw_stitch_slider(
    ui: &mut egui::Ui,
    id: egui::Id,
    value: &mut f32,
    min: f32,
    max: f32,
    logarithmic: bool,
) -> bool {
    let width = ui.available_width().max(80.0);
    let height = 22.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click_and_drag());
    let track_pad = 7.0;
    let track_left = rect.left() + track_pad;
    let track_right = (rect.right() - track_pad).max(track_left + 1.0);
    let track_w = track_right - track_left;
    let cy = rect.center().y;

    let min_safe = if logarithmic { min.max(1.0) } else { min };
    let max_safe = max.max(min_safe + 0.001);

    let to_norm = |v: f32| -> f32 {
        if logarithmic {
            ((v.max(min_safe).ln() - min_safe.ln()) / (max_safe.ln() - min_safe.ln())).clamp(0.0, 1.0)
        } else {
            ((v - min_safe) / (max_safe - min_safe)).clamp(0.0, 1.0)
        }
    };
    let from_norm = |t: f32| -> f32 {
        let t = t.clamp(0.0, 1.0);
        if logarithmic {
            (min_safe.ln() + t * (max_safe.ln() - min_safe.ln())).exp()
        } else {
            min_safe + t * (max_safe - min_safe)
        }
    };

    let mut changed = false;
    if (resp.clicked() || resp.dragged()) && resp.interact_pointer_pos().is_some() {
        let px = resp.interact_pointer_pos().unwrap().x;
        let t = ((px - track_left) / track_w).clamp(0.0, 1.0);
        let new_val = from_norm(t);
        if (new_val - *value).abs() > 0.01 {
            *value = new_val;
            changed = true;
        }
    }

    let t = to_norm(*value);
    let handle_x = track_left + t * track_w;

    let track_rect = egui::Rect::from_min_max(
        egui::pos2(track_left, cy - 3.0),
        egui::pos2(track_right, cy + 3.0),
    );
    ui.painter()
        .rect(track_rect, 3.0, DEEP_CHARCOAL, stroke(1.0, OUTLINE_STRONG));

    let fill_rect = egui::Rect::from_min_max(
        egui::pos2(track_left, cy - 3.0),
        egui::pos2(handle_x.max(track_left + 3.0), cy + 3.0),
    );
    ui.painter().rect_filled(fill_rect, 3.0, CLINICAL_BLUE);

    let r = if resp.dragged() || resp.hovered() {
        7.5
    } else {
        6.5
    };
    let handle_pos = egui::pos2(handle_x, cy);
    ui.painter().circle_filled(handle_pos, r, ON_SURFACE);
    ui.painter().circle_filled(handle_pos, r - 2.2, PRIMARY_BLUE);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let _ = id;
    changed
}

fn toolbar_btn(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let bg = if active {
        PRIMARY_BLUE
    } else {
        ELEVATED_SURFACE
    };
    let border = if active { PRIMARY_BLUE } else { CRISP_BORDER };
    let fg = if active {
        ON_SURFACE
    } else {
        ON_NEUTRAL_BADGE
    };
    let btn = egui::Button::new(egui::RichText::new(label).size(12.0).strong().color(fg))
        .fill(bg)
        .stroke(stroke(1.0, border))
        .rounding(egui::Rounding::same(6.0))
        .min_size(egui::vec2(0.0, 26.0));
    ui.add(btn)
}

#[inline]
fn stroke(width: f32, color: egui::Color32) -> egui::Stroke {
    egui::Stroke::new(width, color)
}

fn draw_pill(
    ui: &mut egui::Ui,
    text: &str,
    fill: egui::Color32,
    border: egui::Color32,
    fg: egui::Color32,
    mono: bool,
) {
    let font = if mono {
        egui::FontId::monospace(11.5)
    } else {
        egui::FontId::proportional(11.5)
    };
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, fg);
    let size = egui::vec2(galley.size().x + 14.0, 22.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().rect(
        rect,
        5.0,
        fill,
        if border == egui::Color32::TRANSPARENT {
            egui::Stroke::NONE
        } else {
            stroke(1.0, border)
        },
    );
    ui.painter().galley(
        egui::pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
}

fn series_display_desc(series: &SeriesSummary) -> String {
    let trimmed = series.description.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    let modality = series.modality.trim();
    if !modality.is_empty() {
        format!("Serie {modality}")
    } else {
        "Serie DICOM".to_string()
    }
}

fn apply_cursor_anchored_zoom(
    transform: &mut ViewTransform,
    img_rect: egui::Rect,
    anchor: egui::Pos2,
    zoom_mult: f32,
) {
    let old_zoom = transform.zoom.max(0.01);
    let new_zoom = (old_zoom * zoom_mult).clamp(0.25, 16.0);
    let ratio = new_zoom / old_zoom;
    let px = ((anchor.x - img_rect.left()) / img_rect.width().max(1.0)) - 0.5;
    let py = ((anchor.y - img_rect.top()) / img_rect.height().max(1.0)) - 0.5;
    transform.pan[0] = px + (transform.pan[0] - px) * ratio;
    transform.pan[1] = py + (transform.pan[1] - py) * ratio;
    transform.zoom = new_zoom;
}

// ============================================================================
// Crisp Vector Icons (eliminates missing Unicode glyph tofu boxes)
// ============================================================================

fn paint_status_dot(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, color);
}

fn paint_info_icon(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
    let c = rect.center();
    ui.painter().circle_stroke(c, 5.8, stroke(1.2, color));
    ui.painter()
        .circle_filled(egui::pos2(c.x, c.y - 2.6), 0.9, color);
    ui.painter().line_segment(
        [egui::pos2(c.x, c.y - 0.6), egui::pos2(c.x, c.y + 3.2)],
        stroke(1.3, color),
    );
}

fn paint_check_icon(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
    let c = rect.center();
    let p0 = egui::pos2(c.x - 4.0, c.y + 0.2);
    let p1 = egui::pos2(c.x - 1.2, c.y + 3.0);
    let p2 = egui::pos2(c.x + 4.2, c.y - 2.8);
    ui.painter().line_segment([p0, p1], stroke(1.6, color));
    ui.painter().line_segment([p1, p2], stroke(1.6, color));
}

fn paint_arrow_right(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let h = size * 0.48;
    let tip = egui::pos2(center.x + h, center.y);
    let tail = egui::pos2(center.x - h, center.y);
    painter.line_segment([tail, tip], stroke(1.5, color));
    painter.line_segment([tip, egui::pos2(tip.x - h * 0.72, tip.y - h * 0.72)], stroke(1.5, color));
    painter.line_segment([tip, egui::pos2(tip.x - h * 0.72, tip.y + h * 0.72)], stroke(1.5, color));
}

fn paint_arrow_left(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let h = size * 0.48;
    let tip = egui::pos2(center.x - h, center.y);
    let tail = egui::pos2(center.x + h, center.y);
    painter.line_segment([tail, tip], stroke(1.6, color));
    painter.line_segment([tip, egui::pos2(tip.x + h * 0.72, tip.y - h * 0.72)], stroke(1.6, color));
    painter.line_segment([tip, egui::pos2(tip.x + h * 0.72, tip.y + h * 0.72)], stroke(1.6, color));
}

fn render_refresh_cd_button(
    ui: &mut egui::Ui,
    idle_label: &str,
    last_refresh_at: Option<Instant>,
    volume_count: usize,
) -> bool {
    let elapsed = last_refresh_at.map(|t| t.elapsed());
    let is_scanning = elapsed.is_some_and(|e| e < Duration::from_millis(500));
    let show_feedback = elapsed.is_some_and(|e| e >= Duration::from_millis(500) && e < Duration::from_millis(2300));

    if is_scanning || show_feedback {
        ui.ctx().request_repaint_after(Duration::from_millis(60));
    }

    let (label, fg, border_col, bg) = if is_scanning {
        ("Ricerca CD...".to_string(), ON_PRIMARY_CONTAINER, CLINICAL_BLUE, PRIMARY_CONTAINER)
    } else if show_feedback {
        if volume_count == 0 {
            ("Nessun CD trovato".to_string(), ON_SURFACE_VARIANT, OUTLINE_STRONG, ELEVATED_HOVER)
        } else {
            let txt = if volume_count == 1 {
                "1 volume trovato".to_string()
            } else {
                format!("{volume_count} volumi trovati")
            };
            (txt, ON_SUCCESS_CONTAINER, READY_EMERALD, SUCCESS_CONTAINER)
        }
    } else {
        (idle_label.to_string(), ON_SURFACE_VARIANT, CRISP_BORDER, ELEVATED_SURFACE)
    };

    let font = egui::FontId::proportional(12.0);
    let galley = ui.painter().layout_no_wrap(label, font, fg);
    let icon_space = 13.0;
    let pad_x = 10.0;
    let gap = 6.0;
    let total_w = pad_x + icon_space + gap + galley.size().x + pad_x;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(total_w, 26.0), egui::Sense::click());

    let hover_bg = if is_scanning || show_feedback {
        bg
    } else if resp.hovered() {
        ELEVATED_HOVER
    } else {
        bg
    };
    let hover_border = if is_scanning || show_feedback {
        border_col
    } else if resp.hovered() {
        OUTLINE_STRONG
    } else {
        border_col
    };
    let hover_fg = if is_scanning || show_feedback {
        fg
    } else if resp.hovered() {
        ON_SURFACE
    } else {
        fg
    };

    ui.painter().rect(rect, 6.0, hover_bg, stroke(1.0, hover_border));
    let icon_center = egui::pos2(rect.left() + pad_x + icon_space * 0.5, rect.center().y);
    if is_scanning {
        let spinner_rect = egui::Rect::from_center_size(icon_center, egui::vec2(12.0, 12.0));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(spinner_rect), |ui| {
            ui.add(egui::Spinner::new().size(11.0).color(hover_fg));
        });
    } else {
        paint_reset_icon(ui.painter(), icon_center, 12.5, hover_fg);
    }
    ui.painter().galley(
        egui::pos2(
            rect.left() + pad_x + icon_space + gap,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        hover_fg,
    );
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.on_hover_text("Controlla ora se è stato inserito un CD/DVD DICOM")
        .clicked()
}

fn paint_reset_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    // Clean Lucide RotateCcw geometry: 270° open arc leaving a 90° gap on the left,
    // with a crisp L-shaped arrowhead at the 10:30 tip pointing counter-clockwise.
    let r = size * 0.39;
    let a_start: f32 = -2.35; // 10:30 top-left
    let a_end: f32 = 2.35; // 7:30 bottom-left
    let steps = 20;
    let mut prev = egui::pos2(center.x + r * a_start.cos(), center.y + r * a_start.sin());
    for i in 1..=steps {
        let a = a_start + (a_end - a_start) * (i as f32 / steps as f32);
        let next = egui::pos2(center.x + r * a.cos(), center.y + r * a.sin());
        painter.line_segment([prev, next], stroke(1.55, color));
        prev = next;
    }
    let tip = egui::pos2(center.x + r * a_start.cos(), center.y + r * a_start.sin());
    let wing = size * 0.27;
    painter.line_segment([tip, egui::pos2(tip.x, tip.y - wing)], stroke(1.55, color));
    painter.line_segment([tip, egui::pos2(tip.x + wing, tip.y)], stroke(1.55, color));
}

fn paint_wl_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let r = size * 0.44;
    painter.circle_stroke(center, r, stroke(1.4, color));
    // Fill left half of the contrast circle with a smooth polygon fan
    let mut pts = Vec::with_capacity(14);
    let steps = 12;
    for i in 0..=steps {
        let a = std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (i as f32 / steps as f32);
        pts.push(egui::pos2(center.x + (r - 0.6) * a.cos(), center.y + (r - 0.6) * a.sin()));
    }
    painter.add(egui::Shape::convex_polygon(pts, color, egui::Stroke::NONE));
}

fn paint_pan_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let h = size * 0.46;
    let tip = size * 0.16;
    // Cross shafts
    painter.line_segment([egui::pos2(center.x - h, center.y), egui::pos2(center.x + h, center.y)], stroke(1.4, color));
    painter.line_segment([egui::pos2(center.x, center.y - h), egui::pos2(center.x, center.y + h)], stroke(1.4, color));
    // Arrowheads
    for (dx, dy) in [(1.0_f32, 0.0_f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let p = egui::pos2(center.x + dx * h, center.y + dy * h);
        let px = -dy * tip;
        let py = dx * tip;
        painter.line_segment([p, egui::pos2(p.x - dx * tip + px, p.y - dy * tip + py)], stroke(1.3, color));
        painter.line_segment([p, egui::pos2(p.x - dx * tip - px, p.y - dy * tip - py)], stroke(1.3, color));
    }
}

fn paint_zoom_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let r = size * 0.30;
    let lens_c = egui::pos2(center.x - size * 0.10, center.y - size * 0.10);
    painter.circle_stroke(lens_c, r, stroke(1.5, color));
    let handle_start = egui::pos2(lens_c.x + r * 0.72, lens_c.y + r * 0.72);
    let handle_end = egui::pos2(center.x + size * 0.44, center.y + size * 0.44);
    painter.line_segment([handle_start, handle_end], stroke(1.8, color));
}

fn paint_invert_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let rect = egui::Rect::from_center_size(center, egui::vec2(size * 0.84, size * 0.84));
    painter.rect_stroke(rect, 2.0, stroke(1.4, color));
    painter.add(egui::Shape::convex_polygon(
        vec![rect.left_top(), rect.right_top(), rect.left_bottom()],
        color,
        egui::Stroke::NONE,
    ));
}

fn paint_mpr_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let rect = egui::Rect::from_center_size(center, egui::vec2(size * 0.92, size * 0.84));
    painter.rect_stroke(rect, 1.5, stroke(1.4, color));
    let split_x = rect.left() + rect.width() * 0.52;
    painter.line_segment(
        [egui::pos2(split_x, rect.top()), egui::pos2(split_x, rect.bottom())],
        stroke(1.3, color),
    );
    painter.line_segment(
        [egui::pos2(split_x, rect.center().y), egui::pos2(rect.right(), rect.center().y)],
        stroke(1.3, color),
    );
}

fn paint_camera_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let body = egui::Rect::from_center_size(
        egui::pos2(center.x, center.y + 0.8),
        egui::vec2(size * 0.98, size * 0.68),
    );
    painter.rect_stroke(body, 2.0, stroke(1.4, color));
    let bump = egui::Rect::from_center_size(
        egui::pos2(center.x, body.top() - 1.2),
        egui::vec2(size * 0.36, 2.6),
    );
    painter.rect_filled(bump, 1.0, color);
    painter.circle_stroke(body.center(), size * 0.19, stroke(1.3, color));
}

fn paint_sync_icon(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let h = size * 0.24;
    let w = size * 0.34;
    let left_ring = egui::Rect::from_center_size(
        egui::pos2(center.x - size * 0.18, center.y),
        egui::vec2(w * 1.35, h * 1.75),
    );
    let right_ring = egui::Rect::from_center_size(
        egui::pos2(center.x + size * 0.18, center.y),
        egui::vec2(w * 1.35, h * 1.75),
    );
    painter.rect_stroke(left_ring, h, stroke(1.35, color));
    painter.rect_stroke(right_ring, h, stroke(1.35, color));
}

fn paint_chevron_down(painter: &egui::Painter, center: egui::Pos2, size: f32, color: egui::Color32) {
    let h = size * 0.42;
    let p0 = egui::pos2(center.x - h, center.y - h * 0.45);
    let p1 = egui::pos2(center.x, center.y + h * 0.55);
    let p2 = egui::pos2(center.x + h, center.y - h * 0.45);
    painter.line_segment([p0, p1], stroke(1.4, color));
    painter.line_segment([p1, p2], stroke(1.4, color));
}

fn paint_chevron_horiz(
    painter: &egui::Painter,
    center: egui::Pos2,
    size: f32,
    right: bool,
    color: egui::Color32,
) {
    let h = size * 0.45;
    let dir = if right { 1.0 } else { -1.0 };
    let p0 = egui::pos2(center.x - dir * h * 0.5, center.y - h);
    let p1 = egui::pos2(center.x + dir * h * 0.5, center.y);
    let p2 = egui::pos2(center.x - dir * h * 0.5, center.y + h);
    painter.line_segment([p0, p1], stroke(1.5, color));
    painter.line_segment([p1, p2], stroke(1.5, color));
}

fn paint_warning_triangle(
    painter: &egui::Painter,
    center: egui::Pos2,
    size: f32,
    color: egui::Color32,
) {
    let h = size * 0.5;
    let top = egui::pos2(center.x, center.y - h * 0.9);
    let bl = egui::pos2(center.x - h * 0.95, center.y + h * 0.8);
    let br = egui::pos2(center.x + h * 0.95, center.y + h * 0.8);
    painter.line_segment([top, bl], stroke(1.3, color));
    painter.line_segment([bl, br], stroke(1.3, color));
    painter.line_segment([br, top], stroke(1.3, color));
    painter.line_segment(
        [egui::pos2(center.x, center.y - 1.8), egui::pos2(center.x, center.y + 1.4)],
        stroke(1.3, color),
    );
    painter.circle_filled(egui::pos2(center.x, center.y + 3.0), 0.75, color);
}

fn stitch_modality_colors(modality: &str) -> (egui::Color32, egui::Color32) {
    match modality.to_ascii_uppercase().as_str() {
        "CT" => (PRIMARY_CONTAINER, ON_PRIMARY_CONTAINER),
        "MR" => (MR_CONTAINER, MR_TEXT),
        "DX" | "CR" | "XA" | "MG" => (SUCCESS_CONTAINER, ON_SUCCESS_CONTAINER),
        "US" => (AMBER_TINT, STREAM_AMBER),
        _ => (NEUTRAL_BADGE, ON_NEUTRAL_BADGE),
    }
}

fn volume_title_for_index(index: &IndexResult, volumes: &[VolumeSource]) -> String {
    if let Some(vol) = volumes.iter().find(|v| v.mount_path == index.source_path) {
        if vol.kind.is_optical() {
            return format!("CD-ROM: {}", vol.label);
        }
        return vol.label.clone();
    }
    let name = path_display_name(&index.source_path);
    if index.media_kind.is_optical() {
        format!("CD-ROM: {name}")
    } else {
        name
    }
}

fn count_unique_patients(index: &IndexResult) -> usize {
    let mut names = HashSet::new();
    for s in &index.studies {
        let p = s.patient_name.trim().to_ascii_uppercase();
        if !p.is_empty() {
            names.insert(p);
        }
    }
    names.len().max(if index.studies.is_empty() { 0 } else { 1 })
}

fn path_display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(String::from)
        .unwrap_or_else(|| path.display().to_string())
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn resolve_dropped_directory(path: &Path) -> PathBuf {
    if path.is_file() {
        path.parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| path.to_path_buf())
    } else {
        path.to_path_buf()
    }
}

fn preset_display_name(name: &str) -> &str {
    match name {
        "Lung" => "Polmone",
        "Soft Tissue" => "Tessuti Molli",
        "Bone" => "Osso",
        "Brain" => "Encefalo",
        "Liver" => "Fegato",
        other => other,
    }
}

fn format_patient_name(raw: &str) -> String {
    raw.split('^')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_dicom_date(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() == 8 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        format!("{}-{}-{}", &trimmed[0..4], &trimmed[4..6], &trimmed[6..8])
    } else {
        trimmed.to_string()
    }
}

fn clamp_slice_step(current: usize, delta: isize, total: usize) -> usize {
    if total == 0 {
        return 0;
    }
    let max_idx = (total - 1) as isize;
    (current as isize + delta).clamp(0, max_idx) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patient_name_formats_dicom_carets() {
        assert_eq!(format_patient_name("ROSSI^MARIO^^^"), "ROSSI MARIO");
        assert_eq!(format_patient_name("  DOE ^ JANE "), "DOE JANE");
        assert_eq!(format_patient_name(""), "");
    }

    #[test]
    fn dicom_date_formats_iso_when_valid() {
        assert_eq!(format_dicom_date("20260415"), "2026-04-15");
        assert_eq!(format_dicom_date("2026-04-15"), "2026-04-15");
        assert_eq!(format_dicom_date(""), "");
    }

    #[test]
    fn slice_step_clamps_within_bounds() {
        assert_eq!(clamp_slice_step(0, -1, 10), 0);
        assert_eq!(clamp_slice_step(0, 1, 10), 1);
        assert_eq!(clamp_slice_step(9, 5, 10), 9);
        assert_eq!(clamp_slice_step(5, -2, 10), 3);
        assert_eq!(clamp_slice_step(0, 1, 0), 0);
    }

    #[test]
    fn preset_names_map_to_italian_stitch_labels() {
        assert_eq!(preset_display_name("Lung"), "Polmone");
        assert_eq!(preset_display_name("Soft Tissue"), "Tessuti Molli");
        assert_eq!(preset_display_name("Bone"), "Osso");
        assert_eq!(preset_display_name("Brain"), "Encefalo");
        assert_eq!(preset_display_name("Liver"), "Fegato");
        assert_eq!(preset_display_name("Custom"), "Custom");
    }

    #[test]
    fn dropped_file_resolves_to_parent_directory() {
        let dir = tempfile::tempdir().unwrap();
        let dicomdir = dir.path().join("DICOMDIR");
        std::fs::write(&dicomdir, b"test").unwrap();

        assert_eq!(resolve_dropped_directory(&dicomdir), dir.path());
        assert_eq!(resolve_dropped_directory(dir.path()), dir.path());
    }

    #[test]
    fn no_invalid_premultiplied_tints() {
        for c in [BLUE_DROP_TINT, AMBER_TINT, RED_TINT] {
            assert!(c.r() <= c.a());
            assert!(c.g() <= c.a());
            assert!(c.b() <= c.a());
        }
    }

    fn make_sample_index() -> IndexResult {
        use crate::domain::{SliceRef, StudyGroup};
        let make_series = |uid: &str, num: i32, desc: &str, modality: &str, count: usize| {
            SeriesSummary {
                series_uid: uid.to_string(),
                series_number: Some(num),
                description: desc.to_string(),
                modality: modality.to_string(),
                study_uid: "1.2.3".to_string(),
                study_description: "TC TORACE DEMO".to_string(),
                study_date: "20261226".to_string(),
                patient_name: "ROSSI^MARIO".to_string(),
                slices: (0..count)
                    .map(|i| SliceRef {
                        instance_number: (i + 1) as i32,
                        slice_location: Some(i as f32),
                        relative_path: PathBuf::from(format!("DICOM/IM{i:04}")),
                        full_path: PathBuf::from(format!("/tmp/demo/DICOM/IM{i:04}")),
                    })
                    .collect(),
            }
        };

        IndexResult {
            source_path: PathBuf::from("/tmp/quickdicom_demo_cd"),
            media_kind: MediaKind::OpticalCdDvd,
            used_dicomdir: true,
            elapsed_ms: 2,
            studies: vec![StudyGroup {
                study_uid: "1.2.3".to_string(),
                description: "TC TORACE DEMO".to_string(),
                study_date: "20261226".to_string(),
                patient_name: "ROSSI^MARIO".to_string(),
                series: vec![
                    make_series("1.2.3.1", 1, "SCOUT AP/LAT", "CT", 2),
                    make_series("1.2.3.2", 2, "TORACE 1.25MM AXIAL", "CT", 40),
                    make_series("1.2.3.3", 3, "ENCEFALO T1 AXIAL", "MR", 30),
                ],
            }],
            warnings: Vec::new(),
        }
    }

    #[test]
    fn launcher_layout_stacks_vertically_without_horizontal_overflow() {
        for (w, h) in [(1340.0_f32, 790.0_f32), (960.0_f32, 640.0_f32)] {
            for indexed in [false, true] {
                let ctx = egui::Context::default();
                configure_theme(&ctx);
                let mut app = DcmApp {
                    cd_watcher: CdWatcher::start(None),
                    logo_texture: None,
                    retiring_textures: Vec::new(),
                    retiring_textures_prev: Vec::new(),
                    auto_indexed_paths: HashSet::new(),
                    screen: AppScreen::Launcher(LauncherState {
                        indexing: None,
                        indexed: if indexed {
                            Some(make_sample_index())
                        } else {
                            None
                        },
                        last_error: None,
                        hovered_series_uid: None,
                        previews: HashMap::new(),
                        preview_rx: None,
                        preview_cancel: None,
                        last_refresh_at: None,
                    }),
                };

                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(w, h),
                    )),
                    ..Default::default()
                };

                // Run two frames so ScrollArea/sizing settles cleanly.
                let mut card_bounds = egui::Rect::NOTHING;
                for _ in 0..2 {
                    let out = ctx.run(input.clone(), |ctx| {
                        app.show_launcher(ctx);
                    });
                    card_bounds = out
                        .shapes
                        .iter()
                        .filter_map(|cs| {
                            let r = cs.shape.visual_bounding_rect();
                            // Pick launcher card / inner frames (exclude full-screen CentralPanel bg)
                            if r.width() > 200.0 && r.width() < w - 10.0 && r.height() > 50.0 {
                                Some(r)
                            } else {
                                None
                            }
                        })
                        .fold(egui::Rect::NOTHING, |acc, r| {
                            if acc == egui::Rect::NOTHING {
                                r
                            } else {
                                acc.union(r)
                            }
                        });
                }

                assert!(
                    card_bounds.is_positive(),
                    "launcher card should render visible geometry at {w}x{h} (indexed={indexed})"
                );
                assert!(
                    card_bounds.left() >= 0.0 && card_bounds.right() <= w + 1.0,
                    "launcher card overflowed horizontally at {w}x{h} (indexed={indexed}): {card_bounds:?}"
                );
                let min_h = if indexed { 420.0 } else { 180.0 };
                assert!(
                    card_bounds.height() >= min_h,
                    "launcher card collapsed vertically at {w}x{h} (indexed={indexed}): height={:.1} < {min_h}",
                    card_bounds.height()
                );
            }
        }
    }

    #[test]
    fn cursor_anchored_zoom_preserves_anchor_point() {
        let mut vt = ViewTransform {
            zoom: 1.0,
            pan: [0.0, 0.0],
            ..Default::default()
        };
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        // Anchor at (750, 250) -> normalized offset (+0.25, -0.25)
        apply_cursor_anchored_zoom(&mut vt, rect, egui::pos2(750.0, 250.0), 2.0);
        assert!((vt.zoom - 2.0).abs() < 1e-5);
        assert!((vt.pan[0] - (-0.25)).abs() < 1e-5);
        assert!((vt.pan[1] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn series_display_desc_uses_modality_fallback() {
        use crate::domain::SeriesSummary;
        let s = SeriesSummary {
            series_uid: "1.2".into(),
            series_number: Some(5),
            description: "   ".into(),
            modality: "MR".into(),
            study_uid: "1".into(),
            study_description: "".into(),
            study_date: "".into(),
            patient_name: "".into(),
            slices: Vec::new(),
        };
        assert_eq!(series_display_desc(&s), "Serie MR");
    }

    #[test]
    fn retire_workspace_textures_holds_handles_across_transition_frame() {
        let ctx = egui::Context::default();
        let tex = ctx.load_texture(
            "test_thumb",
            egui::ColorImage::example(),
            egui::TextureOptions::LINEAR,
        );
        let mut ws = WorkspaceState::new(make_sample_index(), "1.2.3.1", &ctx);
        ws.series_thumbnails.insert("1.2.3.1".to_string(), tex);

        let mut app = DcmApp {
            cd_watcher: CdWatcher::start(None),
            logo_texture: None,
            retiring_textures: Vec::new(),
            retiring_textures_prev: Vec::new(),
            auto_indexed_paths: HashSet::new(),
            screen: AppScreen::Workspace(Box::new(ws)),
        };

        app.transition_to_launcher(None, None, None);
        assert_eq!(app.retiring_textures.len(), 1);
        assert!(app.retiring_textures_prev.is_empty());

        // Simulate next frame swap: handle stays alive one more frame.
        app.retiring_textures_prev.clear();
        std::mem::swap(&mut app.retiring_textures_prev, &mut app.retiring_textures);
        assert!(app.retiring_textures.is_empty());
        assert_eq!(app.retiring_textures_prev.len(), 1);

        // Following frame frees it safely after GPU submission.
        app.retiring_textures_prev.clear();
        assert!(app.retiring_textures_prev.is_empty());
    }

    #[test]
    fn ui_contains_no_tofu_prone_symbol_glyphs() {
        let src = include_str!("app.rs");
        let banned = ['●', '→', '←', 'ⓘ', '✓', '↺', '▾', '⚠', '‹', '›', '•', '…', 'ª'];
        for (line_no, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") || trimmed.starts_with("let banned") {
                continue;
            }
            for ch in banned {
                assert!(
                    !line.contains(ch),
                    "found tofu-prone glyph '{ch}' at src/app.rs:{}: {line}",
                    line_no + 1
                );
            }
        }
    }

    #[test]
    fn preview_indices_pick_center_slices() {
        assert_eq!(pick_center_preview_indices(0, 3), Vec::<usize>::new());
        assert_eq!(pick_center_preview_indices(1, 3), vec![0]);
        assert_eq!(pick_center_preview_indices(2, 3), vec![0, 1]);
        assert_eq!(pick_center_preview_indices(3, 3), vec![0, 1, 2]);
        let p26 = pick_center_preview_indices(26, 3);
        assert_eq!(p26.len(), 3);
        assert!(p26[0] < p26[1] && p26[1] < p26[2]);
        assert!(p26[0] >= 5 && p26[2] <= 20);
        let p_opt = pick_center_preview_indices(26, 2);
        assert_eq!(p_opt.len(), 2);
        assert!(p_opt[0] < p_opt[1]);
    }

    #[test]
    fn stitch_slider_renders_visible_track_and_handles_mr_range() {
        let ctx = egui::Context::default();
        configure_theme(&ctx);
        let mut wl = 1300.0_f32;
        let mut ww = 2995.0_f32;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(300.0, 200.0),
            )),
            ..Default::default()
        };
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.set_width(240.0);
                draw_stitch_slider(ui, egui::Id::new("wl_t"), &mut wl, -1200.0, 4000.0, false);
                draw_stitch_slider(ui, egui::Id::new("ww_t"), &mut ww, 1.0, 8000.0, true);
            });
        });
        assert!((wl - 1300.0).abs() < 1e-3);
        assert!((ww - 2995.0).abs() < 1e-3);
        // Must paint recessed track + blue active fill + handle circles (at least 6 shapes total)
        let shape_count = out.shapes.len();
        assert!(shape_count >= 6, "expected >=6 slider shapes, got {shape_count}");
    }

    #[test]
    fn crop_screenshot_keeps_only_right_viewport_region() {
        // 200x100 screenshot with 2x scale over a 100x50 logical screen
        let mut pixels = vec![egui::Color32::from_rgb(20, 20, 20); 200 * 100];
        for y in 20..100 {
            for x in 60..200 {
                pixels[y * 200 + x] = egui::Color32::from_rgb(200, 100, 50);
            }
        }
        let img = egui::ColorImage {
            size: [200, 100],
            pixels,
        };
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(100.0, 50.0));
        // Exclude top bar (y < 10) and left sidebar (x < 30)
        let viewport = egui::Rect::from_min_max(egui::pos2(30.0, 10.0), egui::pos2(100.0, 50.0));
        let cropped = crop_screenshot_to_viewport(&img, screen, Some(viewport)).unwrap();
        assert_eq!(cropped.dimensions(), (140, 80));
        assert_eq!(cropped.get_pixel(0, 0).0, [200, 100, 50, 255]);
        assert_eq!(cropped.get_pixel(139, 79).0, [200, 100, 50, 255]);
    }
}
