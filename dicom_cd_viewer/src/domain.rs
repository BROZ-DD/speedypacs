//! Single-source-of-truth domain model for SpeedyPACS (`speedypacs`).
//!
//! Pure data shapes and domain invariants only: zero I/O, zero OS calls, zero UI/GPU dependencies.
//! Every Wave 2 module (`cd_detector`, `dicom_index`, `io_scheduler`, `cache`, `renderer`, `app`)
//! communicates exclusively through these types.

use std::path::PathBuf;
use std::sync::Arc;

/// Classification of the underlying storage medium hosting DICOM files.
///
/// Drives the I/O scheduler's concurrency policy: optical drives suffer 80–150 ms seek
/// penalties and MUST be read sequentially on a single I/O thread, whereas flash/NVMe
/// media can serve concurrent reads without thrashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaKind {
    OpticalCdDvd,
    Removable,
    LocalDirectory,
}

impl MediaKind {
    /// Returns `true` when the source is an optical CD/DVD drive.
    #[inline]
    pub fn is_optical(self) -> bool {
        matches!(self, Self::OpticalCdDvd)
    }

    /// Returns `true` when the I/O scheduler should strictly serialize reads
    /// in sequential order to prevent head-seek thrashing.
    #[inline]
    pub fn prefer_sequential_io(self) -> bool {
        matches!(self, Self::OpticalCdDvd)
    }

    /// Short human-readable classification label for UI badges and telemetry.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::OpticalCdDvd => "Optical CD/DVD",
            Self::Removable => "Removable Media",
            Self::LocalDirectory => "Local Directory",
        }
    }
}

/// A detected storage volume or user-selected directory that may contain a DICOM study.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolumeSource {
    pub mount_path: PathBuf,
    pub label: String,
    pub kind: MediaKind,
    pub has_dicomdir: bool,
}

/// Lightweight pointer to a single DICOM image instance within a series.
///
/// Populated during fast-path `DICOMDIR` indexing or header-only scanning without
/// reading pixel data.
#[derive(Debug, Clone, PartialEq)]
pub struct SliceRef {
    pub instance_number: i32,
    pub slice_location: Option<f32>,
    pub relative_path: PathBuf,
    pub full_path: PathBuf,
}

/// Indexed metadata and ordered slice references for one DICOM series.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesSummary {
    pub series_uid: String,
    pub series_number: Option<i32>,
    pub description: String,
    pub modality: String,
    pub study_uid: String,
    pub study_description: String,
    pub study_date: String,
    pub patient_name: String,
    pub slices: Vec<SliceRef>,
}

impl SeriesSummary {
    /// Number of slices indexed in this series.
    #[inline]
    pub fn slice_count(&self) -> usize {
        self.slices.len()
    }

    /// Compact, human-readable title suitable for the series picker list.
    pub fn display_title(&self) -> String {
        let modality = if self.modality.trim().is_empty() {
            "OT"
        } else {
            self.modality.trim()
        };
        let desc = self.description.trim();

        match (self.series_number, desc.is_empty()) {
            (Some(num), false) => format!("S{} · {} — {}", num, modality, desc),
            (Some(num), true) => format!("S{} · {}", num, modality),
            (None, false) => format!("{} — {}", modality, desc),
            (None, true) => modality.to_string(),
        }
    }
}

/// A DICOM study grouping one or more [`SeriesSummary`] entries.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyGroup {
    pub study_uid: String,
    pub description: String,
    pub study_date: String,
    pub patient_name: String,
    pub series: Vec<SeriesSummary>,
}

/// Complete output of indexing a CD volume or local directory.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexResult {
    pub source_path: PathBuf,
    pub media_kind: MediaKind,
    pub used_dicomdir: bool,
    pub elapsed_ms: u64,
    pub studies: Vec<StudyGroup>,
    pub warnings: Vec<String>,
}

impl IndexResult {
    /// Finds a series by its `SeriesInstanceUID`.
    pub fn find_series(&self, uid: &str) -> Option<&SeriesSummary> {
        self.all_series().find(|series| series.series_uid == uid)
    }

    /// Iterates over every series across all studies in index order.
    pub fn all_series(&self) -> impl Iterator<Item = &SeriesSummary> {
        self.studies.iter().flat_map(|study| study.series.iter())
    }

    /// Total number of slices across all indexed studies and series.
    pub fn total_slices(&self) -> usize {
        self.all_series().map(SeriesSummary::slice_count).sum()
    }
}

/// Fully decoded, modality-rescaled 2D slice ready for zero-copy upload to a GPU `R32Float` texture.
///
/// Pixel values are stored in row-major order (`width * height` elements) as `f32`
/// after applying `RescaleSlope` and `RescaleIntercept` (e.g., Hounsfield Units for CT).
#[derive(Debug, Clone)]
pub struct DecodedSlice {
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<[f32]>,
    pub min_val: f32,
    pub max_val: f32,
    pub default_window_width: f32,
    pub default_window_level: f32,
    pub invert_monochrome: bool,
    pub modality: String,
    pub instance_number: i32,
    pub slice_location: Option<f32>,
    pub pixel_spacing: Option<[f32; 2]>,
}

impl DecodedSlice {
    /// Resident memory footprint of the `f32` pixel buffer in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.pixels.len() * std::mem::size_of::<f32>()
    }
}

/// Clinical Window/Level preset with keyboard shortcut binding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowPreset {
    pub name: &'static str,
    pub width: f32,
    pub level: f32,
    pub shortcut: &'static str,
}

/// Standard CT Window/Level presets (Hounsfield Units), aligned with the SpeedyPACS design system.
pub const CT_PRESETS: &[WindowPreset] = &[
    WindowPreset {
        name: "Lung",
        width: 1500.0,
        level: -600.0,
        shortcut: "1",
    },
    WindowPreset {
        name: "Soft Tissue",
        width: 400.0,
        level: 40.0,
        shortcut: "2",
    },
    WindowPreset {
        name: "Bone",
        width: 1500.0,
        level: 300.0,
        shortcut: "3",
    },
    WindowPreset {
        name: "Brain",
        width: 80.0,
        level: 40.0,
        shortcut: "4",
    },
    WindowPreset {
        name: "Liver",
        width: 150.0,
        level: 60.0,
        shortcut: "5",
    },
];

/// Streaming progress counters for a single series.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeriesLoadProgress {
    pub loaded: usize,
    pub total: usize,
    pub failed: usize,
}

impl SeriesLoadProgress {
    /// Completion ratio in `[0.0, 1.0]`, counting both successfully decoded and failed slices
    /// so a single corrupt frame does not stall progress below 100%.
    #[inline]
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            return 0.0;
        }
        let processed = self.loaded.saturating_add(self.failed);
        (processed as f32 / self.total as f32).clamp(0.0, 1.0)
    }

    /// Returns `true` when every slice in the series has either loaded or failed.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.loaded.saturating_add(self.failed) >= self.total
    }
}

/// Cumulative I/O and decode performance metrics reported to the UI status bar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoStats {
    pub files_read: u64,
    pub bytes_read: u64,
    pub decode_errors: u64,
    pub first_slice_ms: Option<u64>,
    pub active_series_ms: Option<u64>,
    pub elapsed_ms: u64,
}

/// Typed cache key uniquely addressing a slice within an indexed series.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SliceKey {
    pub series_uid: String,
    pub slice_index: usize,
}

impl SliceKey {
    /// Constructs a [`SliceKey`] from any string-like series UID and zero-based slice index.
    #[inline]
    pub fn new(series_uid: impl Into<String>, slice_index: usize) -> Self {
        Self {
            series_uid: series_uid.into(),
            slice_index,
        }
    }
}

/// Alias for [`SliceKey`] used by the slice cache interface.
pub type CacheKey = SliceKey;

/// Events emitted asynchronously from the I/O + decode pipeline to the UI thread.
#[derive(Debug, Clone)]
pub enum LoadEvent {
    SliceReady {
        series_uid: String,
        slice_index: usize,
        slice: Arc<DecodedSlice>,
    },
    SliceFailed {
        series_uid: String,
        slice_index: usize,
        error: String,
    },
    SeriesProgress {
        series_uid: String,
        progress: SeriesLoadProgress,
    },
    StatsUpdated(IoStats),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_series(uid: &str, num: Option<i32>, desc: &str, slices: usize) -> SeriesSummary {
        SeriesSummary {
            series_uid: uid.to_string(),
            series_number: num,
            description: desc.to_string(),
            modality: "CT".to_string(),
            study_uid: "1.2.3".to_string(),
            study_description: "CT CHEST".to_string(),
            study_date: "20260101".to_string(),
            patient_name: "DOE^JANE".to_string(),
            slices: (0..slices)
                .map(|i| SliceRef {
                    instance_number: (i + 1) as i32,
                    slice_location: Some(i as f32 * 1.25),
                    relative_path: PathBuf::from(format!("DICOM/IM{:04}", i)),
                    full_path: PathBuf::from(format!("/Volumes/CD/DICOM/IM{:04}", i)),
                })
                .collect(),
        }
    }

    #[test]
    fn media_kind_policies() {
        assert!(MediaKind::OpticalCdDvd.is_optical());
        assert!(MediaKind::OpticalCdDvd.prefer_sequential_io());
        assert!(!MediaKind::Removable.is_optical());
        assert!(!MediaKind::Removable.prefer_sequential_io());
        assert!(!MediaKind::LocalDirectory.is_optical());
        assert!(!MediaKind::LocalDirectory.prefer_sequential_io());
    }

    #[test]
    fn series_summary_helpers() {
        let s1 = sample_series("1.2.3.1", Some(2), "LUNG 1.25MM", 120);
        assert_eq!(s1.slice_count(), 120);
        assert_eq!(s1.display_title(), "S2 · CT — LUNG 1.25MM");

        let s2 = sample_series("1.2.3.2", Some(3), "   ", 10);
        assert_eq!(s2.display_title(), "S3 · CT");

        let s3 = sample_series("1.2.3.3", None, "SCOUT", 1);
        assert_eq!(s3.display_title(), "CT — SCOUT");
    }

    #[test]
    fn index_result_queries() {
        let index = IndexResult {
            source_path: PathBuf::from("/Volumes/STUDY_CD"),
            media_kind: MediaKind::OpticalCdDvd,
            used_dicomdir: true,
            elapsed_ms: 14,
            studies: vec![StudyGroup {
                study_uid: "1.2.3".to_string(),
                description: "CT CHEST".to_string(),
                study_date: "20260101".to_string(),
                patient_name: "DOE^JANE".to_string(),
                series: vec![
                    sample_series("uid-a", Some(1), "SCOUT", 2),
                    sample_series("uid-b", Some(2), "AXIAL", 250),
                ],
            }],
            warnings: Vec::new(),
        };

        assert_eq!(index.total_slices(), 252);
        assert_eq!(index.all_series().count(), 2);
        assert_eq!(index.find_series("uid-b").unwrap().slice_count(), 250);
        assert!(index.find_series("missing").is_none());
    }

    #[test]
    fn decoded_slice_byte_size() {
        let pixels: Arc<[f32]> = Arc::from(vec![0.0_f32; 512 * 512]);
        let slice = DecodedSlice {
            width: 512,
            height: 512,
            pixels,
            min_val: -1024.0,
            max_val: 3071.0,
            default_window_width: 400.0,
            default_window_level: 40.0,
            invert_monochrome: false,
            modality: "CT".to_string(),
            instance_number: 1,
            slice_location: Some(0.0),
            pixel_spacing: Some([0.7, 0.7]),
        };
        assert_eq!(slice.byte_size(), 512 * 512 * 4);
    }

    #[test]
    fn progress_and_presets() {
        assert_eq!(CT_PRESETS.len(), 5);
        assert_eq!(CT_PRESETS[0].name, "Lung");
        assert_eq!(CT_PRESETS[0].width, 1500.0);
        assert_eq!(CT_PRESETS[0].level, -600.0);
        assert_eq!(CT_PRESETS[1].name, "Soft Tissue");
        assert_eq!(CT_PRESETS[2].name, "Bone");
        assert_eq!(CT_PRESETS[4].name, "Liver");

        let empty = SeriesLoadProgress::default();
        assert_eq!(empty.fraction(), 0.0);
        assert!(empty.is_complete());

        let half = SeriesLoadProgress {
            loaded: 45,
            total: 100,
            failed: 5,
        };
        assert!((half.fraction() - 0.5).abs() < 1e-6);
        assert!(!half.is_complete());

        let done = SeriesLoadProgress {
            loaded: 98,
            total: 100,
            failed: 2,
        };
        assert_eq!(done.fraction(), 1.0);
        assert!(done.is_complete());
    }

    #[test]
    fn slice_key_equality() {
        let a = SliceKey::new("1.2.3.4", 7);
        let b: CacheKey = SliceKey {
            series_uid: "1.2.3.4".to_string(),
            slice_index: 7,
        };
        assert_eq!(a, b);
    }
}
