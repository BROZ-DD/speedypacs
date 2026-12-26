//! Fast DICOM study/series indexing for optical CD/DVDs and local directories.
//!
//! Strategy:
//! 1. **Fast path (`DICOMDIR`)**: parse only the `DICOMDIR` index file and resolve
//!    `ReferencedFileID` paths case-insensitively (for ISO-9660/Joliet portability).
//! 2. **Fallback path (header-only scan)**: walk candidate files (including extensionless
//!    DICOM instances), sort lexicographically for sequential LBA reads on optical media,
//!    and stop reading strictly before `PixelData` (`7FE0,0010`).

use crate::cd_detector::find_dicomdir_in_root;
use crate::dicom_decode::{is_explicit_long_vr, is_valid_explicit_vr, skip_undefined_length_sq};
use crate::domain::{IndexResult, MediaKind, SeriesSummary, SliceRef, StudyGroup};
use anyhow::{anyhow, Result};
use dicom_core::value::PrimitiveValue;
use dicom_dictionary_std::tags;
use dicom_object::{open_file, DefaultDicomObject, InMemDicomObject, OpenFileOptions};
use log::{debug, info, warn};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

const MAX_FALLBACK_FILE_WARNINGS: usize = 20;

const SKIP_FILENAMES: &[&str] = &[
    ".ds_store",
    "thumbs.db",
    "dicomdir",
    "autorun.inf",
    "desktop.ini",
];

const SKIP_EXTENSIONS: &[&str] = &[
    "exe", "dll", "pdf", "txt", "html", "htm", "xml", "jpg", "jpeg", "png", "gif", "bmp", "tif",
    "tiff", "json", "md", "ini", "inf", "ico", "zip", "tar", "gz", "7z", "rar", "bat", "sh",
    "cmd", "ps1", "csv", "log", "rtf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "app", "dmg",
    "pkg", "so", "dylib", "bin", "cfg", "url", "css", "js", "svg", "mp4", "avi", "mov", "wav",
    "mp3",
];

/// Indexes a mounted optical volume or local directory into ordered studies and series.
///
/// Never reads `PixelData` bytes during indexing.
pub fn index_directory(root: &Path, media_kind: MediaKind) -> Result<IndexResult> {
    if !root.exists() {
        return Err(anyhow!("Directory does not exist: {}", root.display()));
    }
    if !root.is_dir() {
        return Err(anyhow!("Path is not a directory: {}", root.display()));
    }

    let started = Instant::now();
    let mut warnings = Vec::new();

    if let Some(dicomdir_path) = find_dicomdir_in_root(root) {
        info!("Found DICOMDIR fast-path index: {}", dicomdir_path.display());
        match parse_dicomdir_fast_path(root, &dicomdir_path) {
            Ok((mut studies, mut dir_warnings)) => {
                warnings.append(&mut dir_warnings);
                let slice_count: usize = studies
                    .iter()
                    .flat_map(|s| s.series.iter())
                    .map(SeriesSummary::slice_count)
                    .sum();
                if slice_count > 0 {
                    enrich_unnamed_series_from_headers(&mut studies, media_kind);
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    info!(
                        "DICOMDIR indexed {slice_count} slice(s) across {} stud(ies) in {elapsed_ms} ms",
                        studies.len()
                    );
                    return Ok(IndexResult {
                        source_path: root.to_path_buf(),
                        media_kind,
                        used_dicomdir: true,
                        elapsed_ms,
                        studies,
                        warnings,
                    });
                }
                warnings.push(format!(
                    "DICOMDIR at {} yielded 0 valid slices; falling back to header-only scan.",
                    dicomdir_path.display()
                ));
            }
            Err(err) => {
                let msg = format!(
                    "Failed to parse DICOMDIR at {} ({err}); falling back to header-only scan.",
                    dicomdir_path.display()
                );
                warn!("{msg}");
                warnings.push(msg);
            }
        }
    }

    let (studies, mut scan_warnings) = scan_headers_fallback(root, media_kind);
    warnings.append(&mut scan_warnings);

    let slice_count: usize = studies
        .iter()
        .flat_map(|s| s.series.iter())
        .map(SeriesSummary::slice_count)
        .sum();
    if slice_count == 0 {
        warnings.push(format!(
            "No valid DICOM image files found in {}.",
            root.display()
        ));
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    info!(
        "Fallback scan indexed {slice_count} slice(s) across {} stud(ies) in {elapsed_ms} ms",
        studies.len()
    );

    Ok(IndexResult {
        source_path: root.to_path_buf(),
        media_kind,
        used_dicomdir: false,
        elapsed_ms,
        studies,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Internal record model & shared grouping/sorting
// ---------------------------------------------------------------------------

struct IndexedSliceRecord {
    study_uid: String,
    study_description: String,
    study_date: String,
    patient_name: String,
    series_uid: String,
    series_number: Option<i32>,
    series_description: String,
    modality: String,
    slice: SliceRef,
}

fn group_and_sort_records(records: Vec<IndexedSliceRecord>) -> Vec<StudyGroup> {
    let mut study_map: HashMap<String, StudyGroup> = HashMap::new();
    let mut series_index_map: HashMap<(String, String), usize> = HashMap::new();

    for rec in records {
        let study = study_map
            .entry(rec.study_uid.clone())
            .or_insert_with(|| StudyGroup {
                study_uid: rec.study_uid.clone(),
                description: rec.study_description.clone(),
                study_date: rec.study_date.clone(),
                patient_name: rec.patient_name.clone(),
                series: Vec::new(),
            });

        if study.description.is_empty() && !rec.study_description.is_empty() {
            study.description = rec.study_description.clone();
        }
        if study.study_date.is_empty() && !rec.study_date.is_empty() {
            study.study_date = rec.study_date.clone();
        }
        if study.patient_name.is_empty() && !rec.patient_name.is_empty() {
            study.patient_name = rec.patient_name.clone();
        }

        let key = (rec.study_uid.clone(), rec.series_uid.clone());
        let series_pos = if let Some(&pos) = series_index_map.get(&key) {
            pos
        } else {
            let pos = study.series.len();
            study.series.push(SeriesSummary {
                series_uid: rec.series_uid,
                series_number: rec.series_number,
                description: rec.series_description.clone(),
                modality: rec.modality.clone(),
                study_uid: rec.study_uid,
                study_description: study.description.clone(),
                study_date: study.study_date.clone(),
                patient_name: study.patient_name.clone(),
                slices: Vec::new(),
            });
            series_index_map.insert(key, pos);
            pos
        };

        let series = &mut study.series[series_pos];
        if series.series_number.is_none() && rec.series_number.is_some() {
            series.series_number = rec.series_number;
        }
        if series.description.is_empty() && !rec.series_description.is_empty() {
            series.description = rec.series_description;
        }
        if series.modality.is_empty() && !rec.modality.is_empty() {
            series.modality = rec.modality;
        }
        series.slices.push(rec.slice);
    }

    let mut studies: Vec<StudyGroup> = study_map.into_values().collect();
    for study in &mut studies {
        for series in &mut study.series {
            // Keep denormalized study metadata in sync if later slices filled gaps.
            if series.study_description.is_empty() {
                series.study_description = study.description.clone();
            }
            if series.study_date.is_empty() {
                series.study_date = study.study_date.clone();
            }
            if series.patient_name.is_empty() {
                series.patient_name = study.patient_name.clone();
            }
            series.slices.sort_by(compare_slices);
        }
        study.series.sort_by(|a, b| {
            a.series_number
                .unwrap_or(i32::MAX)
                .cmp(&b.series_number.unwrap_or(i32::MAX))
                .then_with(|| a.series_uid.cmp(&b.series_uid))
        });
    }

    studies.sort_by(|a, b| {
        a.study_date
            .cmp(&b.study_date)
            .then_with(|| a.description.cmp(&b.description))
            .then_with(|| a.study_uid.cmp(&b.study_uid))
    });

    studies
}

fn compare_slices(a: &SliceRef, b: &SliceRef) -> Ordering {
    a.instance_number
        .cmp(&b.instance_number)
        .then_with(|| compare_slice_location(a.slice_location, b.slice_location))
        .then_with(|| a.relative_path.cmp(&b.relative_path))
}

fn compare_slice_location(a: Option<f32>, b: Option<f32>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

// ---------------------------------------------------------------------------
// Fast Path: DICOMDIR parsing
// ---------------------------------------------------------------------------

fn parse_dicomdir_fast_path(
    root: &Path,
    dicomdir_path: &Path,
) -> Result<(Vec<StudyGroup>, Vec<String>)> {
    let obj: DefaultDicomObject = open_file(dicomdir_path)?;
    let seq_elem = obj
        .element(tags::DIRECTORY_RECORD_SEQUENCE)
        .map_err(|_| anyhow!("DICOMDIR is missing DirectoryRecordSequence (0004,1220)"))?;
    let items = seq_elem
        .items()
        .ok_or_else(|| anyhow!("DirectoryRecordSequence (0004,1220) is not a sequence"))?;

    let dicomdir_parent = dicomdir_path.parent().filter(|p| *p != root);
    let mut resolver = CaseInsensitiveResolver::new();
    let mut warnings = Vec::new();
    let mut records = Vec::with_capacity(items.len());

    let mut cur_patient_name = String::new();
    let mut cur_study_uid = String::new();
    let mut cur_study_desc = String::new();
    let mut cur_study_date = String::new();
    let mut cur_series_uid = String::new();
    let mut cur_series_number: Option<i32> = None;
    let mut cur_series_desc = String::new();
    let mut cur_modality = String::new();

    for item in items {
        // RecordInUseFlag == 0 marks deleted/inactive directory entries per DICOM PS3.3.
        if let Ok(in_use) = item.element(tags::RECORD_IN_USE_FLAG) {
            if let Ok(flag) = in_use.to_int::<u16>() {
                if flag == 0 {
                    continue;
                }
            }
        }

        let record_type = get_string(item, tags::DIRECTORY_RECORD_TYPE)
            .unwrap_or_default()
            .to_ascii_uppercase();

        match record_type.as_str() {
            "PATIENT" => {
                cur_patient_name = get_string(item, tags::PATIENT_NAME).unwrap_or_default();
                cur_study_uid.clear();
                cur_study_desc.clear();
                cur_study_date.clear();
                cur_series_uid.clear();
                cur_series_number = None;
                cur_series_desc.clear();
                cur_modality.clear();
            }
            "STUDY" => {
                cur_study_uid = get_string(item, tags::STUDY_INSTANCE_UID)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "UNKNOWN_STUDY".to_string());
                cur_study_desc = get_string(item, tags::STUDY_DESCRIPTION).unwrap_or_default();
                cur_study_date = get_string(item, tags::STUDY_DATE).unwrap_or_default();
                cur_series_uid.clear();
                cur_series_number = None;
                cur_series_desc.clear();
                cur_modality.clear();
            }
            "SERIES" => {
                cur_series_uid = get_string(item, tags::SERIES_INSTANCE_UID)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "UNKNOWN_SERIES".to_string());
                cur_series_number = get_i32(item, tags::SERIES_NUMBER);
                cur_series_desc = get_string(item, tags::SERIES_DESCRIPTION)
                    .filter(|s| !is_placeholder_description(s))
                    .or_else(|| {
                        get_string(item, tags::PROTOCOL_NAME)
                            .filter(|s| !is_placeholder_description(s))
                    })
                    .unwrap_or_default();
                cur_modality = get_string(item, tags::MODALITY).unwrap_or_default();
            }
            "IMAGE" => {
                let parts = extract_referenced_file_id(item);
                if parts.is_empty() {
                    warnings.push("DICOMDIR IMAGE record missing ReferencedFileID".to_string());
                    continue;
                }

                let display_ref = parts.join("/");
                let resolved = resolver.resolve_file_relative(root, &parts).or_else(|| {
                    dicomdir_parent
                        .and_then(|parent| resolver.resolve_file_relative(parent, &parts))
                });

                let full_path = match resolved {
                    Some(path) => path,
                    None => {
                        warnings.push(format!(
                            "DICOMDIR referenced file not found: {display_ref}"
                        ));
                        continue;
                    }
                };

                let relative_path = full_path
                    .strip_prefix(root)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|_| parts.iter().collect::<PathBuf>());

                let instance_number = get_i32(item, tags::INSTANCE_NUMBER).unwrap_or(0);
                let slice_location = get_f32(item, tags::SLICE_LOCATION);

                let study_uid = if cur_study_uid.is_empty() {
                    "UNKNOWN_STUDY".to_string()
                } else {
                    cur_study_uid.clone()
                };
                let series_uid = if cur_series_uid.is_empty() {
                    "UNKNOWN_SERIES".to_string()
                } else {
                    cur_series_uid.clone()
                };

                records.push(IndexedSliceRecord {
                    study_uid,
                    study_description: cur_study_desc.clone(),
                    study_date: cur_study_date.clone(),
                    patient_name: cur_patient_name.clone(),
                    series_uid,
                    series_number: cur_series_number,
                    series_description: cur_series_desc.clone(),
                    modality: cur_modality.clone(),
                    slice: SliceRef {
                        instance_number,
                        slice_location,
                        relative_path,
                        full_path,
                    },
                });
            }
            _ => {
                // Skip non-image directory records (KEY OBJECT DOC, PRESENTATION, SR, etc.).
            }
        }
    }

    Ok((group_and_sort_records(records), warnings))
}

/// Extracts path components from `ReferencedFileID` (0004,1500), handling both
/// multi-valued `Strs` and single backslash- or slash-delimited strings.
fn extract_referenced_file_id(obj: &InMemDicomObject) -> Vec<String> {
    let elem = match obj.element(tags::REFERENCED_FILE_ID) {
        Ok(elem) => elem,
        Err(_) => return Vec::new(),
    };

    let mut raw_parts = Vec::new();
    match elem.value().primitive() {
        Some(PrimitiveValue::Strs(list)) => {
            for s in list {
                raw_parts.push(s.as_str());
            }
        }
        Some(PrimitiveValue::Str(s)) => {
            raw_parts.push(s.as_str());
        }
        _ => {
            if let Ok(s) = elem.to_str() {
                let mut parts = Vec::new();
                for seg in s.split(['\\', '/']) {
                    let trimmed = seg.trim();
                    if !trimmed.is_empty() && trimmed != "." && trimmed != ".." {
                        parts.push(trimmed.to_string());
                    }
                }
                return parts;
            }
            return Vec::new();
        }
    }

    let mut cleaned = Vec::new();
    for part in raw_parts {
        for seg in part.split(['\\', '/']) {
            let trimmed = seg.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if trimmed == ".." {
                // Reject parent traversal inside ReferencedFileID for safety.
                return Vec::new();
            }
            let p = Path::new(trimmed);
            if p.components()
                .any(|c| !matches!(c, Component::Normal(_)))
            {
                return Vec::new();
            }
            cleaned.push(trimmed.to_string());
        }
    }
    cleaned
}

/// Cached directory listing entry avoiding per-file `stat()` syscalls.
struct DirEntryMeta {
    path: PathBuf,
    is_file: bool,
}

struct CachedDir {
    /// Lowercased filename -> entry metadata (used for case-insensitive ISO-9660/Joliet matching).
    lower_entries: HashMap<String, DirEntryMeta>,
    /// Populated only if two entries in the same directory collide after lowercasing
    /// on a case-sensitive filesystem, preserving exact-case precedence.
    exact_entries: HashMap<String, DirEntryMeta>,
}

/// Caches lowercased directory listings (including `file_type`) and the most recently
/// resolved parent directory prefix so resolving thousands of `ReferencedFileID` entries
/// performs O(dirs) `readdir` calls and O(1) lookups per consecutive sibling slice.
struct CaseInsensitiveResolver {
    dir_cache: HashMap<PathBuf, CachedDir>,
    last_base: PathBuf,
    last_parent_parts: Vec<String>,
    last_parent_dir: Option<PathBuf>,
    lower_scratch: String,
}

impl CaseInsensitiveResolver {
    fn new() -> Self {
        Self {
            dir_cache: HashMap::new(),
            last_base: PathBuf::new(),
            last_parent_parts: Vec::new(),
            last_parent_dir: None,
            lower_scratch: String::with_capacity(64),
        }
    }

    fn load_dir(dir: &Path) -> CachedDir {
        let mut lower_entries: HashMap<String, DirEntryMeta> = HashMap::new();
        let mut exact_entries: HashMap<String, DirEntryMeta> = HashMap::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let is_file = match entry.file_type() {
                    Ok(ft) if ft.is_file() => true,
                    Ok(ft) if ft.is_dir() => false,
                    // Symlinks or unknown d_type: fall back to metadata check once.
                    _ => path.is_file(),
                };
                let name = entry.file_name().to_string_lossy().into_owned();
                let lower = name.to_ascii_lowercase();
                if lower_entries.contains_key(&lower) {
                    exact_entries.insert(
                        name,
                        DirEntryMeta {
                            path,
                            is_file,
                        },
                    );
                } else {
                    lower_entries.insert(
                        lower,
                        DirEntryMeta {
                            path,
                            is_file,
                        },
                    );
                }
            }
        }
        CachedDir {
            lower_entries,
            exact_entries,
        }
    }

    #[inline]
    fn lookup_in_dir<'a>(
        dir_entry: &'a CachedDir,
        part: &str,
        lower_scratch: &mut String,
    ) -> Option<&'a DirEntryMeta> {
        if !dir_entry.exact_entries.is_empty() {
            if let Some(exact) = dir_entry.exact_entries.get(part) {
                return Some(exact);
            }
        }
        lower_scratch.clear();
        lower_scratch.push_str(part);
        lower_scratch.make_ascii_lowercase();
        dir_entry.lower_entries.get(lower_scratch.as_str())
    }

    fn resolve_file_relative(&mut self, base: &Path, parts: &[String]) -> Option<PathBuf> {
        if parts.is_empty() {
            return None;
        }
        let last_idx = parts.len() - 1;
        let parent_parts = &parts[..last_idx];
        let leaf = parts[last_idx].as_str();

        // Fast path: reuse cached resolved parent directory for consecutive sibling slices
        // (e.g. DICOM/ST00001/SE00002/IM00001 .. IM00250) with zero prefix allocations.
        let parent_matches_cache = self.last_parent_dir.is_some()
            && self.last_base.as_path() == base
            && self.last_parent_parts.len() == parent_parts.len()
            && self
                .last_parent_parts
                .iter()
                .zip(parent_parts.iter())
                .all(|(a, b)| a == b);

        let parent_dir = if parent_matches_cache {
            self.last_parent_dir.as_ref().expect("checked is_some")
        } else {
            let mut current = base.to_path_buf();
            for part in parent_parts {
                if !self.dir_cache.contains_key(&current) {
                    let loaded = Self::load_dir(&current);
                    self.dir_cache.insert(current.clone(), loaded);
                }
                let dir_entry = self.dir_cache.get(&current)?;
                let matched = Self::lookup_in_dir(dir_entry, part.as_str(), &mut self.lower_scratch)?;
                current = matched.path.clone();
            }
            if !self.dir_cache.contains_key(&current) {
                let loaded = Self::load_dir(&current);
                self.dir_cache.insert(current.clone(), loaded);
            }
            self.last_base.clear();
            self.last_base.push(base);
            self.last_parent_parts.clear();
            self.last_parent_parts.extend(parent_parts.iter().cloned());
            self.last_parent_dir = Some(current);
            self.last_parent_dir.as_ref().expect("just inserted")
        };

        let dir_entry = self.dir_cache.get(parent_dir)?;
        let matched = Self::lookup_in_dir(dir_entry, leaf, &mut self.lower_scratch)?;
        if matched.is_file {
            Some(matched.path.clone())
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Fallback Path: header-only recursive scan
// ---------------------------------------------------------------------------

fn scan_headers_fallback(root: &Path, media_kind: MediaKind) -> (Vec<StudyGroup>, Vec<String>) {
    let mut candidates: Vec<PathBuf> = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            // Skip hidden directories except the root itself.
            if entry.depth() == 0 {
                return true;
            }
            let name = entry.file_name().to_string_lossy();
            !name.starts_with('.')
        })
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| is_candidate_dicom_file(p))
        .collect();

    // Sort lexicographically before opening any file so optical CD drives read sequentially.
    candidates.sort();
    debug!("Fallback scan discovered {} candidate file(s)", candidates.len());

    let results: Vec<(PathBuf, Result<Option<IndexedSliceRecord>>)> =
        if media_kind.prefer_sequential_io() {
            candidates
                .into_iter()
                .map(|path| {
                    let res = read_header_record(root, &path);
                    (path, res)
                })
                .collect()
        } else {
            candidates
                .into_par_iter()
                .map(|path| {
                    let res = read_header_record(root, &path);
                    (path, res)
                })
                .collect()
        };

    let mut records = Vec::new();
    let mut warnings = Vec::new();
    let mut suppressed_failures = 0usize;

    for (path, outcome) in results {
        match outcome {
            Ok(Some(rec)) => records.push(rec),
            Ok(None) => {}
            Err(err) => {
                if warnings.len() < MAX_FALLBACK_FILE_WARNINGS {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .display();
                    warnings.push(format!("Skipped unreadable file {rel}: {err}"));
                } else {
                    suppressed_failures += 1;
                }
            }
        }
    }

    if suppressed_failures > 0 {
        warnings.push(format!(
            "... and {suppressed_failures} additional unreadable/non-DICOM file(s) skipped."
        ));
    }

    (group_and_sort_records(records), warnings)
}

fn is_candidate_dicom_file(path: &Path) -> bool {
    let file_name = match path.file_name() {
        Some(name) => name.to_string_lossy().to_ascii_lowercase(),
        None => return false,
    };

    if file_name.starts_with('.') || SKIP_FILENAMES.contains(&file_name.as_str()) {
        return false;
    }

    if let Some(ext) = path.extension() {
        let ext_lower = ext.to_string_lossy().to_ascii_lowercase();
        if SKIP_EXTENSIONS.contains(&ext_lower.as_str()) {
            return false;
        }
    }

    true
}

fn read_header_record(root: &Path, path: &Path) -> Result<Option<IndexedSliceRecord>> {
    // Fast path: read only the initial 16 KB into a stack buffer and parse standard
    // Part-10 Explicit/Implicit VR Little Endian metadata tags without building a full BTreeMap.
    if let Some(rec) = try_read_header_record_fast(root, path) {
        return Ok(Some(rec));
    }

    // Fallback: full dicom-object header parser (handles Big Endian, Deflated, non-ASCII
    // charsets, undefined-length sequences, large private headers > 16 KB, and unnamed series
    // enrichment via MR TR/TE/TI/IOP inference). Strictly stops before PixelData.
    let obj = OpenFileOptions::new()
        .read_until(tags::PIXEL_DATA)
        .open_file(path)?;

    // Reject files that parsed without any core DICOM metadata tag.
    let has_dicom_identity = obj.element(tags::SERIES_INSTANCE_UID).is_ok()
        || obj.element(tags::STUDY_INSTANCE_UID).is_ok()
        || obj.element(tags::SOP_CLASS_UID).is_ok()
        || obj.element(tags::MODALITY).is_ok()
        || obj.element(tags::ROWS).is_ok()
        || obj.element(tags::INSTANCE_NUMBER).is_ok();

    if !has_dicom_identity {
        return Ok(None);
    }

    let study_uid = get_string(&obj, tags::STUDY_INSTANCE_UID)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "UNKNOWN_STUDY".to_string());
    let series_uid = get_string(&obj, tags::SERIES_INSTANCE_UID)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "UNKNOWN_SERIES".to_string());

    let relative_path = path
        .strip_prefix(root)
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| path.to_path_buf());

    Ok(Some(IndexedSliceRecord {
        study_uid,
        study_description: get_string(&obj, tags::STUDY_DESCRIPTION).unwrap_or_default(),
        study_date: get_string(&obj, tags::STUDY_DATE).unwrap_or_default(),
        patient_name: get_string(&obj, tags::PATIENT_NAME).unwrap_or_default(),
        series_uid,
        series_number: get_i32(&obj, tags::SERIES_NUMBER),
        series_description: extract_series_description(&obj, path.parent()),
        modality: get_string(&obj, tags::MODALITY).unwrap_or_default(),
        slice: SliceRef {
            instance_number: get_i32(&obj, tags::INSTANCE_NUMBER).unwrap_or(0),
            slice_location: extract_slice_location(&obj),
            relative_path,
            full_path: path.to_path_buf(),
        },
    }))
}

#[inline]
fn decode_ascii_trimmed(bytes: &[u8], utf8_ok: bool) -> Option<String> {
    if !utf8_ok && !bytes.is_ascii() {
        return None;
    }
    let s = std::str::from_utf8(bytes).ok()?;
    Some(s.trim().trim_end_matches('\0').trim().to_string())
}

#[inline]
fn parse_ds_f32_vec_ascii(bytes: &[u8]) -> Option<Vec<f32>> {
    let s = std::str::from_utf8(bytes).ok()?;
    let mut vals = Vec::with_capacity(6);
    for part in s.split(['\\', ',', ' ']) {
        let trimmed = part.trim().trim_end_matches('\0').trim();
        if trimmed.is_empty() {
            continue;
        }
        let v = trimmed.parse::<f32>().ok()?;
        if v.is_finite() {
            vals.push(v);
        }
    }
    Some(vals)
}

#[inline]
fn project_ipp_onto_iop(ipp: &[f32], iop: &[f32]) -> Option<f32> {
    if ipp.len() < 3 {
        return None;
    }
    if iop.len() >= 6 {
        let nx = iop[1] * iop[5] - iop[2] * iop[4];
        let ny = iop[2] * iop[3] - iop[0] * iop[5];
        let nz = iop[0] * iop[4] - iop[1] * iop[3];
        let norm_len = (nx * nx + ny * ny + nz * nz).sqrt();
        if norm_len.is_finite() && norm_len > 0.1 {
            let proj = (ipp[0] * nx + ipp[1] * ny + ipp[2] * nz) / norm_len;
            if proj.is_finite() {
                return Some(proj);
            }
        }
    }
    Some(ipp[2]).filter(|v| v.is_finite())
}

enum FastHeaderParse {
    Complete(IndexedSliceRecord),
    NeedMoreBytes,
    Fallback,
}

fn parse_header_record_from_slice(
    data: &[u8],
    eof: bool,
    root: &Path,
    path: &Path,
) -> FastHeaderParse {
    if data.len() < 132 || &data[128..132] != b"DICM" {
        return FastHeaderParse::Fallback;
    }

    let mut pos = 132usize;
    let mut ts_uid: Option<&str> = None;

    // Group 0002 (File Meta Information) is always Explicit VR Little Endian.
    while pos + 8 <= data.len() {
        let group = u16::from_le_bytes([data[pos], data[pos + 1]]);
        if group != 0x0002 {
            break;
        }
        let elem = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
        let vr = [data[pos + 4], data[pos + 5]];
        if !is_valid_explicit_vr(vr) {
            return FastHeaderParse::Fallback;
        }
        let (val_start, val_len) = if is_explicit_long_vr(vr) {
            if pos + 12 > data.len() {
                return if eof {
                    FastHeaderParse::Fallback
                } else {
                    FastHeaderParse::NeedMoreBytes
                };
            }
            let len =
                u32::from_le_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);
            if len == 0xFFFF_FFFF {
                return FastHeaderParse::Fallback;
            }
            (pos + 12, len as usize)
        } else {
            let len = u16::from_le_bytes([data[pos + 6], data[pos + 7]]) as usize;
            (pos + 8, len)
        };
        let Some(val_end) = val_start.checked_add(val_len) else {
            return FastHeaderParse::Fallback;
        };
        if val_end > data.len() {
            return if eof {
                FastHeaderParse::Fallback
            } else {
                FastHeaderParse::NeedMoreBytes
            };
        }
        if elem == 0x0010 {
            ts_uid = std::str::from_utf8(&data[val_start..val_end])
                .ok()
                .map(|s| s.trim().trim_end_matches('\0').trim());
        }
        pos = val_end;
    }

    let explicit_vr = match ts_uid {
        Some("1.2.840.10008.1.2.1") => true,
        Some("1.2.840.10008.1.2") => false,
        _ => return FastHeaderParse::Fallback,
    };

    let mut utf8_ok = true;
    let mut has_dicom_identity = false;
    let mut study_uid: Option<String> = None;
    let mut study_description = String::new();
    let mut study_date = String::new();
    let mut patient_name = String::new();
    let mut series_uid: Option<String> = None;
    let mut series_number: Option<i32> = None;
    let mut series_description: Option<String> = None;
    let mut modality = String::new();
    let mut instance_number: Option<i32> = None;
    let mut slice_location: Option<f32> = None;
    let mut ipp: Option<Vec<f32>> = None;
    let mut iop: Option<Vec<f32>> = None;
    let mut reached_past_header_tags = false;

    while pos + 8 <= data.len() {
        let group = u16::from_le_bytes([data[pos], data[pos + 1]]);
        let elem = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);

        if group > 0x0028 {
            reached_past_header_tags = true;
            break;
        }

        let (vr_opt, val_start, val_len_u32) = if explicit_vr {
            let vr = [data[pos + 4], data[pos + 5]];
            if !is_valid_explicit_vr(vr) {
                return FastHeaderParse::Fallback;
            }
            if is_explicit_long_vr(vr) {
                if pos + 12 > data.len() {
                    return if eof {
                        FastHeaderParse::Fallback
                    } else {
                        FastHeaderParse::NeedMoreBytes
                    };
                }
                let len = u32::from_le_bytes([
                    data[pos + 8],
                    data[pos + 9],
                    data[pos + 10],
                    data[pos + 11],
                ]);
                (Some(vr), pos + 12, len)
            } else {
                let len = u16::from_le_bytes([data[pos + 6], data[pos + 7]]) as u32;
                (Some(vr), pos + 8, len)
            }
        } else {
            let len =
                u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            (None, pos + 8, len)
        };

        if val_len_u32 == 0xFFFF_FFFF {
            if explicit_vr && vr_opt.as_ref() != Some(b"SQ") {
                return FastHeaderParse::Fallback;
            }
            match skip_undefined_length_sq(data, val_start, explicit_vr) {
                Some(next_pos) => {
                    pos = next_pos;
                    continue;
                }
                None => {
                    return if eof {
                        FastHeaderParse::Fallback
                    } else {
                        FastHeaderParse::NeedMoreBytes
                    };
                }
            }
        }

        let Some(val_end) = val_start.checked_add(val_len_u32 as usize) else {
            return FastHeaderParse::Fallback;
        };
        if val_end > data.len() {
            return if eof {
                FastHeaderParse::Fallback
            } else {
                FastHeaderParse::NeedMoreBytes
            };
        }
        let val = &data[val_start..val_end];

        match (group, elem) {
            (0x0008, 0x0005) => {
                let cs = std::str::from_utf8(val)
                    .ok()
                    .map(|s| s.trim().trim_end_matches('\0').trim())
                    .unwrap_or("");
                utf8_ok = cs.is_empty()
                    || cs.eq_ignore_ascii_case("ISO_IR 6")
                    || cs.eq_ignore_ascii_case("ISO_IR 192");
            }
            (0x0008, 0x0016) => has_dicom_identity = true,
            (0x0008, 0x0020) => {
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                study_date = s;
            }
            (0x0008, 0x0060) => {
                has_dicom_identity = true;
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                modality = s;
            }
            (0x0008, 0x1030) => {
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                study_description = s;
            }
            (0x0008, 0x103E) => {
                let Some(desc) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                if !is_placeholder_description(&desc) {
                    series_description = Some(desc);
                }
            }
            (0x0010, 0x0010) => {
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                patient_name = s;
            }
            (0x0020, 0x000D) => {
                has_dicom_identity = true;
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                if !s.is_empty() {
                    study_uid = Some(s);
                }
            }
            (0x0020, 0x000E) => {
                has_dicom_identity = true;
                let Some(s) = decode_ascii_trimmed(val, utf8_ok) else {
                    return FastHeaderParse::Fallback;
                };
                if !s.is_empty() {
                    series_uid = Some(s);
                }
            }
            (0x0020, 0x0011) => {
                if !matches!(vr_opt.as_ref(), Some(b"IS") | None) {
                    return FastHeaderParse::Fallback;
                }
                if let Some(s) = decode_ascii_trimmed(val, true) {
                    series_number = s.parse::<i32>().ok();
                }
            }
            (0x0020, 0x0013) => {
                has_dicom_identity = true;
                if !matches!(vr_opt.as_ref(), Some(b"IS") | None) {
                    return FastHeaderParse::Fallback;
                }
                if let Some(s) = decode_ascii_trimmed(val, true) {
                    instance_number = s.parse::<i32>().ok();
                }
            }
            (0x0020, 0x0032) => {
                if !matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    return FastHeaderParse::Fallback;
                }
                ipp = parse_ds_f32_vec_ascii(val);
            }
            (0x0020, 0x0037) => {
                if !matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    return FastHeaderParse::Fallback;
                }
                iop = parse_ds_f32_vec_ascii(val);
            }
            (0x0020, 0x1041) => {
                if !matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    return FastHeaderParse::Fallback;
                }
                if let Some(s) = decode_ascii_trimmed(val, true) {
                    slice_location = s.parse::<f32>().ok().filter(|v| v.is_finite());
                }
            }
            (0x0028, 0x0010) => has_dicom_identity = true,
            _ => {}
        }

        pos = val_end;
    }

    if !reached_past_header_tags {
        return if eof {
            FastHeaderParse::Fallback
        } else {
            FastHeaderParse::NeedMoreBytes
        };
    }
    if !has_dicom_identity {
        return FastHeaderParse::Fallback;
    }
    let Some(series_description) = series_description else {
        return FastHeaderParse::Fallback;
    };

    let resolved_slice_location = slice_location.or_else(|| {
        let ipp_vals = ipp.as_deref()?;
        let iop_vals = iop.as_deref().unwrap_or(&[]);
        project_ipp_onto_iop(ipp_vals, iop_vals)
    });
    if resolved_slice_location.is_none() {
        return FastHeaderParse::Fallback;
    }

    let relative_path = path
        .strip_prefix(root)
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| path.to_path_buf());

    FastHeaderParse::Complete(IndexedSliceRecord {
        study_uid: study_uid.unwrap_or_else(|| "UNKNOWN_STUDY".to_string()),
        study_description,
        study_date,
        patient_name,
        series_uid: series_uid.unwrap_or_else(|| "UNKNOWN_SERIES".to_string()),
        series_number,
        series_description,
        modality,
        slice: SliceRef {
            instance_number: instance_number.unwrap_or(0),
            slice_location: resolved_slice_location,
            relative_path,
            full_path: path.to_path_buf(),
        },
    })
}

/// Zero-allocation-per-tag Part-10 header scanner for fallback directory indexing.
///
/// Reads a single 4 KB OS page first (sufficient for typical DICOM headers) and only
/// extends up to 32 KB if large private headers push group `0x0028` further down.
/// Returns `None` on any non-standard file so the caller transparently uses `OpenFileOptions`.
fn try_read_header_record_fast(root: &Path, path: &Path) -> Option<IndexedSliceRecord> {
    const INITIAL_HEADER_READ: usize = 4_096;
    const MAX_HEADER_READ: usize = 32_768;

    let mut file = File::open(path).ok()?;
    let mut small = [0u8; INITIAL_HEADER_READ];
    let mut total = 0usize;
    let mut eof = false;
    while total < INITIAL_HEADER_READ {
        match file.read(&mut small[total..]) {
            Ok(0) => {
                eof = true;
                break;
            }
            Ok(n) => total += n,
            Err(_) => return None,
        }
    }

    match parse_header_record_from_slice(&small[..total], eof, root, path) {
        FastHeaderParse::Complete(rec) => Some(rec),
        FastHeaderParse::Fallback => None,
        FastHeaderParse::NeedMoreBytes => {
            let mut large = [0u8; MAX_HEADER_READ];
            large[..total].copy_from_slice(&small[..total]);
            while total < MAX_HEADER_READ {
                match file.read(&mut large[total..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => total += n,
                    Err(_) => return None,
                }
            }
            match parse_header_record_from_slice(&large[..total], eof, root, path) {
                FastHeaderParse::Complete(rec) => Some(rec),
                _ => None,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Series Description Enrichment & Slice Location Extraction
// ---------------------------------------------------------------------------

fn is_placeholder_description(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.is_empty()
        || matches!(
            lower.as_str(),
            "unknown" | "none" | "unnamed" | "n/a" | "na" | "null" | "-"
        )
}

fn format_thickness_mm(val: f32) -> String {
    if (val - val.round()).abs() < 0.05 {
        format!("{:.0}mm", val.round())
    } else if (val * 10.0 - (val * 10.0).round()).abs() < 0.05 {
        format!("{val:.1}mm")
    } else {
        format!("{val:.2}mm")
    }
}

fn classify_orientation_plane(iop: &[f32]) -> Option<&'static str> {
    if iop.len() < 6 {
        return None;
    }
    let rx = iop[0];
    let ry = iop[1];
    let rz = iop[2];
    let cx = iop[3];
    let cy = iop[4];
    let cz = iop[5];
    let nx = ry * cz - rz * cy;
    let ny = rz * cx - rx * cz;
    let nz = rx * cy - ry * cx;
    let ax = nx.abs();
    let ay = ny.abs();
    let az = nz.abs();
    let max_n = ax.max(ay).max(az);
    if !max_n.is_finite() || max_n < 0.1 {
        return None;
    }
    if az >= ax && az >= ay {
        Some("Assiale")
    } else if ay >= ax && ay >= az {
        Some("Coronale")
    } else {
        Some("Sagittale")
    }
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

fn infer_mr_sequence_label(obj: &InMemDicomObject) -> Option<String> {
    let tr = get_f32(obj, tags::REPETITION_TIME).unwrap_or(0.0);
    let te = get_f32(obj, tags::ECHO_TIME).unwrap_or(0.0);
    let ti = get_f32(obj, tags::INVERSION_TIME).unwrap_or(0.0);
    let scan_seq = get_string(obj, tags::SCANNING_SEQUENCE).unwrap_or_default();
    let seq_var = get_string(obj, tags::SEQUENCE_VARIANT).unwrap_or_default();

    let seq_upper = scan_seq.to_ascii_uppercase();
    if ti > 1200.0 {
        return Some("FLAIR".to_string());
    }
    if seq_upper.contains("IR") && ti > 50.0 && ti <= 400.0 {
        return Some("STIR".to_string());
    }
    if tr > 0.0 && te > 0.0 {
        if tr < 900.0 && te < 35.0 {
            return Some("T1".to_string());
        }
        if tr > 1800.0 && te > 55.0 {
            return Some("T2".to_string());
        }
        if tr > 1500.0 && te <= 35.0 {
            return Some("PD".to_string());
        }
    }

    let mut raw = Vec::new();
    for token in scan_seq.split(['\\', ',', ' ']) {
        let t = token.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("NONE") {
            raw.push(t.to_string());
        }
    }
    for token in seq_var.split(['\\', ',', ' ']) {
        let t = token.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("NONE") && !raw.iter().any(|r| r == t) {
            raw.push(t.to_string());
        }
    }
    if !raw.is_empty() {
        return Some(raw.join(" "));
    }
    None
}

fn is_generic_dir_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.chars().all(|c| c.is_ascii_digit() || c == '_' || c == '-') {
        return true;
    }
    if matches!(
        lower.as_str(),
        "dicom" | "images" | "image" | "img" | "documents" | "desktop" | "downloads" | "data"
            | "slices" | "series" | "study" | "export" | "cd" | "dvd"
    ) {
        return true;
    }
    // Skip short DICOMDIR-style generic folder names like ST01, SE001, S1, PT01
    for prefix in ["st", "se", "pt", "s"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

/// Extracts a human-readable series description from a DICOM header without reading pixel data.
pub(crate) fn extract_series_description(
    obj: &InMemDicomObject,
    fallback_dir: Option<&Path>,
) -> String {
    if let Some(desc) = get_string(obj, tags::SERIES_DESCRIPTION) {
        if !is_placeholder_description(&desc) {
            return desc;
        }
    }

    let mut parts: Vec<String> = Vec::new();
    let push_unique = |parts: &mut Vec<String>, text: String| {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let joined_so_far = parts.join(" ");
        if !contains_ci(&joined_so_far, trimmed) {
            parts.push(trimmed.to_string());
        }
    };

    // Primary name candidate
    if let Some(proto) = get_string(obj, tags::PROTOCOL_NAME).filter(|s| !is_placeholder_description(s)) {
        push_unique(&mut parts, proto);
    } else if let Some(seq) = get_string(obj, tags::SEQUENCE_NAME).filter(|s| !is_placeholder_description(s)) {
        push_unique(&mut parts, seq);
    } else if let Some(inferred) = infer_mr_sequence_label(obj) {
        push_unique(&mut parts, inferred);
    }

    // Secondary context: clinical keywords in ImageType
    if let Some(img_type) = get_string(obj, tags::IMAGE_TYPE) {
        const KEYWORDS: &[&str] = &[
            "LOCALIZER",
            "SCOUT",
            "MPR",
            "MIP",
            "ADC",
            "TRACEW",
            "DWI",
            "FLAIR",
            "T1",
            "T2",
        ];
        for token in img_type.split(['\\', ',', '/', ' ']) {
            let t = token.trim().to_ascii_uppercase();
            if KEYWORDS.contains(&t.as_str()) {
                push_unique(&mut parts, t);
            }
        }
    }

    // BodyPartExamined
    if let Some(body) = get_string(obj, tags::BODY_PART_EXAMINED).filter(|s| !is_placeholder_description(s)) {
        push_unique(&mut parts, body);
    }

    // Anatomical orientation plane from ImageOrientationPatient
    let iop = get_f32_vec(obj, tags::IMAGE_ORIENTATION_PATIENT);
    if let Some(plane) = classify_orientation_plane(&iop) {
        let joined_lower = parts.join(" ").to_ascii_lowercase();
        let already_oriented = joined_lower.contains("ax")
            || joined_lower.contains("tra")
            || joined_lower.contains("assial")
            || joined_lower.contains("cor")
            || joined_lower.contains("sag");
        if !already_oriented {
            push_unique(&mut parts, plane.to_string());
        }
    }

    // Slice thickness (compact, e.g. 3mm or 1.25mm)
    if let Some(thick) = get_f32(obj, tags::SLICE_THICKNESS) {
        if (0.1..=50.0).contains(&thick) && !contains_ci(&parts.join(" "), "mm") {
            push_unique(&mut parts, format_thickness_mm(thick));
        }
    }

    if !parts.is_empty() {
        return parts.join(" ");
    }

    if let Some(dir) = fallback_dir {
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            let cleaned = name.trim().replace('_', " ");
            if !is_generic_dir_name(&cleaned) {
                return cleaned;
            }
        }
    }

    String::new()
}

/// Extracts physical slice position along the slice normal, preferring `SliceLocation`
/// and falling back to projecting `ImagePositionPatient` onto the `ImageOrientationPatient` normal.
pub(crate) fn extract_slice_location(obj: &InMemDicomObject) -> Option<f32> {
    if let Some(loc) = get_f32(obj, tags::SLICE_LOCATION) {
        return Some(loc);
    }
    let ipp = get_f32_vec(obj, tags::IMAGE_POSITION_PATIENT);
    if ipp.len() < 3 {
        return None;
    }
    let iop = get_f32_vec(obj, tags::IMAGE_ORIENTATION_PATIENT);
    if iop.len() >= 6 {
        let nx = iop[1] * iop[5] - iop[2] * iop[4];
        let ny = iop[2] * iop[3] - iop[0] * iop[5];
        let nz = iop[0] * iop[4] - iop[1] * iop[3];
        let norm_len = (nx * nx + ny * ny + nz * nz).sqrt();
        if norm_len.is_finite() && norm_len > 0.1 {
            let proj = (ipp[0] * nx + ipp[1] * ny + ipp[2] * nz) / norm_len;
            if proj.is_finite() {
                return Some(proj);
            }
        }
    }
    Some(ipp[2]).filter(|v| v.is_finite())
}

/// For DICOMDIR entries where `SeriesDescription` was left empty, reads ONLY the header
/// (stopping before `PixelData`) of one middle slice per unnamed series to recover the real name.
fn enrich_unnamed_series_from_headers(studies: &mut [StudyGroup], media_kind: MediaKind) {
    let targets: Vec<(usize, usize, PathBuf)> = studies
        .iter()
        .enumerate()
        .flat_map(|(st_idx, study)| {
            study
                .series
                .iter()
                .enumerate()
                .filter_map(move |(se_idx, series)| {
                    if is_placeholder_description(&series.description) && !series.slices.is_empty() {
                        let mid = series.slices.len() / 2;
                        Some((st_idx, se_idx, series.slices[mid].full_path.clone()))
                    } else {
                        None
                    }
                })
        })
        .collect();

    if targets.is_empty() {
        return;
    }

    let read_one = |(st_idx, se_idx, path): (usize, usize, PathBuf)| -> Option<(usize, usize, String, Option<f32>)> {
        let obj = OpenFileOptions::new()
            .read_until(tags::PIXEL_DATA)
            .open_file(&path)
            .ok()?;
        let desc = extract_series_description(&obj, path.parent());
        let loc = extract_slice_location(&obj);
        if desc.is_empty() && loc.is_none() {
            None
        } else {
            Some((st_idx, se_idx, desc, loc))
        }
    };

    let updates: Vec<_> = if media_kind.prefer_sequential_io() {
        targets.into_iter().filter_map(read_one).collect()
    } else {
        targets.into_par_iter().filter_map(read_one).collect()
    };

    for (st_idx, se_idx, desc, _loc) in updates {
        if !desc.is_empty() {
            studies[st_idx].series[se_idx].description = desc;
        }
    }
}

// ---------------------------------------------------------------------------
// Tag extraction helpers
// ---------------------------------------------------------------------------

fn get_string(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<String> {
    let elem = obj.element(tag).ok()?;
    let s = elem.to_str().ok()?;
    let trimmed = s.trim().trim_end_matches('\0').trim();
    Some(trimmed.to_string())
}

fn get_i32(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<i32> {
    let elem = obj.element(tag).ok()?;
    if let Ok(v) = elem.to_int::<i32>() {
        return Some(v);
    }
    elem.to_str()
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
}

fn get_f32(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<f32> {
    let elem = obj.element(tag).ok()?;
    if let Ok(v) = elem.to_float32() {
        if v.is_finite() {
            return Some(v);
        }
    }
    elem.to_str()
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn get_f32_vec(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Vec<f32> {
    let Ok(elem) = obj.element(tag) else {
        return Vec::new();
    };
    if let Ok(vals) = elem.to_multi_float32() {
        return vals.into_iter().filter(|v| v.is_finite()).collect();
    }
    elem.to_str()
        .ok()
        .map(|s| {
            s.split(['\\', ',', ' '])
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dicom_core::header::VR;
    use dicom_core::value::DataSetSequence;
    use dicom_core::DataElement;
    use dicom_object::FileMetaTableBuilder;

    const EXPLICIT_VR_LE: &str = "1.2.840.10008.1.2.1";
    const CT_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.2";
    const MEDIA_STORAGE_DIR_SOP: &str = "1.2.840.10008.1.3.10";

    fn write_synthetic_ct_slice(
        path: &Path,
        patient_name: &str,
        study_uid: &str,
        study_desc: &str,
        study_date: &str,
        series_uid: &str,
        series_num: i32,
        series_desc: &str,
        instance_num: i32,
        slice_location: f32,
        sop_uid: &str,
    ) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }

        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(
            tags::SOP_CLASS_UID,
            VR::UI,
            PrimitiveValue::from(CT_IMAGE_STORAGE),
        ));
        obj.put(DataElement::new(
            tags::SOP_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(sop_uid),
        ));
        obj.put(DataElement::new(
            tags::PATIENT_NAME,
            VR::PN,
            PrimitiveValue::from(patient_name),
        ));
        obj.put(DataElement::new(
            tags::STUDY_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(study_uid),
        ));
        obj.put(DataElement::new(
            tags::STUDY_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from(study_desc),
        ));
        obj.put(DataElement::new(
            tags::STUDY_DATE,
            VR::DA,
            PrimitiveValue::from(study_date),
        ));
        obj.put(DataElement::new(
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(series_uid),
        ));
        obj.put(DataElement::new(
            tags::SERIES_NUMBER,
            VR::IS,
            PrimitiveValue::from(series_num.to_string()),
        ));
        obj.put(DataElement::new(
            tags::SERIES_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from(series_desc),
        ));
        obj.put(DataElement::new(
            tags::MODALITY,
            VR::CS,
            PrimitiveValue::from("CT"),
        ));
        obj.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from(instance_num.to_string()),
        ));
        obj.put(DataElement::new(
            tags::SLICE_LOCATION,
            VR::DS,
            PrimitiveValue::from(format!("{slice_location:.2}")),
        ));
        obj.put(DataElement::new(
            tags::ROWS,
            VR::US,
            PrimitiveValue::from(2u16),
        ));
        obj.put(DataElement::new(
            tags::COLUMNS,
            VR::US,
            PrimitiveValue::from(2u16),
        ));
        // Include dummy pixel data to prove fallback stops before PIXEL_DATA.
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16([0u16, 1, 2, 3].into_iter().collect()),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(EXPLICIT_VR_LE)
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid(sop_uid);
        obj.with_meta(meta).unwrap().write_to_file(path).unwrap();
    }

    fn dir_record(record_type: &str) -> InMemDicomObject {
        let mut rec = InMemDicomObject::new_empty();
        rec.put(DataElement::new(
            tags::RECORD_IN_USE_FLAG,
            VR::US,
            PrimitiveValue::from(0xFFFFu16),
        ));
        rec.put(DataElement::new(
            tags::DIRECTORY_RECORD_TYPE,
            VR::CS,
            PrimitiveValue::from(record_type),
        ));
        rec
    }

    fn write_synthetic_dicomdir(path: &Path, items: Vec<InMemDicomObject>) {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(
            tags::DIRECTORY_RECORD_SEQUENCE,
            VR::SQ,
            DataSetSequence::from(items),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(EXPLICIT_VR_LE)
            .media_storage_sop_class_uid(MEDIA_STORAGE_DIR_SOP)
            .media_storage_sop_instance_uid("1.2.826.0.1.3680043.10.1");
        obj.with_meta(meta).unwrap().write_to_file(path).unwrap();
    }

    #[test]
    fn dicomdir_fast_path_resolves_case_insensitively_and_warns_missing() {
        let tmp = tempfile::tempdir().unwrap();
        // Write files with lowercase names while DICOMDIR references UPPERCASE ISO-9660 names.
        let im2 = tmp.path().join("dicom").join("st01").join("im0002");
        let im1 = tmp.path().join("dicom").join("st01").join("im0001");
        write_synthetic_ct_slice(
            &im2,
            "DOE^JANE",
            "1.2.3",
            "CT CHEST",
            "20260115",
            "1.2.3.1",
            2,
            "AXIAL",
            2,
            -10.0,
            "1.2.3.1.2",
        );
        write_synthetic_ct_slice(
            &im1,
            "DOE^JANE",
            "1.2.3",
            "CT CHEST",
            "20260115",
            "1.2.3.1",
            2,
            "AXIAL",
            1,
            -5.0,
            "1.2.3.1.1",
        );

        let mut patient = dir_record("PATIENT");
        patient.put(DataElement::new(
            tags::PATIENT_NAME,
            VR::PN,
            PrimitiveValue::from("DOE^JANE"),
        ));

        let mut study = dir_record("STUDY");
        study.put(DataElement::new(
            tags::STUDY_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from("1.2.3"),
        ));
        study.put(DataElement::new(
            tags::STUDY_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from("CT CHEST"),
        ));
        study.put(DataElement::new(
            tags::STUDY_DATE,
            VR::DA,
            PrimitiveValue::from("20260115"),
        ));

        let mut series = dir_record("SERIES");
        series.put(DataElement::new(
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from("1.2.3.1"),
        ));
        series.put(DataElement::new(
            tags::SERIES_NUMBER,
            VR::IS,
            PrimitiveValue::from("2"),
        ));
        series.put(DataElement::new(
            tags::SERIES_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from("AXIAL"),
        ));
        series.put(DataElement::new(
            tags::MODALITY,
            VR::CS,
            PrimitiveValue::from("CT"),
        ));

        let mut img_multi = dir_record("IMAGE");
        img_multi.put(DataElement::new(
            tags::REFERENCED_FILE_ID,
            VR::CS,
            PrimitiveValue::Strs(["DICOM", "ST01", "IM0002"].into_iter().map(String::from).collect()),
        ));
        img_multi.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from("2"),
        ));

        let mut img_backslash = dir_record("IMAGE");
        img_backslash.put(DataElement::new(
            tags::REFERENCED_FILE_ID,
            VR::CS,
            PrimitiveValue::from("DICOM\\ST01\\IM0001"),
        ));
        img_backslash.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from("1"),
        ));

        let mut img_missing = dir_record("IMAGE");
        img_missing.put(DataElement::new(
            tags::REFERENCED_FILE_ID,
            VR::CS,
            PrimitiveValue::from("DICOM\\ST01\\MISSING"),
        ));
        img_missing.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from("3"),
        ));

        write_synthetic_dicomdir(
            &tmp.path().join("DICOMDIR"),
            vec![patient, study, series, img_multi, img_backslash, img_missing],
        );

        let result = index_directory(tmp.path(), MediaKind::OpticalCdDvd).unwrap();
        assert!(result.used_dicomdir);
        assert!(
            result.elapsed_ms < 50,
            "DICOMDIR fast path took {} ms (expected < 50 ms)",
            result.elapsed_ms
        );
        assert_eq!(result.studies.len(), 1);
        assert_eq!(result.total_slices(), 2);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("MISSING"));

        let series_out = result.find_series("1.2.3.1").unwrap();
        assert_eq!(series_out.slices[0].instance_number, 1);
        assert_eq!(series_out.slices[1].instance_number, 2);
    }

    #[test]
    fn fallback_scan_handles_extensionless_nested_files_and_sorts() {
        let tmp = tempfile::tempdir().unwrap();

        // Noise files that must be ignored.
        std::fs::write(tmp.path().join("README.txt"), b"hospital cd").unwrap();
        std::fs::write(tmp.path().join(".DS_Store"), b"mac junk").unwrap();
        std::fs::write(tmp.path().join("viewer.exe"), b"MZ").unwrap();

        // Series 2 (out of order) & Series 1 across nested folders without extensions.
        write_synthetic_ct_slice(
            &tmp.path().join("IMAGES/S2/IM_B"),
            "SMITH^JOHN",
            "1.2.9",
            "CT HEAD",
            "20260201",
            "1.2.9.2",
            2,
            "BONE",
            2,
            -2.5,
            "1.2.9.2.2",
        );
        write_synthetic_ct_slice(
            &tmp.path().join("IMAGES/S2/IM_A"),
            "SMITH^JOHN",
            "1.2.9",
            "CT HEAD",
            "20260201",
            "1.2.9.2",
            2,
            "BONE",
            1,
            -5.0,
            "1.2.9.2.1",
        );
        write_synthetic_ct_slice(
            &tmp.path().join("IMAGES/S1/SCOUT01"),
            "SMITH^JOHN",
            "1.2.9",
            "CT HEAD",
            "20260201",
            "1.2.9.1",
            1,
            "SCOUT",
            1,
            0.0,
            "1.2.9.1.1",
        );

        let result = index_directory(tmp.path(), MediaKind::LocalDirectory).unwrap();
        assert!(!result.used_dicomdir);
        assert_eq!(result.studies.len(), 1);
        assert_eq!(result.studies[0].series.len(), 2);
        assert_eq!(result.total_slices(), 3);

        // Series 1 before Series 2.
        assert_eq!(result.studies[0].series[0].series_uid, "1.2.9.1");
        assert_eq!(result.studies[0].series[1].series_uid, "1.2.9.2");

        // Slices inside Series 2 ordered by instance_number.
        let s2 = result.find_series("1.2.9.2").unwrap();
        assert_eq!(s2.slices[0].instance_number, 1);
        assert_eq!(s2.slices[1].instance_number, 2);
        assert_eq!(s2.slices[0].slice_location, Some(-5.0));
        assert_eq!(s2.slices[1].slice_location, Some(-2.5));
    }

    #[test]
    fn corrupt_dicomdir_falls_back_to_header_scan() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("DICOMDIR"), b"corrupt non-dicom bytes").unwrap();
        write_synthetic_ct_slice(
            &tmp.path().join("DICOM/SLICE1"),
            "TEST^USER",
            "1.2.4",
            "CT ABDOMEN",
            "20260301",
            "1.2.4.1",
            1,
            "AXIAL",
            1,
            1.0,
            "1.2.4.1.1",
        );

        let result = index_directory(tmp.path(), MediaKind::OpticalCdDvd).unwrap();
        assert!(!result.used_dicomdir);
        assert_eq!(result.total_slices(), 1);
        assert!(!result.warnings.is_empty());
    }

    #[test]
    fn empty_directory_returns_ok_with_warning() {
        let tmp = tempfile::tempdir().unwrap();
        let result = index_directory(tmp.path(), MediaKind::LocalDirectory).unwrap();
        assert!(!result.used_dicomdir);
        assert!(result.studies.is_empty());
        assert_eq!(result.total_slices(), 0);
        assert!(!result.warnings.is_empty());
    }

    #[test]
    fn fallback_description_uses_protocol_orientation_and_thickness() {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(
            tags::SERIES_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from("   "),
        ));
        obj.put(DataElement::new(
            tags::PROTOCOL_NAME,
            VR::LO,
            PrimitiveValue::from("KNEE_T1"),
        ));
        obj.put(DataElement::new(
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            PrimitiveValue::from("1\\0\\0\\0\\0\\-1"),
        ));
        obj.put(DataElement::new(
            tags::SLICE_THICKNESS,
            VR::DS,
            PrimitiveValue::from("3.5"),
        ));

        let desc = extract_series_description(&obj, None);
        assert!(desc.contains("KNEE_T1"), "got {desc}");
        assert!(desc.contains("Coronale"), "got {desc}");
        assert!(desc.contains("3.5mm"), "got {desc}");
    }

    #[test]
    fn fallback_description_infers_mr_t2_and_sagittal_plane() {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(
            tags::SCANNING_SEQUENCE,
            VR::CS,
            PrimitiveValue::from("SE"),
        ));
        obj.put(DataElement::new(
            tags::REPETITION_TIME,
            VR::DS,
            PrimitiveValue::from("3200"),
        ));
        obj.put(DataElement::new(
            tags::ECHO_TIME,
            VR::DS,
            PrimitiveValue::from("95"),
        ));
        obj.put(DataElement::new(
            tags::BODY_PART_EXAMINED,
            VR::CS,
            PrimitiveValue::from("BRAIN"),
        ));
        obj.put(DataElement::new(
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            PrimitiveValue::from("0\\1\\0\\0\\0\\-1"),
        ));
        obj.put(DataElement::new(
            tags::SLICE_THICKNESS,
            VR::DS,
            PrimitiveValue::from("3.0"),
        ));

        let desc = extract_series_description(&obj, None);
        assert_eq!(desc, "T2 BRAIN Sagittale 3mm");
    }

    #[test]
    fn dicomdir_enriches_empty_series_description_from_middle_slice_header() {
        let tmp = tempfile::tempdir().unwrap();
        let im_path = tmp.path().join("DICOM/IM0001");
        std::fs::create_dir_all(im_path.parent().unwrap()).unwrap();

        let mut img_obj = InMemDicomObject::new_empty();
        img_obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from(CT_IMAGE_STORAGE)));
        img_obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.8.1.1")));
        img_obj.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.8")));
        img_obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.8.1")));
        img_obj.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from("4")));
        img_obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("MR")));
        img_obj.put(DataElement::new(tags::PROTOCOL_NAME, VR::LO, PrimitiveValue::from("FLAIR_ENCEFALO")));
        img_obj.put(DataElement::new(tags::IMAGE_ORIENTATION_PATIENT, VR::DS, PrimitiveValue::from("1\\0\\0\\0\\1\\0")));
        img_obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        img_obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        img_obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U16([0u16, 1, 2, 3].into_iter().collect())));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(EXPLICIT_VR_LE)
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.8.1.1");
        img_obj.with_meta(meta).unwrap().write_to_file(&im_path).unwrap();

        let mut study = dir_record("STUDY");
        study.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.8")));
        let mut series = dir_record("SERIES");
        series.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.8.1")));
        series.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from("4")));
        series.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("MR")));
        // Intentionally leave SeriesDescription blank!
        let mut image = dir_record("IMAGE");
        image.put(DataElement::new(tags::REFERENCED_FILE_ID, VR::CS, PrimitiveValue::from("DICOM\\IM0001")));
        image.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from("1")));

        write_synthetic_dicomdir(&tmp.path().join("DICOMDIR"), vec![study, series, image]);

        let result = index_directory(tmp.path(), MediaKind::LocalDirectory).unwrap();
        let s = result.find_series("1.2.8.1").unwrap();
        assert!(s.description.contains("FLAIR_ENCEFALO"), "got '{}'", s.description);
        assert!(s.description.contains("Assiale"), "got '{}'", s.description);
    }

    #[test]
    fn fast_header_scanner_handles_undefined_length_sq_and_ipp_iop_without_slice_location() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("MR0001");

        let mut ref_item = InMemDicomObject::new_empty();
        ref_item.put(DataElement::new(
            tags::REFERENCED_SOP_CLASS_UID,
            VR::UI,
            PrimitiveValue::from(CT_IMAGE_STORAGE),
        ));
        ref_item.put(DataElement::new(
            tags::REFERENCED_SOP_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from("1.2.99.0"),
        ));

        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from(CT_IMAGE_STORAGE)));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.99.1")));
        obj.put(DataElement::new(tags::STUDY_DATE, VR::DA, PrimitiveValue::from("20261226")));
        obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("MR")));
        obj.put(DataElement::new(tags::STUDY_DESCRIPTION, VR::LO, PrimitiveValue::from("MR BRAIN")));
        obj.put(DataElement::new(tags::SERIES_DESCRIPTION, VR::LO, PrimitiveValue::from("T2 FLAIR AX")));
        obj.put(DataElement::new(
            tags::REFERENCED_IMAGE_SEQUENCE,
            VR::SQ,
            DataSetSequence::from(vec![ref_item]),
        ));
        obj.put(DataElement::new(tags::PATIENT_NAME, VR::PN, PrimitiveValue::from("BIANCHI^ANNA")));
        obj.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.99")));
        obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.99.1")));
        obj.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from("3")));
        obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from("12")));
        // Omit SliceLocation (0020,1041) intentionally; provide IPP + IOP like real hospital MRIs!
        obj.put(DataElement::new(tags::IMAGE_POSITION_PATIENT, VR::DS, PrimitiveValue::from("10.0\\-20.0\\42.5")));
        obj.put(DataElement::new(tags::IMAGE_ORIENTATION_PATIENT, VR::DS, PrimitiveValue::from("1\\0\\0\\0\\1\\0")));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16([0u16, 1, 2, 3].into_iter().collect()),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(EXPLICIT_VR_LE)
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.99.1");
        obj.with_meta(meta).unwrap().write_to_file(&path).unwrap();

        let rec = try_read_header_record_fast(tmp.path(), &path)
            .expect("fast header scanner should handle undefined-length SQ and IPP+IOP without SliceLocation");
        assert_eq!(rec.series_description, "T2 FLAIR AX");
        assert_eq!(rec.slice.instance_number, 12);
        assert_eq!(rec.slice.slice_location, Some(42.5));
    }

    #[test]
    fn fast_header_scanner_grows_beyond_4kb_for_large_private_header_and_rejects_corrupt_vr() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("BIG_PRIV");

        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from(CT_IMAGE_STORAGE)));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.77.1")));
        obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("MR")));
        obj.put(DataElement::new(tags::SERIES_DESCRIPTION, VR::LO, PrimitiveValue::from("SIEMENS CSA")));
        // 10 KB private tag (group 0x0019) pushing group 0x0020/0x0028 past the initial 4 KB read!
        obj.put(DataElement::new(
            dicom_core::Tag(0x0019, 0x1010),
            VR::OB,
            PrimitiveValue::from(vec![0x55u8; 10_240]),
        ));
        obj.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.77")));
        obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.77.1")));
        obj.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from("7")));
        obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from("9")));
        obj.put(DataElement::new(tags::SLICE_LOCATION, VR::DS, PrimitiveValue::from("-15.25")));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16([0u16, 1, 2, 3].into_iter().collect()),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(EXPLICIT_VR_LE)
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.77.1");
        obj.with_meta(meta).unwrap().write_to_file(&path).unwrap();

        let rec = try_read_header_record_fast(tmp.path(), &path)
            .expect("fast header scanner should dynamically read > 4 KB private headers");
        assert_eq!(rec.series_description, "SIEMENS CSA");
        assert_eq!(rec.series_number, Some(7));
        assert_eq!(rec.slice.instance_number, 9);
        assert_eq!(rec.slice.slice_location, Some(-15.25));

        // Corrupt Explicit VR on Modality tag to [0x00, 0x00] -> must return None (fallback cleanly)
        let mut raw = std::fs::read(&path).unwrap();
        let mod_pos = raw
            .windows(6)
            .position(|w| w == [0x08, 0x00, 0x60, 0x00, b'C', b'S'])
            .expect("find Modality tag");
        raw[mod_pos + 4] = 0x00;
        raw[mod_pos + 5] = 0x00;
        let bad_path = tmp.path().join("BAD_VR");
        std::fs::write(&bad_path, raw).unwrap();
        assert!(try_read_header_record_fast(tmp.path(), &bad_path).is_none());
    }
}
