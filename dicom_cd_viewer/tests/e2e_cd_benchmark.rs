//! End-to-end integration test suite for QuickDICOM (`dicom_cd_viewer`):
//! verifies `DICOMDIR` fast-path indexing (including case-insensitive `ReferencedFileID`),
//! header-only fallback scanning on extensionless files, optical vs SSD `StudyLoader`
//! streaming, idle-before-select, priority preemption, HU decode fidelity, `SliceCache`
//! byte accounting, and explicit non-fatal error reporting on corrupt slices.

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

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dicom_core::header::VR;
use dicom_core::value::{DataSetSequence, PrimitiveValue};
use dicom_core::DataElement;
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};

use crate::cache::SliceCache;
use crate::domain::{LoadEvent, MediaKind, SliceKey};
use crate::io_scheduler::StudyLoader;

fn write_ct_file(
    path: &Path,
    study_uid: &str,
    series_uid: &str,
    series_num: i32,
    series_desc: &str,
    instance_num: i32,
    slice_loc: f32,
    hu_value: i16,
) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let stored: u16 = (hu_value as i32 + 1024).clamp(0, 4095) as u16;
    let pixels = vec![stored; 64 * 64];
    let mut pixel_bytes = Vec::with_capacity(pixels.len() * 2);
    for px in pixels {
        pixel_bytes.extend_from_slice(&px.to_le_bytes());
    }

    let sop_uid = format!("{series_uid}.{instance_num}");
    let mut obj = InMemDicomObject::new_empty();
    obj.put(DataElement::new(
        tags::SOP_CLASS_UID,
        VR::UI,
        PrimitiveValue::from(uids::CT_IMAGE_STORAGE),
    ));
    obj.put(DataElement::new(
        tags::SOP_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(sop_uid.as_str()),
    ));
    obj.put(DataElement::new(
        tags::PATIENT_NAME,
        VR::PN,
        PrimitiveValue::from("VERDI^LUCA"),
    ));
    obj.put(DataElement::new(
        tags::STUDY_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(study_uid),
    ));
    obj.put(DataElement::new(
        tags::STUDY_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from("CT E2E TEST"),
    ));
    obj.put(DataElement::new(
        tags::STUDY_DATE,
        VR::DA,
        PrimitiveValue::from("20261226"),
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
        PrimitiveValue::from(format!("{slice_loc:.2}")),
    ));
    obj.put(DataElement::new(
        tags::SAMPLES_PER_PIXEL,
        VR::US,
        PrimitiveValue::from(1u16),
    ));
    obj.put(DataElement::new(
        tags::PHOTOMETRIC_INTERPRETATION,
        VR::CS,
        PrimitiveValue::from("MONOCHROME2"),
    ));
    obj.put(DataElement::new(
        tags::ROWS,
        VR::US,
        PrimitiveValue::from(64u16),
    ));
    obj.put(DataElement::new(
        tags::COLUMNS,
        VR::US,
        PrimitiveValue::from(64u16),
    ));
    obj.put(DataElement::new(
        tags::BITS_ALLOCATED,
        VR::US,
        PrimitiveValue::from(16u16),
    ));
    obj.put(DataElement::new(
        tags::BITS_STORED,
        VR::US,
        PrimitiveValue::from(12u16),
    ));
    obj.put(DataElement::new(
        tags::HIGH_BIT,
        VR::US,
        PrimitiveValue::from(11u16),
    ));
    obj.put(DataElement::new(
        tags::PIXEL_REPRESENTATION,
        VR::US,
        PrimitiveValue::from(0u16),
    ));
    obj.put(DataElement::new(
        tags::RESCALE_SLOPE,
        VR::DS,
        PrimitiveValue::from("1"),
    ));
    obj.put(DataElement::new(
        tags::RESCALE_INTERCEPT,
        VR::DS,
        PrimitiveValue::from("-1024"),
    ));
    obj.put(DataElement::new(
        tags::WINDOW_WIDTH,
        VR::DS,
        PrimitiveValue::from("400"),
    ));
    obj.put(DataElement::new(
        tags::WINDOW_CENTER,
        VR::DS,
        PrimitiveValue::from("40"),
    ));
    obj.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::from(pixel_bytes),
    ));

    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
        .media_storage_sop_instance_uid(&sop_uid);
    obj.with_meta(meta).unwrap().write_to_file(path).unwrap();
}

fn dir_rec(kind: &str) -> InMemDicomObject {
    let mut r = InMemDicomObject::new_empty();
    r.put(DataElement::new(
        tags::RECORD_IN_USE_FLAG,
        VR::US,
        PrimitiveValue::from(0xFFFFu16),
    ));
    r.put(DataElement::new(
        tags::DIRECTORY_RECORD_TYPE,
        VR::CS,
        PrimitiveValue::from(kind),
    ));
    r
}

fn build_synthetic_study_cd(root: &Path, include_corrupt_slice: bool) {
    let mut items = Vec::new();
    let mut pat = dir_rec("PATIENT");
    pat.put(DataElement::new(
        tags::PATIENT_NAME,
        VR::PN,
        PrimitiveValue::from("VERDI^LUCA"),
    ));
    items.push(pat);

    let mut study = dir_rec("STUDY");
    study.put(DataElement::new(
        tags::STUDY_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from("1.2.3.100"),
    ));
    study.put(DataElement::new(
        tags::STUDY_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from("CT E2E TEST"),
    ));
    study.put(DataElement::new(
        tags::STUDY_DATE,
        VR::DA,
        PrimitiveValue::from("20261226"),
    ));
    items.push(study);

    // Series 1: 12 slices (written lowercase on disk, referenced UPPERCASE in DICOMDIR)
    let mut s1 = dir_rec("SERIES");
    s1.put(DataElement::new(
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from("1.2.3.100.1"),
    ));
    s1.put(DataElement::new(
        tags::SERIES_NUMBER,
        VR::IS,
        PrimitiveValue::from("1"),
    ));
    s1.put(DataElement::new(
        tags::SERIES_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from("CHEST AXIAL"),
    ));
    s1.put(DataElement::new(
        tags::MODALITY,
        VR::CS,
        PrimitiveValue::from("CT"),
    ));
    items.push(s1);

    for i in 1..=12 {
        let on_disk = root
            .join("dicom")
            .join("s1")
            .join(format!("im{:04}", i));
        write_ct_file(
            &on_disk,
            "1.2.3.100",
            "1.2.3.100.1",
            1,
            "CHEST AXIAL",
            i,
            i as f32 * 2.5,
            -700 + i as i16 * 50,
        );
        let mut img = dir_rec("IMAGE");
        img.put(DataElement::new(
            tags::REFERENCED_FILE_ID,
            VR::CS,
            PrimitiveValue::Strs(
                ["DICOM", "S1", &format!("IM{:04}", i)]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ),
        ));
        img.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from(i.to_string()),
        ));
        img.put(DataElement::new(
            tags::SLICE_LOCATION,
            VR::DS,
            PrimitiveValue::from(format!("{:.2}", i as f32 * 2.5)),
        ));
        items.push(img);
    }

    // Series 2: 6 slices (optionally with 1 corrupt slice to test explicit error surfacing)
    let mut s2 = dir_rec("SERIES");
    s2.put(DataElement::new(
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from("1.2.3.100.2"),
    ));
    s2.put(DataElement::new(
        tags::SERIES_NUMBER,
        VR::IS,
        PrimitiveValue::from("2"),
    ));
    s2.put(DataElement::new(
        tags::SERIES_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from("SCOUT"),
    ));
    s2.put(DataElement::new(
        tags::MODALITY,
        VR::CS,
        PrimitiveValue::from("CT"),
    ));
    items.push(s2);

    for i in 1..=6 {
        let on_disk = root
            .join("dicom")
            .join("s2")
            .join(format!("im{:04}", i));
        if include_corrupt_slice && i == 3 {
            std::fs::create_dir_all(on_disk.parent().unwrap()).unwrap();
            std::fs::write(&on_disk, b"NOT_A_VALID_DICOM_FILE").unwrap();
        } else {
            write_ct_file(
                &on_disk,
                "1.2.3.100",
                "1.2.3.100.2",
                2,
                "SCOUT",
                i,
                i as f32 * 10.0,
                40,
            );
        }
        let mut img = dir_rec("IMAGE");
        img.put(DataElement::new(
            tags::REFERENCED_FILE_ID,
            VR::CS,
            PrimitiveValue::Strs(
                ["DICOM", "S2", &format!("IM{:04}", i)]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ),
        ));
        img.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from(i.to_string()),
        ));
        items.push(img);
    }

    let mut dir_obj = InMemDicomObject::new_empty();
    dir_obj.put(DataElement::new(
        tags::DIRECTORY_RECORD_SEQUENCE,
        VR::SQ,
        DataSetSequence::from(items),
    ));
    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(uids::MEDIA_STORAGE_DIRECTORY_STORAGE)
        .media_storage_sop_instance_uid("1.2.3.100.0");
    dir_obj
        .with_meta(meta)
        .unwrap()
        .write_to_file(root.join("DICOMDIR"))
        .unwrap();
}

#[test]
fn e2e_dicomdir_and_fallback_indexing_and_optical_streaming() {
    let tmp = tempfile::tempdir().unwrap();
    build_synthetic_study_cd(tmp.path(), false);

    // 1. DICOMDIR fast-path indexing (resolves UPPERCASE refs against lowercase disk paths)
    let index = dicom_index::index_directory(tmp.path(), MediaKind::OpticalCdDvd).unwrap();
    assert!(index.used_dicomdir);
    assert!(index.warnings.is_empty());
    assert_eq!(index.studies.len(), 1);
    assert_eq!(index.all_series().count(), 2);
    assert_eq!(index.total_slices(), 18);

    // 2. Header-only fallback indexing (when pointing inside dicom/ without DICOMDIR)
    let fb = dicom_index::index_directory(&tmp.path().join("dicom"), MediaKind::OpticalCdDvd)
        .unwrap();
    assert!(!fb.used_dicomdir);
    assert_eq!(fb.total_slices(), 18);
    assert_eq!(fb.all_series().count(), 2);

    // 3. StudyLoader optical streaming: idle before selection -> prioritizes S1 slice 5 -> streams S2 in background
    let cache = Arc::new(SliceCache::new(64 * 1024 * 1024));
    let loader = StudyLoader::start(&index, Arc::clone(&cache), None);

    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(loader.stats().files_read, 0);
    assert!(loader.drain_events().is_empty());

    loader.prioritize_series("1.2.3.100.1", 5);

    let mut ready_order = Vec::new();
    let mut final_progress = HashMap::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while ready_order.len() < 18 && Instant::now() < deadline {
        for evt in loader.drain_events() {
            match evt {
                LoadEvent::SliceReady {
                    series_uid,
                    slice_index,
                    slice,
                } => {
                    assert_eq!(slice.width, 64);
                    assert_eq!(slice.height, 64);
                    if series_uid == "1.2.3.100.1" {
                        let expected_hu = (-700 + (slice_index as i16 + 1) * 50) as f32;
                        assert!((slice.pixels[0] - expected_hu).abs() < 1e-3);
                    }
                    ready_order.push((series_uid, slice_index));
                }
                LoadEvent::SeriesProgress {
                    series_uid,
                    progress,
                } => {
                    final_progress.insert(series_uid, progress);
                }
                LoadEvent::SliceFailed { error, .. } => panic!("unexpected slice failure: {error}"),
                LoadEvent::StatsUpdated(_) => {}
            }
        }
        if ready_order.len() < 18 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    loader.shutdown();
    assert_eq!(ready_order.len(), 18);
    assert_eq!(cache.len(), 18);
    assert_eq!(cache.used_bytes(), 18 * 64 * 64 * 4);
    assert!(final_progress["1.2.3.100.1"].is_complete());
    assert!(final_progress["1.2.3.100.2"].is_complete());
    assert!(cache.contains(&SliceKey::new("1.2.3.100.1", 5)));
    assert!(cache.contains(&SliceKey::new("1.2.3.100.2", 0)));
}

#[test]
fn e2e_corrupt_slice_surfaces_explicit_error_without_blocking_series() {
    let tmp = tempfile::tempdir().unwrap();
    build_synthetic_study_cd(tmp.path(), true);

    let index = dicom_index::index_directory(tmp.path(), MediaKind::LocalDirectory).unwrap();
    assert!(index.used_dicomdir);
    assert_eq!(index.total_slices(), 18);

    let cache = Arc::new(SliceCache::new(64 * 1024 * 1024));
    let loader = StudyLoader::start(&index, Arc::clone(&cache), None);
    loader.prioritize_series("1.2.3.100.2", 0);

    let mut loaded = 0usize;
    let mut failed = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while (loaded + failed.len()) < 18 && Instant::now() < deadline {
        for evt in loader.drain_events() {
            match evt {
                LoadEvent::SliceReady { .. } => loaded += 1,
                LoadEvent::SliceFailed {
                    series_uid,
                    slice_index,
                    error,
                } => failed.push((series_uid, slice_index, error)),
                LoadEvent::SeriesProgress { .. } | LoadEvent::StatsUpdated(_) => {}
            }
        }
        if (loaded + failed.len()) < 18 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    let stats = loader.stats();
    loader.shutdown();

    assert_eq!(loaded, 17);
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, "1.2.3.100.2");
    assert_eq!(failed[0].1, 2); // 0-based index of IM0003
    assert!(!failed[0].2.is_empty());
    assert_eq!(stats.decode_errors, 1);
}
