//! Generates a realistic 3-series, 72-slice synthetic DICOM CD phantom with a valid
//! `DICOMDIR` (CT Chest Axial 512x512x40, CT Scout 512x512x2, MR Brain T1 256x256x30)
//! so QuickDICOM can be tested live and benchmarked end-to-end in release mode.
//!
//! Usage:
//!   cargo run --release --example generate_demo_cd -- /tmp/quickdicom_demo_cd
//!   cargo run --release --example generate_demo_cd -- /tmp/quickdicom_demo_cd --bench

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
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use dicom_core::header::VR;
use dicom_core::value::{DataSetSequence, PrimitiveValue};
use dicom_core::DataElement;
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};

use crate::cache::SliceCache;
use crate::domain::{LoadEvent, MediaKind, SliceKey};
use crate::io_scheduler::StudyLoader;

const PATIENT_NAME: &str = "ROSSI^MARIO";
const PATIENT_ID: &str = "QD-DEMO-001";
const STUDY_UID: &str = "1.2.826.0.1.3680043.10.9001.1";
const STUDY_DESC: &str = "TC TORACE + RM ENCEFALO DEMO";
const STUDY_DATE: &str = "20261226";

const SERIES_SCOUT_UID: &str = "1.2.826.0.1.3680043.10.9001.1.1";
const SERIES_CHEST_UID: &str = "1.2.826.0.1.3680043.10.9001.1.2";
const SERIES_BRAIN_UID: &str = "1.2.826.0.1.3680043.10.9001.1.3";

const SCOUT_SLICES: usize = 2;
const CHEST_SLICES: usize = 40;
const BRAIN_SLICES: usize = 30;

fn main() -> Result<()> {
    let mut output_dir: Option<PathBuf> = None;
    let mut run_bench = false;

    for arg in std::env::args().skip(1) {
        if arg == "--bench" {
            run_bench = true;
        } else if output_dir.is_none() {
            output_dir = Some(PathBuf::from(arg));
        } else {
            anyhow::bail!("Unexpected argument: {arg}");
        }
    }

    let root = output_dir.unwrap_or_else(|| PathBuf::from("/tmp/quickdicom_demo_cd"));

    let gen_start = Instant::now();
    let total_bytes = generate_demo_cd(&root)?;
    let gen_ms = gen_start.elapsed().as_millis();

    println!(
        "Generated QuickDICOM demo CD at {} ({} slices across 3 series, {:.2} MB) in {} ms",
        root.display(),
        SCOUT_SLICES + CHEST_SLICES + BRAIN_SLICES,
        total_bytes as f64 / (1024.0 * 1024.0),
        gen_ms
    );
    println!(
        "Launch viewer: ./target/release/dicom_cd_viewer {}",
        root.display()
    );

    if run_bench {
        println!();
        run_benchmarks(&root, total_bytes)?;
    }

    Ok(())
}

/// Writes the 3-series, 72-slice synthetic DICOM study + valid `DICOMDIR` into `root`.
fn generate_demo_cd(root: &Path) -> Result<u64> {
    if root.exists() {
        std::fs::remove_dir_all(root)
            .with_context(|| format!("Failed to clean existing directory {}", root.display()))?;
    }
    std::fs::create_dir_all(root)
        .with_context(|| format!("Failed to create output directory {}", root.display()))?;

    let mut dir_items: Vec<InMemDicomObject> = Vec::new();
    let mut total_bytes: u64 = 0;

    // PATIENT record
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

    // STUDY record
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

    // -----------------------------------------------------------------------
    // Series 1: CT Chest Scout (512x512 x 2)
    // -----------------------------------------------------------------------
    dir_items.push(series_record(SERIES_SCOUT_UID, 1, "SCOUT AP/LAT", "CT"));
    for idx in 0..SCOUT_SLICES {
        let instance_num = (idx + 1) as i32;
        let slice_loc = idx as f32 * 90.0;
        let sop_uid = format!("{SERIES_SCOUT_UID}.{instance_num}");
        let rel_parts = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00001".to_string(),
            format!("IM{:05}", instance_num),
        ];
        let full_path = rel_parts.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let pixels = synth_ct_scout_512(idx == 1);
        total_bytes += write_dicom_u16_slice(
            &full_path,
            SliceMeta {
                sop_class_uid: uids::CT_IMAGE_STORAGE,
                sop_instance_uid: &sop_uid,
                series_uid: SERIES_SCOUT_UID,
                series_number: 1,
                series_desc: "SCOUT AP/LAT",
                modality: "CT",
                instance_number: instance_num,
                slice_location: slice_loc,
                rows: 512,
                cols: 512,
                rescale_slope: "1",
                rescale_intercept: "-1024",
                window_width: "1200",
                window_center: "-100",
                pixel_spacing: "0.75\\0.75",
            },
            &pixels,
        )?;
        dir_items.push(image_record(&rel_parts, instance_num, slice_loc));
    }

    // -----------------------------------------------------------------------
    // Series 2: CT Chest Axial (512x512 x 40)
    // -----------------------------------------------------------------------
    dir_items.push(series_record(
        SERIES_CHEST_UID,
        2,
        "TORACE 1.25MM AXIAL",
        "CT",
    ));
    for idx in 0..CHEST_SLICES {
        let instance_num = (idx + 1) as i32;
        let slice_loc = -200.0 + idx as f32 * 5.0;
        let sop_uid = format!("{SERIES_CHEST_UID}.{instance_num}");
        let rel_parts = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00002".to_string(),
            format!("IM{:05}", instance_num),
        ];
        let full_path = rel_parts.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let pixels = synth_ct_chest_512(idx, CHEST_SLICES);
        total_bytes += write_dicom_u16_slice(
            &full_path,
            SliceMeta {
                sop_class_uid: uids::CT_IMAGE_STORAGE,
                sop_instance_uid: &sop_uid,
                series_uid: SERIES_CHEST_UID,
                series_number: 2,
                series_desc: "TORACE 1.25MM AXIAL",
                modality: "CT",
                instance_number: instance_num,
                slice_location: slice_loc,
                rows: 512,
                cols: 512,
                rescale_slope: "1",
                rescale_intercept: "-1024",
                window_width: "400\\1500\\2500",
                window_center: "40\\-600\\480",
                pixel_spacing: "0.68\\0.68",
            },
            &pixels,
        )?;
        dir_items.push(image_record(&rel_parts, instance_num, slice_loc));
    }

    // -----------------------------------------------------------------------
    // Series 3: MR Brain T1 Axial (256x256 x 30)
    // -----------------------------------------------------------------------
    dir_items.push(series_record(
        SERIES_BRAIN_UID,
        3,
        "ENCEFALO T1 AXIAL",
        "MR",
    ));
    for idx in 0..BRAIN_SLICES {
        let instance_num = (idx + 1) as i32;
        let slice_loc = -40.0 + idx as f32 * 4.0;
        let sop_uid = format!("{SERIES_BRAIN_UID}.{instance_num}");
        let rel_parts = [
            "DICOM".to_string(),
            "ST00001".to_string(),
            "SE00003".to_string(),
            format!("IM{:05}", instance_num),
        ];
        let full_path = rel_parts.iter().fold(root.to_path_buf(), |p, s| p.join(s));
        let pixels = synth_mr_brain_256(idx, BRAIN_SLICES);
        total_bytes += write_dicom_u16_slice(
            &full_path,
            SliceMeta {
                sop_class_uid: uids::MR_IMAGE_STORAGE,
                sop_instance_uid: &sop_uid,
                series_uid: SERIES_BRAIN_UID,
                series_number: 3,
                series_desc: "ENCEFALO T1 AXIAL",
                modality: "MR",
                instance_number: instance_num,
                slice_location: slice_loc,
                rows: 256,
                cols: 256,
                rescale_slope: "1",
                rescale_intercept: "0",
                window_width: "800",
                window_center: "400",
                pixel_spacing: "0.90\\0.90",
            },
            &pixels,
        )?;
        dir_items.push(image_record(&rel_parts, instance_num, slice_loc));
    }

    // Write valid root DICOMDIR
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
        .media_storage_sop_instance_uid("1.2.826.0.1.3680043.10.9001.0");
    dir_obj
        .with_meta(dir_meta)
        .context("build DICOMDIR meta")?
        .write_to_file(&dicomdir_path)
        .context("write DICOMDIR")?;
    total_bytes += std::fs::metadata(&dicomdir_path)?.len();

    Ok(total_bytes)
}

struct SliceMeta<'a> {
    sop_class_uid: &'a str,
    sop_instance_uid: &'a str,
    series_uid: &'a str,
    series_number: i32,
    series_desc: &'a str,
    modality: &'a str,
    instance_number: i32,
    slice_location: f32,
    rows: u16,
    cols: u16,
    rescale_slope: &'a str,
    rescale_intercept: &'a str,
    window_width: &'a str,
    window_center: &'a str,
    pixel_spacing: &'a str,
}

fn write_dicom_u16_slice(path: &Path, meta: SliceMeta<'_>, pixels_u16: &[u16]) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut obj = InMemDicomObject::new_empty();
    obj.put(DataElement::new(
        tags::SOP_CLASS_UID,
        VR::UI,
        PrimitiveValue::from(meta.sop_class_uid),
    ));
    obj.put(DataElement::new(
        tags::SOP_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(meta.sop_instance_uid),
    ));
    obj.put(DataElement::new(
        tags::PATIENT_NAME,
        VR::PN,
        PrimitiveValue::from(PATIENT_NAME),
    ));
    obj.put(DataElement::new(
        tags::PATIENT_ID,
        VR::LO,
        PrimitiveValue::from(PATIENT_ID),
    ));
    obj.put(DataElement::new(
        tags::STUDY_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(STUDY_UID),
    ));
    obj.put(DataElement::new(
        tags::STUDY_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from(STUDY_DESC),
    ));
    obj.put(DataElement::new(
        tags::STUDY_DATE,
        VR::DA,
        PrimitiveValue::from(STUDY_DATE),
    ));
    obj.put(DataElement::new(
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(meta.series_uid),
    ));
    obj.put(DataElement::new(
        tags::SERIES_NUMBER,
        VR::IS,
        PrimitiveValue::from(meta.series_number.to_string()),
    ));
    obj.put(DataElement::new(
        tags::SERIES_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from(meta.series_desc),
    ));
    obj.put(DataElement::new(
        tags::MODALITY,
        VR::CS,
        PrimitiveValue::from(meta.modality),
    ));
    obj.put(DataElement::new(
        tags::INSTANCE_NUMBER,
        VR::IS,
        PrimitiveValue::from(meta.instance_number.to_string()),
    ));
    obj.put(DataElement::new(
        tags::SLICE_LOCATION,
        VR::DS,
        PrimitiveValue::from(format!("{:.2}", meta.slice_location)),
    ));
    obj.put(DataElement::new(
        tags::PIXEL_SPACING,
        VR::DS,
        PrimitiveValue::from(meta.pixel_spacing),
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
        PrimitiveValue::from(meta.rows),
    ));
    obj.put(DataElement::new(
        tags::COLUMNS,
        VR::US,
        PrimitiveValue::from(meta.cols),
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
        PrimitiveValue::from(meta.rescale_slope),
    ));
    obj.put(DataElement::new(
        tags::RESCALE_INTERCEPT,
        VR::DS,
        PrimitiveValue::from(meta.rescale_intercept),
    ));
    obj.put(DataElement::new(
        tags::WINDOW_WIDTH,
        VR::DS,
        PrimitiveValue::from(meta.window_width),
    ));
    obj.put(DataElement::new(
        tags::WINDOW_CENTER,
        VR::DS,
        PrimitiveValue::from(meta.window_center),
    ));

    let mut pixel_bytes = Vec::with_capacity(pixels_u16.len() * 2);
    for &px in pixels_u16 {
        pixel_bytes.extend_from_slice(&px.to_le_bytes());
    }
    obj.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::from(pixel_bytes),
    ));

    let file_meta = FileMetaTableBuilder::new()
        .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
        .media_storage_sop_class_uid(meta.sop_class_uid)
        .media_storage_sop_instance_uid(meta.sop_instance_uid);
    obj.with_meta(file_meta)
        .context("build DICOM file meta")?
        .write_to_file(path)
        .with_context(|| format!("write slice {}", path.display()))?;

    Ok(std::fs::metadata(path)?.len())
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

fn series_record(uid: &str, num: i32, desc: &str, modality: &str) -> InMemDicomObject {
    let mut rec = dir_record("SERIES");
    rec.put(DataElement::new(
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from(uid),
    ));
    rec.put(DataElement::new(
        tags::SERIES_NUMBER,
        VR::IS,
        PrimitiveValue::from(num.to_string()),
    ));
    rec.put(DataElement::new(
        tags::SERIES_DESCRIPTION,
        VR::LO,
        PrimitiveValue::from(desc),
    ));
    rec.put(DataElement::new(
        tags::MODALITY,
        VR::CS,
        PrimitiveValue::from(modality),
    ));
    rec
}

fn image_record(rel_parts: &[String], instance_num: i32, slice_loc: f32) -> InMemDicomObject {
    let mut rec = dir_record("IMAGE");
    rec.put(DataElement::new(
        tags::REFERENCED_FILE_ID,
        VR::CS,
        PrimitiveValue::Strs(rel_parts.iter().cloned().collect()),
    ));
    rec.put(DataElement::new(
        tags::INSTANCE_NUMBER,
        VR::IS,
        PrimitiveValue::from(instance_num.to_string()),
    ));
    rec.put(DataElement::new(
        tags::SLICE_LOCATION,
        VR::DS,
        PrimitiveValue::from(format!("{slice_loc:.2}")),
    ));
    rec
}

// ============================================================================
// Synthetic Clinical Phantom Generators
// ============================================================================

#[inline]
fn hu_to_stored_u16(hu: f32) -> u16 {
    (hu + 1024.0).round().clamp(0.0, 4095.0) as u16
}

#[inline]
fn deterministic_texture(x: usize, y: usize, z: usize) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((y as u32).wrapping_mul(668_265_263))
        .wrapping_add((z as u32).wrapping_mul(2_147_483_647));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let unit = ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0;
    (unit - 0.5) * 2.0
}

#[inline]
fn ellipse_dist(x: f32, y: f32, cx: f32, cy: f32, rx: f32, ry: f32) -> f32 {
    let dx = (x - cx) / rx;
    let dy = (y - cy) / ry;
    (dx * dx + dy * dy).sqrt()
}

/// Realistic 512x512 axial CT Chest phantom in true Hounsfield Units:
/// air (-1000), lung (-740), fat (-95), soft tissue (+45), heart/blood (+55/+220),
/// ribs/sternum/spine (+650..+1050), pulmonary vessels and right-lung nodule.
fn synth_ct_chest_512(slice_idx: usize, total_slices: usize) -> Vec<u16> {
    let w = 512usize;
    let h = 512usize;
    let mut out = vec![0u16; w * h];

    // Normalized cranio-caudal coordinate t in [0.0 (apex), 1.0 (diaphragm)]
    let t = slice_idx as f32 / (total_slices.saturating_sub(1).max(1) as f32);
    let lung_scale = (0.55 + 0.55 * (std::f32::consts::PI * t).sin()).clamp(0.45, 1.08);
    let heart_scale = (0.45 + 0.75 * t).clamp(0.45, 1.15);
    let rib_phase = (t * 8.0 * std::f32::consts::PI).sin();

    for y in 0..h {
        let ny = (y as f32 / h as f32) * 2.0 - 1.0; // -1 (anterior) .. +1 (posterior)
        for x in 0..w {
            let nx = (x as f32 / w as f32) * 2.0 - 1.0; // -1 (patient right) .. +1 (patient left)

            let mut hu = -1000.0_f32;

            // CT scanner table arc posteriorly
            if ny > 0.74 && ny < 0.80 && nx.abs() < 0.62 {
                hu = -200.0;
            }

            // Outer torso boundary
            let torso_d = ellipse_dist(nx, ny, 0.0, 0.04, 0.80, 0.60);
            if torso_d <= 1.0 {
                // Subcutaneous fat ring vs chest wall musculature
                hu = if torso_d > 0.90 { -95.0 } else { 48.0 };

                // Bilateral lungs
                let right_lung_d = ellipse_dist(
                    nx,
                    ny,
                    -0.31,
                    0.02,
                    0.31 * lung_scale,
                    0.38 * lung_scale,
                );
                let left_lung_d = ellipse_dist(
                    nx,
                    ny,
                    0.33,
                    0.04,
                    0.28 * lung_scale,
                    0.35 * lung_scale,
                );

                let in_right_lung = right_lung_d <= 1.0;
                let in_left_lung = left_lung_d <= 1.0;

                if in_right_lung || in_left_lung {
                    // Parenchyma gradient (slightly denser posteriorly due to gravity)
                    hu = -770.0 + ny * 55.0;

                    // Subtle pulmonary vascular markings
                    let v1 = ellipse_dist(nx, ny, -0.22, 0.06, 0.032, 0.026);
                    let v2 = ellipse_dist(nx, ny, 0.24, 0.08, 0.030, 0.024);
                    let v3 = ellipse_dist(nx, ny, -0.36, -0.05, 0.022, 0.022);
                    let v4 = ellipse_dist(nx, ny, 0.36, 0.14, 0.024, 0.020);
                    if v1 < 1.0 || v2 < 1.0 || v3 < 1.0 || v4 < 1.0 {
                        hu = 35.0;
                    }

                    // Small focal nodule in right mid-lung (slices 15..25) for clinical demo
                    let z_nodule = (slice_idx as f32 - 20.0) / 5.0;
                    if z_nodule.abs() < 1.0 {
                        let nr = (1.0 - z_nodule * z_nodule).sqrt() * 0.042;
                        let nd = ellipse_dist(nx, ny, -0.40, 0.08, nr.max(0.005), nr.max(0.005));
                        if nd < 1.0 {
                            hu = 25.0;
                        }
                    }
                }

                // Mediastinum & Heart (anterior-left)
                let heart_d = ellipse_dist(
                    nx,
                    ny,
                    0.09,
                    -0.06,
                    0.22 * heart_scale,
                    0.20 * heart_scale,
                );
                if heart_d <= 1.0 {
                    hu = if heart_d < 0.72 { 135.0 } else { 52.0 };
                }

                // Descending thoracic aorta (posterior-left of spine)
                let aorta_d = ellipse_dist(nx, ny, 0.08, 0.24, 0.062, 0.062);
                if aorta_d <= 1.0 {
                    hu = if aorta_d > 0.85 { 65.0 } else { 240.0 };
                }

                // Trachea / main carina (airway lumen in upper-mid chest)
                if t < 0.58 {
                    let tr_d = ellipse_dist(nx, ny, 0.0, -0.03, 0.048, 0.045);
                    if tr_d <= 1.0 {
                        hu = if tr_d > 0.80 { 40.0 } else { -960.0 };
                    }
                }

                // Thoracic spine: vertebral body + cortical rim + spinal canal + spinous process
                let vert_d = ellipse_dist(nx, ny, 0.0, 0.34, 0.11, 0.095);
                if vert_d <= 1.0 {
                    hu = if vert_d > 0.80 { 920.0 } else { 290.0 };
                }
                let canal_d = ellipse_dist(nx, ny, 0.0, 0.44, 0.042, 0.036);
                if canal_d <= 1.0 {
                    hu = 18.0;
                }
                let arch_d = ellipse_dist(nx, ny, 0.0, 0.46, 0.09, 0.055);
                if arch_d <= 1.0 && canal_d > 1.0 {
                    hu = 840.0;
                }

                // Sternum (anterior midline)
                let stern_d = ellipse_dist(nx, ny, 0.0, -0.45, 0.075, 0.028);
                if stern_d <= 1.0 {
                    hu = 680.0;
                }

                // Rib arcs along the inner chest wall ring
                if torso_d > 0.74 && torso_d < 0.84 && ny < 0.46 && ny > -0.42 {
                    let angle = ny.atan2(nx);
                    let rib_wave = (angle * 6.0 + rib_phase * 0.9).cos();
                    if rib_wave > 0.55 {
                        hu = 980.0;
                    }
                }

                // Subtle organic tissue noise
                hu += deterministic_texture(x, y, slice_idx) * 9.0;
            } else {
                hu += deterministic_texture(x, y, slice_idx) * 4.0;
            }

            out[y * w + x] = hu_to_stored_u16(hu);
        }
    }

    out
}

/// Realistic 512x512 CT Chest Scout (AP or Lateral projection) in Hounsfield-like range.
fn synth_ct_scout_512(lateral: bool) -> Vec<u16> {
    let w = 512usize;
    let h = 512usize;
    let mut out = vec![0u16; w * h];

    for y in 0..h {
        let ny = (y as f32 / h as f32) * 2.0 - 1.0; // -1 superior .. +1 inferior
        for x in 0..w {
            let nx = (x as f32 / w as f32) * 2.0 - 1.0;
            let mut hu = -980.0_f32;

            if !lateral {
                // AP Chest Topogram
                let torso_half_w = if ny < -0.58 { 0.25 } else { 0.66 - 0.08 * ny };
                if nx.abs() < torso_half_w && ny > -0.88 && ny < 0.92 {
                    hu = -180.0;

                    // Lung fields
                    let in_rl = ellipse_dist(nx, ny, -0.27, -0.08, 0.23, 0.46) < 1.0;
                    let in_ll = ellipse_dist(nx, ny, 0.27, -0.08, 0.22, 0.44) < 1.0;
                    if in_rl || in_ll {
                        hu = -640.0;
                    }

                    // Diaphragm dome & upper abdomen
                    if ny > 0.28 + 0.14 * (nx * 2.8).cos().abs() * -0.4 {
                        hu = 45.0;
                    }

                    // Cardiac silhouette
                    if ellipse_dist(nx, ny, 0.12, 0.12, 0.22, 0.20) < 1.0 {
                        hu = 90.0;
                    }

                    // Central spine + ribs
                    if nx.abs() < 0.085 {
                        hu = 340.0 + 70.0 * (ny * 22.0).sin().max(0.0);
                    } else if ny > -0.50 && ny < 0.28 && nx.abs() < 0.56 {
                        let rib_y = ny - 0.16 * nx * nx;
                        if (rib_y * 28.0).sin() > 0.72 {
                            hu += 260.0;
                        }
                    }
                }
            } else {
                // Lateral Chest Topogram
                if nx.abs() < 0.50 && ny > -0.88 && ny < 0.92 {
                    hu = -190.0;
                    if ellipse_dist(nx, ny, -0.04, -0.08, 0.30, 0.44) < 1.0 {
                        hu = -610.0;
                    }
                    if ellipse_dist(nx, ny, -0.18, 0.14, 0.18, 0.20) < 1.0 {
                        hu = 85.0;
                    }
                    // Posterior vertebral column
                    if nx > 0.20 && nx < 0.36 {
                        hu = 360.0 + 80.0 * (ny * 22.0).sin().max(0.0);
                    }
                    // Anterior sternum
                    if nx < -0.34 && nx > -0.41 && ny > -0.48 && ny < 0.25 {
                        hu = 290.0;
                    }
                }
            }

            hu += deterministic_texture(x, y, if lateral { 99 } else { 98 }) * 10.0;
            out[y * w + x] = hu_to_stored_u16(hu);
        }
    }

    out
}

/// Realistic 256x256 axial MR Brain T1 phantom:
/// bright scalp fat, dark skull cortex, cortical gray matter ribbon, brighter white matter,
/// interhemispheric fissure, and dark CSF lateral ventricles.
fn synth_mr_brain_256(slice_idx: usize, total_slices: usize) -> Vec<u16> {
    let w = 256usize;
    let h = 256usize;
    let mut out = vec![0u16; w * h];

    let t = slice_idx as f32 / (total_slices.saturating_sub(1).max(1) as f32);
    // Cranial dome profile: widest in mid-axial slices, narrows toward skull base & vertex
    let dome = (0.48 + 0.54 * (std::f32::consts::PI * t).sin()).clamp(0.42, 1.02);

    for y in 0..h {
        let ny = (y as f32 / h as f32) * 2.0 - 1.0;
        for x in 0..w {
            let nx = (x as f32 / w as f32) * 2.0 - 1.0;

            let head_d = ellipse_dist(nx, ny, 0.0, 0.02, 0.68 * dome, 0.80 * dome);
            let mut val = 10.0_f32;

            if head_d <= 1.0 {
                if head_d > 0.92 {
                    // Bright T1 subcutaneous scalp fat
                    val = 760.0;
                } else if head_d > 0.84 {
                    // Dark cortical skull bone on T1
                    val = 85.0;
                } else {
                    // Brain parenchyma with subtle gyral folding
                    let angle = ny.atan2(nx);
                    let gyri = 0.03 * (angle * 14.0 + t * 5.0).sin();
                    let brain_r = head_d / 0.84;

                    if brain_r > 0.78 + gyri {
                        // Cortical gray matter
                        val = 435.0;
                    } else {
                        // White matter (brighter on T1)
                        val = 625.0 + 25.0 * (angle * 6.0).cos();
                    }

                    // Interhemispheric midline fissure
                    if nx.abs() < 0.018 && ny.abs() < 0.62 * dome {
                        val = 145.0;
                    }

                    // Lateral ventricles (visible in mid slices t in 0.25..0.75)
                    let vent_env = (1.0 - ((t - 0.48) / 0.24).powi(2)).max(0.0);
                    if vent_env > 0.05 {
                        let r_vent = ellipse_dist(
                            nx,
                            ny,
                            -0.11 * dome,
                            -0.02,
                            0.065 * dome * vent_env,
                            0.19 * dome * vent_env,
                        );
                        let l_vent = ellipse_dist(
                            nx,
                            ny,
                            0.11 * dome,
                            -0.02,
                            0.065 * dome * vent_env,
                            0.19 * dome * vent_env,
                        );
                        if r_vent < 1.0 || l_vent < 1.0 {
                            val = 115.0;
                        }
                    }
                }

                val += deterministic_texture(x, y, slice_idx + 200) * 14.0;
            } else {
                val += deterministic_texture(x, y, slice_idx + 200).abs() * 6.0;
            }

            out[y * w + x] = val.round().clamp(0.0, 4095.0) as u16;
        }
    }

    out
}

// ============================================================================
// Release-Mode End-to-End Benchmarks
// ============================================================================

fn run_benchmarks(root: &Path, total_bytes: u64) -> Result<()> {
    println!("=== QuickDICOM Release-Mode Benchmarks ===");
    println!(
        "Dataset: {} ({} slices, {:.2} MB total on disk)",
        root.display(),
        SCOUT_SLICES + CHEST_SLICES + BRAIN_SLICES,
        total_bytes as f64 / (1024.0 * 1024.0)
    );

    // 1. DICOMDIR Fast-Path Indexing
    let t0 = Instant::now();
    let dir_index = dicom_index::index_directory(root, MediaKind::OpticalCdDvd)?;
    let dicomdir_us = t0.elapsed().as_micros();
    anyhow::ensure!(dir_index.used_dicomdir, "Expected DICOMDIR fast path");
    anyhow::ensure!(
        dir_index.total_slices() == SCOUT_SLICES + CHEST_SLICES + BRAIN_SLICES,
        "Expected 72 indexed slices, got {}",
        dir_index.total_slices()
    );
    anyhow::ensure!(
        dir_index.warnings.is_empty(),
        "Expected 0 DICOMDIR warnings, got {:?}",
        dir_index.warnings
    );
    println!(
        "[1] DICOMDIR fast-path index:      {:>6.2} ms ({} us) | studies={}, series={}, slices={}, warnings={}",
        dicomdir_us as f64 / 1000.0,
        dicomdir_us,
        dir_index.studies.len(),
        dir_index.all_series().count(),
        dir_index.total_slices(),
        dir_index.warnings.len()
    );

    // 2. Header-Only Fallback Indexing (on DICOM/ subdir which has no DICOMDIR)
    let dicom_subdir = root.join("DICOM");
    let t1 = Instant::now();
    let fb_opt = dicom_index::index_directory(&dicom_subdir, MediaKind::OpticalCdDvd)?;
    let fb_opt_us = t1.elapsed().as_micros();
    anyhow::ensure!(!fb_opt.used_dicomdir, "Expected header-only fallback");
    anyhow::ensure!(fb_opt.total_slices() == 72);
    println!(
        "[2a] Header-only fallback (CD seq): {:>6.2} ms ({} us) | slices={}, warnings={}",
        fb_opt_us as f64 / 1000.0,
        fb_opt_us,
        fb_opt.total_slices(),
        fb_opt.warnings.len()
    );

    let t2 = Instant::now();
    let fb_ssd = dicom_index::index_directory(&dicom_subdir, MediaKind::LocalDirectory)?;
    let fb_ssd_us = t2.elapsed().as_micros();
    anyhow::ensure!(!fb_ssd.used_dicomdir);
    anyhow::ensure!(fb_ssd.total_slices() == 72);
    println!(
        "[2b] Header-only fallback (SSD par):{:>6.2} ms ({} us) | slices={}, warnings={}",
        fb_ssd_us as f64 / 1000.0,
        fb_ssd_us,
        fb_ssd.total_slices(),
        fb_ssd.warnings.len()
    );

    // 3. Full Streaming StudyLoader Benchmark — Optical Sequential Mode
    bench_study_loader("Optical CD Sequential + Rayon", &dir_index)?;

    // 4. Full Streaming StudyLoader Benchmark — Local SSD Parallel Mode
    let mut ssd_index = dir_index.clone();
    ssd_index.media_kind = MediaKind::LocalDirectory;
    bench_study_loader("Local SSD Parallel (4 workers)", &ssd_index)?;

    // 5. Pixel / Anatomy Verification on Decoded Slices
    let chest = dir_index
        .find_series(SERIES_CHEST_UID)
        .context("missing chest series")?;
    let mid_chest = dicom_decode::decode_dicom_file(&chest.slices[20].full_path)?;
    let brain = dir_index
        .find_series(SERIES_BRAIN_UID)
        .context("missing brain series")?;
    let mid_brain = dicom_decode::decode_dicom_file(&brain.slices[15].full_path)?;
    println!(
        "[5] Decoded sanity check: CT Chest #21 {}x{} HU=[{:.1}, {:.1}] W/L={:.0}/{:.0} | MR Brain #16 {}x{} val=[{:.1}, {:.1}] W/L={:.0}/{:.0}",
        mid_chest.width,
        mid_chest.height,
        mid_chest.min_val,
        mid_chest.max_val,
        mid_chest.default_window_width,
        mid_chest.default_window_level,
        mid_brain.width,
        mid_brain.height,
        mid_brain.min_val,
        mid_brain.max_val,
        mid_brain.default_window_width,
        mid_brain.default_window_level
    );

    Ok(())
}

fn bench_study_loader(label: &str, index: &domain::IndexResult) -> Result<()> {
    let cache = Arc::new(SliceCache::new(1536 * 1024 * 1024));
    let loader = StudyLoader::start(index, Arc::clone(&cache), None);

    // Confirm idle invariant before selection
    std::thread::sleep(Duration::from_millis(10));
    anyhow::ensure!(loader.stats().files_read == 0, "Loader must remain idle before selection");

    let start = Instant::now();
    loader.prioritize_series(SERIES_CHEST_UID, 0);

    let total_expected = index.total_slices();
    let mut first_slice_us: Option<u128> = None;
    let mut chest_complete_us: Option<u128> = None;
    let mut loaded_total = 0usize;
    let mut progress_by_series: HashMap<String, usize> = HashMap::new();

    let deadline = Instant::now() + Duration::from_secs(30);
    while loaded_total < total_expected && Instant::now() < deadline {
        for evt in loader.drain_events() {
            match evt {
                LoadEvent::SliceReady {
                    series_uid,
                    slice_index,
                    ..
                } => {
                    loaded_total += 1;
                    if first_slice_us.is_none()
                        && series_uid == SERIES_CHEST_UID
                        && slice_index == 0
                    {
                        first_slice_us = Some(start.elapsed().as_micros());
                    }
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
                    anyhow::bail!("Decode failed on {series_uid}[{slice_index}]: {error}");
                }
                LoadEvent::SeriesProgress { .. } | LoadEvent::StatsUpdated(_) => {}
            }
        }
        if loaded_total < total_expected {
            std::thread::sleep(Duration::from_micros(250));
        }
    }

    let all_done_us = start.elapsed().as_micros();
    let stats = loader.stats();
    loader.shutdown();

    anyhow::ensure!(loaded_total == total_expected, "Expected {total_expected}, got {loaded_total}");
    anyhow::ensure!(cache.len() == total_expected);
    anyhow::ensure!(stats.decode_errors == 0);
    anyhow::ensure!(cache.contains(&SliceKey::new(SERIES_CHEST_UID, 0)));
    anyhow::ensure!(cache.contains(&SliceKey::new(SERIES_BRAIN_UID, 29)));

    let first_ms = first_slice_us.unwrap_or(0) as f64 / 1000.0;
    let chest_ms = chest_complete_us.unwrap_or(0) as f64 / 1000.0;
    let bg_ms = (all_done_us.saturating_sub(chest_complete_us.unwrap_or(0))) as f64 / 1000.0;
    let total_ms = all_done_us as f64 / 1000.0;
    let throughput_mbs = (stats.bytes_read as f64 / (1024.0 * 1024.0)) / (total_ms / 1000.0).max(1e-6);

    println!(
        "[3/4] {label}:\n      first-slice (CT #1): {:>6.2} ms | active 40-slice CT: {:>6.2} ms | bg 32 slices: {:>6.2} ms | total 72 slices: {:>6.2} ms ({:.1} MB/s) | cache: {:.1} MB",
        first_ms,
        chest_ms,
        bg_ms,
        total_ms,
        throughput_mbs,
        cache.used_bytes() as f64 / (1024.0 * 1024.0)
    );

    Ok(())
}
