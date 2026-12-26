//! Pure-Rust DICOM pixel decoder backed by `dicom-object` and `dicom-pixeldata`.
//!
//! Decodes uncompressed and compressed (JPEG, JPEG 2000, RLE, Deflate) single- and
//! multi-frame DICOM instances into modality-rescaled `f32` buffers ready for GPU
//! `R32Float` upload and interactive Window/Level rendering.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use dicom_core::value::{PrimitiveValue, Value};
use dicom_core::Tag;
use dicom_dictionary_std::{tags, uids};
use dicom_object::{DefaultDicomObject, InMemDicomObject};
use dicom_pixeldata::{
    DecodedPixelData, PhotometricInterpretation, PixelDecoder, PixelRepresentation,
    PlanarConfiguration,
};

use crate::domain::DecodedSlice;

/// Decodes a DICOM file from disk into a modality-rescaled [`DecodedSlice`].
#[allow(dead_code)]
pub fn decode_dicom_file(path: &Path) -> Result<DecodedSlice> {
    let raw = std::fs::read(path)
        .with_context(|| format!("Failed to read DICOM file '{}'", path.display()))?;
    decode_dicom_bytes(&raw)
        .with_context(|| format!("Failed to decode DICOM file '{}'", path.display()))
}

/// Decodes raw DICOM Part-10 bytes into a modality-rescaled [`DecodedSlice`].
///
/// - Applies `RescaleSlope` / `RescaleIntercept` exactly once.
/// - Takes a zero-LUT, single-pass, SIMD-friendly fast path for uncompressed little-endian
///   8-bit and 16-bit monochrome images (the common hospital CT/MR case), avoiding nested
///   `rayon` dispatch, intermediate `Vec<u16>` / LUT allocations, and separate min/max scans.
/// - Falls back seamlessly to `dicom-pixeldata` for compressed transfer syntaxes (JPEG,
///   JPEG 2000, RLE), non-standard `HighBit`, multi-frame functional groups, 1-bit masks,
///   and color images (`SamplesPerPixel == 3`, converted to BT.601 luminance).
/// - Extracts `WindowWidth` / `WindowCenter`, `PhotometricInterpretation`
///   (`MONOCHROME1` inversion flag), `Modality`, `InstanceNumber`, `SliceLocation`,
///   and `PixelSpacing`.
pub fn decode_dicom_bytes(raw: &[u8]) -> Result<DecodedSlice> {
    // Ultra-fast zero-copy Part-10 path for uncompressed little-endian 8/16-bit monochrome
    // images: avoids allocating an InMemDicomObject BTreeMap and avoids copying PixelData.
    if let Some(slice) = try_decode_part10_zero_copy(raw)? {
        return Ok(slice);
    }

    let obj: DefaultDicomObject = dicom_object::from_reader(Cursor::new(raw))
        .context("Failed to parse DICOM object")?;

    let pi_str = extract_string(&obj, tags::PHOTOMETRIC_INTERPRETATION);

    let (width, height, pixels, min_val, max_val, invert_monochrome) =
        if let Some(fast) = try_decode_uncompressed_monochrome_fast(&obj, pi_str.as_deref())? {
            fast
        } else {
            let decoded = obj
                .decode_pixel_data()
                .context("Failed to decode DICOM pixel data")?;

            let width = decoded.columns();
            let height = decoded.rows();
            if width == 0 || height == 0 {
                bail!("Invalid DICOM image dimensions: {width}x{height}");
            }
            let expected_pixels = (width as usize)
                .checked_mul(height as usize)
                .context("DICOM image dimensions overflow usize")?;

            let invert_monochrome = match pi_str.as_deref() {
                Some(pi) => pi.trim().eq_ignore_ascii_case("MONOCHROME1"),
                None => matches!(
                    decoded.photometric_interpretation(),
                    PhotometricInterpretation::Monochrome1
                ),
            };

            let (pixels, min_val, max_val) = extract_frame0_f32(&decoded, expected_pixels)?;
            if pixels.len() != expected_pixels {
                bail!(
                    "Decoded pixel count mismatch: expected {expected_pixels} ({width}x{height}), got {}",
                    pixels.len()
                );
            }
            (width, height, pixels, min_val, max_val, invert_monochrome)
        };

    let ww_opt = extract_first_f32(&obj, tags::WINDOW_WIDTH);
    let wc_opt = extract_first_f32(&obj, tags::WINDOW_CENTER);

    let (default_window_width, default_window_level) = match (ww_opt, wc_opt) {
        (Some(ww), Some(wc)) if ww.is_finite() && ww > 0.0 && wc.is_finite() => (ww, wc),
        _ => ((max_val - min_val).max(1.0), (min_val + max_val) * 0.5),
    };

    let modality = extract_string(&obj, tags::MODALITY).unwrap_or_default();
    let instance_number = extract_i32(&obj, tags::INSTANCE_NUMBER).unwrap_or(0);
    let slice_location = extract_first_f32(&obj, tags::SLICE_LOCATION);
    let pixel_spacing = extract_pixel_spacing(&obj);

    Ok(DecodedSlice {
        width,
        height,
        pixels,
        min_val,
        max_val,
        default_window_width,
        default_window_level,
        invert_monochrome,
        modality,
        instance_number,
        slice_location,
        pixel_spacing,
    })
}

type FastDecodeOutput = (u32, u32, Arc<[f32]>, f32, f32, bool);

#[inline]
pub(crate) fn is_explicit_long_vr(vr: [u8; 2]) -> bool {
    matches!(
        &vr,
        b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"SV" | b"UC" | b"UN" | b"UR"
            | b"UT" | b"UV"
    )
}

#[inline]
pub(crate) fn is_valid_explicit_vr(vr: [u8; 2]) -> bool {
    vr[0].is_ascii_uppercase() && vr[1].is_ascii_uppercase()
}

/// Skips over a DICOM undefined-length sequence (`SQ`, length `0xFFFF_FFFF`) starting
/// immediately after the outer sequence tag's header (`start`), per DICOM PS3.5 Section 7.5.
///
/// Handles defined-length items, undefined-length items (`FFFE,E00D`), nested undefined-length
/// sequences (up to depth 32), and returns the byte offset immediately after the matching
/// Sequence Delimitation Item (`FFFE,E0DD`). Returns `None` if malformed, truncated, or if an
/// undefined-length non-SQ element (such as encapsulated pixel data) is encountered.
pub(crate) fn skip_undefined_length_sq(
    data: &[u8],
    start: usize,
    explicit_vr: bool,
) -> Option<usize> {
    const MAX_SQ_DEPTH: usize = 32;
    let mut pos = start;
    let mut depth = 1usize;

    while pos + 8 <= data.len() {
        let group = u16::from_le_bytes([data[pos], data[pos + 1]]);
        let elem = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);

        if group == 0xFFFE {
            let len = u32::from_le_bytes([
                data[pos + 4],
                data[pos + 5],
                data[pos + 6],
                data[pos + 7],
            ]);
            match elem {
                0xE000 => {
                    // Item
                    if len == 0xFFFF_FFFF {
                        pos += 8;
                    } else {
                        let end = (pos + 8).checked_add(len as usize)?;
                        if end > data.len() {
                            return None;
                        }
                        pos = end;
                    }
                }
                0xE00D => {
                    // Item Delimitation Item
                    if len != 0 {
                        return None;
                    }
                    pos += 8;
                }
                0xE0DD => {
                    // Sequence Delimitation Item
                    if len != 0 {
                        return None;
                    }
                    pos += 8;
                    depth -= 1;
                    if depth == 0 {
                        return Some(pos);
                    }
                }
                _ => return None,
            }
            continue;
        }

        // Data element inside an undefined-length Item.
        let (is_sq, val_start, val_len) = if explicit_vr {
            let vr = [data[pos + 4], data[pos + 5]];
            if !is_valid_explicit_vr(vr) {
                return None;
            }
            if is_explicit_long_vr(vr) {
                if pos + 12 > data.len() {
                    return None;
                }
                let len = u32::from_le_bytes([
                    data[pos + 8],
                    data[pos + 9],
                    data[pos + 10],
                    data[pos + 11],
                ]);
                (&vr == b"SQ", pos + 12, len)
            } else {
                let len = u16::from_le_bytes([data[pos + 6], data[pos + 7]]) as u32;
                (false, pos + 8, len)
            }
        } else {
            let len = u32::from_le_bytes([
                data[pos + 4],
                data[pos + 5],
                data[pos + 6],
                data[pos + 7],
            ]);
            // In Implicit VR, only SQ or encapsulated PixelData (7FE0,0010) can use undefined length.
            let can_be_sq = !(group == 0x7FE0 && elem == 0x0010);
            (can_be_sq, pos + 8, len)
        };

        if val_len == 0xFFFF_FFFF {
            if !is_sq || depth >= MAX_SQ_DEPTH {
                return None;
            }
            depth += 1;
            pos = val_start;
        } else {
            let end = val_start.checked_add(val_len as usize)?;
            if end > data.len() {
                return None;
            }
            pos = end;
        }
    }

    None
}

#[inline]
fn parse_first_f32_ascii(bytes: &[u8]) -> Option<f32> {
    let s = std::str::from_utf8(bytes).ok()?;
    for part in s.split('\\') {
        let trimmed = part.trim().trim_end_matches('\0').trim();
        if let Ok(v) = trimmed.parse::<f32>() {
            if v.is_finite() {
                return Some(v);
            }
        }
    }
    None
}

#[inline]
fn parse_first_f64_ascii(bytes: &[u8]) -> Option<f64> {
    let s = std::str::from_utf8(bytes).ok()?;
    for part in s.split('\\') {
        let trimmed = part.trim().trim_end_matches('\0').trim();
        if let Ok(v) = trimmed.parse::<f64>() {
            if v.is_finite() {
                return Some(v);
            }
        }
    }
    None
}

#[inline]
fn parse_first_i32_ascii(bytes: &[u8]) -> Option<i32> {
    let s = std::str::from_utf8(bytes).ok()?;
    s.split('\\')
        .next()
        .and_then(|part| part.trim().trim_end_matches('\0').trim().parse::<i32>().ok())
}

#[inline]
fn parse_pixel_spacing_ascii(bytes: &[u8]) -> Option<[f32; 2]> {
    let s = std::str::from_utf8(bytes).ok()?;
    let mut parts = s
        .split('\\')
        .filter_map(|p| p.trim().trim_end_matches('\0').trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let row = parts.next()?;
    let col = parts.next()?;
    Some([row, col])
}

/// Zero-copy Part-10 fast path for uncompressed little-endian 8-bit / 16-bit monochrome images.
///
/// Walks the Part-10 binary tags directly in `raw` without building a `BTreeMap` or copying
/// `PixelData`, then decodes frame 0 straight into an uninitialized `Arc<[f32]>`.
/// Returns `Ok(None)` on any compressed, encapsulated, Big-Endian, Deflated, color,
/// non-standard `HighBit`, or functional-group dataset so `dicom-object` handles it.
fn try_decode_part10_zero_copy(raw: &[u8]) -> Result<Option<DecodedSlice>> {
    if raw.len() < 132 || &raw[128..132] != b"DICM" {
        return Ok(None);
    }

    let mut pos = 132usize;
    let mut ts_uid: Option<&str> = None;

    // Group 0002 (File Meta Information) is always Explicit VR Little Endian.
    while pos + 8 <= raw.len() {
        let group = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
        if group != 0x0002 {
            break;
        }
        let elem = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
        let vr = [raw[pos + 4], raw[pos + 5]];
        if !is_valid_explicit_vr(vr) {
            return Ok(None);
        }
        let (val_start, val_len) = if is_explicit_long_vr(vr) {
            if pos + 12 > raw.len() {
                return Ok(None);
            }
            let len =
                u32::from_le_bytes([raw[pos + 8], raw[pos + 9], raw[pos + 10], raw[pos + 11]]);
            if len == 0xFFFF_FFFF {
                return Ok(None);
            }
            (pos + 12, len as usize)
        } else {
            let len = u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]) as usize;
            (pos + 8, len)
        };
        let Some(val_end) = val_start.checked_add(val_len) else {
            return Ok(None);
        };
        if val_end > raw.len() {
            return Ok(None);
        }
        if elem == 0x0010 {
            ts_uid = std::str::from_utf8(&raw[val_start..val_end])
                .ok()
                .map(|s| s.trim().trim_end_matches('\0').trim());
        }
        pos = val_end;
    }

    let explicit_vr = match ts_uid {
        Some(uid) if uid == uids::EXPLICIT_VR_LITTLE_ENDIAN => true,
        Some(uid) if uid == uids::IMPLICIT_VR_LITTLE_ENDIAN => false,
        _ => return Ok(None),
    };

    let mut samples_per_pixel: u16 = 1;
    let mut invert_monochrome: Option<bool> = None;
    let mut rows: Option<u16> = None;
    let mut cols: Option<u16> = None;
    let mut bits_allocated: Option<u16> = None;
    let mut bits_stored: Option<u16> = None;
    let mut high_bit: Option<u16> = None;
    let mut pixel_repr: u16 = 0;
    let mut slope: f64 = 1.0;
    let mut intercept: f64 = 0.0;
    let mut ww_opt: Option<f32> = None;
    let mut wc_opt: Option<f32> = None;
    let mut modality_bytes: Option<&[u8]> = None;
    let mut instance_number: i32 = 0;
    let mut slice_location: Option<f32> = None;
    let mut pixel_spacing: Option<[f32; 2]> = None;
    let mut pixel_bytes: Option<&[u8]> = None;

    while pos + 8 <= raw.len() {
        let group = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
        let elem = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);

        // Defer enhanced multi-frame functional groups or Modality LUT sequences regardless of length encoding.
        if matches!(
            (group, elem),
            (0x0028, 0x3000) | (0x5200, 0x9229) | (0x5200, 0x9230)
        ) {
            return Ok(None);
        }

        let (vr_opt, val_start, val_len_u32) = if explicit_vr {
            let vr = [raw[pos + 4], raw[pos + 5]];
            if !is_valid_explicit_vr(vr) {
                return Ok(None);
            }
            if is_explicit_long_vr(vr) {
                if pos + 12 > raw.len() {
                    return Ok(None);
                }
                let len =
                    u32::from_le_bytes([raw[pos + 8], raw[pos + 9], raw[pos + 10], raw[pos + 11]]);
                (Some(vr), pos + 12, len)
            } else {
                let len = u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]) as u32;
                (Some(vr), pos + 8, len)
            }
        } else {
            let len = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
            (None, pos + 8, len)
        };

        if val_len_u32 == 0xFFFF_FFFF {
            // Encapsulated pixel data must go through dicom-pixeldata; undefined-length metadata
            // sequences (e.g. ReferencedImageSequence, RequestAttributesSequence) are skipped cleanly.
            if (group, elem) == (0x7FE0, 0x0010) {
                return Ok(None);
            }
            if explicit_vr && vr_opt.as_ref() != Some(b"SQ") {
                return Ok(None);
            }
            let Some(next_pos) = skip_undefined_length_sq(raw, val_start, explicit_vr) else {
                return Ok(None);
            };
            pos = next_pos;
            continue;
        }

        let Some(val_end) = val_start.checked_add(val_len_u32 as usize) else {
            return Ok(None);
        };
        if val_end > raw.len() {
            return Ok(None);
        }
        let val = &raw[val_start..val_end];

        match (group, elem) {
            (0x0008, 0x0060) => modality_bytes = Some(val),
            (0x0020, 0x0013) => {
                if matches!(vr_opt.as_ref(), Some(b"IS") | None) {
                    if let Some(v) = parse_first_i32_ascii(val) {
                        instance_number = v;
                    }
                } else {
                    return Ok(None);
                }
            }
            (0x0020, 0x1041) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    slice_location = parse_first_f32_ascii(val);
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x0002) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                samples_per_pixel = u16::from_le_bytes([val[0], val[1]]);
                if samples_per_pixel != 1 {
                    return Ok(None);
                }
            }
            (0x0028, 0x0004) => {
                let Ok(s) = std::str::from_utf8(val) else {
                    return Ok(None);
                };
                let pi = s.trim().trim_end_matches('\0').trim();
                if pi.eq_ignore_ascii_case("MONOCHROME2") {
                    invert_monochrome = Some(false);
                } else if pi.eq_ignore_ascii_case("MONOCHROME1") {
                    invert_monochrome = Some(true);
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x0010) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                rows = Some(u16::from_le_bytes([val[0], val[1]]));
            }
            (0x0028, 0x0011) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                cols = Some(u16::from_le_bytes([val[0], val[1]]));
            }
            (0x0028, 0x0030) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    pixel_spacing = parse_pixel_spacing_ascii(val);
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x0100) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                bits_allocated = Some(u16::from_le_bytes([val[0], val[1]]));
            }
            (0x0028, 0x0101) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                bits_stored = Some(u16::from_le_bytes([val[0], val[1]]));
            }
            (0x0028, 0x0102) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                high_bit = Some(u16::from_le_bytes([val[0], val[1]]));
            }
            (0x0028, 0x0103) => {
                if !matches!(vr_opt.as_ref(), Some(b"US") | None) || val.len() != 2 {
                    return Ok(None);
                }
                pixel_repr = u16::from_le_bytes([val[0], val[1]]);
            }
            (0x0028, 0x1050) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    wc_opt = parse_first_f32_ascii(val);
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x1051) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    ww_opt = parse_first_f32_ascii(val);
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x1052) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    let Some(v) = parse_first_f64_ascii(val) else {
                        return Ok(None);
                    };
                    intercept = v;
                } else {
                    return Ok(None);
                }
            }
            (0x0028, 0x1053) => {
                if matches!(vr_opt.as_ref(), Some(b"DS") | None) {
                    let Some(v) = parse_first_f64_ascii(val) else {
                        return Ok(None);
                    };
                    slope = v;
                } else {
                    return Ok(None);
                }
            }
            (0x7FE0, 0x0010) => {
                if !matches!(vr_opt.as_ref(), Some(b"OB" | b"OW" | b"UN") | None) {
                    return Ok(None);
                }
                pixel_bytes = Some(val);
                break;
            }
            _ => {}
        }

        pos = val_end;
    }

    let Some(pixel_bytes) = pixel_bytes else {
        return Ok(None);
    };
    let Some(invert_monochrome) = invert_monochrome else {
        return Ok(None);
    };
    let (Some(width_u16), Some(height_u16)) = (cols, rows) else {
        return Ok(None);
    };
    if width_u16 == 0 || height_u16 == 0 || samples_per_pixel != 1 {
        return Ok(None);
    }
    let width = width_u16 as u32;
    let height = height_u16 as u32;
    let Some(expected_pixels) = (width as usize).checked_mul(height as usize) else {
        bail!("DICOM image dimensions overflow usize");
    };

    let bits_allocated = match bits_allocated {
        Some(b @ (8 | 16)) => b,
        _ => return Ok(None),
    };
    let bits_stored = bits_stored.unwrap_or(bits_allocated);
    if bits_stored == 0 || bits_stored > bits_allocated {
        bail!("Invalid BitsStored ({bits_stored}) for BitsAllocated ({bits_allocated})");
    }
    let high_bit = high_bit.unwrap_or(bits_stored - 1);
    if high_bit < bits_stored - 1 || high_bit >= bits_allocated {
        return Ok(None);
    }
    let bit_shift = (high_bit + 1) - bits_stored;
    let signed = match pixel_repr {
        0 => false,
        1 => true,
        _ => return Ok(None),
    };

    let modality = match modality_bytes {
        Some(b) => {
            let Ok(s) = std::str::from_utf8(b) else {
                return Ok(None);
            };
            s.trim().trim_end_matches('\0').trim().to_string()
        }
        None => String::new(),
    };

    let (pixels, min_val, max_val) = match bits_allocated {
        8 => {
            if pixel_bytes.len() < expected_pixels {
                return Ok(None);
            }
            convert_mono8_to_arc_f32(
                &pixel_bytes[..expected_pixels],
                bits_stored,
                bit_shift,
                signed,
                slope,
                intercept,
            )
        }
        16 => {
            let Some(needed) = expected_pixels.checked_mul(2) else {
                bail!("DICOM image byte size overflow");
            };
            if pixel_bytes.len() < needed {
                return Ok(None);
            }
            convert_mono16_le_bytes_to_arc_f32(
                &pixel_bytes[..needed],
                expected_pixels,
                bits_stored,
                bit_shift,
                signed,
                slope,
                intercept,
            )
        }
        _ => return Ok(None),
    };

    let (default_window_width, default_window_level) = match (ww_opt, wc_opt) {
        (Some(ww), Some(wc)) if ww.is_finite() && ww > 0.0 && wc.is_finite() => (ww, wc),
        _ => ((max_val - min_val).max(1.0), (min_val + max_val) * 0.5),
    };

    Ok(Some(DecodedSlice {
        width,
        height,
        pixels,
        min_val,
        max_val,
        default_window_width,
        default_window_level,
        invert_monochrome,
        modality,
        instance_number,
        slice_location,
        pixel_spacing,
    }))
}

/// Attempts a single-pass, zero-LUT decode for native uncompressed little-endian 8-bit or
/// 16-bit monochrome images directly from the parsed `PixelData` buffer.
///
/// Returns `Ok(None)` whenever the dataset uses a compressed transfer syntax, color samples,
/// non-standard bit layout, or functional-group rescale sequences, letting the caller fall
/// back transparently to `dicom-pixeldata`.
fn try_decode_uncompressed_monochrome_fast(
    obj: &DefaultDicomObject,
    pi_str: Option<&str>,
) -> Result<Option<FastDecodeOutput>> {
    let ts = obj.meta().transfer_syntax.trim().trim_end_matches('\0');
    let is_native_le = ts == uids::EXPLICIT_VR_LITTLE_ENDIAN
        || ts == uids::IMPLICIT_VR_LITTLE_ENDIAN
        || ts == uids::DEFLATED_EXPLICIT_VR_LITTLE_ENDIAN;
    if !is_native_le {
        return Ok(None);
    }

    // Defer enhanced multi-frame functional groups or Modality LUT sequences to dicom-pixeldata.
    if obj
        .element_opt(tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE)
        .ok()
        .flatten()
        .is_some()
        || obj
            .element_opt(tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE)
            .ok()
            .flatten()
            .is_some()
        || obj
            .element_opt(tags::MODALITY_LUT_SEQUENCE)
            .ok()
            .flatten()
            .is_some()
    {
        return Ok(None);
    }

    let spp = extract_u16(obj, tags::SAMPLES_PER_PIXEL).unwrap_or(1);
    if spp != 1 {
        return Ok(None);
    }

    let pi = match pi_str {
        Some(s) => s.trim(),
        None => return Ok(None),
    };
    let invert_monochrome = if pi.eq_ignore_ascii_case("MONOCHROME2") {
        false
    } else if pi.eq_ignore_ascii_case("MONOCHROME1") {
        true
    } else {
        return Ok(None);
    };

    let width = match extract_u16(obj, tags::COLUMNS) {
        Some(c) if c > 0 => c as u32,
        _ => return Ok(None),
    };
    let height = match extract_u16(obj, tags::ROWS) {
        Some(r) if r > 0 => r as u32,
        _ => return Ok(None),
    };
    let expected_pixels = match (width as usize).checked_mul(height as usize) {
        Some(n) => n,
        None => bail!("DICOM image dimensions overflow usize"),
    };

    let bits_allocated = match extract_u16(obj, tags::BITS_ALLOCATED) {
        Some(b @ (8 | 16)) => b,
        _ => return Ok(None),
    };
    let bits_stored = extract_u16(obj, tags::BITS_STORED).unwrap_or(bits_allocated);
    if bits_stored == 0 || bits_stored > bits_allocated {
        bail!("Invalid BitsStored ({bits_stored}) for BitsAllocated ({bits_allocated})");
    }
    let high_bit = extract_u16(obj, tags::HIGH_BIT).unwrap_or(bits_stored - 1);
    if high_bit < bits_stored - 1 || high_bit >= bits_allocated {
        return Ok(None);
    }
    let bit_shift = (high_bit + 1) - bits_stored;

    let signed = match extract_u16(obj, tags::PIXEL_REPRESENTATION).unwrap_or(0) {
        0 => false,
        1 => true,
        _ => return Ok(None),
    };

    let slope = extract_first_f64(obj, tags::RESCALE_SLOPE).unwrap_or(1.0);
    let intercept = extract_first_f64(obj, tags::RESCALE_INTERCEPT).unwrap_or(0.0);
    if !slope.is_finite() || !intercept.is_finite() {
        return Ok(None);
    }

    let pixel_elem = match obj.element_opt(tags::PIXEL_DATA).ok().flatten() {
        Some(el) => el,
        None => return Ok(None),
    };

    let (pixels, min_val, max_val) = match pixel_elem.value() {
        Value::Primitive(PrimitiveValue::U8(bytes)) => match bits_allocated {
            8 => {
                if bytes.len() < expected_pixels {
                    return Ok(None);
                }
                convert_mono8_to_arc_f32(
                    &bytes[..expected_pixels],
                    bits_stored,
                    bit_shift,
                    signed,
                    slope,
                    intercept,
                )
            }
            16 => {
                let Some(needed) = expected_pixels.checked_mul(2) else {
                    bail!("DICOM image byte size overflow");
                };
                if bytes.len() < needed {
                    return Ok(None);
                }
                convert_mono16_le_bytes_to_arc_f32(
                    &bytes[..needed],
                    expected_pixels,
                    bits_stored,
                    bit_shift,
                    signed,
                    slope,
                    intercept,
                )
            }
            _ => return Ok(None),
        },
        Value::Primitive(PrimitiveValue::U16(words)) if bits_allocated == 16 => {
            if words.len() < expected_pixels {
                return Ok(None);
            }
            convert_mono16_words_to_arc_f32(
                &words[..expected_pixels],
                bits_stored,
                bit_shift,
                signed,
                slope,
                intercept,
            )
        }
        _ => return Ok(None),
    };

    Ok(Some((
        width,
        height,
        pixels,
        min_val,
        max_val,
        invert_monochrome,
    )))
}

#[inline]
fn alloc_arc_f32(len: usize) -> Arc<[f32]> {
    std::iter::repeat_n(0.0_f32, len).collect()
}

#[inline]
fn rescale_bounds_f32(raw_min: f64, raw_max: f64, slope: f64, intercept: f64) -> (f32, f32) {
    let a = (raw_min * slope + intercept) as f32;
    let b = (raw_max * slope + intercept) as f32;
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Returns `true` when `f32` arithmetic `x * slope_f32 + intercept_f32` is guaranteed
/// bit-for-bit identical to `(x as f64 * slope + intercept) as f32` for every 16-bit integer `x`.
#[inline]
fn can_use_exact_f32_rescale(slope: f64, intercept: f64) -> bool {
    let s32 = slope as f32;
    let i32 = intercept as f32;
    if (s32 as f64) != slope || (i32 as f64) != intercept {
        return false;
    }
    // When slope == 1.0 and intercept is an integer within exact 24-bit mantissa sum range,
    // `x as f32 + intercept_f32` has zero intermediate or final rounding error.
    if slope == 1.0 && intercept.fract() == 0.0 && intercept.abs() <= 8_000_000.0 {
        return true;
    }
    // Powers of two / small integer slopes with integer intercepts stay exact in f32 mantissa.
    slope.fract() == 0.0
        && slope.abs() <= 128.0
        && intercept.fract() == 0.0
        && intercept.abs() <= 4_000_000.0
}

fn convert_mono8_to_arc_f32(
    bytes: &[u8],
    bits_stored: u16,
    bit_shift: u16,
    signed: bool,
    slope: f64,
    intercept: f64,
) -> (Arc<[f32]>, f32, f32) {
    if bytes.is_empty() {
        return (Arc::from([]), 0.0, 0.0);
    }
    let mut arc = Arc::<[f32]>::new_uninit_slice(bytes.len());
    let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
    let exact_f32 = can_use_exact_f32_rescale(slope, intercept);
    let s32 = slope as f32;
    let i32_val = intercept as f32;
    let rshift = bit_shift.min(7);

    let (mn, mx) = if !signed {
        let mask: u8 = if bits_stored >= 8 {
            0xFF
        } else {
            ((1u16 << bits_stored) - 1) as u8
        };
        let mut raw_min = u8::MAX;
        let mut raw_max = u8::MIN;
        if exact_f32 && rshift == 0 {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = b & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = (b >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = (b >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }
        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    } else {
        let sign_shift = 8 - bits_stored.min(8);
        let mut raw_min = i8::MAX;
        let mut raw_max = i8::MIN;
        if exact_f32 && rshift == 0 {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = ((b << sign_shift) as i8) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = (((b >> rshift) << sign_shift) as i8) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                let v = (((b >> rshift) << sign_shift) as i8) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }
        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    };
    // SAFETY: `out.len() == bytes.len()`, so every `MaybeUninit<f32>` was initialized above.
    let arc = unsafe { arc.assume_init() };
    (arc, mn, mx)
}

fn convert_mono16_le_bytes_to_arc_f32(
    bytes: &[u8],
    expected_pixels: usize,
    bits_stored: u16,
    bit_shift: u16,
    signed: bool,
    slope: f64,
    intercept: f64,
) -> (Arc<[f32]>, f32, f32) {
    let expected_bytes = expected_pixels
        .checked_mul(2)
        .expect("pixel byte count overflow");
    assert_eq!(bytes.len(), expected_bytes);
    if expected_pixels == 0 {
        return (Arc::from([]), 0.0, 0.0);
    }
    let mut arc = Arc::<[f32]>::new_uninit_slice(expected_pixels);
    let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
    let exact_f32 = can_use_exact_f32_rescale(slope, intercept);
    let s32 = slope as f32;
    let i32_val = intercept as f32;
    let rshift = bit_shift.min(15);

    let (mn, mx) = if !signed {
        let mask: u16 = if bits_stored >= 16 {
            0xFFFF
        } else {
            ((1u32 << bits_stored) - 1) as u16
        };
        let mut raw_min = u16::MAX;
        let mut raw_max = u16::MIN;

        if exact_f32 && rshift == 0 && slope == 1.0 && mask == 0xFFFF {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) + i32_val);
            }
        } else if exact_f32 && rshift == 0 && slope == 1.0 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) + i32_val);
            }
        } else if exact_f32 && rshift == 0 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = (u16::from_le_bytes([chunk[0], chunk[1]]) >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = (u16::from_le_bytes([chunk[0], chunk[1]]) >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }

        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    } else {
        let sign_shift = 16 - bits_stored.min(16);
        let mut raw_min = i16::MAX;
        let mut raw_max = i16::MIN;

        if exact_f32 && rshift == 0 && sign_shift == 0 && slope == 1.0 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = i16::from_le_bytes([chunk[0], chunk[1]]);
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) + i32_val);
            }
        } else if exact_f32 && rshift == 0 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v = ((raw << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]) >> rshift;
                let v = ((raw << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]) >> rshift;
                let v = ((raw << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }

        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    };
    // SAFETY: `assert_eq!(bytes.len(), expected_bytes)` with `checked_mul(2)` guarantees every slot was written.
    let arc = unsafe { arc.assume_init() };
    (arc, mn, mx)
}

fn convert_mono16_ne_bytes_to_arc_f32(
    bytes: &[u8],
    expected_pixels: usize,
    bits_stored: u16,
    bit_shift: u16,
    signed: bool,
    slope: f64,
    intercept: f64,
) -> (Arc<[f32]>, f32, f32) {
    #[cfg(target_endian = "little")]
    {
        convert_mono16_le_bytes_to_arc_f32(
            bytes,
            expected_pixels,
            bits_stored,
            bit_shift,
            signed,
            slope,
            intercept,
        )
    }
    #[cfg(target_endian = "big")]
    {
        let expected_bytes = expected_pixels
            .checked_mul(2)
            .expect("pixel byte count overflow");
        assert_eq!(bytes.len(), expected_bytes);
        if expected_pixels == 0 {
            return (Arc::from([]), 0.0, 0.0);
        }
        let mut arc = Arc::<[f32]>::new_uninit_slice(expected_pixels);
        let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
        let rshift = bit_shift.min(15);
        let (mn, mx) = if !signed {
            let mask: u16 = if bits_stored >= 16 {
                0xFFFF
            } else {
                ((1u32 << bits_stored) - 1) as u16
            };
            let mut raw_min = u16::MAX;
            let mut raw_max = u16::MIN;
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = (u16::from_ne_bytes([chunk[0], chunk[1]]) >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
            rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
        } else {
            let sign_shift = 16 - bits_stored.min(16);
            let mut raw_min = i16::MAX;
            let mut raw_max = i16::MIN;
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let raw = u16::from_ne_bytes([chunk[0], chunk[1]]) >> rshift;
                let v = ((raw << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
            rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
        };
        // SAFETY: `assert_eq!(bytes.len(), expected_bytes)` guarantees every slot was written.
        let arc = unsafe { arc.assume_init() };
        (arc, mn, mx)
    }
}

fn convert_mono16_words_to_arc_f32(
    words: &[u16],
    bits_stored: u16,
    bit_shift: u16,
    signed: bool,
    slope: f64,
    intercept: f64,
) -> (Arc<[f32]>, f32, f32) {
    if words.is_empty() {
        return (Arc::from([]), 0.0, 0.0);
    }
    let mut arc = Arc::<[f32]>::new_uninit_slice(words.len());
    let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
    let exact_f32 = can_use_exact_f32_rescale(slope, intercept);
    let s32 = slope as f32;
    let i32_val = intercept as f32;
    let rshift = bit_shift.min(15);

    let (mn, mx) = if !signed {
        let mask: u16 = if bits_stored >= 16 {
            0xFFFF
        } else {
            ((1u32 << bits_stored) - 1) as u16
        };
        let mut raw_min = u16::MAX;
        let mut raw_max = u16::MIN;
        if exact_f32 && rshift == 0 {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = w & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = (w >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = (w >> rshift) & mask;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }
        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    } else {
        let sign_shift = 16 - bits_stored.min(16);
        let mut raw_min = i16::MAX;
        let mut raw_max = i16::MIN;
        if exact_f32 && rshift == 0 {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = ((w << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else if exact_f32 {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = (((w >> rshift) << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write((v as f32) * s32 + i32_val);
            }
        } else {
            for (dst, &w) in out.iter_mut().zip(words.iter()) {
                let v = (((w >> rshift) << sign_shift) as i16) >> sign_shift;
                raw_min = raw_min.min(v);
                raw_max = raw_max.max(v);
                dst.write(((v as f64) * slope + intercept) as f32);
            }
        }
        rescale_bounds_f32(raw_min as f64, raw_max as f64, slope, intercept)
    };
    // SAFETY: `out.len() == words.len()`, so every `MaybeUninit<f32>` was initialized above.
    let arc = unsafe { arc.assume_init() };
    (arc, mn, mx)
}

fn extract_frame0_f32(
    decoded: &DecodedPixelData<'_>,
    expected_pixels: usize,
) -> Result<(Arc<[f32]>, f32, f32)> {
    match decoded.samples_per_pixel() {
        1 => extract_monochrome_frame0(decoded, expected_pixels),
        3 => {
            let pixels = extract_color_luminance_frame0(decoded, expected_pixels)?;
            let (mn, mx) = compute_min_max(&pixels);
            Ok((Arc::from(pixels), mn, mx))
        }
        spp => bail!("Unsupported SamplesPerPixel: {spp}"),
    }
}

fn extract_monochrome_frame0(
    decoded: &DecodedPixelData<'_>,
    expected_pixels: usize,
) -> Result<(Arc<[f32]>, f32, f32)> {
    match decoded.bits_allocated() {
        1 => {
            let raw = decoded
                .frame_data(0)
                .context("Failed to read 1-bit frame 0 data")?;
            let rescale = decoded
                .rescale()
                .ok()
                .and_then(|r| r.first())
                .copied();
            let (slope, intercept) = match rescale {
                Some(r) => (r.slope as f32, r.intercept as f32),
                None => (1.0, 0.0),
            };
            let mut arc = alloc_arc_f32(expected_pixels);
            let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
            for (i, dst) in out.iter_mut().enumerate() {
                let byte = raw.get(i / 8).copied().unwrap_or(0);
                let bit = (byte >> (i % 8)) & 1;
                *dst = bit as f32 * slope + intercept;
            }
            let (mn, mx) = compute_min_max(&arc);
            Ok((arc, mn, mx))
        }
        bits @ (8 | 16) => {
            if decoded.bits_stored() == 0 || decoded.bits_stored() > decoded.bits_allocated() {
                bail!(
                    "Invalid BitsStored ({}) for BitsAllocated ({})",
                    decoded.bits_stored(),
                    decoded.bits_allocated()
                );
            }

            // Direct single-pass conversion from native-endian frame 0 bytes avoids
            // dicom-pixeldata's per-slice LUT allocation and nested global rayon par_iter,
            // while properly honoring non-default HighBit (e.g. MSB-aligned 12-bit in 16-bit).
            let is_mono = matches!(
                decoded.photometric_interpretation(),
                PhotometricInterpretation::Monochrome1 | PhotometricInterpretation::Monochrome2
            );
            let high_bit = decoded.high_bit();
            let high_bit_valid =
                high_bit >= decoded.bits_stored() - 1 && high_bit < decoded.bits_allocated();
            if is_mono && high_bit_valid {
                let bit_shift = (high_bit + 1) - decoded.bits_stored();
                if let (Ok(raw), Ok(rescale_list)) = (decoded.frame_data(0), decoded.rescale()) {
                    let (slope, intercept) = rescale_list
                        .first()
                        .map(|r| (r.slope, r.intercept))
                        .unwrap_or((1.0, 0.0));
                    if slope.is_finite() && intercept.is_finite() {
                        let signed =
                            decoded.pixel_representation() == PixelRepresentation::Signed;
                        if bits == 8 && raw.len() >= expected_pixels {
                            return Ok(convert_mono8_to_arc_f32(
                                &raw[..expected_pixels],
                                decoded.bits_stored(),
                                bit_shift,
                                signed,
                                slope,
                                intercept,
                            ));
                        }
                        if bits == 16 {
                            let Some(needed) = expected_pixels.checked_mul(2) else {
                                bail!("DICOM image byte size overflow");
                            };
                            if raw.len() >= needed {
                                return Ok(convert_mono16_ne_bytes_to_arc_f32(
                                    &raw[..needed],
                                    expected_pixels,
                                    decoded.bits_stored(),
                                    bit_shift,
                                    signed,
                                    slope,
                                    intercept,
                                ));
                            }
                        }
                    }
                }
            }

            let pixels = decoded
                .to_vec_frame::<f32>(0)
                .context("Failed to convert monochrome frame 0 to f32")?;
            let (mn, mx) = compute_min_max(&pixels);
            Ok((Arc::from(pixels), mn, mx))
        }
        bits => bail!("Unsupported BitsAllocated for monochrome pixel data: {bits}"),
    }
}

fn extract_color_luminance_frame0(
    decoded: &DecodedPixelData<'_>,
    expected_pixels: usize,
) -> Result<Vec<f32>> {
    let raw = decoded
        .frame_data(0)
        .context("Failed to read color frame 0 data")?;
    let is_ybr = matches!(
        decoded.photometric_interpretation(),
        PhotometricInterpretation::YbrFull | PhotometricInterpretation::YbrFull422
    );

    match decoded.bits_allocated() {
        8 => {
            let needed = expected_pixels
                .checked_mul(3)
                .context("RGB buffer size overflow")?;
            if raw.len() < needed {
                bail!("Truncated 8-bit RGB frame 0: expected {needed} bytes, got {}", raw.len());
            }
            let mut out = Vec::with_capacity(expected_pixels);
            for i in 0..expected_pixels {
                let (c0, c1, c2) = match decoded.planar_configuration() {
                    PlanarConfiguration::Standard => {
                        let base = i * 3;
                        (raw[base] as f32, raw[base + 1] as f32, raw[base + 2] as f32)
                    }
                    PlanarConfiguration::PixelFirst => (
                        raw[i] as f32,
                        raw[expected_pixels + i] as f32,
                        raw[2 * expected_pixels + i] as f32,
                    ),
                };
                let (r, g, b) = if is_ybr {
                    ybr_to_rgb(c0, c1, c2, 128.0)
                } else {
                    (c0, c1, c2)
                };
                out.push(0.299 * r + 0.587 * g + 0.114 * b);
            }
            Ok(out)
        }
        16 => {
            let needed_samples = expected_pixels
                .checked_mul(3)
                .context("RGB16 buffer size overflow")?;
            let needed_bytes = needed_samples
                .checked_mul(2)
                .context("RGB16 byte size overflow")?;
            if raw.len() < needed_bytes {
                bail!(
                    "Truncated 16-bit RGB frame 0: expected {needed_bytes} bytes, got {}",
                    raw.len()
                );
            }
            let read_u16 = |idx: usize| -> f32 {
                let off = idx * 2;
                u16::from_ne_bytes([raw[off], raw[off + 1]]) as f32
            };
            let mut out = Vec::with_capacity(expected_pixels);
            for i in 0..expected_pixels {
                let (c0, c1, c2) = match decoded.planar_configuration() {
                    PlanarConfiguration::Standard => {
                        let base = i * 3;
                        (read_u16(base), read_u16(base + 1), read_u16(base + 2))
                    }
                    PlanarConfiguration::PixelFirst => (
                        read_u16(i),
                        read_u16(expected_pixels + i),
                        read_u16(2 * expected_pixels + i),
                    ),
                };
                let (r, g, b) = if is_ybr {
                    ybr_to_rgb(c0, c1, c2, 32768.0)
                } else {
                    (c0, c1, c2)
                };
                out.push(0.299 * r + 0.587 * g + 0.114 * b);
            }
            Ok(out)
        }
        bits => bail!("Unsupported BitsAllocated for color pixel data: {bits}"),
    }
}

#[inline]
fn ybr_to_rgb(y: f32, cb: f32, cr: f32, half: f32) -> (f32, f32, f32) {
    let cb = cb - half;
    let cr = cr - half;
    let r = y + 1.402 * cr;
    let g = y - 0.344136 * cb - 0.714136 * cr;
    let b = y + 1.772 * cb;
    (r, g, b)
}

fn compute_min_max(pixels: &[f32]) -> (f32, f32) {
    if pixels.is_empty() {
        return (0.0, 0.0);
    }

    // 4-lane unrolled f32::min / f32::max compiles to branchless NEON fminnm / fmaxnm
    // (or x86 minps/maxps) while ignoring NaNs. Only fall back to the scalar is_finite
    // scan if an actual ±Infinity was encountered.
    let mut mn = [f32::INFINITY; 4];
    let mut mx = [f32::NEG_INFINITY; 4];

    let chunks = pixels.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        mn[0] = mn[0].min(c[0]);
        mx[0] = mx[0].max(c[0]);
        mn[1] = mn[1].min(c[1]);
        mx[1] = mx[1].max(c[1]);
        mn[2] = mn[2].min(c[2]);
        mx[2] = mx[2].max(c[2]);
        mn[3] = mn[3].min(c[3]);
        mx[3] = mx[3].max(c[3]);
    }

    let mut min_val = mn[0].min(mn[1]).min(mn[2].min(mn[3]));
    let mut max_val = mx[0].max(mx[1]).max(mx[2].max(mx[3]));
    for &p in rem {
        min_val = min_val.min(p);
        max_val = max_val.max(p);
    }

    if min_val.is_finite() && max_val.is_finite() {
        return (min_val, max_val);
    }

    // Fallback when pixels contain ±Infinity or are all NaN.
    let mut s_min = f32::INFINITY;
    let mut s_max = f32::NEG_INFINITY;
    for &p in pixels {
        if p.is_finite() {
            if p < s_min {
                s_min = p;
            }
            if p > s_max {
                s_max = p;
            }
        }
    }
    if s_min.is_finite() && s_max.is_finite() {
        (s_min, s_max)
    } else {
        (0.0, 0.0)
    }
}

fn extract_u16(obj: &InMemDicomObject, tag: Tag) -> Option<u16> {
    let elem = obj.element_opt(tag).ok().flatten()?;
    if let Ok(val) = elem.to_int::<u16>() {
        return Some(val);
    }
    let s = elem.to_str().ok()?;
    s.split('\\')
        .next()
        .and_then(|part| part.trim().trim_end_matches('\0').trim().parse::<u16>().ok())
}

fn extract_first_f64(obj: &InMemDicomObject, tag: Tag) -> Option<f64> {
    let elem = obj.element_opt(tag).ok().flatten()?;
    if let Ok(s) = elem.to_str() {
        for part in s.split('\\') {
            let trimmed = part.trim().trim_end_matches('\0').trim();
            if let Ok(val) = trimmed.parse::<f64>() {
                if val.is_finite() {
                    return Some(val);
                }
            }
        }
    }
    elem.to_float64().ok().filter(|v| v.is_finite())
}

fn extract_string(obj: &InMemDicomObject, tag: Tag) -> Option<String> {
    let elem = obj.element_opt(tag).ok().flatten()?;
    let s = elem.to_str().ok()?;
    let trimmed = s.trim().trim_end_matches('\0').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_first_f32(obj: &InMemDicomObject, tag: Tag) -> Option<f32> {
    let elem = obj.element_opt(tag).ok().flatten()?;
    if let Ok(s) = elem.to_str() {
        for part in s.split('\\') {
            let trimmed = part.trim().trim_end_matches('\0').trim();
            if let Ok(val) = trimmed.parse::<f32>() {
                if val.is_finite() {
                    return Some(val);
                }
            }
        }
    }
    elem.to_float32().ok().filter(|v| v.is_finite())
}

fn extract_i32(obj: &InMemDicomObject, tag: Tag) -> Option<i32> {
    let elem = obj.element_opt(tag).ok().flatten()?;
    if let Ok(val) = elem.to_int::<i32>() {
        return Some(val);
    }
    let s = elem.to_str().ok()?;
    s.split('\\')
        .next()
        .and_then(|part| part.trim().trim_end_matches('\0').trim().parse::<i32>().ok())
}

fn extract_pixel_spacing(obj: &InMemDicomObject) -> Option<[f32; 2]> {
    let elem = obj.element_opt(tags::PIXEL_SPACING).ok().flatten()?;
    let s = elem.to_str().ok()?;
    let mut parts = s
        .split('\\')
        .filter_map(|p| p.trim().trim_end_matches('\0').trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let row = parts.next()?;
    let col = parts.next()?;
    Some([row, col])
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::{tags, uids};
    use dicom_object::{FileMetaTableBuilder, InMemDicomObject};

    pub fn build_ct_i16_bytes(
        cols: u16,
        rows: u16,
        raw_pixels: &[i16],
        slope: &str,
        intercept: &str,
        window_width: Option<&str>,
        window_center: Option<&str>,
        photometric: &str,
        instance_number: i32,
        slice_location: f32,
    ) -> Vec<u8> {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj.put(DataElement::new(
            tags::SOP_CLASS_UID,
            VR::UI,
            uids::CT_IMAGE_STORAGE,
        ));
        obj.put(DataElement::new(
            tags::SOP_INSTANCE_UID,
            VR::UI,
            format!("1.2.826.0.1.3680043.10.5432.{instance_number}"),
        ));
        obj.put(DataElement::new(
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            "1.2.826.0.1.3680043.10.5432.1",
        ));
        obj.put(DataElement::new(
            tags::STUDY_INSTANCE_UID,
            VR::UI,
            "1.2.826.0.1.3680043.10.5432",
        ));
        obj.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            instance_number.to_string(),
        ));
        obj.put(DataElement::new(
            tags::SLICE_LOCATION,
            VR::DS,
            format!("{slice_location:.2}"),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_SPACING,
            VR::DS,
            "0.75\\0.80",
        ));
        obj.put(DataElement::new(
            tags::SAMPLES_PER_PIXEL,
            VR::US,
            PrimitiveValue::from(1_u16),
        ));
        obj.put(DataElement::new(
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            photometric,
        ));
        obj.put(DataElement::new(
            tags::ROWS,
            VR::US,
            PrimitiveValue::from(rows),
        ));
        obj.put(DataElement::new(
            tags::COLUMNS,
            VR::US,
            PrimitiveValue::from(cols),
        ));
        obj.put(DataElement::new(
            tags::BITS_ALLOCATED,
            VR::US,
            PrimitiveValue::from(16_u16),
        ));
        obj.put(DataElement::new(
            tags::BITS_STORED,
            VR::US,
            PrimitiveValue::from(16_u16),
        ));
        obj.put(DataElement::new(
            tags::HIGH_BIT,
            VR::US,
            PrimitiveValue::from(15_u16),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            PrimitiveValue::from(1_u16),
        ));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, slope));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, intercept));
        if let Some(ww) = window_width {
            obj.put(DataElement::new(tags::WINDOW_WIDTH, VR::DS, ww));
        }
        if let Some(wc) = window_center {
            obj.put(DataElement::new(tags::WINDOW_CENTER, VR::DS, wc));
        }

        let mut pixel_bytes = Vec::with_capacity(raw_pixels.len() * 2);
        for &v in raw_pixels {
            pixel_bytes.extend_from_slice(&v.to_le_bytes());
        }
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::from(pixel_bytes),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid(format!(
                "1.2.826.0.1.3680043.10.5432.{instance_number}"
            ));

        let file_obj = obj.with_meta(meta).expect("valid file dicom object");
        let mut out = Vec::new();
        file_obj
            .write_all(&mut out)
            .expect("serialize synthetic DICOM");
        out
    }

    pub fn build_rgb8_bytes(
        cols: u16,
        rows: u16,
        rgb: &[u8],
        planar_configuration: u16,
    ) -> Vec<u8> {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "US"));
        obj.put(DataElement::new(
            tags::SOP_CLASS_UID,
            VR::UI,
            uids::SECONDARY_CAPTURE_IMAGE_STORAGE,
        ));
        obj.put(DataElement::new(
            tags::SOP_INSTANCE_UID,
            VR::UI,
            "1.2.826.0.1.3680043.10.9999.1",
        ));
        obj.put(DataElement::new(
            tags::SAMPLES_PER_PIXEL,
            VR::US,
            PrimitiveValue::from(3_u16),
        ));
        obj.put(DataElement::new(
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            "RGB",
        ));
        obj.put(DataElement::new(
            tags::PLANAR_CONFIGURATION,
            VR::US,
            PrimitiveValue::from(planar_configuration),
        ));
        obj.put(DataElement::new(
            tags::ROWS,
            VR::US,
            PrimitiveValue::from(rows),
        ));
        obj.put(DataElement::new(
            tags::COLUMNS,
            VR::US,
            PrimitiveValue::from(cols),
        ));
        obj.put(DataElement::new(
            tags::BITS_ALLOCATED,
            VR::US,
            PrimitiveValue::from(8_u16),
        ));
        obj.put(DataElement::new(
            tags::BITS_STORED,
            VR::US,
            PrimitiveValue::from(8_u16),
        ));
        obj.put(DataElement::new(
            tags::HIGH_BIT,
            VR::US,
            PrimitiveValue::from(7_u16),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            PrimitiveValue::from(0_u16),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            PrimitiveValue::from(rgb.to_vec()),
        ));

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::SECONDARY_CAPTURE_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.826.0.1.3680043.10.9999.1");

        let file_obj = obj.with_meta(meta).expect("valid file dicom object");
        let mut out = Vec::new();
        file_obj
            .write_all(&mut out)
            .expect("serialize synthetic RGB DICOM");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{build_ct_i16_bytes, build_rgb8_bytes};
    use super::*;

    #[test]
    fn decodes_signed_ct_with_single_rescale_and_window_level() {
        // Raw values: -100, 0, 500, 1000
        // With slope=2.0, intercept=-1024.0 -> HU: -1224, -1024, -24, 976
        // Verifies RescaleSlope/Intercept are applied ONCE (not twice!).
        let raw_pixels = [-100_i16, 0, 500, 1000];
        let bytes = build_ct_i16_bytes(
            2,
            2,
            &raw_pixels,
            "2.0",
            "-1024.0",
            Some("400\\1500"),
            Some("40\\-600"),
            "MONOCHROME2",
            7,
            12.5,
        );

        let slice = decode_dicom_bytes(&bytes).expect("decode should succeed");
        assert_eq!(slice.width, 2);
        assert_eq!(slice.height, 2);
        assert_eq!(slice.pixels.as_ref(), &[-1224.0, -1024.0, -24.0, 976.0]);
        assert_eq!(slice.min_val, -1224.0);
        assert_eq!(slice.max_val, 976.0);
        assert_eq!(slice.default_window_width, 400.0);
        assert_eq!(slice.default_window_level, 40.0);
        assert!(!slice.invert_monochrome);
        assert_eq!(slice.modality, "CT");
        assert_eq!(slice.instance_number, 7);
        assert_eq!(slice.slice_location, Some(12.5));
        assert_eq!(slice.pixel_spacing, Some([0.75, 0.80]));
    }

    #[test]
    fn sets_invert_flag_for_monochrome1() {
        let bytes = build_ct_i16_bytes(
            2,
            1,
            &[10_i16, 20],
            "1.0",
            "0.0",
            Some("50"),
            Some("15"),
            "MONOCHROME1",
            1,
            0.0,
        );

        let slice = decode_dicom_bytes(&bytes).expect("decode should succeed");
        assert!(slice.invert_monochrome);
        assert_eq!(slice.pixels.as_ref(), &[10.0, 20.0]);
    }

    #[test]
    fn falls_back_to_minmax_window_when_missing_or_invalid() {
        let bytes_missing = build_ct_i16_bytes(
            2,
            1,
            &[0_i16, 1000],
            "1.0",
            "-100.0",
            None,
            None,
            "MONOCHROME2",
            2,
            1.0,
        );
        let slice_missing = decode_dicom_bytes(&bytes_missing).expect("decode should succeed");
        assert_eq!(slice_missing.min_val, -100.0);
        assert_eq!(slice_missing.max_val, 900.0);
        assert_eq!(slice_missing.default_window_width, 1000.0);
        assert_eq!(slice_missing.default_window_level, 400.0);

        let bytes_zero_ww = build_ct_i16_bytes(
            2,
            1,
            &[50_i16, 50],
            "1.0",
            "0.0",
            Some("0"),
            Some("50"),
            "MONOCHROME2",
            3,
            2.0,
        );
        let slice_zero = decode_dicom_bytes(&bytes_zero_ww).expect("decode should succeed");
        assert_eq!(slice_zero.default_window_width, 1.0);
        assert_eq!(slice_zero.default_window_level, 50.0);
    }

    #[test]
    fn decodes_rgb_interleaved_and_planar_to_luminance() {
        // Pure red (255,0,0) and pure green (0,255,0)
        let interleaved = [255_u8, 0, 0, 0, 255, 0];
        let bytes_std = build_rgb8_bytes(2, 1, &interleaved, 0);
        let s_std = decode_dicom_bytes(&bytes_std).expect("interleaved RGB decode");
        assert!(!s_std.invert_monochrome);
        assert!((s_std.pixels[0] - 0.299 * 255.0).abs() < 1e-3);
        assert!((s_std.pixels[1] - 0.587 * 255.0).abs() < 1e-3);

        // Planar: R=[255,0], G=[0,255], B=[0,0]
        let planar = [255_u8, 0, 0, 255, 0, 0];
        let bytes_planar = build_rgb8_bytes(2, 1, &planar, 1);
        let s_planar = decode_dicom_bytes(&bytes_planar).expect("planar RGB decode");
        assert!((s_planar.pixels[0] - s_std.pixels[0]).abs() < 1e-4);
        assert!((s_planar.pixels[1] - s_std.pixels[1]).abs() < 1e-4);
    }

    #[test]
    fn decode_dicom_file_reads_from_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("slice.dcm");
        let bytes = build_ct_i16_bytes(
            2,
            2,
            &[0_i16, 100, 200, 300],
            "1.0",
            "-1024.0",
            Some("400"),
            Some("40"),
            "MONOCHROME2",
            4,
            5.0,
        );
        std::fs::write(&path, bytes).expect("write temp dcm");

        let slice = decode_dicom_file(&path).expect("decode from file");
        assert_eq!(slice.pixels.as_ref(), &[-1024.0, -924.0, -824.0, -724.0]);
    }

    #[test]
    fn fast_path_masks_12bit_unsigned_and_sign_extends_12bit_signed() {
        use dicom_core::{DataElement, VR};
        use dicom_object::FileMetaTableBuilder;

        // Unsigned 12-bit with dirty upper bits (bits 12..15 set -> must be masked off!)
        let mut raw_u12 = Vec::new();
        for px in [0xF000_u16, 0xA064_u16, 0xFFFF_u16, 0x0400_u16] {
            raw_u12.extend_from_slice(&px.to_le_bytes());
        }
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.12.1"));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "1"));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "-1024"));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_u12)));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.12.1");
        let mut bytes = Vec::new();
        obj.with_meta(meta).unwrap().write_all(&mut bytes).unwrap();

        let s = decode_dicom_bytes(&bytes).expect("12-bit unsigned decode");
        // Masked values: 0, 100, 4095, 1024 -> HU: -1024, -924, 3071, 0
        assert_eq!(s.pixels.as_ref(), &[-1024.0, -924.0, 3071.0, 0.0]);
        assert_eq!(s.min_val, -1024.0);
        assert_eq!(s.max_val, 3071.0);

        // Signed 12-bit: 0x0FFF = -1, 0x0800 = -2048, 0x07FF = +2047, 0x0000 = 0
        let mut raw_s12 = Vec::new();
        for px in [0x0FFF_u16, 0x0800_u16, 0x07FF_u16, 0x0000_u16] {
            raw_s12.extend_from_slice(&px.to_le_bytes());
        }
        let mut obj2 = InMemDicomObject::new_empty();
        obj2.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj2.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE));
        obj2.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.12.2"));
        obj2.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj2.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj2.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj2.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj2.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj2.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj2.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
        obj2.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(1u16)));
        obj2.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "-0.5"));
        obj2.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "10.0"));
        obj2.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_s12)));
        let meta2 = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.12.2");
        let mut bytes2 = Vec::new();
        obj2.with_meta(meta2).unwrap().write_all(&mut bytes2).unwrap();

        let s2 = decode_dicom_bytes(&bytes2).expect("12-bit signed negative-slope decode");
        // -1 * -0.5 + 10 = 10.5, -2048 * -0.5 + 10 = 1034.0, 2047 * -0.5 + 10 = -1013.5, 0 -> 10.0
        assert_eq!(s2.pixels.as_ref(), &[10.5, 1034.0, -1013.5, 10.0]);
        assert_eq!(s2.min_val, -1013.5);
        assert_eq!(s2.max_val, 1034.0);
    }

    #[test]
    fn compute_min_max_handles_empty_nan_and_infinities() {
        assert_eq!(compute_min_max(&[]), (0.0, 0.0));
        assert_eq!(compute_min_max(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), (0.0, 0.0));
        assert_eq!(
            compute_min_max(&[f32::NAN, -5.0, f32::INFINITY, 12.5, f32::NEG_INFINITY, 3.0]),
            (-5.0, 12.5)
        );
        assert_eq!(compute_min_max(&[1.0, 2.0, 3.0, 4.0, 5.0]), (1.0, 5.0));
    }

    #[test]
    fn zero_copy_fast_path_matches_dicom_pixeldata_on_implicit_vr_and_8bit_and_fractional() {
        use dicom_core::{DataElement, VR};
        use dicom_object::FileMetaTableBuilder;

        // 1. Implicit VR Little Endian + fractional slope/intercept (PET-like)
        let mut raw_u16 = Vec::new();
        for px in [0_u16, 17, 1024, 4095] {
            raw_u16.extend_from_slice(&px.to_le_bytes());
        }
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "PT"));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::POSITRON_EMISSION_TOMOGRAPHY_IMAGE_STORAGE));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.88.1"));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "0.37123"));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "-12.5"));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_u16)));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::IMPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::POSITRON_EMISSION_TOMOGRAPHY_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.88.1");
        let mut bytes = Vec::new();
        obj.with_meta(meta).unwrap().write_all(&mut bytes).unwrap();

        let fast = try_decode_part10_zero_copy(&bytes)
            .expect("zero-copy should not error")
            .expect("Implicit VR LE should take zero-copy fast path");
        let ref_obj: DefaultDicomObject = dicom_object::from_reader(Cursor::new(bytes.as_slice())).unwrap();
        let ref_px = ref_obj.decode_pixel_data().unwrap().to_vec_frame::<f32>(0).unwrap();
        assert_eq!(fast.pixels.as_ref(), ref_px.as_slice());

        // 2. 8-bit unsigned monochrome Explicit VR LE
        let mut obj8 = InMemDicomObject::new_empty();
        obj8.put(DataElement::new(tags::MODALITY, VR::CS, "CR"));
        obj8.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE));
        obj8.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.88.2"));
        obj8.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj8.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME1"));
        obj8.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj8.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj8.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(8u16)));
        obj8.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(8u16)));
        obj8.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(7u16)));
        obj8.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj8.put(DataElement::new(tags::PIXEL_DATA, VR::OB, PrimitiveValue::from(vec![0u8, 64, 128, 255])));
        let meta8 = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.88.2");
        let mut bytes8 = Vec::new();
        obj8.with_meta(meta8).unwrap().write_all(&mut bytes8).unwrap();

        let fast8 = decode_dicom_bytes(&bytes8).expect("8-bit decode");
        assert!(fast8.invert_monochrome);
        assert_eq!(fast8.pixels.as_ref(), &[0.0, 64.0, 128.0, 255.0]);
        assert_eq!((fast8.min_val, fast8.max_val), (0.0, 255.0));

        // 3. Truncated pixel data must return Err (never panic or read out of bounds)
        let truncated = &bytes[..bytes.len() - 4];
        assert!(decode_dicom_bytes(truncated).is_err());
    }

    #[test]
    fn msb_aligned_12bit_high_bit_15_decodes_exact_values() {
        use dicom_core::{DataElement, VR};
        use dicom_object::FileMetaTableBuilder;

        // 12-bit unsigned stored in bits 4..=15 (HighBit=15), with noise in unused bits 0..=3:
        // true values: 100 (0x064), 200 (0x0C8), 4095 (0xFFF), 0 (0x000)
        let mut raw_msb = Vec::new();
        for px in [
            (100_u16 << 4) | 0x3,
            (200_u16 << 4) | 0xF,
            (4095_u16 << 4) | 0x0,
            (0_u16 << 4) | 0xF,
        ] {
            raw_msb.extend_from_slice(&px.to_le_bytes());
        }
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.15.1"));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "1"));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "-1024"));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_msb)));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.15.1");
        let mut bytes = Vec::new();
        obj.with_meta(meta).unwrap().write_all(&mut bytes).unwrap();

        let s = decode_dicom_bytes(&bytes).expect("MSB-aligned 12-bit decode");
        assert_eq!(s.pixels.as_ref(), &[-924.0, -824.0, 3071.0, -1024.0]);
        assert_eq!((s.min_val, s.max_val), (-1024.0, 3071.0));
    }

    #[test]
    fn zero_copy_fast_path_handles_undefined_length_sq_in_hospital_dicom() {
        use dicom_core::value::DataSetSequence;
        use dicom_core::{DataElement, VR};
        use dicom_object::FileMetaTableBuilder;

        let mut item = InMemDicomObject::new_empty();
        item.put(DataElement::new(
            tags::REFERENCED_SOP_CLASS_UID,
            VR::UI,
            uids::CT_IMAGE_STORAGE,
        ));
        item.put(DataElement::new(
            tags::REFERENCED_SOP_INSTANCE_UID,
            VR::UI,
            "1.2.3.99.0",
        ));

        let mut raw_px = Vec::new();
        for px in [100_i16, 200, 300, 400] {
            raw_px.extend_from_slice(&px.to_le_bytes());
        }

        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.99.1"));
        obj.put(DataElement::new(
            tags::REFERENCED_IMAGE_SEQUENCE,
            VR::SQ,
            DataSetSequence::from(vec![item]),
        ));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "1"));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "-1024"));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_px)));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.99.1");
        let mut bytes = Vec::new();
        obj.with_meta(meta).unwrap().write_all(&mut bytes).unwrap();

        let fast = try_decode_part10_zero_copy(&bytes)
            .expect("zero-copy should not error")
            .expect("Explicit VR LE with undefined-length SQ must stay on zero-copy fast path");
        assert_eq!(fast.pixels.as_ref(), &[-924.0, -824.0, -724.0, -624.0]);
    }

    #[test]
    fn zero_copy_fast_path_falls_back_on_non_utf8_modality_and_invalid_vr() {
        let mut bytes = build_ct_i16_bytes(
            2,
            2,
            &[10_i16, 20, 30, 40],
            "1.0",
            "0.0",
            Some("100"),
            Some("25"),
            "MONOCHROME2",
            1,
            0.0,
        );
        // Replace "CT" bytes in (0008,0060) with non-UTF8 Latin-1 bytes [0xC9, 0x20]
        let tag_pos = bytes
            .windows(6)
            .position(|w| w == [0x08, 0x00, 0x60, 0x00, b'C', b'S'])
            .expect("find Modality tag");
        bytes[tag_pos + 8] = 0xC9;
        bytes[tag_pos + 9] = b' ';

        assert!(
            try_decode_part10_zero_copy(&bytes)
                .expect("should not hard-error")
                .is_none(),
            "non-UTF8 Modality must fall back to dicom-object instead of silently returning empty string"
        );

        // Corrupt Explicit VR bytes to [0x00, 0x00] -> must fall back cleanly instead of misparsing length
        let mut bad_vr = build_ct_i16_bytes(
            2,
            2,
            &[10_i16, 20, 30, 40],
            "1.0",
            "0.0",
            None,
            None,
            "MONOCHROME2",
            1,
            0.0,
        );
        let mod_pos = bad_vr
            .windows(6)
            .position(|w| w == [0x08, 0x00, 0x60, 0x00, b'C', b'S'])
            .expect("find Modality tag");
        bad_vr[mod_pos + 4] = 0x00;
        bad_vr[mod_pos + 5] = 0x00;
        assert!(
            try_decode_part10_zero_copy(&bad_vr)
                .expect("should not hard-error")
                .is_none(),
            "corrupted Explicit VR must return Ok(None)"
        );
    }

    #[test]
    fn msb_aligned_12bit_signed_and_big_endian_and_rle_compressed_decode_accurately() {
        use dicom_core::value::{DataSetSequence, PixelFragmentSequence};
        use dicom_core::{DataElement, VR};
        use dicom_object::FileMetaTableBuilder;

        // 1. Signed 12-bit MSB-aligned (HighBit=15):
        // -1 (0xFFF << 4 = 0xFFF0), -2048 (0x800 << 4 = 0x8000), +2047 (0x7FF << 4 = 0x7FF0), 0
        let mut raw_s12_msb = Vec::new();
        for px in [0xFFF5_u16, 0x800A_u16, 0x7FF1_u16, 0x000F_u16] {
            raw_s12_msb.extend_from_slice(&px.to_le_bytes());
        }
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.15.2"));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "1.0"));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "0.0"));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::from(raw_s12_msb)));
        let meta = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.15.2");
        let mut bytes = Vec::new();
        obj.with_meta(meta).unwrap().write_all(&mut bytes).unwrap();
        let s = decode_dicom_bytes(&bytes).expect("signed MSB-aligned 12-bit decode");
        assert_eq!(s.pixels.as_ref(), &[-1.0, -2048.0, 2047.0, 0.0]);

        // 2. Explicit VR Big Endian falls back cleanly and decodes exact values
        let mut obj_be = InMemDicomObject::new_empty();
        obj_be.put(DataElement::new(tags::MODALITY, VR::CS, "MR"));
        obj_be.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::MR_IMAGE_STORAGE));
        obj_be.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.15.3"));
        obj_be.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj_be.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj_be.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj_be.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj_be.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj_be.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(16u16)));
        obj_be.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16)));
        obj_be.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj_be.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16([10u16, 256, 1024, 4095].into_iter().collect()),
        ));
        let meta_be = FileMetaTableBuilder::new()
            .transfer_syntax("1.2.840.10008.1.2.2")
            .media_storage_sop_class_uid(uids::MR_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.15.3");
        let mut bytes_be = Vec::new();
        obj_be.with_meta(meta_be).unwrap().write_all(&mut bytes_be).unwrap();
        assert!(try_decode_part10_zero_copy(&bytes_be).unwrap().is_none());
        let s_be = decode_dicom_bytes(&bytes_be).expect("Big Endian decode");
        assert_eq!(s_be.pixels.as_ref(), &[10.0, 256.0, 1024.0, 4095.0]);

        // 3. RLE Lossless compressed monochrome 8-bit frame (2x2 = [10, 20, 30, 40])
        // DICOM RLE header: 64 bytes (1 segment at offset 64), followed by literal run [3, 10, 20, 30, 40, 0]
        let mut rle = vec![0u8; 64];
        rle[0..4].copy_from_slice(&1u32.to_le_bytes()); // num_segments = 1
        rle[4..8].copy_from_slice(&64u32.to_le_bytes()); // segment 0 offset = 64
        rle.extend_from_slice(&[3u8, 10, 20, 30, 40, 0]); // literal 4 bytes + even pad
        let mut obj_rle = InMemDicomObject::new_empty();
        obj_rle.put(DataElement::new(tags::MODALITY, VR::CS, "CR"));
        obj_rle.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE));
        obj_rle.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.15.4"));
        obj_rle.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj_rle.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj_rle.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj_rle.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj_rle.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(8u16)));
        obj_rle.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(8u16)));
        obj_rle.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(7u16)));
        obj_rle.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj_rle.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, "2.0"));
        obj_rle.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, "-5.0"));
        obj_rle.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            Value::PixelSequence(PixelFragmentSequence::new(vec![], vec![rle])),
        ));
        let meta_rle = FileMetaTableBuilder::new()
            .transfer_syntax(uids::RLE_LOSSLESS)
            .media_storage_sop_class_uid(uids::COMPUTED_RADIOGRAPHY_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.15.4");
        let mut bytes_rle = Vec::new();
        obj_rle.with_meta(meta_rle).unwrap().write_all(&mut bytes_rle).unwrap();
        assert!(try_decode_part10_zero_copy(&bytes_rle).unwrap().is_none());
        let s_rle = decode_dicom_bytes(&bytes_rle).expect("RLE Lossless decode");
        assert_eq!(s_rle.pixels.as_ref(), &[15.0, 35.0, 55.0, 75.0]);
        assert_eq!((s_rle.min_val, s_rle.max_val), (15.0, 75.0));

        // 4. PerFrameFunctionalGroupsSequence must defer from zero-copy fast path
        let mut obj_fg = InMemDicomObject::new_empty();
        obj_fg.put(DataElement::new(tags::MODALITY, VR::CS, "CT"));
        obj_fg.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, uids::ENHANCED_CT_IMAGE_STORAGE));
        obj_fg.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, "1.2.3.15.5"));
        obj_fg.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj_fg.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"));
        obj_fg.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(2u16)));
        obj_fg.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(2u16)));
        obj_fg.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(8u16)));
        obj_fg.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(8u16)));
        obj_fg.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(7u16)));
        obj_fg.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj_fg.put(DataElement::new(
            tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE,
            VR::SQ,
            DataSetSequence::from(vec![InMemDicomObject::new_empty()]),
        ));
        obj_fg.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            PrimitiveValue::from(vec![1u8, 2, 3, 4]),
        ));
        let meta_fg = FileMetaTableBuilder::new()
            .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
            .media_storage_sop_class_uid(uids::ENHANCED_CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("1.2.3.15.5");
        let mut bytes_fg = Vec::new();
        obj_fg.with_meta(meta_fg).unwrap().write_all(&mut bytes_fg).unwrap();
        assert!(try_decode_part10_zero_copy(&bytes_fg).unwrap().is_none());
        let s_fg = decode_dicom_bytes(&bytes_fg).expect("Functional group fallback decode");
        assert_eq!(s_fg.pixels.as_ref(), &[1.0, 2.0, 3.0, 4.0]);
    }
}
