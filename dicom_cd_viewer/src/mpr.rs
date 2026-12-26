//! Pure-Rust 3-plane Multi-Planar Reconstruction (MPR) volume builder and slice extractor.
//!
//! Assembles an ordered series of uniform-dimension [`DecodedSlice`] buffers into a contiguous
//! 3D `f32` volume (`[z * height * width + y * width + x]`) and extracts Axial, Coronal, and
//! Sagittal planes with accurate physical voxel spacing (`PixelSpacing` + median Z-delta).

use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::Arc;

use egui::{Pos2, Rect};
use rayon::prelude::*;

use crate::domain::DecodedSlice;
use crate::renderer::{compute_aspect_scale, ViewTransform};

/// Orthogonal MPR reconstruction plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MprPlane {
    Axial,
    Coronal,
    Sagittal,
}

impl MprPlane {
    pub fn index(self) -> usize {
        match self {
            Self::Axial => 0,
            Self::Coronal => 1,
            Self::Sagittal => 2,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Coronal,
            2 => Self::Sagittal,
            _ => Self::Axial,
        }
    }

    pub fn label_it(self) -> &'static str {
        match self {
            Self::Axial => "Assiale",
            Self::Coronal => "Coronale",
            Self::Sagittal => "Sagittale",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Axial => "ax",
            Self::Coronal => "cor",
            Self::Sagittal => "sag",
        }
    }
}

/// Contiguous 3D volume for fast interactive MPR slicing.
#[derive(Debug, Clone)]
pub struct MprVolume {
    #[allow(dead_code)]
    pub series_uid: String,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub voxels: Vec<f32>,
    pub spacing_x: f32,
    pub spacing_y: f32,
    pub spacing_z: f32,
    pub min_val: f32,
    pub max_val: f32,
    pub default_window_width: f32,
    pub default_window_level: f32,
    pub invert_monochrome: bool,
    pub modality: String,
}

impl MprVolume {
    /// Builds an [`MprVolume`] from ordered series slices.
    ///
    /// Selects the most common `(width, height)` frame size across the series (gracefully
    /// skipping stray scouts of differing resolution) and requires at least 2 matching slices.
    pub fn from_slices(
        series_uid: String,
        slices: &[Arc<DecodedSlice>],
        fallback_locations: &[Option<f32>],
    ) -> Result<Self, String> {
        if slices.len() < 2 {
            return Err("Servono almeno 2 slice per la ricostruzione MPR.".to_string());
        }

        let mut dim_counts: HashMap<(u32, u32), usize> = HashMap::new();
        for s in slices {
            let expected = (s.width as usize).saturating_mul(s.height as usize);
            if s.width > 0 && s.height > 0 && s.pixels.len() >= expected {
                *dim_counts.entry((s.width, s.height)).or_insert(0) += 1;
            }
        }

        let Some(((target_w, target_h), _)) = dim_counts.into_iter().max_by_key(|&(_, count)| count)
        else {
            return Err("Nessuna slice valida trovata per la ricostruzione MPR.".to_string());
        };

        let mut matched: Vec<(&DecodedSlice, Option<f32>)> = Vec::new();
        for (idx, s) in slices.iter().enumerate() {
            let expected = (target_w as usize) * (target_h as usize);
            if s.width == target_w && s.height == target_h && s.pixels.len() >= expected {
                let fallback_loc = fallback_locations.get(idx).copied().flatten();
                let loc = s.slice_location.or(fallback_loc);
                matched.push((s.as_ref(), loc));
            }
        }

        if matched.len() < 2 {
            return Err(
                "Servono almeno 2 slice con le stesse dimensioni per la ricostruzione MPR."
                    .to_string(),
            );
        }

        let width = target_w as usize;
        let height = target_h as usize;
        let depth = matched.len();
        let slice_len = width
            .checked_mul(height)
            .ok_or_else(|| "Dimensioni slice MPR non valide.".to_string())?;
        let total_voxels = slice_len
            .checked_mul(depth)
            .ok_or_else(|| "Volume MPR troppo grande per la memoria.".to_string())?;

        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for (slice, _) in &matched {
            if slice.min_val.is_finite() && slice.min_val < min_val {
                min_val = slice.min_val;
            }
            if slice.max_val.is_finite() && slice.max_val > max_val {
                max_val = slice.max_val;
            }
        }
        if !min_val.is_finite() || !max_val.is_finite() {
            min_val = 0.0;
            max_val = 1.0;
        }

        let mut voxels: Vec<f32> = Vec::with_capacity(total_voxels);
        {
            let dst_uninit: &mut [MaybeUninit<f32>] = &mut voxels.spare_capacity_mut()[..total_voxels];
            if total_voxels >= 1_048_576 {
                dst_uninit
                    .par_chunks_exact_mut(slice_len)
                    .zip(matched.par_iter())
                    .for_each(|(dst_slice, (slice, _))| {
                        let src = &slice.pixels[..slice_len];
                        // SAFETY: `dst_slice.len() == src.len() == slice_len` and non-overlapping.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                dst_slice.as_mut_ptr().cast::<f32>(),
                                slice_len,
                            );
                        }
                    });
            } else {
                for (dst_slice, (slice, _)) in
                    dst_uninit.chunks_exact_mut(slice_len).zip(matched.iter())
                {
                    let src = &slice.pixels[..slice_len];
                    // SAFETY: `dst_slice.len() == src.len() == slice_len` and non-overlapping.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst_slice.as_mut_ptr().cast::<f32>(),
                            slice_len,
                        );
                    }
                }
            }
        }
        // SAFETY: `dst_uninit` has exact length `depth * slice_len == total_voxels` and every
        // chunk was fully initialized by `copy_nonoverlapping` above.
        unsafe {
            voxels.set_len(total_voxels);
        }

        let mid_slice = matched[depth / 2].0;
        let (spacing_y, spacing_x) = match mid_slice.pixel_spacing {
            Some([row_sp, col_sp])
                if row_sp.is_finite() && col_sp.is_finite() && row_sp > 0.0 && col_sp > 0.0 =>
            {
                (row_sp, col_sp)
            }
            _ => (1.0, 1.0),
        };

        let mut deltas: Vec<f32> = Vec::new();
        for pair in matched.windows(2) {
            if let (Some(z0), Some(z1)) = (pair[0].1, pair[1].1) {
                let d = (z1 - z0).abs();
                if d.is_finite() && d > 0.001 {
                    deltas.push(d);
                }
            }
        }
        let spacing_z = if deltas.is_empty() {
            1.0
        } else {
            deltas.sort_by(|a, b| a.total_cmp(b));
            deltas[deltas.len() / 2].clamp(0.05, 50.0)
        };

        Ok(Self {
            series_uid,
            width,
            height,
            depth,
            voxels,
            spacing_x,
            spacing_y,
            spacing_z,
            min_val,
            max_val,
            default_window_width: mid_slice.default_window_width,
            default_window_level: mid_slice.default_window_level,
            invert_monochrome: mid_slice.invert_monochrome,
            modality: mid_slice.modality.clone(),
        })
    }

    #[inline]
    pub fn slice_count(&self, plane: MprPlane) -> usize {
        match plane {
            MprPlane::Axial => self.depth,
            MprPlane::Coronal => self.height,
            MprPlane::Sagittal => self.width,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn voxel(&self, x: usize, y: usize, z: usize) -> f32 {
        self.voxels[(z * self.height + y) * self.width + x]
    }

    /// Extracts an Axial (X-Y) slice at index `z`.
    pub fn extract_axial(&self, z: usize) -> Arc<DecodedSlice> {
        let z = z.min(self.depth - 1);
        let slice_len = self.width * self.height;
        let offset = z * slice_len;
        let pixels: Arc<[f32]> = Arc::from(&self.voxels[offset..offset + slice_len]);
        Arc::new(DecodedSlice {
            width: self.width as u32,
            height: self.height as u32,
            pixels,
            min_val: self.min_val,
            max_val: self.max_val,
            default_window_width: self.default_window_width,
            default_window_level: self.default_window_level,
            invert_monochrome: self.invert_monochrome,
            modality: self.modality.clone(),
            instance_number: (z + 1) as i32,
            slice_location: Some(z as f32 * self.spacing_z),
            pixel_spacing: Some([self.spacing_y, self.spacing_x]),
        })
    }

    /// Extracts a Coronal (X-Z) slice at row index `y` with superior (higher Z) at the top.
    pub fn extract_coronal(&self, y: usize) -> Arc<DecodedSlice> {
        let width = self.width;
        let height = self.height;
        let depth = self.depth;
        assert!(width > 0 && height > 0 && depth > 0, "MprVolume dimensions must be non-zero");
        let expected_voxels = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(depth))
            .expect("MprVolume voxel count overflow");
        assert!(
            self.voxels.len() >= expected_voxels,
            "MprVolume voxel buffer shorter than width*height*depth"
        );

        let y = y.min(height - 1);
        let total = width.checked_mul(depth).expect("Coronal plane size overflow");

        let mut arc = Arc::<[f32]>::new_uninit_slice(total);
        {
            let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
            let voxels = &self.voxels;
            if total >= 65_536 {
                out.par_chunks_exact_mut(width)
                    .enumerate()
                    .for_each(|(row, dst_row)| {
                        let z = depth - 1 - row;
                        let base = (z * height + y) * width;
                        let src = &voxels[base..base + width];
                        // SAFETY: `dst_row.len() == src.len() == width` and non-overlapping.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                dst_row.as_mut_ptr().cast::<f32>(),
                                width,
                            );
                        }
                    });
            } else {
                for (row, dst_row) in out.chunks_exact_mut(width).enumerate() {
                    let z = depth - 1 - row;
                    let base = (z * height + y) * width;
                    let src = &voxels[base..base + width];
                    // SAFETY: `dst_row.len() == src.len() == width` and non-overlapping.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst_row.as_mut_ptr().cast::<f32>(),
                            width,
                        );
                    }
                }
            }
        }
        // SAFETY: all `depth` rows of `width` elements were written above.
        let pixels = unsafe { arc.assume_init() };

        Arc::new(DecodedSlice {
            width: self.width as u32,
            height: self.depth as u32,
            pixels,
            min_val: self.min_val,
            max_val: self.max_val,
            default_window_width: self.default_window_width,
            default_window_level: self.default_window_level,
            invert_monochrome: self.invert_monochrome,
            modality: self.modality.clone(),
            instance_number: (y + 1) as i32,
            slice_location: Some(y as f32 * self.spacing_y),
            pixel_spacing: Some([self.spacing_z, self.spacing_x]),
        })
    }

    /// Extracts a Sagittal (Y-Z) slice at column index `x` with superior (higher Z) at the top.
    pub fn extract_sagittal(&self, x: usize) -> Arc<DecodedSlice> {
        let width = self.width;
        let height = self.height;
        let depth = self.depth;
        assert!(width > 0 && height > 0 && depth > 0, "MprVolume dimensions must be non-zero");
        let slice_len = width.checked_mul(height).expect("MprVolume slice size overflow");
        let expected_voxels = slice_len
            .checked_mul(depth)
            .expect("MprVolume voxel count overflow");
        assert!(
            self.voxels.len() >= expected_voxels,
            "MprVolume voxel buffer shorter than width*height*depth"
        );

        let x = x.min(width - 1);
        let total = height.checked_mul(depth).expect("Sagittal plane size overflow");

        let mut arc = Arc::<[f32]>::new_uninit_slice(total);
        {
            let out = Arc::get_mut(&mut arc).expect("unique Arc allocation");
            let voxels = &self.voxels;

            let fill_row = |(row, dst_row): (usize, &mut [MaybeUninit<f32>])| {
                let z = depth - 1 - row;
                let z_slice = &voxels[z * slice_len..z * slice_len + slice_len];
                let stride2 = width * 2;
                let stride3 = width * 3;
                let stride4 = width * 4;
                let mut offset = x;
                let mut chunks = dst_row.chunks_exact_mut(4);
                for dst4 in &mut chunks {
                    // Bounds check hoisted by the highest index in the 4-way unrolled group.
                    let v3 = z_slice[offset + stride3];
                    let v0 = z_slice[offset];
                    let v1 = z_slice[offset + width];
                    let v2 = z_slice[offset + stride2];
                    dst4[0].write(v0);
                    dst4[1].write(v1);
                    dst4[2].write(v2);
                    dst4[3].write(v3);
                    offset += stride4;
                }
                for dst in chunks.into_remainder() {
                    dst.write(z_slice[offset]);
                    offset += width;
                }
            };

            if total >= 32_768 {
                out.par_chunks_exact_mut(height)
                    .enumerate()
                    .for_each(fill_row);
            } else {
                out.chunks_exact_mut(height).enumerate().for_each(fill_row);
            }
        }
        // SAFETY: all `depth` rows of `height` elements were written above.
        let pixels = unsafe { arc.assume_init() };

        Arc::new(DecodedSlice {
            width: self.height as u32,
            height: self.depth as u32,
            pixels,
            min_val: self.min_val,
            max_val: self.max_val,
            default_window_width: self.default_window_width,
            default_window_level: self.default_window_level,
            invert_monochrome: self.invert_monochrome,
            modality: self.modality.clone(),
            instance_number: (x + 1) as i32,
            slice_location: Some(x as f32 * self.spacing_x),
            pixel_spacing: Some([self.spacing_z, self.spacing_y]),
        })
    }
}

/// Projects a screen position inside `img_rect` into normalized image UV `[0.0, 1.0]`,
/// matching the exact transform math inside `renderer::WGSL_SHADER`.
pub fn screen_to_image_uv(
    img_rect: Rect,
    pos: Pos2,
    image_aspect: f32,
    transform: &ViewTransform,
) -> Option<[f32; 2]> {
    let w = img_rect.width().max(1.0);
    let h = img_rect.height().max(1.0);
    let vp_aspect = w / h;
    let [sx, sy] = compute_aspect_scale(image_aspect, vp_aspect);
    let zoom = transform.zoom.max(0.01);

    let in_u = (pos.x - img_rect.left()) / w;
    let in_v = (pos.y - img_rect.top()) / h;

    let img_u = (in_u - 0.5 - transform.pan[0]) * sx / zoom + 0.5;
    let img_v = (in_v - 0.5 - transform.pan[1]) * sy / zoom + 0.5;

    if (0.0..=1.0).contains(&img_u) && (0.0..=1.0).contains(&img_v) {
        Some([img_u, img_v])
    } else {
        None
    }
}

/// Projects a normalized image UV `[0.0, 1.0]` back to screen coordinates inside `img_rect`,
/// matching `renderer::WGSL_SHADER`.
pub fn image_uv_to_screen(
    img_rect: Rect,
    uv: [f32; 2],
    image_aspect: f32,
    transform: &ViewTransform,
) -> Pos2 {
    let w = img_rect.width().max(1.0);
    let h = img_rect.height().max(1.0);
    let vp_aspect = w / h;
    let [sx, sy] = compute_aspect_scale(image_aspect, vp_aspect);
    let zoom = transform.zoom.max(0.01);

    let in_u = (uv[0] - 0.5) * zoom / sx + 0.5 + transform.pan[0];
    let in_v = (uv[1] - 0.5) * zoom / sy + 0.5 + transform.pan[1];

    Pos2::new(img_rect.left() + in_u * w, img_rect.top() + in_v * h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_slice(w: u32, h: u32, z: usize, loc: Option<f32>, spacing: [f32; 2]) -> Arc<DecodedSlice> {
        let mut px = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                px.push((z * 100 + y * 10 + x) as f32);
            }
        }
        Arc::new(DecodedSlice {
            width: w,
            height: h,
            pixels: Arc::from(px),
            min_val: 0.0,
            max_val: 500.0,
            default_window_width: 400.0,
            default_window_level: 200.0,
            invert_monochrome: false,
            modality: "CT".to_string(),
            instance_number: (z + 1) as i32,
            slice_location: loc,
            pixel_spacing: Some(spacing),
        })
    }

    #[test]
    fn mpr_rejects_single_slice() {
        let s0 = make_slice(4, 3, 0, Some(0.0), [0.5, 0.5]);
        let err = MprVolume::from_slices("uid".into(), &[s0], &[None]).unwrap_err();
        assert!(err.contains("2 slice"));
    }

    #[test]
    fn mpr_extracts_exact_axial_coronal_sagittal_voxels_and_spacings() {
        // width=4, height=3, depth=5, Z step = 2.5mm, row_sp(Y)=0.8mm, col_sp(X)=0.6mm
        let slices: Vec<_> = (0..5)
            .map(|z| make_slice(4, 3, z, Some(z as f32 * 2.5), [0.8, 0.6]))
            .collect();
        let vol = MprVolume::from_slices("1.2.3".into(), &slices, &[None; 5]).unwrap();

        assert_eq!((vol.width, vol.height, vol.depth), (4, 3, 5));
        assert!((vol.spacing_x - 0.6).abs() < 1e-4);
        assert!((vol.spacing_y - 0.8).abs() < 1e-4);
        assert!((vol.spacing_z - 2.5).abs() < 1e-4);

        // Axial z=2, (x=3, y=1) => 213
        let ax = vol.extract_axial(2);
        assert_eq!((ax.width, ax.height), (4, 3));
        assert_eq!(ax.pixels[1 * 4 + 3], 213.0);
        assert_eq!(ax.pixel_spacing, Some([0.8, 0.6]));

        // Coronal y=1, row=0 -> z=4 (superior up), col=3 -> x=3 => 413
        let cor = vol.extract_coronal(1);
        assert_eq!((cor.width, cor.height), (4, 5));
        assert_eq!(cor.pixels[0 * 4 + 3], 413.0);
        assert_eq!(cor.pixels[4 * 4 + 3], 13.0); // row=4 -> z=0
        assert_eq!(cor.pixel_spacing, Some([2.5, 0.6]));

        // Sagittal x=2, row=1 -> z=3, col=2 -> y=2 => 322
        let sag = vol.extract_sagittal(2);
        assert_eq!((sag.width, sag.height), (3, 5));
        assert_eq!(sag.pixels[1 * 3 + 2], 322.0);
        assert_eq!(sag.pixel_spacing, Some([2.5, 0.8]));
    }

    #[test]
    fn mpr_uv_screen_roundtrip_under_zoom_and_pan() {
        let rect = Rect::from_min_size(Pos2::new(20.0, 40.0), egui::vec2(800.0, 600.0));
        let vt = ViewTransform {
            zoom: 1.85,
            pan: [0.12, -0.07],
            ..Default::default()
        };
        let uv_in = [0.32, 0.74];
        let screen = image_uv_to_screen(rect, uv_in, 1.5, &vt);
        let uv_out = screen_to_image_uv(rect, screen, 1.5, &vt).unwrap();
        assert!((uv_out[0] - uv_in[0]).abs() < 1e-4);
        assert!((uv_out[1] - uv_in[1]).abs() < 1e-4);
    }

    #[test]
    fn mpr_parallel_volume_and_planes_match_exact_voxels() {
        // 128 x 128 x 65 = 1,064,960 voxels (> 1M threshold) -> exercises parallel assembly,
        // parallel sagittal (> 32k), and sequential/parallel coronal paths.
        let (w, h, d) = (128u32, 128u32, 65usize);
        let slices: Vec<_> = (0..d)
            .map(|z| {
                let mut px = Vec::with_capacity((w * h) as usize);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        px.push((z * 10000 + y * 100 + x) as f32);
                    }
                }
                Arc::new(DecodedSlice {
                    width: w,
                    height: h,
                    pixels: Arc::from(px),
                    min_val: 0.0,
                    max_val: 700_000.0,
                    default_window_width: 400.0,
                    default_window_level: 200.0,
                    invert_monochrome: false,
                    modality: "CT".to_string(),
                    instance_number: (z + 1) as i32,
                    slice_location: Some(z as f32 * 1.5),
                    pixel_spacing: Some([0.5, 0.5]),
                })
            })
            .collect();

        let vol = MprVolume::from_slices("par-test".into(), &slices, &[None; 65]).unwrap();
        let cor = vol.extract_coronal(37);
        // row=0 -> z=64, x=19
        assert_eq!(cor.pixels[0 * 128 + 19], (64 * 10000 + 37 * 100 + 19) as f32);
        // row=64 -> z=0, x=127
        assert_eq!(cor.pixels[64 * 128 + 127], (0 * 10000 + 37 * 100 + 127) as f32);

        let sag = vol.extract_sagittal(91);
        // row=5 -> z=59, y=42
        assert_eq!(sag.pixels[5 * 128 + 42], (59 * 10000 + 42 * 100 + 91) as f32);
    }

    #[test]
    fn mpr_skips_mismatched_scout_and_clamps_out_of_bounds_indices() {
        let mut slices = vec![
            make_slice(5, 7, 0, Some(0.0), [0.5, 0.5]),
            make_slice(2, 2, 99, Some(1.0), [1.0, 1.0]), // stray scout of different size
            make_slice(5, 7, 1, Some(2.0), [0.5, 0.5]),
            make_slice(5, 7, 2, Some(4.0), [0.5, 0.5]),
        ];
        let vol = MprVolume::from_slices("mixed".into(), &slices, &[None; 4]).unwrap();
        assert_eq!((vol.width, vol.height, vol.depth), (5, 7, 3));

        // Out-of-bounds indices clamp cleanly to last valid plane (and test non-multiple-of-4 height=7 remainder)
        let ax = vol.extract_axial(usize::MAX);
        assert_eq!(ax.pixels, vol.extract_axial(2).pixels);
        let cor = vol.extract_coronal(usize::MAX);
        assert_eq!(cor.pixels, vol.extract_coronal(6).pixels);
        let sag = vol.extract_sagittal(usize::MAX);
        assert_eq!(sag.pixels, vol.extract_sagittal(4).pixels);
        // Spot-check remainder rows (y=6, z=2, x=4 => 2*100 + 6*10 + 4 = 264)
        assert_eq!(sag.pixels[0 * 7 + 6], 264.0);
        slices.clear();
    }
}
