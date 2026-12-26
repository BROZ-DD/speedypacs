//! GPU-accelerated DICOM Window/Level viewport integrated with `egui`/`eframe`
//! via `egui_wgpu::CallbackTrait`, plus a matching CPU software fallback.
//!
//! Architecture notes:
//! - Uploads `DecodedSlice.pixels` (`Arc<[f32]>`) once per slice change into a
//!   `wgpu::TextureFormat::R32Float` texture bound as `filterable: false`.
//! - Performs manual bilinear interpolation via `textureLoad` + `textureDimensions`
//!   in WGSL so smooth zoom/pan works identically on Metal, DX12, and Vulkan without
//!   requiring the optional `FLOAT32_FILTERABLE` device feature.
//! - Supports up to 4 independent viewport pane slots (`1×1`, `1×2`, `2×2`) so
//!   multi-pane comparison views never clobber one another's GPU textures or uniforms.
//! - Converts display luminance through exact sRGB-to-linear transfer when rendering
//!   into an sRGB swapchain (`Bgra8UnormSrgb` / `Rgba8UnormSrgb`), preventing washed-out
//!   double-gamma grayscale on macOS Metal and Windows DX12/Vulkan.
//! - Updating Window/Level, invert, zoom, or pan writes only the 48-byte `Uniforms`
//!   buffer (zero redundant texture uploads during interactive drags).

use std::sync::Arc;

use egui::{Color32, ColorImage, Id, Painter, Rect, TextureHandle, TextureOptions};
use egui_wgpu::{Callback, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};

use crate::domain::{DecodedSlice, SliceKey};

/// Maximum number of concurrent multi-viewport GPU slots (`2×2` grid).
pub const MAX_VIEWPORT_PANES: usize = 4;

/// Pure diagnostic black viewport background (`#000000`) matching the SpeedyPACS design system.
const VIEWPORT_BG: Color32 = Color32::BLACK;

/// Minimum clamped window width to avoid division by zero.
const MIN_WINDOW_WIDTH: f32 = 0.001;

/// Minimum clamped zoom factor.
const MIN_ZOOM: f32 = 0.01;

/// Modern WGSL shader for full-screen DICOM rendering with manual bilinear
/// `textureLoad` filtering, aspect-ratio fitting, zoom/pan, Window/Level, and
/// sRGB-to-linear output compensation for sRGB swapchains.
const WGSL_SHADER: &str = r#"
struct Uniforms {
    window_width: f32,
    window_level: f32,
    invert: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    image_aspect: f32,
    viewport_aspect: f32,
    target_is_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var slice_tex: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Oversized triangle covering clip space [-1, 1] x [-1, 1] without a vertex buffer.
    let x = f32((vertex_index & 1u) << 2u) - 1.0;
    let y = f32((vertex_index & 2u) << 1u) - 1.0;
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // Flip Y so uv=(0,0) maps to row 0 (top-left of DICOM image).
    out.uv = vec2<f32>(0.5 * (x + 1.0), 0.5 * (1.0 - y));
    return out;
}

fn srgb_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn sample_bilinear(uv: vec2<f32>) -> f32 {
    let dims_u = textureDimensions(slice_tex, 0);
    let max_coord = vec2<i32>(max(i32(dims_u.x) - 1, 0), max(i32(dims_u.y) - 1, 0));
    let dims_f = vec2<f32>(f32(dims_u.x), f32(dims_u.y));

    let pos = uv * dims_f - vec2<f32>(0.5, 0.5);
    let base = floor(pos);
    let frac = pos - base;
    let base_i = vec2<i32>(base);

    let p00 = clamp(base_i, vec2<i32>(0, 0), max_coord);
    let p10 = clamp(base_i + vec2<i32>(1, 0), vec2<i32>(0, 0), max_coord);
    let p01 = clamp(base_i + vec2<i32>(0, 1), vec2<i32>(0, 0), max_coord);
    let p11 = clamp(base_i + vec2<i32>(1, 1), vec2<i32>(0, 0), max_coord);

    let v00 = textureLoad(slice_tex, p00, 0).r;
    let v10 = textureLoad(slice_tex, p10, 0).r;
    let v01 = textureLoad(slice_tex, p01, 0).r;
    let v11 = textureLoad(slice_tex, p11, 0).r;

    let top = mix(v00, v10, frac.x);
    let bot = mix(v01, v11, frac.x);
    return mix(top, bot, frac.y);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let vp_aspect = max(uniforms.viewport_aspect, 0.001);
    let img_aspect = max(uniforms.image_aspect, 0.001);
    let zoom = max(uniforms.zoom, 0.01);

    var scale = vec2<f32>(1.0, 1.0);
    if (vp_aspect > img_aspect) {
        scale = vec2<f32>(vp_aspect / img_aspect, 1.0);
    } else {
        scale = vec2<f32>(1.0, img_aspect / vp_aspect);
    }

    let pan = vec2<f32>(uniforms.pan_x, uniforms.pan_y);
    let img_uv = (in.uv - vec2<f32>(0.5, 0.5) - pan) * scale / zoom + vec2<f32>(0.5, 0.5);

    if (img_uv.x < 0.0 || img_uv.x > 1.0 || img_uv.y < 0.0 || img_uv.y > 1.0) {
        // Pure diagnostic black (#000000) seamlessly matching SpeedyPACS viewport canvas
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let val = sample_bilinear(img_uv);
    let w = max(uniforms.window_width, 0.001);
    let mapped = clamp((val - uniforms.window_level) / w + 0.5, 0.0, 1.0);
    let gray_srgb = select(mapped, 1.0 - mapped, uniforms.invert > 0.5);
    let out_gray = select(gray_srgb, srgb_to_linear(gray_srgb), uniforms.target_is_srgb > 0.5);
    return vec4<f32>(out_gray, out_gray, out_gray, 1.0);
}
"#;

/// 48-byte (3 × `vec4<f32>`) uniform buffer layout matching `WGSL_SHADER` exactly.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    window_width: f32,
    window_level: f32,
    invert: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    image_aspect: f32,
    viewport_aspect: f32,
    target_is_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

impl Uniforms {
    fn from_params(
        transform: &ViewTransform,
        image_aspect: f32,
        viewport_aspect: f32,
        target_is_srgb: bool,
    ) -> Self {
        let window_width = if transform.window_width.is_finite() {
            transform.window_width.max(MIN_WINDOW_WIDTH)
        } else {
            400.0
        };
        let window_level = if transform.window_level.is_finite() {
            transform.window_level
        } else {
            40.0
        };
        let zoom = if transform.zoom.is_finite() {
            transform.zoom.max(MIN_ZOOM)
        } else {
            1.0
        };
        let pan_x = if transform.pan[0].is_finite() {
            transform.pan[0]
        } else {
            0.0
        };
        let pan_y = if transform.pan[1].is_finite() {
            transform.pan[1]
        } else {
            0.0
        };

        Self {
            window_width,
            window_level,
            invert: if transform.invert { 1.0 } else { 0.0 },
            zoom,
            pan_x,
            pan_y,
            image_aspect: image_aspect.max(MIN_WINDOW_WIDTH),
            viewport_aspect: viewport_aspect.max(MIN_WINDOW_WIDTH),
            target_is_srgb: if target_is_srgb { 1.0 } else { 0.0 },
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

/// Interactive viewport transform state (Window/Level, monochrome polarity, zoom, pan).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewTransform {
    pub window_width: f32,
    pub window_level: f32,
    pub invert: bool,
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self {
            window_width: 400.0,
            window_level: 40.0,
            invert: false,
            zoom: 1.0,
            pan: [0.0, 0.0],
        }
    }
}

impl ViewTransform {
    /// Initializes a [`ViewTransform`] from the decoded slice's default Window/Level
    /// and `MONOCHROME1` inversion flag, with neutral zoom and pan.
    pub fn from_slice(slice: &DecodedSlice) -> Self {
        let window_width = if slice.default_window_width.is_finite()
            && slice.default_window_width > MIN_WINDOW_WIDTH
        {
            slice.default_window_width
        } else {
            let span = slice.max_val - slice.min_val;
            if span.is_finite() && span > MIN_WINDOW_WIDTH {
                span
            } else {
                400.0
            }
        };

        let window_level = if slice.default_window_level.is_finite() {
            slice.default_window_level
        } else {
            let mid = 0.5 * (slice.min_val + slice.max_val);
            if mid.is_finite() {
                mid
            } else {
                40.0
            }
        };

        Self {
            window_width,
            window_level,
            invert: slice.invert_monochrome,
            zoom: 1.0,
            pan: [0.0, 0.0],
        }
    }

    /// Resets zoom and pan back to fit-to-viewport while keeping Window/Level and polarity.
    pub fn reset_geometry(&mut self) {
        self.zoom = 1.0;
        self.pan = [0.0, 0.0];
    }

    /// Resets Window/Level, polarity, zoom, and pan from the provided slice defaults.
    pub fn reset_all(&mut self, slice: &DecodedSlice) {
        *self = Self::from_slice(slice);
    }
}

/// Pure Window/Level transfer function matching the WGSL fragment shader exactly.
#[inline]
pub fn apply_window_level(value: f32, window_width: f32, window_level: f32, invert: bool) -> f32 {
    let w = window_width.max(MIN_WINDOW_WIDTH);
    let mapped = ((value - window_level) / w + 0.5).clamp(0.0, 1.0);
    if invert {
        1.0 - mapped
    } else {
        mapped
    }
}

/// Computes physical aspect ratio (width / height), accounting for DICOM `PixelSpacing`
/// (`[row_spacing, col_spacing]`) when present and well-formed.
pub(crate) fn compute_image_aspect(slice: &DecodedSlice) -> f32 {
    let w = slice.width.max(1) as f32;
    let h = slice.height.max(1) as f32;
    let pixel_ratio = match slice.pixel_spacing {
        Some([row_sp, col_sp])
            if row_sp.is_finite() && col_sp.is_finite() && row_sp > 0.0 && col_sp > 0.0 =>
        {
            let ratio = col_sp / row_sp;
            if (0.05..=20.0).contains(&ratio) {
                ratio
            } else {
                1.0
            }
        }
        _ => 1.0,
    };
    (w * pixel_ratio / h).max(MIN_WINDOW_WIDTH)
}

/// Returns the `(scale_x, scale_y)` aspect-fit factor matching the WGSL shader.
#[inline]
pub(crate) fn compute_aspect_scale(image_aspect: f32, viewport_aspect: f32) -> [f32; 2] {
    let vp = viewport_aspect.max(MIN_WINDOW_WIDTH);
    let img = image_aspect.max(MIN_WINDOW_WIDTH);
    if vp > img {
        [vp / img, 1.0]
    } else {
        [1.0, img / vp]
    }
}

/// Checks whether a slice has non-zero dimensions and sufficient pixel data.
#[inline]
fn has_valid_pixels(slice: &DecodedSlice) -> bool {
    if slice.width == 0 || slice.height == 0 {
        return false;
    }
    match (slice.width as usize).checked_mul(slice.height as usize) {
        Some(expected) => slice.pixels.len() >= expected,
        None => false,
    }
}

/// Cached GPU texture and bind group for one viewport pane.
struct TextureEntry {
    _texture: wgpu::Texture,
    _view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// Per-pane GPU uniform + cached texture slot so `1×2` and `2×2` panes render independently.
struct PaneGpuSlot {
    uniform_buffer: wgpu::Buffer,
    cached_key: Option<SliceKey>,
    cached_texture: Option<TextureEntry>,
}

impl PaneGpuSlot {
    fn new(device: &wgpu::Device, pane_idx: usize) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("SpeedyPACS Uniforms Pane {pane_idx}")),
            size: std::mem::size_of::<Uniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            uniform_buffer,
            cached_key: None,
            cached_texture: None,
        }
    }

    fn upload_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_group_layout: &wgpu::BindGroupLayout,
        pane_idx: usize,
        slice_key: &SliceKey,
        slice: &DecodedSlice,
    ) {
        let width = slice.width;
        let height = slice.height;
        let max_dim = device.limits().max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            log::warn!(
                "Skipping GPU upload for slice {}x{}: exceeds max_texture_dimension_2d ({max_dim})",
                width,
                height
            );
            return;
        }
        let expected_len = (width as usize) * (height as usize);
        let pixel_bytes: &[u8] = bytemuck::cast_slice(&slice.pixels[..expected_len]);

        let needs_new_texture = self
            .cached_texture
            .as_ref()
            .is_none_or(|tex| tex.width != width || tex.height != height);

        if needs_new_texture {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("SpeedyPACS Slice R32Float Pane {pane_idx}")),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("SpeedyPACS Bind Group Pane {pane_idx}")),
                layout: bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });

            self.cached_texture = Some(TextureEntry {
                _texture: texture,
                _view: view,
                bind_group,
                width,
                height,
            });
        }

        if let Some(entry) = &self.cached_texture {
            let bytes_per_row = width.saturating_mul(std::mem::size_of::<f32>() as u32);
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &entry._texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixel_bytes,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            self.cached_key = Some(slice_key.clone());
        }
    }
}

/// Persistent GPU resources stored in `egui_wgpu::Renderer::callback_resources`.
struct GpuSliceResources {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    target_format: wgpu::TextureFormat,
    slots: [PaneGpuSlot; MAX_VIEWPORT_PANES],
}

impl GpuSliceResources {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SpeedyPACS Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<Uniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SpeedyPACS Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SpeedyPACS WindowLevel Shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SHADER.into()),
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SpeedyPACS Render Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let slots = std::array::from_fn(|i| PaneGpuSlot::new(device, i));

        Self {
            pipeline,
            bind_group_layout,
            target_format,
            slots,
        }
    }
}

/// `egui_wgpu` paint callback driving one slot of the persistent `R32Float` Window/Level pipeline.
struct DicomPaintCallback {
    target_format: wgpu::TextureFormat,
    pane_id: usize,
    slice_key: SliceKey,
    slice: Arc<DecodedSlice>,
    uniforms: Uniforms,
}

impl CallbackTrait for DicomPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if !has_valid_pixels(&self.slice) {
            return Vec::new();
        }

        let needs_init = callback_resources
            .get::<GpuSliceResources>()
            .is_none_or(|res| res.target_format != self.target_format);
        if needs_init {
            let res = GpuSliceResources::new(device, self.target_format);
            callback_resources.insert(res);
        }

        let Some(resources) = callback_resources.get_mut::<GpuSliceResources>() else {
            return Vec::new();
        };

        let pane_idx = self.pane_id.min(MAX_VIEWPORT_PANES - 1);
        let bind_group_layout = &resources.bind_group_layout;
        let slot = &mut resources.slots[pane_idx];

        let needs_upload = match (&slot.cached_key, &slot.cached_texture) {
            (Some(key), Some(tex)) => {
                key != &self.slice_key
                    || tex.width != self.slice.width
                    || tex.height != self.slice.height
            }
            _ => true,
        };
        if needs_upload {
            slot.upload_slice(
                device,
                queue,
                bind_group_layout,
                pane_idx,
                &self.slice_key,
                &self.slice,
            );
        }

        queue.write_buffer(&slot.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(resources) = callback_resources.get::<GpuSliceResources>() else {
            return;
        };
        let pane_idx = self.pane_id.min(MAX_VIEWPORT_PANES - 1);
        let Some(entry) = &resources.slots[pane_idx].cached_texture else {
            return;
        };

        render_pass.set_pipeline(&resources.pipeline);
        render_pass.set_bind_group(0, &entry.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

/// Cached texture for the CPU software fallback path stored per pane in `egui::Context` memory.
#[derive(Clone)]
struct CpuFallbackCache {
    slice_key: SliceKey,
    width: u32,
    height: u32,
    window_width: f32,
    window_level: f32,
    invert: bool,
    texture: TextureHandle,
}

impl CpuFallbackCache {
    fn matches(
        &self,
        slice_key: &SliceKey,
        slice: &DecodedSlice,
        window_width: f32,
        window_level: f32,
        invert: bool,
    ) -> bool {
        &self.slice_key == slice_key
            && self.width == slice.width
            && self.height == slice.height
            && (self.window_width - window_width).abs() < 1e-4
            && (self.window_level - window_level).abs() < 1e-4
            && self.invert == invert
    }
}

fn build_cpu_color_image(
    slice: &DecodedSlice,
    window_width: f32,
    window_level: f32,
    invert: bool,
) -> ColorImage {
    let w = slice.width as usize;
    let h = slice.height as usize;
    let total = w * h;
    let mut pixels = Vec::with_capacity(total);
    for &value in &slice.pixels[..total] {
        let g = apply_window_level(value, window_width, window_level, invert);
        let byte = (g * 255.0).round().clamp(0.0, 255.0) as u8;
        pixels.push(Color32::from_gray(byte));
    }
    ColorImage {
        size: [w, h],
        pixels,
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_cpu_fallback(
    ui: &mut egui::Ui,
    rect: Rect,
    pane_id: usize,
    slice_key: &SliceKey,
    slice: &DecodedSlice,
    transform: &ViewTransform,
    image_aspect: f32,
    viewport_aspect: f32,
) {
    let uniforms = Uniforms::from_params(transform, image_aspect, viewport_aspect, false);
    let ww = uniforms.window_width;
    let wl = uniforms.window_level;
    let invert = transform.invert;

    let cache_id = Id::new(("speedypacs_cpu_viewport_cache", pane_id));
    let ctx = ui.ctx().clone();
    let existing = ctx.data(|d| d.get_temp::<CpuFallbackCache>(cache_id));

    let texture = match existing {
        Some(cache) if cache.matches(slice_key, slice, ww, wl, invert) => cache.texture,
        Some(mut cache) => {
            let image = build_cpu_color_image(slice, ww, wl, invert);
            cache.texture.set(image, TextureOptions::LINEAR);
            cache.slice_key = slice_key.clone();
            cache.width = slice.width;
            cache.height = slice.height;
            cache.window_width = ww;
            cache.window_level = wl;
            cache.invert = invert;
            let handle = cache.texture.clone();
            ctx.data_mut(|d| d.insert_temp(cache_id, cache));
            handle
        }
        None => {
            let image = build_cpu_color_image(slice, ww, wl, invert);
            let handle = ctx.load_texture(
                format!("speedypacs_cpu_slice_{pane_id}"),
                image,
                TextureOptions::LINEAR,
            );
            ctx.data_mut(|d| {
                d.insert_temp(
                    cache_id,
                    CpuFallbackCache {
                        slice_key: slice_key.clone(),
                        width: slice.width,
                        height: slice.height,
                        window_width: ww,
                        window_level: wl,
                        invert,
                        texture: handle.clone(),
                    },
                );
            });
            handle
        }
    };

    let scale = compute_aspect_scale(image_aspect, viewport_aspect);
    let half_w = 0.5 * uniforms.zoom / scale[0];
    let half_h = 0.5 * uniforms.zoom / scale[1];
    let center_x = 0.5 + uniforms.pan_x;
    let center_y = 0.5 + uniforms.pan_y;

    let min_x = rect.left() + (center_x - half_w) * rect.width();
    let max_x = rect.left() + (center_x + half_w) * rect.width();
    let min_y = rect.top() + (center_y - half_h) * rect.height();
    let max_y = rect.top() + (center_y + half_h) * rect.height();
    let image_rect = Rect::from_min_max(egui::pos2(min_x, min_y), egui::pos2(max_x, max_y));

    let painter: Painter = ui.painter_at(rect);
    let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    painter.image(texture.id(), image_rect, uv, Color32::WHITE);
}

/// Stateless entry point for rendering decoded DICOM slices into `egui` viewport panes.
pub struct DicomViewportRenderer;

impl DicomViewportRenderer {
    /// Renders `slice` into pane 0 (`1×1` convenience wrapper).
    #[allow(dead_code)]
    pub fn paint_slice(
        ui: &mut egui::Ui,
        rect: Rect,
        slice_key: &SliceKey,
        slice: &Arc<DecodedSlice>,
        transform: &ViewTransform,
        wgpu_render_state: Option<&RenderState>,
    ) {
        Self::paint_slice_in_pane(ui, rect, 0, slice_key, slice, transform, wgpu_render_state);
    }

    /// Renders `slice` into `rect` using the persistent `egui_wgpu` `R32Float` slot for
    /// `pane_id` (`0..MAX_VIEWPORT_PANES`), or transparently falls back to a per-pane CPU texture.
    pub fn paint_slice_in_pane(
        ui: &mut egui::Ui,
        rect: Rect,
        pane_id: usize,
        slice_key: &SliceKey,
        slice: &Arc<DecodedSlice>,
        transform: &ViewTransform,
        wgpu_render_state: Option<&RenderState>,
    ) {
        if !rect.is_positive() {
            return;
        }

        // Fill with pure diagnostic black #000000 first so loading/empty frames match seamlessly.
        ui.painter().rect_filled(rect, 0.0, VIEWPORT_BG);

        if !has_valid_pixels(slice) {
            return;
        }

        let image_aspect = compute_image_aspect(slice);
        let viewport_aspect = (rect.width() / rect.height().max(1.0)).max(MIN_WINDOW_WIDTH);
        let clamped_pane = pane_id.min(MAX_VIEWPORT_PANES - 1);

        if let Some(render_state) = wgpu_render_state {
            let target_is_srgb = render_state.target_format.is_srgb();
            let uniforms =
                Uniforms::from_params(transform, image_aspect, viewport_aspect, target_is_srgb);
            let callback = Callback::new_paint_callback(
                rect,
                DicomPaintCallback {
                    target_format: render_state.target_format,
                    pane_id: clamped_pane,
                    slice_key: slice_key.clone(),
                    slice: Arc::clone(slice),
                    uniforms,
                },
            );
            ui.painter().add(callback);
        } else {
            paint_cpu_fallback(
                ui,
                rect,
                clamped_pane,
                slice_key,
                slice,
                transform,
                image_aspect,
                viewport_aspect,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_slice(width: u32, height: u32, ww: f32, wl: f32, invert: bool) -> DecodedSlice {
        let len = (width as usize) * (height as usize);
        DecodedSlice {
            width,
            height,
            pixels: Arc::from(vec![0.0_f32; len]),
            min_val: -1024.0,
            max_val: 3071.0,
            default_window_width: ww,
            default_window_level: wl,
            invert_monochrome: invert,
            modality: "CT".to_string(),
            instance_number: 1,
            slice_location: Some(0.0),
            pixel_spacing: None,
        }
    }

    #[test]
    fn uniforms_layout_is_48_bytes() {
        assert_eq!(std::mem::size_of::<Uniforms>(), 48);
        assert_eq!(std::mem::align_of::<Uniforms>(), 4);
    }

    #[test]
    fn apply_window_level_edge_cases() {
        assert!((apply_window_level(40.0, 400.0, 40.0, false) - 0.5).abs() < 1e-6);

        assert_eq!(apply_window_level(-160.0, 400.0, 40.0, false), 0.0);
        assert_eq!(apply_window_level(-1024.0, 400.0, 40.0, false), 0.0);
        assert_eq!(apply_window_level(240.0, 400.0, 40.0, false), 1.0);
        assert_eq!(apply_window_level(3000.0, 400.0, 40.0, false), 1.0);

        let zero_w_hi = apply_window_level(10.0, 0.0, 0.0, false);
        let zero_w_lo = apply_window_level(-10.0, 0.0, 0.0, false);
        let neg_w_mid = apply_window_level(50.0, -25.0, 50.0, false);
        assert_eq!(zero_w_hi, 1.0);
        assert_eq!(zero_w_lo, 0.0);
        assert!((neg_w_mid - 0.5).abs() < 1e-6);
        assert!(zero_w_hi.is_finite());

        assert!((apply_window_level(40.0, 400.0, 40.0, true) - 0.5).abs() < 1e-6);
        assert_eq!(apply_window_level(-1024.0, 400.0, 40.0, true), 1.0);
        assert_eq!(apply_window_level(3000.0, 400.0, 40.0, true), 0.0);
        assert!((apply_window_level(140.0, 400.0, 40.0, true) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn wgsl_shader_uses_modern_syntax_and_srgb_transfer() {
        assert!(WGSL_SHADER.contains("@vertex"));
        assert!(WGSL_SHADER.contains("@fragment"));
        assert!(WGSL_SHADER.contains("@group(0) @binding(0)"));
        assert!(WGSL_SHADER.contains("@group(0) @binding(1)"));
        assert!(WGSL_SHADER.contains("textureLoad"));
        assert!(WGSL_SHADER.contains("textureDimensions"));
        assert!(WGSL_SHADER.contains("srgb_to_linear"));
        assert!(!WGSL_SHADER.contains("[["));
    }

    #[test]
    fn view_transform_defaults_and_resets() {
        let def = ViewTransform::default();
        assert_eq!(def.window_width, 400.0);
        assert_eq!(def.window_level, 40.0);
        assert!(!def.invert);
        assert_eq!(def.zoom, 1.0);
        assert_eq!(def.pan, [0.0, 0.0]);

        let slice = sample_slice(512, 512, 1500.0, -600.0, true);
        let mut vt = ViewTransform::from_slice(&slice);
        assert_eq!(vt.window_width, 1500.0);
        assert_eq!(vt.window_level, -600.0);
        assert!(vt.invert);

        vt.zoom = 2.5;
        vt.pan = [0.2, -0.1];
        vt.window_width = 200.0;
        vt.reset_geometry();
        assert_eq!(vt.zoom, 1.0);
        assert_eq!(vt.pan, [0.0, 0.0]);
        assert_eq!(vt.window_width, 200.0);

        vt.reset_all(&slice);
        assert_eq!(vt.window_width, 1500.0);
        assert_eq!(vt.window_level, -600.0);
        assert!(vt.invert);
    }

    #[test]
    fn aspect_fit_scale_preserves_geometry() {
        assert_eq!(compute_aspect_scale(1.0, 2.0), [2.0, 1.0]);
        assert_eq!(compute_aspect_scale(1.0, 0.5), [1.0, 2.0]);
        assert_eq!(compute_aspect_scale(1.5, 1.5), [1.0, 1.0]);
    }
}
