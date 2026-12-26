#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod cache;
mod cd_detector;
mod dicom_decode;
mod dicom_index;
mod domain;
mod io_scheduler;
mod mpr;
mod renderer;

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;

const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icon_256.png");

fn load_app_icon() -> Option<Arc<egui::IconData>> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some(Arc::new(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    }))
}

fn main() -> eframe::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // Ignore flag-style arguments such as macOS LaunchServices `-psn_0_...`.
    let initial_dir: Option<PathBuf> = std::env::args_os()
        .skip(1)
        .find(|arg| !arg.to_string_lossy().starts_with('-'))
        .map(PathBuf::from);

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("SpeedyPACS")
        .with_inner_size([1340.0, 860.0])
        .with_min_inner_size([960.0, 640.0])
        .with_drag_and_drop(true);

    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(icon);
    }

    let native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "SpeedyPACS",
        native_options,
        Box::new(move |cc| Ok(Box::new(app::DcmApp::new(cc, initial_dir)))),
    )
}
