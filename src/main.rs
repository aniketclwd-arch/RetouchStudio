// Release builds are GUI apps: no console window behind the main window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod bundle;
mod face_detect;
mod gpu_retouch;
mod models;
#[cfg(test)]
mod perf_check;
mod preview;
mod restore;
mod retouch;
mod settings;
mod video;

use app::RetouchApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    // Unpack bundled ffmpeg / ONNX Runtime / models (single-file build) before anything uses them.
    bundle::init();

    // Direct3D 12 / Vulkan via wgpu first (works on any DX12 GPU, and on the WARP software
    // renderer when there is no GPU driver); OpenGL as a last resort.
    match run(eframe::Renderer::Wgpu) {
        Ok(()) => Ok(()),
        Err(e) => {
            eprintln!("wgpu renderer failed ({e}); retrying with OpenGL");
            run(eframe::Renderer::Glow)
        }
    }
}

fn run(renderer: eframe::Renderer) -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 780.0])
            .with_min_inner_size([900.0, 600.0])
            .with_title("Retouch Studio")
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "CapCut Retouch Studio",
        options,
        Box::new(|cc| {
            // Optional: `capcut_retouch.exe <video>` opens a video on launch.
            let initial = std::env::args_os().nth(1).map(std::path::PathBuf::from);
            Ok(Box::new(RetouchApp::new(cc, initial)))
        }),
    )
}
