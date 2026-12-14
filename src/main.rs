mod app;
mod face_detect;
mod gpu_retouch;
mod models;
mod restore;
mod retouch;
mod settings;
mod video;

use app::RetouchApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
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
