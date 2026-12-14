use crate::face_detect::FaceDetectorOnnx;
use crate::models::{self, ModelId, SharedDownload, MODELS};
use crate::preview::{Cmd, Event, FaceOverlay, PreviewWorker};
use crate::restore::FaceRestorer;
use crate::settings::{AiConfig, Device, Hardware, QualityTier, RestorePreview, Settings};
use crate::gpu_retouch::RetouchGpu;
use crate::retouch::{RetouchParams, RetouchTab};
use crate::video::{FrameStream, VideoEncoder, VideoInfo};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ACCENT: egui::Color32 = egui::Color32::from_rgb(0, 224, 210);
const BG_DEEP: egui::Color32 = egui::Color32::from_rgb(16, 17, 20);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(23, 24, 29);
const BG_CARD: egui::Color32 = egui::Color32::from_rgb(31, 33, 40);
const BG_CARD_HOVER: egui::Color32 = egui::Color32::from_rgb(42, 45, 55);
const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(46, 49, 58);
const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(240, 242, 246);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(142, 148, 164);
/// Timeline strip for rendered preview frames.
const RENDERED: egui::Color32 = egui::Color32::from_rgb(96, 200, 120);

struct ExportStatus {
    running: bool,
    progress: f32,
    message: String,
    done_path: Option<PathBuf>,
    error: Option<String>,
}

impl Default for ExportStatus {
    fn default() -> Self {
        Self {
            running: false,
            progress: 0.0,
            message: String::new(),
            done_path: None,
            error: None,
        }
    }
}

pub struct RetouchApp {
    /// Decoding, face tracking and retouching for the preview run here, off the UI thread.
    preview: PreviewWorker,
    gpu_error: Option<String>,

    video: Option<VideoInfo>,
    current_time: f64,
    playing: bool,
    /// A video is being opened (probe + first frame).
    opening: bool,
    /// AI models are (re)loading on the worker.
    models_loading: bool,
    detector_gpu: bool,
    /// `Some(uses_gpu)` when AI face restore is available.
    restorer: Option<bool>,

    settings: Settings,
    settings_draft: Settings,
    show_settings: bool,
    hardware: Hardware,
    ai_cfg: AiConfig,
    downloads: SharedDownload,
    seen_downloads: u32,
    faces: Vec<FaceOverlay>,
    /// Cache generation and frame index on screen.
    shown: Option<(u64, u32)>,
    /// The frame for the current position is still being rendered.
    frame_pending: bool,
    /// Playback clock: wall time and video time when playback started.
    play_clock: (Instant, f64),
    /// Playback reached the end (Play starts over).
    at_end: bool,
    sent_playhead: Option<(u32, bool)>,
    /// Rendered parts of the video as fractions of its length, for the timeline.
    render_ranges: Vec<(f32, f32)>,
    rendered_frac: f32,

    preview_tex: Option<egui::TextureHandle>,
    before_tex: Option<egui::TextureHandle>,

    params: RetouchParams,
    active_tab: RetouchTab,
    split_compare: bool,
    split_pos: f32,
    show_landmarks: bool,
    hold_original: bool,
    hold_original_key: bool,
    fullscreen: bool,
    last_pointer_move: Instant,
    /// Frames rendered so far (used to maximize the window once it exists).
    frame_count: u64,

    export_status: Arc<Mutex<ExportStatus>>,
    export_cancel: Arc<AtomicBool>,
    status_msg: String,
}

impl RetouchApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_video: Option<PathBuf>) -> Self {
        configure_studio_theme(&cc.egui_ctx);

        let (gpu, gpu_error) = match RetouchGpu::new() {
            Ok(g) => (Some(g), None),
            Err(e) => (None, Some(format!("GPU init failed: {e}"))),
        };
        let hardware = Hardware::detect(gpu.as_ref().map(|g| &g.adapter_info));
        let settings = Settings::load();
        let ai_cfg = AiConfig::resolve(&settings, &hardware);
        let preview = PreviewWorker::start(gpu, cc.egui_ctx.clone());
        let mut app = Self {
            preview,
            gpu_error,
            video: None,
            current_time: 0.0,
            playing: false,
            opening: false,
            models_loading: false,
            detector_gpu: false,
            restorer: None,
            settings_draft: settings.clone(),
            settings,
            show_settings: false,
            hardware,
            ai_cfg,
            downloads: SharedDownload::default(),
            seen_downloads: 0,
            faces: Vec::new(),
            shown: None,
            frame_pending: false,
            play_clock: (Instant::now(), 0.0),
            at_end: false,
            sent_playhead: None,
            render_ranges: Vec::new(),
            rendered_frac: 0.0,
            preview_tex: None,
            before_tex: None,
            params: RetouchParams::preset_natural(),
            active_tab: RetouchTab::Face,
            split_compare: false,
            split_pos: 0.5,
            show_landmarks: false,
            hold_original: false,
            hold_original_key: false,
            fullscreen: false,
            last_pointer_move: Instant::now(),
            frame_count: 0,
            export_status: Arc::new(Mutex::new(ExportStatus::default())),
            export_cancel: Arc::new(AtomicBool::new(false)),
            status_msg: "Ready — open or drop a video to begin".to_string(),
        };
        app.send_params();
        app.load_ai_models();
        if let Some(e) = crate::bundle::error() {
            app.status_msg = format!("Could not unpack the bundled tools and models: {e}");
        }
        if let Some(path) = initial_video {
            app.open_video(path);
        }
        app
    }

    /// (Re)create the AI models for the current settings, on the preview worker.
    /// The worker falls back to Lite if anything fails and reports what it loaded.
    fn load_ai_models(&mut self) {
        self.ai_cfg = AiConfig::resolve(&self.settings, &self.hardware);
        self.models_loading = true;
        self.preview.send(Cmd::LoadModels(self.ai_cfg.clone()));
    }

    fn send_params(&self) {
        self.preview.send(Cmd::Params(self.params.clone(), self.settings.restore_preview));
    }

    fn ai_status_text(&self) -> String {
        if self.models_loading {
            return format!("AI: {} · loading…", self.ai_cfg.tier.label());
        }
        let dev = if self.detector_gpu { "GPU" } else { "CPU" };
        let restore = match self.restorer {
            Some(gpu) => format!(" · Restore {}", if gpu { "GPU" } else { "CPU" }),
            None => String::new(),
        };
        format!("AI: {} · {}{}", self.ai_cfg.tier.label(), dev, restore)
    }

    /// Apply what the preview worker reported, advance the playback clock and show the
    /// rendered frame for the current position.
    fn poll_preview(&mut self, ctx: &egui::Context) {
        while let Some(ev) = self.preview.try_recv() {
            match ev {
                Event::Opened(Ok(info)) => {
                    self.opening = false;
                    self.status_msg = video_summary(&info);
                    self.current_time = 0.0;
                    self.at_end = false;
                    self.shown = None;
                    self.video = Some(info);
                }
                Event::Opened(Err(e)) => {
                    self.opening = false;
                    self.status_msg = format!("Failed to open video: {e}");
                }
                Event::Rotated(info) => {
                    self.status_msg = video_summary(&info);
                    self.video = Some(info);
                }
                Event::Models(m) => {
                    self.models_loading = false;
                    self.ai_cfg = m.cfg;
                    self.detector_gpu = m.detector_gpu;
                    self.restorer = m.restorer;
                    if let Some(e) = m.error {
                        self.status_msg = format!("AI models failed to load ({e}); using Lite mode");
                    }
                }
                Event::Error(e) => self.status_msg = e,
            }
        }
        let Some(info) = self.video.clone() else { return };
        let fps = info.fps.max(1.0);

        let (total, ranges, rendered) = {
            let c = self.preview.cache();
            (c.total.max(1), c.ranges(), c.rendered())
        };

        // Real-time clock: the video always plays at its own speed.
        if self.playing {
            let t = self.playback_time();
            let end = total as f64 / fps;
            if t >= end {
                self.playing = false;
                self.at_end = true;
                self.current_time = ((total - 1) as f64 / fps).min(info.duration);
            } else {
                self.current_time = t;
            }
            ctx.request_repaint();
        }
        let idx = self.frame_index(self.current_time, total);
        if self.sent_playhead != Some((idx, self.playing)) {
            self.sent_playhead = Some((idx, self.playing));
            self.preview.send(Cmd::Playhead { frame: idx, playing: self.playing });
        }

        // Show the frame for this position once it is rendered.
        let (gen, cached) = {
            let c = self.preview.cache();
            (c.gen, c.get(idx))
        };
        if self.shown != Some((gen, idx)) {
            if let Some(f) = cached {
                if let Some((before, after)) = f.decode() {
                    let before = egui::ColorImage::from_rgba_unmultiplied(f.size, &before);
                    let after = egui::ColorImage::from_rgba_unmultiplied(f.size, &after);
                    match (&mut self.before_tex, &mut self.preview_tex) {
                        (Some(b), Some(a)) if b.size() == f.size => {
                            b.set(before, Default::default());
                            a.set(after, Default::default());
                        }
                        _ => {
                            self.before_tex = Some(ctx.load_texture("before_frame", before, Default::default()));
                            self.preview_tex = Some(ctx.load_texture("after_frame", after, Default::default()));
                        }
                    }
                    self.faces = f.faces.clone();
                    self.shown = Some((gen, idx));
                }
            }
        }
        self.frame_pending = self.shown != Some((gen, idx));

        self.rendered_frac = rendered as f32 / total as f32;
        self.render_ranges = ranges
            .into_iter()
            .map(|(a, b)| (a as f32 / total as f32, b as f32 / total as f32))
            .collect();
        if self.rendered_frac < 1.0 && !self.playing {
            // Keep the rendered-range bar moving while the worker renders ahead.
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }

    /// Position of the playback clock (or the paused position).
    fn playback_time(&self) -> f64 {
        if self.playing {
            self.play_clock.1 + self.play_clock.0.elapsed().as_secs_f64()
        } else {
            self.current_time
        }
    }

    fn frame_index(&self, t: f64, total: u32) -> u32 {
        let fps = self.video.as_ref().map(|v| v.fps.max(1.0)).unwrap_or(30.0);
        ((t * fps + 1e-6).floor().max(0.0) as u32).min(total.saturating_sub(1))
    }
    fn poll_downloads(&mut self, ctx: &egui::Context) {
        let (active, finished, err) = {
            let d = self.downloads.lock().unwrap();
            (d.active.is_some(), d.finished_count, d.error.clone())
        };
        if active {
            ctx.request_repaint_after(Duration::from_millis(150));
        }
        if finished != self.seen_downloads {
            self.seen_downloads = finished;
            if err.is_none() {
                // A new model arrived: reload so Auto / the chosen tier can use it.
                self.load_ai_models();
                self.status_msg = format!("Model installed. {}", self.ai_status_text());
            }
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        let mut open = true;
        let mut apply = false;
        let mut close = false;
        let preview_cfg = AiConfig::resolve(&self.settings_draft, &self.hardware);
        let dl = {
            let d = self.downloads.lock().unwrap();
            (d.active, d.done_bytes, d.total_bytes, d.error.clone())
        };
        egui::Window::new("Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(520.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.set_width(520.0);
                egui::ScrollArea::vertical().max_height(ctx.screen_rect().height() * 0.75).show(ui, |ui| {
                    // ---- Hardware ----
                    section_card(ui, "THIS COMPUTER", |ui| {
                        let hw = &self.hardware;
                        ui.label(egui::RichText::new(format!(
                            "{}  ·  {} CPU threads  ·  {:.1} GB RAM",
                            if hw.gpu_name.is_empty() { "Unknown GPU" } else { &hw.gpu_name },
                            hw.cpu_cores,
                            hw.ram_gb
                        )).size(12.0).color(TEXT_PRIMARY));
                        ui.label(egui::RichText::new(format!(
                            "{}  ·  Recommended tier: {}",
                            if hw.gpu_discrete { "Dedicated GPU" } else if hw.gpu_software { "No GPU (software rendering)" } else { "Integrated GPU" },
                            hw.recommended_tier().label()
                        )).size(11.5).color(TEXT_MUTED));
                    });
                    ui.add_space(10.0);

                    // ---- Quality tier ----
                    section_card(ui, "AI QUALITY", |ui| {
                        for tier in [QualityTier::Auto, QualityTier::Lite, QualityTier::Balanced, QualityTier::Quality] {
                            let selected = self.settings_draft.tier == tier;
                            let title = if tier == QualityTier::Auto {
                                format!("Auto (uses {})", self.hardware.recommended_tier().label())
                            } else {
                                tier.label().to_string()
                            };
                            if preset_card(ui, &title, tier.description(), selected) {
                                self.settings_draft.tier = tier;
                            }
                            ui.add_space(4.0);
                        }
                    });
                    ui.add_space(10.0);

                    // ---- Advanced ----
                    section_card(ui, "PERFORMANCE", |ui| {
                        ui.spacing_mut().slider_width = 200.0;
                        egui::Grid::new("perf_grid").num_columns(2).spacing([16.0, 8.0]).show(ui, |ui| {
                            ui.label(egui::RichText::new("AI device").size(12.5).color(TEXT_PRIMARY));
                            ui.horizontal(|ui| {
                                for d in [Device::Auto, Device::Gpu, Device::Cpu] {
                                    ui.selectable_value(&mut self.settings_draft.device, d, d.label());
                                }
                            });
                            ui.end_row();

                            ui.label(egui::RichText::new("CPU threads").size(12.5).color(TEXT_PRIMARY))
                                .on_hover_text("Threads used by the AI models when running on the CPU. 0 = automatic");
                            ui.add(egui::Slider::new(&mut self.settings_draft.cpu_threads, 0..=16)
                                .custom_formatter(|v, _| if v < 0.5 { "Auto".into() } else { format!("{v:.0}") }));
                            ui.end_row();

                            ui.label(egui::RichText::new("Face parsing every").size(12.5).color(TEXT_PRIMARY))
                                .on_hover_text("How often the AI skin mask is refreshed. Higher = faster, slightly less precise on fast motion. 0 = automatic");
                            ui.add(egui::Slider::new(&mut self.settings_draft.parse_interval, 0..=8)
                                .custom_formatter(|v, _| if v < 0.5 { "Auto".into() } else if v < 1.5 { "frame".into() } else { format!("{v:.0} frames") }));
                            ui.end_row();

                            ui.label(egui::RichText::new("Max faces").size(12.5).color(TEXT_PRIMARY))
                                .on_hover_text("How many faces are retouched at once");
                            ui.add(egui::Slider::new(&mut self.settings_draft.max_faces, 1..=crate::face_detect::MAX_FACES));
                            ui.end_row();

                            ui.label(egui::RichText::new("Face restore preview").size(12.5).color(TEXT_PRIMARY))
                                .on_hover_text("AI face restore is heavy. Choose when it runs in the preview; export always uses it");
                            ui.horizontal(|ui| {
                                for r in [RestorePreview::Off, RestorePreview::WhenPaused, RestorePreview::Always] {
                                    ui.selectable_value(&mut self.settings_draft.restore_preview, r, r.label());
                                }
                            });
                            ui.end_row();
                        });
                    });
                    ui.add_space(10.0);

                    // ---- Effective configuration ----
                    section_card(ui, "WHAT WILL RUN", |ui| {
                        let det = match preview_cfg.detector {
                            crate::settings::DetectorKind::Scrfd => "SCRFD 2.5G",
                            crate::settings::DetectorKind::UltraFace => "UltraFace RFB-320",
                        };
                        let lines = [
                            format!("Tier: {}  ·  Device: {}", preview_cfg.tier.label(), if preview_cfg.use_gpu { "GPU" } else { "CPU" }),
                            format!("Face detector: {det}  ·  Landmarks: 106-point"),
                            format!("Skin mask: {}", if preview_cfg.parser {
                                format!("AI face parsing (BiSeNet), every {} frame(s)", preview_cfg.parse_interval)
                            } else { "Landmark geometry".to_string() }),
                            format!("AI face restore: {}", if preview_cfg.restore { "Available (GPEN)" } else { "Off" }),
                        ];
                        for l in lines {
                            ui.label(egui::RichText::new(l).size(12.0).color(TEXT_PRIMARY));
                        }
                        for n in &preview_cfg.notes {
                            ui.label(egui::RichText::new(format!("• {n}")).size(11.5).color(egui::Color32::from_rgb(240, 180, 60)));
                        }
                    });
                    ui.add_space(10.0);

                    // ---- Models ----
                    section_card(ui, "AI MODELS", |ui| {
                        for m in MODELS.iter() {
                            let installed = models::is_installed(m.id);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(m.name).size(12.5).strong().color(TEXT_PRIMARY));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if installed {
                                        ui.label(egui::RichText::new("Installed").size(11.5).color(ACCENT));
                                    } else if m.url.is_empty() {
                                        ui.label(egui::RichText::new("Missing (reinstall the app)").size(11.5)
                                            .color(egui::Color32::from_rgb(240, 110, 90)));
                                    } else if dl.0 == Some(m.id) {
                                        let frac = if dl.2 > 0 { dl.1 as f32 / dl.2 as f32 } else { 0.0 };
                                        ui.add(egui::ProgressBar::new(frac).desired_width(120.0).show_percentage());
                                    } else if ui
                                        .add_enabled(dl.0.is_none(), egui::Button::new("Download"))
                                        .clicked()
                                    {
                                        models::start_download(m.id, self.downloads.clone());
                                    }
                                });
                            });
                            let size = if m.url.is_empty() {
                                "Bundled".to_string()
                            } else {
                                format!("{:.1} MB", m.size as f64 / 1_048_576.0)
                            };
                            ui.add(egui::Label::new(
                                egui::RichText::new(format!("{}  ·  {}  ·  {}", m.purpose, size, m.license))
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            ).wrap());
                            ui.add_space(6.0);
                        }
                        if let Some(e) = &dl.3 {
                            ui.label(egui::RichText::new(format!("Download failed: {e}")).size(11.5)
                                .color(egui::Color32::from_rgb(240, 110, 90)));
                        }
                        ui.horizontal(|ui| {
                            let missing: Vec<ModelId> = MODELS
                                .iter()
                                .filter(|m| !m.url.is_empty() && !models::is_installed(m.id))
                                .map(|m| m.id)
                                .collect();
                            if !missing.is_empty()
                                && ui.add_enabled(dl.0.is_none(), egui::Button::new("Download all missing")).clicked()
                            {
                                models::start_download_many(missing, self.downloads.clone());
                            }
                            if ui.button("Open models folder").clicked() {
                                let dir = models::models_dir();
                                let _ = std::fs::create_dir_all(&dir);
                                let _ = std::process::Command::new("explorer").arg(dir).spawn();
                            }
                        });
                    });
                });
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    let dirty = self.settings_draft != self.settings;
                    let apply_btn = egui::Button::new(
                        egui::RichText::new("Apply").strong().color(if dirty { egui::Color32::BLACK } else { TEXT_MUTED }),
                    )
                    .fill(if dirty { ACCENT } else { BG_CARD })
                    .corner_radius(6.0);
                    if ui.add_enabled(dirty, apply_btn).clicked() {
                        apply = true;
                    }
                    if ui.button("Reset to defaults").clicked() {
                        self.settings_draft = Settings::default();
                    }
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                });
            });
        if apply {
            self.settings = self.settings_draft.clone();
            let saved = self.settings.save();
            self.send_params();
            self.load_ai_models();
            self.status_msg = match saved {
                Ok(()) => format!("Settings saved. {}", self.ai_status_text()),
                Err(e) => format!("Settings applied but could not be saved: {e}"),
            };
        }
        if close || !open {
            self.show_settings = false;
        }
    }

    fn open_video(&mut self, path: PathBuf) {
        self.playing = false;
        self.opening = true;
        self.status_msg = format!(
            "Opening {}…",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
        self.preview.send(Cmd::Open(path));
    }

    fn seek_to(&mut self, t: f64) {
        let Some(info) = &self.video else {
            return;
        };
        self.playing = false;
        self.at_end = false;
        self.current_time = t.clamp(0.0, info.duration.max(0.0));
    }

    fn toggle_play(&mut self) {
        let Some(info) = &self.video else {
            return;
        };
        if self.playing {
            self.current_time = self.playback_time().min(info.duration);
            self.playing = false;
        } else {
            // Finished (or parked on the last frame): play again from the start.
            let total = self.preview.cache().total.max(1);
            if self.at_end || self.frame_index(self.current_time, total) + 1 >= total {
                self.current_time = 0.0;
            }
            self.at_end = false;
            self.play_clock = (Instant::now(), self.current_time);
            self.playing = true;
        }
    }
    /// Turn the video by quarter clockwise quarter turns (3 = 90° counter-clockwise).
    fn rotate_by(&mut self, quarter: u8) {
        if let Some(info) = &self.video {
            let q = (info.rotation + quarter) % 4;
            self.preview.send(Cmd::Rotate(q));
        }
    }
    fn start_export(&mut self, output_path: PathBuf) {
        let Some(info) = self.video.clone() else {
            return;
        };
        let params = self.params.clone();
        let ai_cfg = self.ai_cfg.clone();
        let status = Arc::clone(&self.export_status);
        let cancel = Arc::clone(&self.export_cancel);
        cancel.store(false, Ordering::SeqCst);

        {
            let mut st = status.lock().unwrap();
            st.running = true;
            st.progress = 0.0;
            st.message = "Initializing GPU & FFmpeg export...".to_string();
            st.done_path = None;
            st.error = None;
        }

        std::thread::spawn(move || {
            let result = (|| -> anyhow::Result<()> {
                let mut gpu = RetouchGpu::new()?;
                let mut detector = FaceDetectorOnnx::new(&ai_cfg)?;
                let mut restorer = if ai_cfg.restore && params.face_restore > 0.5 {
                    Some(FaceRestorer::new(ai_cfg.use_gpu, ai_cfg.threads)?)
                } else {
                    None
                };
                let mut stream = FrameStream::open(&info, 0.0, (info.width, info.height))?;
                let mut encoder = VideoEncoder::open(&info, &output_path)?;

                let frame_bytes = (info.width * info.height * 4) as usize;
                let mut buf = vec![0u8; frame_bytes];
                let mut count: u64 = 0;

                while stream.next_frame(&mut buf)? {
                    if cancel.load(Ordering::SeqCst) {
                        anyhow::bail!("Export cancelled");
                    }
                    let det = detector.detect(&buf, info.width, info.height);
                    if let Some(r) = restorer.as_mut() {
                        r.apply(&mut buf, info.width, info.height, &det.faces, params.face_restore / 100.0)?;
                    }
                    let out = gpu.process_frame(
                        &buf,
                        info.width,
                        info.height,
                        &params,
                        &det.faces,
                    )?;
                    encoder.write_frame(&out)?;
                    count += 1;

                    let mut st = status.lock().unwrap();
                    st.progress = (count as f32 / info.total_frames.max(1) as f32).min(0.99);
                    st.message = format!(
                        "Exporting {:.0}%  ·  frame {count} / {}",
                        st.progress * 100.0,
                        info.total_frames
                    );
                }

                encoder.finish()?;
                Ok(())
            })();

            let mut st = status.lock().unwrap();
            st.running = false;
            match result {
                Ok(()) => {
                    st.progress = 1.0;
                    st.message = "Export complete!".to_string();
                    st.done_path = Some(output_path);
                }
                Err(e) => {
                    st.error = Some(format!("{e}"));
                    st.message = format!("Export failed: {e}");
                }
            }
        });
    }
}

impl RetouchApp {
    fn set_fullscreen(&mut self, ctx: &egui::Context, on: bool) {
        if self.fullscreen != on {
            self.fullscreen = on;
            self.last_pointer_move = Instant::now();
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
        }
    }

    fn handle_input(&mut self, ctx: &egui::Context) {
        // Drag & drop a video file onto the window.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            self.open_video(path);
        }

        if ctx.input(|i| i.pointer.delta() != egui::Vec2::ZERO || i.pointer.any_down()) {
            self.last_pointer_move = Instant::now();
        }
        if ctx.wants_keyboard_input() {
            return;
        }
        let (key_f, key_esc) = ctx.input(|i| (i.key_pressed(egui::Key::F), i.key_pressed(egui::Key::Escape)));
        if key_f && self.video.is_some() {
            self.set_fullscreen(ctx, !self.fullscreen);
        }
        if key_esc && self.fullscreen {
            self.set_fullscreen(ctx, false);
        }
        let (space, left, right, hold_b, toggle_c, toggle_m, home) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_down(egui::Key::B),
                i.key_pressed(egui::Key::C),
                i.key_pressed(egui::Key::M),
                i.key_pressed(egui::Key::Home),
            )
        });
        if let Some(shift) = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Key { key: egui::Key::R, pressed: true, repeat: false, modifiers, .. } => Some(modifiers.shift),
                _ => None,
            })
        }) {
            self.rotate_by(if shift { 3 } else { 1 });
        }
        self.hold_original_key = hold_b;
        if self.video.is_none() {
            return;
        }
        if space {
            self.toggle_play();
        }
        if toggle_c {
            self.split_compare = !self.split_compare;
        }
        if toggle_m {
            self.show_landmarks = !self.show_landmarks;
        }
        let fps = self.video.as_ref().map(|v| v.fps.max(1.0)).unwrap_or(30.0);
        if left || right {
            self.playing = false;
            let dt = if left { -1.0 / fps } else { 1.0 / fps };
            self.seek_to(self.current_time + dt);
        }
        if home {
            self.playing = false;
            self.seek_to(0.0);
        }
    }
}

impl eframe::App for RetouchApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Maximize once the native window is fully up. Doing it at creation time
        // (`with_maximized`) on Windows marks the window maximized but keeps its old size.
        if self.frame_count < 5 {
            ctx.request_repaint();
        } else if self.frame_count == 5 {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
        }
        self.frame_count += 1;

        self.handle_input(ctx);
        self.poll_downloads(ctx);
        self.settings_window(ctx);
        self.poll_preview(ctx);

        if self.playing {
            ctx.request_repaint();
        }

        let export_snapshot = {
            let st = self.export_status.lock().unwrap();
            (
                st.running,
                st.progress,
                st.message.clone(),
                st.done_path.clone(),
                st.error.clone(),
            )
        };
        if export_snapshot.0 {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        // --- TOP STUDIO HEADER BAR ---
        egui::TopBottomPanel::top("top_bar")
            .exact_height(52.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show_animated(ctx, !self.fullscreen, |ui| {
                ui.horizontal_centered(|ui| {
                    // Brand Pill
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgba_unmultiplied(0, 224, 210, 24))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("RETOUCH STUDIO")
                                    .strong()
                                    .size(13.0)
                                    .color(ACCENT),
                            );
                        });

                    ui.add_space(8.0);

                    let open_btn = egui::Button::new(
                        egui::RichText::new("Open Video").size(13.0).color(TEXT_PRIMARY),
                    )
                    .fill(BG_CARD)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(6.0);
                    if ui.add(open_btn).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm"])
                            .pick_file()
                        {
                            self.open_video(path);
                        }
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    toggle_pill(ui, &mut self.split_compare, "Split Compare");
                    let hold_btn = egui::Button::new(
                        egui::RichText::new("Hold: Original")
                            .size(12.5)
                            .color(if self.hold_original {
                                egui::Color32::BLACK
                            } else {
                                TEXT_PRIMARY
                            }),
                    )
                    .fill(if self.hold_original { ACCENT } else { BG_CARD })
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(6.0);
                    self.hold_original = ui.add(hold_btn).is_pointer_button_down_on();

                    toggle_pill(ui, &mut self.show_landmarks, "Face Mesh");
                    if self.video.is_some() {
                        let fs_btn = egui::Button::new(
                            egui::RichText::new("Fullscreen").size(12.5).color(TEXT_PRIMARY),
                        )
                        .fill(BG_CARD)
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(6.0);
                        if ui.add(fs_btn).on_hover_text("Full-screen preview (F)").clicked() {
                            self.set_fullscreen(ctx, true);
                        }
                        let rotation = self.video.as_ref().map(|v| v.rotation).unwrap_or(0);
                        for (label, quarter, hint) in [
                            ("Rotate Left", 3u8, "Rotate 90° counter-clockwise (Shift+R)"),
                            ("Rotate Right", 1u8, "Rotate 90° clockwise (R)"),
                        ] {
                            let b = egui::Button::new(
                                egui::RichText::new(label).size(12.5).color(TEXT_PRIMARY),
                            )
                            .fill(BG_CARD)
                            .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(6.0);
                            if ui
                                .add(b)
                                .on_hover_text(format!("{hint}. Applies to the preview and the export."))
                                .clicked()
                            {
                                self.rotate_by(quarter);
                            }
                        }
                        if rotation != 0 {
                            ui.label(
                                egui::RichText::new(match rotation { 1 => "90° right", 2 => "180°", _ => "90° left" })
                                    .size(12.0)
                                    .color(ACCENT),
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_export = self.video.is_some() && !export_snapshot.0;
                        let export_btn = egui::Button::new(
                            egui::RichText::new("Export MP4")
                                .strong()
                                .size(13.0)
                                .color(if can_export {
                                    egui::Color32::BLACK
                                } else {
                                    TEXT_MUTED
                                }),
                        )
                        .fill(if can_export { ACCENT } else { BG_CARD })
                        .corner_radius(6.0);

                        let export_clicked = ui.add_enabled(can_export, export_btn).clicked();
                        let settings_btn = egui::Button::new(
                            egui::RichText::new("Settings").size(12.5).color(TEXT_PRIMARY),
                        )
                        .fill(if self.show_settings { BG_CARD_HOVER } else { BG_CARD })
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(6.0);
                        if ui.add(settings_btn).on_hover_text("AI quality, device and models").clicked() {
                            self.settings_draft = self.settings.clone();
                            self.show_settings = !self.show_settings;
                        }
                        ui.label(egui::RichText::new(self.ai_status_text()).size(11.5).color(TEXT_MUTED));
                        if export_clicked {
                            if let Some(info) = &self.video {
                                let default_name = info
                                    .path
                                    .file_stem()
                                    .map(|s| format!("{}_retouched.mp4", s.to_string_lossy()))
                                    .unwrap_or_else(|| "retouched.mp4".to_string());
                                if let Some(out) = rfd::FileDialog::new()
                                    .set_file_name(&default_name)
                                    .add_filter("MP4 Video", &["mp4"])
                                    .save_file()
                                {
                                    self.playing = false;
                                    self.start_export(out);
                                }
                            }
                        }

                    });
                });
            });

        // --- RIGHT INSPECTOR PANEL ---
        egui::SidePanel::right("retouch_panel")
            .exact_width(368.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show_animated(ctx, !self.fullscreen, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Retouch")
                            .strong()
                            .size(16.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let reset_btn = egui::Button::new(
                            egui::RichText::new("Reset All").size(12.0).color(TEXT_MUTED),
                        )
                        .fill(BG_CARD)
                        .corner_radius(5.0);
                        if ui.add(reset_btn).clicked() {
                            self.params = RetouchParams::default();
                            self.send_params();
                        }
                    });
                });

                ui.add_space(10.0);

                // Segmented Pill Tabs
                egui::Frame::new()
                    .fill(BG_DEEP)
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::same(4))
                    .show(ui, |ui| {
                ui.columns(4, |cols| {
                    tab_pill(&mut cols[0], &mut self.active_tab, RetouchTab::Face, "Beautify");
                    tab_pill(&mut cols[1], &mut self.active_tab, RetouchTab::Reshape, "Reshape");
                    tab_pill(&mut cols[2], &mut self.active_tab, RetouchTab::Enhance, "Enhance");
                    tab_pill(&mut cols[3], &mut self.active_tab, RetouchTab::Presets, "Presets");
                });
                    });

                ui.add_space(12.0);

                let mut changed = false;
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        match self.active_tab {
                            RetouchTab::Face => {
                                section_card(ui, "SKIN", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Smooth",
                                        &mut self.params.smooth,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Even skin tone",
                                        &mut self.params.even_skin,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Brighten",
                                        &mut self.params.brighten,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Whiten",
                                        &mut self.params.whiten,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                });
                                ui.add_space(10.0);
                                section_card(ui, "FEATURES", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Remove dark circles",
                                        &mut self.params.dark_circles,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Remove smile lines",
                                        &mut self.params.smile_lines,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Brighten eyes",
                                        &mut self.params.eye_brighten,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Whiten teeth",
                                        &mut self.params.teeth_whiten,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Sharpen",
                                        &mut self.params.sharpen,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                });
                            }
                            RetouchTab::Reshape => {
                                section_card(ui, "FACE", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Slim face",
                                        &mut self.params.slim_face,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Small face",
                                        &mut self.params.face_small,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "V-shape jaw",
                                        &mut self.params.jawline,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Chin length",
                                        &mut self.params.chin,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                });
                                ui.add_space(10.0);
                                section_card(ui, "EYES, NOSE & LIPS", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Eye size",
                                        &mut self.params.eye_size,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Nose slim",
                                        &mut self.params.nose_slim,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Lip size",
                                        &mut self.params.lips,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                });
                            }
                            RetouchTab::Enhance => {
                                section_card(ui, "ONE-CLICK", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Auto enhance",
                                        &mut self.params.auto_enhance,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                });
                                ui.add_space(10.0);
                                section_card(ui, "LIGHT & COLOR", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Exposure",
                                        &mut self.params.exposure,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Contrast",
                                        &mut self.params.contrast,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Vibrance",
                                        &mut self.params.vibrance,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Warmth",
                                        &mut self.params.warmth,
                                        -100.0..=100.0,
                                        0.0,
                                        true,
                                    );
                                });
                                ui.add_space(10.0);
                                section_card(ui, "QUALITY", |ui| {
                                    changed |= studio_slider(
                                        ui,
                                        "Clarity",
                                        &mut self.params.clarity,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                    changed |= studio_slider(
                                        ui,
                                        "Denoise",
                                        &mut self.params.denoise,
                                        0.0..=100.0,
                                        0.0,
                                        false,
                                    );
                                });
                                ui.add_space(10.0);
                                section_card(ui, "AI FACE RESTORE", |ui| {
                                    let available = self.restorer.is_some();
                                    ui.add_enabled_ui(available, |ui| {
                                        changed |= studio_slider(
                                            ui,
                                            "AI face restore",
                                            &mut self.params.face_restore,
                                            0.0..=100.0,
                                            0.0,
                                            false,
                                        );
                                    });
                                    let note = if !available {
                                        if models::is_installed(ModelId::FaceRestore) {
                                            "Requires the Quality tier. Change it in Settings."
                                        } else {
                                            "Model not installed. Download it in Settings."
                                        }
                                    } else {
                                        match self.settings.restore_preview {
                                            RestorePreview::Off => "Preview is off; applied when exporting.",
                                            RestorePreview::WhenPaused => "Previewed when paused; always applied on export.",
                                            RestorePreview::Always => "Previewed live and applied on export.",
                                        }
                                    };
                                    ui.label(egui::RichText::new(note).size(11.0).color(TEXT_MUTED));
                                    if !available && ui.small_button("Open Settings").clicked() {
                                        self.settings_draft = self.settings.clone();
                                        self.show_settings = true;
                                    }
                                });
                            }
                            RetouchTab::Presets => {
                                section_card(ui, "ONE-CLICK STUDIO PRESETS", |ui| {
                                    if preset_card(
                                        ui,
                                        "Natural Beauty",
                                        "Subtle smoothing, dark circle and smile line cleanup",
                                        self.params == RetouchParams::preset_natural(),
                                    ) {
                                        self.params = RetouchParams::preset_natural();
                                        changed = true;
                                    }
                                    ui.add_space(6.0);
                                    if preset_card(
                                        ui,
                                        "Studio Glow",
                                        "Balanced bright complexion, crisp eyes & contour",
                                        self.params == RetouchParams::preset_studio_glow(),
                                    ) {
                                        self.params = RetouchParams::preset_studio_glow();
                                        changed = true;
                                    }
                                    ui.add_space(6.0);
                                    if preset_card(
                                        ui,
                                        "Portrait Clean",
                                        "Skin-only blemish & under-eye cleanup (zero reshape)",
                                        self.params == RetouchParams::preset_portrait_clean(),
                                    ) {
                                        self.params = RetouchParams::preset_portrait_clean();
                                        changed = true;
                                    }
                                    ui.add_space(6.0);
                                    if preset_card(
                                        ui,
                                        "Video Enhance",
                                        "Auto light & color, clarity and denoise (no face changes)",
                                        self.params == RetouchParams::preset_enhance(),
                                    ) {
                                        self.params = RetouchParams::preset_enhance();
                                        changed = true;
                                    }
                                    ui.add_space(6.0);
                                    if preset_card(
                                        ui,
                                        "Original (Off)",
                                        "Disable all retouch & reshape adjustments",
                                        self.params.is_identity(),
                                    ) {
                                        self.params = RetouchParams::default();
                                        changed = true;
                                    }
                                });
                            }
                        }

                        ui.add_space(14.0);

                        // AI Tracking Status Card
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(8.0)
                            .inner_margin(egui::Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let conf = self.faces.iter().map(|f| f.confidence).fold(0.0, f32::max);
                                    let n_faces = self.faces.iter().filter(|f| f.confidence > 0.15).count();
                                    let dot_color = if conf > 0.55 {
                                        ACCENT
                                    } else {
                                        egui::Color32::from_rgb(240, 180, 60)
                                    };
                                    let (rect, _) = ui.allocate_exact_size(
                                        egui::vec2(8.0, 8.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().circle_filled(rect.center(), 4.0, dot_color);
                                    ui.label(
                                        egui::RichText::new(if conf > 0.15 {
                                            if n_faces > 1 {
                                                format!("Tracking {n_faces} faces ({:.0}%)", conf * 100.0)
                                            } else {
                                                format!("Face locked ({:.0}%)", conf * 100.0)
                                            }
                                        } else {
                                            "Waiting for face in frame".to_string()
                                        })
                                        .size(12.0)
                                        .color(TEXT_MUTED),
                                    );
                                });
                            });
                    });

                if changed {
                    self.send_params();
                }
            });

        // --- BOTTOM TRANSPORT BAR ---
        egui::TopBottomPanel::bottom("transport_bar")
            .exact_height(72.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(16, 8)),
            )
            .show_animated(ctx, !self.fullscreen, |ui| {
                if let Some(info) = self.video.clone() {
                    ui.horizontal(|ui| {
                        let play_label = if self.playing { "Pause" } else { "Play" };
                        let play_btn = egui::Button::new(
                            egui::RichText::new(play_label)
                                .strong()
                                .size(12.5)
                                .color(egui::Color32::BLACK),
                        )
                        .fill(ACCENT)
                        .corner_radius(6.0)
                        .min_size(egui::vec2(64.0, 26.0));
                        if ui.add(play_btn).clicked() {
                            self.toggle_play();
                        }

                        let fps = info.fps.max(1.0);
                        for (label, dt, hint) in [("◀", -1.0 / fps, "Previous frame (Left arrow)"), ("▶", 1.0 / fps, "Next frame (Right arrow)")] {
                            let b = egui::Button::new(egui::RichText::new(label).size(11.0).color(TEXT_PRIMARY))
                                .fill(BG_CARD)
                                .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .corner_radius(6.0)
                                .min_size(egui::vec2(28.0, 26.0));
                            if ui.add(b).on_hover_text(hint).clicked() {
                                self.playing = false;
                                self.seek_to(self.current_time + dt);
                            }
                        }

                        ui.add_space(8.0);
                        let avail_w = (ui.available_width() - 130.0).max(120.0);
                        if let Some(t) = timeline_scrubber(ui, avail_w, self.current_time, info.duration, &self.render_ranges) {
                            self.playing = false;
                            self.seek_to(t);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} / {}",
                                    format_time(self.current_time),
                                    format_time(info.duration)
                                ))
                                .monospace()
                                .size(12.0)
                                .color(TEXT_PRIMARY),
                            );
                        });
                    });
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let msg = if let Some(err) = &self.gpu_error {
                        err.as_str()
                    } else if !export_snapshot.2.is_empty() {
                        export_snapshot.2.as_str()
                    } else {
                        self.status_msg.as_str()
                    };
                    ui.label(egui::RichText::new(msg).size(11.5).color(TEXT_MUTED));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new("Space play  ·  Left/Right frame  ·  hold B original  ·  C compare  ·  M mesh  ·  R / Shift+R rotate  ·  F full screen")
                                .size(11.0)
                                .color(egui::Color32::from_rgb(98, 104, 120)),
                        );
                    });
                });
            });

        // --- CENTER PREVIEW VIEWPORT ---
        let fullscreen = self.fullscreen;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(if fullscreen { egui::Color32::BLACK } else { BG_DEEP })
                    .inner_margin(egui::Margin::same(if fullscreen { 0 } else { 16 })),
            )
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let Some(after_tex) = &self.preview_tex else {
                    ui.centered_and_justified(|ui| {
                        egui::Frame::new()
                            .fill(BG_PANEL)
                            .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(12.0)
                            .inner_margin(egui::Margin::symmetric(32, 24))
                            .show(ui, |ui| {
                                ui.vertical_centered(|ui| {
                                    if self.opening || self.video.is_some() {
                                        ui.spinner();
                                        ui.add_space(6.0);
                                        ui.label(
                                            egui::RichText::new("Opening video…")
                                                .size(14.0)
                                                .color(TEXT_PRIMARY),
                                        );
                                        return;
                                    }
                                    ui.label(
                                        egui::RichText::new("Retouch Studio")
                                            .strong()
                                            .size(18.0)
                                            .color(TEXT_PRIMARY),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        egui::RichText::new(
                                            "Drop a video here or click 'Open Video'.\nFace tracking, beautify and enhance run 100% offline on your GPU.",
                                        )
                                        .size(13.0)
                                        .color(TEXT_MUTED),
                                    );
                                });
                            });
                    });
                    return;
                };

                let tex_size = after_tex.size_vec2();
                let scale = (avail.x / tex_size.x).min(avail.y / tex_size.y);
                let draw_size = tex_size * scale;

                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
                let img_rect = egui::Rect::from_center_size(rect.center(), draw_size);
                let toggle_fs = resp.double_clicked() && !self.split_compare;
                let painter = ui.painter();

                // Subtle frame shadow/border around video
                painter.rect_stroke(
                    img_rect.expand(1.0),
                    2.0,
                    egui::Stroke::new(1.0_f32, BORDER_SUBTLE),
                    egui::StrokeKind::Outside,
                );

                // Interactive drag for split line
                if self.split_compare && (resp.dragged() || resp.clicked()) {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        self.split_pos =
                            ((pos.x - img_rect.min.x) / img_rect.width()).clamp(0.05, 0.95);
                    }
                }

                if self.hold_original || self.hold_original_key {
                    if let Some(before) = &self.before_tex {
                        painter.image(
                            before.id(),
                            img_rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                        draw_badge(painter, img_rect.min + egui::vec2(10.0, 10.0), "ORIGINAL");
                    }
                } else if self.split_compare {
                    if let Some(before) = &self.before_tex {
                        let split_x = img_rect.min.x + img_rect.width() * self.split_pos;
                        let left_rect = egui::Rect::from_min_max(
                            img_rect.min,
                            egui::pos2(split_x, img_rect.max.y),
                        );
                        let right_rect = egui::Rect::from_min_max(
                            egui::pos2(split_x, img_rect.min.y),
                            img_rect.max,
                        );
                        painter.image(
                            before.id(),
                            left_rect,
                            egui::Rect::from_min_max(
                                egui::pos2(0.0, 0.0),
                                egui::pos2(self.split_pos, 1.0),
                            ),
                            egui::Color32::WHITE,
                        );
                        painter.image(
                            after_tex.id(),
                            right_rect,
                            egui::Rect::from_min_max(
                                egui::pos2(self.split_pos, 0.0),
                                egui::pos2(1.0, 1.0),
                            ),
                            egui::Color32::WHITE,
                        );
                        painter.line_segment(
                            [
                                egui::pos2(split_x, img_rect.min.y),
                                egui::pos2(split_x, img_rect.max.y),
                            ],
                            egui::Stroke::new(2.0_f32, ACCENT),
                        );
                        painter.circle_filled(
                            egui::pos2(split_x, img_rect.center().y),
                            8.0,
                            ACCENT,
                        );
                        draw_badge(painter, img_rect.min + egui::vec2(10.0, 10.0), "BEFORE");
                        draw_badge(
                            painter,
                            egui::pos2(img_rect.max.x - 68.0, img_rect.min.y + 10.0),
                            "AFTER",
                        );
                    }
                } else {
                    painter.image(
                        after_tex.id(),
                        img_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }

                // The worker is preparing a new still frame (open / seek / slider change).
                if (self.opening || self.frame_pending) && !self.playing {
                    let badge = egui::Rect::from_min_size(
                        egui::pos2(img_rect.max.x - 128.0, img_rect.min.y + 10.0),
                        egui::vec2(118.0, 26.0),
                    );
                    ui.scope_builder(egui::UiBuilder::new().max_rect(badge), |ui| {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(12, 13, 16, 200))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.add(egui::Spinner::new().size(12.0).color(ACCENT));
                                    ui.label(
                                        egui::RichText::new(if self.opening { "Opening…" } else { "Rendering…" })
                                            .size(11.5)
                                            .color(TEXT_PRIMARY),
                                    );
                                });
                            });
                    });
                }

                // Export progress / result card over the preview.
                if export_snapshot.0 || export_snapshot.3.is_some() || export_snapshot.4.is_some() {
                    let card = egui::Rect::from_center_size(
                        egui::pos2(rect.center().x, rect.max.y - if self.fullscreen { 110.0 } else { 46.0 }),
                        egui::vec2(420.0_f32.min(rect.width() - 20.0), 64.0),
                    );
                    let mut dismiss = false;
                    ui.scope_builder(egui::UiBuilder::new().max_rect(card), |ui| {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(23, 24, 29, 240))
                            .stroke(egui::Stroke::new(1.0_f32, if export_snapshot.4.is_some() { egui::Color32::from_rgb(230, 90, 90) } else { ACCENT }))
                            .corner_radius(10.0)
                            .inner_margin(egui::Margin::symmetric(14, 10))
                            .show(ui, |ui| {
                                ui.set_width(card.width() - 28.0);
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(&export_snapshot.2).size(12.5).color(TEXT_PRIMARY));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if export_snapshot.0 {
                                            if ui.button("Cancel").clicked() {
                                                self.export_cancel.store(true, Ordering::SeqCst);
                                            }
                                        } else {
                                            if ui.button("Dismiss").clicked() {
                                                dismiss = true;
                                            }
                                            if let Some(path) = &export_snapshot.3 {
                                                if ui.button("Show in folder").clicked() {
                                                    let _ = std::process::Command::new("explorer")
                                                        .arg(format!("/select,{}", path.display()))
                                                        .spawn();
                                                }
                                            }
                                        }
                                    });
                                });
                                if export_snapshot.0 {
                                    ui.add(
                                        egui::ProgressBar::new(export_snapshot.1)
                                            .fill(ACCENT)
                                            .desired_height(6.0)
                                            .corner_radius(3.0),
                                    );
                                }
                            });
                    });
                    if dismiss {
                        let mut st = self.export_status.lock().unwrap();
                        st.done_path = None;
                        st.error = None;
                        st.message.clear();
                    }
                }

                if self.show_landmarks {
                    let painter = ui.painter();
                    let to_screen = |pt: [f32; 2]| {
                        egui::pos2(
                            img_rect.min.x + pt[0] * img_rect.width(),
                            img_rect.min.y + pt[1] * img_rect.height(),
                        )
                    };
                    for face in self.faces.iter().filter(|f| f.confidence > 0.15) {
                        for &pt in &face.points_106 {
                            painter.circle_filled(to_screen(pt), 2.0, ACCENT);
                        }
                        let lm = face.landmarks;
                        for pt in [lm.left_eye, lm.right_eye, lm.nose, lm.mouth, lm.chin] {
                            painter.circle_filled(
                                to_screen(pt),
                                4.0,
                                egui::Color32::from_rgb(255, 200, 50),
                            );
                        }
                    }
                }

                if toggle_fs {
                    let on = !self.fullscreen;
                    self.set_fullscreen(ctx, on);
                }

                // Full-screen overlay controls (auto-hide when the mouse is idle).
                if self.fullscreen {
                    if let Some(info) = self.video.clone() {
                        let idle = self.last_pointer_move.elapsed() > Duration::from_millis(2500);
                        if !idle || !self.playing {
                            let bar = egui::Rect::from_min_max(
                                egui::pos2(rect.min.x, rect.max.y - 64.0),
                                rect.max,
                            );
                            ui.painter().rect_filled(
                                bar,
                                0.0,
                                egui::Color32::from_rgba_unmultiplied(0, 0, 0, 170),
                            );
                            ui.scope_builder(
                                egui::UiBuilder::new().max_rect(bar.shrink2(egui::vec2(20.0, 16.0))),
                                |ui| {
                                    ui.horizontal_centered(|ui| {
                                        let play_btn = egui::Button::new(
                                            egui::RichText::new(if self.playing { "Pause" } else { "Play" })
                                                .strong()
                                                .size(12.5)
                                                .color(egui::Color32::BLACK),
                                        )
                                        .fill(ACCENT)
                                        .corner_radius(6.0)
                                        .min_size(egui::vec2(64.0, 26.0));
                                        if ui.add(play_btn).clicked() {
                                            self.toggle_play();
                                        }
                                        ui.add_space(8.0);
                                        let w = (ui.available_width() - 330.0).max(120.0);
                                        if let Some(t) = timeline_scrubber(ui, w, self.current_time, info.duration, &self.render_ranges) {
                                            self.playing = false;
                                            self.seek_to(t);
                                        }
                                        ui.add_space(8.0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{} / {}",
                                                format_time(self.current_time),
                                                format_time(info.duration)
                                            ))
                                            .monospace()
                                            .size(12.0)
                                            .color(TEXT_PRIMARY),
                                        );
                                        ui.add_space(8.0);
                                        toggle_pill(ui, &mut self.split_compare, "Compare");
                                        let exit = egui::Button::new(
                                            egui::RichText::new("Exit full screen").size(12.5).color(TEXT_PRIMARY),
                                        )
                                        .fill(BG_CARD)
                                        .corner_radius(6.0);
                                        if ui.add(exit).on_hover_text("Esc").clicked() {
                                            self.set_fullscreen(ctx, false);
                                        }
                                    });
                                },
                            );
                        } else {
                            ctx.set_cursor_icon(egui::CursorIcon::None);
                        }
                        // keep checking the idle timer
                        ctx.request_repaint_after(Duration::from_millis(250));
                    }
                }
            });
    }
}

fn video_summary(info: &VideoInfo) -> String {
    format!(
        "{}  •  {}×{}  •  {:.1} fps  •  {:.1}s",
        info.path.file_name().unwrap_or_default().to_string_lossy(),
        info.width,
        info.height,
        info.fps,
        info.duration
    )
}

fn draw_badge(painter: &egui::Painter, pos: egui::Pos2, text: &str) {
    let rect = egui::Rect::from_min_size(pos, egui::vec2(58.0, 20.0));
    painter.rect_filled(
        rect,
        4.0,
        egui::Color32::from_rgba_unmultiplied(12, 13, 16, 190),
    );
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        text,
        egui::FontId::proportional(10.5),
        TEXT_PRIMARY,
    );
}

fn toggle_pill(ui: &mut egui::Ui, value: &mut bool, label: &str) {
    let active = *value;
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .size(12.5)
            .color(if active { egui::Color32::BLACK } else { TEXT_PRIMARY }),
    )
    .fill(if active { ACCENT } else { BG_CARD })
    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
    .corner_radius(6.0);
    if ui.add(btn).clicked() {
        *value = !*value;
    }
}

fn tab_pill(ui: &mut egui::Ui, active: &mut RetouchTab, target: RetouchTab, label: &str) {
    let selected = *active == target;
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .strong()
            .size(12.5)
            .color(if selected { egui::Color32::BLACK } else { TEXT_MUTED }),
    )
    .fill(if selected { ACCENT } else { egui::Color32::TRANSPARENT })
    .corner_radius(6.0)
    .min_size(egui::vec2(ui.available_width(), 28.0));
    if ui.add(btn).clicked() {
        *active = target;
    }
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(10.0)
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .strong()
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
            ui.add_space(6.0);
            add_contents(ui);
        });
}

fn preset_card(ui: &mut egui::Ui, title: &str, desc: &str, active: bool) -> bool {
    let stroke = if active {
        egui::Stroke::new(1.5_f32, ACCENT)
    } else {
        egui::Stroke::new(1.0_f32, BORDER_SUBTLE)
    };
    let fill = if active {
        egui::Color32::from_rgba_unmultiplied(0, 224, 210, 18)
    } else {
        BG_PANEL
    };

    let resp = egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .strong()
                    .size(13.0)
                    .color(if active { ACCENT } else { TEXT_PRIMARY }),
            );
            ui.label(egui::RichText::new(desc).size(11.5).color(TEXT_MUTED));
        })
        .response
        .interact(egui::Sense::click());
    resp.clicked()
}

fn studio_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    bipolar: bool,
) -> bool {
    let mut changed = false;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let l = ui.label(egui::RichText::new(label).size(12.5).color(TEXT_PRIMARY));
        if let Some(h) = slider_hint(label) {
            l.on_hover_text(h);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if (*value - default).abs() > 0.5
                && ui
                    .add(
                        egui::Button::new(egui::RichText::new("↺").size(11.0).color(TEXT_MUTED))
                            .frame(false),
                    )
                    .on_hover_text("Reset")
                    .clicked()
            {
                *value = default;
                changed = true;
            }
            let val_text = if bipolar && *value > 0.5 {
                format!("+{:.0}", *value)
            } else {
                format!("{:.0}", *value)
            };
            ui.label(
                egui::RichText::new(val_text)
                    .monospace()
                    .size(12.0)
                    .color(if (*value - default).abs() > 0.5 {
                        ACCENT
                    } else {
                        TEXT_MUTED
                    }),
            );
        });
    });

    // Custom sleek 22px slider track with active cyan fill
    let desired_size = egui::vec2(ui.available_width(), 20.0);
    let (rect, resp) = ui.allocate_exact_size(desired_size, egui::Sense::click_and_drag());
    let min = *range.start();
    let max = *range.end();

    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
            *value = (min + t * (max - min)).round();
            changed = true;
        }
    }
    if resp.double_clicked() {
        *value = default;
        changed = true;
    }

    let painter = ui.painter();
    let track_y = rect.center().y;
    let track_rect = egui::Rect::from_min_max(
        egui::pos2(rect.min.x, track_y - 2.0),
        egui::pos2(rect.max.x, track_y + 2.0),
    );
    painter.rect_filled(track_rect, 2.0, egui::Color32::from_rgb(48, 52, 62));

    let norm = ((*value - min) / (max - min)).clamp(0.0, 1.0);
    let thumb_x = rect.min.x + norm * rect.width();

    let fill_start_x = if bipolar {
        let zero_norm = (0.0 - min) / (max - min);
        rect.min.x + zero_norm * rect.width()
    } else {
        rect.min.x
    };
    let active_rect = egui::Rect::from_min_max(
        egui::pos2(fill_start_x.min(thumb_x), track_y - 2.0),
        egui::pos2(fill_start_x.max(thumb_x), track_y + 2.0),
    );
    painter.rect_filled(active_rect, 2.0, ACCENT);

    let thumb_r = if resp.hovered() || resp.dragged() { 6.5 } else { 5.5 };
    painter.circle_filled(egui::pos2(thumb_x, track_y), thumb_r, egui::Color32::WHITE);
    painter.circle_stroke(
        egui::pos2(thumb_x, track_y),
        thumb_r,
        egui::Stroke::new(1.5_f32, ACCENT),
    );

    changed
}

fn slider_hint(label: &str) -> Option<&'static str> {
    Some(match label {
        "Smooth" => "Smooths skin and removes pimples and dark spots while keeping pore texture",
        "Even skin tone" => "Evens out blotchy redness and uneven patches",
        "Brighten" => "Adds radiance to the skin",
        "Whiten" => "Makes the skin fairer",
        "Remove dark circles" => "Matches the under-eye area to the cheek below it",
        "Remove smile lines" => "Softens the folds from the nose to the mouth corners",
        "Brighten eyes" => "Makes the eyes clearer and brighter",
        "Whiten teeth" => "Removes yellow tint from the teeth",
        "Sharpen" => "Crisper eyes, brows and facial details",
        "Slim face" => "Pulls the cheeks inward",
        "Small face" => "Shrinks the whole face slightly",
        "V-shape jaw" => "Tapers the lower jaw toward the chin",
        "Chin length" => "Right: longer chin. Left: shorter chin",
        "Eye size" => "Right: bigger eyes. Left: smaller eyes",
        "Nose slim" => "Right: narrower nose. Left: wider nose",
        "Lip size" => "Right: fuller lips. Left: thinner lips",
        "Auto enhance" => "Automatically fixes exposure, contrast and white balance for every frame",
        "Exposure" => "Overall brightness of the video",
        "Contrast" => "Difference between lights and darks",
        "Vibrance" => "Boosts muted colors without oversaturating skin",
        "Warmth" => "Right: warmer (orange). Left: cooler (blue)",
        "Clarity" => "Adds depth and punch to midtone details",
        "Denoise" => "Removes grain and compression noise",
        "AI face restore" => "AI (GPEN) rebuilds sharp facial detail on blurry or compressed faces",
        _ => return None,
    })
}

/// Styled timeline scrubber. Returns a new time when the user clicks or drags.
fn timeline_scrubber(ui: &mut egui::Ui, width: f32, current: f64, duration: f64, rendered: &[(f32, f32)]) -> Option<f64> {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 26.0), egui::Sense::click_and_drag());
    let painter = ui.painter();
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.min.x, rect.center().y - 3.0),
        egui::pos2(rect.max.x, rect.center().y + 3.0),
    );
    painter.rect_filled(track, 3.0, egui::Color32::from_rgb(44, 47, 56));
    let frac = if duration > 0.0 { (current / duration).clamp(0.0, 1.0) as f32 } else { 0.0 };
    let x = track.min.x + frac * track.width();
    painter.rect_filled(egui::Rect::from_min_max(track.min, egui::pos2(x, track.max.y)), 3.0, ACCENT);
    // Rendered (ready to play smoothly) parts, as a strip under the track.
    for &(a, b) in rendered {
        let strip = egui::Rect::from_min_max(
            egui::pos2(track.min.x + a * track.width(), track.max.y + 3.0),
            egui::pos2(track.min.x + b * track.width(), track.max.y + 6.0),
        );
        painter.rect_filled(strip, 1.0, RENDERED);
    }
    // playhead
    painter.rect_filled(
        egui::Rect::from_center_size(egui::pos2(x, rect.center().y), egui::vec2(3.0, 20.0)),
        1.5,
        egui::Color32::WHITE,
    );
    if resp.hovered() {
        if let Some(hp) = resp.hover_pos() {
            let t = ((hp.x - track.min.x) / track.width()).clamp(0.0, 1.0) as f64 * duration;
            painter.text(
                egui::pos2(hp.x, rect.min.y - 2.0),
                egui::Align2::CENTER_BOTTOM,
                format_time(t),
                egui::FontId::monospace(10.5),
                TEXT_MUTED,
            );
        }
    }
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let f = ((pos.x - track.min.x) / track.width()).clamp(0.0, 1.0) as f64;
            return Some(f * duration);
        }
    }
    None
}

fn format_time(secs: f64) -> String {
    let total = secs.max(0.0);
    let mins = (total / 60.0).floor() as u64;
    let rem = total - (mins as f64 * 60.0);
    format!("{mins:02}:{rem:04.1}")
}

fn configure_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = BG_PANEL;
    style.visuals.window_fill = BG_CARD;
    style.visuals.widgets.inactive.bg_fill = BORDER_SUBTLE; // slider rails, checkbox boxes
    style.visuals.widgets.inactive.weak_bg_fill = BG_CARD; // buttons
    style.visuals.slider_trailing_fill = true;
    style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(44, 47, 56);
    style.visuals.selection.bg_fill = ACCENT;
    // Text on a selected (accent-filled) widget must stay readable.
    style.visuals.selection.stroke = egui::Stroke::new(1.0_f32, BG_DEEP);
    ctx.set_style(style);
}
