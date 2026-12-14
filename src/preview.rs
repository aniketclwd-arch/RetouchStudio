//! Background preview pipeline.
//!
//! Opening a video, decoding, face tracking, AI restore and the retouch shader all run on
//! this worker thread, never on the UI thread, so the window stays responsive even on slow
//! machines (software rendering, CPU-only AI, 4K phone footage). The preview is decoded at a
//! reduced size; export (see `app.rs`) always works at full resolution.
//!
//! Commands are coalesced: while the worker is busy, only the newest seek / parameter change
//! is acted on, so dragging the timeline or a slider never queues up stale work.

use crate::face_detect::{FaceDetectorOnnx, FaceLandmarks};
use crate::gpu_retouch::RetouchGpu;
use crate::restore::FaceRestorer;
use crate::retouch::RetouchParams;
use crate::settings::{AiConfig, RestorePreview};
use crate::video::{decode_frame_at, probe_video, FrameStream, VideoInfo};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Long edge of the preview frame. Export ignores this.
const PREVIEW_EDGE: u32 = 1920;
/// Long edge when the retouch shader runs on the CPU (WARP software renderer).
const PREVIEW_EDGE_SOFTWARE: u32 = 1280;

pub enum Cmd {
    Open(PathBuf),
    Seek(f64),
    Play,
    Pause,
    Params(RetouchParams, RestorePreview),
    Rotate(u8),
    LoadModels(AiConfig),
}

/// Face data the UI needs (tracking status and the mesh overlay).
pub struct FaceOverlay {
    pub confidence: f32,
    pub points_106: Vec<[f32; 2]>,
    pub landmarks: FaceLandmarks,
}

pub struct Frame {
    pub time: f64,
    pub size: [usize; 2],
    pub before: Vec<u8>,
    pub after: Vec<u8>,
    pub faces: Vec<FaceOverlay>,
}

pub struct ModelsLoaded {
    /// What actually runs (Lite when the requested models failed to load).
    pub cfg: AiConfig,
    pub detector_gpu: bool,
    /// `Some(uses_gpu)` when AI face restore is available.
    pub restorer: Option<bool>,
    pub error: Option<String>,
}

pub enum Event {
    Opened(Result<VideoInfo, String>),
    Rotated(VideoInfo),
    Frame(Frame),
    Ended,
    Models(ModelsLoaded),
    Error(String),
}

pub struct PreviewWorker {
    tx: Sender<Cmd>,
    rx: Receiver<Event>,
    busy: Arc<AtomicBool>,
}

impl PreviewWorker {
    pub fn start(gpu: Option<RetouchGpu>, ctx: egui::Context) -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (ev_tx, rx) = mpsc::channel();
        let busy = Arc::new(AtomicBool::new(false));
        let busy2 = Arc::clone(&busy);
        std::thread::Builder::new()
            .name("preview".into())
            .spawn(move || Worker::new(gpu, cmd_rx, ev_tx, ctx, busy2).run())
            .expect("spawn preview thread");
        Self { tx, rx, busy }
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<Event> {
        self.rx.try_recv().ok()
    }

    /// True while a still frame (open / seek / settings change) is being prepared.
    pub fn busy(&self) -> bool {
        self.busy.load(Ordering::Relaxed)
    }
}

struct Worker {
    gpu: Option<RetouchGpu>,
    detector: Option<FaceDetectorOnnx>,
    restorer: Option<FaceRestorer>,
    rx: Receiver<Cmd>,
    tx: Sender<Event>,
    ctx: egui::Context,
    busy: Arc<AtomicBool>,

    info: Option<VideoInfo>,
    size: (u32, u32),
    /// Timestamp of the frame on screen.
    time: f64,
    /// Timestamp of the next frame the playback stream will deliver.
    stream_time: f64,
    /// Playback clock: wall time and video time when the stream was (re)started.
    clock: (Instant, f64),
    raw: Option<Vec<u8>>,
    faces: Vec<crate::face_detect::FaceResult>,
    params: RetouchParams,
    restore_preview: RestorePreview,
    playing: bool,
    stream: Option<FrameStream>,
    next_frame_at: Instant,
}

/// What a batch of commands asks for once they have all been applied.
#[derive(Default)]
struct Todo {
    decode_at: Option<f64>,
    process: bool,
}

impl Worker {
    fn new(
        gpu: Option<RetouchGpu>,
        rx: Receiver<Cmd>,
        tx: Sender<Event>,
        ctx: egui::Context,
        busy: Arc<AtomicBool>,
    ) -> Self {
        Self {
            gpu,
            detector: None,
            restorer: None,
            rx,
            tx,
            ctx,
            busy,
            info: None,
            size: (0, 0),
            time: 0.0,
            stream_time: 0.0,
            clock: (Instant::now(), 0.0),
            raw: None,
            faces: Vec::new(),
            params: RetouchParams::preset_natural(),
            restore_preview: RestorePreview::WhenPaused,
            playing: false,
            stream: None,
            next_frame_at: Instant::now(),
        }
    }

    fn emit(&self, ev: Event) {
        let _ = self.tx.send(ev);
        self.ctx.request_repaint();
    }

    fn preview_edge(&self) -> u32 {
        match &self.gpu {
            Some(g) if g.adapter_info.device_type != wgpu::DeviceType::Cpu => PREVIEW_EDGE,
            _ => PREVIEW_EDGE_SOFTWARE,
        }
    }

    fn run(mut self) {
        loop {
            // Wait for work: block when idle, wait until the next frame is due when playing.
            let first = if self.playing {
                let wait = self.next_frame_at.saturating_duration_since(Instant::now());
                match self.rx.recv_timeout(wait) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match self.rx.recv() {
                    Ok(c) => Some(c),
                    Err(_) => return,
                }
            };

            let mut todo = Todo::default();
            if let Some(c) = first {
                self.apply(c, &mut todo);
                while let Ok(c) = self.rx.try_recv() {
                    self.apply(c, &mut todo);
                }
            }

            if self.playing {
                if Instant::now() >= self.next_frame_at {
                    self.play_one();
                }
                continue;
            }

            if todo.decode_at.is_some() || todo.process {
                self.busy.store(true, Ordering::Relaxed);
                self.ctx.request_repaint();
                if let Some(t) = todo.decode_at {
                    self.decode_still(t);
                }
                self.process_and_emit();
                self.busy.store(false, Ordering::Relaxed);
                self.ctx.request_repaint();
            }
        }
    }

    fn apply(&mut self, cmd: Cmd, todo: &mut Todo) {
        match cmd {
            Cmd::Open(path) => {
                self.busy.store(true, Ordering::Relaxed);
                self.ctx.request_repaint();
                self.playing = false;
                self.stream = None;
                self.raw = None;
                match probe_video(&path) {
                    Ok(info) => {
                        self.size = info.fit(self.preview_edge());
                        self.info = Some(info.clone());
                        self.time = 0.0;
                        self.reset_trackers();
                        todo.decode_at = Some(0.0);
                        self.emit(Event::Opened(Ok(info)));
                    }
                    Err(e) => {
                        self.emit(Event::Opened(Err(format!("{e:#}"))));
                    }
                }
                self.busy.store(false, Ordering::Relaxed);
            }
            Cmd::Seek(t) => {
                let Some(info) = &self.info else { return };
                self.time = t.clamp(0.0, info.duration.max(0.0));
                self.playing = false;
                self.stream = None;
                self.reset_trackers();
                todo.decode_at = Some(self.time);
            }
            Cmd::Play => {
                if self.info.is_some() && !self.playing {
                    self.playing = true;
                    self.stream = None;
                    self.next_frame_at = Instant::now();
                }
            }
            Cmd::Pause => {
                if self.playing {
                    self.playing = false;
                    self.stream = None;
                    // Re-render the paused frame (AI restore may only run when paused).
                    todo.process = true;
                }
            }
            Cmd::Params(p, rp) => {
                self.params = p;
                self.restore_preview = rp;
                todo.process = true;
            }
            Cmd::Rotate(q) => {
                let Some(info) = &self.info else { return };
                let info = info.with_rotation(q);
                self.size = info.fit(self.preview_edge());
                self.info = Some(info.clone());
                self.stream = None;
                self.reset_trackers();
                todo.decode_at = Some(self.time);
                self.emit(Event::Rotated(info));
            }
            Cmd::LoadModels(cfg) => {
                self.busy.store(true, Ordering::Relaxed);
                self.ctx.request_repaint();
                self.load_models(cfg);
                self.busy.store(false, Ordering::Relaxed);
                if self.info.is_some() {
                    self.stream = None;
                    if !self.playing {
                        todo.decode_at = Some(self.time);
                    }
                }
            }
        }
    }

    fn load_models(&mut self, cfg: AiConfig) {
        let mut cfg = cfg;
        let mut error = None;
        self.detector = match FaceDetectorOnnx::new(&cfg) {
            Ok(d) => Some(d),
            Err(e) => {
                error = Some(format!("{e:#}"));
                cfg = AiConfig::lite();
                FaceDetectorOnnx::new(&cfg).ok()
            }
        };
        self.restorer = if cfg.restore {
            FaceRestorer::new(cfg.use_gpu, cfg.threads).ok()
        } else {
            None
        };
        let loaded = ModelsLoaded {
            detector_gpu: self.detector.as_ref().map(|d| d.gpu_active).unwrap_or(false),
            restorer: self.restorer.as_ref().map(|r| r.gpu),
            cfg,
            error,
        };
        self.emit(Event::Models(loaded));
    }

    fn reset_trackers(&mut self) {
        if let Some(d) = self.detector.as_mut() {
            d.reset();
        }
        if let Some(g) = self.gpu.as_mut() {
            g.reset_auto();
        }
    }

    fn detect(&mut self, frame: &[u8]) {
        let (w, h) = self.size;
        let live = self.playing;
        self.faces = match self.detector.as_mut() {
            Some(d) => {
                d.live = live;
                d.detect(frame, w, h).faces
            }
            None => Vec::new(),
        };
    }

    fn decode_still(&mut self, t: f64) {
        let Some(info) = self.info.clone() else { return };
        match decode_frame_at(&info, t, self.size) {
            Ok(frame) => {
                self.detect(&frame);
                self.raw = Some(frame);
            }
            Err(e) => self.emit(Event::Error(format!("{e:#}"))),
        }
    }

    fn play_one(&mut self) {
        let Some(info) = self.info.clone() else {
            self.playing = false;
            return;
        };
        let frame_dur = 1.0 / info.fps.max(1.0);
        if self.stream.is_none() {
            match FrameStream::open(&info, self.time, self.size) {
                Ok(s) => {
                    self.stream = Some(s);
                    self.stream_time = self.time;
                    self.clock = (Instant::now(), self.time);
                }
                Err(e) => {
                    self.playing = false;
                    self.emit(Event::Error(format!("Playback error: {e:#}")));
                    self.emit(Event::Ended);
                    return;
                }
            }
        }
        // Play in real time: when processing a frame takes longer than the frame lasts,
        // drop the frames that are already late instead of slowing the video down.
        let due = self.clock.1 + self.clock.0.elapsed().as_secs_f64();
        let mut buf = vec![0u8; (self.size.0 * self.size.1 * 4) as usize];
        let mut got;
        let mut frame_t;
        let mut skipped = 0;
        loop {
            frame_t = self.stream_time;
            got = self.stream.as_mut().map(|s| s.next_frame(&mut buf));
            self.stream_time += frame_dur;
            let late = frame_t + frame_dur <= due;
            if matches!(got, Some(Ok(true))) && late && skipped < 120 {
                skipped += 1;
                continue;
            }
            break;
        }
        match got {
            Some(Ok(true)) => {
                self.time = frame_t.min(info.duration);
                self.detect(&buf);
                self.raw = Some(buf);
                self.process_and_emit();
                // The next frame is due when its timestamp comes up on the clock.
                let ahead = (self.stream_time - self.clock.1).max(0.0);
                self.next_frame_at = self.clock.0 + Duration::from_secs_f64(ahead);
            }
            Some(Err(e)) => {
                self.playing = false;
                self.stream = None;
                self.emit(Event::Error(format!("Decode error: {e:#}")));
                self.emit(Event::Ended);
            }
            _ => {
                self.playing = false;
                self.stream = None;
                self.emit(Event::Ended);
            }
        }
    }

    fn process_and_emit(&mut self) {
        let Some(raw) = self.raw.as_ref() else { return };
        let (w, h) = self.size;
        let restore_now = self.params.face_restore > 0.5
            && match self.restore_preview {
                RestorePreview::Always => true,
                RestorePreview::WhenPaused => !self.playing,
                RestorePreview::Off => false,
            };
        let mut input = raw.clone();
        if let (Some(r), true) = (self.restorer.as_mut(), restore_now) {
            let _ = r.apply(&mut input, w, h, &self.faces, self.params.face_restore / 100.0);
        }
        let after = match self.gpu.as_mut() {
            Some(gpu) => match gpu.process_frame(&input, w, h, &self.params, &self.faces) {
                Ok(out) => out,
                Err(e) => {
                    let _ = self.tx.send(Event::Error(format!("GPU process error: {e:#}")));
                    input
                }
            },
            None => input,
        };
        let faces = self
            .faces
            .iter()
            .map(|f| FaceOverlay {
                confidence: f.landmarks.confidence,
                points_106: f.points_106.clone(),
                landmarks: f.landmarks,
            })
            .collect();
        self.emit(Event::Frame(Frame {
            time: self.time,
            size: [w as usize, h as usize],
            before: raw.clone(),
            after,
            faces,
        }));
    }
}
