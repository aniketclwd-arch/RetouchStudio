//! Background preview renderer.
//!
//! Decoding, face tracking, AI restore and the retouch shader run on a worker thread, never on
//! the UI thread. The worker renders frames ahead of the playhead into a cache (JPEG in memory,
//! like an editor's "render preview"). The UI plays from that cache on a real-time clock, so
//! rendered parts play smoothly at full speed; where rendering has not caught up the clock
//! still runs at normal speed and frames are skipped. The timeline shows what is rendered.
//!
//! Any change that affects the picture (parameters, rotation, models) empties the cache and
//! rendering restarts at the playhead. Export (see `app.rs`) works at full resolution and does
//! not use the cache.

use crate::face_detect::{FaceDetectorOnnx, FaceLandmarks, FaceResult};
use crate::gpu_retouch::RetouchGpu;
use crate::restore::FaceRestorer;
use crate::retouch::RetouchParams;
use crate::settings::{AiConfig, RestorePreview};
use crate::video::{probe_video, FrameStream, VideoInfo};
use eframe::egui;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};

/// Long edge of preview frames. Export ignores this.
const PREVIEW_EDGE: u32 = 1920;
/// Long edge when the retouch shader runs on the CPU (WARP software renderer).
const PREVIEW_EDGE_SOFTWARE: u32 = 1280;
const JPEG_QUALITY: u8 = 88;
/// Memory for rendered frames.
const CACHE_BUDGET: usize = 768 << 20;
/// When playback overtakes rendering, restart rendering this far ahead of the playhead.
const CATCH_UP_LEAD_SECS: f64 = 0.4;
const ENCODER_THREADS: usize = 2;

pub enum Cmd {
    Open(PathBuf),
    Rotate(u8),
    Params(RetouchParams, RestorePreview),
    LoadModels(AiConfig),
    /// Where the UI is (frame index) and whether it is playing.
    Playhead { frame: u32, playing: bool },
}

/// Face data the UI needs (tracking status and the mesh overlay).
#[derive(Clone)]
pub struct FaceOverlay {
    pub confidence: f32,
    pub points_106: Vec<[f32; 2]>,
    pub landmarks: FaceLandmarks,
}

pub struct CachedFrame {
    pub size: [usize; 2],
    before: Vec<u8>,
    after: Vec<u8>,
    pub faces: Vec<FaceOverlay>,
}

impl CachedFrame {
    /// (before, after) as RGBA.
    pub fn decode(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        Some((decode_jpeg(&self.before)?, decode_jpeg(&self.after)?))
    }
}

/// Rendered preview frames, shared between the worker, its encoders and the UI.
#[derive(Default)]
pub struct Cache {
    /// Bumped whenever the picture changes; frames from older generations are discarded.
    pub gen: u64,
    frames: HashMap<u32, Arc<CachedFrame>>,
    bytes: usize,
    /// Number of frames in the video (lowered if decoding ends early).
    pub total: u32,
}

impl Cache {
    pub fn get(&self, i: u32) -> Option<Arc<CachedFrame>> {
        self.frames.get(&i).cloned()
    }

    pub fn has(&self, i: u32) -> bool {
        self.frames.contains_key(&i)
    }

    pub fn rendered(&self) -> usize {
        self.frames.len()
    }

    /// Rendered frames as sorted runs `[start, end)`.
    pub fn ranges(&self) -> Vec<(u32, u32)> {
        let mut keys: Vec<u32> = self.frames.keys().copied().collect();
        keys.sort_unstable();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for k in keys {
            match runs.last_mut() {
                Some(r) if r.1 == k => r.1 = k + 1,
                _ => runs.push((k, k + 1)),
            }
        }
        runs
    }

    fn clear(&mut self) {
        self.frames.clear();
        self.bytes = 0;
    }

    fn insert(&mut self, i: u32, f: CachedFrame) {
        let n = f.before.len() + f.after.len();
        if let Some(old) = self.frames.insert(i, Arc::new(f)) {
            self.bytes -= old.before.len() + old.after.len();
        }
        self.bytes += n;
    }

    fn remove(&mut self, i: u32) {
        if let Some(old) = self.frames.remove(&i) {
            self.bytes -= old.before.len() + old.after.len();
        }
    }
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
    Models(ModelsLoaded),
    Error(String),
}

pub struct PreviewWorker {
    tx: Sender<Cmd>,
    rx: Receiver<Event>,
    cache: Arc<Mutex<Cache>>,
}

impl PreviewWorker {
    pub fn start(gpu: Option<RetouchGpu>, ctx: egui::Context) -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (ev_tx, rx) = mpsc::channel();
        let cache = Arc::new(Mutex::new(Cache::default()));

        // JPEG encoders: turn rendered RGBA into compact cache entries in parallel.
        let (enc_tx, enc_rx) = mpsc::sync_channel::<EncodeJob>(ENCODER_THREADS);
        let enc_rx = Arc::new(Mutex::new(enc_rx));
        for n in 0..ENCODER_THREADS {
            let rx = Arc::clone(&enc_rx);
            let cache = Arc::clone(&cache);
            let ctx = ctx.clone();
            std::thread::Builder::new()
                .name(format!("preview-jpeg-{n}"))
                .spawn(move || loop {
                    let job = match rx.lock().unwrap().recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    };
                    let (w, h) = (job.size[0] as u32, job.size[1] as u32);
                    let frame = CachedFrame {
                        size: job.size,
                        before: encode_jpeg(&job.before, w, h, JPEG_QUALITY),
                        after: encode_jpeg(&job.after, w, h, JPEG_QUALITY),
                        faces: job.faces,
                    };
                    let mut c = cache.lock().unwrap();
                    if c.gen == job.gen {
                        c.insert(job.idx, frame);
                        drop(c);
                        ctx.request_repaint();
                    }
                })
                .expect("spawn encoder thread");
        }

        let worker_cache = Arc::clone(&cache);
        std::thread::Builder::new()
            .name("preview".into())
            .spawn(move || Worker::new(gpu, cmd_rx, ev_tx, ctx, worker_cache, enc_tx).run())
            .expect("spawn preview thread");
        Self { tx, rx, cache }
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<Event> {
        self.rx.try_recv().ok()
    }

    pub fn cache(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap()
    }
}

struct EncodeJob {
    gen: u64,
    idx: u32,
    size: [usize; 2],
    before: Vec<u8>,
    after: Vec<u8>,
    faces: Vec<FaceOverlay>,
}

struct Worker {
    gpu: Option<RetouchGpu>,
    detector: Option<FaceDetectorOnnx>,
    restorer: Option<FaceRestorer>,
    rx: Receiver<Cmd>,
    tx: Sender<Event>,
    ctx: egui::Context,
    cache: Arc<Mutex<Cache>>,
    enc_tx: SyncSender<EncodeJob>,

    info: Option<VideoInfo>,
    size: (u32, u32),
    params: RetouchParams,
    restore_preview: RestorePreview,
    gen: u64,
    playhead: u32,
    playing: bool,
    stream: Option<FrameStream>,
    /// Index of the next frame `stream` delivers.
    stream_pos: u32,
    /// Last frame given to the face tracker (tracking restarts after a jump).
    tracked: Option<u32>,
    /// Rendered frames still being encoded.
    inflight: HashSet<u32>,
}

impl Worker {
    fn new(
        gpu: Option<RetouchGpu>,
        rx: Receiver<Cmd>,
        tx: Sender<Event>,
        ctx: egui::Context,
        cache: Arc<Mutex<Cache>>,
        enc_tx: SyncSender<EncodeJob>,
    ) -> Self {
        Self {
            gpu,
            detector: None,
            restorer: None,
            rx,
            tx,
            ctx,
            cache,
            enc_tx,
            info: None,
            size: (0, 0),
            params: RetouchParams::preset_natural(),
            restore_preview: RestorePreview::WhenPaused,
            gen: 0,
            playhead: 0,
            playing: false,
            stream: None,
            stream_pos: 0,
            tracked: None,
            inflight: HashSet::new(),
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
            // Idle: wait for a command. Busy: just pick up whatever arrived.
            if self.next_index().is_none() {
                match self.rx.recv() {
                    Ok(c) => self.apply(c),
                    Err(_) => return,
                }
            }
            loop {
                match self.rx.try_recv() {
                    Ok(c) => self.apply(c),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                }
            }
            if let Some(i) = self.next_index() {
                self.render(i);
            }
        }
    }

    /// Throw away everything rendered (the picture changed).
    fn invalidate(&mut self) {
        self.gen += 1;
        self.inflight.clear();
        let mut c = self.cache.lock().unwrap();
        c.gen = self.gen;
        c.clear();
    }

    fn apply(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Open(path) => {
                self.stream = None;
                self.tracked = None;
                self.playhead = 0;
                self.playing = false;
                match probe_video(&path) {
                    Ok(info) => {
                        self.size = info.fit(self.preview_edge());
                        self.cache.lock().unwrap().total = info.total_frames.min(u32::MAX as u64) as u32;
                        self.info = Some(info.clone());
                        self.invalidate();
                        self.emit(Event::Opened(Ok(info)));
                    }
                    Err(e) => self.emit(Event::Opened(Err(format!("{e:#}")))),
                }
            }
            Cmd::Rotate(q) => {
                let Some(info) = &self.info else { return };
                let info = info.with_rotation(q);
                self.size = info.fit(self.preview_edge());
                self.info = Some(info.clone());
                self.stream = None;
                self.tracked = None;
                self.invalidate();
                self.emit(Event::Rotated(info));
            }
            Cmd::Params(p, rp) => {
                if p != self.params || rp != self.restore_preview {
                    self.params = p;
                    self.restore_preview = rp;
                    self.invalidate();
                }
            }
            Cmd::LoadModels(cfg) => {
                self.load_models(cfg);
                self.tracked = None;
                self.invalidate();
            }
            Cmd::Playhead { frame, playing } => {
                self.playhead = frame;
                self.playing = playing;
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

    /// The next frame worth rendering, or `None` when there is nothing to do.
    fn next_index(&mut self) -> Option<u32> {
        let info = self.info.as_ref()?;
        let fps = info.fps.max(1.0);
        let mut c = self.cache.lock().unwrap();
        let total = c.total;
        if total == 0 {
            return None;
        }
        let ph = self.playhead.min(total - 1);
        self.inflight.retain(|i| !c.has(*i));
        let done = |c: &Cache, i: u32| c.has(i) || self.inflight.contains(&i);

        if c.bytes > CACHE_BUDGET {
            // Make room by dropping what lies behind the playhead, oldest first.
            let mut behind: Vec<u32> = c.frames.keys().copied().filter(|&i| i < ph).collect();
            behind.sort_unstable();
            for i in behind {
                if c.bytes <= CACHE_BUDGET * 9 / 10 {
                    break;
                }
                c.remove(i);
            }
            if c.bytes > CACHE_BUDGET {
                return None; // full ahead of the playhead: wait until it moves
            }
        }

        let first_missing = |c: &Cache, from: u32| (from..total).find(|&i| !done(c, i));
        let mut i = first_missing(&c, ph)?;
        // Playing and the renderer would have to jump: land a little ahead of the playhead,
        // since frames it reaches before we can render them are of no use.
        let sequential = self.stream.is_some() && self.stream_pos == i;
        if self.playing && !sequential {
            let lead = (CATCH_UP_LEAD_SECS * fps).ceil() as u32;
            i = first_missing(&c, (ph + lead).min(total - 1)).or(Some(i))?;
        }
        Some(i)
    }

    fn reset_trackers(&mut self) {
        if let Some(d) = self.detector.as_mut() {
            d.reset();
        }
        if let Some(g) = self.gpu.as_mut() {
            g.reset_auto();
        }
    }

    fn render(&mut self, i: u32) {
        let Some(info) = self.info.clone() else { return };
        let fps = info.fps.max(1.0);
        if self.stream.is_none() || self.stream_pos != i {
            match FrameStream::open(&info, i as f64 / fps, self.size) {
                Ok(s) => {
                    self.stream = Some(s);
                    self.stream_pos = i;
                }
                Err(e) => {
                    self.emit(Event::Error(format!("Decode error: {e:#}")));
                    self.cache.lock().unwrap().total = i; // stop trying
                    return;
                }
            }
        }
        let (w, h) = self.size;
        let mut raw = vec![0u8; (w * h * 4) as usize];
        let got = self.stream.as_mut().map(|s| s.next_frame(&mut raw));
        if !matches!(got, Some(Ok(true))) {
            // The video has fewer frames than its duration suggests.
            self.stream = None;
            let mut c = self.cache.lock().unwrap();
            c.total = i.max(1).min(c.total);
            drop(c);
            self.ctx.request_repaint();
            return;
        }
        self.stream_pos = i + 1;

        if self.tracked.map(|t| t + 1) != Some(i) {
            self.reset_trackers();
        }
        self.tracked = Some(i);
        let faces: Vec<FaceResult> = match self.detector.as_mut() {
            Some(d) => {
                d.live = self.playing;
                d.detect(&raw, w, h).faces
            }
            None => Vec::new(),
        };

        let restore_now = self.params.face_restore > 0.5
            && match self.restore_preview {
                RestorePreview::Always => true,
                RestorePreview::WhenPaused => !self.playing,
                RestorePreview::Off => false,
            };
        let mut input = raw.clone();
        if let (Some(r), true) = (self.restorer.as_mut(), restore_now) {
            let _ = r.apply(&mut input, w, h, &faces, self.params.face_restore / 100.0);
        }
        let after = match self.gpu.as_mut() {
            Some(gpu) => match gpu.process_frame(&input, w, h, &self.params, &faces) {
                Ok(out) => out,
                Err(e) => {
                    let _ = self.tx.send(Event::Error(format!("GPU process error: {e:#}")));
                    input
                }
            },
            None => input,
        };
        let overlay = faces
            .iter()
            .map(|f| FaceOverlay {
                confidence: f.landmarks.confidence,
                points_106: f.points_106.clone(),
                landmarks: f.landmarks,
            })
            .collect();
        self.inflight.insert(i);
        let _ = self.enc_tx.send(EncodeJob {
            gen: self.gen,
            idx: i,
            size: [w as usize, h as usize],
            before: raw,
            after,
            faces: overlay,
        });
    }
}

/// RGBA -> JPEG (alpha dropped).
pub fn encode_jpeg(rgba: &[u8], w: u32, h: u32, quality: u8) -> Vec<u8> {
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut out = Vec::with_capacity(rgb.len() / 10);
    let _ = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality).encode(
        &rgb,
        w,
        h,
        image::ExtendedColorType::Rgb8,
    );
    out
}

/// JPEG -> RGBA.
pub fn decode_jpeg(data: &[u8]) -> Option<Vec<u8>> {
    let img = image::load_from_memory_with_format(data, image::ImageFormat::Jpeg).ok()?;
    Some(img.to_rgba8().into_raw())
}
