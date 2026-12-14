use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use ort::session::Session;
use ort::value::Tensor;
use crate::models::{self, ModelId};
use crate::settings::{AiConfig, DetectorKind};
use std::path::PathBuf;

/// Normalized [0..1] face landmarks for GPU retouch & mesh reshaping.
/// Layout must match `FaceLandmarks` in retouch.wgsl (all vec2 -> 8-byte aligned, size multiple of 16).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FaceLandmarks {
    pub center: [f32; 2],
    pub radius: [f32; 2],
    pub left_eye: [f32; 2],
    pub right_eye: [f32; 2],
    pub nose: [f32; 2],
    pub mouth: [f32; 2],
    pub chin: [f32; 2],
    pub jaw_left: [f32; 2],
    pub jaw_right: [f32; 2],
    pub cheek_left: [f32; 2],
    pub cheek_right: [f32; 2],
    pub nose_wing_left: [f32; 2],
    pub nose_wing_right: [f32; 2],
    pub mouth_left: [f32; 2],
    pub mouth_right: [f32; 2],
    /// Top-left of the face ROI the mask texture covers (frame uv).
    pub roi_min: [f32; 2],
    /// Size of the face ROI the mask texture covers (frame uv).
    pub roi_size: [f32; 2],
    pub confidence: f32,
    pub _pad: f32,
}

impl Default for FaceLandmarks {
    fn default() -> Self {
        Self {
            center: [0.5, 0.45],
            radius: [0.16, 0.22],
            left_eye: [0.43, 0.39],
            right_eye: [0.57, 0.39],
            nose: [0.50, 0.47],
            mouth: [0.50, 0.56],
            chin: [0.50, 0.65],
            jaw_left: [0.40, 0.56],
            jaw_right: [0.60, 0.56],
            cheek_left: [0.37, 0.47],
            cheek_right: [0.63, 0.47],
            nose_wing_left: [0.47, 0.50],
            nose_wing_right: [0.53, 0.50],
            mouth_left: [0.46, 0.56],
            mouth_right: [0.54, 0.56],
            roi_min: [0.0, 0.0],
            roi_size: [1.0, 1.0],
            confidence: 0.0,
            _pad: 0.0,
        }
    }
}

/// One tracked face.
pub struct FaceResult {
    pub landmarks: FaceLandmarks,
    /// MASK_SIZE x MASK_SIZE RGBA mask in *face ROI space* (see `FaceLandmarks::roi_*`):
    /// R = skin (face oval + forehead, excluding eyes/brows/lips)
    /// G = inner mouth / teeth
    /// B = eyes
    /// A = under-eye dark-circle region
    pub mask_rgba: Vec<u8>,
    /// All 106 normalized [0..1] points for the debug overlay.
    pub points_106: Vec<[f32; 2]>,
}

impl FaceResult {
    fn duplicate(&self) -> Self {
        Self {
            landmarks: self.landmarks,
            mask_rgba: self.mask_rgba.clone(),
            points_106: self.points_106.clone(),
        }
    }
}

/// All faces found in a frame (at most `MAX_FACES`), ordered left to right.
#[derive(Default)]
pub struct DetectionResult {
    pub faces: Vec<FaceResult>,
}

impl DetectionResult {
    /// Highest tracking confidence among the faces (0 when there are none).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn best_confidence(&self) -> f32 {
        self.faces.iter().map(|f| f.landmarks.confidence).fold(0.0, f32::max)
    }
}

pub const MASK_SIZE: u32 = 256;
/// Faces processed per frame. Must match `MAX_FACES` in retouch.wgsl.
pub const MAX_FACES: usize = 4;

// ---- InsightFace 2d106det index layout (verified visually on real footage) ----
/// Jaw contour, ordered: left temple -> chin (0) -> right temple.
const CONTOUR: [usize; 33] = [
    1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32, 31,
    30, 29, 28, 27, 26, 25, 17,
];
const LEFT_EYE: [usize; 8] = [35, 41, 40, 42, 39, 37, 33, 36];
const RIGHT_EYE: [usize; 8] = [89, 95, 94, 96, 93, 91, 87, 90];
const LEFT_BROW: [usize; 9] = [43, 44, 45, 47, 46, 50, 51, 49, 48];
const RIGHT_BROW: [usize; 9] = [97, 98, 99, 100, 101, 105, 104, 103, 102];
const OUTER_LIPS: [usize; 12] = [52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55];
const INNER_MOUTH: [usize; 8] = [65, 66, 62, 70, 69, 57, 60, 54];
const NOSE_TIP: usize = 86;
const NOSE_WING_L: usize = 77;
const NOSE_WING_R: usize = 83;
const MOUTH_L: usize = 52;
const MOUTH_R: usize = 61;

/// Frames to keep the last face alive when the detector misses (avoids flicker).
const HOLD_FRAMES: u32 = 8;

/// ONNX Runtime allows only ONE environment per process, but the preview and the export
/// thread each own a detector, so the environment is created once and shared.
fn shared_env() -> Result<ort::environment::Environment> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(e) = ENV.get() {
        return Ok(e.clone());
    }
    let _guard = INIT.lock().unwrap();
    if let Some(e) = ENV.get() {
        return Ok(e.clone());
    }
    crate::bundle::preload_ort_dependencies();
    let ort_dll = [
        crate::bundle::file("runtime/onnxruntime.dll").unwrap_or_default(),
        PathBuf::from("onnxruntime.dll"),
        PathBuf::from("C:\\Windows\\System32\\onnxruntime.dll"),
    ]
    .into_iter()
    .find(|p| !p.as_os_str().is_empty() && p.exists())
    .unwrap_or_else(|| PathBuf::from("C:\\Windows\\System32\\onnxruntime.dll"));
    let env = ort::init_from(ort_dll)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_name("capcut_retouch")
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let _ = ENV.set(env.clone());
    Ok(env)
}

/// Build an ONNX session on DirectML (GPU) when asked, falling back to CPU.
/// Returns the session and whether it really runs on the GPU.
pub fn build_session(path: &std::path::Path, use_gpu: bool, threads: usize) -> Result<(Session, bool)> {
    let env = shared_env()?;
    if use_gpu {
        let gpu = (|| -> Result<Session> {
            let b = Session::builder(&env).map_err(|e| anyhow::anyhow!("{e}"))?;
            let b = b.with_memory_pattern(false).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut b = b
                .with_execution_providers([ort::ep::DirectML::default()
                    // Dedicated GPU on laptops / desktops with both an iGPU and a dGPU.
                    .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            b.commit_from_file(path).map_err(|e| anyhow::anyhow!("{e}"))
        })();
        match gpu {
            Ok(s) => return Ok((s, true)),
            Err(e) => eprintln!("DirectML unavailable for {}: {e}; using CPU", path.display()),
        }
    }
    let s = Session::builder(&env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((s, false))
}

fn model_path(id: ModelId) -> Result<PathBuf> {
    models::find(id).ok_or_else(|| anyhow::anyhow!("Model not installed: {}", models::info(id).name))
}

struct Track {
    /// Temporally smoothed 106 points.
    smoothed: Vec<[f32; 2]>,
    last: FaceResult,
    missed: u32,
    /// AI face-parsing masks in ROI space (4 channels, f32), temporally smoothed.
    parsed: Option<Vec<f32>>,
    frames_since_parse: u32,
    /// Latest unsmoothed landmarks (the box for the next frame is derived from these).
    raw: Vec<[f32; 2]>,
    score: f32,
    /// Detector box relative to the landmark bounding box: centre offset and size, in
    /// units of the landmark box size. Calibrated on every full detection.
    box_rel: [f32; 4],
}

/// Run the full face detector on one frame in this many; in between, each face's box comes
/// from its landmarks on the previous frame (much cheaper, and steadier).
const DETECT_EVERY: u32 = 5;
/// Minimum frames between face-parsing refreshes during live playback.
const LIVE_PARSE_INTERVAL: u32 = 6;

/// Centre and size of the bounding box of all landmarks.
fn pts_bbox(pts: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    let (mut a, mut b, mut c, mut d) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
    for p in pts {
        a = a.min(p[0]);
        b = b.max(p[0]);
        c = c.min(p[1]);
        d = d.max(p[1]);
    }
    ([0.5 * (a + b), 0.5 * (c + d)], [(b - a).max(1e-4), (d - c).max(1e-4)])
}

fn box_rel(pts: &[[f32; 2]], bx: [f32; 4]) -> [f32; 4] {
    let (c, s) = pts_bbox(pts);
    [
        (0.5 * (bx[0] + bx[2]) - c[0]) / s[0],
        (0.5 * (bx[1] + bx[3]) - c[1]) / s[1],
        (bx[2] - bx[0]) / s[0],
        (bx[3] - bx[1]) / s[1],
    ]
}

fn box_from_rel(pts: &[[f32; 2]], r: [f32; 4]) -> [f32; 4] {
    let (c, s) = pts_bbox(pts);
    let (cx, cy) = (c[0] + r[0] * s[0], c[1] + r[1] * s[1]);
    let (hw, hh) = (0.5 * r[2] * s[0], 0.5 * r[3] * s[1]);
    [cx - hw, cy - hh, cx + hw, cy + hh]
}

enum DetBackend {
    /// UltraFace RFB-320: [1,3,240,320], tiny and fast.
    Ultra(Session),
    /// SCRFD 2.5G: anchor-free, much better on small / side / dim faces.
    Scrfd(Session),
}

pub struct FaceDetectorOnnx {
    det: DetBackend,
    lmk_session: Session,
    parser: Option<Session>,
    cfg: AiConfig,
    tracks: Vec<Track>,
    frames_since_detect: u32,
    /// Live playback: trade mask refresh rate for frame rate (preview only, never export).
    pub live: bool,
    /// Which parts actually run on the GPU (for the status display).
    pub gpu_active: bool,
}

impl FaceDetectorOnnx {
    pub fn new(cfg: &AiConfig) -> Result<Self> {
        let (det, det_gpu) = match cfg.detector {
            DetectorKind::Scrfd => {
                let (s, g) = build_session(&model_path(ModelId::Scrfd)?, cfg.use_gpu, cfg.threads)?;
                (DetBackend::Scrfd(s), g)
            }
            DetectorKind::UltraFace => {
                let (s, g) = build_session(&model_path(ModelId::UltraFace)?, cfg.use_gpu, cfg.threads)?;
                (DetBackend::Ultra(s), g)
            }
        };
        let (lmk_session, _) = build_session(&model_path(ModelId::Landmarks106)?, cfg.use_gpu, cfg.threads)?;
        let parser = if cfg.parser {
            Some(build_session(&model_path(ModelId::FaceParser)?, cfg.use_gpu, cfg.threads)?.0)
        } else {
            None
        };
        Ok(Self {
            det,
            lmk_session,
            parser,
            cfg: cfg.clone(),
            tracks: Vec::new(),
            frames_since_detect: 0,
            live: false,
            gpu_active: det_gpu,
        })
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.frames_since_detect = 0;
    }

    /// Landmarks for every current face, with boxes predicted from the previous frame.
    /// `None` when a face was lost (the caller then runs the full detector).
    fn track_inner(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<Vec<(Vec<[f32; 2]>, f32, [f32; 4])>> {
        let boxes: Vec<([f32; 4], f32)> = self
            .tracks
            .iter()
            .map(|t| (box_from_rel(&t.raw, t.box_rel), t.score))
            .collect();
        let mut out = Vec::with_capacity(boxes.len());
        for (bx, score) in boxes {
            let pts = self.landmarks_for_box(rgba, width, height, bx).ok()??;
            out.push((pts, score, bx));
        }
        Some(out)
    }

    pub fn detect(&mut self, rgba: &[u8], width: u32, height: u32) -> DetectionResult {
        let can_track = !self.tracks.is_empty()
            && self.tracks.iter().all(|t| t.missed == 0)
            && self.frames_since_detect + 1 < DETECT_EVERY;
        let tracked = if can_track { self.track_inner(rgba, width, height) } else { None };
        let (dets, full) = match tracked {
            Some(d) => (d, false),
            None => (self.detect_inner(rgba, width, height).unwrap_or_default(), true),
        };
        self.frames_since_detect = if full { 0 } else { self.frames_since_detect + 1 };

        // Match detections to existing tracks by face-centre distance (relative to face size).
        let centre = |pts: &[[f32; 2]]| -> ([f32; 2], f32) {
            let (mut a, mut b, mut c, mut d) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
            for &i in CONTOUR.iter() {
                a = a.min(pts[i][0]);
                b = b.max(pts[i][0]);
                c = c.min(pts[i][1]);
                d = d.max(pts[i][1]);
            }
            ([0.5 * (a + b), 0.5 * (c + d)], (b - a).max(d - c).max(1e-3))
        };
        let mut pairs = Vec::new();
        for (di, (pts, _, _)) in dets.iter().enumerate() {
            let (dc, ds) = centre(pts);
            for (ti, t) in self.tracks.iter().enumerate() {
                let (tc, _) = centre(&t.smoothed);
                let dist = ((dc[0] - tc[0]).powi(2) + (dc[1] - tc[1]).powi(2)).sqrt() / ds;
                if dist < 0.6 {
                    pairs.push((dist, di, ti));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut det_used = vec![false; dets.len()];
        let mut track_hit = vec![false; self.tracks.len()];
        for (_, di, ti) in pairs {
            if det_used[di] || track_hit[ti] {
                continue;
            }
            det_used[di] = true;
            track_hit[ti] = true;
            let (raw, score, bx) = &dets[di];
            let t = &mut self.tracks[ti];
            t.smoothed = stabilize(&t.smoothed, raw);
            t.last = build_result(t.smoothed.clone(), *score);
            t.raw = raw.clone();
            if full {
                t.score = *score;
                t.box_rel = box_rel(raw, *bx);
            }
            t.missed = 0;
            t.frames_since_parse += 1;
        }
        // Tracks without a detection this frame: hold & fade briefly, then drop.
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            if !track_hit[ti] {
                t.missed += 1;
            }
        }
        self.tracks.retain(|t| t.missed <= HOLD_FRAMES);
        // New faces.
        for (di, (raw, score, bx)) in dets.into_iter().enumerate() {
            if !det_used[di] && self.tracks.len() < self.cfg.max_faces {
                self.tracks.push(Track {
                    last: build_result(raw.clone(), score),
                    box_rel: box_rel(&raw, bx),
                    raw: raw.clone(),
                    score,
                    smoothed: raw,
                    missed: 0,
                    parsed: None,
                    frames_since_parse: u32::MAX,
                });
            }
        }

        // AI face parsing: replace landmark masks with pixel-accurate ones.
        if self.parser.is_some() {
            // During live playback refresh masks less often and one face per frame: the mask
            // lives in face space and follows the landmarks, so it stays in place meanwhile.
            let interval = if self.live {
                self.cfg.parse_interval.max(LIVE_PARSE_INTERVAL)
            } else {
                self.cfg.parse_interval.max(1)
            };
            let mut refreshed = false;
            for ti in 0..self.tracks.len() {
                if self.tracks[ti].missed > 0 {
                    continue;
                }
                let due = self.tracks[ti].frames_since_parse >= interval && !(self.live && refreshed);
                if self.tracks[ti].parsed.is_none() || due {
                    refreshed = true;
                    let lm = self.tracks[ti].last.landmarks;
                    if let Ok(Some(newm)) = self.parse_face(rgba, width, height, &lm) {
                        let t = &mut self.tracks[ti];
                        t.parsed = Some(match t.parsed.take() {
                            // temporal smoothing against flicker
                            Some(old) => old.iter().zip(newm.iter()).map(|(o, n)| o * 0.4 + n * 0.6).collect(),
                            None => newm,
                        });
                        t.frames_since_parse = 0;
                    }
                }
                let t = &mut self.tracks[ti];
                if let Some(parsed) = &t.parsed {
                    merge_parsed_mask(&mut t.last.mask_rgba, parsed);
                }
            }
        }

        let mut faces: Vec<FaceResult> = self
            .tracks
            .iter()
            .map(|t| {
                let mut f = t.last.duplicate();
                if t.missed > 0 {
                    f.landmarks.confidence *= 1.0 - t.missed as f32 / (HOLD_FRAMES + 1) as f32;
                }
                f
            })
            .collect();
        faces.sort_by(|a, b| a.landmarks.center[0].total_cmp(&b.landmarks.center[0]));
        DetectionResult { faces }
    }

    fn detect_inner(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<(Vec<[f32; 2]>, f32, [f32; 4])>> {
        if width < 16 || height < 16 || rgba.len() < (width * height * 4) as usize {
            return Ok(Vec::new());
        }

        let mut cands = match &mut self.det {
            DetBackend::Ultra(sess) => ultra_boxes(sess, rgba, width, height)?,
            DetBackend::Scrfd(sess) => scrfd_boxes(sess, rgba, width, height, if self.cfg.use_gpu { 640 } else { 480 })?,
        };
        // ignore tiny faces: too few pixels to retouch meaningfully
        cands.retain(|(_, bx)| bx[2] - bx[0] > 0.025 && bx[3] - bx[1] > 0.03);
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut keep: Vec<(f32, [f32; 4])> = Vec::new();
        for c in cands {
            if keep.iter().all(|k| iou(&k.1, &c.1) < 0.3) {
                keep.push(c);
                if keep.len() == self.cfg.max_faces {
                    break;
                }
            }
        }
        let mut out = Vec::new();
        for (score, bx) in keep {
            if let Some(pts) = self.landmarks_for_box(rgba, width, height, bx)? {
                out.push((pts, score, bx));
            }
        }
        Ok(out)
    }

    fn landmarks_for_box(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        bx: [f32; 4],
    ) -> Result<Option<Vec<[f32; 2]>>> {
        let [bx1, by1, bx2, by2] = bx;
        // 2. Crop square ROI around face for 2d106det [1, 3, 192, 192] BGR [0..255]
        let fx1 = bx1 * width as f32;
        let fy1 = by1 * height as f32;
        let fx2 = bx2 * width as f32;
        let fy2 = by2 * height as f32;

        let cx = 0.5 * (fx1 + fx2);
        let cy = 0.5 * (fy1 + fy2);
        let side = (fx2 - fx1).max(fy2 - fy1) * 1.48;
        let half = side * 0.5;
        let roi_x0 = cx - half;
        let roi_y0 = cy - half;

        let lmk_size = 192usize;
        let lmk_plane = lmk_size * lmk_size;
        let mut lmk_input = vec![0.0f32; 3 * lmk_plane];

        for y in 0..lmk_size {
            let sy = (roi_y0 + (y as f32 + 0.5) / lmk_size as f32 * side)
                .round()
                .clamp(0.0, (height - 1) as f32) as usize;
            for x in 0..lmk_size {
                let sx = (roi_x0 + (x as f32 + 0.5) / lmk_size as f32 * side)
                    .round()
                    .clamp(0.0, (width - 1) as f32) as usize;
                let idx = (sy * width as usize + sx) * 4;
                let out_i = y * lmk_size + x;
                lmk_input[out_i] = rgba[idx + 2] as f32;
                lmk_input[lmk_plane + out_i] = rgba[idx + 1] as f32;
                lmk_input[2 * lmk_plane + out_i] = rgba[idx] as f32;
            }
        }

        let lmk_tensor = Tensor::from_array(([1usize, 3, lmk_size, lmk_size], lmk_input))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let lmk_outputs = self
            .lmk_session
            .run(ort::inputs![lmk_tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (_, pred) = lmk_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        if pred.len() < 212 {
            return Ok(None);
        }

        let mut pts = Vec::with_capacity(106);
        for i in 0..106 {
            let lx = (pred[i * 2] + 1.0) * 0.5 * side + roi_x0;
            let ly = (pred[i * 2 + 1] + 1.0) * 0.5 * side + roi_y0;
            pts.push([
                (lx / width as f32).clamp(0.0, 1.0),
                (ly / height as f32).clamp(0.0, 1.0),
            ]);
        }

        // Sanity check: landmark face must roughly agree with the detector box (rejects junk).
        let (mut a, mut b) = (1.0f32, 0.0f32);
        for &i in CONTOUR.iter() {
            a = a.min(pts[i][0]);
            b = b.max(pts[i][0]);
        }
        let ratio = (b - a) / (bx2 - bx1).max(1e-4);
        if !(0.5..2.0).contains(&ratio) {
            return Ok(None);
        }
        Ok(Some(pts))
    }
}

/// UltraFace RFB-320 -> (score, normalized box).
fn ultra_boxes(sess: &mut Session, rgba: &[u8], width: u32, height: u32) -> Result<Vec<(f32, [f32; 4])>> {
    let (det_w, det_h) = (320usize, 240usize);
    let plane = det_h * det_w;
    let mut input = vec![0.0f32; 3 * plane];
    for y in 0..det_h {
        let sy = (((y as f32 + 0.5) / det_h as f32 * height as f32) as usize).min(height as usize - 1);
        for x in 0..det_w {
            let sx = (((x as f32 + 0.5) / det_w as f32 * width as f32) as usize).min(width as usize - 1);
            let idx = (sy * width as usize + sx) * 4;
            let o = y * det_w + x;
            input[o] = (rgba[idx] as f32 - 127.0) / 128.0;
            input[plane + o] = (rgba[idx + 1] as f32 - 127.0) / 128.0;
            input[2 * plane + o] = (rgba[idx + 2] as f32 - 127.0) / 128.0;
        }
    }
    let t = Tensor::from_array(([1usize, 3, det_h, det_w], input)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let outs = sess.run(ort::inputs![t]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_, scores) = outs[0].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_, boxes) = outs[1].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut cands = Vec::new();
    for i in 0..scores.len() / 2 {
        let sc = scores[i * 2 + 1];
        if sc > 0.6 {
            cands.push((
                sc,
                [
                    boxes[i * 4].clamp(0.0, 1.0),
                    boxes[i * 4 + 1].clamp(0.0, 1.0),
                    boxes[i * 4 + 2].clamp(0.0, 1.0),
                    boxes[i * 4 + 3].clamp(0.0, 1.0),
                ],
            ));
        }
    }
    Ok(cands)
}

/// SCRFD (InsightFace): letterboxed square input, 3 strides x 2 anchors, distance boxes.
fn scrfd_boxes(sess: &mut Session, rgba: &[u8], width: u32, height: u32, size: usize) -> Result<Vec<(f32, [f32; 4])>> {
    let scale = (size as f32 / width as f32).min(size as f32 / height as f32);
    let (rw, rh) = ((width as f32 * scale) as usize, (height as f32 * scale) as usize);
    let plane = size * size;
    let mut input = vec![0.0f32; 3 * plane]; // padding = 0 after normalization ~ grey 127.5
    for y in 0..rh {
        let sy = (((y as f32 + 0.5) / scale) as usize).min(height as usize - 1);
        for x in 0..rw {
            let sx = (((x as f32 + 0.5) / scale) as usize).min(width as usize - 1);
            let idx = (sy * width as usize + sx) * 4;
            let o = y * size + x;
            input[o] = (rgba[idx] as f32 - 127.5) / 128.0;
            input[plane + o] = (rgba[idx + 1] as f32 - 127.5) / 128.0;
            input[2 * plane + o] = (rgba[idx + 2] as f32 - 127.5) / 128.0;
        }
    }
    let t = Tensor::from_array(([1usize, 3, size, size], input)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let outs = sess.run(ort::inputs![t]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut cands = Vec::new();
    for (k, stride) in [8usize, 16, 32].into_iter().enumerate() {
        let (_, scores) = outs[k].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
        let (_, dists) = outs[k + 3].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
        let fw = size / stride;
        for (i, &sc) in scores.iter().enumerate() {
            if sc < 0.4 {
                continue;
            }
            let cell = i / 2; // 2 anchors per cell
            let cx = ((cell % fw) * stride) as f32;
            let cy = ((cell / fw) * stride) as f32;
            let d = &dists[i * 4..i * 4 + 4];
            let s = stride as f32;
            let x1 = (cx - d[0] * s) / scale / width as f32;
            let y1 = (cy - d[1] * s) / scale / height as f32;
            let x2 = (cx + d[2] * s) / scale / width as f32;
            let y2 = (cy + d[3] * s) / scale / height as f32;
            cands.push((sc, [x1.clamp(0.0, 1.0), y1.clamp(0.0, 1.0), x2.clamp(0.0, 1.0), y2.clamp(0.0, 1.0)]));
        }
    }
    Ok(cands)
}

// CelebAMask-HQ classes produced by the BiSeNet face parser.
const P_SKIN: u8 = 1;
const P_L_EYE: u8 = 4;
const P_R_EYE: u8 = 5;
const P_NOSE: u8 = 10;
const P_MOUTH: u8 = 11;
const PARSE_SIZE: usize = 512;

impl FaceDetectorOnnx {
    /// Run BiSeNet on a square crop around the face ROI and return 4-channel masks
    /// (skin, inner mouth, eyes, unused) resampled into the face's ROI space.
    fn parse_face(&mut self, rgba: &[u8], width: u32, height: u32, lm: &FaceLandmarks) -> Result<Option<Vec<f32>>> {
        let Some(sess) = self.parser.as_mut() else { return Ok(None) };
        let (w, h) = (width as f32, height as f32);
        let cx = (lm.roi_min[0] + lm.roi_size[0] * 0.5) * w;
        let cy = (lm.roi_min[1] + lm.roi_size[1] * 0.5) * h;
        let side = (lm.roi_size[0] * w).max(lm.roi_size[1] * h) * 1.05;
        let (x0, y0) = (cx - side * 0.5, cy - side * 0.5);
        let n = PARSE_SIZE;
        let plane = n * n;
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut input = vec![0.0f32; 3 * plane];
        for y in 0..n {
            let sy = (y0 + (y as f32 + 0.5) / n as f32 * side).clamp(0.0, h - 1.0) as usize;
            for x in 0..n {
                let sx = (x0 + (x as f32 + 0.5) / n as f32 * side).clamp(0.0, w - 1.0) as usize;
                let idx = (sy * width as usize + sx) * 4;
                let o = y * n + x;
                for c in 0..3 {
                    input[c * plane + o] = (rgba[idx + c] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
        }
        let t = Tensor::from_array(([1usize, 3, n, n], input)).map_err(|e| anyhow::anyhow!("{e}"))?;
        let outs = sess.run(ort::inputs![t]).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (shape, logits) = outs[0].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
        let classes = shape[1] as usize;
        // argmax per pixel
        let mut label = vec![0u8; plane];
        for (i, l) in label.iter_mut().enumerate() {
            let mut best = f32::MIN;
            for c in 0..classes {
                let v = logits[c * plane + i];
                if v > best {
                    best = v;
                    *l = c as u8;
                }
            }
        }
        // resample into ROI space
        let ms = MASK_SIZE as usize;
        let mut out = vec![0f32; ms * ms * 4];
        for py in 0..ms {
            let fy = (lm.roi_min[1] + (py as f32 + 0.5) / ms as f32 * lm.roi_size[1]) * h;
            let ly = ((fy - y0) / side * n as f32) as isize;
            for px in 0..ms {
                let fx = (lm.roi_min[0] + (px as f32 + 0.5) / ms as f32 * lm.roi_size[0]) * w;
                let lx = ((fx - x0) / side * n as f32) as isize;
                if lx < 0 || ly < 0 || lx >= n as isize || ly >= n as isize {
                    continue;
                }
                let c = label[ly as usize * n + lx as usize];
                let o = (py * ms + px) * 4;
                out[o] = (c == P_SKIN || c == P_NOSE) as u8 as f32;
                out[o + 1] = (c == P_MOUTH) as u8 as f32;
                out[o + 2] = (c == P_L_EYE || c == P_R_EYE) as u8 as f32;
            }
        }
        Ok(Some(out))
    }
}

/// Replace the landmark-based skin / mouth / eye channels with the AI-parsed ones.
/// The under-eye channel stays geometric but is clipped to real skin.
fn merge_parsed_mask(mask_rgba: &mut [u8], parsed: &[f32]) {
    let s = MASK_SIZE as usize;
    let chan = |c: usize| -> Vec<f32> { (0..s * s).map(|i| parsed[i * 4 + c]).collect() };
    let skin = blur2(&chan(0), s, 2);
    let mouth = blur2(&chan(1), s, 1);
    let eyes = blur2(&chan(2), s, 1);
    for i in 0..s * s {
        let under = mask_rgba[i * 4 + 3] as f32 / 255.0 * skin[i].min(1.0);
        mask_rgba[i * 4] = (skin[i] * 255.0) as u8;
        mask_rgba[i * 4 + 1] = (mouth[i] * 255.0) as u8;
        mask_rgba[i * 4 + 2] = (eyes[i] * 255.0) as u8;
        mask_rgba[i * 4 + 3] = (under * 255.0) as u8;
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    inter / (area(a) + area(b) - inter).max(1e-6)
}

/// Motion-adaptive EMA (One-Euro style): heavy smoothing when the face is still,
/// fast response when it moves -> no jitter, no lag.
fn stabilize(prev: &[[f32; 2]], raw: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let (mut minx, mut maxx) = (1.0f32, 0.0f32);
    for p in raw {
        minx = minx.min(p[0]);
        maxx = maxx.max(p[0]);
    }
    let face_w = (maxx - minx).max(1e-3);
    let mut motion = 0.0f32;
    for (a, b) in raw.iter().zip(prev.iter()) {
        motion += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    }
    motion /= raw.len() as f32 * face_w;
    // motion ~0.005 = jitter, ~0.05 = real head movement
    let t = ((motion - 0.004) / 0.04).clamp(0.0, 1.0);
    let alpha = 0.30 + 0.65 * t;
    raw.iter()
        .zip(prev.iter())
        .map(|(n, p)| [p[0] + (n[0] - p[0]) * alpha, p[1] + (n[1] - p[1]) * alpha])
        .collect()
}

/// Five alignment points (image-left eye, image-right eye, nose tip, mouth left, mouth right)
/// in normalized frame coordinates, as used by FFHQ-aligned face restoration models.
pub fn five_points(pts: &[[f32; 2]]) -> [[f32; 2]; 5] {
    [avg(pts, &LEFT_EYE), avg(pts, &RIGHT_EYE), pts[NOSE_TIP], pts[MOUTH_L], pts[MOUTH_R]]
}

fn avg(pts: &[[f32; 2]], indices: &[usize]) -> [f32; 2] {
    let (mut sx, mut sy) = (0.0f32, 0.0f32);
    for &i in indices {
        sx += pts[i][0];
        sy += pts[i][1];
    }
    let n = indices.len().max(1) as f32;
    [sx / n, sy / n]
}

fn poly(pts: &[[f32; 2]], idx: &[usize]) -> Vec<[f32; 2]> {
    idx.iter().map(|&i| pts[i]).collect()
}

fn build_result(pts: Vec<[f32; 2]>, score: f32) -> FaceResult {
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
    for &i in CONTOUR.iter() {
        let p = pts[i];
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let left_eye = avg(&pts, &LEFT_EYE);
    let right_eye = avg(&pts, &RIGHT_EYE);
    let eye_mid_y = 0.5 * (left_eye[1] + right_eye[1]);
    let chin = pts[0];
    // Forehead is not covered by the 106 points: extrapolate it from the eye->chin distance.
    let forehead_h = (chin[1] - eye_mid_y).abs() * 0.62;
    let top_y = eye_mid_y - forehead_h;

    let face_w = max_x - min_x;
    let face_h = max_y - top_y;
    let roi_min = [min_x - face_w * 0.10, top_y - face_h * 0.06];
    let roi_size = [face_w * 1.20, face_h * 1.12];

    let landmarks = FaceLandmarks {
        center: [0.5 * (min_x + max_x), 0.5 * (top_y + max_y)],
        radius: [(face_w * 0.5).max(0.02), (face_h * 0.5).max(0.03)],
        left_eye,
        right_eye,
        nose: pts[NOSE_TIP],
        mouth: avg(&pts, &INNER_MOUTH),
        chin,
        // Lower jaw (between cheek and chin) & widest cheek points on the real contour
        jaw_left: avg(&pts, &[3, 4]),
        jaw_right: avg(&pts, &[20, 21]),
        cheek_left: avg(&pts, &[12, 13]),
        cheek_right: avg(&pts, &[28, 29]),
        nose_wing_left: pts[NOSE_WING_L],
        nose_wing_right: pts[NOSE_WING_R],
        mouth_left: pts[MOUTH_L],
        mouth_right: pts[MOUTH_R],
        roi_min,
        roi_size,
        confidence: score,
        _pad: 0.0,
    };

    let mask_rgba = build_face_mask(&pts, &landmarks, forehead_h);
    FaceResult {
        landmarks,
        mask_rgba,
        points_106: pts,
    }
}

fn point_in_poly(x: f32, y: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        let intersect = ((yi > y) != (yj > y))
            && (x < (xj - xi) * (y - yi) / ((yj - yi).abs().max(1e-6) * (yj - yi).signum()) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn build_face_mask(pts: &[[f32; 2]], lm: &FaceLandmarks, forehead_h: f32) -> Vec<u8> {
    // Face polygon = ordered jaw contour + elliptical forehead arc (right temple -> left temple).
    let mut face_poly = poly(pts, &CONTOUR);
    let l = pts[1];
    let r = pts[17];
    let cx = 0.5 * (l[0] + r[0]);
    let cy = 0.5 * (l[1] + r[1]);
    let ax = 0.5 * (r[0] - l[0]) * 0.96;
    let ay = (cy - (0.5 * (lm.left_eye[1] + lm.right_eye[1]) - forehead_h)).max(0.0);
    for k in 1..12 {
        let a = std::f32::consts::PI * k as f32 / 12.0;
        face_poly.push([cx + ax * a.cos(), cy - ay * a.sin()]);
    }

    let left_eye = poly(pts, &LEFT_EYE);
    let right_eye = poly(pts, &RIGHT_EYE);
    let left_brow = poly(pts, &LEFT_BROW);
    let right_brow = poly(pts, &RIGHT_BROW);
    let lips = poly(pts, &OUTER_LIPS);
    let mouth = poly(pts, &INNER_MOUTH);

    let eye_w = |e: &[[f32; 2]]| ((e[0][0] - e[4][0]).powi(2) + (e[0][1] - e[4][1]).powi(2)).sqrt();
    let lew = eye_w(&left_eye);
    let rew = eye_w(&right_eye);

    let s = MASK_SIZE as usize;
    let mut skin = vec![0f32; s * s];
    let mut teeth = vec![0f32; s * s];
    let mut eye = vec![0f32; s * s];
    let mut under = vec![0f32; s * s];

    for py in 0..s {
        let y = lm.roi_min[1] + (py as f32 + 0.5) / s as f32 * lm.roi_size[1];
        for px in 0..s {
            let x = lm.roi_min[0] + (px as f32 + 0.5) / s as f32 * lm.roi_size[0];
            let i = py * s + px;
            if !point_in_poly(x, y, &face_poly) {
                continue;
            }
            let in_eye = point_in_poly(x, y, &left_eye) || point_in_poly(x, y, &right_eye);
            let in_brow = point_in_poly(x, y, &left_brow) || point_in_poly(x, y, &right_brow);
            let in_lip = point_in_poly(x, y, &lips);
            if !in_eye && !in_brow && !in_lip {
                skin[i] = 1.0;
            }
            if point_in_poly(x, y, &mouth) {
                teeth[i] = 1.0;
            }
            if in_eye {
                eye[i] = 1.0;
            }
            // Under-eye crescent: ellipse just below the lower lid.
            if !in_eye {
                for (c, w) in [(lm.left_eye, lew), (lm.right_eye, rew)] {
                    let dx = (x - c[0]) / (w * 0.62);
                    let dy = (y - (c[1] + w * 0.36)) / (w * 0.30);
                    let d = (dx * dx + dy * dy).sqrt();
                    if d < 1.0 && y > c[1] {
                        under[i] = under[i].max(1.0 - d * d);
                    }
                }
            }
        }
    }

    // Feather: two separable box passes ~ gaussian. Radii are in mask texels (face ROI space).
    let skin = blur2(&skin, s, 5);
    let under = blur2(&under, s, 4);
    let teeth = blur2(&teeth, s, 1);
    let eye = blur2(&eye, s, 1);

    let mut out = vec![0u8; s * s * 4];
    for i in 0..s * s {
        out[i * 4] = (skin[i] * 255.0) as u8;
        out[i * 4 + 1] = (teeth[i] * 255.0) as u8;
        out[i * 4 + 2] = (eye[i] * 255.0) as u8;
        out[i * 4 + 3] = (under[i] * 255.0) as u8;
    }
    out
}

fn box_pass(src: &[f32], s: usize, r: usize, horizontal: bool) -> Vec<f32> {
    let mut dst = vec![0f32; s * s];
    let n = (2 * r + 1) as f32;
    for a in 0..s {
        let at = |b: isize| -> f32 {
            let b = b.clamp(0, s as isize - 1) as usize;
            if horizontal { src[a * s + b] } else { src[b * s + a] }
        };
        let mut acc = 0.0;
        for b in -(r as isize)..=(r as isize) {
            acc += at(b);
        }
        for b in 0..s {
            let v = acc / n;
            if horizontal { dst[a * s + b] = v } else { dst[b * s + a] = v }
            acc += at(b as isize + r as isize + 1) - at(b as isize - r as isize);
        }
    }
    dst
}

fn blur2(src: &[f32], s: usize, r: usize) -> Vec<f32> {
    let mut v = src.to_vec();
    for _ in 0..2 {
        v = box_pass(&v, s, r, true);
        v = box_pass(&v, s, r, false);
    }
    v
}

#[cfg(test)]
mod model_probe {
    use super::*;
    use ort::ep::DirectML;

    /// `MODEL_PROBE=1 cargo test --release model_probe -- --nocapture`
    #[test]
    fn model_probe() {
        if std::env::var("MODEL_PROBE").is_err() { return; }
        let dir = PathBuf::from(std::env::var("LOCALAPPDATA").unwrap()).join("RetouchStudio/models");
        let env = shared_env().unwrap();
        for (name, shape) in [
            ("scrfd_2.5g.onnx", [1usize, 3, 640, 640]),
            ("resnet18.onnx", [1, 3, 512, 512]),
            ("segformer_b0.onnx", [1, 3, 512, 512]),
            ("gpen_bfr_256.onnx", [1, 3, 256, 256]),
        ] {
            for gpu in [false, true] {
                let mut b = Session::builder(&env).unwrap().with_intra_threads(4).unwrap();
                if gpu {
                    b = b.with_memory_pattern(false).unwrap();
                    match b.with_execution_providers([DirectML::default().build().error_on_failure()]) {
                        Ok(nb) => b = nb,
                        Err(e) => { println!("{name} DML register failed: {e}"); continue; }
                    }
                }
                let mut s = match b.commit_from_file(dir.join(name)) { Ok(s) => s, Err(e) => { println!("{name} load fail gpu={gpu}: {e}"); continue; } };
                if !gpu {
                    for i in s.inputs() { println!("{name} IN  {} {:?}", i.name(), i.dtype()); }
                    for o in s.outputs() { println!("{name} OUT {} {:?}", o.name(), o.dtype()); }
                }
                let n: usize = shape.iter().product();
                let mut times = vec![];
                for _ in 0..4 {
                    let t = Tensor::from_array((shape, vec![0.1f32; n])).unwrap();
                    let t0 = std::time::Instant::now();
                    let out = s.run(ort::inputs![t]);
                    if let Err(e) = &out { println!("{name} run err gpu={gpu}: {e}"); break; }
                    if times.is_empty() {
                        for (k, v) in out.unwrap().iter() { println!("{name}   -> {k} {:?}", v.shape()); }
                    }
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                println!("{name} gpu={gpu} ms per run: {:?}", times.iter().map(|t| *t as i32).collect::<Vec<_>>());
            }
        }
    }
}
