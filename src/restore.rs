//! AI face restore (GPEN-BFR-256): align each face to the FFHQ template with a similarity
//! transform from 5 landmarks, restore it, and blend it back with a feathered mask.
//! This is the "Enhance quality" style step: recovers detail on blurry / compressed faces.

use crate::face_detect::{build_session, five_points, FaceResult};
use crate::models::{self, ModelId};
use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

const SIZE: usize = 256;
/// FFHQ 512 alignment template scaled to 256 (image-left eye, image-right eye, nose, mouth L, mouth R).
const TEMPLATE: [[f32; 2]; 5] = [
    [96.490_69, 119.973_54],
    [159.451_39, 120.096_8],
    [128.317_08, 157.009_67],
    [100.630_585, 185.705_22],
    [156.544_53, 185.575_59],
];

pub struct FaceRestorer {
    sess: Session,
    pub gpu: bool,
}

/// frame(px) -> crop(px) similarity transform: q = [c -s; s c] p + t
#[derive(Clone, Copy)]
struct Similarity {
    c: f32,
    s: f32,
    tx: f32,
    ty: f32,
}

impl Similarity {
    fn estimate(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Self {
        let n = 5.0;
        let (mut msx, mut msy, mut mdx, mut mdy) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..5 {
            msx += src[i][0];
            msy += src[i][1];
            mdx += dst[i][0];
            mdy += dst[i][1];
        }
        let (msx, msy, mdx, mdy) = (msx / n, msy / n, mdx / n, mdy / n);
        let (mut a, mut b, mut norm) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..5 {
            let (px, py) = (src[i][0] - msx, src[i][1] - msy);
            let (qx, qy) = (dst[i][0] - mdx, dst[i][1] - mdy);
            a += px * qx + py * qy;
            b += px * qy - py * qx;
            norm += px * px + py * py;
        }
        let c = a / norm.max(1e-6);
        let s = b / norm.max(1e-6);
        Self {
            c,
            s,
            tx: mdx - (c * msx - s * msy),
            ty: mdy - (s * msx + c * msy),
        }
    }
    fn fwd(&self, x: f32, y: f32) -> (f32, f32) {
        (self.c * x - self.s * y + self.tx, self.s * x + self.c * y + self.ty)
    }
    fn inv(&self, u: f32, v: f32) -> (f32, f32) {
        let d = self.c * self.c + self.s * self.s;
        let (x, y) = (u - self.tx, v - self.ty);
        ((self.c * x + self.s * y) / d, (-self.s * x + self.c * y) / d)
    }
    fn scale(&self) -> f32 {
        (self.c * self.c + self.s * self.s).sqrt()
    }
}

fn bilinear(img: &[u8], w: usize, h: usize, ch: usize, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, w as f32 - 1.001);
    let y = y.clamp(0.0, h as f32 - 1.001);
    let (x0, y0) = (x as usize, y as usize);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let px = |xx: usize, yy: usize, c: usize| img[(yy * w + xx) * ch + c] as f32;
    let mut out = [0f32; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let top = px(x0, y0, c) * (1.0 - fx) + px(x0 + 1, y0, c) * fx;
        let bot = px(x0, y0 + 1, c) * (1.0 - fx) + px(x0 + 1, y0 + 1, c) * fx;
        *o = top * (1.0 - fy) + bot * fy;
    }
    out
}

impl FaceRestorer {
    pub fn new(use_gpu: bool, threads: usize) -> Result<Self> {
        let path = models::find(ModelId::FaceRestore)
            .ok_or_else(|| anyhow::anyhow!("Face restore model not installed"))?;
        let (sess, gpu) = build_session(&path, use_gpu, threads)?;
        Ok(Self { sess, gpu })
    }

    /// Restore every face in place. `strength` 0..1.
    pub fn apply(&mut self, rgba: &mut [u8], width: u32, height: u32, faces: &[FaceResult], strength: f32) -> Result<()> {
        if strength <= 0.001 {
            return Ok(());
        }
        let (w, h) = (width as usize, height as usize);
        for face in faces {
            let conf_gate = ((face.landmarks.confidence - 0.10) / 0.35).clamp(0.0, 1.0);
            if conf_gate <= 0.0 || face.points_106.len() < 106 {
                continue;
            }
            let pts = five_points(&face.points_106);
            let src: [[f32; 2]; 5] = pts.map(|p| [p[0] * w as f32, p[1] * h as f32]);
            let m = Similarity::estimate(&src, &TEMPLATE);

            // 1) aligned crop
            let plane = SIZE * SIZE;
            let mut input = vec![0f32; 3 * plane];
            for v in 0..SIZE {
                for u in 0..SIZE {
                    let (x, y) = m.inv(u as f32 + 0.5, v as f32 + 0.5);
                    let c = bilinear(rgba, w, h, 4, x - 0.5, y - 0.5);
                    for k in 0..3 {
                        input[k * plane + v * SIZE + u] = (c[k] / 255.0 - 0.5) / 0.5;
                    }
                }
            }
            // 2) restore
            let t = Tensor::from_array(([1usize, 3, SIZE, SIZE], input.clone())).map_err(|e| anyhow::anyhow!("{e}"))?;
            let outs = self.sess.run(ort::inputs![t]).map_err(|e| anyhow::anyhow!("{e}"))?;
            let (_, out) = outs[0].try_extract_tensor::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
            // Keep the original colour & tone: GPEN tends to darken / add contrast. Match the
            // restored crop's per-channel mean and spread (centre region) to the input crop.
            let mut stats = [[0f64; 4]; 3]; // [in_sum, in_sq, out_sum, out_sq]
            let mut cnt = 0f64;
            for v in SIZE / 4..SIZE * 3 / 4 {
                for u in SIZE / 4..SIZE * 3 / 4 {
                    let i = v * SIZE + u;
                    for k in 0..3 {
                        let a = input[k * plane + i] as f64;
                        let b = out[k * plane + i] as f64;
                        stats[k][0] += a;
                        stats[k][1] += a * a;
                        stats[k][2] += b;
                        stats[k][3] += b * b;
                    }
                    cnt += 1.0;
                }
            }
            let mut gain = [1f32; 3];
            let mut offs = [0f32; 3];
            for k in 0..3 {
                let (mi, mo) = (stats[k][0] / cnt, stats[k][2] / cnt);
                let si = (stats[k][1] / cnt - mi * mi).max(1e-6).sqrt();
                let so = (stats[k][3] / cnt - mo * mo).max(1e-6).sqrt();
                gain[k] = ((si / so) as f32).clamp(0.7, 1.3);
                offs[k] = (mi - mo * gain[k] as f64) as f32;
            }
            let mut restored = vec![0u8; plane * 3];
            for i in 0..plane {
                for k in 0..3 {
                    let v = out[k * plane + i] * gain[k] + offs[k];
                    restored[i * 3 + k] = ((v * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
            drop(outs);

            // GPEN-256 has only 256px of detail: on faces much larger than that, blend less
            // so we never replace real detail with a softer reconstruction.
            let size_gate = (m.scale() * 1.4).clamp(0.35, 1.0);
            let k = strength * conf_gate * size_gate;

            // 3) paste back over the crop's bounding box with a feathered box mask
            let corners = [(0.0, 0.0), (SIZE as f32, 0.0), (0.0, SIZE as f32), (SIZE as f32, SIZE as f32)];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for (u, v) in corners {
                let (x, y) = m.inv(u, v);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
            let (x0, y0) = (x0.max(0.0) as usize, y0.max(0.0) as usize);
            let (x1, y1) = ((x1.ceil() as usize).min(w), (y1.ceil() as usize).min(h));
            let feather = SIZE as f32 * 0.14;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (u, v) = m.fwd(x as f32 + 0.5, y as f32 + 0.5);
                    if u < 0.0 || v < 0.0 || u >= SIZE as f32 || v >= SIZE as f32 {
                        continue;
                    }
                    let edge = u.min(v).min(SIZE as f32 - u).min(SIZE as f32 - v);
                    let t = (edge / feather).clamp(0.0, 1.0);
                    let a = t * t * (3.0 - 2.0 * t) * k;
                    if a <= 0.001 {
                        continue;
                    }
                    let r = bilinear(&restored, SIZE, SIZE, 3, u - 0.5, v - 0.5);
                    let i = (y * w + x) * 4;
                    for c in 0..3 {
                        let o = rgba[i + c] as f32;
                        rgba[i + c] = (o + (r[c] - o) * a).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        Ok(())
    }
}
