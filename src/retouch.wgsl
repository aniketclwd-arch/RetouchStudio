// CapCut-style Retouch: AI-landmark driven face reshape + skin beautify, single compute pass.
// Layouts must match `FaceLandmarks` (face_detect.rs) and `ShaderParams` (gpu_retouch.rs).

struct FaceLandmarks {
    center: vec2<f32>,
    radius: vec2<f32>,
    left_eye: vec2<f32>,
    right_eye: vec2<f32>,
    nose: vec2<f32>,
    mouth: vec2<f32>,
    chin: vec2<f32>,
    jaw_left: vec2<f32>,
    jaw_right: vec2<f32>,
    cheek_left: vec2<f32>,
    cheek_right: vec2<f32>,
    nose_wing_left: vec2<f32>,
    nose_wing_right: vec2<f32>,
    mouth_left: vec2<f32>,
    mouth_right: vec2<f32>,
    roi_min: vec2<f32>,
    roi_size: vec2<f32>,
    confidence: f32,
    _pad: f32,
};

struct Params {
    width: u32,
    height: u32,
    smooth_skin: f32,
    brighten: f32,
    even_skin: f32,
    dark_circles: f32,
    teeth_whiten: f32,
    eye_brighten: f32,
    smile_lines: f32,
    whiten: f32,
    sharpen: f32,
    slim_face: f32,
    jawline: f32,
    chin: f32,
    eye_size: f32,
    nose_slim: f32,
    lips: f32,
    face_small: f32,
    auto_enhance: f32,
    exposure: f32,
    contrast: f32,
    vibrance: f32,
    warmth: f32,
    clarity: f32,
    denoise: f32,
    auto_black: f32,
    auto_white: f32,
    auto_gamma: f32,
    auto_wb_r: f32,
    auto_wb_b: f32,
    face_count: u32,
    _pad1: f32,
    faces: array<FaceLandmarks, 4>,
};

const MAX_FACES: u32 = 4u;

// The face currently being processed (set per face in `main`) and its mask-atlas slot.
var<private> F: FaceLandmarks;
var<private> F_SLOT: u32;

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> u: Params;
@group(0) @binding(4) var mask_tex: texture_2d<f32>;

const GOLDEN_ANGLE: f32 = 2.39996323;

fn dims() -> vec2<f32> {
    return vec2<f32>(f32(u.width), f32(u.height));
}

// Sample the frame at a pixel-space position.
fn sample_px(p: vec2<f32>) -> vec3<f32> {
    let uv = clamp(p / dims(), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(input_tex, input_sampler, uv, 0.0).rgb;
}

// Mask lives in face-ROI space, not frame space.
fn sample_mask_px(p: vec2<f32>) -> vec4<f32> {
    let uv = p / dims();
    let m = (uv - F.roi_min) / max(F.roi_size, vec2<f32>(1e-4));
    if (m.x < 0.0 || m.y < 0.0 || m.x > 1.0 || m.y > 1.0) {
        return vec4<f32>(0.0);
    }
    // atlas: slot i occupies x in [i/MAX_FACES, (i+1)/MAX_FACES]; stay half a texel inside it
    let half_texel = 0.5 / 256.0;
    let mx = clamp(m.x, half_texel, 1.0 - half_texel);
    let atlas = vec2<f32>((f32(F_SLOT) + mx) / f32(MAX_FACES), m.y);
    return textureSampleLevel(mask_tex, input_sampler, atlas, 0.0);
}

fn lm(p: vec2<f32>) -> vec2<f32> {
    return p * dims();
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

// Soft YCbCr skin likelihood; keeps beard/hair/background out even inside the polygon.
fn skin_prob(c: vec3<f32>) -> f32 {
    let y = luma(c);
    let cb = 0.5 - 0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
    let cr = 0.5 + 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
    let d_cb = (cb - 0.42) / 0.09;
    let d_cr = (cr - 0.585) / 0.085;
    let s = exp(-0.5 * (d_cb * d_cb + d_cr * d_cr));
    return smoothstep(0.05, 0.45, s) * smoothstep(0.06, 0.18, y);
}

// ---------------------------------------------------------------- reshape (inverse warps)

// Local scale around c: s > 0 magnifies (eyes bigger), s < 0 shrinks.
fn bulge(p: vec2<f32>, c: vec2<f32>, radius: f32, s: f32) -> vec2<f32> {
    if (abs(s) < 0.001 || radius < 1.0) {
        return p;
    }
    let d = p - c;
    let dist = length(d);
    if (dist >= radius) {
        return p;
    }
    let t = 1.0 - dist / radius;
    return c + d * (1.0 - s * t * t);
}

// Push content inside a circle at `c` along `dir` (pixels) by `s`.
fn push(p: vec2<f32>, c: vec2<f32>, dir: vec2<f32>, radius: f32, s: f32) -> vec2<f32> {
    if (abs(s) < 0.001 || radius < 1.0) {
        return p;
    }
    let dist = length(p - c);
    if (dist >= radius) {
        return p;
    }
    let t = 1.0 - dist / radius;
    let w = t * t * (3.0 - 2.0 * t);
    return p - dir * (s * w);
}

// Horizontal pinch toward c.x inside an ellipse (nose slim).
fn pinch_x(p: vec2<f32>, c: vec2<f32>, rx: f32, ry: f32, s: f32) -> vec2<f32> {
    if (abs(s) < 0.001 || rx < 1.0 || ry < 1.0) {
        return p;
    }
    let dx = (p.x - c.x) / rx;
    let dy = (p.y - c.y) / ry;
    let r2 = dx * dx + dy * dy;
    if (r2 >= 1.0) {
        return p;
    }
    let w = (1.0 - r2) * (1.0 - r2);
    return vec2<f32>(p.x + (p.x - c.x) * s * w, p.y);
}

fn apply_reshape(p_in: vec2<f32>, gate: f32) -> vec2<f32> {
    if (gate < 0.01) {
        return p_in;
    }
    var p = p_in;
    let le = lm(F.left_eye);
    let re = lm(F.right_eye);
    let nose = lm(F.nose);
    let mouth = lm(F.mouth);
    let chin = lm(F.chin);
    let center = lm(F.center);
    let face_w = F.radius.x * 2.0 * f32(u.width);
    let face_h = F.radius.y * 2.0 * f32(u.height);
    let ipd = length(re - le);

    // Small face: shrink the whole face toward its center.
    p = bulge(p, center, max(face_w, face_h) * 0.75, -u.face_small * 0.16 * gate);

    // Slim face: cheeks inward toward the nose line.
    let cl = lm(F.cheek_left);
    let cr = lm(F.cheek_right);
    p = push(p, cl, (vec2<f32>(nose.x, cl.y) - cl) * 0.12, face_w * 0.42, u.slim_face * gate);
    p = push(p, cr, (vec2<f32>(nose.x, cr.y) - cr) * 0.12, face_w * 0.42, u.slim_face * gate);

    // V-shape jawline: lower jaw inward & slightly up toward the mouth.
    let jl = lm(F.jaw_left);
    let jr = lm(F.jaw_right);
    p = push(p, jl, (mouth - jl) * 0.16, face_w * 0.34, u.jawline * gate);
    p = push(p, jr, (mouth - jr) * 0.16, face_w * 0.34, u.jawline * gate);

    // Chin: + longer, - shorter.
    p = push(p, chin, (chin - mouth) * 0.22, face_w * 0.30, u.chin * gate);

    // Eyes: + bigger, - smaller.
    p = bulge(p, le, ipd * 0.42, u.eye_size * 0.24 * gate);
    p = bulge(p, re, ipd * 0.42, u.eye_size * 0.24 * gate);

    // Nose slim: pinch nostril wings toward the nose center line.
    let wl = lm(F.nose_wing_left);
    let wr = lm(F.nose_wing_right);
    let wing_w = length(wr - wl);
    let nose_c = vec2<f32>(0.5 * (wl.x + wr.x), mix(nose.y, 0.5 * (wl.y + wr.y), 0.6));
    p = pinch_x(p, nose_c, wing_w * 0.95, wing_w * 1.1, u.nose_slim * 0.22 * gate);

    // Lips: + fuller, - thinner.
    let ml = lm(F.mouth_left);
    let mr = lm(F.mouth_right);
    p = bulge(p, mouth, length(mr - ml) * 0.75, u.lips * 0.20 * gate);

    return p;
}


// ---------------------------------------------------------------- enhance (whole frame)

// Edge-preserving 1.5px denoise (kills compression/sensor grain, keeps edges).
fn denoise_px(p: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    var acc = c;
    var ws = 1.0;
    let inv = 1.0 / (2.0 * 0.05 * 0.05);
    for (var i = 0; i < 8; i = i + 1) {
        let a = f32(i) * 0.785398;
        let r = select(1.0, 2.0, (i & 1) == 1);
        let s = sample_px(p + vec2<f32>(cos(a), sin(a)) * r);
        let d = s - c;
        let w = exp(-dot(d, d) * inv);
        acc += s * w;
        ws += w;
    }
    return acc / ws;
}

fn grade(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    // Auto enhance: smoothed auto-levels + gamma + gentle white balance.
    if (u.auto_enhance > 0.001) {
        var a = c * vec3<f32>(u.auto_wb_r, 1.0, u.auto_wb_b);
        a = clamp((a - vec3<f32>(u.auto_black)) / max(u.auto_white - u.auto_black, 0.2), vec3<f32>(0.0), vec3<f32>(1.0));
        a = pow(a, vec3<f32>(u.auto_gamma));
        // a touch of contrast & vibrance, as one-click enhancers do
        a = mix(a, a * a * (3.0 - 2.0 * a), 0.10);
        let l = luma(a);
        let sat = max(a.r, max(a.g, a.b)) - min(a.r, min(a.g, a.b));
        a = vec3<f32>(l) + (a - vec3<f32>(l)) * (1.0 + 0.18 * (1.0 - sat));
        c = mix(c, clamp(a, vec3<f32>(0.0), vec3<f32>(1.0)), u.auto_enhance);
    }
    // Exposure: +-0.6 stop, highlight-protected.
    if (abs(u.exposure) > 0.001) {
        let e = exp2(u.exposure * 0.6);
        c = select(c * e, vec3<f32>(1.0) - (vec3<f32>(1.0) - c) / e, vec3<bool>(u.exposure > 0.0));
    }
    // Contrast around mid-grey (S-curve for +, flatten for -).
    if (abs(u.contrast) > 0.001) {
        if (u.contrast > 0.0) {
            let s = c * c * (3.0 - 2.0 * c);
            c = mix(c, s, u.contrast * 0.85);
        } else {
            c = mix(c, vec3<f32>(0.5) + (c - vec3<f32>(0.5)) * 0.55, -u.contrast);
        }
    }
    // Warmth: + orange, - blue.
    if (abs(u.warmth) > 0.001) {
        c = c * vec3<f32>(1.0 + 0.10 * u.warmth, 1.0 + 0.015 * u.warmth, 1.0 - 0.10 * u.warmth);
    }
    // Vibrance: boosts muted colours more than saturated ones (protects skin).
    if (abs(u.vibrance) > 0.001) {
        let l = luma(c);
        let sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        // positive vibrance skips skin tones, like real vibrance does
        let amt = select(u.vibrance, u.vibrance * (1.0 - sat) * 1.2 * (1.0 - 0.7 * skin_prob(c)), u.vibrance > 0.0);
        c = vec3<f32>(l) + (c - vec3<f32>(l)) * (1.0 + amt);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn finish(gid: vec2<u32>, p: vec2<f32>, col_in: vec3<f32>) {
    var col = grade(col_in);
    // Clarity: midtone local contrast. Big edges (head vs wall) are left alone to avoid halos.
    if (u.clarity > 0.001) {
        let r = max(f32(u.height) * 0.008, 2.5);
        var blur = vec3<f32>(0.0);
        for (var i = 0; i < 8; i = i + 1) {
            let a = f32(i) * 0.785398 + 0.39;
            blur += sample_px(p + vec2<f32>(cos(a), sin(a)) * r);
        }
        blur = grade(blur / 8.0);
        let l = luma(col);
        let mid = clamp(l * (1.0 - l) * 4.0, 0.0, 1.0);
        let raw = luma(col) - luma(blur);
        let detail = raw * (1.0 - smoothstep(0.03, 0.10, abs(raw)));
        col += vec3<f32>(detail * u.clarity * 0.85 * mid);
    }
    textureStore(output_tex, vec2<i32>(gid), vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---------------------------------------------------------------- main

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let p0 = vec2<f32>(gid.xy) + vec2<f32>(0.5);
    let n_faces = min(u.face_count, MAX_FACES);

    // Reshape every face (inverse warps compose).
    var p = p0;
    for (var i = 0u; i < n_faces; i = i + 1u) {
        F = u.faces[i];
        p = apply_reshape(p, smoothstep(0.10, 0.45, F.confidence));
    }

    // Retouch with the face whose mask covers this pixel the most.
    var best = -1;
    var best_w = 0.002;
    for (var i = 0u; i < n_faces; i = i + 1u) {
        F = u.faces[i];
        F_SLOT = i;
        let mm = sample_mask_px(p) * smoothstep(0.10, 0.45, F.confidence);
        let w = mm.r + mm.g + mm.b + mm.a;
        if (w > best_w) {
            best_w = w;
            best = i32(i);
        }
    }
    if (best >= 0) {
        F = u.faces[u32(best)];
        F_SLOT = u32(best);
    }
    let gate = select(0.0, smoothstep(0.10, 0.45, F.confidence), best >= 0);

    var orig = sample_px(p);
    if (u.denoise > 0.001) {
        orig = mix(orig, denoise_px(p, orig), u.denoise);
    }
    var col = orig;
    let m = sample_mask_px(p) * gate;
    if (m.r + m.g + m.b + m.a < 0.002) {
        finish(gid.xy, p, col);
        return;
    }

    let face_w = max(F.radius.x * 2.0 * f32(u.width), 48.0);
    let sp = m.r * mix(0.12, 1.0, skin_prob(orig));
    let teeth_mask = m.g;
    let eye_mask = m.b;
    let under_eye = m.a;

    // 1) Smooth (+ blemish removal) & Even skin tone.
    //    Face-scale-aware edge-preserving surface blur on a golden-angle spiral, then put the
    //    fine pore texture back so skin stays natural instead of plastic.
    if ((u.smooth_skin > 0.001 || u.even_skin > 0.001) && sp > 0.01) {
        let radius = face_w * mix(0.012, 0.034, max(u.smooth_skin, u.even_skin * 0.6));
        let sigma_r = 0.045 + 0.09 * u.smooth_skin;
        let inv = 1.0 / (2.0 * sigma_r * sigma_r);
        var acc = col;
        var wsum = 1.0;
        // `wide` = skin-only neighbourhood mean (beard/hair/background samples are ignored).
        var wide = col * 0.5;
        var wide_w = 0.5;
        let n = 32;
        for (var i = 0; i < n; i = i + 1) {
            let fi = f32(i) + 0.5;
            let r = sqrt(fi / f32(n)) * radius;
            let a = fi * GOLDEN_ANGLE;
            let s = sample_px(p + vec2<f32>(cos(a), sin(a)) * r);
            let d = s - col;
            let sk = skin_prob(s);
            let w = exp(-dot(d, d) * inv) * mix(0.3, 1.0, sk);
            acc += s * w;
            wsum += w;
            wide += s * sk;
            wide_w += sk;
        }
        let surface = acc / wsum;
        wide = wide / wide_w;

        // Fine detail (pores) = pixel minus its 1px neighbourhood.
        let fine_blur = 0.25 * (sample_px(p + vec2<f32>(1.0, 0.0)) + sample_px(p - vec2<f32>(1.0, 0.0))
            + sample_px(p + vec2<f32>(0.0, 1.0)) + sample_px(p - vec2<f32>(0.0, 1.0)));
        let pores = clamp(col - fine_blur, vec3<f32>(-0.03), vec3<f32>(0.03));

        if (u.smooth_skin > 0.001) {
            // Pimples / dark spots: darker or redder than the surrounding skin -> pull toward `wide`.
            let dark = clamp((luma(wide) - luma(col)) / 0.10, 0.0, 1.0);
            let red = clamp(((col.r - col.g) - (wide.r - wide.g)) / 0.08, 0.0, 1.0);
            let spot = max(dark, red) * smoothstep(0.0, 0.5, u.smooth_skin);
            var smoothed = mix(surface, wide, spot * 0.85);
            smoothed += pores * mix(0.75, 0.35, u.smooth_skin);
            let k = clamp(pow(u.smooth_skin, 0.8), 0.0, 1.0) * sp;
            col = mix(col, smoothed, k);
        }
        if (u.even_skin > 0.001) {
            // Even tone: keep this pixel's luminance, take the neighbourhood's chroma
            // (removes blotchy redness), and soften large-scale luminance patches.
            let target_chroma = wide - vec3<f32>(luma(wide));
            let l = mix(luma(col), luma(wide), 0.35 * u.even_skin);
            let evened = vec3<f32>(l) + target_chroma;
            col = mix(col, clamp(evened, vec3<f32>(0.0), vec3<f32>(1.0)), u.even_skin * 0.85 * sp);
        }
    }

    // 2) Dark circles: match under-eye luminance & tint to the cheek just below it.
    if (u.dark_circles > 0.001 && under_eye > 0.01) {
        let le = lm(F.left_eye);
        let re = lm(F.right_eye);
        let eye = select(re, le, length(p - le) < length(p - re));
        let ipd = length(re - le);
        let ref_c = eye + vec2<f32>(0.0, ipd * 0.48);
        let off = ipd * 0.08;
        let ref_col = 0.2 * (sample_px(ref_c) + sample_px(ref_c + vec2<f32>(off, 0.0))
            + sample_px(ref_c - vec2<f32>(off, 0.0)) + sample_px(ref_c + vec2<f32>(0.0, off))
            + sample_px(ref_c + vec2<f32>(off, off)));
        let gain = clamp(luma(ref_col) / max(luma(col), 0.02), 1.0, 1.7);
        var fixed = col * gain;
        fixed = mix(fixed, fixed - vec3<f32>(luma(fixed)) + ref_col - vec3<f32>(luma(ref_col)) + vec3<f32>(luma(fixed)), 0.6);
        col = mix(col, clamp(fixed, vec3<f32>(0.0), vec3<f32>(1.0)), under_eye * u.dark_circles);
    }

    // 3) Smile lines (nasolabial folds): lift the crease from nose wing to mouth corner.
    if (u.smile_lines > 0.001 && m.r > 0.01) {
        let nose = lm(F.nose);
        let mouth = lm(F.mouth);
        let width = face_w * 0.045;
        var w = 0.0;
        for (var side = 0; side < 2; side = side + 1) {
            let wing = select(lm(F.nose_wing_right), lm(F.nose_wing_left), side == 0);
            let corner = select(lm(F.mouth_right), lm(F.mouth_left), side == 0);
            let a = wing + (wing - nose) * 0.35;
            let b = corner + (corner - mouth) * 0.30;
            let ab = b - a;
            let h = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-3), 0.0, 1.0);
            let d = length(p - (a + ab * h));
            w = max(w, 1.0 - smoothstep(width * 0.3, width, d));
        }
        if (w > 0.001) {
            var ring = vec3<f32>(0.0);
            for (var i = 0; i < 8; i = i + 1) {
                let ang = f32(i) * 0.785398;
                ring += sample_px(p + vec2<f32>(cos(ang), sin(ang)) * width * 1.4);
            }
            ring = ring / 8.0;
            let lift = max(luma(ring) - luma(col), 0.0);
            let fixed = col + vec3<f32>(lift) * 1.1;
            col = mix(col, clamp(fixed, vec3<f32>(0.0), vec3<f32>(1.0)), w * m.r * u.smile_lines);
        }
    }

    // Tone ops (brighten / whiten). Two ideas keep beard & stubble untouched without hard edges:
    //  * the skin gate comes from a wide, smooth neighbourhood colour (never a per-pixel 0/1 test)
    //  * the lift is a luminance curve that fades out for dark pixels, so individual dark hairs
    //    inside a "skin" area barely move -> no grey beard, no visible boundary.
    var tone_sp = 0.0;
    if ((u.brighten > 0.001 || u.whiten > 0.001) && m.r > 0.01) {
        var nb = vec3<f32>(0.0);
        let rr = face_w * 0.05;
        for (var i = 0; i < 12; i = i + 1) {
            let a = f32(i) * 0.523599;
            nb += sample_px(p + vec2<f32>(cos(a), sin(a)) * rr * select(0.55, 1.0, (i & 1) == 0));
        }
        nb = nb / 12.0;
        tone_sp = m.r * smoothstep(0.02, 0.55, skin_prob(nb));
    }

    // 4) Brighten: radiance lift of skin luminance, natural hue kept.
    if (u.brighten > 0.001 && tone_sp > 0.01) {
        let l = max(luma(col), 0.004);
        let nl = pow(l, 1.0 / (1.0 + u.brighten * 0.40));
        let w_dark = smoothstep(0.06, 0.30, l);
        let lifted = col + vec3<f32>((nl - l) * w_dark) * mix(vec3<f32>(1.0), col / l, 0.45);
        col = mix(col, clamp(lifted, vec3<f32>(0.0), vec3<f32>(1.0)), tone_sp);
    }

    // 5) Whiten: fairer skin that keeps its natural warmth (no ashy grey, no orange cast).
    if (u.whiten > 0.001 && tone_sp > 0.01) {
        let l = max(luma(col), 0.004);
        let nl = 1.0 - (1.0 - l) * (1.0 - 0.26 * u.whiten);
        let w_dark = smoothstep(0.08, 0.34, l);
        let fair = col + vec3<f32>((nl - l) * w_dark) * mix(vec3<f32>(1.0), col / l, 0.35);
        col = mix(col, clamp(fair, vec3<f32>(0.0), vec3<f32>(1.0)), tone_sp);
    }

    // 6) Brighten eyes: contrast + lift on the eye polygon (iris pops, whites cleaner).
    if (u.eye_brighten > 0.001 && eye_mask > 0.01) {
        let boosted = (col - vec3<f32>(0.5)) * (1.0 + u.eye_brighten * 0.30) + vec3<f32>(0.5 + u.eye_brighten * 0.06);
        col = mix(col, clamp(boosted, vec3<f32>(0.0), vec3<f32>(1.0)), eye_mask * 0.85);
    }

    // 7) Whiten teeth: remove yellow & lift, only on bright inner-mouth pixels (not gums/tongue).
    if (u.teeth_whiten > 0.001 && teeth_mask > 0.01) {
        let y = luma(col);
        let gate_t = smoothstep(0.22, 0.55, y) * (1.0 - smoothstep(0.18, 0.40, col.r - col.g));
        var white = col;
        white.b = mix(white.b, 0.5 * (white.r + white.g), 0.85);
        white = mix(white, vec3<f32>(luma(white)), 0.35) * (1.0 + 0.10 * u.teeth_whiten);
        col = mix(col, clamp(white, vec3<f32>(0.0), vec3<f32>(1.0)), teeth_mask * gate_t * u.teeth_whiten);
    }

    // 8) Sharpen: crisp eyes, brows, lips, beard edges; gentle on smoothed skin.
    if (u.sharpen > 0.001) {
        let blur = 0.25 * (sample_px(p + vec2<f32>(1.0, 0.0)) + sample_px(p - vec2<f32>(1.0, 0.0))
            + sample_px(p + vec2<f32>(0.0, 1.0)) + sample_px(p - vec2<f32>(0.0, 1.0)));
        let detail = orig - blur;
        let face_area = clamp(m.r + eye_mask + teeth_mask, 0.0, 1.0);
        let k = u.sharpen * 1.4 * (1.0 - 0.75 * sp * u.smooth_skin) * face_area;
        col += detail * k;
    }

    finish(gid.xy, p, col);
}
