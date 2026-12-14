use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetouchTab {
    Face,
    Reshape,
    Enhance,
    Presets,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RetouchParams {
    // --- Face / Skin (0.0 .. 100.0) ---
    pub smooth: f32,
    pub brighten: f32,
    pub even_skin: f32,
    pub dark_circles: f32,
    pub teeth_whiten: f32,
    pub eye_brighten: f32,
    pub smile_lines: f32,
    pub whiten: f32,
    pub sharpen: f32,

    // --- Reshape (-100.0 .. 100.0) ---
    pub slim_face: f32,
    pub jawline: f32,
    pub chin: f32,
    pub eye_size: f32,
    pub nose_slim: f32,
    pub lips: f32,
    pub face_small: f32,

    // --- Enhance (whole frame) ---
    pub auto_enhance: f32, // 0..100
    pub exposure: f32,     // -100..100
    pub contrast: f32,     // -100..100
    pub vibrance: f32,     // -100..100
    pub warmth: f32,       // -100..100
    pub clarity: f32,      // 0..100
    pub denoise: f32,      // 0..100
    /// AI face restore strength (0..100); runs on the CPU/ONNX side, not in the shader.
    pub face_restore: f32,
}

impl Default for RetouchParams {
    fn default() -> Self {
        Self {
            smooth: 0.0,
            brighten: 0.0,
            even_skin: 0.0,
            dark_circles: 0.0,
            teeth_whiten: 0.0,
            eye_brighten: 0.0,
            smile_lines: 0.0,
            whiten: 0.0,
            sharpen: 0.0,
            slim_face: 0.0,
            jawline: 0.0,
            chin: 0.0,
            eye_size: 0.0,
            nose_slim: 0.0,
            lips: 0.0,
            face_small: 0.0,
            auto_enhance: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            vibrance: 0.0,
            warmth: 0.0,
            clarity: 0.0,
            denoise: 0.0,
            face_restore: 0.0,
        }
    }
}

impl RetouchParams {
    pub fn preset_natural() -> Self {
        Self {
            smooth: 55.0,
            brighten: 20.0,
            even_skin: 50.0,
            dark_circles: 40.0,
            teeth_whiten: 20.0,
            eye_brighten: 22.0,
            smile_lines: 30.0,
            sharpen: 15.0,
            ..Default::default()
        }
    }

    pub fn preset_studio_glow() -> Self {
        Self {
            smooth: 78.0,
            brighten: 35.0,
            even_skin: 72.0,
            dark_circles: 60.0,
            teeth_whiten: 35.0,
            eye_brighten: 35.0,
            smile_lines: 45.0,
            whiten: 25.0,
            sharpen: 20.0,
            slim_face: 15.0,
            jawline: 10.0,
            eye_size: 10.0,
            ..Default::default()
        }
    }

    pub fn preset_portrait_clean() -> Self {
        Self {
            smooth: 48.0,
            brighten: 22.0,
            even_skin: 52.0,
            dark_circles: 60.0,
            teeth_whiten: 28.0,
            eye_brighten: 30.0,
            smile_lines: 40.0,
            sharpen: 25.0,
            ..Default::default()
        }
    }

    /// One-click video quality boost (no face changes).
    pub fn preset_enhance() -> Self {
        Self {
            auto_enhance: 70.0,
            vibrance: 20.0,
            clarity: 30.0,
            denoise: 25.0,
            ..Default::default()
        }
    }

    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }
}
