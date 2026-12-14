//! User settings (persisted as JSON) + hardware detection that picks the AI quality tier.

use crate::models::{self, ModelId};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityTier {
    /// Pick from the detected hardware.
    Auto,
    /// Low-end devices: fast detector + landmark-based masks.
    Lite,
    /// Accurate detector + AI face parsing every few frames.
    Balanced,
    /// Everything every frame, plus AI face restore.
    Quality,
}

impl QualityTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Lite => "Lite",
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Auto => "Chooses the best tier for this computer",
            Self::Lite => "Fastest. Landmark-based masks. For low-end PCs and laptops",
            Self::Balanced => "AI face parsing for precise skin masks, better face detection",
            Self::Quality => "Parsing on every frame and AI face restore. Needs a good GPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Auto,
    Gpu,
    Cpu,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Gpu => "GPU (DirectML)",
            Self::Cpu => "CPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RestorePreview {
    Off,
    WhenPaused,
    Always,
}

impl RestorePreview {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Export only",
            Self::WhenPaused => "When paused",
            Self::Always => "Always",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub tier: QualityTier,
    pub device: Device,
    /// 0 = automatic.
    pub cpu_threads: usize,
    /// Run face parsing every N frames. 0 = automatic.
    pub parse_interval: u32,
    pub max_faces: usize,
    pub restore_preview: RestorePreview,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tier: QualityTier::Auto,
            device: Device::Auto,
            cpu_threads: 0,
            parse_interval: 0,
            max_faces: 4,
            restore_preview: RestorePreview::WhenPaused,
        }
    }
}

impl Settings {
    fn path() -> PathBuf {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        base.join("RetouchStudio").join("settings.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let p = Self::path();
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(p, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct Hardware {
    pub cpu_cores: usize,
    pub ram_gb: f32,
    pub gpu_name: String,
    pub gpu_discrete: bool,
    /// Software renderer only (no GPU driver, VM, remote desktop): GPU AI would be slower than CPU.
    pub gpu_software: bool,
}

impl Hardware {
    pub fn detect(gpu: Option<&wgpu::AdapterInfo>) -> Self {
        let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        Self {
            cpu_cores,
            ram_gb: total_ram_gb(),
            gpu_name: gpu.map(|g| g.name.clone()).unwrap_or_else(|| "Unknown".into()),
            gpu_discrete: gpu.map(|g| g.device_type == wgpu::DeviceType::DiscreteGpu).unwrap_or(false),
            gpu_software: gpu.map(|g| g.device_type == wgpu::DeviceType::Cpu).unwrap_or(true),
        }
    }

    /// Tier this machine can comfortably run (ignoring which models are installed).
    pub fn recommended_tier(&self) -> QualityTier {
        if self.gpu_discrete && self.ram_gb >= 7.5 {
            QualityTier::Quality
        } else if self.gpu_software {
            // Even the retouch shader runs on the CPU here: keep the AI side light.
            QualityTier::Lite
        } else if self.cpu_cores >= 6 && self.ram_gb >= 7.5 {
            QualityTier::Balanced
        } else {
            QualityTier::Lite
        }
    }
}

fn total_ram_gb() -> f32 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
        st.ullTotalPhys as f32 / (1024.0 * 1024.0 * 1024.0)
    } else {
        8.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectorKind {
    UltraFace,
    Scrfd,
}

/// What the AI pipeline actually runs, after applying hardware + installed models.
#[derive(Debug, Clone, PartialEq)]
pub struct AiConfig {
    pub tier: QualityTier,
    pub use_gpu: bool,
    pub threads: usize,
    pub detector: DetectorKind,
    pub parser: bool,
    pub parse_interval: u32,
    pub restore: bool,
    pub max_faces: usize,
    /// Human-readable notes (e.g. "SCRFD not installed, using UltraFace").
    pub notes: Vec<String>,
}

impl AiConfig {
    pub fn resolve(s: &Settings, hw: &Hardware) -> Self {
        let tier = match s.tier {
            QualityTier::Auto => hw.recommended_tier(),
            t => t,
        };
        let use_gpu = match s.device {
            Device::Cpu => false,
            Device::Gpu => true,
            // DirectML also helps integrated GPUs, but on very weak machines CPU is steadier.
            Device::Auto => !hw.gpu_software && (hw.gpu_discrete || tier != QualityTier::Lite),
        };
        let threads = if s.cpu_threads == 0 {
            (hw.cpu_cores / 2).clamp(1, 4)
        } else {
            s.cpu_threads
        };
        let mut notes = Vec::new();
        let want_scrfd = tier != QualityTier::Lite;
        let want_parser = tier != QualityTier::Lite;
        let want_restore = tier == QualityTier::Quality;
        let scrfd = want_scrfd && models::is_installed(ModelId::Scrfd);
        let parser = want_parser && models::is_installed(ModelId::FaceParser);
        let restore = want_restore && models::is_installed(ModelId::FaceRestore);
        if want_scrfd && !scrfd {
            notes.push("SCRFD detector not downloaded: using UltraFace".into());
        }
        if want_parser && !parser {
            notes.push("Face parsing model not downloaded: using landmark masks".into());
        }
        if want_restore && !restore {
            notes.push("Face restore model not downloaded: AI face restore unavailable".into());
        }
        let parse_interval = if s.parse_interval > 0 {
            s.parse_interval
        } else if tier == QualityTier::Quality {
            1
        } else if use_gpu {
            2
        } else {
            4
        };
        Self {
            tier,
            use_gpu,
            threads,
            detector: if scrfd { DetectorKind::Scrfd } else { DetectorKind::UltraFace },
            parser,
            parse_interval,
            restore,
            max_faces: s.max_faces.clamp(1, crate::face_detect::MAX_FACES),
            notes,
        }
    }

    /// Lite config for tests and as a safe fallback.
    #[allow(dead_code)]
    pub fn lite() -> Self {
        Self {
            tier: QualityTier::Lite,
            use_gpu: false,
            threads: 2,
            detector: DetectorKind::UltraFace,
            parser: false,
            parse_interval: 4,
            restore: false,
            max_faces: crate::face_detect::MAX_FACES,
            notes: Vec::new(),
        }
    }
}
