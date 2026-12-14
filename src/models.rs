//! AI model registry, lookup and in-app downloader.
//!
//! Small models ship in `assets/models`. Larger optional models are downloaded on demand
//! into `%LOCALAPPDATA%\RetouchStudio\models` from the Settings page.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelId {
    UltraFace,
    Landmarks106,
    Scrfd,
    FaceParser,
    FaceRestore,
}

pub struct ModelInfo {
    pub id: ModelId,
    pub name: &'static str,
    pub purpose: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    /// Exact size in bytes, used to verify downloads. 0 = bundled with the app.
    pub size: u64,
    pub license: &'static str,
}

pub const MODELS: [ModelInfo; 5] = [
    ModelInfo {
        id: ModelId::UltraFace,
        name: "UltraFace RFB-320",
        purpose: "Fast face detection (Lite)",
        file: "face_detect_rfb320.onnx",
        url: "",
        size: 0,
        license: "MIT",
    },
    ModelInfo {
        id: ModelId::Landmarks106,
        name: "InsightFace 2d106det",
        purpose: "106 face landmarks (all tiers)",
        file: "2d106det.onnx",
        url: "",
        size: 0,
        license: "Non-commercial research (InsightFace)",
    },
    ModelInfo {
        id: ModelId::Scrfd,
        name: "SCRFD 2.5G",
        purpose: "Accurate face detection, side faces & small faces",
        file: "scrfd_2.5g.onnx",
        url: "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/scrfd_2.5g.onnx",
        size: 3_295_067,
        license: "Non-commercial research (InsightFace)",
    },
    ModelInfo {
        id: ModelId::FaceParser,
        name: "BiSeNet face parsing (ResNet18)",
        purpose: "Pixel-accurate skin, hair, eye, lip and mouth masks",
        file: "resnet18.onnx",
        url: "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
        size: 53_205_364,
        license: "MIT",
    },
    ModelInfo {
        id: ModelId::FaceRestore,
        name: "GPEN-BFR 256",
        purpose: "AI face restore: recovers detail on blurry / compressed faces",
        file: "gpen_bfr_256.onnx",
        url: "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_256.onnx",
        size: 75_792_988,
        license: "Research use (GPEN)",
    },
];

pub fn info(id: ModelId) -> &'static ModelInfo {
    MODELS.iter().find(|m| m.id == id).expect("model registered")
}

/// Where downloaded models live.
pub fn models_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    base.join("RetouchStudio").join("models")
}

/// Full path of an installed model, or `None` if it is missing / incomplete.
pub fn find(id: ModelId) -> Option<PathBuf> {
    let m = info(id);
    let mut candidates = vec![
        PathBuf::from("assets/models").join(m.file),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/models").join(m.file),
        models_dir().join(m.file),
    ];
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        candidates.insert(1, dir.join("assets/models").join(m.file));
    }
    candidates.into_iter().find(|p| match std::fs::metadata(p) {
        Ok(md) => m.size == 0 || md.len() == m.size,
        Err(_) => false,
    })
}

pub fn is_installed(id: ModelId) -> bool {
    find(id).is_some()
}

#[derive(Debug, Clone, Default)]
pub struct DownloadState {
    pub active: Option<ModelId>,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
    /// Bumped whenever a download finishes successfully (lets the UI re-check models).
    pub finished_count: u32,
}

pub type SharedDownload = Arc<Mutex<DownloadState>>;

/// Download a model in the background. Progress is reported through `state`.
pub fn start_download(id: ModelId, state: SharedDownload) {
    {
        let mut st = state.lock().unwrap();
        if st.active.is_some() {
            return;
        }
        st.active = Some(id);
        st.done_bytes = 0;
        st.total_bytes = info(id).size;
        st.error = None;
    }
    std::thread::spawn(move || {
        let result = download_blocking(id, &state);
        let mut st = state.lock().unwrap();
        st.active = None;
        match result {
            Ok(()) => st.finished_count += 1,
            Err(e) => st.error = Some(format!("{}: {e}", info(id).name)),
        }
    });
}

/// Download several models one after another in a single background thread.
pub fn start_download_many(ids: Vec<ModelId>, state: SharedDownload) {
    if ids.is_empty() || state.lock().unwrap().active.is_some() {
        return;
    }
    state.lock().unwrap().active = Some(ids[0]);
    std::thread::spawn(move || {
        for id in ids {
            {
                let mut st = state.lock().unwrap();
                st.active = Some(id);
                st.done_bytes = 0;
                st.total_bytes = info(id).size;
                st.error = None;
            }
            let result = download_blocking(id, &state);
            let mut st = state.lock().unwrap();
            match result {
                Ok(()) => st.finished_count += 1,
                Err(e) => {
                    st.error = Some(format!("{}: {e}", info(id).name));
                    st.active = None;
                    return;
                }
            }
        }
        state.lock().unwrap().active = None;
    });
}

fn download_blocking(id: ModelId, state: &SharedDownload) -> anyhow::Result<()> {
    let m = info(id);
    anyhow::ensure!(!m.url.is_empty(), "this model is bundled and cannot be downloaded");
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;
    let part = dir.join(format!("{}.part", m.file));
    let resp = ureq::get(m.url)
        .set("User-Agent", "retouch-studio")
        .call()
        .map_err(|e| anyhow::anyhow!("download failed: {e}"))?;
    let mut reader = resp.into_reader();
    let mut file = std::fs::File::create(&part)?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        state.lock().unwrap().done_bytes = done;
    }
    file.flush()?;
    drop(file);
    if done != m.size {
        let _ = std::fs::remove_file(&part);
        anyhow::bail!("size mismatch (got {done} bytes, expected {})", m.size);
    }
    std::fs::rename(&part, dir.join(m.file))?;
    Ok(())
}
