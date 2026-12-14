//! Timing of the open-a-video path. Run with
//!   set PERF_VIDEOS=a.mp4;b.mp4 && cargo test --release perf_open -- --ignored --nocapture
//! WGPU_ADAPTER_NAME picks the retouch adapter (e.g. "Microsoft Basic Render Driver").

use crate::face_detect::FaceDetectorOnnx;
use crate::gpu_retouch::RetouchGpu;
use crate::restore::FaceRestorer;
use crate::retouch::RetouchParams;
use crate::settings::{AiConfig, DetectorKind, QualityTier};
use crate::video::{decode_frame_at, probe_video};
use std::time::Instant;

fn cfg(tier: QualityTier, use_gpu: bool) -> AiConfig {
    let mut c = AiConfig::lite();
    c.tier = tier;
    c.use_gpu = use_gpu;
    if tier != QualityTier::Lite {
        c.detector = DetectorKind::Scrfd;
        c.parser = true;
        c.parse_interval = 1;
    }
    c.restore = tier == QualityTier::Quality;
    c
}

#[test]
#[ignore]
fn perf_open() {
    let Ok(list) = std::env::var("PERF_VIDEOS") else { return };
    let t = Instant::now();
    let mut gpu = RetouchGpu::new().unwrap();
    println!("gpu init {:?} on {} ({:?})", t.elapsed(), gpu.adapter_info.name, gpu.adapter_info.device_type);
    for (tier, use_gpu) in [(QualityTier::Lite, false), (QualityTier::Quality, false), (QualityTier::Quality, true)] {
        let c = cfg(tier, use_gpu);
        let t = Instant::now();
        let mut det = FaceDetectorOnnx::new(&c).unwrap();
        let mut rest = if c.restore { Some(FaceRestorer::new(use_gpu, c.threads).unwrap()) } else { None };
        println!("\n== {:?} gpu_ai={use_gpu}: models load {:?}", tier, t.elapsed());
        for v in list.split(';') {
            let t = Instant::now();
            let mut info = probe_video(std::path::Path::new(v)).unwrap();
            if let Some(q) = std::env::var("PERF_ROTATE").ok().and_then(|s| s.parse().ok()) {
                info = info.with_rotation(q);
            }
            let tp = t.elapsed();
            let t = Instant::now();
            let mut frame = decode_frame_at(&info, 0.0, (info.width, info.height)).unwrap();
            let td = t.elapsed();
            let mut tdet = Vec::new();
            let mut d = Default::default();
            for _ in 0..3 {
                let t = Instant::now();
                d = det.detect(&frame, info.width, info.height);
                tdet.push(t.elapsed());
            }
            let t = Instant::now();
            if let Some(r) = rest.as_mut() {
                r.apply(&mut frame, info.width, info.height, &d.faces, 1.0).unwrap();
            }
            let tr = t.elapsed();
            let mut tg = Vec::new();
            for _ in 0..2 {
                let t = Instant::now();
                gpu.process_frame(&frame, info.width, info.height, &RetouchParams::preset_natural(), &d.faces).unwrap();
                tg.push(t.elapsed());
            }
            println!(
                "{}x{} faces={}  probe {:?}  decode {:?}  detect {:?}  restore {:?}  retouch {:?}",
                info.width, info.height, d.faces.len(), tp, td, tdet, tr, tg
            );
        }
    }
}
