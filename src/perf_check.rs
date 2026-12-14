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

/// Per-frame playback cost (decode / track / retouch) over 90 frames of PERF_VIDEOS[0].
#[test]
#[ignore]
fn perf_playback() {
    let Ok(list) = std::env::var("PERF_VIDEOS") else { return };
    let v = list.split(';').next().unwrap();
    let mut info = probe_video(std::path::Path::new(v)).unwrap();
    if let Some(q) = std::env::var("PERF_ROTATE").ok().and_then(|s| s.parse().ok()) {
        info = info.with_rotation(q);
    }
    let size = info.fit(1920);
    let mut gpu = RetouchGpu::new().unwrap();
    for (tier, use_gpu) in [(QualityTier::Lite, false), (QualityTier::Balanced, false), (QualityTier::Balanced, true)] {
        let mut c = cfg(tier, use_gpu);
        if tier == QualityTier::Balanced {
            c.parse_interval = if use_gpu { 2 } else { 4 };
        }
        let mut det = FaceDetectorOnnx::new(&c).unwrap();
        det.live = true;
        let mut stream = crate::video::FrameStream::open(&info, 0.0, size).unwrap();
        let mut buf = vec![0u8; (size.0 * size.1 * 4) as usize];
        let (mut td, mut tt, mut tr) = (0.0, 0.0, 0.0);
        let n = 90;
        for _ in 0..n {
            let t = Instant::now();
            assert!(stream.next_frame(&mut buf).unwrap());
            td += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let d = det.detect(&buf, size.0, size.1);
            tt += t.elapsed().as_secs_f64();
            let t = Instant::now();
            gpu.process_frame(&buf, size.0, size.1, &RetouchParams::preset_natural(), &d.faces).unwrap();
            tr += t.elapsed().as_secs_f64();
        }
        let ms = |x: f64| x * 1000.0 / n as f64;
        println!(
            "{:?} gpu_ai={use_gpu} {}x{}: decode {:.1} ms  track {:.1} ms  retouch {:.1} ms  => {:.1} fps (video {:.0} fps)",
            tier, size.0, size.1, ms(td), ms(tt), ms(tr), 1000.0 / (ms(td) + ms(tt) + ms(tr)), info.fps
        );
    }
}

/// JPEG round trip of a real 720p frame (render cache storage cost).
#[test]
#[ignore]
fn perf_jpeg() {
    let Ok(list) = std::env::var("PERF_VIDEOS") else { return };
    let info = probe_video(std::path::Path::new(list.split(';').next().unwrap())).unwrap();
    let size = info.fit(1920);
    let frame = decode_frame_at(&info, 1.0, size).unwrap();
    for q in [80u8, 90] {
        let t = Instant::now();
        let jpg = crate::preview::encode_jpeg(&frame, size.0, size.1, q);
        let te = t.elapsed();
        let t = Instant::now();
        let back = crate::preview::decode_jpeg(&jpg).unwrap();
        let td = t.elapsed();
        assert_eq!(back.len(), frame.len());
        println!("q{q} {}x{}: {} KB  encode {:?}  decode {:?}", size.0, size.1, jpg.len() / 1024, te, td);
    }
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
