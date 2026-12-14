//! Builds the single-file distribution: `dist/RetouchStudio.exe`.
//!
//!   cargo build --release
//!   cargo run --release --bin pack
//!
//! Appends everything in `bundle/runtime/` (ffmpeg, ONNX Runtime, DirectML, VC++ runtime)
//! and every `.onnx` in `assets/models/` and `bundle/models/` to a copy of the app executable.
//! `scripts/fetch_bundle.ps1` downloads those files.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

#[path = "../bundle.rs"]
#[allow(dead_code)]
mod bundle;

fn main() -> anyhow::Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let app = root.join("target/release/capcut_retouch.exe");
    anyhow::ensure!(app.exists(), "build the app first: cargo build --release");

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let mut add_dir = |dir: &Path, prefix: &str, filter: &dyn Fn(&Path) -> bool| -> anyhow::Result<()> {
        if !dir.exists() {
            return Ok(());
        }
        let mut list: Vec<_> = std::fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
        list.sort();
        for p in list {
            if p.is_file() && filter(&p) {
                let name = format!("{prefix}/{}", p.file_name().unwrap().to_string_lossy());
                if !files.iter().any(|(n, _)| *n == name) {
                    files.push((name, p));
                }
            }
        }
        Ok(())
    };
    add_dir(&root.join("bundle/runtime"), "runtime", &|_| true)?;
    let onnx = |p: &Path| p.extension().map(|e| e == "onnx").unwrap_or(false);
    add_dir(&root.join("assets/models"), "models", &onnx)?;
    add_dir(&root.join("bundle/models"), "models", &onnx)?;
    for needed in [
        "runtime/ffmpeg.exe",
        "runtime/onnxruntime.dll",
        "runtime/DirectML.dll",
        "runtime/vcruntime140.dll",
        "runtime/msvcp140.dll",
        "models/face_detect_rfb320.onnx",
        "models/2d106det.onnx",
        "models/scrfd_2.5g.onnx",
        "models/resnet18.onnx",
        "models/gpen_bfr_256.onnx",
    ] {
        anyhow::ensure!(files.iter().any(|(n, _)| n == needed), "missing {needed}: run scripts/fetch_bundle.ps1");
    }

    let dist = root.join("dist");
    std::fs::create_dir_all(&dist)?;
    let out_path = dist.join("RetouchStudio.exe");
    let mut out = BufWriter::new(File::create(&out_path)?);
    let mut exe = Vec::new();
    File::open(&app)?.read_to_end(&mut exe)?;
    out.write_all(&exe)?;

    let mut entries = Vec::new();
    let mut total_in = 0u64;
    for (name, path) in &files {
        let offset = out.stream_position()?;
        let size = std::fs::metadata(path)?.len();
        let mut enc = zstd::stream::write::Encoder::new(&mut out, 19)?;
        enc.multithread(num_threads())?;
        enc.long_distance_matching(true)?;
        std::io::copy(&mut File::open(path)?, &mut enc)?;
        enc.finish()?;
        let end = out.stream_position()?;
        println!("{name:40} {:>8.1} MB -> {:>7.1} MB", size as f64 / 1e6, (end - offset) as f64 / 1e6);
        total_in += size;
        entries.push(bundle::Entry { name: name.clone(), offset, compressed_len: end - offset, size });
    }
    let index = serde_json::to_vec(&entries)?;
    let index_offset = out.stream_position()?;
    out.write_all(&index)?;
    out.write_all(&index_offset.to_le_bytes())?;
    out.write_all(&(index.len() as u64).to_le_bytes())?;
    out.write_all(bundle::MAGIC)?;
    out.flush()?;
    drop(out);

    let final_size = std::fs::metadata(&out_path)?.len();
    println!(
        "\n{} files, {:.0} MB of payload -> {} ({:.0} MB)",
        entries.len(),
        total_in as f64 / 1e6,
        out_path.display(),
        final_size as f64 / 1e6
    );
    Ok(())
}

fn num_threads() -> u32 {
    std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(4)
}
