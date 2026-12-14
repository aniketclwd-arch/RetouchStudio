//! Self-contained distribution: the packer (`src/bin/pack.rs`) appends a zstd-compressed
//! payload (ffmpeg, ONNX Runtime + DirectML, VC++ runtime DLLs and all AI models) to the end
//! of the executable. On start-up it is unpacked once into
//! `%LOCALAPPDATA%\RetouchStudio\runtime\<build id>` and every lookup prefers that folder.
//!
//! Layout appended after the normal PE image:
//!   [zstd frame]* [index JSON] [index_offset: u64 LE] [index_len: u64 LE] [MAGIC: 8 bytes]

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const MAGIC: &[u8; 8] = b"RSBNDL01";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    /// Relative path inside the bundle, e.g. `runtime/ffmpeg.exe` or `models/scrfd_2.5g.onnx`.
    pub name: String,
    /// Absolute offset of the compressed data inside the executable.
    pub offset: u64,
    pub compressed_len: u64,
    pub size: u64,
}

static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static ERROR: OnceLock<String> = OnceLock::new();

/// Unpack the payload (if this executable carries one). Call once, early in `main`.
pub fn init() {
    DIR.get_or_init(|| match unpack() {
        Ok(Some(dir)) => Some(dir),
        Ok(None) => from_env(),
        Err(e) => {
            eprintln!("bundle: {e:#}");
            let _ = ERROR.set(format!("{e:#}"));
            None
        }
    });
}

/// Folder with the unpacked bundle, if any.
pub fn dir() -> Option<&'static Path> {
    DIR.get_or_init(from_env).as_deref()
}

/// Development / tests: `RETOUCH_BUNDLE_DIR` points at an unpacked bundle (e.g. `bundle/`).
fn from_env() -> Option<PathBuf> {
    std::env::var_os("RETOUCH_BUNDLE_DIR").map(PathBuf::from).filter(|p| p.exists())
}

/// A file from the bundle (e.g. `runtime/ffmpeg.exe`), if present.
pub fn file(rel: &str) -> Option<PathBuf> {
    let p = dir()?.join(rel);
    p.exists().then_some(p)
}

pub fn error() -> Option<&'static str> {
    ERROR.get().map(|s| s.as_str())
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn read_index(f: &mut File) -> anyhow::Result<Option<(Vec<Entry>, Vec<u8>)>> {
    let len = f.metadata()?.len();
    if len < 24 {
        return Ok(None);
    }
    f.seek(SeekFrom::End(-24))?;
    let mut footer = [0u8; 24];
    f.read_exact(&mut footer)?;
    if &footer[16..24] != MAGIC {
        return Ok(None);
    }
    let off = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let ilen = u64::from_le_bytes(footer[8..16].try_into().unwrap());
    anyhow::ensure!(off + ilen + 24 <= len, "corrupt bundle footer");
    f.seek(SeekFrom::Start(off))?;
    let mut raw = vec![0u8; ilen as usize];
    f.read_exact(&mut raw)?;
    let entries: Vec<Entry> = serde_json::from_slice(&raw)?;
    Ok(Some((entries, raw)))
}

fn unpack() -> anyhow::Result<Option<PathBuf>> {
    let exe = std::env::current_exe()?;
    let mut f = File::open(&exe)?;
    let Some((entries, raw_index)) = read_index(&mut f)? else {
        return Ok(None);
    };
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("RetouchStudio")
        .join("runtime");
    let id = format!("{:016x}", fnv1a(&raw_index));
    let dir = base.join(&id);
    for e in &entries {
        let out = dir.join(&e.name);
        if std::fs::metadata(&out).map(|m| m.len() == e.size).unwrap_or(false) {
            continue; // already unpacked by an earlier run
        }
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let part = out.with_extension("part");
        {
            f.seek(SeekFrom::Start(e.offset))?;
            let limited = (&mut f).take(e.compressed_len);
            let mut dec = zstd::stream::read::Decoder::new(limited)?;
            let mut w = std::io::BufWriter::new(File::create(&part)?);
            let n = std::io::copy(&mut dec, &mut w)?;
            w.flush()?;
            anyhow::ensure!(n == e.size, "{}: unpacked {n} bytes, expected {}", e.name, e.size);
        }
        std::fs::rename(&part, &out)?;
    }
    // Remove folders left behind by older versions (best effort: they may be in use).
    if let Ok(rd) = std::fs::read_dir(&base) {
        for d in rd.flatten() {
            if d.file_name().to_string_lossy() != id {
                let _ = std::fs::remove_dir_all(d.path());
            }
        }
    }
    Ok(Some(dir))
}

/// Load the bundled VC++ runtime and DirectML DLLs from the bundle by absolute path, so that
/// `onnxruntime.dll` (and its delay-loaded `DirectML.dll`) bind to these copies rather than
/// whatever older versions may (or may not) be installed in System32.
pub fn preload_ort_dependencies() {
    let Some(dir) = dir() else { return };
    for name in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "DirectML.dll"] {
        let p = dir.join("runtime").join(name);
        if p.exists() {
            load_library(&p);
        }
    }
}

#[cfg(windows)]
fn load_library(p: &Path) {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let h = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(wide.as_ptr()) };
    if h.is_null() {
        eprintln!("bundle: could not preload {}", p.display());
    }
}

#[cfg(not(windows))]
fn load_library(_p: &Path) {}
