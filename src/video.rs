use anyhow::{Context, Result};
use serde::Deserialize;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub total_frames: u64,
    pub has_audio: bool,
}

fn find_binary(name: &str) -> PathBuf {
    // 1. Check PATH via `where.exe`
    if let Ok(out) = Command::new("where.exe").arg(name).output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = s.lines().next() {
                let p = PathBuf::from(first.trim());
                if p.exists() {
                    return p;
                }
            }
        }
    }

    // 2. Known WinGet Gyan.FFmpeg location
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let winget_pkgs = PathBuf::from(local_app_data).join("Microsoft\\WinGet\\Packages");
        if let Ok(entries) = std::fs::read_dir(&winget_pkgs) {
            for entry in entries.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if fname.starts_with("Gyan.FFmpeg") {
                    if let Ok(sub) = std::fs::read_dir(entry.path()) {
                        for s in sub.flatten() {
                            let candidate = s.path().join("bin").join(format!("{name}.exe"));
                            if candidate.exists() {
                                return candidate;
                            }
                        }
                    }
                }
            }
        }
    }

    PathBuf::from(name)
}

#[derive(Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
    format: FfprobeFormat,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

fn parse_fps(s: &str) -> f64 {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.parse().unwrap_or(30.0);
        let d: f64 = den.parse().unwrap_or(1.0);
        if d > 0.0 {
            return n / d;
        }
    }
    s.parse().unwrap_or(30.0)
}

pub fn probe_video(path: &Path) -> Result<VideoInfo> {
    let ffprobe = find_binary("ffprobe");
    let output = Command::new(&ffprobe)
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .with_context(|| format!("Failed to run ffprobe at {:?}", ffprobe))?;

    if !output.status.success() {
        anyhow::bail!("ffprobe failed for {:?}", path);
    }

    let parsed: FfprobeOutput = serde_json::from_slice(&output.stdout)?;
    let vstream = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .context("No video stream found")?;
    let has_audio = parsed
        .streams
        .iter()
        .any(|s| s.codec_type.as_deref() == Some("audio"));

    let width = vstream.width.context("Missing video width")?;
    let height = vstream.height.context("Missing video height")?;
    let fps = vstream
        .r_frame_rate
        .as_deref()
        .map(parse_fps)
        .unwrap_or(30.0)
        .clamp(1.0, 240.0);
    let duration = parsed
        .format
        .duration
        .as_deref()
        .and_then(|d| d.parse::<f64>().ok())
        .unwrap_or(0.0);
    let total_frames = vstream
        .nb_frames
        .as_deref()
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or_else(|| (duration * fps).round() as u64);

    Ok(VideoInfo {
        path: path.to_path_buf(),
        width,
        height,
        fps,
        duration,
        total_frames: total_frames.max(1),
        has_audio,
    })
}

/// Decodes a single RGBA frame at `timestamp_sec` (for scrubbing / instant preview).
pub fn decode_frame_at(info: &VideoInfo, timestamp_sec: f64) -> Result<Vec<u8>> {
    let ffmpeg = find_binary("ffmpeg");
    let ts = format!("{:.3}", timestamp_sec.max(0.0));
    let mut child = Command::new(&ffmpeg)
        .args(["-ss", &ts, "-i"])
        .arg(&info.path)
        .args([
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-v",
            "error",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg for single frame")?;

    let frame_bytes = (info.width * info.height * 4) as usize;
    let mut buf = vec![0u8; frame_bytes];
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_exact(&mut buf)?;
    }
    let _ = child.wait();
    Ok(buf)
}

/// Sequential RGBA frame stream from FFmpeg for smooth playback or full export.
pub struct FrameStream {
    child: Child,
    frame_bytes: usize,
}

impl FrameStream {
    pub fn open(info: &VideoInfo, start_sec: f64) -> Result<Self> {
        let ffmpeg = find_binary("ffmpeg");
        let ts = format!("{:.3}", start_sec.max(0.0));
        let child = Command::new(&ffmpeg)
            .args(["-ss", &ts, "-i"])
            .arg(&info.path)
            .args([
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-v",
                "error",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Failed to spawn ffmpeg frame stream")?;

        Ok(Self {
            child,
            frame_bytes: (info.width * info.height * 4) as usize,
        })
    }

    pub fn next_frame(&mut self, out_buf: &mut [u8]) -> Result<bool> {
        if out_buf.len() != self.frame_bytes {
            anyhow::bail!("Buffer size mismatch");
        }
        let Some(stdout) = self.child.stdout.as_mut() else {
            return Ok(false);
        };
        let mut read_total = 0;
        while read_total < self.frame_bytes {
            match stdout.read(&mut out_buf[read_total..]) {
                Ok(0) => return Ok(false),
                Ok(n) => read_total += n,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(true)
    }
}

impl Drop for FrameStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Pipes processed RGBA frames into FFmpeg to produce an H.264 MP4 with original audio.
pub struct VideoEncoder {
    child: Child,
}

impl VideoEncoder {
    pub fn open(info: &VideoInfo, output_path: &Path) -> Result<Self> {
        let ffmpeg = find_binary("ffmpeg");
        let size = format!("{}x{}", info.width, info.height);
        let fps = format!("{:.3}", info.fps);

        let mut cmd = Command::new(&ffmpeg);
        cmd.args([
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size,
            "-r",
            &fps,
            "-i",
            "pipe:0",
        ]);

        if info.has_audio {
            cmd.arg("-i").arg(&info.path);
            cmd.args(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]);
        } else {
            cmd.args(["-map", "0:v:0"]);
        }

        cmd.args([
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-v",
            "error",
        ])
        .arg(output_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        let child = cmd.spawn().context("Failed to spawn ffmpeg encoder")?;
        Ok(Self { child })
    }

    pub fn write_frame(&mut self, rgba: &[u8]) -> Result<()> {
        if let Some(stdin) = self.child.stdin.as_mut() {
            stdin.write_all(rgba)?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.child.stdin.take());
        let out = self.child.wait_with_output()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!("FFmpeg export failed: {}", err);
        }
        Ok(())
    }
}
