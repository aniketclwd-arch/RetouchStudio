use anyhow::{Context, Result};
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
    // 0. Shipped inside the single-file build.
    if let Some(p) = crate::bundle::file(&format!("runtime/{name}.exe")) {
        return p;
    }
    // 0b. Next to the executable (portable folder build).
    if let Some(p) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(format!("{name}.exe"))))
        .filter(|p| p.exists())
    {
        return p;
    }

    // 1. Check PATH via `where.exe`
    if let Ok(out) = hidden(Command::new("where.exe")).arg(name).output() {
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

/// The app is a GUI program: never flash a console window for helper processes.
fn hidden(mut cmd: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// `ffmpeg` command with no console window.
fn ffmpeg_command() -> Command {
    hidden(Command::new(find_binary("ffmpeg")))
}

/// Parse the stream summary that `ffmpeg -i <file>` prints (only ffmpeg is shipped, not ffprobe).
pub(crate) fn parse_ffmpeg_info(text: &str) -> Result<(u32, u32, f64, f64, bool)> {
    let mut duration = 0.0;
    let mut video: Option<(u32, u32, f64)> = None;
    let mut has_audio = false;
    let mut rotation = 0.0f64;
    let mut in_video = false;
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("Duration:") {
            let t = rest.trim().split(',').next().unwrap_or("").trim();
            let parts: Vec<f64> = t.split(':').filter_map(|x| x.parse().ok()).collect();
            if parts.len() == 3 {
                duration = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2];
            }
        } else if l.starts_with("Stream #") {
            in_video = false;
            if l.contains(": Audio:") {
                has_audio = true;
            } else if l.contains(": Video:") && video.is_none() && !l.contains("attached pic") {
                in_video = true;
                let body = &l[l.find(": Video:").unwrap() + 8..];
                // Split at commas that are not inside parentheses.
                let mut fields = Vec::new();
                let (mut depth, mut cur) = (0i32, String::new());
                for c in body.chars() {
                    match c {
                        '(' => depth += 1,
                        ')' => depth -= 1,
                        ',' if depth == 0 => {
                            fields.push(std::mem::take(&mut cur));
                            continue;
                        }
                        _ => {}
                    }
                    cur.push(c);
                }
                fields.push(cur);
                let mut wh = None;
                let (mut fps, mut tbr) = (None, None);
                for f in &fields {
                    let f = f.trim();
                    let first = f.split_whitespace().next().unwrap_or("");
                    if wh.is_none() {
                        if let Some((a, b)) = first.split_once('x') {
                            if let (Ok(w), Ok(h)) = (a.parse::<u32>(), b.parse::<u32>()) {
                                if w >= 2 && h >= 2 {
                                    wh = Some((w, h));
                                }
                            }
                        }
                    }
                    if let Some(v) = f.strip_suffix(" fps") {
                        fps = parse_rate(v);
                    } else if let Some(v) = f.strip_suffix(" tbr") {
                        tbr = parse_rate(v);
                    }
                }
                let (w, h) = wh.context("Could not read the video size")?;
                video = Some((w, h, tbr.or(fps).unwrap_or(30.0)));
            }
        } else if in_video && l.contains("rotation of") {
            // "displaymatrix: rotation of -90.00 degrees"
            if let Some(v) = l.split("rotation of").nth(1).and_then(|r| r.split_whitespace().next()) {
                rotation = v.parse().unwrap_or(0.0);
            }
        } else if in_video && l.starts_with("rotate") {
            if let Some(v) = l.split(':').nth(1) {
                rotation = v.trim().parse().unwrap_or(0.0);
            }
        }
    }
    let (mut w, mut h, fps) = video.context("No video stream found")?;
    // ffmpeg auto-rotates frames on decode, so report the displayed size.
    let quarter = ((rotation / 90.0).round() as i64).rem_euclid(4);
    if quarter == 1 || quarter == 3 {
        std::mem::swap(&mut w, &mut h);
    }
    Ok((w, h, fps.clamp(1.0, 240.0), duration, has_audio))
}

fn parse_rate(s: &str) -> Option<f64> {
    let s = s.trim();
    let v = if let Some(k) = s.strip_suffix('k') {
        k.parse::<f64>().ok()? * 1000.0
    } else {
        s.parse::<f64>().ok()?
    };
    (v > 0.0).then_some(v)
}

pub fn probe_video(path: &Path) -> Result<VideoInfo> {
    let output = ffmpeg_command()
        .args(["-hide_banner", "-i"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .context("Failed to run ffmpeg (video tools are missing)")?;
    // `ffmpeg -i` without an output exits with an error; the info is on stderr.
    let text = String::from_utf8_lossy(&output.stderr);
    let (width, height, fps, duration, has_audio) = parse_ffmpeg_info(&text)
        .with_context(|| format!("Not a supported video file: {}", path.display()))?;
    let total_frames = (duration * fps).round() as u64;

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
    let ts = format!("{:.3}", timestamp_sec.max(0.0));
    let mut child = ffmpeg_command()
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
            let ts = format!("{:.3}", start_sec.max(0.0));
        let child = ffmpeg_command()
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
            let size = format!("{}x{}", info.width, info.height);
        let fps = format!("{:.3}", info.fps);

        let mut cmd = ffmpeg_command();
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

#[cfg(test)]
mod tests {
    use super::parse_ffmpeg_info;

    #[test]
    fn parses_ffmpeg_stream_info() {
        let txt = "  Duration: 00:01:40.99, start: 0.000000, bitrate: 1365 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 848x478, 1104 kb/s, 30.01 fps, 30 tbr, 90k tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 256 kb/s (default)";
        let (w, h, fps, d, a) = parse_ffmpeg_info(txt).unwrap();
        assert_eq!((w, h), (848, 478));
        assert!((fps - 30.0).abs() < 1e-6 && (d - 100.99).abs() < 1e-6 && a);

        let rotated = "  Duration: 00:00:05.00, start: 0.000000, bitrate: 1 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1920x1080 [SAR 1:1 DAR 16:9], 29.97 fps, 29.97 tbr, 90k tbn (default)
      Side data:
        displaymatrix: rotation of -90.00 degrees";
        let (w, h, fps, _, a) = parse_ffmpeg_info(rotated).unwrap();
        assert_eq!((w, h), (1080, 1920));
        assert!((fps - 29.97).abs() < 1e-6 && !a);
    }
}
