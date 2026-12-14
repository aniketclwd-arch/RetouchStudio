# Retouch Studio

An offline face-retouch editor for video on Windows, written in Rust. Open a clip, beautify
and reshape every face in it, preview the result live, and export an MP4 with the original
audio. Everything runs on your own computer: no account, no upload, no internet needed after
installation.

## Features

- **Beautify:** skin smoothing, even skin tone, brighten, whiten, dark-circle and smile-line
  removal, brighter eyes, whiter teeth, sharpen
- **Reshape:** slim face, small face, V-shape jaw, chin length, eye size, slimmer nose, lip size
- **Enhance:** one-click auto enhance, exposure, contrast, vibrance, warmth, clarity, denoise
- **AI face restore** (GPEN) for soft or low-quality faces
- **Several faces at once**, tracked from frame to frame
- **One-click presets:** Natural Beauty, Studio Glow, Portrait Clean, Video Enhance
- **Rotate** sideways or upside-down phone videos; the rotation also applies to the export
- **Split compare** (before/after), hold-to-see-original, face mesh overlay, full-screen preview
- **Export** to H.264 MP4 at full resolution with the original audio
- **Quality tiers** (Lite, Balanced, Quality) picked automatically for the computer it runs on

The retouch itself runs as a GPU compute shader (wgpu: Direct3D 12 or Vulkan, with a software
fallback). The AI models run through ONNX Runtime with DirectML on the GPU, or on the CPU.
Decoding, tracking and retouching for the preview run on a background thread, so the window
stays responsive on slow machines too.

## Install

Download `RetouchStudio-Setup-<version>.exe` from the
[Releases](https://github.com/aniketclwd-arch/RetouchStudio/releases) page when one is
published, or build it yourself (see [BUILDING.md](BUILDING.md)), and run it. It installs for
the current user (no admin rights needed) and adds Start Menu and Desktop
shortcuts. Windows 10 or 11, 64-bit.

The installer is not code-signed yet, so Windows SmartScreen may show "Windows protected your
PC". Choose **More info → Run anyway**.

## Usage

1. Click **Open Video** or drop a video onto the window (MP4, MOV, MKV, AVI, WebM).
2. Adjust the sliders in **Beautify**, **Reshape** and **Enhance**, or pick a **Preset**.
3. Click **Export MP4**.

| Key | Action |
| --- | --- |
| Space | Play / pause |
| Left / Right | Previous / next frame |
| Hold B | Show the original |
| C | Split compare |
| M | Face mesh overlay |
| R / Shift+R | Rotate 90° right / left |
| F, Esc | Enter / leave full screen |

**Settings** shows what the computer can run, lets you choose the AI quality tier and device
(GPU or CPU), and downloads optional models.

## Build from source

Requires the Rust toolchain (stable, MSVC) on Windows.

```
cargo build --release
target\release\capcut_retouch.exe [video.mp4]
```

The development build uses `ffmpeg` from your PATH (or a WinGet install) and the ONNX Runtime
that ships with Windows 11. To build the self-contained single-file app and the installer, see
[BUILDING.md](BUILDING.md).

Tests:

```
set RETOUCH_BUNDLE_DIR=%CD%\bundle
cargo test --release
```

## Project layout

| Path | What it does |
| --- | --- |
| `src/app.rs` | UI (egui), settings window, export |
| `src/preview.rs` | Background preview pipeline (decode, track, restore, retouch) |
| `src/face_detect.rs` | Face detection, 106-point landmarks, tracking, skin masks |
| `src/gpu_retouch.rs`, `src/retouch.wgsl` | GPU retouch shader and its host code |
| `src/restore.rs` | GPEN AI face restore |
| `src/video.rs` | ffmpeg probing, decoding, rotation and encoding |
| `src/models.rs`, `src/settings.rs` | Model catalogue and downloads, quality tiers, hardware detection |
| `src/bundle.rs`, `src/bin/pack.rs` | Single-file build: payload packer and unpacker |
| `installer/` | Inno Setup script |

## Third-party models and tools

The MIT license below covers this repository's source code only. The models and tools have
their own licenses:

| Component | Where | License |
| --- | --- | --- |
| UltraFace RFB-320 face detector | `assets/models/face_detect_rfb320.onnx` | MIT |
| InsightFace 2d106det landmarks | `assets/models/2d106det.onnx` | InsightFace: **non-commercial research use only** |
| SCRFD 2.5G face detector | downloaded | InsightFace: **non-commercial research use only** |
| BiSeNet face parsing (ResNet18) | downloaded | MIT |
| GPEN-BFR 256 face restore | downloaded | GPEN: research use |
| FFmpeg | bundled in release builds | GPL (gyan.dev essentials build) |
| ONNX Runtime, DirectML | bundled in release builds | MIT |

Because some of the models are licensed for non-commercial research only, **do not use the app
or its builds commercially** unless you replace those models or obtain the rights to use them.

## License

[MIT](LICENSE) © 2026 Aniket
