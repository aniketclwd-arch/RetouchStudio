# Building Retouch Studio

## Development build
    cargo build --release
    target\release\capcut_retouch.exe [video.mp4]

Uses ffmpeg from PATH / WinGet and the ONNX Runtime that ships with Windows 11.

## Single-file build (runs on any Windows 10/11 x64 PC)
    powershell -ExecutionPolicy Bypass -File scripts\fetch_bundle.ps1
    cargo build --release
    cargo run --release --bin pack

Output: `dist\RetouchStudio.exe` (~190 MB). It carries, zstd-compressed:

- ffmpeg (gyan.dev essentials, GPL; see FFMPEG-LICENSE.txt)
- ONNX Runtime 1.24 (DirectML build) + DirectML 1.15 + VC++ runtime DLLs
- all five AI models (UltraFace, InsightFace 2d106det, SCRFD, BiSeNet, GPEN)

On first start these are unpacked to `%LOCALAPPDATA%\RetouchStudio\runtime\<build id>`
(about a second); older versions are removed. Nothing is downloaded.

The app itself links the C runtime statically (`.cargo/config.toml`) and renders with
Direct3D 12 / Vulkan (WARP software fallback), with OpenGL as a last resort.

## Installer
Needs Inno Setup 6 (`winget install JRSoftware.InnoSetup`). After the single-file build:

    "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" installer\RetouchStudio.iss

Output: `dist\RetouchStudio-Setup-<version>.exe`. It installs per-user by default (no admin
prompt; "all users" can be picked in the first dialog), adds Start Menu and optional Desktop
shortcuts and an Apps & features entry. Uninstall removes the unpacked runtime and asks
whether to also remove settings and downloaded models. Silent install: `/VERYSILENT /CURRENTUSER`.
Keep `AppVersion` in the .iss in step with Cargo.toml.

## Tests
    set RETOUCH_BUNDLE_DIR=%CD%\bundle      # use the bundled runtime + models
    cargo test --release
    cargo test --release downloads_all_models -- --ignored --nocapture   # network
