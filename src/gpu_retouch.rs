use crate::face_detect::{FaceLandmarks, FaceResult, MASK_SIZE, MAX_FACES};
use crate::retouch::RetouchParams;
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    // 32 scalars (128 bytes) so `faces` starts 16-byte aligned, as WGSL uniforms require.
    width: u32,
    height: u32,
    smooth_skin: f32,
    brighten: f32,
    even_skin: f32,
    dark_circles: f32,
    teeth_whiten: f32,
    eye_brighten: f32,
    smile_lines: f32,
    whiten: f32,
    sharpen: f32,
    slim_face: f32,
    jawline: f32,
    chin: f32,
    eye_size: f32,
    nose_slim: f32,
    lips: f32,
    face_small: f32,
    auto_enhance: f32,
    exposure: f32,
    contrast: f32,
    vibrance: f32,
    warmth: f32,
    clarity: f32,
    denoise: f32,
    auto_black: f32,
    auto_white: f32,
    auto_gamma: f32,
    auto_wb_r: f32,
    auto_wb_b: f32,
    face_count: u32,
    _pad1: f32,
    faces: [FaceLandmarks; MAX_FACES],
}

/// Per-frame "auto enhance" statistics, smoothed over time so the grade never flickers.
#[derive(Clone, Copy)]
struct AutoStats {
    black: f32,
    white: f32,
    gamma: f32,
    wb_r: f32,
    wb_b: f32,
}

impl AutoStats {
    const NEUTRAL: Self = Self { black: 0.0, white: 1.0, gamma: 1.0, wb_r: 1.0, wb_b: 1.0 };

    fn measure(rgba: &[u8], width: u32, height: u32) -> Self {
        let mut hist = [0u32; 256];
        let (mut sr, mut sg, mut sb, mut n_mid) = (0f64, 0f64, 0f64, 0u32);
        let step = 4usize;
        for y in (0..height as usize).step_by(step) {
            for x in (0..width as usize).step_by(step) {
                let i = (y * width as usize + x) * 4;
                let (r, g, b) = (rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32);
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                hist[(l as usize).min(255)] += 1;
                if (40.0..215.0).contains(&l) {
                    sr += r as f64;
                    sg += g as f64;
                    sb += b as f64;
                    n_mid += 1;
                }
            }
        }
        let total: u32 = hist.iter().sum();
        if total == 0 {
            return Self::NEUTRAL;
        }
        let pct = |q: f32| -> f32 {
            let target = (total as f32 * q) as u32;
            let mut acc = 0;
            for (i, &c) in hist.iter().enumerate() {
                acc += c;
                if acc > target {
                    return i as f32 / 255.0;
                }
            }
            1.0
        };
        let black = pct(0.005).min(0.05);
        let white = pct(0.995).max(0.80);
        // Mean luminance after levels -> gamma that moves it toward a pleasant mid-grey.
        let mut mean = 0.0f32;
        for (i, &c) in hist.iter().enumerate() {
            let v = ((i as f32 / 255.0 - black) / (white - black)).clamp(0.001, 1.0);
            mean += v * c as f32;
        }
        mean /= total as f32;
        // Only darken slightly: a bright wall would otherwise make faces muddy.
        let gamma = ((0.46f32).ln() / mean.max(0.05).ln()).clamp(0.72, 1.06);
        // Gray-world white balance on midtones, only half-strength and clamped (keeps mood).
        let (wb_r, wb_b) = if n_mid > 100 {
            let (r, g, b) = (sr / n_mid as f64, sg / n_mid as f64, sb / n_mid as f64);
            let l = (r + g + b) / 3.0;
            let half = |gain: f64| (1.0 + (gain - 1.0) * 0.5).clamp(0.92, 1.08) as f32;
            (half(l / r.max(1.0)), half(l / b.max(1.0)))
        } else {
            (1.0, 1.0)
        };
        Self { black, white, gamma, wb_r, wb_b }
    }

    fn lerp(self, n: Self, a: f32) -> Self {
        let l = |p: f32, q: f32| p + (q - p) * a;
        Self {
            black: l(self.black, n.black),
            white: l(self.white, n.white),
            gamma: l(self.gamma, n.gamma),
            wb_r: l(self.wb_r, n.wb_r),
            wb_b: l(self.wb_b, n.wb_b),
        }
    }
}

const _: () = assert!(std::mem::size_of::<ShaderParams>() == 128 + 144 * MAX_FACES);

pub struct RetouchGpu {
    pub adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    mask_tex: wgpu::Texture,
    mask_size: u32,
    cached_dims: (u32, u32),
    input_tex: Option<wgpu::Texture>,
    output_tex: Option<wgpu::Texture>,
    staging_buf: Option<wgpu::Buffer>,
    padded_bytes_per_row: u32,
    auto: Option<AutoStats>,
}

impl RetouchGpu {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        // Fastest GPU (dedicated over integrated). WGPU_ADAPTER_NAME can force a specific one.
        let from_env = std::env::var("WGPU_ADAPTER_NAME")
            .ok()
            .and_then(|_| wgpu::util::initialize_adapter_from_env(&instance, None));
        let adapter = from_env
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
            })
            .or_else(|| {
                // No hardware adapter (no GPU driver, remote desktop, VM): use the software one.
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                }))
            })
            .context("No compatible GPU adapter found for wgpu")?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("RetouchGpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("retouch.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RetouchBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RetouchPipelineLayout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("RetouchPipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("RetouchSampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RetouchUniforms"),
            size: std::mem::size_of::<ShaderParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mask_size = MASK_SIZE;
        let mask_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("RetouchMask"),
            // atlas: one MASK_SIZE x MASK_SIZE slot per face, side by side
            size: wgpu::Extent3d {
                width: mask_size * MAX_FACES as u32,
                height: mask_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        Ok(Self {
            adapter_info: adapter.get_info(),
            device,
            queue,
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buf,
            mask_tex,
            mask_size,
            cached_dims: (0, 0),
            input_tex: None,
            output_tex: None,
            staging_buf: None,
            padded_bytes_per_row: 0,
            auto: None,
        })
    }

    /// Forget the temporally smoothed auto-enhance grade (call on seek / new video).
    pub fn reset_auto(&mut self) {
        self.auto = None;
    }

    fn ensure_textures(&mut self, width: u32, height: u32) {
        if self.cached_dims == (width, height) {
            return;
        }
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        self.input_tex = Some(self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("RetouchInput"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }));
        self.output_tex = Some(self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("RetouchOutput"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }));

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        self.padded_bytes_per_row = padded;

        self.staging_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RetouchStaging"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.cached_dims = (width, height);
    }

    pub fn process_frame(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        params: &RetouchParams,
        faces: &[FaceResult],
    ) -> Result<Vec<u8>> {
        if params.is_identity() {
            return Ok(rgba.to_vec());
        }

        self.ensure_textures(width, height);

        let input_tex = self.input_tex.as_ref().unwrap();
        let output_tex = self.output_tex.as_ref().unwrap();
        let staging_buf = self.staging_buf.as_ref().unwrap();

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: input_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let faces = &faces[..faces.len().min(MAX_FACES)];
        let mut face_lms = [FaceLandmarks::default(); MAX_FACES];
        for (slot, f) in faces.iter().enumerate() {
            face_lms[slot] = f.landmarks;
            if f.mask_rgba.len() != (self.mask_size * self.mask_size * 4) as usize {
                face_lms[slot].confidence = 0.0;
                continue;
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.mask_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: slot as u32 * self.mask_size, y: 0, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &f.mask_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.mask_size * 4),
                    rows_per_image: Some(self.mask_size),
                },
                wgpu::Extent3d {
                    width: self.mask_size,
                    height: self.mask_size,
                    depth_or_array_layers: 1,
                },
            );
        }

        let auto = if params.auto_enhance > 0.5 {
            let now = AutoStats::measure(rgba, width, height);
            let a = match self.auto {
                Some(prev) => prev.lerp(now, 0.12),
                None => now,
            };
            self.auto = Some(a);
            a
        } else {
            AutoStats::NEUTRAL
        };

        let uniforms = ShaderParams {
            width,
            height,
            smooth_skin: params.smooth / 100.0,
            brighten: params.brighten / 100.0,
            even_skin: params.even_skin / 100.0,
            dark_circles: params.dark_circles / 100.0,
            teeth_whiten: params.teeth_whiten / 100.0,
            eye_brighten: params.eye_brighten / 100.0,
            smile_lines: params.smile_lines / 100.0,
            whiten: params.whiten / 100.0,
            sharpen: params.sharpen / 100.0,
            slim_face: params.slim_face / 100.0,
            jawline: params.jawline / 100.0,
            chin: params.chin / 100.0,
            eye_size: params.eye_size / 100.0,
            nose_slim: params.nose_slim / 100.0,
            lips: params.lips / 100.0,
            face_small: params.face_small / 100.0,
            auto_enhance: params.auto_enhance / 100.0,
            exposure: params.exposure / 100.0,
            contrast: params.contrast / 100.0,
            vibrance: params.vibrance / 100.0,
            warmth: params.warmth / 100.0,
            clarity: params.clarity / 100.0,
            denoise: params.denoise / 100.0,
            auto_black: auto.black,
            auto_white: auto.white,
            auto_gamma: auto.gamma,
            auto_wb_r: auto.wb_r,
            auto_wb_b: auto.wb_b,
            face_count: faces.len() as u32,
            _pad1: 0.0,
            faces: face_lms,
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let in_view = input_tex.create_view(&Default::default());
        let out_view = output_tex.create_view(&Default::default());
        let mask_view = self.mask_tex.create_view(&Default::default());

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchBG"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("GPU readback channel closed")??;

        let mapped = slice.get_mapped_range();
        let row_bytes = (width * 4) as usize;
        let padded = self.padded_bytes_per_row as usize;
        let mut out = vec![0u8; row_bytes * height as usize];
        for y in 0..height as usize {
            let src_start = y * padded;
            let dst_start = y * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&mapped[src_start..src_start + row_bytes]);
        }
        drop(mapped);
        staging_buf.unmap();

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_detect::{DetectionResult, FaceDetectorOnnx};

    #[test]
    fn gpu_retouch_and_onnx_models_load() {
        let mut detector = FaceDetectorOnnx::new(&crate::settings::AiConfig::lite()).expect("ONNX models should load");
        let mut gpu = RetouchGpu::new().expect("GPU init should succeed");
        let w = 64u32;
        let h = 64u32;
        let rgba = vec![180u8; (w * h * 4) as usize];
        let det: DetectionResult = detector.detect(&rgba, w, h);
        let params = RetouchParams::preset_natural();
        let out = gpu
            .process_frame(&rgba, w, h, &params, &det.faces)
            .expect("GPU shader execution should succeed");
        assert_eq!(out.len(), rgba.len());
    }

    #[test]
    fn test_on_real_user_clip_frames() {
        // Folder with a real frame named test_clip1.png (skipped when unset).
        let Ok(dir) = std::env::var("RETOUCH_TEST_DIR") else { return };
        let scratch = std::path::Path::new(&dir);
        let clip1 = scratch.join("test_clip1.png");
        if !clip1.exists() {
            return;
        }
        let img = image::open(&clip1).expect("open clip1").to_rgba8();
        let (w, h) = img.dimensions();
        let mut detector = FaceDetectorOnnx::new(&crate::settings::AiConfig::lite()).expect("ONNX load");
        let det = detector.detect(img.as_raw(), w, h);
        println!(
            "CLIP1 {}x{} -> faces={}, conf={:.3}",
            w, h, det.faces.len(), det.best_confidence()
        );


        let mut gpu = RetouchGpu::new().expect("GPU");
        let mut params = RetouchParams::default();
        params.smooth = 80.0;
        params.even_skin = 70.0;
        params.dark_circles = 60.0;
        params.brighten = 25.0;
        let out = gpu
            .process_frame(img.as_raw(), w, h, &params, &det.faces)
            .expect("process");
        image::save_buffer(
            scratch.join("retouched_clip1.png"),
            &out,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
}

#[cfg(test)]
mod render_check {
    use super::*;
    use super::feature_check::test_cfg;
    use crate::face_detect::FaceDetectorOnnx;

    /// Renders the sample frame with a few settings into $RENDER_OUT for visual inspection.
    #[test]
    fn render_sample_variants() {
        let Ok(out_dir) = std::env::var("RENDER_OUT") else { return };
        let Ok(dir) = std::env::var("RETOUCH_TEST_DIR") else { return };
        let p = std::path::Path::new(&dir).join("test_clip1.png");
        let p = p.as_path();
        if !p.exists() { return; }
        let img = image::open(p).unwrap().to_rgba8();
        let (w, h) = img.dimensions();
        let mut det = FaceDetectorOnnx::new(&test_cfg()).unwrap();
        let d = det.detect(img.as_raw(), w, h);
        let f0 = &d.faces[0];
        image::save_buffer(format!("{out_dir}/mask.png"), &f0.mask_rgba, MASK_SIZE, MASK_SIZE, image::ColorType::Rgba8).unwrap();
        let mut gpu = RetouchGpu::new().unwrap();
        let mut beauty = RetouchParams::default();
        beauty.smooth = 100.0; beauty.even_skin = 80.0; beauty.dark_circles = 100.0;
        beauty.smile_lines = 100.0; beauty.whiten = 40.0; beauty.teeth_whiten = 100.0;
        beauty.eye_brighten = 60.0; beauty.sharpen = 40.0;
        let mut reshape = RetouchParams::default();
        reshape.slim_face = 100.0; reshape.jawline = 100.0; reshape.eye_size = 100.0;
        reshape.nose_slim = 100.0; reshape.chin = 60.0; reshape.face_small = 60.0;
        for (name, prm) in [("beauty", beauty), ("reshape", reshape), ("natural", RetouchParams::preset_natural())] {
            let out = gpu.process_frame(img.as_raw(), w, h, &prm, &d.faces).unwrap();
            image::save_buffer(format!("{out_dir}/{name}.png"), &out, w, h, image::ColorType::Rgba8).unwrap();
        }
    }
}

#[cfg(test)]
mod feature_check {
    //! Manual QA harness: `TEST_VIDEO=<clip> RENDER_OUT=<dir> [TEST_TIER=lite|balanced|quality] cargo test --release feature_check -- --nocapture`
    use super::*;

    pub(super) fn test_cfg() -> crate::settings::AiConfig {
        use crate::settings::*;
        let mut s = Settings::default();
        s.tier = match std::env::var("TEST_TIER").as_deref() {
            Ok("balanced") => QualityTier::Balanced,
            Ok("quality") => QualityTier::Quality,
            _ => QualityTier::Lite,
        };
        if std::env::var("TEST_CPU").is_ok() {
            s.device = Device::Cpu;
        }
        let hw = Hardware { cpu_cores: 8, ram_gb: 16.0, gpu_name: "test".into(), gpu_discrete: true, gpu_software: false };
        AiConfig::resolve(&s, &hw)
    }
    use crate::face_detect::FaceDetectorOnnx;
    use crate::video::{decode_frame_at, probe_video, FrameStream, VideoEncoder};

    fn set(p: &mut RetouchParams, name: &str, v: f32) {
        match name {
            "smooth" => p.smooth = v,
            "even_skin" => p.even_skin = v,
            "brighten" => p.brighten = v,
            "whiten" => p.whiten = v,
            "dark_circles" => p.dark_circles = v,
            "smile_lines" => p.smile_lines = v,
            "eye_brighten" => p.eye_brighten = v,
            "teeth_whiten" => p.teeth_whiten = v,
            "sharpen" => p.sharpen = v,
            "slim_face" => p.slim_face = v,
            "face_small" => p.face_small = v,
            "jawline" => p.jawline = v,
            "chin" => p.chin = v,
            "eye_size" => p.eye_size = v,
            "nose_slim" => p.nose_slim = v,
            "lips" => p.lips = v,
            "auto_enhance" => p.auto_enhance = v,
            "exposure" => p.exposure = v,
            "contrast" => p.contrast = v,
            "vibrance" => p.vibrance = v,
            "warmth" => p.warmth = v,
            "clarity" => p.clarity = v,
            "denoise" => p.denoise = v,
            _ => panic!("{name}"),
        }
    }

    #[test]
    fn feature_check() {
        let (Ok(video), Ok(out)) = (std::env::var("TEST_VIDEO"), std::env::var("RENDER_OUT")) else { return };
        let info = probe_video(std::path::Path::new(&video)).unwrap();
        let (w, h) = (info.width, info.height);
        let ts: f64 = std::env::var("TEST_T").ok().and_then(|s| s.parse().ok()).unwrap_or(5.0);
        let frame = decode_frame_at(&info, ts, (info.width, info.height)).unwrap();
        image::save_buffer(format!("{out}/orig.png"), &frame, w, h, image::ColorType::Rgba8).unwrap();

        let mut det = FaceDetectorOnnx::new(&test_cfg()).unwrap();
        let d = det.detect(&frame, w, h);
        println!("FACES {}", d.faces.len());
        for f in &d.faces {
            println!("FACE conf={:.2} roi_min={:?} roi_size={:?}", f.landmarks.confidence, f.landmarks.roi_min, f.landmarks.roi_size);
        }
        let lm = d.faces[0].landmarks;
        let rois: Vec<FaceLandmarks> = d.faces.iter().map(|f| f.landmarks).collect();
        std::fs::write(format!("{out}/roi.txt"), format!("{} {} {} {}\n", lm.roi_min[0], lm.roi_min[1], lm.roi_size[0], lm.roi_size[1])).unwrap();

        let mut gpu = RetouchGpu::new().unwrap();
        let in_roi = |x: u32, y: u32| {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            rois.iter().any(|lm| u >= lm.roi_min[0] && v >= lm.roi_min[1] && u <= lm.roi_min[0] + lm.roi_size[0] && v <= lm.roi_min[1] + lm.roi_size[1])
        };
        let feats = [
            ("smooth", 100.0), ("even_skin", 100.0), ("brighten", 100.0), ("whiten", 100.0),
            ("dark_circles", 100.0), ("smile_lines", 100.0), ("eye_brighten", 100.0), ("teeth_whiten", 100.0),
            ("sharpen", 100.0), ("slim_face", 100.0), ("face_small", 100.0), ("jawline", 100.0),
            ("chin", 100.0), ("chin", -100.0), ("eye_size", 100.0), ("eye_size", -100.0), ("nose_slim", 100.0),
            ("lips", 100.0), ("auto_enhance", 100.0), ("exposure", 60.0), ("exposure", -60.0), ("contrast", 70.0),
            ("contrast", -70.0), ("vibrance", 80.0), ("warmth", 80.0), ("warmth", -80.0), ("clarity", 100.0), ("denoise", 100.0),
        ];
        for (name, v) in feats {
            let mut p = RetouchParams::default();
            set(&mut p, name, v);
            gpu.reset_auto();
            let o = gpu.process_frame(&frame, w, h, &p, &d.faces).unwrap();
            let (mut din, mut nin, mut dout, mut nout) = (0f64, 0u64, 0f64, 0u64);
            for y in 0..h { for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let dd: f64 = (0..3).map(|c| (o[i + c] as f64 - frame[i + c] as f64).abs()).sum::<f64>() / 3.0;
                if in_roi(x, y) { din += dd; nin += 1 } else { dout += dd; nout += 1 }
            }}
            println!("FEAT {name:>13} {v:+5.0}: mean|diff| face={:6.2}  outside={:6.2}", din / nin as f64, dout / nout.max(1) as f64);
            image::save_buffer(format!("{out}/f_{name}_{}.png", v as i32), &o, w, h, image::ColorType::Rgba8).unwrap();
        }

        image::save_buffer(format!("{out}/mask.png"), &d.faces[0].mask_rgba, MASK_SIZE, MASK_SIZE, image::ColorType::Rgba8).unwrap();
        let cfg = test_cfg();
        println!("CFG tier={:?} gpu={} det={:?} parser={} restore={} gpu_active={}", cfg.tier, cfg.use_gpu, cfg.detector, cfg.parser, cfg.restore, det.gpu_active);
        if cfg.restore {
            let mut r = crate::restore::FaceRestorer::new(cfg.use_gpu, cfg.threads).unwrap();
            for st in [50, 100] {
                let mut f = frame.clone();
                let t0 = std::time::Instant::now();
                r.apply(&mut f, w, h, &d.faces, st as f32 / 100.0).unwrap();
                println!("RESTORE {st}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                image::save_buffer(format!("{out}/f_face_restore_{st}.png"), &f, w, h, image::ColorType::Rgba8).unwrap();
            }
        }

        // Speed: streamed decode + detect + GPU, like playback/export.
        let mut stream = FrameStream::open(&info, 0.0, (info.width, info.height)).unwrap();
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let mut p = RetouchParams::preset_studio_glow();
        p.auto_enhance = 60.0; p.clarity = 30.0; p.denoise = 30.0;
        det.reset();
        let (mut t_dec, mut t_det, mut t_gpu, mut n) = (0f64, 0f64, 0f64, 0);
        let mut confs = Vec::new();
        for _ in 0..90 {
            let t0 = std::time::Instant::now();
            if !stream.next_frame(&mut buf).unwrap() { break; }
            let t1 = std::time::Instant::now();
            let dd = det.detect(&buf, w, h);
            confs.push(dd.best_confidence());
            let t2 = std::time::Instant::now();
            gpu.process_frame(&buf, w, h, &p, &dd.faces).unwrap();
            let t3 = std::time::Instant::now();
            t_dec += (t1 - t0).as_secs_f64(); t_det += (t2 - t1).as_secs_f64(); t_gpu += (t3 - t2).as_secs_f64(); n += 1;
        }
        let lost = confs.iter().filter(|c| **c < 0.15).count();
        println!("SPEED over {n} frames: decode {:.1} ms, detect {:.1} ms, gpu {:.1} ms per frame; frames without face: {lost}",
            t_dec * 1e3 / n as f64, t_det * 1e3 / n as f64, t_gpu * 1e3 / n as f64);

        // Whole-clip tracking sweep: lost frames & landmark jitter on a still-ish face.
        if std::env::var("TEST_SWEEP").is_ok() {
            let mut det = FaceDetectorOnnx::new(&test_cfg()).unwrap();
            let mut stream = FrameStream::open(&info, 0.0, (info.width, info.height)).unwrap();
            let (mut n, mut lost) = (0, 0);
            let mut jitter = Vec::new();
            let mut prev: Option<[f32; 2]> = None;
            while stream.next_frame(&mut buf).unwrap() {
                let dd = det.detect(&buf, w, h);
                n += 1;
                if dd.best_confidence() < 0.15 { lost += 1; prev = None; continue; }
                let e = dd.faces[0].landmarks.left_eye;
                if let Some(p) = prev {
                    jitter.push(((e[0] - p[0]) * w as f32).hypot((e[1] - p[1]) * h as f32));
                }
                prev = Some(e);
            }
            jitter.sort_by(|a, b| a.total_cmp(b));
            let med = jitter.get(jitter.len() / 2).copied().unwrap_or(0.0);
            println!("SWEEP {n} frames, no face in {lost}; eye motion px/frame median {med:.2}, p95 {:.2}",
                jitter.get(jitter.len() * 95 / 100).copied().unwrap_or(0.0));
        }

        // Full export pipeline (same as the app's export thread).
        if std::env::var("TEST_EXPORT").is_ok() {
            let t0 = std::time::Instant::now();
            let out_path = std::path::PathBuf::from(format!("{out}/export.mp4"));
            let mut gpu = RetouchGpu::new().unwrap();
            let mut det = FaceDetectorOnnx::new(&test_cfg()).unwrap();
            let mut stream = FrameStream::open(&info, 0.0, (info.width, info.height)).unwrap();
            let mut enc = VideoEncoder::open(&info, &out_path).unwrap();
            let mut count = 0;
            while stream.next_frame(&mut buf).unwrap() {
                let dd = det.detect(&buf, w, h);
                let o = gpu.process_frame(&buf, w, h, &p, &dd.faces).unwrap();
                enc.write_frame(&o).unwrap();
                count += 1;
            }
            enc.finish().unwrap();
            println!("EXPORT {count} frames (expected ~{}) in {:.1}s -> {}", info.total_frames, t0.elapsed().as_secs_f64(), out_path.display());
        }
    }
}
