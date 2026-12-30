use half::f16;
use ndarray::Array3;
use std::borrow::Cow;
use wgpu::{PollType, util::DeviceExt};

use crate::enums::Orientation;
use crate::volume::WindowTransform;

/// GPU slice interpolation using a wgpu compute shader.
///
/// The volume is uploaded once as a 3D `R16Float` texture with a
/// linear-filtering sampler; extracting a slice then samples that texture
/// on the GPU, which gives hardware-accelerated bilinear interpolation.
///
/// The value range is normalized to `[0, 1]` on upload (`value / 65535`);
/// the shader scales back to volume values, so the output modes match
/// the CPU path's semantics:
///  - full-range u8 (`v / 65535 * 255`, the legacy default),
///  - windowed u8 (`clamp((v - lo) * scale, 0, 255)` with the same
///    transform the CPU path uses),
///  - raw u16 (the resampled value itself, for consumers that window or
///    analyze the 16-bit data downstream).
///
/// Signed CT volumes (see [`Volume::signed`]) are shifted, not rescaled,
/// so window centers must be shifted by +32768 by the caller —
/// [`Volume::get_image_from_axis`] does this for you.
///
/// [`Volume::signed`]: crate::volume::Volume::signed
/// [`Volume::get_image_from_axis`]: crate::volume::Volume::get_image_from_axis
pub struct GpuInterpolator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    volume_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    dimensions: (u32, u32, u32), // (depth, height, width)
}

/// Per-dispatch uniform block. The layout must match `Uniforms` in
/// `src/shaders/volume_slice_f16.wgsl` (both sides are `repr(C)`/WGSL
/// structs with explicit padding to 48 bytes).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    slice_index: u32,
    orientation: u32,
    output_width: u32,
    output_height: u32,
    volume_width: u32,
    volume_height: u32,
    volume_depth: u32,
    /// Output mode — see the `MODE_*` constants.
    mode: u32,
    /// VOI window lower bound / scale in volume-value units for
    /// `MODE_WINDOWED`; unused by the other modes.
    window_lo: f32,
    window_scale: f32,
    /// Element offset of this slice's region in the output buffer;
    /// nonzero when several slices share one batched dispatch.
    output_base: u32,
    _padding: u32,
}

/// Number of slices dispatched (and read back) per GPU submission. Every
/// slice of a batch pays the fixed submit/poll/map round-trip only once,
/// so larger batches amortize it — but the whole batch's output must fit
/// one staging buffer, so [`GpuInterpolator::batch_size`] reduces it for
/// very large slices.
const MAX_BATCH: usize = 64;

/// Full-range u8 output (legacy `v / 65535 * 255` normalize).
const MODE_FULL_RANGE: u32 = 0;
/// Windowed u8 output: `clamp((v - window_lo) * window_scale, 0, 255)`.
const MODE_WINDOWED: u32 = 1;
/// Raw u16 output: the resampled volume value itself.
const MODE_RAW_U16: u32 = 2;

impl GpuInterpolator {
    /// Initializes the GPU pipeline and uploads the volume, panicking when
    /// no GPU adapter is available.
    ///
    /// # Panics
    ///
    /// Panics if no suitable GPU adapter can be found — use
    /// [`GpuInterpolator::try_new`] to handle that case gracefully.
    #[deprecated(
        since = "0.3.0",
        note = "use `try_new` instead; this panics when no GPU adapter is available"
    )]
    pub async fn new(volume_data: &Array3<u16>) -> Self {
        Self::try_new(volume_data)
            .await
            .expect("Failed to find a GPU adapter")
    }

    /// Like [`GpuInterpolator::new`], but returns `None` when no suitable
    /// GPU adapter is available instead of panicking.
    ///
    /// Requests a wgpu adapter/device/queue, converts the volume to `f16`
    /// and uploads it as a 3D texture, and builds the compute pipeline.
    /// Call once per volume and reuse the interpolator for every slice.
    ///
    /// This is an async function; it must be polled from an async runtime
    /// or executor (the crate itself is executor-agnostic).
    pub async fn try_new(volume_data: &Array3<u16>) -> Option<Self> {
        let (depth, height, width) = volume_data.dim();
        let (depth, height, width) = (depth as u32, height as u32, width as u32);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            ..Default::default()
        });

        // Request adapter
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                ..Default::default()
            })
            .await
            .ok()?;

        // Request device and queue
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                ..Default::default()
            })
            .await
            .ok()?;

        // Create 3D texture
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        };

        let volume_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Volume 3D Texture"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // Upload volume data
        let data_slice = volume_data.as_slice().expect("Volume must be contiguous");
        let f16_data: Vec<f16> = data_slice
            .iter()
            .map(|&v| f16::from_f32(v as f32 / 65535.0))
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfoBase {
                texture: &volume_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * std::mem::size_of::<f16>() as u32),
                rows_per_image: Some(height),
            },
            texture_size,
        );

        let volume_view = volume_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Create sampler with linear filtering for bilinear interpolation
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volume Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Volume Slice Shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "shaders/volume_slice_f16.wgsl"
            ))),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volume Slice Bind Group Layout"),
            entries: &[
                // 3D texture
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true }, // Changed from Uint
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // Sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Output buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Uniforms (addressed with a dynamic offset: one uniform
                // block per slice of a batched dispatch)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Uniforms>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volume Slice Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Volume Slice Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Some(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            volume_view,
            sampler,
            dimensions: (depth, height, width),
        })
    }

    /// Builds the uniform block for one slice of a batch.
    #[allow(clippy::too_many_arguments)]
    fn uniforms(
        &self,
        slice_index: usize,
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
        mode: u32,
        window_lo: f32,
        window_scale: f32,
        output_base: u32,
    ) -> Uniforms {
        Uniforms {
            slice_index: slice_index as u32,
            orientation: orientation as u32,
            output_width: target_width,
            output_height: target_height,
            volume_width: self.dimensions.2,
            volume_height: self.dimensions.1,
            volume_depth: self.dimensions.0,
            mode,
            window_lo,
            window_scale,
            output_base,
            _padding: 0,
        }
    }

    /// Runs every slice of one batch in a single GPU submission and reads
    /// the raw `u32` output back in a single map.
    ///
    /// Batching is what makes the GPU path worthwhile: a single slice is
    /// dominated by the submit/poll/map round-trip, while a batch pays
    /// that cost once for all its slices (see `PERFORMANCE.md`). Every
    /// output mode stores one value per pixel in the low bits of a `u32`
    /// (u8/u16 results are truncated by the callers), which keeps the
    /// buffer sizes and copy path identical for all modes.
    async fn dispatch_batch(
        &self,
        uniforms: &[Uniforms],
        target_width: u32,
        target_height: u32,
    ) -> Vec<Vec<u32>> {
        debug_assert!(!uniforms.is_empty());

        // One uniform block per slice, aligned so each can be addressed
        // through the bind group's dynamic offset.
        let uniform_stride = (self.device.limits().min_uniform_buffer_offset_alignment as usize)
            .max(std::mem::size_of::<Uniforms>());
        let mut uniform_bytes = vec![0u8; uniform_stride * uniforms.len()];
        for (i, uniforms) in uniforms.iter().enumerate() {
            uniform_bytes[i * uniform_stride..i * uniform_stride + std::mem::size_of::<Uniforms>()]
                .copy_from_slice(bytemuck::bytes_of(uniforms));
        }
        let uniform_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Uniform Buffer"),
                contents: &uniform_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let slice_values = (target_width * target_height) as usize;
        let total_values = slice_values * uniforms.len();
        let total_bytes = (total_values * std::mem::size_of::<u32>()) as u64;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Buffer"),
            size: total_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Buffer"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Volume Slice Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.volume_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64),
                    }),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Volume Slice Encoder"),
            });
        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Volume Slice Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.pipeline);
            let workgroup_size = 8;
            let dispatch_x = target_width.div_ceil(workgroup_size);
            let dispatch_y = target_height.div_ceil(workgroup_size);
            for i in 0..uniforms.len() {
                let offset = (i * uniform_stride) as u32;
                compute_pass.set_bind_group(0, &bind_group, &[offset]);
                compute_pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, total_bytes);

        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.device.poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        receiver.await.unwrap().unwrap();
        let data = buffer_slice.get_mapped_range();
        let u32_data: &[u32] = bytemuck::cast_slice(&data);
        let result = u32_data
            .chunks_exact(slice_values)
            .map(<[u32]>::to_vec)
            .collect();

        drop(data);
        staging_buffer.unmap();
        result
    }

    /// Slices per batch: `MAX_BATCH`, reduced when the whole batch's
    /// output (and staging copy) would exceed the adapter's
    /// `max_buffer_size` (256 MiB by default) — a full batch of very
    /// large slices would otherwise fail wgpu buffer validation. Also
    /// keeps every batch's total pixel count well inside `u32`, which the
    /// shader's `output_base` uniform is subject to.
    fn batch_size(&self, target_width: u32, target_height: u32) -> usize {
        let slice_bytes = (target_width * target_height) as u64 * std::mem::size_of::<u32>() as u64;
        let by_buffer = self.device.limits().max_buffer_size / slice_bytes.max(1);
        MAX_BATCH.min(by_buffer.max(1) as usize)
    }

    /// Resolves a VOI window into the shader's windowed-mode constants.
    fn window_uniforms(window: Option<(f32, f32)>) -> (u32, f32, f32) {
        match window {
            // Same transform the CPU path uses, so both windowing
            // implementations agree by construction.
            Some((center, width)) => {
                let window = WindowTransform::new(center, width);
                (MODE_WINDOWED, window.lo, window.scale)
            }
            None => (MODE_FULL_RANGE, 0.0, 0.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_uniforms(
        &self,
        slice_indices: &[usize],
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
        mode: u32,
        window_lo: f32,
        window_scale: f32,
    ) -> Vec<Uniforms> {
        let slice_values = target_width * target_height;
        slice_indices
            .iter()
            .enumerate()
            .map(|(i, &slice_index)| {
                self.uniforms(
                    slice_index,
                    orientation,
                    target_width,
                    target_height,
                    mode,
                    window_lo,
                    window_scale,
                    i as u32 * slice_values,
                )
            })
            .collect()
    }

    /// Extracts an interpolated slice on the GPU as a grayscale u8 image.
    ///
    /// Dispatches a compute shader that samples the volume texture along
    /// the given `orientation` at `slice_index`, producing an image of
    /// `target_width` × `target_height` pixels.
    ///
    /// * `window` — VOI window `(center, width)` in **volume-value**
    ///   units: for signed volumes the +32768 offset must already be
    ///   applied to `center` ([`Volume::get_image_from_axis`] does this
    ///   for you). `Some` renders the DICOM linear window into the u8
    ///   pixels; `None` produces the legacy full-range normalize.
    ///
    /// Returns the pixel data as row-major `u8` values (length
    /// `target_width * target_height`). Callers usually go through
    /// [`Volume::get_image_from_axis`] instead of calling this directly.
    ///
    /// [`Volume::get_image_from_axis`]: crate::volume::Volume::get_image_from_axis
    pub async fn extract_slice(
        &self,
        slice_index: usize,
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
        window: Option<(f32, f32)>,
    ) -> Vec<u8> {
        self.extract_slices(
            &[slice_index],
            orientation,
            target_width,
            target_height,
            window,
        )
        .await
        .into_iter()
        .next()
        .expect("one slice was requested")
    }

    /// Extracts several slices of the same orientation as grayscale u8
    /// images, with a single GPU submission and a single read-back per
    /// batch (see [`GpuInterpolator::extract_slice`] for the per-slice
    /// semantics).
    ///
    /// Results are returned in input order. Callers usually go through
    /// [`Volume::get_images_from_axis`] instead of calling this directly.
    ///
    /// [`Volume::get_images_from_axis`]: crate::volume::Volume::get_images_from_axis
    pub async fn extract_slices(
        &self,
        slice_indices: &[usize],
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
        window: Option<(f32, f32)>,
    ) -> Vec<Vec<u8>> {
        let (mode, window_lo, window_scale) = Self::window_uniforms(window);
        let batch = self.batch_size(target_width, target_height);
        let mut result = Vec::with_capacity(slice_indices.len());
        for chunk in slice_indices.chunks(batch) {
            let uniforms = self.batched_uniforms(
                chunk,
                orientation,
                target_width,
                target_height,
                mode,
                window_lo,
                window_scale,
            );
            let data = self
                .dispatch_batch(&uniforms, target_width, target_height)
                .await;
            result.extend(
                data.into_iter()
                    .map(|slice| slice.into_iter().map(|v| v as u8).collect()),
            );
        }
        result
    }

    /// Extracts an interpolated slice on the GPU as raw 16-bit values.
    ///
    /// No windowing, no normalization: the resampled volume values
    /// themselves (for signed volumes HU + 32768, as stored in
    /// `Volume::data`). Row-major, length `target_width *
    /// target_height`. Callers usually go through
    /// [`Volume::get_u16_slice_from_axis`] instead of calling this
    /// directly.
    ///
    /// [`Volume::get_u16_slice_from_axis`]: crate::volume::Volume::get_u16_slice_from_axis
    pub async fn extract_slice_u16(
        &self,
        slice_index: usize,
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
    ) -> Vec<u16> {
        self.extract_slices_u16(&[slice_index], orientation, target_width, target_height)
            .await
            .into_iter()
            .next()
            .expect("one slice was requested")
    }

    /// Extracts several slices of the same orientation as raw 16-bit
    /// values, with a single GPU submission and a single read-back per
    /// batch (see [`GpuInterpolator::extract_slice_u16`] for the per-slice
    /// semantics).
    pub async fn extract_slices_u16(
        &self,
        slice_indices: &[usize],
        orientation: Orientation,
        target_width: u32,
        target_height: u32,
    ) -> Vec<Vec<u16>> {
        let batch = self.batch_size(target_width, target_height);
        let mut result = Vec::with_capacity(slice_indices.len());
        for chunk in slice_indices.chunks(batch) {
            let uniforms = self.batched_uniforms(
                chunk,
                orientation,
                target_width,
                target_height,
                MODE_RAW_U16,
                0.0,
                0.0,
            );
            let data = self
                .dispatch_batch(&uniforms, target_width, target_height)
                .await;
            result.extend(
                data.into_iter()
                    .map(|slice| slice.into_iter().map(|v| v as u16).collect()),
            );
        }
        result
    }
}
