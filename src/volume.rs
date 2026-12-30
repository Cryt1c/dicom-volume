use crate::enums::Interpolation;
use crate::enums::Orientation;
use crate::gpu_interpolator::GpuInterpolator;
use crate::interpolator::Interpolator;
use crate::simd;

use image::ImageBuffer;
use image::Luma;
use ndarray::{Array2, Array3, ArrayView2, s};
use rayon::prelude::*;
use rayon::slice::ParallelSliceMut;

/// DICOM linear VOI window as an affine map over volume values.
///
/// Precomputes the lower bound `lo = center - 0.5 - (width - 1) / 2` and
/// scale `255 / (width - 1)` so applying the window is one fused
/// multiply-add per value — foldable into the SIMD lerp
/// ([`simd::window_row`](crate::simd)) and the GPU shader. This is
/// algebraically the standard DICOM formula
/// `((x - (center - 0.5)) / (width - 1) + 0.5) * 255` including its
/// boundary cases: values at or below `lo` clamp to 0, values above the
/// upper bound clamp to 255.
///
/// `center`/`width` are in *volume-value* units — for signed volumes the
/// +32768 offset must already be applied to `center`
/// (see [`Volume::get_image_from_axis`], which does this for the caller).
#[derive(Clone, Copy)]
pub(crate) struct WindowTransform {
    pub(crate) lo: f32,
    pub(crate) scale: f32,
}

impl WindowTransform {
    pub(crate) fn new(center: f32, width: f32) -> Self {
        // DICOM requires width >= 1; a smaller (or negative) width would
        // otherwise divide by zero below.
        let width = width.max(1.0);
        let lo = center - 0.5 - (width - 1.0) / 2.0;
        // A width of exactly 1 has no interior: a huge (but finite) scale
        // maps everything above `lo` straight to 255 and `lo` itself to 0,
        // matching the DICOM boundary cases without producing NaNs.
        let scale = if width > 1.0 {
            255.0 / (width - 1.0)
        } else {
            f32::MAX
        };
        Self { lo, scale }
    }

    /// Windowed u8 pixel for a volume value.
    #[inline]
    pub(crate) fn to_u8(self, value: f32) -> u8 {
        ((value - self.lo) * self.scale).clamp(0.0, 255.0) as u8
    }
}

#[derive(Default)]
/// A volumetric image assembled from a stack of DICOM slices.
///
/// The data is an `Array3<u16>` in `(depth, height, width)` i.e. `(z, y, x)`
/// order, holding the decoded (modality-rescaled) samples of an axial
/// series. Slices can be extracted as grayscale images along the three
/// medical axes, optionally interpolated to isotropic spacing.
pub struct Volume {
    /// Voxel data in `(z, y, x)` order with decoded, modality-rescaled
    /// samples (see [`signed`](Self::signed) for the signed-value encoding).
    pub data: Array3<u16>,
    /// Voxel spacing `(x, y, z)` in millimeters.
    pub spacing: (f32, f32, f32),
    /// Isotropic (resampled) dimensions `(z, y, x)` that preserve the
    /// physical aspect ratio; used as output size for interpolated slices.
    pub interpolated_dim: (u32, u32, u32),
    /// Whether the samples were stored signed (`PixelRepresentation` = 1).
    ///
    /// Signed samples (CT Hounsfield units) are stored in `data` shifted by
    /// +32768 so they fit the u16 element type: true HU values are the
    /// volume values minus 32768. Consumers need this flag to know whether
    /// that offset (and standard CT window presets) applies.
    pub signed: bool,
    /// Default VOI window `(center, width)` from the DICOM `WindowCenter`/
    /// `WindowWidth` attributes, in rescaled value units (HU for CT).
    ///
    /// Window center/width are defined on values *after* modality rescale,
    /// which is already applied to `data`, so consumers can use them
    /// directly (plus the +32768 offset when `signed`). `None` when the
    /// series declares no window.
    pub default_window: Option<(f32, f32)>,
}

impl Volume {
    /// Creates a volume from raw data.
    ///
    /// `spacing` is `(x, y, z)` in millimeters, read from `PixelSpacing`
    /// and `SliceThickness` by [`VolumeLoader`]. Use [`VolumeLoader`]
    /// instead of this constructor when loading from DICOM files, so that
    /// `signed` and `default_window` are populated correctly.
    ///
    /// [`VolumeLoader`]: crate::volume_loader::VolumeLoader
    pub fn new(data: Array3<u16>, spacing: (f32, f32, f32)) -> Self {
        let original_dim = data.dim();
        Self {
            data,
            spacing,
            interpolated_dim: Interpolator::get_isotropic_dimensions(spacing, original_dim),
            signed: false,
            default_window: None,
        }
    }

    /// Get the dimensions of the volume (depth, height, width)
    pub fn dim(&self) -> (usize, usize, usize) {
        self.data.dim()
    }

    /// Get a reference to the underlying data
    pub fn data(&self) -> &Array3<u16> {
        &self.data
    }

    /// Get a mutable reference to the underlying data
    pub fn data_mut(&mut self) -> &mut Array3<u16> {
        &mut self.data
    }

    #[inline]
    pub(crate) fn normalize_to_u8(value: u16) -> u8 {
        ((value as f32 / 65535.0) * 255.0).clamp(0.0, 255.0) as u8
    }

    /// Gets a raw (non-interpolated) 2D slice view along the given axis.
    ///
    /// The view is indexed `[height, width]`. Unlike
    /// [`get_image_from_axis`](Self::get_image_from_axis) this performs no
    /// interpolation and returns voxel values as stored in `data`.
    ///
    /// # Panics
    /// Panics when `index` is out of bounds for the axis (ndarray bounds
    /// check); `get_image_from_axis` validates the index instead.
    pub fn get_slice_from_axis(
        &self,
        index: usize,
        orientation: &Orientation,
    ) -> Option<ArrayView2<'_, u16>> {
        let slice_result = match orientation {
            Orientation::Axial => self.data().slice(s![index, .., ..]),
            Orientation::Coronal => self.data().slice(s![.., index, ..]),
            Orientation::Sagittal => self.data().slice(s![.., .., index]),
        };
        Some(slice_result)
    }

    fn get_output_dimensions(&self, orientation: &Orientation) -> (u32, u32) {
        // Always return (width, height) - standard image convention
        match orientation {
            Orientation::Axial => {
                // Looking down Z-axis: X is width, Y is height
                (self.interpolated_dim.2, self.interpolated_dim.1)
            }
            Orientation::Coronal => {
                // Looking down Y-axis: X is width, Z is height
                (self.interpolated_dim.2, self.interpolated_dim.0)
            }
            Orientation::Sagittal => {
                // Looking down X-axis: Y is width, Z is height
                (self.interpolated_dim.1, self.interpolated_dim.0)
            }
        }
    }

    // Extract slice to image conversion
    fn slice_to_image(
        slice: &ArrayView2<'_, u16>,
        window: Option<&WindowTransform>,
    ) -> Option<ImageBuffer<Luma<u8>, Vec<u8>>> {
        let (height, width) = slice.dim();

        let pixel_data: Vec<u8> = match slice.as_slice() {
            // Contiguous slices (axial cuts of a standard-layout volume):
            // SIMD pass, 8 pixels per vector op — fused VOI window or the
            // legacy full-range normalize.
            Some(flat) => {
                let mut out = vec![0u8; flat.len()];
                match window {
                    Some(window) => out
                        .par_chunks_mut(simd::LANES)
                        .zip(flat.par_chunks(simd::LANES))
                        .for_each(|(out_chunk, src_chunk)| {
                            simd::window_row(src_chunk, out_chunk, window)
                        }),
                    None => out
                        .par_chunks_mut(simd::LANES)
                        .zip(flat.par_chunks(simd::LANES))
                        .for_each(|(out_chunk, src_chunk)| {
                            simd::normalize_row(src_chunk, out_chunk)
                        }),
                }
                out
            }
            // Non-contiguous views fall back to the scalar rayon path.
            None => slice
                .into_par_iter()
                .map(|&v| match window {
                    Some(window) => window.to_u8(v as f32),
                    None => Self::normalize_to_u8(v),
                })
                .collect(),
        };

        ImageBuffer::from_raw(width as u32, height as u32, pixel_data)
    }

    /// Extracts a slice as a windowed grayscale image.
    ///
    /// * `index` — the slice position along `orientation`; returns `None`
    ///   when out of bounds.
    /// * `interpolation` — `Interpolation::Linear` resamples Coronal and
    ///   Sagittal slices to isotropic dimensions (Axial slices are already
    ///   isotropic in-plane and skip interpolation); `Interpolation::None`
    ///   returns the raw slice.
    /// * `window` — VOI window `(center, width)` in rescaled value units
    ///   (HU for CT). `None` falls back to the series'
    ///   [`default_window`](Self::default_window) and, when the series
    ///   declares none, to a full-range normalize. The +32768 offset of
    ///   [`signed`](Self::signed) volumes is applied internally.
    /// * `gpu_interpolator` — pass `Some(&gpu)` to run the interpolation
    ///   as a wgpu compute shader, or `None` for the CPU (rayon) path.
    ///
    /// Windowing follows the DICOM linear VOI formula: values at or below
    /// `center - width/2` render black, values above `center + width/2`
    /// white, the interior scales linearly. The window is fused into the
    /// SIMD lerp and the GPU shader — it *must* run before the u8
    /// conversion, because a window applied to full-range u8 data would
    /// be heavily posterized (a typical CT window spans ~12 of 256
    /// levels).
    ///
    /// This method is `async` regardless of the chosen path (the CPU path
    /// resolves immediately). For unwindowed 16-bit data (ML pipelines,
    /// interactive windowing) use
    /// [`get_u16_slice_from_axis`](Self::get_u16_slice_from_axis).
    pub async fn get_image_from_axis(
        &self,
        index: usize,
        orientation: Orientation,
        interpolation: Interpolation,
        window: Option<(f32, f32)>,
        gpu_interpolator: Option<&GpuInterpolator>,
    ) -> Option<ImageBuffer<Luma<u8>, Vec<u8>>> {
        if !self.is_valid_index(index, &orientation) {
            return None;
        }

        // Effective window as (center, width) in *volume-value* units:
        // the +32768 shift of signed volumes is applied here, once, so
        // neither the CPU transform nor the GPU uniforms need to know
        // about it.
        let resolved = self.resolved_window(window);
        let transform = resolved.map(|(center, width)| WindowTransform::new(center, width));

        match (interpolation, orientation, gpu_interpolator) {
            // both None and Linear+Axial use the same CPU slice path
            (Interpolation::None | Interpolation::Linear, Orientation::Axial, _) => {
                let slice = self.get_slice_from_axis(index, &orientation)?;
                Self::slice_to_image(&slice, transform.as_ref())
            }

            // No resampling: the raw slice as stored, for every
            // orientation (mirrors `get_u16_slice_from_axis`). The GPU
            // interpolator is not needed — nothing is interpolated.
            (Interpolation::None, _, _) => {
                let slice = self.get_slice_from_axis(index, &orientation)?;
                Self::slice_to_image(&slice, transform.as_ref())
            }

            // Linear + GPU available => use GPU
            (Interpolation::Linear, _, Some(gpu_interpolator)) => {
                let (width, height) = self.get_output_dimensions(&orientation);
                let pixel_data = gpu_interpolator
                    .extract_slice(index, orientation, width, height, resolved)
                    .await;
                ImageBuffer::from_raw(width, height, pixel_data)
            }

            // Linear + no GPU => fallback to CPU interpolation
            (Interpolation::Linear, _, None) => {
                let (width, height) = self.get_output_dimensions(&orientation);
                let slice = self.get_slice_from_axis(index, &orientation)?;
                let pixel_data = self.interpolate_slice(&slice, width, height, transform.as_ref());
                ImageBuffer::from_raw(width, height, pixel_data)
            }
        }
    }

    /// Extracts several slices of the same orientation as grayscale u8
    /// images, in input order.
    ///
    /// On the GPU path all valid slices are dispatched in a single
    /// submission per batch, which amortizes the fixed submit/read-back
    /// cost — the GPU's main advantage over the per-slice CPU path (see
    /// `PERFORMANCE.md`). Invalid indices yield `None` at their position.
    ///
    /// `window` behaves as in [`get_image_from_axis`](Self::get_image_from_axis):
    /// `None` applies the series' default VOI window, a `(center, width)`
    /// overrides it (rescaled units). This method is `async`; the CPU path
    /// resolves immediately.
    pub async fn get_images_from_axis(
        &self,
        indices: &[usize],
        orientation: Orientation,
        interpolation: Interpolation,
        window: Option<(f32, f32)>,
        gpu_interpolator: Option<&GpuInterpolator>,
    ) -> Vec<Option<ImageBuffer<Luma<u8>, Vec<u8>>>> {
        let gpu_interpolation = matches!(interpolation, Interpolation::Linear)
            && !matches!(orientation, Orientation::Axial);

        if let (true, Some(gpu_interpolator)) = (gpu_interpolation, gpu_interpolator) {
            let mut output: Vec<Option<ImageBuffer<Luma<u8>, Vec<u8>>>> =
                (0..indices.len()).map(|_| None).collect();
            let valid: Vec<(usize, usize)> = indices
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, index)| self.is_valid_index(*index, &orientation))
                .collect();

            if !valid.is_empty() {
                let valid_indices: Vec<usize> = valid.iter().map(|(_, index)| *index).collect();
                let (width, height) = self.get_output_dimensions(&orientation);
                let resolved = self.resolved_window(window);
                let slices = gpu_interpolator
                    .extract_slices(&valid_indices, orientation, width, height, resolved)
                    .await;
                for ((position, _), pixel_data) in valid.into_iter().zip(slices) {
                    output[position] = ImageBuffer::from_raw(width, height, pixel_data);
                }
            }

            return output;
        }

        let mut output = Vec::with_capacity(indices.len());
        for &index in indices {
            output.push(
                self.get_image_from_axis(index, orientation, interpolation, window, None)
                    .await,
            );
        }
        output
    }

    /// Extracts a slice as raw 16-bit data, optionally interpolated.
    ///
    /// Unlike [`get_image_from_axis`](Self::get_image_from_axis) no
    /// windowing and no u8 normalization is applied: the values are the
    /// modality-rescaled samples as stored in `data` — for signed volumes
    /// Hounsfield units shifted by +32768 (true HU = value - 32768, see
    /// [`signed`](Self::signed)). Use this for ML pipelines or when the
    /// consumer windows the data interactively: a window change on raw
    /// data needs no re-extraction.
    ///
    /// `interpolation` behaves as in `get_image_from_axis` (Axial slices
    /// and `Interpolation::None` skip resampling). The result is a
    /// row-major `(height, width)` array laid out like the image of
    /// `get_image_from_axis`.
    ///
    /// This method is `async`; the CPU path resolves immediately.
    pub async fn get_u16_slice_from_axis(
        &self,
        index: usize,
        orientation: Orientation,
        interpolation: Interpolation,
        gpu_interpolator: Option<&GpuInterpolator>,
    ) -> Option<Array2<u16>> {
        if !self.is_valid_index(index, &orientation) {
            return None;
        }

        // Axial slices are isotropic in-plane and never interpolated.
        if matches!(orientation, Orientation::Axial) || matches!(interpolation, Interpolation::None)
        {
            return Some(self.get_slice_from_axis(index, &orientation)?.to_owned());
        }

        let (width, height) = self.get_output_dimensions(&orientation);
        match gpu_interpolator {
            Some(gpu_interpolator) => {
                let data = gpu_interpolator
                    .extract_slice_u16(index, orientation, width, height)
                    .await;
                Array2::from_shape_vec((height as usize, width as usize), data).ok()
            }
            None => {
                let slice = self.get_slice_from_axis(index, &orientation)?;
                let data = self.interpolate_slice_u16(&slice, width, height);
                Array2::from_shape_vec((height as usize, width as usize), data).ok()
            }
        }
    }

    /// The effective VOI window as `(center, width)` in volume-value
    /// units: an explicit window wins over the series' `default_window`;
    /// the +32768 offset is applied for signed volumes.
    fn resolved_window(&self, window: Option<(f32, f32)>) -> Option<(f32, f32)> {
        window.or(self.default_window).map(|(center, width)| {
            if self.signed {
                (center + 32_768.0, width)
            } else {
                (center, width)
            }
        })
    }

    fn interpolate_slice(
        &self,
        slice: &ArrayView2<'_, u16>,
        width: u32,
        height: u32,
        window: Option<&WindowTransform>,
    ) -> Vec<u8> {
        // Non-contiguous views (sagittal cuts: the column axis strides through
        // memory in units of whole volume rows, so every gather wastes ~31/32
        // of each cache line and pays 2-D bounds-checked indexing) are staged
        // into a contiguous copy first. The copy pays each cache-line miss
        // exactly once; the lerp then runs at contiguous (coronal) speed.
        // Roughly halves sagittal extraction time (see PERFORMANCE.md).
        if slice.strides()[1] == 1 {
            Self::interpolate_contiguous(*slice, width, height, window)
        } else {
            let staged = slice.to_owned();
            Self::interpolate_contiguous(staged.view(), width, height, window)
        }
    }

    /// Raw-u16 counterpart of [`interpolate_slice`] for
    /// [`get_u16_slice_from_axis`](Self::get_u16_slice_from_axis): same
    /// staging strategy, but no windowing and no normalization.
    fn interpolate_slice_u16(
        &self,
        slice: &ArrayView2<'_, u16>,
        width: u32,
        height: u32,
    ) -> Vec<u16> {
        if slice.strides()[1] == 1 {
            Self::interpolate_contiguous_u16(*slice, width, height)
        } else {
            let staged = slice.to_owned();
            Self::interpolate_contiguous_u16(staged.view(), width, height)
        }
    }

    /// Clamped source x coordinates for every output column. They depend
    /// only on the output column, so they are identical for every output
    /// row and computed once per slice. Matches the GPU's normalized
    /// coordinate sampling (half-pixel offset).
    fn source_xs(width: usize, slice_width: usize) -> Vec<f32> {
        (0..width)
            .map(|x| {
                let norm_x = (x as f32 + 0.5) / width as f32;
                let src_x = norm_x * slice_width as f32 - 0.5;

                // Clamp to valid range
                src_x.max(0.0).min((slice_width - 1) as f32)
            })
            .collect()
    }

    /// The two clamped source rows `(y0, y1)` and the fractional blend
    /// weight `dy` for one output row.
    fn source_rows(y: usize, height: usize, slice_height: usize) -> (usize, usize, f32) {
        let norm_y = (y as f32 + 0.5) / height as f32;
        let src_y = norm_y * slice_height as f32 - 0.5;

        // Clamp to valid range
        let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

        let y0f = src_y.floor();
        let y0 = y0f as usize;
        let y1 = (y0 + 1).min(slice_height - 1);
        (y0, y1, src_y - y0f)
    }

    fn interpolate_contiguous(
        slice: ArrayView2<'_, u16>,
        width: u32,
        height: u32,
        window: Option<&WindowTransform>,
    ) -> Vec<u8> {
        let (slice_height, slice_width) = slice.dim();
        let width = width as usize;
        let height = height as usize;

        // The source x coordinate depends only on the output column, so it is
        // identical for every output row and computed once up front.
        let xs = Self::source_xs(width, slice_width);

        let mut pixel_data = vec![0u8; width * height];
        pixel_data
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| {
                let (y0, y1, dy) = Self::source_rows(y, height, slice_height);
                simd::lerp_row(&slice, y0, y1, dy, &xs, out_row, window);
            });

        pixel_data
    }

    fn interpolate_contiguous_u16(slice: ArrayView2<'_, u16>, width: u32, height: u32) -> Vec<u16> {
        let (slice_height, slice_width) = slice.dim();
        let width = width as usize;
        let height = height as usize;

        let xs = Self::source_xs(width, slice_width);

        let mut pixel_data = vec![0u16; width * height];
        pixel_data
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| {
                let (y0, y1, dy) = Self::source_rows(y, height, slice_height);
                simd::lerp_row_u16(&slice, y0, y1, dy, &xs, out_row);
            });

        pixel_data
    }

    fn is_valid_index(&self, index: usize, orientation: &Orientation) -> bool {
        let dim = self.data.dim();
        let max_index = match orientation {
            Orientation::Axial => dim.0,
            Orientation::Coronal => dim.1,
            Orientation::Sagittal => dim.2,
        };
        index < max_index
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array3;

    use super::*;

    /// Scalar reference implementation of `interpolate_slice` (the version
    /// used before SIMD). Kept as a test-only reference so the vectorized
    /// path can be checked for bit-exact parity.
    fn interpolate_slice_scalar(slice: &ArrayView2<'_, u16>, width: u32, height: u32) -> Vec<u8> {
        let (slice_height, slice_width) = slice.dim();

        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let norm_x = (x as f32 + 0.5) / width as f32;
                    let norm_y = (y as f32 + 0.5) / height as f32;

                    let src_x = norm_x * slice_width as f32 - 0.5;
                    let src_y = norm_y * slice_height as f32 - 0.5;

                    let src_x = src_x.max(0.0).min((slice_width - 1) as f32);
                    let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

                    let value = Interpolator::bilinear_interpolate(slice, src_y, src_x);
                    Volume::normalize_to_u8(value)
                })
            })
            .collect()
    }

    /// The SIMD slice-to-image normalization must produce bit-identical
    /// output to the scalar `normalize_to_u8`, including the scalar tail.
    #[test]
    fn simd_normalize_matches_scalar_reference() {
        // Awkward shape (13 wide, not a multiple of 8) plus extreme values.
        let values: Vec<u16> = (0..13 * 5 * 5)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 65535,
                2 => 1,
                3 => 65534,
                _ => ((i * 9973) % 65536) as u16,
            })
            .collect();
        let data = Array3::from_shape_vec((5, 5, 13), values).unwrap();
        let volume = Volume::new(data, (1.0, 1.0, 1.0));

        let slice = volume.get_slice_from_axis(2, &Orientation::Axial).unwrap();
        let image = Volume::slice_to_image(&slice, None).unwrap();

        let flat = slice.as_slice().unwrap();
        let expected: Vec<u8> = flat.iter().map(|&v| Volume::normalize_to_u8(v)).collect();
        assert_eq!(image.as_raw(), &expected);
    }

    /// The SIMD interpolation path must produce bit-identical output to the
    /// scalar reference, including the scalar tail for widths that are not a
    /// multiple of 8.
    #[test]
    fn simd_interpolation_matches_scalar_reference() {
        // Awkward dimensions: output widths 13 (Coronal) and 15 (Sagittal)
        // exercise both the SIMD chunks and the scalar tail; anisotropic
        // spacing forces non-integer resampling.
        let data: Array3<u16> = Array3::from_shape_fn((6, 11, 13), |(z, y, x)| {
            ((z * 997 + y * 31 + x * 7) % 65536) as u16
        });
        let volume = Volume::new(data, (0.5, 0.7, 2.0));

        for orientation in [Orientation::Coronal, Orientation::Sagittal] {
            let (width, height) = volume.get_output_dimensions(&orientation);
            assert_ne!(width % 8, 0, "test expects a non-multiple-of-8 width");

            let index = match orientation {
                Orientation::Coronal => 5,
                Orientation::Sagittal => 6,
                Orientation::Axial => unreachable!(),
            };
            let slice = volume.get_slice_from_axis(index, &orientation).unwrap();

            let simd = volume.interpolate_slice(&slice, width, height, None);
            let scalar = interpolate_slice_scalar(&slice, width, height);

            assert_eq!(simd.len(), (width * height) as usize);
            assert_eq!(simd, scalar, "SIMD/scalar mismatch");
        }
    }

    /// Scalar reference for the windowed interpolation path (mirrors
    /// `interpolate_slice_scalar`, with the VOI window applied to the
    /// interpolated value instead of the full-range normalize).
    fn interpolate_slice_scalar_windowed(
        slice: &ArrayView2<'_, u16>,
        width: u32,
        height: u32,
        window: &WindowTransform,
    ) -> Vec<u8> {
        let (slice_height, slice_width) = slice.dim();

        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let norm_x = (x as f32 + 0.5) / width as f32;
                    let norm_y = (y as f32 + 0.5) / height as f32;

                    let src_x = norm_x * slice_width as f32 - 0.5;
                    let src_y = norm_y * slice_height as f32 - 0.5;

                    let src_x = src_x.max(0.0).min((slice_width - 1) as f32);
                    let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

                    let value = Interpolator::bilinear_interpolate(slice, src_y, src_x);
                    window.to_u8(value as f32)
                })
            })
            .collect()
    }

    /// Scalar reference for the raw-u16 interpolation path
    /// (`Interpolator::bilinear_interpolate` directly, no output stage).
    fn interpolate_slice_scalar_u16(
        slice: &ArrayView2<'_, u16>,
        width: u32,
        height: u32,
    ) -> Vec<u16> {
        let (slice_height, slice_width) = slice.dim();

        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let norm_x = (x as f32 + 0.5) / width as f32;
                    let norm_y = (y as f32 + 0.5) / height as f32;

                    let src_x = norm_x * slice_width as f32 - 0.5;
                    let src_y = norm_y * slice_height as f32 - 0.5;

                    let src_x = src_x.max(0.0).min((slice_width - 1) as f32);
                    let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

                    Interpolator::bilinear_interpolate(slice, src_y, src_x)
                })
            })
            .collect()
    }

    /// The windowed SIMD lerp must match the scalar windowed reference
    /// bit-for-bit, including the scalar tail and both clamp branches.
    #[test]
    fn windowed_simd_interpolation_matches_scalar_reference() {
        // Same awkward shape as the unwindowed parity test: output widths
        // 13 (Coronal) and 15 (Sagittal) exercise the SIMD chunks and the
        // scalar tail. The window spans only part of the value range so
        // pixels land below `lo`, inside, and above the upper bound.
        let data: Array3<u16> = Array3::from_shape_fn((6, 11, 13), |(z, y, x)| {
            ((z * 997 + y * 31 + x * 7) % 65536) as u16
        });
        let volume = Volume::new(data, (0.5, 0.7, 2.0));

        // Values in this shape top out around ~5.4k, so a window centered
        // at 2000 with width 2000 has pixels below, inside, and above it.
        let window = WindowTransform::new(2000.0, 2000.0);

        for orientation in [Orientation::Coronal, Orientation::Sagittal] {
            let (width, height) = volume.get_output_dimensions(&orientation);

            let index = match orientation {
                Orientation::Coronal => 5,
                Orientation::Sagittal => 6,
                Orientation::Axial => unreachable!(),
            };
            let slice = volume.get_slice_from_axis(index, &orientation).unwrap();

            let simd = volume.interpolate_slice(&slice, width, height, Some(&window));
            let scalar = interpolate_slice_scalar_windowed(&slice, width, height, &window);

            assert_eq!(simd.len(), (width * height) as usize);
            assert_eq!(simd, scalar, "windowed SIMD/scalar mismatch");
        }
    }

    /// The raw-u16 SIMD lerp must match `Interpolator::bilinear_interpolate`
    /// bit-for-bit, including the scalar tail.
    #[test]
    fn u16_interpolation_matches_scalar_reference() {
        let data: Array3<u16> = Array3::from_shape_fn((6, 11, 13), |(z, y, x)| {
            ((z * 997 + y * 31 + x * 7) % 65536) as u16
        });
        let volume = Volume::new(data, (0.5, 0.7, 2.0));

        for orientation in [Orientation::Coronal, Orientation::Sagittal] {
            let (width, height) = volume.get_output_dimensions(&orientation);

            let index = match orientation {
                Orientation::Coronal => 5,
                Orientation::Sagittal => 6,
                Orientation::Axial => unreachable!(),
            };
            let slice = volume.get_slice_from_axis(index, &orientation).unwrap();

            let simd = volume.interpolate_slice_u16(&slice, width, height);
            let scalar = interpolate_slice_scalar_u16(&slice, width, height);

            assert_eq!(simd.len(), (width * height) as usize);
            assert_eq!(simd, scalar, "raw-u16 SIMD/scalar mismatch");
        }
    }

    /// The windowed axial path (SIMD `window_row` plus its scalar tail)
    /// must match `WindowTransform::to_u8` applied per pixel.
    #[test]
    fn windowed_axial_image_matches_scalar_reference() {
        // 13 values — not a multiple of 8, so the scalar tail runs too.
        let values: Vec<u16> = (0..13).map(|i| i as u16 * 5000).collect();
        let data = Array3::from_shape_vec((1, 1, 13), values).unwrap();
        let volume = Volume::new(data, (1.0, 1.0, 1.0));

        let window = WindowTransform::new(20000.0, 30000.0);
        let slice = volume.get_slice_from_axis(0, &Orientation::Axial).unwrap();
        let image = Volume::slice_to_image(&slice, Some(&window)).unwrap();

        let expected: Vec<u8> = slice.iter().map(|&v| window.to_u8(v as f32)).collect();
        assert_eq!(image.as_raw(), &expected);
    }

    /// `resolved_window`: an explicit window wins over the series default,
    /// and the +32768 offset is applied only for signed volumes.
    #[test]
    fn resolved_window_prefers_explicit_window_and_applies_signed_offset() {
        let data = Array3::from_shape_vec((1, 1, 1), vec![0u16]).unwrap();
        let mut volume = Volume::new(data, (1.0, 1.0, 1.0));
        volume.signed = true;
        volume.default_window = Some((40.0, 400.0));

        // None falls back to the series default, shifted into volume space.
        assert_eq!(volume.resolved_window(None), Some((40.0 + 32_768.0, 400.0)));
        // An explicit window wins over the series default.
        assert_eq!(
            volume.resolved_window(Some((0.0, 100.0))),
            Some((32_768.0, 100.0))
        );

        // Unsigned volumes keep rescaled-unit centers as they are.
        volume.signed = false;
        assert_eq!(volume.resolved_window(None), Some((40.0, 400.0)));
    }

    /// End-to-end: `get_image_from_axis` auto-applies the series'
    /// `default_window` when no explicit window is given — the window
    /// center lands at mid-gray, both bounds clamp to 0/255.
    #[test]
    fn windowed_image_applies_default_window_end_to_end() {
        // Hounsfield units -150, 0, +150 in a signed volume; the series
        // declares the VOI window (center 0, width 100).
        let values: Vec<u16> = [-150i16, 0, 150]
            .iter()
            .map(|&hu| (hu as i32 + 32_768) as u16)
            .collect();
        let data = Array3::from_shape_vec((3, 1, 1), values).unwrap();
        let mut volume = Volume::new(data, (1.0, 1.0, 1.0));
        volume.signed = true;
        volume.default_window = Some((0.0, 100.0));

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            // Below the window: black. At the center: mid-gray. Above: white.
            for (index, expected) in [(0usize, 0u8), (1, 128), (2, 255)] {
                let image = volume
                    .get_image_from_axis(
                        index,
                        Orientation::Axial,
                        Interpolation::Linear,
                        None,
                        None,
                    )
                    .await
                    .expect("valid index");
                assert_eq!(image.as_raw()[0], expected, "pixel at index {index}");
            }
        });
    }

    /// `get_u16_slice_from_axis` returns the raw stored values — no
    /// windowing, no normalization, no offset removal — for the axial and
    /// non-interpolated paths.
    #[test]
    fn u16_slice_returns_raw_stored_values() {
        let values: Vec<u16> = vec![100, 31768, 65535];
        let data = Array3::from_shape_vec((3, 1, 1), values.clone()).unwrap();
        let mut volume = Volume::new(data, (1.0, 1.0, 1.0));
        volume.signed = true; // must not change raw output
        volume.default_window = Some((0.0, 100.0)); // nor this

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            // Axial: raw slice, interpolation request is ignored in-plane.
            let slice = volume
                .get_u16_slice_from_axis(1, Orientation::Axial, Interpolation::Linear, None)
                .await
                .expect("valid index");
            assert_eq!(slice.dim(), (1, 1));
            assert_eq!(slice[[0, 0]], 31768);

            // Coronal without interpolation: the stored column, raw.
            let slice = volume
                .get_u16_slice_from_axis(0, Orientation::Coronal, Interpolation::None, None)
                .await
                .expect("valid index");
            assert_eq!(slice.dim(), (3, 1));
            assert_eq!(slice.as_slice().unwrap(), &[100u16, 31768, 65535]);
        });
    }

    /// `Interpolation::None` returns the raw (unresampled) slice for every
    /// orientation in the u8 path too — including Coronal/Sagittal, where
    /// `Linear` would resample. The result must not be `None`, and its
    /// dimensions are the raw slice's, not the interpolated ones.
    #[test]
    fn interpolation_none_returns_raw_slice_for_all_orientations() {
        // (z, y, x) = (4, 8, 16), spacing makes interpolated dims differ
        // from the raw ones so a raw result is distinguishable.
        let data = Array3::from_shape_fn((4, 8, 16), |(z, y, x)| (z * 128 + y * 16 + x) as u16);
        let volume = Volume::new(data, (1.0, 1.0, 2.0));
        assert_ne!(
            volume.interpolated_dim,
            (4, 8, 16),
            "test requires resampled dims to differ"
        );

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            for (orientation, raw_dims) in [
                (Orientation::Axial, (8usize, 16usize)),
                (Orientation::Coronal, (4, 16)),
                (Orientation::Sagittal, (4, 8)),
            ] {
                let Some(image) = volume
                    .get_image_from_axis(0, orientation, Interpolation::None, None, None)
                    .await
                else {
                    panic!("{orientation:?} raw slice must not be None");
                };
                assert_eq!(
                    image.dimensions(),
                    (raw_dims.1 as u32, raw_dims.0 as u32),
                    "{orientation:?}: raw (height, width)"
                );
            }
        });
    }
}
