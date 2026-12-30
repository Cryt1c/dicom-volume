use crate::enums::Interpolation;
use crate::enums::Orientation;
use crate::gpu_interpolator::GpuInterpolator;
use crate::interpolator::Interpolator;
use crate::simd;

use image::ImageBuffer;
use image::Luma;
use ndarray::Array3;
use ndarray::ArrayView2;
use ndarray::s;
use rayon::prelude::*;
use rayon::slice::ParallelSliceMut;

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
    fn slice_to_image(slice: &ArrayView2<'_, u16>) -> Option<ImageBuffer<Luma<u8>, Vec<u8>>> {
        let (height, width) = slice.dim();

        let pixel_data: Vec<u8> = match slice.as_slice() {
            // Contiguous slices (axial cuts of a standard-layout volume):
            // SIMD normalization, 8 pixels per vector op.
            Some(flat) => {
                let mut out = vec![0u8; flat.len()];
                out.par_chunks_mut(simd::LANES)
                    .zip(flat.par_chunks(simd::LANES))
                    .for_each(|(out_chunk, src_chunk)| simd::normalize_row(src_chunk, out_chunk));
                out
            }
            // Non-contiguous views fall back to the scalar rayon path.
            None => slice
                .into_par_iter()
                .map(|&v| Self::normalize_to_u8(v))
                .collect(),
        };

        ImageBuffer::from_raw(width as u32, height as u32, pixel_data)
    }

    /// Extracts a slice as a grayscale image.
    ///
    /// * `index` — the slice position along `orientation`; returns `None`
    ///   when out of bounds.
    /// * `interpolation` — `Interpolation::Linear` resamples Coronal and
    ///   Sagittal slices to isotropic dimensions (Axial slices are already
    ///   isotropic in-plane and skip interpolation); `Interpolation::None`
    ///   returns the raw slice.
    /// * `gpu_interpolator` — pass `Some(&gpu)` to run the interpolation
    ///   as a wgpu compute shader, or `None` for the CPU (rayon) path.
    ///
    /// Pixels are `u8` grayscale, normalized from the 16-bit values
    /// (`value / 65535 * 255`). This method is `async` regardless of the
    /// chosen path (the CPU path resolves immediately).
    pub async fn get_image_from_axis(
        &self,
        index: usize,
        orientation: Orientation,
        interpolation: Interpolation,
        gpu_interpolator: Option<&GpuInterpolator>,
    ) -> Option<ImageBuffer<Luma<u8>, Vec<u8>>> {
        if !self.is_valid_index(index, &orientation) {
            return None;
        }

        match (interpolation, orientation, gpu_interpolator) {
            // both None and Linear+Axial use the same CPU slice path
            (Interpolation::None | Interpolation::Linear, Orientation::Axial, _) => {
                let slice = self.get_slice_from_axis(index, &orientation)?;
                Self::slice_to_image(&slice)
            }

            // Linear + GPU available => use GPU
            (Interpolation::Linear, _, Some(gpu_interpolator)) => {
                let (width, height) = self.get_output_dimensions(&orientation);
                let pixel_data = gpu_interpolator
                    .extract_slice(index, orientation, width, height)
                    .await;
                ImageBuffer::from_raw(width, height, pixel_data)
            }

            // Linear + no GPU => fallback to CPU interpolation
            (Interpolation::Linear, _, None) => {
                let (width, height) = self.get_output_dimensions(&orientation);
                let slice = self.get_slice_from_axis(index, &orientation)?;
                let pixel_data = self.interpolate_slice(&slice, width, height);
                ImageBuffer::from_raw(width, height, pixel_data)
            }

            // other combos (if any) — adjust as needed
            _ => unreachable!(),
        }
    }

    fn interpolate_slice(&self, slice: &ArrayView2<'_, u16>, width: u32, height: u32) -> Vec<u8> {
        // Non-contiguous views (sagittal cuts: the column axis strides through
        // memory in units of whole volume rows, so every gather wastes ~31/32
        // of each cache line and pays 2-D bounds-checked indexing) are staged
        // into a contiguous copy first. The copy pays each cache-line miss
        // exactly once; the lerp then runs at contiguous (coronal) speed.
        // Roughly halves sagittal extraction time (see PERFORMANCE.md).
        if slice.strides()[1] == 1 {
            Self::interpolate_contiguous(*slice, width, height)
        } else {
            let staged = slice.to_owned();
            Self::interpolate_contiguous(staged.view(), width, height)
        }
    }

    fn interpolate_contiguous(
        slice: ArrayView2<'_, u16>,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let (slice_height, slice_width) = slice.dim();
        let width = width as usize;
        let height = height as usize;

        // The source x coordinate depends only on the output column, so it is
        // identical for every output row and computed once up front.
        let xs: Vec<f32> = (0..width)
            .map(|x| {
                // Match GPU: use normalized coordinates with half-pixel offset
                let norm_x = (x as f32 + 0.5) / width as f32;
                let src_x = norm_x * slice_width as f32 - 0.5;

                // Clamp to valid range
                src_x.max(0.0).min((slice_width - 1) as f32)
            })
            .collect();

        let mut pixel_data = vec![0u8; width * height];
        pixel_data
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| {
                let norm_y = (y as f32 + 0.5) / height as f32;
                let src_y = norm_y * slice_height as f32 - 0.5;

                // Clamp to valid range
                let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

                let y0f = src_y.floor();
                let y0 = y0f as usize;
                let y1 = (y0 + 1).min(slice_height - 1);
                let dy = src_y - y0f;

                simd::lerp_row(&slice, y0, y1, dy, &xs, out_row);            });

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
    fn interpolate_slice_scalar(
        slice: &ArrayView2<'_, u16>,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let (slice_height, slice_width) = slice.dim();

        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| {
                        let norm_x = (x as f32 + 0.5) / width as f32;
                        let norm_y = (y as f32 + 0.5) / height as f32;

                        let src_x = norm_x * slice_width as f32 - 0.5;
                        let src_y = norm_y * slice_height as f32 - 0.5;

                        let src_x = src_x.max(0.0).min((slice_width - 1) as f32);
                        let src_y = src_y.max(0.0).min((slice_height - 1) as f32);

                        let value = Interpolator::bilinear_interpolate(slice, src_y, src_x);
                        Volume::normalize_to_u8(value)
                    })
                    .collect::<Vec<u8>>()
            })
            .flatten()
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
        let image = Volume::slice_to_image(&slice).unwrap();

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
        let data: Array3<u16> =
            Array3::from_shape_fn((6, 11, 13), |(z, y, x)| ((z * 997 + y * 31 + x * 7) % 65536) as u16);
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

            let simd = volume.interpolate_slice(&slice, width, height);
            let scalar = interpolate_slice_scalar(&slice, width, height);

            assert_eq!(simd.len(), (width * height) as usize);
            assert_eq!(simd, scalar, "SIMD/scalar mismatch");
        }
    }
}
