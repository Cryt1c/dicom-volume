//! GPU vs CPU slice-extraction parity test.
//!
//! Renders the same slices through `GpuInterpolator` (wgpu compute shader,
//! f16 texture sampling) and the CPU (rayon/SIMD f32) path and checks that
//! both produce (nearly) identical output — for all three output modes:
//! the default image path (auto window or full-range), an explicit VOI
//! window, and the raw 16-bit path.
//!
//! The GPU path samples an `R16Float` texture, so results can differ from the
//! f32 CPU interpolation by rounding; we allow a per-pixel tolerance instead
//! of demanding bit-identity. The raw u16 comparison gets a wider
//! tolerance: f16 keeps ~11 bits of mantissa, so a value near the top of
//! the u16 range carries an absolute error of up to ~32 (plus one more
//! rounding from the interpolated blend) — still tight enough to catch
//! orientation/index/scale bugs.
//!
//! Skipped silently on machines without a usable wgpu adapter (e.g. headless
//! CI without Vulkan/LLVM drivers) — the test then logs one line and passes.

use std::path::PathBuf;

use dicom_volume::{
    enums::{Interpolation, Orientation, SortBy},
    gpu_interpolator::GpuInterpolator,
    volume::Volume,
    volume_loader::VolumeLoader,
};

const MAX_PER_PIXEL_DIFF: u8 = 2;
const MAX_U16_PER_PIXEL_DIFF: u16 = 64;

fn load_volume() -> Volume {
    // Prefer the real test data, fall back to a synthetic volume with
    // awkward (non-multiple-of-8) output widths and anisotropic spacing.
    match VolumeLoader::load_from_directory(PathBuf::from("dicom"), SortBy::InstanceNumber) {
        Ok(volume) => volume,
        Err(_) => {
            eprintln!("dicom/ not found, using synthetic volume");
            let data: ndarray::Array3<u16> =
                ndarray::Array3::from_shape_fn((6, 11, 13), |(z, y, x)| {
                    ((z * 997 + y * 31 + x * 7) % 65536) as u16
                });
            Volume::new(data, (0.5, 0.7, 2.0))
        }
    }
}

fn cases(volume: &Volume) -> [(Orientation, usize); 3] {
    let (z, y, x) = volume.dim();
    [
        (Orientation::Coronal, y / 2),
        (Orientation::Sagittal, x / 2),
        (Orientation::Axial, z / 2),
    ]
}

#[tokio::test]
async fn gpu_and_cpu_slices_match() {
    // Skip if no GPU adapter is available: GpuInterpolator::new panics in
    // that case, so probe first.
    let adapter_available = wgpu::Instance::new(&wgpu::InstanceDescriptor::default())
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .is_ok();
    if !adapter_available {
        eprintln!("skipping: no wgpu adapter available");
        return;
    }

    let volume = load_volume();
    let gpu = GpuInterpolator::try_new(&volume.data)
        .await
        .expect("adapter probe passed but interpolator creation failed");

    // Per-pixel tolerance. The GPU samples the volume through an f16
    // texture (~2^-11 relative error, worst case doubled by the filtered
    // blend), and a narrow VOI window magnifies that error by the window
    // scale (u8 per volume unit). The bound is therefore derived from the
    // window actually in effect: a volume value reconstructible from a
    // pixel `p` is `lo + p / scale`, so the f16 error maps to at most
    // `(lo * scale + p) / 1024` u8 levels, plus the base tolerance. For
    // the full-range fallback (no declared window) this collapses to
    // roughly the classic bound of 2.
    let (center, width) = match volume.default_window {
        // Mirror `Volume::resolved_window` (private): +32768 for signed.
        Some((center, width)) => (
            if volume.signed {
                center + 32_768.0
            } else {
                center
            },
            width.max(1.0),
        ),
        // Full-range equivalent: the whole u16 range as one window.
        None => (0.0, 65_536.0),
    };
    let window_scale = 255.0 / (width - 1.0).max(1.0);
    let lo = center - 0.5 - (width - 1.0) / 2.0;
    let base = lo * window_scale;

    for (orientation, index) in cases(&volume) {
        // Default image path — resolves to the series' VOI window when
        // the data declares one, full-range otherwise. Both sides get the
        // same window, so they must still agree within the bound above.
        let gpu_image = volume
            .get_image_from_axis(index, orientation, Interpolation::Linear, None, Some(&gpu))
            .await
            .expect("gpu slice");
        let cpu_image = volume
            .get_image_from_axis(index, orientation, Interpolation::Linear, None, None)
            .await
            .expect("cpu slice");

        assert_eq!(
            gpu_image.dimensions(),
            cpu_image.dimensions(),
            "{orientation:?} output dimensions differ"
        );

        let mut max_diff = 0u8;
        let mut mismatched = 0usize;
        for (g, c) in gpu_image.pixels().zip(cpu_image.pixels()) {
            let diff = g.0[0].abs_diff(c.0[0]);
            max_diff = max_diff.max(diff);
            let bound = (base + c.0[0] as f32) / 1024.0 + MAX_PER_PIXEL_DIFF as f32;
            if diff as f32 > bound {
                mismatched += 1;
            }
        }
        assert_eq!(
            mismatched, 0,
            "{orientation:?}: {mismatched} pixels exceed the window-aware gpu/cpu bound (max diff {max_diff})"
        );
        println!("{orientation:?}: max gpu/cpu diff {max_diff}");
    }
}

#[tokio::test]
async fn gpu_and_cpu_windowed_slices_match() {
    let adapter_available = wgpu::Instance::new(&wgpu::InstanceDescriptor::default())
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .is_ok();
    if !adapter_available {
        eprintln!("skipping: no wgpu adapter available");
        return;
    }

    let volume = load_volume();
    let gpu = GpuInterpolator::try_new(&volume.data)
        .await
        .expect("adapter probe passed but interpolator creation failed");

    // Explicit window spanning the middle of the value range, so pixels
    // land in all three regions (below, inside, above the window).
    let (vmin, vmax) = {
        let mut min = u16::MAX;
        let mut max = u16::MIN;
        for &v in volume.data.iter() {
            min = min.min(v);
            max = max.max(v);
        }
        (min, max)
    };
    let center = (vmin + vmax) as f32 / 2.0;
    let width = (vmax - vmin) as f32 * 0.8;

    for (orientation, index) in cases(&volume) {
        let gpu_image = volume
            .get_image_from_axis(
                index,
                orientation,
                Interpolation::Linear,
                Some((center, width)),
                Some(&gpu),
            )
            .await
            .expect("gpu slice");
        let cpu_image = volume
            .get_image_from_axis(
                index,
                orientation,
                Interpolation::Linear,
                Some((center, width)),
                None,
            )
            .await
            .expect("cpu slice");

        assert_eq!(gpu_image.dimensions(), cpu_image.dimensions());

        let mut max_diff = 0u8;
        let mut mismatched = 0usize;
        for (g, c) in gpu_image.pixels().zip(cpu_image.pixels()) {
            let diff = g.0[0].abs_diff(c.0[0]);
            max_diff = max_diff.max(diff);
            if diff > MAX_PER_PIXEL_DIFF {
                mismatched += 1;
            }
        }
        assert_eq!(
            mismatched, 0,
            "{orientation:?}: {mismatched} windowed pixels differ by more than {MAX_PER_PIXEL_DIFF} (max diff {max_diff})"
        );
        println!("{orientation:?}: max gpu/cpu windowed diff {max_diff}");
    }
}

#[tokio::test]
async fn gpu_and_cpu_raw_u16_slices_match() {
    let adapter_available = wgpu::Instance::new(&wgpu::InstanceDescriptor::default())
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .is_ok();
    if !adapter_available {
        eprintln!("skipping: no wgpu adapter available");
        return;
    }

    let volume = load_volume();
    let gpu = GpuInterpolator::try_new(&volume.data)
        .await
        .expect("adapter probe passed but interpolator creation failed");

    for (orientation, index) in cases(&volume) {
        let gpu_slice = volume
            .get_u16_slice_from_axis(index, orientation, Interpolation::Linear, Some(&gpu))
            .await
            .expect("gpu slice");
        let cpu_slice = volume
            .get_u16_slice_from_axis(index, orientation, Interpolation::Linear, None)
            .await
            .expect("cpu slice");

        assert_eq!(gpu_slice.dim(), cpu_slice.dim());
        assert_eq!(gpu_slice.strides(), cpu_slice.strides());

        let mut max_diff = 0u16;
        let mut mismatched = 0usize;
        for (g, c) in gpu_slice.iter().zip(cpu_slice.iter()) {
            let diff = g.abs_diff(*c);
            max_diff = max_diff.max(diff);
            if diff > MAX_U16_PER_PIXEL_DIFF {
                mismatched += 1;
            }
        }
        assert_eq!(
            mismatched, 0,
            "{orientation:?}: {mismatched} raw-u16 pixels differ by more than {MAX_U16_PER_PIXEL_DIFF} (max diff {max_diff})"
        );
        println!("{orientation:?}: max gpu/cpu raw-u16 diff {max_diff}");
    }
}
