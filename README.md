# dicom-volume

[![Crates.io](https://img.shields.io/crates/v/dicom-volume.svg)](https://crates.io/crates/dicom-volume)
[![Docs.rs](https://docs.rs/dicom-volume/badge.svg)](https://docs.rs/dicom-volume)

A high-level API for handling multiple DICOM files as volumes.

Part of the [dicom-rs](https://github.com/Enet4/dicom-rs) ecosystem: `dicom-volume` reads a
series of `.dcm` files into a 3D volume and extracts slices along the three medical axes —
**Axial**, **Coronal**, and **Sagittal** — with optional bilinear interpolation to preserve
aspect ratios. Slicing runs on the CPU (SIMD + rayon) or the GPU (wgpu compute shader).

> **Requires Rust 1.85+** (Edition 2024).

## Features

- **Parallel loading** — `.dcm` files are read and decoded with rayon.
- **Aspect-ratio-preserving interpolation** — coronal and sagittal slices are resampled with
  bilinear interpolation so anisotropic slice spacing doesn't distort the image.
- **Two output flavors:**
  - `Volume::get_image_from_axis` — grayscale u8 images with a DICOM linear VOI window fused
    into the pipeline. Pass a `(center, width)` in rescaled units (HU for CT) or `None` to
    auto-apply the series' `WindowCenter`/`WindowWidth` (falling back to full-range).
  - `Volume::get_u16_slice_from_axis` — raw 16-bit values, no windowing or normalization,
    for ML pipelines or interactive windowing.
- **GPU path** — wgpu compute-shader interpolation from an f16 3D texture;
  `get_images_from_axis` / `extract_slices` dispatch up to 64 slices per GPU
  submission (fewer for very large slices, bounded by the adapter's buffer
  limit) with a single read-back, which is where the GPU pulls ahead of
  the CPU (see [Performance](#performance)). `GpuInterpolator::try_new`
  returns `None` on machines without a suitable adapter.
- **Tested bit-parity** — every SIMD output stage is checked against its scalar reference
  bit-for-bit; GPU output is bounded window-aware against the CPU.

## Quick start

```toml
[dependencies]
dicom-volume = "0.3.0"
tokio = { version = "1", features = ["rt"] }
```

Read all DICOM files from a directory, then render the center sagittal slice:

```rust
use dicom_volume::{
    enums::{Interpolation, Orientation, SortBy},
    volume_loader::VolumeLoader,
};
use std::path::PathBuf;

tokio::runtime::Builder::new_current_thread()
    .enable_all()
    .build()
    .unwrap()
    .block_on(async {
        let volume = VolumeLoader::load_from_directory(
            &PathBuf::from("dicom"),
            SortBy::InstanceNumber,
        )
        .expect("should have loaded files from directory");

        let image = volume
            .get_image_from_axis(
                volume.dim().2 / 2,
                Orientation::Sagittal,
                Interpolation::Linear,
                None, // None -> the series' WindowCenter/WindowWidth, or full range
                None, // None -> CPU path
            )
            .await
            .expect("should have returned image at center of volume");

        image.save("result.png").unwrap();
    });
```

Loading is also available from in-memory objects or explicit file paths:
`VolumeLoader::load_from_dicom_objects` / `VolumeLoader::load_from_file_paths`.

### GPU path

Upload the volume once, then pass the interpolator to each extraction:

```rust
use dicom_volume::gpu_interpolator::GpuInterpolator;

// assuming `volume` was loaded as above, inside the same async block
let gpu = GpuInterpolator::try_new(&volume.data)
    .await
    .expect("no GPU adapter");
let image = volume
    .get_image_from_axis(
        100,
        dicom_volume::enums::Orientation::Coronal,
        dicom_volume::enums::Interpolation::Linear,
        Some((40.0, 400.0)), // HU window: center 40, width 400
        Some(&gpu),
    )
    .await;
```

To render many slices at once, use `volume.get_images_from_axis(&indices, ...)` —
on the GPU path all slices share one submission and read-back, amortizing the
fixed per-call cost that dominates single-slice dispatches. `cargo run
--release --example break_even` prints the measured CPU/GPU crossover for
your machine.

`get_image_from_axis` and `get_u16_slice_from_axis` are `async` regardless of the chosen
path (the CPU path resolves immediately); callers provide a tokio runtime.

### Raw 16-bit slices (ML pipelines)

`get_u16_slice_from_axis` returns an `ndarray::Array2<u16>` with the modality-rescaled
samples exactly as stored — no windowing, no normalization:

```rust
let slice = volume
    .get_u16_slice_from_axis(42, dicom_volume::enums::Orientation::Coronal,
        dicom_volume::enums::Interpolation::Linear, None)
    .await
    .unwrap();
```

A window change on raw data needs no re-extraction — window it yourself, or call
`get_image_from_axis` when you want a ready-to-display u8 image.

## Data layout for ML consumers

- `Volume.data` is an `ndarray::Array3<u16>` with dimensions **`(z, y, x)`** (depth, height,
  width); `Volume::dim()` returns the same order.
- Modality rescale (slope/intercept) **is applied** during decode. VOI LUT is `Identity` —
  no windowing is baked into the volume; windowing is the consumer's job.
- **Signed series** (CT, `PixelRepresentation = 1`) are stored shifted by **+32768** so they
  fit u16: true Hounsfield units are `volume_value - 32768`. `Volume::signed` tells you
  whether a series is signed, and the windowing path handles the offset internally.

## GPU requirements

- wgpu 27; the volume is uploaded as an `R16Float` 3D texture, so the adapter must support
  f16 textures with linear filtering.
- The GPU/CPU parity integration tests are **skipped automatically** when no wgpu adapter is
  available (CI/headless machines), falling back to a synthetic volume otherwise.
- **Precision:** the f16 texture introduces ~2⁻¹¹ relative error, which narrow windows
  magnify — a 400-wide CT window shows up to ~13 of 255 u8 levels of GPU-vs-CPU difference.
  `tests/gpu_cpu_parity.rs` bounds this window-aware. If you need bit-exact output, use the
  CPU path.

## Performance

Measured with `cargo run --release --example bench_slices` on a 267-file CT series
(512×512 in-plane, anisotropic spacing); min/avg over 20 runs on AC power:

| Path | Coronal | Sagittal | Axial |
|---|---|---|---|
| CPU | ~2.4 ms | ~4.3 ms | ~0.3 ms |
| GPU (single slice) | ~4.5 ms | ~4.8 ms | — |

Headlines:

- SIMD row lerp (`wide::f32x8`) + contiguous staging for sagittal made the CPU path
  **~11× faster** than the scalar baseline — it now beats a single-slice GPU dispatch on
  every orientation.
- The GPU pays a fixed submit/poll/map overhead per call; a single 512×512
  dispatch is too small to amortize it, but the batched path
  (`get_images_from_axis`, up to 64 slices per submission) pays that cost
  once for the whole batch — `cargo run --release --example break_even`
  measures the crossover on your machine.
- Sagittal is memory-bound on the CPU (1 KB stride per voxel in `(z, y, x)` layout);
  staging copies the plane contiguously first, which bought ~3.9×.
- Numbers shift 2–3× on battery power; treat absolutes as approximate, relatives as stable.

Full history, methodology, and optimization ideas: [PERFORMANCE.md](PERFORMANCE.md).

## Caveats / DICOM assumptions

The loader hard-codes the following contract — files not matching it are not rejected but
will produce wrong results:

- **Axial data only.** Interpolation is applied only for coronal/sagittal slices.
- **No multiframe.** Always frame 0 is decoded.
- **Single series/acquisition.** All files are assumed to share the same Series Instance UID
  and Acquisition Number (not validated).
- **Spacing** is read from `PixelSpacing` (x, y) and `SliceThickness` (z).
- **No VOI LUT baked in** — windowing is the consumer's job (see above).

## Testing

31 unit tests (SIMD stages checked bit-for-bit against scalar references, synthetic
`FileDicomObject`s — no `.dcm` files required) + 3 GPU/CPU parity integration tests
(skipped without a wgpu adapter; prefer `dicom/`, fall back to a synthetic volume) +
2 GPU batch tests (batched output bit-identical to single-slice GPU) + 1 doctest.
CI runs fmt, clippy `-D warnings`, and the test suite on every PR. Run locally with
`cargo test`.

## Roadmap

- Trilinear interpolation
- Cubic interpolation
- Caching of images
- Keep batched results on the GPU for interactive rendering (see
  [PERFORMANCE.md](PERFORMANCE.md))

## License

Apache-2.0. Contributions are highly welcome!
