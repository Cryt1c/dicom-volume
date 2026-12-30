# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — 0.3.0

Changes relative to the published [0.2.1](#021---2026-11-27).

### Breaking changes

- **No VOI windowing is baked into the volume anymore.** Pixel data is
  decoded with `VoiLutOption::Identity` instead of `First`: volumes hold
  the modality-rescaled values, and windowing is the consumer's job (e.g.
  Cornerstone3D). The DICOM `WindowCenter`/`WindowWidth` are exposed as
  the new [`Volume::default_window`] `(center, width)` in rescaled units
  instead. This also fixes slice-to-slice inconsistencies caused by
  per-file windowing, which showed up as artifacts in resampled MPR planes.
- **`GpuInterpolator::new` no longer takes a `spacing` argument** — it was
  stored but never used; the call is now `GpuInterpolator::new(&volume.data)`.
- **`tokio` and `web-time` are dev-dependencies now.** The library itself
  is executor-agnostic; consumers that used the crate's `tokio` re-export
  implicitly must add their own `tokio` dependency.
- **No `dicom-volume` binary target anymore.** The demo driver was removed;
  `examples/bench_slices.rs` covers the same ground. The `benches/slices.rs`
  bench harness was dropped in the merge as well; the timing methodology
  lives on in the examples and `PERFORMANCE.md`.

### Added

- **Signed CT support.** Series with `PixelRepresentation` = 1 (typical CT)
  are decoded as `i32` and shifted by +32768 to fit the `u16` element type:
  true Hounsfield units are the stored values minus 32768. The new
  [`Volume::signed`] flag tells consumers when that offset applies.
  Previously such series failed the `u16` decode and their slices were
  silently dropped.
- [`Volume::default_window`]: the default VOI window `(center, width)` from
  `WindowCenter`/`WindowWidth`, in rescaled units (HU for CT), usable
  directly (plus the +32768 offset when `signed`). `None` when the series
  declares no window.
- **Batched GPU extraction, ported to the f16 pipeline.**
  [`Volume::get_images_from_axis`] and
  `GpuInterpolator::extract_slices`/`extract_slices_u16` dispatch up to 64
  slices per GPU submission with a single read-back, amortizing the fixed
  submit/poll/map cost that dominates single-slice dispatches (see
  `PERFORMANCE.md`; `examples/break_even` measures the crossover).
- `GpuInterpolator::try_new` returns `None` when no GPU adapter is
  available; the panicking `new` is deprecated.
- Parallel volume loading: `.dcm` files are opened and decoded with rayon
  (`load_from_file_paths` reads files in parallel, `par_iter` decode), and
  skipped objects are reported instead of silently dropped.
- `Volume::get_image_from_axis` returns `None` for unsupported
  argument combinations instead of panicking via `unreachable!()`.
- `Interpolation` is now `Copy`.
- CI workflow (fmt, clippy `-D warnings`, test) and the
  `break_even`/`cold_break_even`/`cold_start`/`inspect` examples.
- `tests/gpu_batch.rs`: batched GPU output matches the single-slice path
  exactly and stays close to the CPU reference; a ~150 MiB upload volume
  matches too.
- Unit tests for the loader, using in-memory synthetic DICOM objects
  (signed decode, modality rescale, clamping, window extraction).

### Fixed

- `Volume::get_image_from_axis` with `Interpolation::None` now returns the
  raw (unresampled) slice for Coronal/Sagittal as documented, instead of
  `None` (previously a panic via `unreachable!()`); the u8 flavor now
  matches `get_u16_slice_from_axis`. Covered by
  `interpolation_none_returns_raw_slice_for_all_orientations`.
- The batched GPU path reduces its batch size when a full `MAX_BATCH` of
  very large slices would exceed the adapter's `max_buffer_size` (256 MiB
  by default), instead of failing wgpu buffer validation.
- SIMD (`wide::f32x8`) CPU interpolation: Coronal/Sagittal slices rendered
  with a vectorized row lerp instead of per-pixel scalar code, and
  strided (sagittal) views staged into a contiguous copy before the lerp.
  Output is bit-identical to the previous scalar path (verified by parity
  tests). Benchmarks (`examples/bench_slices`, release, 267-file CT series,
  avg of 20 runs): Coronal 13.4 ms → ~1.2 ms, Sagittal 21.9 ms → ~2.5 ms —
  the CPU path now beats the single-slice GPU path on every orientation.
  See `PERFORMANCE.md` for the full history and analysis.
- SIMD (`wide::f32x8`) slice-to-image normalization for the raw
  (non-interpolated) path, used by axial cuts: 0.8 ms → 0.3 ms (~2.5×) per
  512×512 axial slice. Also bit-identical to the scalar path (parity test).
- This changelog.

Detailed benchmarks and the optimization roadmap live in
[`PERFORMANCE.md`](PERFORMANCE.md).

[`Volume::signed`]: https://docs.rs/dicom-volume/latest/dicom_volume/volume/struct.Volume.html#structfield.signed
[`Volume::default_window`]: https://docs.rs/dicom-volume/latest/dicom_volume/volume/struct.Volume.html#structfield.default_window
[`Volume::get_images_from_axis`]: https://docs.rs/dicom-volume/latest/dicom_volume/volume/struct.Volume.html#method.get_images_from_axis

## [0.2.1] - 2026-11-27

Maintenance release of the GPU version.

## [0.2.0] - 2026-11-27

- GPU slice interpolation via wgpu: `GpuInterpolator` uploads the volume
  once as a 3D texture and extracts interpolated slices with a compute
  shader.
- `Volume::data` changed from `Array3<f32>` to `Array3<u16>`.
- `Volume::get_image_from_axis` became `async` and selects the backend via
  an `Option<&GpuInterpolator>` argument.
- `Interpolation::Bilinear(Processor)` replaced by `Interpolation::Linear`.
- Batched extraction: `Volume::get_images_from_axis` /
  `GpuInterpolator::extract_slices` amortize the GPU round-trip.
- Parallel volume loading with rayon.

## [0.1.3] and earlier

See the [GitHub releases](https://github.com/Cryt1c/dicom-volume/releases).
