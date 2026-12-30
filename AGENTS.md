# dicom-volume — agent notes

## Rust toolchain

- **Edition 2024** — requires Rust 1.85+. Verify with `rustc --version` if build fails.
- Standard `cargo build` / `cargo test` — no special commands or task runner.
- Async API (`get_image_from_axis`, `GpuInterpolator::try_new`) — callers provide a tokio runtime (see the doctest in `src/lib.rs`).
- CI (`.github/workflows/ci.yml`) runs fmt, clippy `-D warnings`, test.

## Architecture

Library crate (`cdylib` + `rlib`) plus a cargo example. No binary, no workspace.

### Public API paths (not re-exported at crate root)

| Type | Path |
|---|---|
| `VolumeLoader` | `dicom_volume::volume_loader::VolumeLoader` |
| `Volume` | `dicom_volume::volume::Volume` |
| `GpuInterpolator` | `dicom_volume::gpu_interpolator::GpuInterpolator` |
| `Orientation` | `dicom_volume::enums::Orientation` |
| `Interpolation` | `dicom_volume::enums::Interpolation` |
| `SortBy` | `dicom_volume::enums::SortBy` |

`Volume::get_image_from_axis(index, orientation, interpolation, window, Option<&GpuInterpolator>)` is `async`; pass `Some(&gpu)` to interpolate on the GPU, `None` for the CPU (rayon) path. `window: Option<(center, width)>` is a VOI window in rescaled (HU) units — `None` auto-applies `default_window` (with the +32768 offset when `signed`), falling back to full-range normalize. Windowing is fused into the SIMD lerp and the GPU shader (`WindowTransform`, crate-private in `volume.rs`) and must run *before* the u8 conversion. `Volume::get_u16_slice_from_axis(...)` returns raw (unwindowed, unnormalized) interpolated `Array2<u16>` data. `Volume::get_images_from_axis(indices, orientation, interpolation, window, Option<&GpuInterpolator>)` is the batched variant: on the GPU path it dispatches up to `MAX_BATCH` (64, reduced for very large slices to stay under the adapter's `max_buffer_size`) slices per submission with a single read-back; invalid indices yield `None` at their position. `Interpolation::None` returns the raw unresampled slice in both the u8 and u16 flavors.

### Mod structure

| File | Role |
|---|---|
| `src/lib.rs` | Crate root, re-exports submodules, crate docs |
| `src/volume_loader.rs` | `VolumeLoader` — reads `.dcm` files from paths/dirs or from `FileDicomObject` slices |
| `src/volume.rs` | `Volume` — holds `Array3<u16>` data, extracts slices along axial/coronal/sagittal axes |
| `src/enums.rs` | `Orientation`, `Interpolation`, `SortBy` |
| `src/interpolator.rs` | `Interpolator` (crate-private) — isotropic dimension calc + scalar bilinear interpolation (reference for the SIMD path) |
| `src/simd.rs` | SIMD (crate-private, `wide::f32x8`) row lerp with selectable output stage (full-range u8 normalize / fused VOI window / raw u16) — each bit-identical to its scalar reference |
| `src/gpu_interpolator.rs` | `GpuInterpolator` — wgpu compute-shader interpolation; `try_new` (adapter may be absent), batched `extract_slices`/`extract_slices_u16` |
| `src/shaders/volume_slice_f16.wgsl` | WGSL compute shader (f16 texture samples, `output_base` uniform for batched dispatch), `include_str!`-ed by `gpu_interpolator.rs` |
| `examples/bench_slices.rs` | CPU vs GPU timing bench, writes `result_cpu.png` / `result_gpu.png` |
| `examples/break_even.rs` | CPU vs GPU break-even measurement over batch sizes (linear fit) |
| `examples/cold_break_even.rs` | Cold-process break-even, counting upload + first-call init (`-- <N>`) |
| `examples/cold_start.rs` | Cold vs warmed first-extraction cost |
| `examples/inspect.rs` | Prints a series' sort tags, spacing, dimensions before loading |
| `examples/mid_slices.rs` | Renders mid-coronal/sagittal via GPU and CPU to PNG |
| `PERFORMANCE.md` | Benchmark history (which change bought what), why sagittal is memory-bound, optimization ideas |

### Volume data layout

`Volume.data` is `ndarray::Array3<u16>` with dimensions `(depth, height, width)` i.e. `(z, y, x)`. The `dim()` method returns `(z, y, x)`.

- `Volume.signed` — true when samples were stored signed (`PixelRepresentation` = 1, typical CT). Signed samples are stored shifted by **+32768** so they fit u16: true HU values are volume values minus 32768.
- `Volume.default_window` — `Option<(center, width)>` from `WindowCenter`/`WindowWidth`, in rescaled units (HU for CT), usable directly (plus the +32768 offset when `signed`). Applied automatically by `get_image_from_axis` when its `window` argument is `None`.

### GPU pipeline

wgpu 27: volume uploaded once as a 3D `R16Float` texture with a linear-filtering sampler (f16 shader variant); slice interpolation runs as a compute shader (workgroup size 8), results copied back via staging buffer. `GpuInterpolator::try_new(&volume.data)` returns `None` without an adapter (the deprecated `new` panics); spacing is no longer a parameter. The shader has three output modes selected via a `mode` uniform: 0 = full-range u8, 1 = windowed u8 (`window_lo`/`window_scale` uniforms), 2 = raw u16 (one value per `u32`, truncated on readback). Batching (`extract_slices`/`extract_slices_u16`, `MAX_BATCH` = 64 slices per submission) uses one uniform block per slice addressed via the bind group's dynamic offset plus the shader's `output_base` uniform, with a single staging-buffer read-back per batch. Windowed GPU output inherits the f16 texture precision: per-pixel error up to ~2⁻¹¹ of the value scaled by the window — `tests/gpu_cpu_parity.rs` bounds it window-aware.

### DICOM assumptions (hard-coded in `VolumeLoader`)

- Axial data only — interpolation only applied for Coronal/Sagittal slices
- No multiframe — always decodes frame 0
- All files from same Series Instance UID and Acquisition Number (not validated)
- Spacing read from `PixelSpacing` (x, y) and `SliceThickness` (z)
- Modality rescale (slope/intercept) **is applied** during decode; VOI LUT is `Identity` — no windowing baked into the volume (that's the consumer's job, e.g. Cornerstone3D)
- Signed series decode as i32 and shift +32768 into u16 (clamped to i16 range) so MPR resampling stays consistent

## Testing

32 unit tests + 3 GPU/CPU parity integration tests (`tests/gpu_cpu_parity.rs`, skipped without a wgpu adapter; prefers `dicom/`, falls back to a synthetic volume) + 2 GPU batch tests (`tests/gpu_batch.rs`, also adapter-skipped: batched output matches single-slice GPU bit-for-bit and stays near the CPU reference; large ~150 MiB upload volume) + 1 doctest. CI runs `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test`. Loading is parallel (rayon) and skipped DICOM objects are reported on stderr. `volume_loader` tests build synthetic `FileDicomObject<InMemDicomObject>`s in memory (`synthetic_object` helper in `src/volume_loader.rs`) — no `.dcm` files required. `volume::tests::simd_interpolation_matches_scalar_reference`, `simd_normalize_matches_scalar_reference`, `windowed_simd_interpolation_matches_scalar_reference`, `u16_interpolation_matches_scalar_reference` and `windowed_axial_image_matches_scalar_reference` check every SIMD output stage against its scalar reference bit-for-bit; `windowed_image_applies_default_window_end_to_end` covers the auto-window fallback with the signed offset.

Gotcha: `to_multi_float32` does **not** split a single `Str` on `\`; multi-valued elements (e.g. `PixelSpacing`, multi-window `WindowCenter`) must be constructed as `PrimitiveValue::Strs([...])` with one entry per value. (Real files are unaffected — the parser splits them.)

## Known issues

- No formatting/lint config (`rustfmt`, `clippy` use defaults, but CI enforces them).

## Test data

267 DICOM test files live in `dicom/` (gitignored). The `dicom/excluded/` subdirectory is empty. These are real `.dcm` files, not synthetic — available locally but not pushed to the repo.
