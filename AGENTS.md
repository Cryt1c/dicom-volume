# dicom-volume — agent notes

## Rust toolchain

- **Edition 2024** — requires Rust 1.85+. Verify with `rustc --version` if build fails.
- Standard `cargo build` / `cargo test` — no special commands or task runner.
- Async API (`get_image_from_axis`, `GpuInterpolator::new`) — callers provide a tokio runtime (see the doctest in `src/lib.rs`).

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

`Volume::get_image_from_axis(index, orientation, interpolation, Option<&GpuInterpolator>)` is `async`; pass `Some(&gpu)` to interpolate on the GPU, `None` for the CPU (rayon) path.

### Mod structure

| File | Role |
|---|---|
| `src/lib.rs` | Crate root, re-exports submodules, crate docs |
| `src/volume_loader.rs` | `VolumeLoader` — reads `.dcm` files from paths/dirs or from `FileDicomObject` slices |
| `src/volume.rs` | `Volume` — holds `Array3<u16>` data, extracts slices along axial/coronal/sagittal axes |
| `src/enums.rs` | `Orientation`, `Interpolation`, `SortBy` |
| `src/interpolator.rs` | `Interpolator` (crate-private) — isotropic dimension calc + scalar bilinear interpolation (reference for the SIMD path) |
| `src/simd.rs` | SIMD (crate-private, `wide::f32x8`) row lerp + u16→u8 normalization — bit-identical to the scalar reference |
| `src/gpu_interpolator.rs` | `GpuInterpolator` — wgpu compute-shader interpolation |
| `src/shaders/volume_slice_f16.wgsl` | WGSL compute shader (f16 texture samples), `include_str!`-ed by `gpu_interpolator.rs` |
| `examples/bench_slices.rs` | CPU vs GPU timing bench, writes `result_cpu.png` / `result_gpu.png` |
| `PERFORMANCE.md` | Benchmark history (which change bought what), why sagittal is memory-bound, optimization ideas |

### Volume data layout

`Volume.data` is `ndarray::Array3<u16>` with dimensions `(depth, height, width)` i.e. `(z, y, x)`. The `dim()` method returns `(z, y, x)`.

- `Volume.signed` — true when samples were stored signed (`PixelRepresentation` = 1, typical CT). Signed samples are stored shifted by **+32768** so they fit u16: true HU values are volume values minus 32768.
- `Volume.default_window` — `Option<(center, width)>` from `WindowCenter`/`WindowWidth`, in rescaled units (HU for CT), usable directly (plus the +32768 offset when `signed`).

### GPU pipeline

wgpu 27: volume uploaded once as a 3D `R16Float` texture with a linear-filtering sampler (f16 shader variant); slice interpolation runs as a compute shader (workgroup size 8), results copied back via staging buffer. `GpuInterpolator::new(&volume.data)` — spacing is no longer a parameter.

### DICOM assumptions (hard-coded in `VolumeLoader`)

- Axial data only — interpolation only applied for Coronal/Sagittal slices
- No multiframe — always decodes frame 0
- All files from same Series Instance UID and Acquisition Number (not validated)
- Spacing read from `PixelSpacing` (x, y) and `SliceThickness` (z)
- Modality rescale (slope/intercept) **is applied** during decode; VOI LUT is `Identity` — no windowing baked into the volume (that's the consumer's job, e.g. Cornerstone3D)
- Signed series decode as i32 and shift +32768 into u16 (clamped to i16 range) so MPR resampling stays consistent

## Testing

25 unit tests + 1 doctest. `volume_loader` tests build synthetic `FileDicomObject<InMemDicomObject>`s in memory (`synthetic_object` helper in `src/volume_loader.rs`) — no `.dcm` files required. `volume::tests::simd_interpolation_matches_scalar_reference` and `volume::tests::simd_normalize_matches_scalar_reference` check both SIMD paths against the scalar reference bit-for-bit.

Gotcha: `to_multi_float32` does **not** split a single `Str` on `\`; multi-valued elements (e.g. `PixelSpacing`, multi-window `WindowCenter`) must be constructed as `PrimitiveValue::Strs([...])` with one entry per value. (Real files are unaffected — the parser splits them.)

## Known issues

- No CI, no formatting/lint config (`rustfmt`, `clippy` use defaults).

## Test data

267 DICOM test files live in `dicom/` (gitignored). The `dicom/excluded/` subdirectory is empty. These are real `.dcm` files, not synthetic — available locally but not pushed to the repo.
