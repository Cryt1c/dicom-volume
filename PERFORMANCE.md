# Performance notes

All timings below come from `cargo run --release --example bench_slices` on a
267-file CT series (512×512 in-plane, anisotropic slice spacing), 20 runs
after warm-up, min/avg/max in microseconds, **measured on AC power with an
otherwise mostly idle machine**. Run-to-run variance is sizable (especially
for the GPU path, which is dominated by fixed queue/map overhead), so treat
the averages as approximate.

**Comparability caveat:** these numbers are meaningless unless conditions
match. On battery power (governor caps frequency, no turbo) all paths run
2–3× slower and the sagittal path — memory-latency-bound — degrades the
most; background load (browser, terminal) amplifies this further. The
relative effect of each optimization is stable (e.g. strided vs staged
sagittal lerp stays ~3×), only the absolute values shift.

## Improvement history

| Change | Path | Before | After | Improvement |
|---|---|---|---|---|
| SIMD interpolation (`wide::f32x8` row lerp, `src/simd.rs`) | Coronal CPU | 13 359 µs | 2 888 µs | **~4.6×** |
| SIMD interpolation | Sagittal CPU | 21 850 µs | 9 604 µs | **~2.3×** |
| Contiguous staging for strided views | Sagittal CPU | 9 604 µs | 2 459 µs | **~3.9×** |
| SIMD normalization (`simd::normalize_row`) | Axial CPU | 799 µs | 314 µs | **~2.5×** |

Combined vs the pre-SIMD scalar baseline: coronal 13.4 ms → ~1.2 ms
(**~11×**), sagittal 21.9 ms → ~2.5 ms (**~9×**), axial 0.8 ms → 0.3 ms
(**~2.5×**). The CPU path now beats the single-slice GPU path on every
orientation.

Milestones in context:

- **0.2.0 (GPU path)** made the GPU ~2× faster than the then-scalar CPU
  (coronal: 13.4 ms CPU vs 6.6 ms GPU).
- **SIMD interpolation** flipped that for coronal: a single 512×512 slice is
  too small to amortize the GPU's fixed submit/poll/map overhead.
- **Sagittal staging** (see below) closed the last gap: the GPU now only
  makes sense when batching many slices per submission.

## Windowing

Since the windowing feature, the default u8 path applies a VOI window
(`get_image_from_axis`'s `window` parameter; `None` → the series'
`WindowCenter`/`WindowWidth`, or full-range when none is declared). The
window is a single affine map fused into the existing SIMD lerp/normalize
and the GPU shader — same gathers, same passes, only the output-stage
constants change — so the per-slice cost profile is unchanged. One sample
run on the windowed default path (20 runs, same 267-file volume):
coronal CPU 1743/2427/4312 µs, sagittal CPU 3597/4278/5176 µs, coronal
GPU 3135/4493/6084 µs, sagittal GPU 3732/4750/5881 µs (min/avg/max).
Absolute values are ~2× the historical table — machine state was not
verified (see the AC-power caveat above) — but the relative picture is
unchanged: the CPU path still beats a single-slice GPU dispatch on every
orientation, and windowing costs nothing measurable on top of the lerp.

One precision consequence: the GPU's f16 texture error (~2⁻¹¹ relative,
~±16 volume units near the top of the u16 range) is *magnified* by
narrow windows (~255/(width-1) u8 levels per unit). Full-range output
hid it (<1 level); a 400-wide CT window shows up to ~13 levels of
GPU-vs-CPU difference. `tests/gpu_cpu_parity.rs` bounds this window-aware
instead of using a fixed tolerance.

## Why sagittal is slower than coronal on the CPU

`Volume.data` is an `Array3<u16>` in `(z, y, x)` order, C-contiguous. The two
interpolated orientations traverse it differently:

- **Coronal** (`s![.., index, ..]`): a slice row iterates along **x**.
  Consecutive output pixels read neighboring voxels — 32 voxels share one
  64-byte cache line, and the two corner loads `x0`/`x1` of each pixel land
  in the same line. The SIMD lerp is compute-bound, so vectorizing pays off
  fully (~4.6×).
- **Sagittal** (`s![.., .., index]`): a slice row iterates along **y**, so
  consecutive samples are `width` voxels apart — with a 512-wide volume that
  is a 1 KB stride. Every gather fetches a cache line whose 31 other u16
  values are never used, so the loop issues ~30× more memory traffic than
  coronal, and each plane voxel is re-read (~2×) through 2-D bounds-checked
  indexing.

**The fix (implemented): contiguous staging.** `interpolate_slice` checks
the view's column stride; when it is not 1 (sagittal), the plane is first
copied into a contiguous buffer (`slice.to_owned()`), and the SIMD lerp runs
on that. The copy pays each unavoidable cache-line miss exactly once in a
tight sequential loop; the lerp then runs at coronal speed. Measured on the
same volume: strided lerp 4.7 ms, staged lerp 1.5 ms, copy cost 1.5 ms —
end-to-end sagittal dropped from ~9.6 ms to ~2.5 ms.

Why not faster still: the sagittal plane is *sparse* in memory — 2 used
bytes per 1 KB period — so even the staging copy must fetch one cache line
per voxel. No copy order avoids that; it is inherent to the `(z, y, x)`
layout. Dropping below ~3 ms per slice requires a different volume layout
(see below). The GPU absorbs the same sparsity via texture caches and
massive thread parallelism, which is why GPU sagittal and coronal cost
about the same.

## Optimization ideas

### CPU

1. ~~Staged contiguous pass for sagittal~~ — **done**, see above (~3.9× on
   sagittal; the CPU now beats the GPU on all orientations).
2. **Transposed volume cache for heavy sagittal use.** The remaining
   sagittal cost (~1.5 ms) is the irreducible per-slice staging copy. An
   x-major transposed copy of the volume, lazily built on first sagittal
   extraction and cached, would make every subsequent sagittal slice as
   cheap as coronal (~1.2 ms) — the right structure for interactive MPR
   scrubbing, at the price of ~2× peak memory for the volume.
3. **Unchecked gathers.** The per-lane corner loads go through ndarray's
   bounds-checked `Index`. Raw-pointer loads (`uget`) with pre-clamped
   indices shave a few % on the coronal path (compute-bound).
4. **Wider vectors (`f32x16`/AVX-512).** Only helps the coronal path, and
   only on machines with AVX-512.
5. **Fused scaling.** The lerp currently rounds through u16 and then
   re-normalizes to u8; folding `* 255/65535` into the lerp would remove a
   step but breaks bit-parity with the scalar reference — only do it if the
   parity contract is deliberately relaxed.

### GPU

1. ~~Batch slices per submission~~ — **done**: `extract_slices`/
   `extract_slices_u16` and `Volume::get_images_from_axis` dispatch up to
   64 slices per submission with a single read-back (ported from `main`'s
   unorm pipeline onto the f16 three-mode shader). `examples/break_even`
   measures the CPU/GPU crossover over batch size; refresh its numbers
   on AC power before quoting a break-even point.
2. **Poll only what's needed.** `PollType` waiting on the whole device adds
   latency per batch; poll the specific queue/future the readback depends
   on.
3. **Pipeline-friendly readback.** For interactive MPR scrubbing, keeping
   results on the GPU (rendering straight into a texture) avoids the
   readback entirely; the current `Vec<u8>` readback suits offline export,
   not per-frame use.
4. **Chunked texture upload.** The volume is uploaded in a single
   `write_texture` call; large volumes (~300+ layers) may trip backend
   staging-buffer limits. `main`'s layer-chunked upload (64 MiB per call)
   is the reference implementation if that becomes a problem. The u16→f16
   conversion (~267 M values for this volume) could also be parallelized
   with rayon; one-time cost in `try_new`, does not affect per-slice
   timings.
