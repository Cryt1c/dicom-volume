# Performance notes

All timings below come from `cargo run --release --example bench_slices` on a
267-file CT series (512×512 in-plane, anisotropic slice spacing), 20 runs
after warm-up, min/avg/max in microseconds. Run-to-run variance is sizable
(especially for the GPU path, which is dominated by fixed queue/map
overhead), so treat the averages as approximate.

## Improvement history

| Change | Path | Before | After | Improvement |
|---|---|---|---|---|
| SIMD interpolation (`wide::f32x8` row lerp, `src/simd.rs`) | Coronal CPU | 13 359 µs | 2 888 µs | **~4.6×** |
| SIMD interpolation | Sagittal CPU | 21 850 µs | 9 604 µs | **~2.3×** |
| SIMD normalization (`simd::normalize_row`) | Axial CPU | 799 µs | 314 µs | **~2.5×** |
| SIMD interpolation (for comparison) | Coronal GPU | 6 570 µs | unchanged | — |

Milestones in context:

- **0.2.0 (GPU path)** made the GPU ~2× faster than the then-scalar CPU
  (coronal: 13.4 ms CPU vs 6.6 ms GPU).
- **SIMD interpolation (post-0.2.1)** flipped that for coronal: the CPU
  (2.9 ms) now beats the GPU (5.7 ms avg) because a single 512×512 slice is
  too small to amortize the GPU's fixed submit/poll/map overhead.
- **Sagittal** is the exception: the GPU (~6.5 ms) still wins because the
  CPU path there is memory-bound (see below).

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
  coronal. It is latency/bandwidth-bound, and vectorizing the arithmetic
  only removes the part that wasn't the bottleneck (~2.3×).

The GPU does not care: the volume is a 3D `R16Float` texture and texture
units + L2 hide the strided access pattern, which is why sagittal is where
the GPU still wins.

## Optimization ideas

### CPU

1. **Staged contiguous pass for sagittal (highest value).** Before the
   lerp, block-copy the `(z, y)` plane into a contiguous temp buffer with
   cache-blocking (each fetched line then serves ~32 output pixels instead
   of 1), and run the existing contiguous SIMD path on the staged buffer.
   Should bring sagittal close to coronal's ~3 ms and would likely beat the
   GPU everywhere.
2. **Unchecked gathers.** The per-lane corner loads go through ndarray's
   bounds-checked `Index`. Raw-pointer loads (`uget`) with pre-clamped
   indices shave a few % on the coronal path (compute-bound).
3. **Wider vectors (`f32x16`/AVX-512).** Only helps the coronal path, and
   only on machines with AVX-512; sagittal is memory-bound.
4. **Fused scaling.** The lerp currently rounds through u16 and then
   re-normalizes to u8; folding `* 255/65535` into the lerp would remove a
   step but breaks bit-parity with the scalar reference — only do it if the
   parity contract is deliberately relaxed.

### GPU

1. **Batch slices per submission.** A single 512×512 dispatch is far too
   small to amortize submit + `poll` + staging-buffer map (the dominant cost
   — note the huge min/avg/max spread). `extract_slices`/batched extraction
   amortizes the fixed overhead across many slices; that is where the GPU
   should shine.
2. **Poll only what's needed.** `PollType` waiting on the whole device adds
   latency per slice; poll the specific queue/future the readback depends
   on.
3. **Pipeline-friendly readback.** For interactive MPR scrubbing, keeping
   results on the GPU (rendering straight into a texture) avoids the
   readback entirely; the current `Vec<u8>` readback suits offline export,
   not per-frame use.
4. **u16→f16 upload.** One-time cost in `GpuInterpolator::new` (~267 M
   conversions for this volume); could be parallelized with rayon, but it
   does not affect per-slice timings.
