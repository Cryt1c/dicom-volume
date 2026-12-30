//! Vectorized bilinear interpolation for the CPU (rayon) path.
//!
//! For one output row the source y position is fixed, so bilinear
//! interpolation collapses to a 1-D lerp along x that vectorizes cleanly
//! with [`f32x8`]. The x direction is the only irregular part (each lane
//! samples different source columns), so the four corner gathers run
//! per-lane while the arithmetic runs vectorized.
//!
//! All floating point operations replicate the scalar reference
//! (`Interpolator::bilinear_interpolate`) exactly — plain (non-fused)
//! mul/add ops on both paths, independent of hardware FMA availability —
//! so the SIMD output is bit-identical to the scalar reference.
//!
//! The output stage is chosen per call: legacy full-range normalize
//! (`normalize_row`, or `lerp_row` with a `None` window), a fused VOI
//! window (`lerp_row`/`window_row` with `Some(&WindowTransform)`), or raw
//! u16 (`lerp_row_u16`). Every variant has a scalar reference in
//! `volume::tests` checked bit-for-bit.

use ndarray::ArrayView2;
use wide::f32x8;

use crate::volume::{Volume, WindowTransform};

/// Lanes processed per SIMD chunk.
pub(crate) const LANES: usize = 8;

/// Maps a lerped f32 value to a u8 pixel: the VOI window when one is
/// given, the legacy full-range normalize otherwise.
///
/// The windowed arm applies the transform to the value *after* the
/// f32 -> u16 cast, mirroring the scalar reference
/// `WindowTransform::to_u8(Interpolator::bilinear_interpolate(..) as f32)`.
#[inline]
fn write_u8(value: f32, window: Option<&WindowTransform>) -> u8 {
    match window {
        Some(window) => window.to_u8(value as u16 as f32),
        None => Volume::normalize_to_u8(value as u16),
    }
}

/// Normalizes `src` (u16 voxel values) to u8 grayscale (`v / 65535 * 255`)
/// using SIMD, writing `LANES` pixels per vector op.
///
/// Bit-identical to [`Volume::normalize_to_u8`]: the u16→f32 conversion is
/// exact, and the vectorized divide/multiply/clamp mirror the scalar
/// expression. The trailing `src.len() % LANES` values use the scalar path.
pub(crate) fn normalize_row(src: &[u16], out: &mut [u8]) {
    debug_assert_eq!(src.len(), out.len());
    let n = src.len();

    let mut chunk = 0;
    while chunk + LANES <= n {
        // u16 -> f32 is exact for every u16 value.
        let mut vals = [0.0f32; LANES];
        for i in 0..LANES {
            vals[i] = src[chunk + i] as f32;
        }

        // Same expression as Volume::normalize_to_u8 (the clamp is a no-op
        // for u16 input but kept for exact parity).
        let v = f32x8::from(vals) / f32x8::splat(65535.0) * f32x8::splat(255.0);
        let v = v.clamp(f32x8::ZERO, f32x8::splat(255.0));

        for (i, value) in v.to_array().into_iter().enumerate() {
            out[chunk + i] = value as u8;
        }
        chunk += LANES;
    }

    for i in chunk..n {
        out[i] = Volume::normalize_to_u8(src[i]);
    }
}

/// Applies the VOI `window` to `src` (u16 voxel values), writing u8 pixels.
///
/// One affine map per value — `clamp((v - lo) * scale, 0, 255)` — fused
/// into the SIMD pass. Bit-identical to `WindowTransform::to_u8` including
/// the scalar tail: u16 → f32 is exact and sub/mul/clamp are
/// IEEE-deterministic on both paths.
pub(crate) fn window_row(src: &[u16], out: &mut [u8], window: &WindowTransform) {
    debug_assert_eq!(src.len(), out.len());
    let n = src.len();
    let lo = f32x8::splat(window.lo);
    let scale = f32x8::splat(window.scale);

    let mut chunk = 0;
    while chunk + LANES <= n {
        let mut vals = [0.0f32; LANES];
        for i in 0..LANES {
            vals[i] = src[chunk + i] as f32;
        }

        let v = (f32x8::from(vals) - lo) * scale;
        let v = v.clamp(f32x8::ZERO, f32x8::splat(255.0));

        for (i, value) in v.to_array().into_iter().enumerate() {
            out[chunk + i] = value as u8;
        }
        chunk += LANES;
    }

    for i in chunk..n {
        out[i] = window.to_u8(src[i] as f32);
    }
}

/// Renders one output row of an interpolated slice using SIMD.
///
/// * `slice` — the source slice view (`[height, width]`).
/// * `y0`, `y1` — the two clamped source rows to blend between.
/// * `dy` — fractional weight between `y0` and `y1` (`0.0..=1.0`).
/// * `xs` — clamped source x coordinates for every output column; they are
///   identical for all rows of a slice and computed once by the caller.
/// * `window` — `Some` fuses a VOI window into the output write (see
///   [`write_u8`]); `None` applies the legacy full-range normalize.
/// * `out` — receives the u8 pixels, must be `xs.len()` long.
///
/// The last `xs.len() % LANES` columns are handled by a scalar tail that
/// mirrors the vector math. Output is bit-identical to
/// `Interpolator::bilinear_interpolate` plus the matching scalar output
/// stage.
pub(crate) fn lerp_row(
    slice: &ArrayView2<'_, u16>,
    y0: usize,
    y1: usize,
    dy: f32,
    xs: &[f32],
    out: &mut [u8],
    window: Option<&WindowTransform>,
) {
    debug_assert_eq!(xs.len(), out.len());
    let width = xs.len();
    let last_col = slice.dim().1 - 1;

    let one_minus_dy = f32x8::splat(1.0 - dy);
    let dy_v = f32x8::splat(dy);

    let mut chunk = 0;
    while chunk + LANES <= width {
        let xs_chunk = &xs[chunk..chunk + LANES];

        // Per-lane gather: each output pixel samples its own pair of source
        // columns from the two source rows.
        let mut dx = [0.0f32; LANES];
        let mut v00 = [0.0f32; LANES];
        let mut v01 = [0.0f32; LANES];
        let mut v10 = [0.0f32; LANES];
        let mut v11 = [0.0f32; LANES];
        for i in 0..LANES {
            let x = xs_chunk[i];
            let x0f = x.floor();
            let x0 = x0f as usize;
            let x1 = (x0 + 1).min(last_col);
            dx[i] = x - x0f;
            v00[i] = slice[[y0, x0]] as f32;
            v01[i] = slice[[y0, x1]] as f32;
            v10[i] = slice[[y1, x0]] as f32;
            v11[i] = slice[[y1, x1]] as f32;
        }

        let dx_v = f32x8::from(dx);
        let one_minus_dx = f32x8::splat(1.0) - dx_v;
        // Plain mul/add (not mul_add): mirrors the scalar reference exactly on
        // every target, independent of hardware FMA availability.
        let v0 = f32x8::from(v00) * one_minus_dx + f32x8::from(v01) * dx_v;
        let v1 = f32x8::from(v10) * one_minus_dx + f32x8::from(v11) * dx_v;
        let row = v0 * one_minus_dy + v1 * dy_v;

        for (i, value) in row.to_array().into_iter().enumerate() {
            out[chunk + i] = write_u8(value, window);
        }
        chunk += LANES;
    }

    // Scalar tail for the remaining columns, mirroring the vector math.
    for (x_slot, &x) in xs[chunk..].iter().enumerate() {
        let x0f = x.floor();
        let x0 = x0f as usize;
        let x1 = (x0 + 1).min(last_col);
        let dx = x - x0f;
        let one_minus_dx = 1.0 - dx;

        let v00 = slice[[y0, x0]] as f32;
        let v01 = slice[[y0, x1]] as f32;
        let v10 = slice[[y1, x0]] as f32;
        let v11 = slice[[y1, x1]] as f32;

        let v0 = v00 * one_minus_dx + v01 * dx;
        let v1 = v10 * one_minus_dx + v11 * dx;
        let one_minus_dy = 1.0 - dy;
        let value = v0 * one_minus_dy + v1 * dy;

        out[chunk + x_slot] = write_u8(value, window);
    }
}

/// Raw-u16 variant of [`lerp_row`] for `Volume::get_u16_slice_from_axis`.
///
/// Identical gathers and lerp math; only the output write differs — the
/// lerped value truncated to u16, no window, no normalize. Bit-identical
/// to the scalar reference `Interpolator::bilinear_interpolate` (same
/// plain mul/add ops), including the scalar tail.
pub(crate) fn lerp_row_u16(
    slice: &ArrayView2<'_, u16>,
    y0: usize,
    y1: usize,
    dy: f32,
    xs: &[f32],
    out: &mut [u16],
) {
    debug_assert_eq!(xs.len(), out.len());
    let width = xs.len();
    let last_col = slice.dim().1 - 1;

    let one_minus_dy = f32x8::splat(1.0 - dy);
    let dy_v = f32x8::splat(dy);

    let mut chunk = 0;
    while chunk + LANES <= width {
        let xs_chunk = &xs[chunk..chunk + LANES];

        let mut dx = [0.0f32; LANES];
        let mut v00 = [0.0f32; LANES];
        let mut v01 = [0.0f32; LANES];
        let mut v10 = [0.0f32; LANES];
        let mut v11 = [0.0f32; LANES];
        for i in 0..LANES {
            let x = xs_chunk[i];
            let x0f = x.floor();
            let x0 = x0f as usize;
            let x1 = (x0 + 1).min(last_col);
            dx[i] = x - x0f;
            v00[i] = slice[[y0, x0]] as f32;
            v01[i] = slice[[y0, x1]] as f32;
            v10[i] = slice[[y1, x0]] as f32;
            v11[i] = slice[[y1, x1]] as f32;
        }

        let dx_v = f32x8::from(dx);
        let one_minus_dx = f32x8::splat(1.0) - dx_v;
        // Plain mul/add (not mul_add): mirrors the scalar reference exactly
        // (`Interpolator::bilinear_interpolate`).
        let v0 = f32x8::from(v00) * one_minus_dx + f32x8::from(v01) * dx_v;
        let v1 = f32x8::from(v10) * one_minus_dx + f32x8::from(v11) * dx_v;
        let row = v0 * one_minus_dy + v1 * dy_v;

        for (i, value) in row.to_array().into_iter().enumerate() {
            out[chunk + i] = value as u16;
        }
        chunk += LANES;
    }

    // Scalar tail for the remaining columns, mirroring the vector math.
    for (x_slot, &x) in xs[chunk..].iter().enumerate() {
        let x0f = x.floor();
        let x0 = x0f as usize;
        let x1 = (x0 + 1).min(last_col);
        let dx = x - x0f;
        let one_minus_dx = 1.0 - dx;

        let v00 = slice[[y0, x0]] as f32;
        let v01 = slice[[y0, x1]] as f32;
        let v10 = slice[[y1, x0]] as f32;
        let v11 = slice[[y1, x1]] as f32;

        let v0 = v00 * one_minus_dx + v01 * dx;
        let v1 = v10 * one_minus_dx + v11 * dx;
        let one_minus_dy = 1.0 - dy;
        let value = v0 * one_minus_dy + v1 * dy;

        out[chunk + x_slot] = value as u16;
    }
}
