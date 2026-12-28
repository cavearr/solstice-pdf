// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Smooth resampling of sampled images through an arbitrary affine map.
//!
//! A rotated or sheared image is a filled parallelogram whose paint is a texture: its outline gets
//! exact analytical area coverage (like any other filled path) and its interior is reconstructed
//! with linear interpolation between texel centres along each axis magnified less than 4x (flat
//! texels beyond that), and with a box of taps spanning the pixel footprint when minified.

use crate::render::path::Subpath;
use crate::render::raster::{rasterize_subpaths_analytical, FillRule};
use crate::render::state::Matrix;

/// Colour texels addressable as linear-light-agnostic RGB in `0..=1`.
pub enum TexelSource<'a> {
    /// Packed 8-bit RGB rows.
    Rgb8 { data: &'a [u8], row_bytes: usize },
    /// One 8-bit sample per texel mapped through a 256-entry colour table (gray, indexed, tints).
    Lut8 {
        data: &'a [u8],
        row_bytes: usize,
        lut: &'a [[f32; 3]; 256],
    },
}

impl TexelSource<'_> {
    #[inline(always)]
    fn fetch(&self, x: usize, y: usize) -> [f32; 3] {
        match *self {
            TexelSource::Rgb8 { data, row_bytes } => {
                let o = y * row_bytes + x * 3;
                const K: f32 = 1.0 / 255.0;
                [data[o] as f32 * K, data[o + 1] as f32 * K, data[o + 2] as f32 * K]
            }
            TexelSource::Lut8 { data, row_bytes, lut } => lut[data[y * row_bytes + x] as usize],
        }
    }
}

pub struct SmoothImage<'a> {
    pub texels: TexelSource<'a>,
    pub width: usize,
    pub height: usize,
    /// Optional 8-bit soft mask `(width, height, alpha)`; it may have its own resolution.
    pub alpha: Option<(usize, usize, &'a [u8])>,
    /// `/Interpolate true`: keep interpolating at any magnification.
    pub interpolate: bool,
}

/// Magnification from which texels are drawn as flat blocks unless the image asks for interpolation.
const BLOCKY_FROM: f64 = 4.0;
/// Most taps per axis when minifying (beyond this the footprint is strided).
const MAX_TAPS: usize = 8;

/// One texture axis: nearest texel (`linear == false`) or the two texels around the sample with
/// the second one's weight. Texel centres sit at integer + 0.5 and the edge texels are replicated.
#[inline(always)]
fn axis_taps(coord: f64, n: usize, linear: bool) -> (usize, usize, f32) {
    if linear {
        let f = (coord - 0.5).clamp(0.0, (n - 1) as f64);
        let i0 = f as usize;
        (i0, (i0 + 1).min(n - 1), (f - i0 as f64) as f32)
    } else {
        let i = (coord.max(0.0) as usize).min(n - 1);
        (i, i, 0.0)
    }
}

/// Texture lookup at `(s, t)` texels, interpolating only along the axes flagged as linear.
#[inline(always)]
fn sample<F: Fn(usize, usize) -> [f32; 3]>(
    fetch: &F,
    w: usize,
    h: usize,
    s: f64,
    t: f64,
    lin_s: bool,
    lin_t: bool,
) -> [f32; 3] {
    let (x0, x1, qx) = axis_taps(s, w, lin_s);
    let (y0, y1, qy) = axis_taps(t, h, lin_t);
    if !lin_s && !lin_t {
        return fetch(x0, y0);
    }
    let (a, b, c, d) = (fetch(x0, y0), fetch(x1, y0), fetch(x0, y1), fetch(x1, y1));
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let top = a[k] + (b[k] - a[k]) * qx;
        let bot = c[k] + (d[k] - c[k]) * qx;
        out[k] = top + (bot - top) * qy;
    }
    out
}

/// Resample `img`, drawn on the unit square mapped by `ctm`, over the device box
/// `bbox = [x0, y0, x1, y1)`. Returns one `[r, g, b, shape, alpha]` per pixel of the box, where
/// `shape` is the exact area of the pixel covered by the image and `alpha` the image's own soft
/// mask there; `None` when the image is degenerate.
pub fn resample_affine(
    img: &SmoothImage<'_>,
    ctm: Matrix,
    bbox: [usize; 4],
    surf_w: usize,
    surf_h: usize,
) -> Option<Vec<[f32; 5]>> {
    let [x0, y0, x1, y1] = bbox;
    if x0 >= x1 || y0 >= y1 || img.width == 0 || img.height == 0 {
        return None;
    }
    let inv = ctm.invert()?;
    let quad = Subpath {
        pts: vec![
            ctm.transform(0.0, 0.0),
            ctm.transform(1.0, 0.0),
            ctm.transform(1.0, 1.0),
            ctm.transform(0.0, 1.0),
        ],
        closed: true,
    };
    let mask = rasterize_subpaths_analytical(&[quad], surf_w, surf_h, bbox, FillRule::NonZero)?;
    let (mx0, my0, mx1, my1) = (mask.x0, mask.y0, mask.x1, mask.y1);
    let mw = mx1 - mx0;

    let (iw, ih) = (img.width, img.height);
    let [ia, ib, ic, id, _, _] = inv.0;
    // Texels stepped per device pixel along each device axis.
    let tx = (ia * iw as f64).hypot(ib * ih as f64);
    let ty = (ic * iw as f64).hypot(id * ih as f64);
    if !(tx.is_finite() && ty.is_finite()) {
        return None;
    }
    let taps_x = (tx - 0.01).ceil().clamp(1.0, MAX_TAPS as f64) as usize;
    let taps_y = (ty - 0.01).ceil().clamp(1.0, MAX_TAPS as f64) as usize;
    // Each texture axis decides on its own: texels at most `1 / BLOCKY_FROM` per device pixel along
    // an axis (magnified 4x or more) are drawn as flat blocks along it, others are interpolated.
    // An image can be minified hundreds of times along one axis and magnified along the other.
    let linear_axes = |tw: usize, th: usize| -> (bool, bool) {
        let ds = tw as f64 * ia.hypot(ic);
        let dt = th as f64 * ib.hypot(id);
        (
            img.interpolate || ds * BLOCKY_FROM > 1.0,
            img.interpolate || dt * BLOCKY_FROM > 1.0,
        )
    };
    let (lin_s, lin_t) = linear_axes(iw, ih);
    let (alin_s, alin_t) = match img.alpha {
        Some((sw, sh, _)) => linear_axes(sw, sh),
        None => (false, false),
    };

    let bw = x1 - x0;
    let bh = y1 - y0;
    let mut out = vec![[0.0f32; 5]; bw * bh];
    let texels = &img.texels;
    let fetch = |x: usize, y: usize| texels.fetch(x, y);
    let alpha = img.alpha;
    let cov_ref = &mask.cov;

    let rows = |r0: usize, chunk: &mut [[f32; 5]]| {
        let n_rows = chunk.len() / bw;
        for dr in 0..n_rows {
            let py = y0 + r0 + dr;
            if py < my0 || py >= my1 {
                continue;
            }
            let crow = (py - my0) * mw;
            let orow = dr * bw;
            for px in x0.max(mx0)..x1.min(mx1) {
                let cov = cov_ref[crow + (px - mx0)];
                if cov <= 0.0 {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut acc_a = 0.0f32;
                let mut n_in = 0u32;
                for j in 0..taps_y {
                    let fy = py as f64 + (j as f64 + 0.5) / taps_y as f64;
                    for i in 0..taps_x {
                        let fx = px as f64 + (i as f64 + 0.5) / taps_x as f64;
                        let (u, v) = inv.transform(fx, fy);
                        let inside = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
                        // Edge pixels: only taps that fall on the image contribute, unless none does.
                        if !inside && (taps_x > 1 || taps_y > 1) {
                            continue;
                        }
                        let (uc, vc) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
                        let (s, t) = (uc * iw as f64, (1.0 - vc) * ih as f64);
                        let rgb = sample(&fetch, iw, ih, s, t, lin_s, lin_t);
                        let a = match alpha {
                            Some((sw, sh, sa)) => {
                                let af = |x: usize, y: usize| {
                                    let v = sa[y * sw + x] as f32 * (1.0 / 255.0);
                                    [v, v, v]
                                };
                                sample(&af, sw, sh, uc * sw as f64, (1.0 - vc) * sh as f64, alin_s, alin_t)[0]
                            }
                            None => 1.0,
                        };
                        acc[0] += rgb[0] * a;
                        acc[1] += rgb[1] * a;
                        acc[2] += rgb[2] * a;
                        acc_a += a;
                        n_in += 1;
                    }
                }
                if n_in == 0 {
                    // Minified edge pixel whose taps all miss: fall back to the clamped centre.
                    let (u, v) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                    let (uc, vc) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
                    let rgb = sample(&fetch, iw, ih, uc * iw as f64, (1.0 - vc) * ih as f64, lin_s, lin_t);
                    let a = match alpha {
                        Some((sw, sh, sa)) => {
                            let af = |x: usize, y: usize| {
                                let v = sa[y * sw + x] as f32 * (1.0 / 255.0);
                                [v, v, v]
                            };
                            sample(&af, sw, sh, uc * sw as f64, (1.0 - vc) * sh as f64, alin_s, alin_t)[0]
                        }
                        None => 1.0,
                    };
                    acc = [rgb[0] * a, rgb[1] * a, rgb[2] * a];
                    acc_a = a;
                    n_in = 1;
                }
                if acc_a <= 0.0 {
                    continue;
                }
                let inv_a = 1.0 / acc_a;
                chunk[orow + (px - x0)] = [
                    acc[0] * inv_a,
                    acc[1] * inv_a,
                    acc[2] * inv_a,
                    cov,
                    acc_a / n_in as f32,
                ];
            }
        }
    };

    let n_threads = crate::pool::available_threads().min(bh);
    if bw * bh * taps_x * taps_y >= 32_768 && n_threads >= 2 {
        let rows_per = (bh + n_threads - 1) / n_threads;
        crate::pool::parallel_chunks_mut(&mut out, rows_per * bw, |tid, chunk| rows(tid * rows_per, chunk));
    } else {
        rows(0, &mut out);
    }
    Some(out)
}
