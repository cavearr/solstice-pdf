// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Smooth resampling of sampled images through an arbitrary affine map.
//!
//! A rotated or sheared image is a filled parallelogram whose paint is a texture: its outline gets
//! exact analytical area coverage (like any other filled path) and its interior is reconstructed
//! with linear interpolation between texel centres along each axis magnified less than 4x (flat
//! texels beyond that), and with a box of taps spanning the pixel footprint when minified.

use crate::render::path::Subpath;
use crate::render::raster::{rasterize_subpaths_analytical, CoverageMask, FillRule};
use crate::render::state::{ClipMask, Matrix};

/// Colour texels of the source image.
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

/// 8-bit texel access (colour tables are baked to bytes once per image).
enum Texels8<'a> {
    Rgb { data: &'a [u8], row_bytes: usize },
    Lut { data: &'a [u8], row_bytes: usize, lut: Box<[[u8; 3]; 256]> },
}

impl Texels8<'_> {
    #[inline(always)]
    fn fetch(&self, x: usize, y: usize) -> [u32; 3] {
        match self {
            Texels8::Rgb { data, row_bytes } => {
                let o = y * row_bytes + x * 3;
                [data[o] as u32, data[o + 1] as u32, data[o + 2] as u32]
            }
            Texels8::Lut { data, row_bytes, lut } => {
                let c = lut[data[y * row_bytes + x] as usize];
                [c[0] as u32, c[1] as u32, c[2] as u32]
            }
        }
    }
}

/// One texture axis: nearest texel (`linear == false`) or the two texels around the sample with
/// the second one's weight in 1/256ths. Texel centres sit at integer + 0.5; edge texels replicate.
#[inline(always)]
fn axis_taps(coord: f64, n: usize, linear: bool) -> (usize, usize, u32) {
    if linear {
        let f = (coord - 0.5).clamp(0.0, (n - 1) as f64);
        let i0 = f as usize;
        (i0, (i0 + 1).min(n - 1), ((f - i0 as f64) * 256.0) as u32)
    } else {
        let i = (coord.max(0.0) as usize).min(n - 1);
        (i, i, 0)
    }
}

#[inline(always)]
fn lerp8(c00: u32, c10: u32, c01: u32, c11: u32, wx: u32, wy: u32) -> u32 {
    let top = c00 * (256 - wx) + c10 * wx;
    let bot = c01 * (256 - wx) + c11 * wx;
    (top * (256 - wy) + bot * wy + 32768) >> 16
}

/// Everything decided once per image draw: geometry, footprint and reconstruction per axis.
struct Plan<'a> {
    inv: Matrix,
    mask: CoverageMask,
    texels: Texels8<'a>,
    iw: usize,
    ih: usize,
    alpha: Option<(usize, usize, &'a [u8])>,
    /// Linear interpolation along the image's `s` and `t` axes, for colour and for alpha.
    lin: (bool, bool),
    alin: (bool, bool),
    /// Offsets of the footprint taps from the pixel centre, in unit-square coordinates
    /// (empty when a single tap at the centre is enough).
    tap_offsets: Vec<(f64, f64)>,
}

impl<'a> Plan<'a> {
    fn new(img: &SmoothImage<'a>, ctm: Matrix, bbox: [usize; 4], surf_w: usize, surf_h: usize) -> Option<Self> {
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
        let (iw, ih) = (img.width, img.height);
        let [ia, ib, ic, id, _, _] = inv.0;
        // Texels stepped per device pixel along each device axis.
        let tx = (ia * iw as f64).hypot(ib * ih as f64);
        let ty = (ic * iw as f64).hypot(id * ih as f64);
        if !(tx.is_finite() && ty.is_finite()) {
            return None;
        }
        // A linear tap already weighs two texels per axis, so one tap serves footprints of up to
        // two texels and `n` taps footprints of up to `2n`.
        let taps_x = (tx * 0.5 - 0.005).ceil().clamp(1.0, MAX_TAPS as f64) as usize;
        let taps_y = (ty * 0.5 - 0.005).ceil().clamp(1.0, MAX_TAPS as f64) as usize;
        // Each texture axis decides on its own: texels at most `1 / BLOCKY_FROM` per device pixel
        // along an axis (magnified 4x or more) are flat blocks along it, others are interpolated.
        // An image can be minified hundreds of times along one axis and magnified along the other.
        let linear_axes = |tw: usize, th: usize| -> (bool, bool) {
            let ds = tw as f64 * ia.hypot(ic);
            let dt = th as f64 * ib.hypot(id);
            (
                img.interpolate || ds * BLOCKY_FROM > 1.0,
                img.interpolate || dt * BLOCKY_FROM > 1.0,
            )
        };
        let lin = linear_axes(iw, ih);
        let alin = match img.alpha {
            Some((sw, sh, sa)) if sw > 0 && sh > 0 && sa.len() >= sw * sh => linear_axes(sw, sh),
            Some(_) => return None,
            None => (false, false),
        };
        let texels = match img.texels {
            TexelSource::Rgb8 { data, row_bytes } => {
                if row_bytes < iw * 3 || data.len() < (ih - 1) * row_bytes + iw * 3 {
                    return None;
                }
                Texels8::Rgb { data, row_bytes }
            }
            TexelSource::Lut8 { data, row_bytes, lut } => {
                if row_bytes < iw || data.len() < (ih - 1) * row_bytes + iw {
                    return None;
                }
                let mut t = Box::new([[0u8; 3]; 256]);
                for (dst, src) in t.iter_mut().zip(lut.iter()) {
                    for k in 0..3 {
                        dst[k] = (src[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
                Texels8::Lut { data, row_bytes, lut: t }
            }
        };
        let mut tap_offsets = Vec::with_capacity(taps_x * taps_y);
        if taps_x * taps_y > 1 {
            for j in 0..taps_y {
                let oy = (j as f64 + 0.5) / taps_y as f64 - 0.5;
                for i in 0..taps_x {
                    let ox = (i as f64 + 0.5) / taps_x as f64 - 0.5;
                    tap_offsets.push((ia * ox + ic * oy, ib * ox + id * oy));
                }
            }
        }
        Some(Self {
            inv,
            mask,
            texels,
            iw,
            ih,
            alpha: img.alpha,
            lin,
            alin,
            tap_offsets,
        })
    }

    /// One reconstruction of colour (0..=255 per channel) and alpha (0..=255) at unit-square `(u, v)`.
    #[inline(always)]
    fn tap(&self, u: f64, v: f64) -> ([u32; 3], u32) {
        let (uc, vc) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        let (sx0, sx1, wx) = axis_taps(uc * self.iw as f64, self.iw, self.lin.0);
        let (sy0, sy1, wy) = axis_taps((1.0 - vc) * self.ih as f64, self.ih, self.lin.1);
        let rgb = if wx == 0 && wy == 0 {
            self.texels.fetch(sx0, sy0)
        } else {
            let (a, b, c, d) = (
                self.texels.fetch(sx0, sy0),
                self.texels.fetch(sx1, sy0),
                self.texels.fetch(sx0, sy1),
                self.texels.fetch(sx1, sy1),
            );
            [
                lerp8(a[0], b[0], c[0], d[0], wx, wy),
                lerp8(a[1], b[1], c[1], d[1], wx, wy),
                lerp8(a[2], b[2], c[2], d[2], wx, wy),
            ]
        };
        let a8 = match self.alpha {
            Some((sw, sh, sa)) => {
                let (ax0, ax1, awx) = axis_taps(uc * sw as f64, sw, self.alin.0);
                let (ay0, ay1, awy) = axis_taps((1.0 - vc) * sh as f64, sh, self.alin.1);
                lerp8(
                    sa[ay0 * sw + ax0] as u32,
                    sa[ay0 * sw + ax1] as u32,
                    sa[ay1 * sw + ax0] as u32,
                    sa[ay1 * sw + ax1] as u32,
                    awx,
                    awy,
                )
            }
            None => 255,
        };
        (rgb, a8)
    }

    /// Colour and alpha of the pixel whose centre maps to `(u, v)`: one tap when the footprint is
    /// small, otherwise the alpha-weighted average of the taps that fall on the image (edge pixels
    /// whose taps all miss fall back to the clamped centre).
    #[inline(always)]
    fn pixel(&self, u: f64, v: f64) -> ([u32; 3], u32) {
        if self.tap_offsets.is_empty() {
            return self.tap(u, v);
        }
        let (mut acc, mut acc_a, mut n_in) = ([0u32; 3], 0u32, 0u32);
        for &(du, dv) in &self.tap_offsets {
            let (tu, tv) = (u + du, v + dv);
            if !(0.0..=1.0).contains(&tu) || !(0.0..=1.0).contains(&tv) {
                continue;
            }
            let (c, a) = self.tap(tu, tv);
            acc[0] += c[0] * a;
            acc[1] += c[1] * a;
            acc[2] += c[2] * a;
            acc_a += a;
            n_in += 1;
        }
        if n_in == 0 {
            self.tap(u, v)
        } else if acc_a == 0 {
            ([0, 0, 0], 0)
        } else {
            let h = acc_a / 2;
            (
                [(acc[0] + h) / acc_a, (acc[1] + h) / acc_a, (acc[2] + h) / acc_a],
                (acc_a + n_in / 2) / n_in,
            )
        }
    }

    /// Calls `f(first_mask_row, end_mask_row)` over the mask rows, in parallel when worthwhile.
    fn for_bands<F: Fn(usize, usize) + Sync>(&self, cols: usize, f: F) {
        let rows = self.mask.y1 - self.mask.y0;
        let work = rows * cols * self.tap_offsets.len().max(1);
        let n_threads = crate::pool::available_threads().min(rows).min((work / 4096).max(1));
        if work >= 8_192 && n_threads >= 2 {
            let rows_per = (rows + n_threads - 1) / n_threads;
            let n_bands = (rows + rows_per - 1) / rows_per;
            crate::pool::parallel_for(n_bands, |bi| f(bi * rows_per, ((bi + 1) * rows_per).min(rows)));
        } else {
            f(0, rows);
        }
    }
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
    let plan = Plan::new(img, ctm, bbox, surf_w, surf_h)?;
    let [x0, y0, x1, y1] = bbox;
    let bw = x1 - x0;
    let mut out = vec![[0.0f32; 5]; bw * (y1 - y0)];
    let (mx0, my0, mx1) = (plan.mask.x0, plan.mask.y0, plan.mask.x1);
    let mw = mx1 - mx0;
    if mw == 0 || mx0 < x0 || mx1 > x1 || my0 < y0 || plan.mask.y1 > y1 {
        return Some(out);
    }
    let [ia, ib, _, _, _, _] = plan.inv.0;
    let out_ptr = out.as_mut_ptr() as usize;
    let plan_ref = &plan;
    plan.for_bands(mw, |r0, r1| {
        const K: f32 = 1.0 / 255.0;
        for my in r0..r1 {
            let py = my0 + my;
            let cov_row = &plan_ref.mask.cov[my * mw..(my + 1) * mw];
            // Each band owns its rows of `out`.
            let row = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut [f32; 5]).add((py - y0) * bw + (mx0 - x0)), mw)
            };
            let (mut u, mut v) = plan_ref.inv.transform(mx0 as f64 + 0.5, py as f64 + 0.5);
            for (cell, &cov) in row.iter_mut().zip(cov_row.iter()) {
                if cov > 0.0 {
                    let (rgb, a8) = plan_ref.pixel(u, v);
                    if a8 != 0 {
                        *cell = [rgb[0] as f32 * K, rgb[1] as f32 * K, rgb[2] as f32 * K, cov, a8 as f32 * K];
                    }
                }
                u += ia;
                v += ib;
            }
        }
    });
    Some(out)
}

/// Direct counterpart of `resample_affine` for an opaque RGB8 canvas under Normal blending: samples
/// and composites in one pass. Returns `false` (nothing drawn) when the image is degenerate.
#[allow(clippy::too_many_arguments)]
pub fn blit_affine_rgb8(
    img: &SmoothImage<'_>,
    ctm: Matrix,
    bbox: [usize; 4],
    surf_w: usize,
    surf_h: usize,
    rgb8: &mut [u8],
    clip: Option<&ClipMask>,
    opacity: f32,
) -> bool {
    if rgb8.len() < surf_w * surf_h * 3 {
        return false;
    }
    let Some(plan) = Plan::new(img, ctm, bbox, surf_w, surf_h) else {
        return false;
    };
    let (mx0, my0, mx1) = (plan.mask.x0, plan.mask.y0, plan.mask.x1);
    let mw = mx1 - mx0;
    if mw == 0 || mx1 > surf_w || plan.mask.y1 > surf_h {
        return true;
    }
    let [ia, ib, _, _, _, _] = plan.inv.0;
    let dst_ptr = rgb8.as_mut_ptr() as usize;
    let plan_ref = &plan;
    plan.for_bands(mw, |r0, r1| {
        const K: f32 = 1.0 / 255.0;
        for my in r0..r1 {
            let py = my0 + my;
            let cov_row = &plan_ref.mask.cov[my * mw..(my + 1) * mw];
            // Each band owns its rows of the canvas.
            let dst_row =
                unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add((py * surf_w + mx0) * 3), mw * 3) };
            let (mut u, mut v) = plan_ref.inv.transform(mx0 as f64 + 0.5, py as f64 + 0.5);
            for (dx, &cov) in cov_row.iter().enumerate() {
                if cov > 0.0 {
                    let (rgb, a8) = plan_ref.pixel(u, v);
                    if a8 != 0 {
                        let mut a_s = cov * opacity * (a8 as f32 * K);
                        if let Some(cl) = clip {
                            a_s *= cl.alpha_at(mx0 + dx, py);
                        }
                        let o = dx * 3;
                        if a_s >= 0.999 {
                            dst_row[o] = rgb[0] as u8;
                            dst_row[o + 1] = rgb[1] as u8;
                            dst_row[o + 2] = rgb[2] as u8;
                        } else if a_s > 0.0 {
                            crate::render::blend::blend_rgb8_pixel(
                                &mut dst_row[o..o + 3],
                                rgb[0] as f32 * K,
                                rgb[1] as f32 * K,
                                rgb[2] as f32 * K,
                                a_s,
                            );
                        }
                    }
                }
                u += ia;
                v += ib;
            }
        }
    });
    true
}
