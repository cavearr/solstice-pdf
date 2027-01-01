// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::color::ColorSpace;
use crate::error::{PdfError, Result};
use crate::function::PdfFunction;
use crate::pdf::doc::Document;
use crate::pdf::object::{dict_get, PdfObj};
use crate::render::blend::{BlendMode, SoftMask, Surface};
use crate::render::raster::CoverageMask;
use crate::render::state::{ClipMask, Matrix};

/// ISO 32000 §8.7.4 Shadings (Types 1 through 7).

pub enum ShadingFunc {
    Single(PdfFunction),
    Array(Vec<PdfFunction>),
}

impl ShadingFunc {
    pub fn from_obj(doc: &Document, obj: &PdfObj) -> Result<Self> {
        let res = doc.resolve(obj)?;
        if let Some(arr) = res.as_array() {
            let mut funcs = Vec::with_capacity(arr.len());
            for item in arr {
                funcs.push(PdfFunction::from_obj(doc, item)?);
            }
            Ok(ShadingFunc::Array(funcs))
        } else {
            Ok(ShadingFunc::Single(PdfFunction::from_obj(doc, &res)?))
        }
    }

    #[inline]
    pub fn eval(&self, input: &[f64], out: &mut [f64]) -> usize {
        match self {
            ShadingFunc::Single(f) => f.eval(input, out),
            ShadingFunc::Array(fs) => {
                let n = fs.len().min(out.len());
                for i in 0..n {
                    let mut tmp = [0.0f64; 4];
                    fs[i].eval(input, &mut tmp);
                    out[i] = tmp[0];
                }
                n
            }
        }
    }
}

/// Paint a Shading dictionary/stream onto `surface`.
/// - `ctm`: transform from shading coordinate space to device pixel space.
/// - `path_mask`: if invoked via PatternType 2, restricts painting to this coverage mask and enables `/Background`.
/// - If invoked via `sh` (`path_mask.is_none()`), fills the active `clip` bbox (and ignores `/Background` per spec).
#[allow(clippy::too_many_arguments)]
pub fn paint_shading(
    doc: &Document,
    shading_obj: &PdfObj,
    resources: &PdfObj,
    ctm: Matrix,
    page_inv: Option<&crate::render::state::PageDeviceInv>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
    allow_background: bool,
) -> Result<()> {
    let sh = doc.resolve_arc(shading_obj)?;
    let stype = sh
        .dict_get(b"ShadingType")
        .and_then(|o| doc.resolve_i64(o))
        .ok_or_else(|| PdfError::Syntax("shading missing /ShadingType".into()))?;
    let cs = match sh.dict_get(b"ColorSpace") {
        Some(cso) => ColorSpace::from_obj(doc, cso, Some(resources))?,
        None => ColorSpace::DeviceRGB,
    };
    if cs.is_none_colorant() {
        return Ok(());
    }

    // Determine active device bounding box
    let [mut x0, mut y0, mut x1, mut y1] = match (path_mask, clip) {
        (Some(pm), Some(cl)) => [
            pm.x0.max(cl.bbox[0]),
            pm.y0.max(cl.bbox[1]),
            pm.x1.min(cl.bbox[2]),
            pm.y1.min(cl.bbox[3]),
        ],
        (Some(pm), None) => [pm.x0, pm.y0, pm.x1, pm.y1],
        (None, Some(cl)) => cl.bbox,
        (None, None) => [0, 0, surface.width, surface.height],
    };
    x1 = x1.min(surface.width);
    y1 = y1.min(surface.height);
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }

    // Optional /BBox in shading space
    let sh_bbox: Option<[f64; 4]> = sh
        .dict_get(b"BBox")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_array().map(|a| a.to_vec()))
        .filter(|a| a.len() >= 4)
        .map(|a| {
            let ax0 = a[0].as_f64().unwrap_or(0.0);
            let ay0 = a[1].as_f64().unwrap_or(0.0);
            let ax1 = a[2].as_f64().unwrap_or(0.0);
            let ay1 = a[3].as_f64().unwrap_or(0.0);
            [ax0.min(ax1), ay0.min(ay1), ax0.max(ax1), ay0.max(ay1)]
        });

    // Optional /Background (ISO 32000-1 §8.7.4.5.1: painted ONLY for areas outside the shading
    // itself when invoked via PatternType 2, NEVER double-composited underneath covered pixels!).
    let bg_rgb: Option<[f32; 3]> = if allow_background {
        sh.dict_get(b"Background")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|arr| {
                let vals: Vec<f64> = arr.iter().map(|o| o.as_f64().unwrap_or(0.0)).collect();
                cs.to_rgb(&vals)
            })
    } else {
        None
    };

    // Restrict device bbox by shading /BBox if present AND no /Background is required outside /BBox.
    let [mut sx0, mut sy0, mut sx1, mut sy1] = [x0, y0, x1, y1];
    if let Some(bb) = sh_bbox {
        let corners = [
            ctm.transform(bb[0], bb[1]),
            ctm.transform(bb[2], bb[1]),
            ctm.transform(bb[2], bb[3]),
            ctm.transform(bb[0], bb[3]),
        ];
        let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        sx0 = sx0.max(min_x.floor().max(0.0) as usize);
        sy0 = sy0.max(min_y.floor().max(0.0) as usize);
        sx1 = sx1.min(max_x.ceil().max(0.0) as usize);
        sy1 = sy1.min(max_y.ceil().max(0.0) as usize);
        if bg_rgb.is_none() {
            x0 = sx0;
            y0 = sy0;
            x1 = sx1;
            y1 = sy1;
            if x0 >= x1 || y0 >= y1 {
                return Ok(());
            }
        }
    }

    // For mesh shadings (Types 4–7) with /Background, paint the mesh over an opaque /Background
    // scratch surface first and composite ONCE with `(cov, opacity, mode, smask)` to prevent
    // double-blending at partial coverage or alpha < 1.0.
    if let (Some(bg), 4..=7) = (bg_rgb, stype) {
        let bw = x1 - x0;
        let bh = y1 - y0;
        if bw.saturating_mul(bh) <= 16_000_000 {
            let mut local = Surface {
                width: bw,
                height: bh,
                pixels: vec![[bg[0], bg[1], bg[2], 1.0]; bw * bh],
                rgb8: None,
                initial_backdrop: None,
                group_shape: None,
                group_alpha: None,
                isolated: true,
                knockout: false,
                pending_bg: None,
                premul: false,
                dirty_y0: 0,
                dirty_y1: bh,
            };
            let mut shifted_ctm = ctm;
            shifted_ctm.0[4] -= x0 as f64;
            shifted_ctm.0[5] -= y0 as f64;
            let lbbox = if sx0 < sx1 && sy0 < sy1 {
                [sx0 - x0, sy0 - y0, sx1 - x0, sy1 - y0]
            } else {
                [0, 0, 0, 0]
            };
            if lbbox[0] < lbbox[2] && lbbox[1] < lbbox[3] {
                match stype {
                    4 => paint_type4(
                        doc, &sh, &cs, shifted_ctm, sh_bbox, &mut local, None, None, lbbox, 1.0,
                        BlendMode::Normal, None,
                    )?,
                    5 => paint_type5(
                        doc, &sh, &cs, shifted_ctm, sh_bbox, &mut local, None, None, lbbox, 1.0,
                        BlendMode::Normal, None,
                    )?,
                    6 => paint_type6_or_7(
                        doc, &sh, &cs, shifted_ctm, sh_bbox, false, &mut local, None, None, lbbox, 1.0,
                        BlendMode::Normal, None,
                    )?,
                    7 => paint_type6_or_7(
                        doc, &sh, &cs, shifted_ctm, sh_bbox, true, &mut local, None, None, lbbox, 1.0,
                        BlendMode::Normal, None,
                    )?,
                    _ => {}
                }
            }
            let w = surface.width;
            for dy in 0..bh {
                let py = y0 + dy;
                let srow = py * w;
                let lrow = dy * bw;
                for dx in 0..bw {
                    let px = x0 + dx;
                    let cov = pixel_cov(px, py, w, path_mask, clip);
                    if cov > 0.0 {
                        let p = local.pixels[lrow + dx];
                        surface.composite_pixel(srow + px, [p[0], p[1], p[2]], cov, opacity, mode, smask);
                    }
                }
            }
            return Ok(());
        }
    }

    match stype {
        1 => paint_type1(
            doc, &sh, &cs, ctm, page_inv, sh_bbox, bg_rgb, surface, path_mask, clip, [x0, y0, x1, y1],
            opacity, mode, smask,
        ),
        2 => paint_type2(
            doc, &sh, &cs, ctm, sh_bbox, bg_rgb, surface, path_mask, clip, [x0, y0, x1, y1],
            opacity, mode, smask,
        ),
        3 => paint_type3(
            doc, &sh, &cs, ctm, sh_bbox, bg_rgb, surface, path_mask, clip, [x0, y0, x1, y1],
            opacity, mode, smask,
        ),
        4 => paint_type4(
            doc, &sh, &cs, ctm, sh_bbox, surface, path_mask, clip, [x0, y0, x1, y1], opacity, mode, smask,
        ),
        5 => paint_type5(
            doc, &sh, &cs, ctm, sh_bbox, surface, path_mask, clip, [x0, y0, x1, y1], opacity, mode, smask,
        ),
        6 => paint_type6_or_7(
            doc, &sh, &cs, ctm, sh_bbox, false, surface, path_mask, clip, [x0, y0, x1, y1], opacity, mode,
            smask,
        ),
        7 => paint_type6_or_7(
            doc, &sh, &cs, ctm, sh_bbox, true, surface, path_mask, clip, [x0, y0, x1, y1], opacity, mode,
            smask,
        ),
        _ => Ok(()),
    }
}

fn pixel_cov(
    px: usize,
    py: usize,
    surf_w: usize,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
) -> f32 {
    let mut c = 1.0f32;
    if let Some(pm) = path_mask {
        if px < pm.x0 || px >= pm.x1 || py < pm.y0 || py >= pm.y1 {
            return 0.0;
        }
        c *= pm.cov[(py - pm.y0) * (pm.x1 - pm.x0) + (px - pm.x0)];
        if c <= 0.0 {
            return 0.0;
        }
    }
    let _ = surf_w;
    if let Some(cl) = clip {
        c *= cl.alpha_at(px, py);
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn paint_type1(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    page_inv: Option<&crate::render::state::PageDeviceInv>,
    sh_bbox: Option<[f64; 4]>,
    bg_rgb: Option<[f32; 3]>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let func_obj = sh
        .dict_get(b"Function")
        .ok_or_else(|| PdfError::Syntax("Type 1 shading missing /Function".into()))?;
    let func = ShadingFunc::from_obj(doc, func_obj)?;
    // `A3-BAJO-02`: ISO 32000-1 §8.7.4.5.2 Type 1 function must take 2 inputs.
    match &func {
        ShadingFunc::Single(f) if matches!(f.input_dim(), Some(d) if d != 2) => return Ok(()),
        ShadingFunc::Array(fs) if fs.iter().any(|f| matches!(f.input_dim(), Some(d) if d != 2)) => {
            return Ok(());
        }
        _ => {}
    }

    let domain = read_f64_arr(doc, sh, b"Domain").unwrap_or_else(|| vec![0.0, 1.0, 0.0, 1.0]);
    let (xmin, xmax, ymin, ymax) = if domain.len() >= 4 {
        (domain[0], domain[1], domain[2], domain[3])
    } else {
        (0.0, 1.0, 0.0, 1.0)
    };

    let sh_mat = read_matrix(doc, sh, b"Matrix").unwrap_or(Matrix::IDENTITY);
    let total_mat = ctm.concat(sh_mat);
    let Some(inv) = total_mat.invert() else {
        return Ok(());
    };
    let inv_ctm = ctm.invert();

    // Fast path: compile PostScript Type 4 shading via our general SSA IR + Loop Reroller + Metal GPU / Multithreaded CPU!
    if let ShadingFunc::Single(PdfFunction::PostScript {
        domain: ref fn_domain,
        ref range,
        ref ops,
    }) = func
    {
        let bw = bbox[2] - bbox[0];
        let bh = bbox[3] - bbox[1];
        // Enforce shading's own `/Domain` (ISO 32000 §8.7.4.5.2): only use the compiled fast path when
        // the shading `/Domain` lies inside the function's `/Domain` (so no input clamping is skipped).
        let sh_in_fn = fn_domain.len() >= 2
            && xmin >= fn_domain[0].0 - 1e-12
            && xmax <= fn_domain[0].1 + 1e-12
            && ymin >= fn_domain[1].0 - 1e-12
            && ymax <= fn_domain[1].1 + 1e-12;
        if (ops.len() >= 128 || bw * bh > 450_000) && bw * bh >= 64 && sh_in_fn {
            let sh_domain = [(xmin, xmax), (ymin, ymax)];
            if let Some(compiled) =
                crate::function::ps4_compiler::compile_ps4(ops, &sh_domain, range)
            {
                let inv_map = crate::render::state::TwoStepInv::from_pair_on_page(page_inv, ctm, sh_mat, total_mat)
                    .unwrap_or_else(|| {
                        crate::render::state::TwoStepInv::from_pair(
                            Matrix::IDENTITY,
                            total_mat,
                            total_mat,
                        )
                        .unwrap()
                    });
                let w = surface.width;
                // `A3-CRIT-04`: arbitrary N-channel (`range.len() > 3`, e.g. 4-channel DeviceCMYK!)
                if range.len() > 3 {
                    let n_out = range.len().min(32);
                    let stride = n_out + 1;
                    let grid = compiled.eval_grid_cpu_n(inv_map, bbox[0], bbox[1], bw, bh, n_out);
                    let mut vals = [0.0f64; 32];
                    for dy_i in 0..bh {
                        let py = bbox[1] + dy_i;
                        let srow = py * w;
                        for dx_i in 0..bw {
                            let px = bbox[0] + dx_i;
                            let cov = pixel_cov(px, py, w, path_mask, clip);
                            if cov <= 0.0 {
                                continue;
                            }
                            let base = (dy_i * bw + dx_i) * stride;
                            let alpha = grid[base + n_out];
                            if alpha <= 1e-4 {
                                if let Some(bg) = bg_rgb {
                                    surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                                }
                                continue;
                            }
                            if let (Some(bb), Some(ic)) = (sh_bbox, inv_ctm) {
                                let (sx, sy) = ic.transform(px as f64 + 0.5, py as f64 + 0.5);
                                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                                    if let Some(bg) = bg_rgb {
                                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                                    }
                                    continue;
                                }
                            }
                            for i in 0..n_out {
                                vals[i] = grid[base + i] as f64;
                            }
                            let rgb = cs.to_rgb(&vals[..n_out]);
                            surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
                        }
                    }
                    return Ok(());
                }

                let grid_opt = if compiled.should_use_gpu(bw * bh) {
                    compiled
                        .eval_grid_metal(inv, bbox[0], bbox[1], bw, bh)
                        .or_else(|| Some(compiled.eval_grid_cpu(inv_map, bbox[0], bbox[1], bw, bh)))
                } else {
                    Some(compiled.eval_grid_cpu(inv_map, bbox[0], bbox[1], bw, bh))
                };

                if let Some(grid) = grid_opt {
                    let is_rgb = matches!(cs, ColorSpace::DeviceRGB) && range.len() == 3;
                    for dy_i in 0..bh {
                        let py = bbox[1] + dy_i;
                        let srow = py * w;
                        for dx_i in 0..bw {
                            let px = bbox[0] + dx_i;
                            let cov = pixel_cov(px, py, w, path_mask, clip);
                            if cov <= 0.0 {
                                continue;
                            }
                            let g = grid[dy_i * bw + dx_i];
                            if g[3] <= 1e-4 {
                                if let Some(bg) = bg_rgb {
                                    surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                                }
                                continue;
                            }
                            if let (Some(bb), Some(ic)) = (sh_bbox, inv_ctm) {
                                let (sx, sy) = ic.transform(px as f64 + 0.5, py as f64 + 0.5);
                                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                                    if let Some(bg) = bg_rgb {
                                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                                    }
                                    continue;
                                }
                            }
                            let rgb = if is_rgb {
                                [g[0], g[1], g[2]]
                            } else {
                                let vals = [g[0] as f64, g[1] as f64, g[2] as f64];
                                cs.to_rgb(&vals[..range.len().min(3)])
                            };
                            let frac = g[3].clamp(0.0, 1.0);
                            if frac < 0.999 {
                                if let Some(bg) = bg_rgb {
                                    let mix = [
                                        rgb[0] * frac + bg[0] * (1.0 - frac),
                                        rgb[1] * frac + bg[1] * (1.0 - frac),
                                        rgb[2] * frac + bg[2] * (1.0 - frac),
                                    ];
                                    surface.composite_pixel(srow + px, mix, cov, opacity, mode, smask);
                                } else {
                                    surface.composite_pixel(srow + px, rgb, cov * frac, opacity, mode, smask);
                                }
                            } else {
                                surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    let w = surface.width;
    // Intersect device `bbox` with projected AABB of `/Domain` when `bg_rgb` is absent (`A3-CRIT-05`),
    // avoiding full-page sweeps on small Type 1 shadings!
    let mut bbox = bbox;
    if bg_rgb.is_none() {
        let corners = [
            total_mat.transform(xmin, ymin),
            total_mat.transform(xmax, ymin),
            total_mat.transform(xmax, ymax),
            total_mat.transform(xmin, ymax),
        ];
        if corners.iter().all(|c| c.0.is_finite() && c.1.is_finite()) {
            let dmin_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
            let dmax_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
            let dmin_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
            let dmax_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
            bbox[0] = bbox[0].max(dmin_x);
            bbox[1] = bbox[1].max(dmin_y);
            bbox[2] = bbox[2].min(dmax_x);
            bbox[3] = bbox[3].min(dmax_y);
            if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
                return Ok(());
            }
        }
    }
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    let ps4_ops_len = match &func {
        ShadingFunc::Single(PdfFunction::PostScript { ops, .. }) => ops.len(),
        _ => 0,
    };
    let is_ps4 = ps4_ops_len > 0;
    // Bounded-work fallback for uncompilable PostScript Type 4 functions (`A3-CRIT-05`):
    // caps total scalar ops at ~80M regardless of whether `ps4_ops_len` is 3,800 or 200,000!
    if is_ps4 {
        let total_work = (bw as u128)
            .saturating_mul(bh as u128)
            .saturating_mul(ps4_ops_len as u128);
        let max_work: u128 = 80_000_000;
        let stride = if total_work > max_work {
            (((total_work + max_work - 1) / max_work) as f64)
                .sqrt()
                .ceil()
                .clamp(2.0, 64.0) as usize
        } else {
            1
        };
        if stride > 1 {
            let mut fout = [0.0f64; 32];
            let mut py = bbox[1];
            while py < bbox[3] {
                let py_end = (py + stride).min(bbox[3]);
                let fy = 0.5 * (py + py_end) as f64;
                let mut px = bbox[0];
                while px < bbox[2] {
                    let px_end = (px + stride).min(bbox[2]);
                    let fx = 0.5 * (px + px_end) as f64;
                    let in_sh_bbox = match (sh_bbox, inv_ctm) {
                        (Some(bb), Some(ic)) => {
                            let (bx, by) = ic.transform(fx, fy);
                            bx >= bb[0] && bx <= bb[2] && by >= bb[1] && by <= bb[3]
                        }
                        _ => true,
                    };
                    let (dx, dy) = inv.transform(fx, fy);
                    let rgb_opt = if in_sh_bbox && dx >= xmin && dx <= xmax && dy >= ymin && dy <= ymax {
                        let n = func.eval(&[dx, dy], &mut fout);
                        Some(cs.to_rgb(&fout[..n]))
                    } else {
                        bg_rgb
                    };
                    if let Some(rgb) = rgb_opt {
                        for sy in py..py_end {
                            let srow = sy * w;
                            for sx in px..px_end {
                                let cov = pixel_cov(sx, sy, w, path_mask, clip);
                                if cov > 0.0 {
                                    surface.composite_pixel(srow + sx, rgb, cov, opacity, mode, smask);
                                }
                            }
                        }
                    }
                    px = px_end;
                }
                py = py_end;
            }
            return Ok(());
        }
    }
    // Anti-aliased supersampling for procedural PostScript Type 1 shadings bounded by total PS4 op cost
    // (`A3-CRIT-05`: `bw * bh * ss^2 * ps4_ops_len <= 40M` prevents 25B-op hangs on uncompilable PS4!)
    let ss: usize = if is_ps4 {
        let base_ss = if bw * bh <= 30_000 {
            8
        } else if bw * bh <= 450_000 {
            4
        } else {
            1
        };
        let mut s = base_ss;
        let ops_u128 = (ps4_ops_len as u128).max(1);
        let area_u128 = (bw as u128).saturating_mul(bh as u128);
        while s > 1 && area_u128.saturating_mul((s * s) as u128).saturating_mul(ops_u128) > 40_000_000 {
            s /= 2;
        }
        s
    } else {
        1
    };

    if ss > 1 {
        let inv_ss = 1.0 / ss as f64;
        let mut grid = vec![([0.0f32; 3], 0.0f32); bw * bh];
        let func_ref = &func;
        let n_threads = crate::pool::num_threads().min(bh.max(1));
        let rows_per = (bh + n_threads - 1) / n_threads;
        crate::pool::parallel_chunks_mut(&mut grid, rows_per * bw, |tid, chunk| {
            let r0 = tid * rows_per;
            let local_h = chunk.len() / bw;
            let mut fout = [0.0f64; 32];
            for dr in 0..local_h {
                let py = bbox[1] + r0 + dr;
                let row_out = &mut chunk[dr * bw..(dr + 1) * bw];
                for dx_i in 0..bw {
                    let px = bbox[0] + dx_i;
                    let cov = pixel_cov(px, py, w, path_mask, clip);
                    if cov <= 0.0 {
                        continue;
                    }
                    let mut sr = 0.0f32;
                    let mut sg = 0.0f32;
                    let mut sb = 0.0f32;
                    let mut hits = 0u32;
                    for sy in 0..ss {
                        let fy = py as f64 + (sy as f64 + 0.5) * inv_ss;
                        for sx in 0..ss {
                            let fx = px as f64 + (sx as f64 + 0.5) * inv_ss;
                            if let (Some(bb), Some(ic)) = (sh_bbox, inv_ctm) {
                                let (bx, by) = ic.transform(fx, fy);
                                if bx < bb[0] || bx > bb[2] || by < bb[1] || by > bb[3] {
                                    if let Some(bg) = bg_rgb {
                                        sr += bg[0]; sg += bg[1]; sb += bg[2];
                                        hits += 1;
                                    }
                                    continue;
                                }
                            }
                            let (dx, dy) = inv.transform(fx, fy);
                            if dx < xmin || dx > xmax || dy < ymin || dy > ymax {
                                if let Some(bg) = bg_rgb {
                                    sr += bg[0]; sg += bg[1]; sb += bg[2];
                                    hits += 1;
                                }
                                continue;
                            }
                            let n = func_ref.eval(&[dx, dy], &mut fout);
                            let rgb = cs.to_rgb(&fout[..n]);
                            sr += rgb[0];
                            sg += rgb[1];
                            sb += rgb[2];
                            hits += 1;
                        }
                    }
                    if hits > 0 {
                        let inv_h = 1.0 / hits as f32;
                        let frac = hits as f32 / (ss * ss) as f32;
                        row_out[dx_i] = ([sr * inv_h, sg * inv_h, sb * inv_h], cov * frac);
                    }
                }
            }
        });
        for dy_i in 0..bh {
            let py = bbox[1] + dy_i;
            let srow = py * w;
            let grow = dy_i * bw;
            for dx_i in 0..bw {
                let (rgb, c) = grid[grow + dx_i];
                if c > 0.0 {
                    surface.composite_pixel(srow + bbox[0] + dx_i, rgb, c, opacity, mode, smask);
                }
            }
        }
        return Ok(());
    }

    let mut fout = [0.0f64; 32];
    for py in bbox[1]..bbox[3] {
        let srow = py * w;
        for px in bbox[0]..bbox[2] {
            let cov = pixel_cov(px, py, w, path_mask, clip);
            if cov <= 0.0 {
                continue;
            }
            if let (Some(bb), Some(ic)) = (sh_bbox, inv_ctm) {
                let (sx, sy) = ic.transform(px as f64 + 0.5, py as f64 + 0.5);
                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            }
            let (dx, dy) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
            if dx < xmin || dx > xmax || dy < ymin || dy > ymax {
                if let Some(bg) = bg_rgb {
                    surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                }
                continue;
            }
            let n = func.eval(&[dx, dy], &mut fout);
            let rgb = cs.to_rgb(&fout[..n]);
            surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn paint_type2(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    sh_bbox: Option<[f64; 4]>,
    bg_rgb: Option<[f32; 3]>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let coords = read_f64_arr(doc, sh, b"Coords")
        .ok_or_else(|| PdfError::Syntax("Type 2 shading missing /Coords".into()))?;
    if coords.len() < 4 {
        return Ok(());
    }
    let (ax0, ay0, ax1, ay1) = (coords[0], coords[1], coords[2], coords[3]);
    let dx = ax1 - ax0;
    let dy = ay1 - ay0;
    let d2 = dx * dx + dy * dy;
    if d2 < 1e-20 {
        return Ok(());
    }

    let domain = read_f64_arr(doc, sh, b"Domain").unwrap_or_else(|| vec![0.0, 1.0]);
    let (t0, t1) = (
        domain.first().copied().unwrap_or(0.0),
        domain.get(1).copied().unwrap_or(1.0),
    );
    let (ext0, ext1) = read_extend(doc, sh);
    let func_obj = sh
        .dict_get(b"Function")
        .ok_or_else(|| PdfError::Syntax("Type 2 shading missing /Function".into()))?;
    let func = ShadingFunc::from_obj(doc, func_obj)?;
    // ISO 32000 §8.7.4.5.3: Type 2 axial shading requires 1-input function(s).
    match &func {
        ShadingFunc::Single(f) if matches!(f.input_dim(), Some(d) if d != 1) => return Ok(()),
        ShadingFunc::Array(fs) if fs.iter().any(|f| matches!(f.input_dim(), Some(d) if d != 1)) => {
            return Ok(());
        }
        _ => {}
    }

    let Some(inv) = ctm.invert() else {
        return Ok(());
    };
    let w = surface.width;
    let bw = bbox[2].saturating_sub(bbox[0]);
    let bh = bbox[3].saturating_sub(bbox[1]);

    // Pre-bake 1D color LUT (up to 4096 samples at high-DPI `@4000`, `A3-MEDIO-06`) for axial shading:
    let lut_n: usize = bw.max(bh).next_power_of_two().clamp(1024, 4096);
    let lut: Option<Vec<[f32; 3]>> = if bw.saturating_mul(bh) >= 2048 {
        let mut tbl = Vec::with_capacity(lut_n + 1);
        let mut fout = [0.0f64; 32];
        for i in 0..=lut_n {
            let s = i as f64 / lut_n as f64;
            let t = t0 + s * (t1 - t0);
            let n = func.eval(&[t], &mut fout);
            tbl.push(cs.to_rgb(&fout[..n]));
        }
        Some(tbl)
    } else {
        None
    };

    #[inline(always)]
    fn sample_lut(tbl: &[[f32; 3]], s: f64) -> [f32; 3] {
        let ln = tbl.len() - 1;
        let pos = (s.clamp(0.0, 1.0)) * (ln as f64);
        let idx = (pos as usize).min(ln - 1);
        let f = (pos - idx as f64) as f32;
        let a = tbl[idx];
        let b = tbl[idx + 1];
        [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
        ]
    }

    // 10-core parallel direct RGB8/f32 fast-path for large Type 2 axial shadings (ALL blend modes & groups!):
    // Exploits linearity of `s(px, py) = s_row0 + dx_i * ds_dx` with pre-baked 1D color LUT!
    if let Some(ref tbl) = lut {
        let area = bw.saturating_mul(bh);
        if area >= 2_048
            && bh >= 8
            && !surface.knockout
            && crate::pool::available_threads() >= 2
        {
            surface.ensure_bg();
            if !surface.isolated || mode != BlendMode::Normal {
                surface.promote_to_f32();
            }
            let is_rgb8 = surface.rgb8.is_some();
            let premul = surface.premul;
            let surf_ptr: usize = if let Some(ref mut rgb8) = surface.rgb8 {
                rgb8.as_mut_ptr() as usize
            } else {
                surface.mark_dirty_rows(bbox[1], bbox[3]);
                surface.pixels.as_mut_ptr() as usize
            };
            let gs_ptr: usize = surface
                .group_shape
                .as_mut()
                .map(|v| v.as_mut_ptr() as usize)
                .unwrap_or(0);
            let ga_ptr: usize = surface
                .group_alpha
                .as_mut()
                .map(|v| v.as_mut_ptr() as usize)
                .unwrap_or(0);
            let ds_dx = (inv.0[0] * dx + inv.0[1] * dy) / d2;
            let ds_dy = (inv.0[2] * dx + inv.0[3] * dy) / d2;
            let (sx00, sy00) = inv.transform(bbox[0] as f64 + 0.5, bbox[1] as f64 + 0.5);
            let s00 = ((sx00 - ax0) * dx + (sy00 - ay0) * dy) / d2;
            let nt = crate::pool::available_threads().min(bh);
            let rpb = (bh + nt - 1) / nt;
            let nb = (bh + rpb - 1) / rpb;
            let x0 = bbox[0];
            let x1 = bbox[2];
            let y0 = bbox[1];
            let y1 = bbox[3];
            let fast_no_masks = path_mask.is_none()
                && clip.map_or(true, |c| c.is_rect())
                && smask.is_none()
                && sh_bbox.is_none()
                && gs_ptr == 0
                && ga_ptr == 0
                && mode == BlendMode::Normal;
            let write_sh_px = |idx: usize, col: [f32; 3], cov_f: f32| {
                let f_s = cov_f.clamp(0.0, 1.0);
                let sm_a = match smask {
                    Some(sm) => sm.sample_idx(idx),
                    None => 1.0,
                };
                let q_s = (opacity * sm_a).clamp(0.0, 1.0);
                let a_s = (f_s * q_s).clamp(0.0, 1.0);
                if a_s <= 1e-6 {
                    return;
                }
                if is_rgb8 {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut((surf_ptr as *mut u8).add(idx * 3), 3)
                    };
                    crate::render::blend::blend_rgb8_pixel(sl, col[0], col[1], col[2], a_s);
                } else {
                    let dp = unsafe { &mut *(surf_ptr as *mut [f32; 4]).add(idx) };
                    if mode == BlendMode::Normal {
                        crate::render::blend::blend_f32_pixel(dp, col, a_s, premul);
                    } else {
                        let a_b = dp[3];
                        let a_r = a_b + a_s - a_b * a_s;
                        if a_r > 1e-7 {
                            let bl = crate::render::blend::blend_rgb(mode, [dp[0], dp[1], dp[2]], col);
                            let inv_ar = 1.0 / a_r;
                            let k_b = (1.0 - a_s) * a_b;
                            let k_s = (1.0 - a_b) * a_s;
                            let k_both = a_b * a_s;
                            dp[0] = (k_b * dp[0] + k_s * col[0] + k_both * bl[0]) * inv_ar;
                            dp[1] = (k_b * dp[1] + k_s * col[1] + k_both * bl[1]) * inv_ar;
                            dp[2] = (k_b * dp[2] + k_s * col[2] + k_both * bl[2]) * inv_ar;
                            dp[3] = a_r;
                        }
                    }
                    if gs_ptr != 0 {
                        unsafe {
                            let gs = &mut *(gs_ptr as *mut f32).add(idx);
                            *gs = *gs + f_s - *gs * f_s;
                        }
                    }
                    if ga_ptr != 0 {
                        unsafe {
                            let ga = &mut *(ga_ptr as *mut f32).add(idx);
                            *ga = *ga + a_s - *ga * a_s;
                        }
                    }
                }
            };
            crate::pool::parallel_for(nb, |tid| {
                let r0 = y0 + tid * rpb;
                let r1 = (r0 + rpb).min(y1);
                for py in r0..r1 {
                    let srow = py * w;
                    let mut s = s00 + ((py - y0) as f64) * ds_dy;
                    if fast_no_masks && is_rgb8 && opacity >= 0.9999 {
                        let dst_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (surf_ptr as *mut u8).add((srow + x0) * 3),
                                (x1 - x0) * 3,
                            )
                        };
                        for (di, dst_px) in dst_row.chunks_exact_mut(3).enumerate() {
                            let sc = s + (di as f64) * ds_dx;
                            let rgb = if sc < 0.0 {
                                if ext0 {
                                    tbl[0]
                                } else if let Some(bg) = bg_rgb {
                                    bg
                                } else {
                                    continue;
                                }
                            } else if sc > 1.0 {
                                if ext1 {
                                    tbl[tbl.len() - 1]
                                } else if let Some(bg) = bg_rgb {
                                    bg
                                } else {
                                    continue;
                                }
                            } else {
                                sample_lut(tbl, sc)
                            };
                            dst_px[0] = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[1] = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[2] = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                        continue;
                    }
                    for px in x0..x1 {
                        let cur_s = s;
                        s += ds_dx;
                        let cov = pixel_cov(px, py, w, path_mask, clip);
                        if cov <= 0.0 {
                            continue;
                        }
                        if let Some(bb) = sh_bbox {
                            let (sx, sy) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                            if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                                if let Some(bg) = bg_rgb {
                                    write_sh_px(srow + px, bg, cov);
                                }
                                continue;
                            }
                        }
                        let rgb = if cur_s < 0.0 {
                            if ext0 {
                                tbl[0]
                            } else if let Some(bg) = bg_rgb {
                                bg
                            } else {
                                continue;
                            }
                        } else if cur_s > 1.0 {
                            if ext1 {
                                tbl[tbl.len() - 1]
                            } else if let Some(bg) = bg_rgb {
                                bg
                            } else {
                                continue;
                            }
                        } else {
                            sample_lut(tbl, cur_s)
                        };
                        write_sh_px(srow + px, rgb, cov);
                    }
                }
            });
            return Ok(());
        }
    }

    let mut fout = [0.0f64; 32];
    for py in bbox[1]..bbox[3] {
        let srow = py * w;
        for px in bbox[0]..bbox[2] {
            let cov = pixel_cov(px, py, w, path_mask, clip);
            if cov <= 0.0 {
                continue;
            }
            let (sx, sy) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
            if let Some(bb) = sh_bbox {
                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            }
            let s = ((sx - ax0) * dx + (sy - ay0) * dy) / d2;
            let s_clamped = if s < 0.0 {
                if ext0 {
                    0.0
                } else {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            } else if s > 1.0 {
                if ext1 {
                    1.0
                } else {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            } else {
                s
            };
            let rgb = if let Some(ref tbl) = lut {
                sample_lut(tbl, s_clamped)
            } else {
                let t = t0 + s_clamped * (t1 - t0);
                let n = func.eval(&[t], &mut fout);
                cs.to_rgb(&fout[..n])
            };
            surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn paint_type3(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    sh_bbox: Option<[f64; 4]>,
    bg_rgb: Option<[f32; 3]>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let coords = read_f64_arr(doc, sh, b"Coords")
        .ok_or_else(|| PdfError::Syntax("Type 3 shading missing /Coords".into()))?;
    if coords.len() < 6 {
        return Ok(());
    }
    let (cx0, cy0, r0, cx1, cy1, r1) = (
        coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
    );
    let dx = cx1 - cx0;
    let dy = cy1 - cy0;
    let dr = r1 - r0;
    let a = dx * dx + dy * dy - dr * dr;

    let domain = read_f64_arr(doc, sh, b"Domain").unwrap_or_else(|| vec![0.0, 1.0]);
    let (t0, t1) = (
        domain.first().copied().unwrap_or(0.0),
        domain.get(1).copied().unwrap_or(1.0),
    );
    let (ext0, ext1) = read_extend(doc, sh);
    let func_obj = sh
        .dict_get(b"Function")
        .ok_or_else(|| PdfError::Syntax("Type 3 shading missing /Function".into()))?;
    let func = ShadingFunc::from_obj(doc, func_obj)?;
    // ISO 32000 §8.7.4.5.4: Type 3 radial shading requires 1-input function(s).
    match &func {
        ShadingFunc::Single(f) if matches!(f.input_dim(), Some(d) if d != 1) => return Ok(()),
        ShadingFunc::Array(fs) if fs.iter().any(|f| matches!(f.input_dim(), Some(d) if d != 1)) => {
            return Ok(());
        }
        _ => {}
    }

    // ISO 32000-1 §8.7.4.5.4: if both radii are 0, nothing is painted (only `/Background` if set, `A3-MEDIO-05`).
    if r0 <= 0.0 && r1 <= 0.0 {
        if let Some(bg) = bg_rgb {
            let w = surface.width;
            for py in bbox[1]..bbox[3] {
                let srow = py * w;
                for px in bbox[0]..bbox[2] {
                    let cov = pixel_cov(px, py, w, path_mask, clip);
                    if cov > 0.0 {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                }
            }
        }
        return Ok(());
    }
    // Intersect `bbox` with projected AABB of `Circle0 ∪ Circle1` when `!ext0 && !ext1 && bg_rgb.is_none()` (`A3-CRIT-05`).
    let mut bbox = bbox;
    if !ext0 && !ext1 && bg_rgb.is_none() {
        let min_x = (cx0 - r0.abs()).min(cx1 - r1.abs());
        let max_x = (cx0 + r0.abs()).max(cx1 + r1.abs());
        let min_y = (cy0 - r0.abs()).min(cy1 - r1.abs());
        let max_y = (cy0 + r0.abs()).max(cy1 + r1.abs());
        let corners = [
            ctm.transform(min_x, min_y),
            ctm.transform(max_x, min_y),
            ctm.transform(max_x, max_y),
            ctm.transform(min_x, max_y),
        ];
        if corners.iter().all(|c| c.0.is_finite() && c.1.is_finite()) {
            let dmin_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
            let dmax_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
            let dmin_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
            let dmax_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
            bbox[0] = bbox[0].max(dmin_x);
            bbox[1] = bbox[1].max(dmin_y);
            bbox[2] = bbox[2].min(dmax_x);
            bbox[3] = bbox[3].min(dmax_y);
            if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
                return Ok(());
            }
        }
    }
    let Some(inv) = ctm.invert() else {
        return Ok(());
    };
    let w = surface.width;
    let bw = bbox[2].saturating_sub(bbox[0]);
    let bh = bbox[3].saturating_sub(bbox[1]);

    // Pre-bake 1D color LUT (up to 4096 samples at `@4000`, `A3-MEDIO-06`) for radial shading:
    let lut_n: usize = bw.max(bh).next_power_of_two().clamp(1024, 4096);
    let lut: Option<Vec<[f32; 3]>> = if bw.saturating_mul(bh) >= 2048 {
        let mut tbl = Vec::with_capacity(lut_n + 1);
        let mut fout = [0.0f64; 32];
        for i in 0..=lut_n {
            let s = i as f64 / lut_n as f64;
            let t = t0 + s * (t1 - t0);
            let n = func.eval(&[t], &mut fout);
            tbl.push(cs.to_rgb(&fout[..n]));
        }
        Some(tbl)
    } else {
        None
    };

    #[inline(always)]
    fn sample_lut3(tbl: &[[f32; 3]], s: f64) -> [f32; 3] {
        let ln = tbl.len() - 1;
        let pos = (s.clamp(0.0, 1.0)) * (ln as f64);
        let idx = (pos as usize).min(ln - 1);
        let f = (pos - idx as f64) as f32;
        let a = tbl[idx];
        let b = tbl[idx + 1];
        [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
        ]
    }

    // `A3-MEDIO-05`: scale-relative degeneracy threshold so micro-coordinate radials work cleanly.
    let scale2 = (dx * dx + dy * dy + dr * dr).max(1e-24);
    let eps_a = 1e-12 * scale2;
    let inv_2a = if a.abs() >= eps_a { 1.0 / (2.0 * a) } else { 0.0 };

    // Parallel multi-core Type 3 radial shading for regions >= 2048 px (including non-isolated groups,
    // soft masks, and blend modes other than Normal). Knockout stays on the serial path.
    if let Some(ref tbl) = lut {
        if bw.saturating_mul(bh) >= 2_048
            && bh >= 8
            && !surface.knockout
            && crate::pool::available_threads() >= 2
        {
            surface.ensure_bg();
            if !surface.isolated || mode != BlendMode::Normal {
                surface.promote_to_f32();
            }
            let is_rgb8 = surface.rgb8.is_some();
            let premul = surface.premul;
            let surf_ptr: usize = if let Some(ref mut rgb8) = surface.rgb8 {
                rgb8.as_mut_ptr() as usize
            } else {
                surface.mark_dirty_rows(bbox[1], bbox[3]);
                surface.pixels.as_mut_ptr() as usize
            };
            let gs_ptr: usize = surface
                .group_shape
                .as_mut()
                .map_or(0usize, |v| v.as_mut_ptr() as usize);
            let ga_ptr: usize = surface
                .group_alpha
                .as_mut()
                .map_or(0usize, |v| v.as_mut_ptr() as usize);
            let nt = crate::pool::available_threads().min(bh);
            let rpb = (bh + nt - 1) / nt;
            let nb = (bh + rpb - 1) / rpb;
            let bx0 = bbox[0];
            let bx1 = bbox[2];
            let by0 = bbox[1];
            let by1 = bbox[3];
            // Axis-aligned inverse: sx depends on x and sy on y, with the same association as
            // `Matrix::transform` (`(a*x + c*y) + e`). Cross terms stay in the tables so a
            // signed zero in `b` or `c` still matches the per-pixel transform.
            let axis_aligned = inv.0[1] == 0.0 && inv.0[2] == 0.0;
            let no_bbox_bg = sh_bbox.is_none() && bg_rgb.is_none();
            let mut col_ax = Vec::new();
            let mut col_bx = Vec::new();
            let mut row_cy = Vec::new();
            let mut row_dy = Vec::new();
            if axis_aligned {
                col_ax.resize(bw, 0.0);
                col_bx.resize(bw, 0.0);
                row_cy.resize(bh, 0.0);
                row_dy.resize(bh, 0.0);
                for (i, px) in (bx0..bx1).enumerate() {
                    let x = px as f64 + 0.5;
                    col_ax[i] = inv.0[0] * x;
                    col_bx[i] = inv.0[1] * x;
                }
                for (j, py) in (by0..by1).enumerate() {
                    let y = py as f64 + 0.5;
                    row_cy[j] = inv.0[2] * y;
                    row_dy[j] = inv.0[3] * y;
                }
            }
            let inv_e = inv.0[4];
            let inv_f = inv.0[5];
            // Any concentric radial (`cx0 == cx1 && cy0 == cy1` with `r0 >= 0, r1 >= 0, r0 != r1`):
            // `(sx - cx0)^2 + (sy - cy0)^2 = (r0 + s * dr)^2` with `r(s) >= 0` has the unique root
            // `s = (radius - r0) / dr`. When `ext0 && ext1` also hold and the colour LUT is uniform
            // (e.g. Canva `[0, 0, 0]` drop-shadow radials), every point in R^2 maps to `tbl[0]`.
            let concentric_any = dx == 0.0
                && dy == 0.0
                && cx0 == cx1
                && cy0 == cy1
                && r0 >= 0.0
                && r1 >= 0.0
                && dr.abs() > 1e-9
                && no_bbox_bg;
            let inv_dr = if concentric_any { 1.0 / dr } else { 0.0 };
            let uniform_rgb = if concentric_any && ext0 && ext1 {
                let c0 = tbl[0];
                if tbl.iter().all(|c| {
                    (c[0] - c0[0]).abs() <= 1e-5
                        && (c[1] - c0[1]).abs() <= 1e-5
                        && (c[2] - c0[2]).abs() <= 1e-5
                }) {
                    Some(c0)
                } else {
                    None
                }
            } else {
                None
            };
            // Fat LTO still leaves the per-pixel Type 3 write as a real call. Keep the same
            // arithmetic, but force it into the paint loop so each covered pixel does not pay
            // that call, the same way the isolated f32 nearest blit stopped calling `write_px`.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn write_type3_pixel(
                idx: usize,
                rgb: [f32; 3],
                cov: f32,
                mode: BlendMode,
                opacity: f32,
                smask: Option<&SoftMask>,
                surf_ptr: usize,
                gs_ptr: usize,
                ga_ptr: usize,
                is_rgb8: bool,
                premul: bool,
            ) {
                // Non-Normal modes follow `Surface::composite_pixel`: same alpha product,
                // blend, clamps, and group shape/alpha updates as the serial shading path.
                if mode != BlendMode::Normal {
                    let f_s = cov.clamp(0.0, 1.0);
                    if f_s <= 0.0 {
                        return;
                    }
                    let mut q_s = opacity.clamp(0.0, 1.0);
                    if let Some(sm) = smask {
                        q_s *= sm.sample_idx(idx);
                    }
                    let a_s = f_s * q_s;
                    if a_s <= 0.0 {
                        return;
                    }
                    unsafe {
                        let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                        let dst = *d;
                        let a_b = dst[3];
                        let a_r = a_b + a_s - a_b * a_s;
                        if a_r <= 1e-7 {
                            return;
                        }
                        let blended = if a_b <= 1e-7 {
                            rgb
                        } else {
                            crate::render::blend::blend_rgb(mode, [dst[0], dst[1], dst[2]], rgb)
                        };
                        let inv_ar = 1.0 / a_r;
                        let k_b = (1.0 - a_s) * a_b;
                        let k_s_plain = (1.0 - a_b) * a_s;
                        let k_s_blend = a_b * a_s;
                        *d = [
                            ((k_b * dst[0] + k_s_plain * rgb[0] + k_s_blend * blended[0]) * inv_ar)
                                .clamp(0.0, 1.0),
                            ((k_b * dst[1] + k_s_plain * rgb[1] + k_s_blend * blended[1]) * inv_ar)
                                .clamp(0.0, 1.0),
                            ((k_b * dst[2] + k_s_plain * rgb[2] + k_s_blend * blended[2]) * inv_ar)
                                .clamp(0.0, 1.0),
                            a_r.clamp(0.0, 1.0),
                        ];
                        if gs_ptr != 0 {
                            let gs = &mut *(gs_ptr as *mut f32).add(idx);
                            *gs = *gs + f_s - *gs * f_s;
                        }
                        if ga_ptr != 0 {
                            let ga = &mut *(ga_ptr as *mut f32).add(idx);
                            *ga = *ga + a_s - *ga * a_s;
                        }
                    }
                    return;
                }
                let f_s = cov.clamp(0.0, 1.0);
                if gs_ptr != 0 {
                    unsafe {
                        let gs = &mut *(gs_ptr as *mut f32).add(idx);
                        *gs = *gs + f_s - *gs * f_s;
                    }
                }
                let mut q_s = opacity.clamp(0.0, 1.0);
                if let Some(sm) = smask {
                    q_s *= sm.sample_idx(idx);
                }
                let a_s = (f_s * q_s).clamp(0.0, 1.0);
                if a_s <= 1e-6 {
                    return;
                }
                if is_rgb8 {
                    unsafe {
                        let sl = std::slice::from_raw_parts_mut(
                            (surf_ptr as *mut u8).add(idx * 3),
                            3,
                        );
                        crate::render::blend::blend_rgb8_pixel(sl, rgb[0], rgb[1], rgb[2], a_s);
                    }
                } else {
                    unsafe {
                        let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                        crate::render::blend::blend_f32_pixel(d, rgb, a_s, premul);
                        if ga_ptr != 0 {
                            let ga = &mut *(ga_ptr as *mut f32).add(idx);
                            *ga = *ga + a_s - *ga * a_s;
                        }
                    }
                }
            }
            if let Some(const_rgb) = uniform_rgb {
                crate::pool::parallel_for(nb, |tid| {
                    let ry0 = by0 + tid * rpb;
                    let ry1 = (ry0 + rpb).min(by1);
                    for py in ry0..ry1 {
                        let srow = py * w;
                        for px in bx0..bx1 {
                            let cov = pixel_cov(px, py, w, path_mask, clip);
                            if cov > 0.0 {
                                write_type3_pixel(
                                    srow + px,
                                    const_rgb,
                                    cov,
                                    mode,
                                    opacity,
                                    smask,
                                    surf_ptr,
                                    gs_ptr,
                                    ga_ptr,
                                    is_rgb8,
                                    premul,
                                );
                            }
                        }
                    }
                });
                return Ok(());
            }
            crate::pool::parallel_for(nb, |tid| {
                let ry0 = by0 + tid * rpb;
                let ry1 = (ry0 + rpb).min(by1);
                for py in ry0..ry1 {
                    let srow = py * w;
                    let fy = py as f64 + 0.5;
                    let row_j = py - by0;
                    for px in bx0..bx1 {
                        let cov = pixel_cov(px, py, w, path_mask, clip);
                        if cov <= 0.0 {
                            continue;
                        }
                        let (sx, sy) = if axis_aligned {
                            let col_i = px - bx0;
                            (
                                (col_ax[col_i] + row_cy[row_j]) + inv_e,
                                (col_bx[col_i] + row_dy[row_j]) + inv_f,
                            )
                        } else {
                            inv.transform(px as f64 + 0.5, fy)
                        };
                        if concentric_any {
                            let px0 = sx - cx0;
                            let py0 = sy - cy0;
                            let radius = (px0 * px0 + py0 * py0).sqrt();
                            let s = (radius - r0) * inv_dr;
                            if (s >= 0.0 || ext0) && (s <= 1.0 || ext1) {
                                write_type3_pixel(
                                    srow + px,
                                    sample_lut3(tbl, s),
                                    cov,
                                    mode,
                                    opacity,
                                    smask,
                                    surf_ptr,
                                    gs_ptr,
                                    ga_ptr,
                                    is_rgb8,
                                    premul,
                                );
                            }
                            continue;
                        }
                        if !no_bbox_bg {
                            if let Some(bb) = sh_bbox {
                                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                                    if let Some(bg) = bg_rgb {
                                        write_type3_pixel(
                                            srow + px,
                                            bg,
                                            cov,
                                            mode,
                                            opacity,
                                            smask,
                                            surf_ptr,
                                            gs_ptr,
                                            ga_ptr,
                                            is_rgb8,
                                            premul,
                                        );
                                    }
                                    continue;
                                }
                            }
                        }
                        let px0 = sx - cx0;
                        let py0 = sy - cy0;
                        let b = -2.0 * (px0 * dx + py0 * dy + r0 * dr);
                        let c = px0 * px0 + py0 * py0 - r0 * r0;
                        let s_opt = if a.abs() < eps_a {
                            if b.abs() > eps_a {
                                let s = -c / b;
                                if r0 + s * dr >= 0.0 { Some(s) } else { None }
                            } else {
                                None
                            }
                        } else {
                            let disc = b * b - 4.0 * a * c;
                            if disc < 0.0 {
                                None
                            } else {
                                let sd = disc.sqrt();
                                let s_hi = (-b + sd) * inv_2a;
                                let s_lo = (-b - sd) * inv_2a;
                                let (big, small) = if s_hi >= s_lo { (s_hi, s_lo) } else { (s_lo, s_hi) };
                                let valid = |s: f64| {
                                    r0 + s * dr >= -1e-9 && (s >= 0.0 || ext0) && (s <= 1.0 || ext1)
                                };
                                if valid(big) {
                                    Some(big)
                                } else if valid(small) {
                                    Some(small)
                                } else {
                                    None
                                }
                            }
                        };
                        let Some(s) = s_opt else {
                            if !no_bbox_bg {
                                if let Some(bg) = bg_rgb {
                                    write_type3_pixel(
                                        srow + px,
                                        bg,
                                        cov,
                                        mode,
                                        opacity,
                                        smask,
                                        surf_ptr,
                                        gs_ptr,
                                        ga_ptr,
                                        is_rgb8,
                                        premul,
                                    );
                                }
                            }
                            continue;
                        };
                        let s_clamped = if s < 0.0 {
                            if ext0 { 0.0 } else {
                                if !no_bbox_bg {
                                    if let Some(bg) = bg_rgb {
                                        write_type3_pixel(
                                            srow + px,
                                            bg,
                                            cov,
                                            mode,
                                            opacity,
                                            smask,
                                            surf_ptr,
                                            gs_ptr,
                                            ga_ptr,
                                            is_rgb8,
                                            premul,
                                        );
                                    }
                                }
                                continue;
                            }
                        } else if s > 1.0 {
                            if ext1 { 1.0 } else {
                                if !no_bbox_bg {
                                    if let Some(bg) = bg_rgb {
                                        write_type3_pixel(
                                            srow + px,
                                            bg,
                                            cov,
                                            mode,
                                            opacity,
                                            smask,
                                            surf_ptr,
                                            gs_ptr,
                                            ga_ptr,
                                            is_rgb8,
                                            premul,
                                        );
                                    }
                                }
                                continue;
                            }
                        } else {
                            s
                        };
                        write_type3_pixel(
                            srow + px,
                            sample_lut3(tbl, s_clamped),
                            cov,
                            mode,
                            opacity,
                            smask,
                            surf_ptr,
                            gs_ptr,
                            ga_ptr,
                            is_rgb8,
                            premul,
                        );
                    }
                }
            });
            return Ok(());
        }
    }

    let mut fout = [0.0f64; 32];

    for py in bbox[1]..bbox[3] {
        let srow = py * w;
        for px in bbox[0]..bbox[2] {
            let cov = pixel_cov(px, py, w, path_mask, clip);
            if cov <= 0.0 {
                continue;
            }
            let (sx, sy) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
            if let Some(bb) = sh_bbox {
                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            }
            let px0 = sx - cx0;
            let py0 = sy - cy0;
            let b = -2.0 * (px0 * dx + py0 * dy + r0 * dr);
            let c = px0 * px0 + py0 * py0 - r0 * r0;

            let s_opt = if a.abs() < eps_a {
                if b.abs() > eps_a {
                    let s = -c / b;
                    if r0 + s * dr >= 0.0 { Some(s) } else { None }
                } else {
                    None
                }
            } else {
                let disc = b * b - 4.0 * a * c;
                if disc < 0.0 {
                    None
                } else {
                    let sd = disc.sqrt();
                    let s_hi = (-b + sd) * inv_2a;
                    let s_lo = (-b - sd) * inv_2a;
                    let (big, small) = if s_hi >= s_lo {
                        (s_hi, s_lo)
                    } else {
                        (s_lo, s_hi)
                    };
                    let valid = |s: f64| {
                        r0 + s * dr >= -1e-9 && (s >= 0.0 || ext0) && (s <= 1.0 || ext1)
                    };
                    if valid(big) {
                        Some(big)
                    } else if valid(small) {
                        Some(small)
                    } else {
                        None
                    }
                }
            };

            let Some(s) = s_opt else {
                if let Some(bg) = bg_rgb {
                    surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                }
                continue;
            };
            let s_clamped = if s < 0.0 {
                if ext0 {
                    0.0
                } else {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            } else if s > 1.0 {
                if ext1 {
                    1.0
                } else {
                    if let Some(bg) = bg_rgb {
                        surface.composite_pixel(srow + px, bg, cov, opacity, mode, smask);
                    }
                    continue;
                }
            } else {
                s
            };
            let rgb = if let Some(ref tbl) = lut {
                sample_lut3(tbl, s_clamped)
            } else {
                let t = t0 + s_clamped * (t1 - t0);
                let n = func.eval(&[t], &mut fout);
                cs.to_rgb(&fout[..n])
            };
            surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Mesh Bit Reader & Gouraud Triangle Rasterizer (Types 4, 5, 6, 7)
// -----------------------------------------------------------------------------

struct MeshBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> MeshBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len() * 8,
        }
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit_pos + n > self.total_bits {
            return None;
        }
        let mut v = 0u64;
        let mut rem = n;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = (8 - bit_off).min(rem);
            let shift = 8 - bit_off - avail;
            let mask = ((1u16 << avail) - 1) as u8;
            let bits = (self.data[byte_idx] >> shift) & mask;
            v = (v << avail) | (bits as u64);
            self.bit_pos += avail;
            rem -= avail;
        }
        Some(v as u32)
    }

    /// Advance to the next byte boundary if not already byte-aligned (ISO 32000-1 §8.7.4.5.5).
    #[inline(always)]
    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }
}

#[derive(Clone, Copy)]
struct MeshVertex {
    x: f64,
    y: f64,
    c: [f32; 4],
}

fn read_mesh_coord(br: &mut MeshBits<'_>, bpc: usize, xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Option<(f64, f64)> {
    let denom = if bpc >= 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bpc) - 1) as f64
    };
    let rx = br.read_bits(bpc)? as f64;
    let ry = br.read_bits(bpc)? as f64;
    let x = xmin + (rx / denom) * (xmax - xmin);
    let y = ymin + (ry / denom) * (ymax - ymin);
    Some((x, y))
}

const MAX_MESH_VERTS: usize = 12_000_000;
const MAX_TYPE4_TRIANGLES: usize = 2_000_000;
const MAX_TYPE67_PATCHES: usize = 1_000_000;
const MESH_FUNC_LUT_LEN: usize = 1024;

/// Precompute a 1024-entry sRGB LUT over `[cmin, cmax]` for 1-channel non-DeviceGray mesh shadings
/// without `/Function` (e.g. `/Separation`, 1-ch `/DeviceN`, `/CalGray`, 1-ch `/ICCBased`) so tint
/// values are interpolated linearly in shading color space BEFORE `cs.to_rgb` (ISO 32000-1 §8.7.4.3).
fn build_mesh_cs1_lut(cs: &ColorSpace, decode: &[f64]) -> Vec<[f32; 3]> {
    let cmin = decode.get(4).copied().unwrap_or(0.0);
    let cmax = decode.get(5).copied().unwrap_or(1.0);
    let span = cmax - cmin;
    let mut lut = Vec::with_capacity(MESH_FUNC_LUT_LEN);
    for i in 0..MESH_FUNC_LUT_LEN {
        let u = i as f64 / (MESH_FUNC_LUT_LEN - 1) as f64;
        let t = cmin + u * span;
        lut.push(cs.to_rgb(&[t]));
    }
    lut
}

/// Precompute a 1024-entry sRGB LUT over `[cmin, cmax]` for parametric mesh shadings with `/Function`
/// (ISO 32000-1 §8.7.4.5.5: interpolate scalar `t` per pixel, THEN evaluate `/Function(t)`!).
fn build_mesh_func_lut(
    func: &ShadingFunc,
    cs: &ColorSpace,
    decode: &[f64],
) -> Vec<[f32; 3]> {
    let cmin = decode.get(4).copied().unwrap_or(0.0);
    let cmax = decode.get(5).copied().unwrap_or(1.0);
    let span = cmax - cmin;
    let mut lut = Vec::with_capacity(MESH_FUNC_LUT_LEN);
    let mut out = [0.0f64; 32];
    for i in 0..MESH_FUNC_LUT_LEN {
        let u = i as f64 / (MESH_FUNC_LUT_LEN - 1) as f64;
        let t = cmin + u * span;
        let m = func.eval(&[t], &mut out);
        lut.push(cs.to_rgb(&out[..m]));
    }
    lut
}

#[inline(always)]
fn sample_mesh_lut(lut: &[[f32; 3]], u: f32) -> [f32; 3] {
    let f = u.clamp(0.0, 1.0) * (MESH_FUNC_LUT_LEN - 1) as f32;
    let idx = (f as usize).min(MESH_FUNC_LUT_LEN - 1);
    let next = (idx + 1).min(MESH_FUNC_LUT_LEN - 1);
    let frac = f - idx as f32;
    let c0 = lut[idx];
    let c1 = lut[next];
    [
        c0[0] + (c1[0] - c0[0]) * frac,
        c0[1] + (c1[1] - c0[1]) * frac,
        c0[2] + (c1[2] - c0[2]) * frac,
    ]
}

fn read_mesh_color(
    br: &mut MeshBits<'_>,
    bpcomp: usize,
    ncomp: usize,
    decode: &[f64],
    cs: &ColorSpace,
    has_func: bool,
    keep_raw_comps: bool,
) -> Option<[f32; 4]> {
    let denom = if bpcomp >= 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bpcomp) - 1) as f64
    };
    if has_func {
        // Store normalized parameter `u in [0, 1]` in `c[0]` so per-pixel barycentric
        // interpolation evaluates `/Function(t)` accurately via the 1024-entry LUT!
        let raw = br.read_bits(bpcomp)? as f64;
        let u = (raw / denom).clamp(0.0, 1.0) as f32;
        return Some([u, 0.0, 0.0, 0.0]);
    }
    let mut vals = [0.0f64; 32];
    let cnt = ncomp.min(32);
    for i in 0..cnt {
        let raw = br.read_bits(bpcomp)? as f64;
        let cmin = decode.get(4 + i * 2).copied().unwrap_or(0.0);
        let cmax = decode.get(4 + i * 2 + 1).copied().unwrap_or(1.0);
        vals[i] = cmin + (raw / denom) * (cmax - cmin);
    }
    if keep_raw_comps && cnt <= 4 {
        return Some([
            vals[0] as f32,
            vals[1] as f32,
            vals[2] as f32,
            vals[3] as f32,
        ]);
    }
    let rgb = cs.to_rgb(&vals[..cnt]);
    Some([rgb[0], rgb[1], rgb[2], 0.0])
}

/// Compute exact horizontal scanline interval `[x_min, x_max]` where `y = fy` intersects triangle `(p0, p1, p2)`.
#[inline(always)]
fn tri_scanline_x_range(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    fy: f64,
) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let edges = [(x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)];
    for &(ax, ay, bx, by) in &edges {
        if (ay <= fy && by >= fy) || (by <= fy && ay >= fy) {
            let dy = by - ay;
            if dy.abs() < 1e-12 {
                lo = lo.min(ax).min(bx);
                hi = hi.max(ax).max(bx);
            } else {
                let x = ax + (fy - ay) * (bx - ax) / dy;
                if x < lo {
                    lo = x;
                }
                if x > hi {
                    hi = x;
                }
            }
        }
    }
    if lo <= hi {
        Some((lo, hi))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_gouraud_triangle(
    v0: MeshVertex,
    v1: MeshVertex,
    v2: MeshVertex,
    func_lut: Option<&[[f32; 3]]>,
    interp_cs: Option<(&ColorSpace, usize)>,
    sh_bbox_clip: Option<([f64; 4], Matrix)>,
    bbox: [usize; 4],
    surface: &mut Surface,
    mesh_buf: Option<&mut [[f32; 4]]>,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) {
    let area = (v1.x - v0.x) * (v2.y - v0.y) - (v2.x - v0.x) * (v1.y - v0.y);
    if area.abs() < 1e-9 {
        return;
    }
    let min_x = v0.x.min(v1.x).min(v2.x);
    let max_x = v0.x.max(v1.x).max(v2.x);
    let min_y = v0.y.min(v1.y).min(v2.y);
    let max_y = v0.y.max(v1.y).max(v2.y);

    let bx0 = (min_x.floor().max(0.0) as usize).max(bbox[0]).min(bbox[2]);
    let bx1 = (max_x.ceil().max(0.0) as usize).min(bbox[2]);
    let y0 = (min_y.floor().max(0.0) as usize).max(bbox[1]).min(bbox[3]);
    let y1 = (max_y.ceil().max(0.0) as usize).min(bbox[3]);
    if bx0 >= bx1 || y0 >= y1 {
        return;
    }

    let inv_area = 1.0 / area;
    let w = surface.width;
    let bw = bbox[2] - bbox[0];

    if let Some(mbuf) = mesh_buf {
        for py in y0..y1 {
            let fy = py as f64 + 0.5;
            let Some((sx_lo, sx_hi)) =
                tri_scanline_x_range(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, fy)
            else {
                continue;
            };
            let x0 = ((sx_lo - 1.0).floor().max(0.0) as usize).max(bx0).min(bx1);
            let x1 = ((sx_hi + 1.0).ceil().max(0.0) as usize).min(bx1);
            if x0 >= x1 {
                continue;
            }
            let mrow = (py - bbox[1]) * bw;
            for px in x0..x1 {
                let fx = px as f64 + 0.5;
                let w0 = ((v1.x - fx) * (v2.y - fy) - (v2.x - fx) * (v1.y - fy)) * inv_area;
                let w1 = ((v2.x - fx) * (v0.y - fy) - (v0.x - fx) * (v2.y - fy)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                    if let Some((bb, inv_m)) = sh_bbox_clip {
                        let (sx, sy) = inv_m.transform(fx, fy);
                        if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                            continue;
                        }
                    }
                    let f0 = w0.clamp(0.0, 1.0) as f32;
                    let f1 = w1.clamp(0.0, 1.0) as f32;
                    let f2 = w2.clamp(0.0, 1.0) as f32;
                    let rgb = if let Some(lut) = func_lut {
                        let u = f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0];
                        sample_mesh_lut(lut, u)
                    } else if let Some((cs_ref, nc)) = interp_cs {
                        let iv = [
                            (f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0]) as f64,
                            (f0 * v0.c[1] + f1 * v1.c[1] + f2 * v2.c[1]) as f64,
                            (f0 * v0.c[2] + f1 * v1.c[2] + f2 * v2.c[2]) as f64,
                            (f0 * v0.c[3] + f1 * v1.c[3] + f2 * v2.c[3]) as f64,
                        ];
                        cs_ref.to_rgb(&iv[..nc])
                    } else {
                        [
                            (f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0]).clamp(0.0, 1.0),
                            (f0 * v0.c[1] + f1 * v1.c[1] + f2 * v2.c[1]).clamp(0.0, 1.0),
                            (f0 * v0.c[2] + f1 * v1.c[2] + f2 * v2.c[2]).clamp(0.0, 1.0),
                        ]
                    };
                    mbuf[mrow + (px - bbox[0])] = [rgb[0], rgb[1], rgb[2], 1.0];
                }
            }
        }
        return;
    }

    for py in y0..y1 {
        let fy = py as f64 + 0.5;
        let Some((sx_lo, sx_hi)) =
            tri_scanline_x_range(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, fy)
        else {
            continue;
        };
        let x0 = ((sx_lo - 1.0).floor().max(0.0) as usize).max(bx0).min(bx1);
        let x1 = ((sx_hi + 1.0).ceil().max(0.0) as usize).min(bx1);
        if x0 >= x1 {
            continue;
        }
        let srow = py * w;
        for px in x0..x1 {
            let fx = px as f64 + 0.5;
            let w0 = ((v1.x - fx) * (v2.y - fy) - (v2.x - fx) * (v1.y - fy)) * inv_area;
            let w1 = ((v2.x - fx) * (v0.y - fy) - (v0.x - fx) * (v2.y - fy)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                if let Some((bb, inv_m)) = sh_bbox_clip {
                    let (sx, sy) = inv_m.transform(fx, fy);
                    if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                        continue;
                    }
                }
                let cov = pixel_cov(px, py, w, path_mask, clip);
                if cov <= 0.0 {
                    continue;
                }
                let f0 = w0.clamp(0.0, 1.0) as f32;
                let f1 = w1.clamp(0.0, 1.0) as f32;
                let f2 = w2.clamp(0.0, 1.0) as f32;
                let rgb = if let Some(lut) = func_lut {
                    let u = f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0];
                    sample_mesh_lut(lut, u)
                } else if let Some((cs_ref, nc)) = interp_cs {
                    let iv = [
                        (f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0]) as f64,
                        (f0 * v0.c[1] + f1 * v1.c[1] + f2 * v2.c[1]) as f64,
                        (f0 * v0.c[2] + f1 * v1.c[2] + f2 * v2.c[2]) as f64,
                        (f0 * v0.c[3] + f1 * v1.c[3] + f2 * v2.c[3]) as f64,
                    ];
                    cs_ref.to_rgb(&iv[..nc])
                } else {
                    [
                        (f0 * v0.c[0] + f1 * v1.c[0] + f2 * v2.c[0]).clamp(0.0, 1.0),
                        (f0 * v0.c[1] + f1 * v1.c[1] + f2 * v2.c[1]).clamp(0.0, 1.0),
                        (f0 * v0.c[2] + f1 * v1.c[2] + f2 * v2.c[2]).clamp(0.0, 1.0),
                    ]
                };
                surface.composite_pixel(srow + px, rgb, cov, opacity, mode, smask);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_type4(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    sh_bbox: Option<[f64; 4]>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let st = sh
        .as_stream()
        .ok_or_else(|| PdfError::Syntax("Type 4 shading must be a stream".into()))?;
    let bpc = dict_get(&st.dict, b"BitsPerCoordinate")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(16)
        .clamp(1, 32) as usize;
    let bpcomp = dict_get(&st.dict, b"BitsPerComponent")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(8)
        .clamp(1, 16) as usize;
    let bpf = dict_get(&st.dict, b"BitsPerFlag")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(8)
        .clamp(1, 8) as usize;
    let decode = read_f64_arr(doc, sh, b"Decode").unwrap_or_else(|| vec![0.0, 1.0, 0.0, 1.0]);
    if decode.len() < 4 {
        return Ok(());
    }
    let func = sh
        .dict_get(b"Function")
        .and_then(|o| ShadingFunc::from_obj(doc, o).ok());
    let func_lut = match func.as_ref() {
        Some(f) => Some(build_mesh_func_lut(f, cs, &decode)),
        None if cs.num_components() == 1 && !matches!(cs, ColorSpace::DeviceGray) => {
            Some(build_mesh_cs1_lut(cs, &decode))
        }
        None => None,
    };
    let ncomp = if func.is_some() { 1 } else { cs.num_components().max(1) };

    let raw = doc.decode_stream(st, 256 * 1024 * 1024)?;
    let mut br = MeshBits::new(&raw);

    let mut va: Option<MeshVertex> = None;
    let mut vb: Option<MeshVertex> = None;
    let mut vc: Option<MeshVertex> = None;

    let has_func = func_lut.is_some();
    let keep_raw = !has_func
        && !matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray)
        && (2..=4).contains(&ncomp);
    let interp_cs = if keep_raw { Some((cs, ncomp)) } else { None };
    // ISO 32000-1 §8.7.4.5.5: each vertex in a Type 4 shading stream begins on a byte boundary
    // (padded with 0 bits after the last color component if flag+coords+colors isn't a multiple of 8).
    let read_v = |br: &mut MeshBits<'_>| -> Option<MeshVertex> {
        let (x, y) = read_mesh_coord(br, bpc, decode[0], decode[1], decode[2], decode[3])?;
        let c = read_mesh_color(br, bpcomp, ncomp, &decode, cs, has_func, keep_raw)?;
        br.align_byte();
        let (dx, dy) = ctm.transform(x, y);
        Some(MeshVertex { x: dx, y: dy, c })
    };

    // Tightly crop mesh working bbox using mandatory `/Decode` coordinate bounds `[xmin, xmax, ymin, ymax]`
    // so repeated small meshes with `/ca < 1` never allocate full-page 16 MB scratch buffers!
    let bbox = {
        let corners = [
            ctm.transform(decode[0], decode[2]),
            ctm.transform(decode[1], decode[2]),
            ctm.transform(decode[1], decode[3]),
            ctm.transform(decode[0], decode[3]),
        ];
        let mx0 = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let my0 = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let mx1 = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        let my1 = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        [
            bbox[0].max(mx0).min(bbox[2]),
            bbox[1].max(my0).min(bbox[3]),
            bbox[2].min(mx1.saturating_add(1)),
            bbox[3].min(my1.saturating_add(1)),
        ]
    };
    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        return Ok(());
    }

    // `A3-MEDIO-04`: exact rotated `/BBox` clip; `A3-ALTO-12`: opaque intermediate `mesh_buf`
    // avoids double-blending shared triangle seams when alpha < 1 or non-Normal blend!
    let sh_bbox_clip = sh_bbox.and_then(|bb| ctm.invert().map(|inv| (bb, inv)));
    let bw = bbox[2].saturating_sub(bbox[0]);
    let bh = bbox[3].saturating_sub(bbox[1]);
    let need_buf = (opacity < 0.9999
        || mode != BlendMode::Normal
        || smask.is_some()
        || surface.knockout
        || !surface.isolated)
        && bw.saturating_mul(bh) <= 16_000_000;
    let mut mesh_buf: Option<Vec<[f32; 4]>> = if need_buf {
        Some(vec![[0.0; 4]; bw * bh])
    } else {
        None
    };

    // ISO 32000-1 §8.7.4.5.5: Type 4 vertex stream is bit-packed continuously without byte padding
    // between vertices (padding occurs only at the end of the entire stream); high-order flag bits are ignored.
    let mut tri_count = 0usize;
    while let Some(raw_flag) = br.read_bits(bpf) {
        let flag = raw_flag & 3;
        if tri_count >= MAX_TYPE4_TRIANGLES {
            break;
        }
        let Some(v) = read_v(&mut br) else { break };
        match flag {
            0 => {
                let Some(f1) = br.read_bits(bpf) else { break };
                let _ = f1;
                let Some(v1) = read_v(&mut br) else { break };
                let Some(f2) = br.read_bits(bpf) else { break };
                let _ = f2;
                let Some(v2) = read_v(&mut br) else { break };
                rasterize_gouraud_triangle(
                    v,
                    v1,
                    v2,
                    func_lut.as_deref(),
                    interp_cs,
                    sh_bbox_clip,
                    bbox,
                    surface,
                    mesh_buf.as_deref_mut(),
                    path_mask,
                    clip,
                    opacity,
                    mode,
                    smask,
                );
                va = Some(v);
                vb = Some(v1);
                vc = Some(v2);
                tri_count += 1;
            }
            1 => {
                if let (Some(b), Some(c)) = (vb, vc) {
                    rasterize_gouraud_triangle(
                        b,
                        c,
                        v,
                        func_lut.as_deref(),
                        interp_cs,
                        sh_bbox_clip,
                        bbox,
                        surface,
                        mesh_buf.as_deref_mut(),
                        path_mask,
                        clip,
                        opacity,
                        mode,
                        smask,
                    );
                    va = Some(b);
                    vb = Some(c);
                    vc = Some(v);
                    tri_count += 1;
                }
            }
            2 => {
                if let (Some(a), Some(c)) = (va, vc) {
                    rasterize_gouraud_triangle(
                        a,
                        c,
                        v,
                        func_lut.as_deref(),
                        interp_cs,
                        sh_bbox_clip,
                        bbox,
                        surface,
                        mesh_buf.as_deref_mut(),
                        path_mask,
                        clip,
                        opacity,
                        mode,
                        smask,
                    );
                    vb = Some(c);
                    vc = Some(v);
                    tri_count += 1;
                }
            }
            _ => break,
        }
    }
    if let Some(mbuf) = mesh_buf {
        let w = surface.width;
        for dr in 0..bh {
            let py = bbox[1] + dr;
            let srow = py * w;
            let mrow = dr * bw;
            for dc in 0..bw {
                let mp = mbuf[mrow + dc];
                if mp[3] <= 0.0 {
                    continue;
                }
                let px = bbox[0] + dc;
                let cov = pixel_cov(px, py, w, path_mask, clip);
                if cov > 0.0 {
                    surface.composite_pixel(srow + px, [mp[0], mp[1], mp[2]], cov, opacity, mode, smask);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn paint_type5(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    sh_bbox: Option<[f64; 4]>,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let st = sh
        .as_stream()
        .ok_or_else(|| PdfError::Syntax("Type 5 shading must be a stream".into()))?;
    let bpc = dict_get(&st.dict, b"BitsPerCoordinate")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(16)
        .clamp(1, 32) as usize;
    let bpcomp = dict_get(&st.dict, b"BitsPerComponent")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(8)
        .clamp(1, 16) as usize;
    let vpr = dict_get(&st.dict, b"VerticesPerRow")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(0)
        .clamp(0, 1_000_000) as usize;
    if vpr < 2 {
        return Ok(());
    }
    let decode = read_f64_arr(doc, sh, b"Decode").unwrap_or_else(|| vec![0.0, 1.0, 0.0, 1.0]);
    if decode.len() < 4 {
        return Ok(());
    }
    let func = sh
        .dict_get(b"Function")
        .and_then(|o| ShadingFunc::from_obj(doc, o).ok());
    let func_lut = match func.as_ref() {
        Some(f) => Some(build_mesh_func_lut(f, cs, &decode)),
        None if cs.num_components() == 1 && !matches!(cs, ColorSpace::DeviceGray) => {
            Some(build_mesh_cs1_lut(cs, &decode))
        }
        None => None,
    };
    let ncomp = if func.is_some() { 1 } else { cs.num_components().max(1) };

    let raw = doc.decode_stream(st, 256 * 1024 * 1024)?;

    // Fast path for byte-aligned Type 5 lattice meshes (like `malla` 3000×3000 = 18M triangles!):
    // Decode vertices directly into compact `f32` grid, then rasterize in parallel across horizontal bands
    // preserving 100% exact painter's order!
    let is_fast_rgb = func.is_none()
        && matches!(cs, ColorSpace::DeviceRGB)
        && (bpc == 16 || bpc == 8 || bpc == 24 || bpc == 32)
        && bpcomp == 8
        && ncomp == 3;

    let has_func = func_lut.is_some();
    let keep_raw = !has_func
        && !matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray)
        && (2..=4).contains(&ncomp);
    let interp_cs = if keep_raw { Some((cs, ncomp)) } else { None };
    let mut verts: Vec<[f32; 6]> = Vec::new(); // [x, y, c0, c1, c2, c3]
    let nrows: usize;

    if is_fast_rgb {
        let coord_bytes = bpc / 8;
        let v_stride = coord_bytes * 2 + 3;
        let row_bytes = vpr.saturating_mul(v_stride);
        if row_bytes == 0 {
            return Ok(());
        }
        nrows = (raw.len() / row_bytes).min(MAX_MESH_VERTS / vpr);
        if nrows < 2 {
            return Ok(());
        }
        verts.reserve(nrows * vpr);
        let c_denom = if bpc == 32 {
            u32::MAX as f64
        } else {
            ((1u64 << bpc) - 1) as f64
        };
        let (xmin, xspan) = (decode[0], decode[1] - decode[0]);
        let (ymin, yspan) = (decode[2], decode[3] - decode[2]);
        let (r0, rs) = (decode.get(4).copied().unwrap_or(0.0) as f32, (decode.get(5).copied().unwrap_or(1.0) - decode.get(4).copied().unwrap_or(0.0)) as f32 / 255.0);
        let (g0, gs) = (decode.get(6).copied().unwrap_or(0.0) as f32, (decode.get(7).copied().unwrap_or(1.0) - decode.get(6).copied().unwrap_or(0.0)) as f32 / 255.0);
        let (b0, bs) = (decode.get(8).copied().unwrap_or(0.0) as f32, (decode.get(9).copied().unwrap_or(1.0) - decode.get(8).copied().unwrap_or(0.0)) as f32 / 255.0);
        let [ma, mb, mc, md, me, mf] = ctm.0;

        let mut p = 0usize;
        for _ in 0..(nrows * vpr) {
            let (rx, ry) = match bpc {
                16 => (
                    u16::from_be_bytes([raw[p], raw[p + 1]]) as f64,
                    u16::from_be_bytes([raw[p + 2], raw[p + 3]]) as f64,
                ),
                8 => (raw[p] as f64, raw[p + 1] as f64),
                24 => (
                    (((raw[p] as u32) << 16) | ((raw[p + 1] as u32) << 8) | raw[p + 2] as u32) as f64,
                    (((raw[p + 3] as u32) << 16) | ((raw[p + 4] as u32) << 8) | raw[p + 5] as u32) as f64,
                ),
                _ => (
                    u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as f64,
                    u32::from_be_bytes([raw[p + 4], raw[p + 5], raw[p + 6], raw[p + 7]]) as f64,
                ),
            };
            let cp = p + coord_bytes * 2;
            let ux = xmin + (rx / c_denom) * xspan;
            let uy = ymin + (ry / c_denom) * yspan;
            let dx = (ma * ux + mc * uy + me) as f32;
            let dy = (mb * ux + md * uy + mf) as f32;
            let r = (r0 + raw[cp] as f32 * rs).clamp(0.0, 1.0);
            let g = (g0 + raw[cp + 1] as f32 * gs).clamp(0.0, 1.0);
            let b = (b0 + raw[cp + 2] as f32 * bs).clamp(0.0, 1.0);
            verts.push([dx, dy, r, g, b, 0.0]);
            p += v_stride;
        }
    } else {
        // ISO 32000-1 §8.7.4.5.6: Type 5 vertices are bit-packed continuously without inter-vertex padding.
        // Strictly cap total vertices at `MAX_MESH_VERTS` to stop multi-GB 1-bit mesh bombs!
        let mut br = MeshBits::new(&raw);
        let mut nr = 0usize;
        let max_rows = MAX_MESH_VERTS / vpr;
        while nr < max_rows {
            let start_len = verts.len();
            for _ in 0..vpr {
                let Some((x, y)) =
                    read_mesh_coord(&mut br, bpc, decode[0], decode[1], decode[2], decode[3])
                else {
                    break;
                };
                let Some(vc) = read_mesh_color(&mut br, bpcomp, ncomp, &decode, cs, has_func, keep_raw)
                else {
                    break;
                };
                let (dx, dy) = ctm.transform(x, y);
                verts.push([dx as f32, dy as f32, vc[0], vc[1], vc[2], vc[3]]);
            }
            if verts.len() - start_len < vpr {
                verts.truncate(start_len);
                break;
            }
            nr += 1;
        }
        nrows = nr;
    }

    if nrows < 2 {
        return Ok(());
    }

    // Precompute per-mesh-row `[min_y, max_y]` so each screen band skips non-overlapping mesh rows in O(1)!
    let mut row_y_bounds = vec![(f32::INFINITY, f32::NEG_INFINITY); nrows];
    for r in 0..nrows {
        let base = r * vpr;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for c in 0..vpr {
            let y = verts[base + c][1];
            if y < lo { lo = y; }
            if y > hi { hi = y; }
        }
        row_y_bounds[r] = (lo, hi);
    }

    // Tightly crop mesh working bbox using mandatory `/Decode` coordinate bounds `[xmin, xmax, ymin, ymax]`!
    let bbox = {
        let corners = [
            ctm.transform(decode[0], decode[2]),
            ctm.transform(decode[1], decode[2]),
            ctm.transform(decode[1], decode[3]),
            ctm.transform(decode[0], decode[3]),
        ];
        let mx0 = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let my0 = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let mx1 = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        let my1 = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        [
            bbox[0].max(mx0).min(bbox[2]),
            bbox[1].max(my0).min(bbox[3]),
            bbox[2].min(mx1.saturating_add(1)),
            bbox[3].min(my1.saturating_add(1)),
        ]
    };
    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        return Ok(());
    }

    // Parallel horizontal screen-band rasterization (100% exact painter's order, zero locks!)
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    let bx0 = bbox[0];
    let by0 = bbox[1];
    let n_threads = crate::pool::available_threads().min(bh.max(1));
    let rows_per = (bh + n_threads - 1) / n_threads;

    let mut mesh_buf = vec![[0.0f32; 4]; bw * bh];
    let verts_ref = &verts;
    let rbounds_ref = &row_y_bounds;
    let func_lut_ref = func_lut.as_deref();

    crate::pool::parallel_chunks_mut(&mut mesh_buf, rows_per * bw, |tid, chunk| {
        let band_y0 = by0 + tid * rows_per;
        let band_h = chunk.len() / bw;
        let band_y1 = band_y0 + band_h;
        let band_y0_f = band_y0 as f32;
        let band_y1_f = band_y1 as f32;
        let bx0_f = bx0 as f32;
        let bx1_f = (bx0 + bw) as f32;

        {
                for r in 0..(nrows - 1) {
                    let y_lo = rbounds_ref[r].0.min(rbounds_ref[r + 1].0);
                    let y_hi = rbounds_ref[r].1.max(rbounds_ref[r + 1].1);
                    if y_hi < band_y0_f || y_lo >= band_y1_f {
                        continue;
                    }
                    let r0 = r * vpr;
                    let r1 = (r + 1) * vpr;
                    for j in 0..(vpr - 1) {
                        let a = verts_ref[r0 + j];
                        let b = verts_ref[r0 + j + 1];
                        let c = verts_ref[r1 + j];
                        let d = verts_ref[r1 + j + 1];
                        let q_ymin = a[1].min(b[1]).min(c[1]).min(d[1]);
                        let q_ymax = a[1].max(b[1]).max(c[1]).max(d[1]);
                        if q_ymax < band_y0_f || q_ymin >= band_y1_f {
                            continue;
                        }
                        let q_xmin = a[0].min(b[0]).min(c[0]).min(d[0]);
                        let q_xmax = a[0].max(b[0]).max(c[0]).max(d[0]);
                        if q_xmax < bx0_f || q_xmin >= bx1_f {
                            continue;
                        }
                        raster_tri_band(a, b, c, func_lut_ref, interp_cs, bx0, bw, band_y0, band_y1, chunk);
                        raster_tri_band(b, d, c, func_lut_ref, interp_cs, bx0, bw, band_y0, band_y1, chunk);
                    }
                }
        }
    });

    // Single pass composite of completed shading buffer onto `surface`!
    let sh_bbox_clip = sh_bbox.and_then(|bb| ctm.invert().map(|inv| (bb, inv)));
    let w = surface.width;
    for dr in 0..bh {
        let py = by0 + dr;
        let srow = py * w;
        let mrow = dr * bw;
        for dc in 0..bw {
            let mp = mesh_buf[mrow + dc];
            if mp[3] <= 0.0 {
                continue;
            }
            let px = bx0 + dc;
            if let Some((bb, inv_m)) = sh_bbox_clip {
                let (sx, sy) = inv_m.transform(px as f64 + 0.5, py as f64 + 0.5);
                if sx < bb[0] || sx > bb[2] || sy < bb[1] || sy > bb[3] {
                    continue;
                }
            }
            let cov = pixel_cov(px, py, w, path_mask, clip);
            if cov <= 0.0 {
                continue;
            }
            surface.composite_pixel(srow + px, [mp[0], mp[1], mp[2]], cov, opacity, mode, smask);
        }
    }
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn raster_tri_band(
    v0: [f32; 6],
    v1: [f32; 6],
    v2: [f32; 6],
    func_lut: Option<&[[f32; 3]]>,
    interp_cs: Option<(&ColorSpace, usize)>,
    bx0: usize,
    bw: usize,
    band_y0: usize,
    band_y1: usize,
    band: &mut [[f32; 4]],
) {
    let area = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]);
    if area.abs() < 1e-7 {
        return;
    }
    let min_x = v0[0].min(v1[0]).min(v2[0]);
    let max_x = v0[0].max(v1[0]).max(v2[0]);
    let min_y = v0[1].min(v1[1]).min(v2[1]);
    let max_y = v0[1].max(v1[1]).max(v2[1]);

    // Pixel centers are at `px + 0.5, py + 0.5`: only integers with `px + 0.5 in [min_x, max_x]` can be hit!
    let tri_x0 = ((min_x - 0.5).ceil().max(bx0 as f32) as usize).min(bx0 + bw);
    let tri_x1 = (((max_x - 0.5).floor() + 1.0).max(0.0) as usize).min(bx0 + bw);
    let y0 = ((min_y - 0.5).ceil().max(band_y0 as f32) as usize).min(band_y1);
    let y1 = (((max_y - 0.5).floor() + 1.0).max(0.0) as usize).min(band_y1);
    if tri_x0 >= tri_x1 || y0 >= y1 {
        return;
    }

    let inv_area = 1.0 / area;
    let dw0 = (v1[1] - v2[1]) * inv_area;
    let dw1 = (v2[1] - v0[1]) * inv_area;
    let use_scanline_clip = (tri_x1 - tri_x0) > 8 && (y1 - y0) > 4;

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let (x0, x1) = if use_scanline_clip {
            let Some((sx_lo, sx_hi)) = tri_scanline_x_range(
                v0[0] as f64,
                v0[1] as f64,
                v1[0] as f64,
                v1[1] as f64,
                v2[0] as f64,
                v2[1] as f64,
                fy as f64,
            ) else {
                continue;
            };
            let lx0 = ((sx_lo - 1.0).floor().max(0.0) as usize).max(tri_x0).min(tri_x1);
            let lx1 = ((sx_hi + 1.0).ceil().max(0.0) as usize).min(tri_x1);
            if lx0 >= lx1 {
                continue;
            }
            (lx0, lx1)
        } else {
            (tri_x0, tri_x1)
        };
        let row = (py - band_y0) * bw;
        let fx0 = x0 as f32 + 0.5;
        let mut w0 = ((v1[0] - fx0) * (v2[1] - fy) - (v2[0] - fx0) * (v1[1] - fy)) * inv_area;
        let mut w1 = ((v2[0] - fx0) * (v0[1] - fy) - (v0[0] - fx0) * (v2[1] - fy)) * inv_area;

        for px in x0..x1 {
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let f0 = w0.clamp(0.0, 1.0);
                let f1 = w1.clamp(0.0, 1.0);
                let f2 = w2.clamp(0.0, 1.0);
                let rgb = if let Some(lut) = func_lut {
                    let u = f0 * v0[2] + f1 * v1[2] + f2 * v2[2];
                    sample_mesh_lut(lut, u)
                } else if let Some((cs_ref, nc)) = interp_cs {
                    let iv = [
                        (f0 * v0[2] + f1 * v1[2] + f2 * v2[2]) as f64,
                        (f0 * v0[3] + f1 * v1[3] + f2 * v2[3]) as f64,
                        (f0 * v0[4] + f1 * v1[4] + f2 * v2[4]) as f64,
                        (f0 * v0[5] + f1 * v1[5] + f2 * v2[5]) as f64,
                    ];
                    cs_ref.to_rgb(&iv[..nc])
                } else {
                    [
                        (f0 * v0[2] + f1 * v1[2] + f2 * v2[2]).clamp(0.0, 1.0),
                        (f0 * v0[3] + f1 * v1[3] + f2 * v2[3]).clamp(0.0, 1.0),
                        (f0 * v0[4] + f1 * v1[4] + f2 * v2[4]).clamp(0.0, 1.0),
                    ]
                };
                band[row + (px - bx0)] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
            w0 += dw0;
            w1 += dw1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_type6_or_7(
    doc: &Document,
    sh: &PdfObj,
    cs: &ColorSpace,
    ctm: Matrix,
    sh_bbox: Option<[f64; 4]>,
    is_tensor: bool,
    surface: &mut Surface,
    path_mask: Option<&CoverageMask>,
    clip: Option<&ClipMask>,
    bbox: [usize; 4],
    opacity: f32,
    mode: BlendMode,
    smask: Option<&SoftMask>,
) -> Result<()> {
    let st = sh
        .as_stream()
        .ok_or_else(|| PdfError::Syntax("Type 6/7 shading must be a stream".into()))?;
    let bpc = dict_get(&st.dict, b"BitsPerCoordinate")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(16)
        .clamp(1, 32) as usize;
    let bpcomp = dict_get(&st.dict, b"BitsPerComponent")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(8)
        .clamp(1, 16) as usize;
    let bpf = dict_get(&st.dict, b"BitsPerFlag")
        .and_then(|o| doc.resolve_i64(o))
        .unwrap_or(8)
        .clamp(1, 8) as usize;
    let decode = read_f64_arr(doc, sh, b"Decode").unwrap_or_else(|| vec![0.0, 1.0, 0.0, 1.0]);
    if decode.len() < 4 {
        return Ok(());
    }
    let func = sh
        .dict_get(b"Function")
        .and_then(|o| ShadingFunc::from_obj(doc, o).ok());
    let func_lut = match func.as_ref() {
        Some(f) => Some(build_mesh_func_lut(f, cs, &decode)),
        None if cs.num_components() == 1 && !matches!(cs, ColorSpace::DeviceGray) => {
            Some(build_mesh_cs1_lut(cs, &decode))
        }
        None => None,
    };
    let has_func = func_lut.is_some();
    let ncomp = if func.is_some() { 1 } else { cs.num_components().max(1) };
    let keep_raw = !has_func
        && !matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray)
        && (2..=4).contains(&ncomp);
    let interp_cs = if keep_raw { Some((cs, ncomp)) } else { None };

    let raw = doc.decode_stream(st, 256 * 1024 * 1024)?;
    let mut br = MeshBits::new(&raw);

    // Tightly crop patch mesh working bbox using mandatory `/Decode` coordinate bounds `[xmin, xmax, ymin, ymax]`!
    let bbox = {
        let corners = [
            ctm.transform(decode[0], decode[2]),
            ctm.transform(decode[1], decode[2]),
            ctm.transform(decode[1], decode[3]),
            ctm.transform(decode[0], decode[3]),
        ];
        let mx0 = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let my0 = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let mx1 = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        let my1 = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        [
            bbox[0].max(mx0).min(bbox[2]),
            bbox[1].max(my0).min(bbox[3]),
            bbox[2].min(mx1.saturating_add(1)),
            bbox[3].min(my1.saturating_add(1)),
        ]
    };
    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        return Ok(());
    }

    // `A3-MEDIO-04`: exact rotated `/BBox` clip; `A3-ALTO-12`: opaque intermediate `mesh_buf`
    // eliminates double-blending on subdivision seams & overlapping patches!
    let sh_bbox_clip = sh_bbox.and_then(|bb| ctm.invert().map(|inv| (bb, inv)));
    let bw = bbox[2].saturating_sub(bbox[0]);
    let bh = bbox[3].saturating_sub(bbox[1]);
    let need_buf = (opacity < 0.9999
        || mode != BlendMode::Normal
        || smask.is_some()
        || surface.knockout
        || !surface.isolated)
        && bw.saturating_mul(bh) <= 16_000_000;
    let mut mesh_buf: Option<Vec<[f32; 4]>> = if need_buf {
        Some(vec![[0.0; 4]; bw * bh])
    } else {
        None
    };

    // 4×4 tensor grid `p[u_idx][v_idx]` in device space + 4 corner colors [c00, c03, c33, c30]
    let mut prev_grid = [[(0.0f64, 0.0f64); 4]; 4];
    let mut prev_colors = [[0.0f32; 4]; 4];
    let mut has_prev = false;
    let mut patch_count = 0usize;
    let mut grid: Vec<MeshVertex> = Vec::new();

    // ISO 32000-1 §8.7.4.5.7/8: Type 6/7 patches are bit-packed continuously without inter-patch padding;
    // high-order bits of each flag field beyond the low 2 bits shall be ignored.
    while let Some(raw_flag) = br.read_bits(bpf) {
        let flag = raw_flag & 3;
        if patch_count >= MAX_TYPE67_PATCHES {
            break;
        }
        patch_count += 1;
        let mut p = [[(0.0f64, 0.0f64); 4]; 4];
        let mut c = [[0.0f32; 4]; 4];

        let npts = match (flag, is_tensor) {
            (0, false) => 12,
            (0, true) => 16,
            (1..=3, false) => 8,
            (1..=3, true) => 12,
            _ => break,
        };
        let ncolors = if flag == 0 { 4 } else { 2 };

        let mut pts = Vec::with_capacity(npts);
        let mut ok = true;
        for _ in 0..npts {
            if let Some((x, y)) = read_mesh_coord(&mut br, bpc, decode[0], decode[1], decode[2], decode[3]) {
                pts.push(ctm.transform(x, y));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        let mut cols = Vec::with_capacity(ncolors);
        for _ in 0..ncolors {
            if let Some(vc) = read_mesh_color(&mut br, bpcomp, ncomp, &decode, cs, has_func, keep_raw) {
                cols.push(vc);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }

        if flag == 0 {
            // Map boundary points in PDF Type 6/7 order onto 4×4 tensor grid
            // PDF order: p00, p01, p02, p03, p13, p23, p33, p32, p31, p30, p20, p10 [, p11, p12, p22, p21]
            p[0][0] = pts[0];
            p[0][1] = pts[1];
            p[0][2] = pts[2];
            p[0][3] = pts[3];
            p[1][3] = pts[4];
            p[2][3] = pts[5];
            p[3][3] = pts[6];
            p[3][2] = pts[7];
            p[3][1] = pts[8];
            p[3][0] = pts[9];
            p[2][0] = pts[10];
            p[1][0] = pts[11];
            if is_tensor {
                p[1][1] = pts[12];
                p[1][2] = pts[13];
                p[2][2] = pts[14];
                p[2][1] = pts[15];
            } else {
                compute_coons_interior(&mut p);
            }
            c = [cols[0], cols[1], cols[2], cols[3]];
        } else {
            if !has_prev {
                break;
            }
            // Attached edge from previous patch (flag 1, 2, or 3)
            match flag {
                1 => {
                    p[0][0] = prev_grid[0][3];
                    p[0][1] = prev_grid[1][3];
                    p[0][2] = prev_grid[2][3];
                    p[0][3] = prev_grid[3][3];
                    c[0] = prev_colors[1];
                    c[1] = prev_colors[2];
                }
                2 => {
                    p[0][0] = prev_grid[3][3];
                    p[0][1] = prev_grid[3][2];
                    p[0][2] = prev_grid[3][1];
                    p[0][3] = prev_grid[3][0];
                    c[0] = prev_colors[2];
                    c[1] = prev_colors[3];
                }
                _ => {
                    p[0][0] = prev_grid[3][0];
                    p[0][1] = prev_grid[2][0];
                    p[0][2] = prev_grid[1][0];
                    p[0][3] = prev_grid[0][0];
                    c[0] = prev_colors[3];
                    c[1] = prev_colors[0];
                }
            }
            p[1][3] = pts[0];
            p[2][3] = pts[1];
            p[3][3] = pts[2];
            p[3][2] = pts[3];
            p[3][1] = pts[4];
            p[3][0] = pts[5];
            p[2][0] = pts[6];
            p[1][0] = pts[7];
            if is_tensor {
                p[1][1] = pts[8];
                p[1][2] = pts[9];
                p[2][2] = pts[10];
                p[2][1] = pts[11];
            } else {
                compute_coons_interior(&mut p);
            }
            c[2] = cols[0];
            c[3] = cols[1];
        }

        // Viewport culling + curvature-adaptive `(steps_u, steps_v)` tessellation (`parches_treinta_mil`):
        // - Off-screen patches still update `prev_grid`/`prev_colors` for attached `flag=1..3` neighbors,
        //   then skip tessellation in O(1)!
        // - Flat/nearly-flat Bézier edges subdivide only as needed to keep Wang cubic sagitta <= 0.25 px
        //   (and nonlinear `/Function` color gradient <= 4 px/step), reducing 30,000 flat page-sized
        //   patches from 245.7M triangles to 60k triangles (~15 ms instead of >30 s)!
        let mut pmin_x = f64::INFINITY;
        let mut pmax_x = f64::NEG_INFINITY;
        let mut pmin_y = f64::INFINITY;
        let mut pmax_y = f64::NEG_INFINITY;
        for row in &p {
            for &(px_v, py_v) in row {
                if px_v < pmin_x { pmin_x = px_v; }
                if px_v > pmax_x { pmax_x = px_v; }
                if py_v < pmin_y { pmin_y = py_v; }
                if py_v > pmax_y { pmax_y = py_v; }
            }
        }
        if !pmin_x.is_finite()
            || !pmin_y.is_finite()
            || pmax_x < bbox[0] as f64 - 1.0
            || pmin_x > bbox[2] as f64 + 1.0
            || pmax_y < bbox[1] as f64 - 1.0
            || pmin_y > bbox[3] as f64 + 1.0
        {
            prev_grid = p;
            prev_colors = c;
            has_prev = true;
            continue;
        }

        // Wang's cubic flatness bound along u-curves (4 columns `j = 0..4`) and v-curves (4 rows `i = 0..4`):
        // max distance from cubic curve to chord <= (3/4) * max(|3*p1 - 2*p0 - p3|, |3*p2 - p0 - 2*p3|) / 3 = 0.25 * d_max.
        let cubic_dev = |a: (f64, f64), b: (f64, f64), c_pt: (f64, f64), d: (f64, f64)| -> f64 {
            let d1 = (3.0 * b.0 - 2.0 * a.0 - d.0).hypot(3.0 * b.1 - 2.0 * a.1 - d.1);
            let d2 = (3.0 * c_pt.0 - a.0 - 2.0 * d.0).hypot(3.0 * c_pt.1 - a.1 - 2.0 * d.1);
            0.25 * d1.max(d2)
        };
        let mut dev_u = 0.0f64;
        let mut dev_v = 0.0f64;
        let mut span_u = 0.0f64;
        let mut span_v = 0.0f64;
        for j in 0..4 {
            dev_u = dev_u.max(cubic_dev(p[0][j], p[1][j], p[2][j], p[3][j]));
            span_u = span_u.max((p[3][j].0 - p[0][j].0).hypot(p[3][j].1 - p[0][j].1));
        }
        for i in 0..4 {
            dev_v = dev_v.max(cubic_dev(p[i][0], p[i][1], p[i][2], p[i][3]));
            span_v = span_v.max((p[i][3].0 - p[i][0].0).hypot(p[i][3].1 - p[i][0].1));
        }
        // Also ensure bilinear corner-quad twist (`|p00 - p03 + p33 - p30|`) and nonlinear `/Function`
        // parametric variation have enough subdivisions!
        let twist = (p[0][0].0 - p[0][3].0 + p[3][3].0 - p[3][0].0)
            .hypot(p[0][0].1 - p[0][3].1 + p[3][3].1 - p[3][0].1);
        let color_diff_u = (0..4)
            .map(|k| (c[3][k] - c[0][k]).abs().max((c[2][k] - c[1][k]).abs()))
            .fold(0.0f32, f32::max);
        let color_diff_v = (0..4)
            .map(|k| (c[1][k] - c[0][k]).abs().max((c[2][k] - c[3][k]).abs()))
            .fold(0.0f32, f32::max);
        // Bilinear tensor-product interpolation over a quad (`(1-u)(1-v)c00 + u(1-v)c30 + (1-u)vc03 + uvc33`)
        // has cross-term `uv * (c00 - c03 + c33 - c30)` even on flat rectangles (`perf_shadings_mesh_patches`!),
        // plus geometric twist or nonlinear `/Function` / Lab / CMYK variation; only truly uniform-color
        // flat patches (`parches_treinta_mil` dummy patches) collapse to `1×1`!
        let nonlin_cs = has_func
            || interp_cs.map_or(false, |(cs_r, _)| {
                !matches!(cs_r, ColorSpace::DeviceRGB | ColorSpace::DeviceGray)
            });
        let color_cross = (0..4)
            .map(|k| (c[0][k] - c[1][k] + c[2][k] - c[3][k]).abs())
            .fold(0.0f32, f32::max);
        let any_color_var = color_diff_u > 1e-4 || color_diff_v > 1e-4;
        let min_u = if any_color_var && (color_cross > 1e-4 || twist > 0.25 || nonlin_cs) {
            ((span_u / 4.0).ceil() as usize).clamp(2, 32)
        } else if twist > 0.5 {
            ((twist.sqrt() * 2.0).ceil() as usize).clamp(2, 20)
        } else {
            1
        };
        let min_v = if any_color_var && (color_cross > 1e-4 || twist > 0.25 || nonlin_cs) {
            ((span_v / 4.0).ceil() as usize).clamp(2, 32)
        } else if twist > 0.5 {
            ((twist.sqrt() * 2.0).ceil() as usize).clamp(2, 20)
        } else {
            1
        };
        let steps_u: usize = (((dev_u / 0.20).sqrt().ceil() as usize).max(min_u)).clamp(1, 64);
        let steps_v: usize = (((dev_v / 0.20).sqrt().ceil() as usize).max(min_v)).clamp(1, 64);
        let stride = steps_v + 1;
        grid.clear();
        grid.resize(
            (steps_u + 1) * stride,
            MeshVertex {
                x: 0.0,
                y: 0.0,
                c: [0.0; 4],
            },
        );
        for iu in 0..=steps_u {
            let u = iu as f64 / steps_u as f64;
            let bu = bernstein3(u);
            for iv in 0..=steps_v {
                let v = iv as f64 / steps_v as f64;
                let bv = bernstein3(v);
                let mut sx = 0.0;
                let mut sy = 0.0;
                for i in 0..4 {
                    for j in 0..4 {
                        let w = bu[i] * bv[j];
                        sx += w * p[i][j].0;
                        sy += w * p[i][j].1;
                    }
                }
                let uf = u as f32;
                let vf = v as f32;
                let vc = [
                    (1.0 - uf) * (1.0 - vf) * c[0][0]
                        + (1.0 - uf) * vf * c[1][0]
                        + uf * vf * c[2][0]
                        + uf * (1.0 - vf) * c[3][0],
                    (1.0 - uf) * (1.0 - vf) * c[0][1]
                        + (1.0 - uf) * vf * c[1][1]
                        + uf * vf * c[2][1]
                        + uf * (1.0 - vf) * c[3][1],
                    (1.0 - uf) * (1.0 - vf) * c[0][2]
                        + (1.0 - uf) * vf * c[1][2]
                        + uf * vf * c[2][2]
                        + uf * (1.0 - vf) * c[3][2],
                    (1.0 - uf) * (1.0 - vf) * c[0][3]
                        + (1.0 - uf) * vf * c[1][3]
                        + uf * vf * c[2][3]
                        + uf * (1.0 - vf) * c[3][3],
                ];
                grid[iu * stride + iv] = MeshVertex { x: sx, y: sy, c: vc };
            }
        }
        // ISO 32000-1 §8.7.4.5.7: on a self-overlapping/folded patch, points with larger `v`
        // paint over points with smaller `v`, and for equal `v` larger `u` paints over smaller `u`.
        for iv in 0..steps_v {
            for iu in 0..steps_u {
                rasterize_gouraud_triangle(
                    grid[iu * stride + iv],
                    grid[(iu + 1) * stride + iv],
                    grid[iu * stride + iv + 1],
                    func_lut.as_deref(),
                    interp_cs,
                    sh_bbox_clip,
                    bbox,
                    surface,
                    mesh_buf.as_deref_mut(),
                    path_mask,
                    clip,
                    opacity,
                    mode,
                    smask,
                );
                rasterize_gouraud_triangle(
                    grid[(iu + 1) * stride + iv],
                    grid[(iu + 1) * stride + iv + 1],
                    grid[iu * stride + iv + 1],
                    func_lut.as_deref(),
                    interp_cs,
                    sh_bbox_clip,
                    bbox,
                    surface,
                    mesh_buf.as_deref_mut(),
                    path_mask,
                    clip,
                    opacity,
                    mode,
                    smask,
                );
            }
        }

        prev_grid = p;
        prev_colors = c;
        has_prev = true;
    }
    if let Some(mbuf) = mesh_buf {
        let w = surface.width;
        for dr in 0..bh {
            let py = bbox[1] + dr;
            let srow = py * w;
            let mrow = dr * bw;
            for dc in 0..bw {
                let mp = mbuf[mrow + dc];
                if mp[3] <= 0.0 {
                    continue;
                }
                let px = bbox[0] + dc;
                let cov = pixel_cov(px, py, w, path_mask, clip);
                if cov > 0.0 {
                    surface.composite_pixel(srow + px, [mp[0], mp[1], mp[2]], cov, opacity, mode, smask);
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn bernstein3(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
}

/// ISO 32000 §8.7.4.5.8 implicit interior control points for a Coons patch.
fn compute_coons_interior(p: &mut [[(f64, f64); 4]; 4]) {
    let lerp = |a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64), e: (f64, f64), f: (f64, f64), g: (f64, f64), h: (f64, f64)| -> (f64, f64) {
        let x = (-4.0 * a.0 + 6.0 * (b.0 + c.0) - 2.0 * (d.0 + e.0) + 3.0 * (f.0 + g.0) - h.0) / 9.0;
        let y = (-4.0 * a.1 + 6.0 * (b.1 + c.1) - 2.0 * (d.1 + e.1) + 3.0 * (f.1 + g.1) - h.1) / 9.0;
        (x, y)
    };
    p[1][1] = lerp(p[0][0], p[0][1], p[1][0], p[0][3], p[3][0], p[3][1], p[1][3], p[3][3]);
    p[1][2] = lerp(p[0][3], p[0][2], p[1][3], p[0][0], p[3][3], p[3][2], p[1][0], p[3][0]);
    p[2][2] = lerp(p[3][3], p[3][2], p[2][3], p[3][0], p[0][3], p[0][2], p[2][0], p[0][0]);
    p[2][1] = lerp(p[3][0], p[3][1], p[2][0], p[3][3], p[0][0], p[0][1], p[2][3], p[0][3]);
}

fn read_f64_arr(doc: &Document, dict: &PdfObj, key: &[u8]) -> Option<Vec<f64>> {
    let raw = dict.dict_get(key)?;
    let res = doc.resolve(raw).ok()?;
    let arr = res.as_array()?;
    Some(arr.iter().map(|o| o.as_f64().unwrap_or(0.0)).collect())
}

fn read_matrix(doc: &Document, dict: &PdfObj, key: &[u8]) -> Option<Matrix> {
    let v = read_f64_arr(doc, dict, key)?;
    if v.len() < 6 {
        return None;
    }
    Some(Matrix([v[0], v[1], v[2], v[3], v[4], v[5]]))
}

fn read_extend(doc: &Document, dict: &PdfObj) -> (bool, bool) {
    let Some(raw) = dict.dict_get(b"Extend") else {
        return (false, false);
    };
    let Ok(res) = doc.resolve(raw) else {
        return (false, false);
    };
    let Some(arr) = res.as_array() else {
        return (false, false);
    };
    (
        arr.first().and_then(|o| o.as_bool()).unwrap_or(false),
        arr.get(1).and_then(|o| o.as_bool()).unwrap_or(false),
    )
}
