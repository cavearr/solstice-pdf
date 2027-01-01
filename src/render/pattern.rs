// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, HashSet};

use crate::color::ColorSpace;
use crate::error::Result;
use crate::pdf::doc::Document;
use crate::pdf::lexer::{parse_f64_pdf, parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj};
use crate::render::blend::{BlendMode, Surface};
use crate::render::content::Interpreter;
use crate::render::path::{flatten_path, stroke_to_polygons, Path, PathOp, Subpath};
use crate::render::raster::{rasterize_subpaths, CoverageMask, FillRule};
use crate::render::shading::paint_shading;
use crate::render::state::{BoundPattern, GraphicsState, Matrix};

const MAX_DIRECT_TILES: u64 = 1024;
const PREFILTER_CELL_RES: usize = 96;

/// Paint a Pattern (PatternType 1 Tiling or PatternType 2 Shading) onto `interp.surface`
/// restricted to `mask`, using the page's base CTM (ISO 32000 §8.7.3.1: pattern space is
/// fixed relative to the initial page coordinate system, NOT the current path CTM!).
pub fn paint_pattern(
    interp: &mut Interpreter<'_>,
    bound: &BoundPattern,
    resources: &PdfObj,
    mask: &CoverageMask,
    opacity: f32,
    is_stroke: bool,
) -> Result<()> {
    if interp.substrip_layer.active {
        interp.substrip_layer.flush(&mut interp.surface);
    }
    if interp.subtext_layer.active {
        interp.subtext_layer.flush(&mut interp.surface);
    }
    interp.ensure_clip_materialized();
    interp.materialize_soft_mask_window([mask.x0, mask.y0, mask.x1, mask.y1]);
    let (pat_obj_num, pat_obj_owned);
    let pat_obj: &PdfObj = if let Some(ref arc) = bound.obj {
        pat_obj_num = bound.obj_num;
        arc.as_ref()
    } else {
        let Some(pat_dict_raw) = resources.dict_get(b"Pattern") else {
            return Ok(());
        };
        let Ok(pat_dict) = interp.doc.resolve(pat_dict_raw) else {
            return Ok(());
        };
        let Some(entry_raw) = pat_dict.dict_get(&bound.name) else {
            return Ok(());
        };
        pat_obj_num = entry_raw.as_ref().map(|(n, _)| n).unwrap_or(0);
        pat_obj_owned = interp.doc.resolve(entry_raw)?;
        &pat_obj_owned
    };
    let pat_type = pat_obj
        .dict_get(b"PatternType")
        .and_then(|o| interp.doc.resolve_i64(o))
        .unwrap_or(0);

    let pat_mat = read_pat_matrix(interp.doc, pat_obj);
    let full_pat_ctm = bound.anchor_base_ctm.concat(pat_mat);

    match pat_type {
        2 => {
            let Some(sh_raw) = pat_obj.dict_get(b"Shading") else {
                return Ok(());
            };
            // ISO 32000-1 §8.7.4.1–2: PatternType 2 `/ExtGState` applies temporarily as if
            // `q <ExtGState> paint Q` (`patron_sombreado_multiply`, `/BM`, `/ca`, `/CA`, `/SMask`!).
            let duty_ratio = if is_stroke && interp.state.stroke_alpha > 1e-6 {
                (opacity / interp.state.stroke_alpha).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let saved_gs = if let Some(gs_raw) = pat_obj.dict_get(b"ExtGState") {
                if let Ok(gs_obj) = interp.doc.resolve(gs_raw) {
                    let saved = interp.state.clone();
                    interp.apply_extgstate_obj(&gs_obj, resources);
                    interp.materialize_soft_mask_window([mask.x0, mask.y0, mask.x1, mask.y1]);
                    Some(saved)
                } else {
                    None
                }
            } else {
                None
            };
            let mode = interp.state.blend_mode;
            let eff_opacity = if saved_gs.is_some() {
                if is_stroke {
                    (interp.state.stroke_alpha * duty_ratio).clamp(0.0, 1.0)
                } else {
                    interp.state.fill_alpha
                }
            } else {
                opacity
            };
            let smask = interp.state.soft_mask.clone();
            let clip = interp.state.clip.clone();
            let res = paint_shading(
                interp.doc,
                sh_raw,
                resources,
                full_pat_ctm,
                None,
                &mut interp.surface,
                Some(mask),
                clip.as_deref(),
                eff_opacity,
                mode,
                smask.as_deref(),
                true,
            );
            if let Some(saved) = saved_gs {
                interp.state = saved;
            }
            res
        }
        1 => {
            if interp.form_depth >= 256 {
                return Ok(());
            }
            if pat_obj_num != 0 && interp.active_patterns.contains(&pat_obj_num) {
                return Ok(());
            }
            let Some(st) = pat_obj.as_stream() else {
                return Ok(());
            };
            let paint_type = dict_get(&st.dict, b"PaintType")
                .and_then(|o| interp.doc.resolve_i64(o))
                .unwrap_or(1);
            let xstep = dict_get(&st.dict, b"XStep")
                .and_then(|o| interp.doc.resolve_f64(o))
                .unwrap_or(0.0)
                .abs();
            let ystep = dict_get(&st.dict, b"YStep")
                .and_then(|o| interp.doc.resolve_f64(o))
                .unwrap_or(0.0)
                .abs();
            if xstep < 1e-12 || ystep < 1e-12 {
                return Ok(());
            }

            let pat_res = match dict_get(&st.dict, b"Resources") {
                Some(r) => interp.doc.resolve(r).unwrap_or_else(|_| resources.clone()),
                None => resources.clone(),
            };
            let pat_res_has_patterns = pat_res
                .dict_get(b"Pattern")
                .and_then(|o| interp.doc.resolve(o).ok())
                .and_then(|o| {
                    o.as_dict().map(|d| {
                        d.iter().any(|(_, v)| {
                            interp
                                .doc
                                .resolve(v)
                                .ok()
                                .and_then(|po| {
                                    po.dict_get(b"PatternType")
                                        .and_then(|pt| interp.doc.resolve_i64(pt))
                                })
                                .unwrap_or(1)
                                == 1
                        })
                    })
                })
                .unwrap_or(false);
            // `A3-CRIT-08`: check whether the pattern stream actually invokes a sub-pattern (`scn`/`SCN`/`sc`/`SC` + `/Pattern`),
            // avoiding false positives when a cell merely inherits parent `/Resources` containing `/Pattern`!
            let has_sub_patterns = if pat_res_has_patterns {
                if let Ok(body_peek) = interp.doc.decode_stream(st, 16 * 1024 * 1024) {
                    body_peek.windows(3).any(|w| w == b"scn" || w == b"SCN")
                        || body_peek.windows(7).any(|w| w == b"Pattern")
                } else {
                    true
                }
            } else {
                false
            };

            let bb = read_pat_bbox(interp.doc, pat_obj, xstep, ystep);
            let bb_w = (bb[2] - bb[0]).abs();
            let bb_h = (bb[3] - bb[1]).abs();
            // ISO 32000-1 §11.6.2: tiling pattern cells are non-isolated against the active backdrop!
            // If the cell declares `/ExtGState` with non-Normal blend modes (`mosaico_diferencia`,
            // `mosaico_dos_modos`), we MUST NOT pre-render onto an isolated transparent tile buffer.
            let cell_non_normal = pattern_uses_non_normal_blend(interp.doc, &pat_res);

            if cell_non_normal {
                if render_backdrop_blend_pattern(
                    interp,
                    st,
                    &pat_res,
                    paint_type,
                    bb,
                    xstep,
                    ystep,
                    full_pat_ctm,
                    mask,
                    opacity,
                    is_stroke,
                ) {
                    return Ok(());
                }
            }

            let tile_count_huge = match full_pat_ctm.invert() {
                Some(inv_pat) => {
                    let corners = [
                        inv_pat.transform(mask.x0 as f64, mask.y0 as f64),
                        inv_pat.transform(mask.x1 as f64, mask.y0 as f64),
                        inv_pat.transform(mask.x1 as f64, mask.y1 as f64),
                        inv_pat.transform(mask.x0 as f64, mask.y1 as f64),
                    ];
                    let pmin_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                    let pmax_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                    let pmin_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                    let pmax_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                    let nx = (((pmax_x - bb[0]) / xstep).ceil()
                        - ((pmin_x - bb[2]) / xstep).floor()
                        + 1.0)
                        .max(0.0);
                    let ny = (((pmax_y - bb[1]) / ystep).ceil()
                        - ((pmin_y - bb[3]) / ystep).floor()
                        + 1.0)
                        .max(0.0);
                    nx * ny > MAX_DIRECT_TILES as f64
                }
                None => true,
            };

            // General Pyramid/Mipmap Tiling Pattern Engine for recursive vector-only tiling patterns
            // (`babel` 42-level DAG, `patrones_doscientos_dentro`, `mosaicos_ochenta`, AND overlapping
            // nested cells `mosaico_dentro_lejos`!).
            if !cell_non_normal
                && has_sub_patterns
                && paint_type == 1
                && pat_obj_num != 0
            {
                if render_pattern_pyramid(interp, pat_obj_num, full_pat_ctm, mask, opacity) {
                    return Ok(());
                }
            }
            let _ = tile_count_huge;

            // Fast exact Tile-Once-Blit-Parallel engine for PatternType 1/2 cells — including
            // overlapping patterns (`BBox > XStep/YStep`) via periodic `XStep × YStep` super-cell!
            // Eliminates the `50_000` direct-tile cap disappearance at `@4000`!
            let raw_ox = if bb_w > xstep + 1e-4 {
                (bb_w / xstep).ceil()
            } else {
                1.0
            };
            let raw_oy = if bb_h > ystep + 1e-4 {
                (bb_h / ystep).ceil()
            } else {
                1.0
            };
            if !cell_non_normal
                && bb_w > 1e-9
                && bb_h > 1e-9
                && raw_ox.is_finite()
                && raw_oy.is_finite()
                && raw_ox <= 16_384.0
                && raw_oy <= 16_384.0
                && raw_ox * raw_oy <= 1_000_000.0
            {
                if render_single_tile_and_repeat(
                    interp,
                    st,
                    &pat_res,
                    pat_obj_num,
                    paint_type,
                    bb,
                    xstep,
                    ystep,
                    full_pat_ctm,
                    mask,
                    opacity,
                    is_stroke,
                )? {
                    return Ok(());
                }
            }

            // Standard direct tile rendering for normal finite tiling patterns
            // (tightly cropped to `[mask.x0..mask.x1, mask.y0..mask.y1]`, non-isolated when `cell_non_normal`!)
            let Some(inv_pat) = full_pat_ctm.invert() else {
                return Ok(());
            };
            let corners = [
                inv_pat.transform(mask.x0 as f64, mask.y0 as f64),
                inv_pat.transform(mask.x1 as f64, mask.y0 as f64),
                inv_pat.transform(mask.x1 as f64, mask.y1 as f64),
                inv_pat.transform(mask.x0 as f64, mask.y1 as f64),
            ];
            let pmin_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let pmax_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
            let pmin_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            let pmax_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

            let ix0 = ((pmin_x - bb[2]) / xstep).floor() as i64;
            let ix1 = ((pmax_x - bb[0]) / xstep).ceil() as i64;
            let iy0 = ((pmin_y - bb[3]) / ystep).floor() as i64;
            let iy1 = ((pmax_y - bb[1]) / ystep).ceil() as i64;
            let nx = (ix1 - ix0 + 1).max(0) as u64;
            let ny = (iy1 - iy0 + 1).max(0) as u64;
            if nx == 0 || ny == 0 || nx.saturating_mul(ny) > 250_000 {
                return Ok(());
            }

            let ox = mask.x0;
            let oy = mask.y0;
            let gw = mask.x1 - mask.x0;
            let gh = mask.y1 - mask.y0;
            if gw == 0 || gh == 0 {
                return Ok(());
            }

            let body = interp.doc.decode_stream(st, 16 * 1024 * 1024)?;
            interp.surface.ensure_bg();
            let tmp_surf = if cell_non_normal {
                Surface::new_group_cropped(&interp.surface, false, false, ox, oy, gw, gh)
            } else {
                Surface {
                    width: gw,
                    height: gh,
                    pixels: crate::render::blend::take_filled_f32x4_buffer(
                        gw * gh,
                        [0.0, 0.0, 0.0, 0.0],
                    ),
                    rgb8: None,
                    initial_backdrop: None,
                    group_shape: None,
                    group_alpha: None,
                    isolated: true,
                    knockout: false,
                    pending_bg: None,
                    premul: false,
                    dirty_y0: 0,
                    dirty_y1: gh,
                }
            };

            let outer_clip = interp.state.clip.clone();
            let saved_surf = std::mem::replace(&mut interp.surface, tmp_surf);
            let saved_state = interp.state.clone();
            let saved_path = std::mem::take(&mut interp.path);
            let saved_clip = interp.pending_clip.take();
            let saved_base = interp.base_ctm;

            let base_rgb = if is_stroke {
                saved_state.stroke_rgb()
            } else {
                saved_state.fill_rgb()
            };

            // ISO 32000 §8.7.3.1: each tiling pattern cell is clipped to its `/BBox` (shifted into cropped `[0..gw, 0..gh)`).
            let mut tile_bbox_path = Path::new();
            tile_bbox_path.rect(bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]);
            let local_mask_bb = [0, 0, gw, gh];
            let mut shifted_pat_ctm = full_pat_ctm;
            shifted_pat_ctm.0[4] -= ox as f64;
            shifted_pat_ctm.0[5] -= oy as f64;

            interp.form_depth += 1;
            if pat_obj_num != 0 {
                interp.active_patterns.push(pat_obj_num);
            }
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let tx = ix as f64 * xstep;
                    let ty = iy as f64 * ystep;
                    let tile_ctm = shifted_pat_ctm.concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
                    let bbox_subs = flatten_path(&tile_bbox_path, tile_ctm, 0.15);
                    let Some(mut tile_cov) = rasterize_subpaths(&bbox_subs, gw, gh, local_mask_bb, FillRule::NonZero) else {
                        continue;
                    };
                    let tbw = tile_cov.x1 - tile_cov.x0;
                    let tbh = tile_cov.y1 - tile_cov.y0;
                    let mut row_x0 = vec![gw; tbh];
                    let mut row_x1 = vec![0usize; tbh];
                    for ly in 0..tbh {
                        let mrow = ly * tbw;
                        let gy = tile_cov.y0 + ly;
                        let mut r0 = gw;
                        let mut r1 = 0usize;
                        for lx in 0..tbw {
                            let gx = tile_cov.x0 + lx;
                            let mut c = tile_cov.cov[mrow + lx];
                            if cell_non_normal && c > 0.0 {
                                c *= mask.cov[gy * gw + gx];
                                if let Some(ref ocl) = outer_clip {
                                    c *= ocl.alpha_at(ox + gx, oy + gy);
                                }
                                tile_cov.cov[mrow + lx] = c;
                            }
                            if c > 0.0 {
                                if gx < r0 { r0 = gx; }
                                if gx + 1 > r1 { r1 = gx + 1; }
                            }
                        }
                        row_x0[ly] = r0;
                        row_x1[ly] = r1;
                    }
                    let tile_clip = std::sync::Arc::new(crate::render::state::ClipMask {
                        width: gw,
                        height: gh,
                        origin_x: tile_cov.x0,
                        origin_y: tile_cov.y0,
                        mask_w: tbw,
                        mask_h: tbh,
                        bbox: [tile_cov.x0, tile_cov.y0, tile_cov.x1, tile_cov.y1],
                        rect: None,
                        row_x0,
                        row_x1,
                        alpha: std::mem::take(&mut tile_cov.cov),
                        solid: None,
                        solid_rows: Vec::new(),
                        sub_bits: Vec::new(),
                        first_clip_geom: None,
                    });
                    let mut st_tile = GraphicsState::new(tile_ctm);
                    st_tile.clip = Some(tile_clip);
                    if paint_type == 2 {
                        st_tile.fill_cs = ColorSpace::DeviceRGB;
                        st_tile.stroke_cs = ColorSpace::DeviceRGB;
                        st_tile.fill_color =
                            vec![base_rgb[0] as f64, base_rgb[1] as f64, base_rgb[2] as f64];
                        st_tile.stroke_color = st_tile.fill_color.clone();
                    }
                    interp.state = st_tile;
                    interp.base_ctm = tile_ctm;
                    interp.path.clear();
                    let _ = interp.execute_stream(&body, &pat_res);
                    interp.flush_pending_clip_fill();
                }
            }
            if pat_obj_num != 0 {
                interp.active_patterns.pop();
            }
            interp.form_depth -= 1;

            let tile_surf = std::mem::replace(&mut interp.surface, saved_surf);
            interp.state = saved_state;
            interp.path = saved_path;
            interp.pending_clip = saved_clip;
            interp.base_ctm = saved_base;

            let smask_ref = interp.state.soft_mask.clone();
            let mode = interp.state.blend_mode;
            if cell_non_normal {
                interp.surface.composite_group_cropped(
                    &tile_surf,
                    ox,
                    oy,
                    opacity,
                    mode,
                    smask_ref.as_deref(),
                );
                return Ok(());
            }
            let w = interp.surface.width;
            if mode == BlendMode::Normal
                && smask_ref.is_none()
                && gw.saturating_mul(gh) >= 65_536
                && interp.surface.rgb8.is_some()
            {
                let rgb8 = interp.surface.rgb8.as_mut().unwrap();
                let dst_ptr = rgb8.as_mut_ptr() as usize;
                let n_threads = crate::pool::available_threads().min(gh.max(1));
                let rows_per = (gh + n_threads - 1) / n_threads;
                let n_bands = (gh + rows_per - 1) / rows_per;
                let mask_cov = &mask.cov;
                let t_px = &tile_surf.pixels;
                let ocl_ref = outer_clip.as_deref();
                crate::pool::parallel_for(n_bands, |tid| {
                    let ly0 = tid * rows_per;
                    let ly1 = (ly0 + rows_per).min(gh);
                    for ly in ly0..ly1 {
                        let py = oy + ly;
                        let srow = py * w;
                        let mrow = ly * gw;
                        let dst_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (dst_ptr as *mut u8).add((srow + ox) * 3),
                                gw * 3,
                            )
                        };
                        for lx in 0..gw {
                            let mut cov = mask_cov[mrow + lx];
                            if cov <= 0.0 {
                                continue;
                            }
                            if let Some(cl) = ocl_ref {
                                cov *= cl.alpha_at(ox + lx, py);
                                if cov <= 0.0 {
                                    continue;
                                }
                            }
                            let tp = t_px[mrow + lx];
                            let a = cov * tp[3] * opacity;
                            if a > 0.0 {
                                crate::render::blend::blend_rgb8_pixel(
                                    &mut dst_row[lx * 3..lx * 3 + 3],
                                    tp[0],
                                    tp[1],
                                    tp[2],
                                    a,
                                );
                            }
                        }
                    }
                });
                return Ok(());
            }
            for ly in 0..gh {
                let py = oy + ly;
                let srow = py * w;
                let mrow = ly * gw;
                for lx in 0..gw {
                    let px = ox + lx;
                    let mut cov = mask.cov[mrow + lx];
                    if cov <= 0.0 {
                        continue;
                    }
                    if let Some(cl) = &outer_clip {
                        cov *= cl.alpha_at(px, py);
                        if cov <= 0.0 {
                            continue;
                        }
                    }
                    let tp = tile_surf.pixels[mrow + lx];
                    if tp[3] > 0.0 {
                        interp.surface.composite_pixel(
                            srow + px,
                            [tp[0], tp[1], tp[2]],
                            cov * tp[3],
                            opacity,
                            mode,
                            smask_ref.as_deref(),
                        );
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

// =============================================================================
// General Pyramid / Mipmap Tiling Pattern Engine
// Supports arbitrary curves (Bézier c/v/y), polygons, strokes, affine transforms,
// NonZero/EvenOdd rules, and arbitrarily deep nested Tiling Pattern DAGs.
// =============================================================================

#[derive(Clone, Copy)]
enum LayerPaint {
    /// Straight RGBA `[r, g, b, a]` (supports cell-level `/ExtGState /ca` & `/CA` transparency).
    Solid([f32; 4]),
    /// Nested child pattern with enclosing cell opacity `alpha`.
    Nested { child: usize, alpha: f32 },
}

#[derive(Clone)]
enum LayerGeom {
    /// Fast path for axis-aligned rectangles `[x0, y0, x1, y1]`.
    Rect([f64; 4]),
    /// General flattened multi-contour path (curves, disks, triangles, strokes, rotated shapes).
    General {
        bbox: [f64; 4],
        subpaths: Vec<Subpath>,
        rule: FillRule,
    },
}

impl LayerGeom {
    #[inline]
    fn bbox(&self) -> [f64; 4] {
        match self {
            LayerGeom::Rect(r) => *r,
            LayerGeom::General { bbox, .. } => *bbox,
        }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64) -> bool {
        match self {
            LayerGeom::Rect(r) => x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3],
            LayerGeom::General {
                bbox,
                subpaths,
                rule,
            } => {
                if x < bbox[0] || x > bbox[2] || y < bbox[1] || y > bbox[3] {
                    return false;
                }
                point_in_subpaths(x, y, subpaths, *rule)
            }
        }
    }
}

#[derive(Clone)]
struct PatternLayer {
    geom: LayerGeom,
    paint: LayerPaint,
}

#[derive(Clone)]
struct RawLayer {
    geom: LayerGeom,
    paint_solid: [f32; 3],
    paint_alpha: f32,
    paint_blend: BlendMode,
    paint_child_obj: Option<u32>,
}

struct RawPatternNode {
    bbox: [f64; 4],
    xstep: f64,
    ystep: f64,
    matrix: Matrix,
    layers: Vec<RawLayer>,
}

struct PatternNode {
    bbox: [f64; 4],
    xstep: f64,
    ystep: f64,
    inv_xstep: f64,
    inv_ystep: f64,
    min_step: f64,
    overlapping: bool,
    geom_bbox: [f64; 4],
    matrix: Matrix,
    inv_matrix: Matrix,
    matrix_scale: f64,
    /// Layers stored in reverse painter's order (topmost first) for early-exit point queries.
    layers_top_first: Vec<PatternLayer>,
    /// Exact area-weighted prefiltered premultiplied RGBA + shape `[r*a, g*a, b*a, a, shape]`
    /// of the unit cell `[bbox[0], bbox[0]+xstep] × [bbox[1], bbox[1]+ystep]`.
    prefiltered_rgba: [f32; 5],
}

/// Exact horizontal ray-cast point-in-polygon test supporting both NonZero and EvenOdd fill rules.
#[inline]
fn point_in_subpaths(px: f64, py: f64, subpaths: &[Subpath], rule: FillRule) -> bool {
    let mut winding = 0i32;
    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        let mut prev = sp.pts[n - 1];
        for &cur in &sp.pts {
            let (x0, y0) = prev;
            let (x1, y1) = cur;
            if y0 <= py {
                if y1 > py {
                    let cross = (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0);
                    if cross > 0.0 {
                        winding += 1;
                    }
                }
            } else if y1 <= py {
                let cross = (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0);
                if cross < 0.0 {
                    winding -= 1;
                }
            }
            prev = cur;
        }
    }
    match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => (winding & 1) != 0,
    }
}

/// Rasterize one pattern cell onto a canonical `PREFILTER_CELL_RES × PREFILTER_CELL_RES` grid
/// using Solstice's analytical scanline rasterizer to compute its exact area-weighted premultiplied
/// mean RGBA + shape `[r*a, g*a, b*a, a, shape]`.
/// Evaluates nested child patterns at each sub-cell sample `(lx, ly)` (ISO 32000-1 §8.7.3).
/// Assumes `nodes[0..node_idx]` (all descendants in reverse-topological post-order) are already resolved!
fn compute_prefiltered_cell_color_node(
    node_idx: usize,
    nodes: &mut [PatternNode],
) -> [f32; 5] {
    let res = if nodes[node_idx].layers_top_first.len() > 64 {
        256usize
    } else {
        PREFILTER_CELL_RES
    };
    let x0 = nodes[node_idx].bbox[0];
    let y0 = nodes[node_idx].bbox[1];
    let xstep = nodes[node_idx].xstep.max(1e-12);
    let ystep = nodes[node_idx].ystep.max(1e-12);
    let sx = res as f64 / xstep;
    let sy = res as f64 / ystep;
    let inv_sx = 1.0 / sx;
    let inv_sy = 1.0 / sy;
    let cell_scale = 0.5 * (sx + sy);
    let node_bb = nodes[node_idx].bbox;
    let overlapping = nodes[node_idx].overlapping;
    // ISO 32000-1 §8.7.3.1: clip cell geometry strictly to `node.bbox` when `BBox < XStep/YStep`!
    let clip_fx1 = (((node_bb[2] - x0).max(0.0)) * sx).clamp(0.0, res as f64);
    let clip_fy1 = (((node_bb[3] - y0).max(0.0)) * sy).clamp(0.0, res as f64);
    let clip_ix1 = (clip_fx1.ceil() as usize).min(res);
    let clip_iy1 = (clip_fy1.ceil() as usize).min(res);

    let mut cell = Surface {
        width: res,
        height: res,
        pixels: vec![[0.0, 0.0, 0.0, 0.0]; res * res],
        rgb8: None,
        initial_backdrop: None,
        group_shape: Some(vec![0.0; res * res]),
        group_alpha: None,
        isolated: true,
        knockout: false,
        pending_bg: None,
        premul: false,
        dirty_y0: 0,
        dirty_y1: res,
    };

    let mut memo_pref = vec![(0u64, 0u64, [0.0f32; 5], false); nodes.len()];
    let layers_bottom_up: Vec<PatternLayer> = nodes[node_idx]
        .layers_top_first
        .iter()
        .rev()
        .cloned()
        .collect();
    let mut scaled_subs: Vec<Subpath> = Vec::new();
    for layer in &layers_bottom_up {
        let lbb = layer.geom.bbox();
        let clx0 = lbb[0].max(node_bb[0]);
        let clx1 = lbb[2].min(node_bb[2]);
        let cly0 = lbb[1].max(node_bb[1]);
        let cly1 = lbb[3].min(node_bb[3]);
        if clx1 <= clx0 || cly1 <= cly0 {
            continue;
        }
        let (kx_lo, kx_hi, ky_lo, ky_hi) = if overlapping {
            let kx0 = ((clx0 - x0) / xstep).floor() as i64;
            let kx1 = (((clx1 - x0 - 1e-12) / xstep).floor() as i64).max(kx0);
            let ky0 = ((cly0 - y0) / ystep).floor() as i64;
            let ky1 = (((cly1 - y0 - 1e-12) / ystep).floor() as i64).max(ky0);
            if (kx1 - kx0 + 1).saturating_mul(ky1 - ky0 + 1) > 4096 {
                (kx0, kx0 + 63, ky0, (ky0 + 63).min(ky1))
            } else {
                (kx0, kx1, ky0, ky1)
            }
        } else {
            (0, 0, 0, 0)
        };
        for ky in (ky_lo..=ky_hi).rev() {
            let shift_y = (ky as f64) * ystep;
            let eff_clip_fy1 = if overlapping {
                ((node_bb[3] - y0 - shift_y) * sy).clamp(0.0, res as f64)
            } else {
                clip_fy1
            };
            let eff_clip_iy1 = if overlapping {
                (eff_clip_fy1.ceil() as usize).min(res)
            } else {
                clip_iy1
            };
            for kx in (kx_lo..=kx_hi).rev() {
                let shift_x = (kx as f64) * xstep;
                let eff_clip_fx1 = if overlapping {
                    ((node_bb[2] - x0 - shift_x) * sx).clamp(0.0, res as f64)
                } else {
                    clip_fx1
                };
                let eff_clip_ix1 = if overlapping {
                    (eff_clip_fx1.ceil() as usize).min(res)
                } else {
                    clip_ix1
                };
                match &layer.geom {
                    LayerGeom::Rect(r) => {
                        let fx0 = ((r[0] - x0 - shift_x) * sx).clamp(0.0, eff_clip_fx1);
                        let fx1 = ((r[2] - x0 - shift_x) * sx).clamp(0.0, eff_clip_fx1);
                        let fy0 = ((r[1] - y0 - shift_y) * sy).clamp(0.0, eff_clip_fy1);
                        let fy1 = ((r[3] - y0 - shift_y) * sy).clamp(0.0, eff_clip_fy1);
                        if fx1 <= fx0 || fy1 <= fy0 {
                            continue;
                        }
                        let ix0 = (fx0.floor() as usize).min(res);
                        let ix1 = (fx1.ceil() as usize).min(res);
                        let iy0 = (fy0.floor() as usize).min(res);
                        let iy1 = (fy1.ceil() as usize).min(res);
                        for py in iy0..iy1 {
                            let wy = ((py + 1) as f64).min(fy1) - (py as f64).max(fy0);
                            if wy <= 0.0 {
                                continue;
                            }
                            let ly = y0 + shift_y + (py as f64 + 0.5) * inv_sy;
                            let row = py * res;
                            for px in ix0..ix1 {
                                let wx = ((px + 1) as f64).min(fx1) - (px as f64).max(fx0);
                                let geom_cov = (wx * wy) as f32;
                                if geom_cov <= 0.0 {
                                    continue;
                                }
                                match layer.paint {
                                    LayerPaint::Solid(rgba) => {
                                        cell.composite_pixel(
                                            row + px,
                                            [rgba[0], rgba[1], rgba[2]],
                                            geom_cov,
                                            rgba[3],
                                            BlendMode::Normal,
                                            None,
                                        );
                                    }
                                    LayerPaint::Nested { child, alpha } => {
                                        let lx = x0 + shift_x + (px as f64 + 0.5) * inv_sx;
                                        let ch = &nodes[child];
                                        let (cu, cv) = ch.inv_matrix.transform(lx, ly);
                                        let (cp, _) = eval_pattern_point(
                                            nodes,
                                            child,
                                            cell_scale * ch.matrix_scale,
                                            cu,
                                            cv,
                                            &mut memo_pref,
                                        );
                                        let cs = cp[4].max(cp[3]).clamp(0.0, 1.0);
                                        if cs > 1e-6 {
                                            let rgb = if cp[3] > 1e-6 {
                                                let inv_a = 1.0 / cp[3];
                                                [
                                                    (cp[0] * inv_a).clamp(0.0, 1.0),
                                                    (cp[1] * inv_a).clamp(0.0, 1.0),
                                                    (cp[2] * inv_a).clamp(0.0, 1.0),
                                                ]
                                            } else {
                                                [0.0; 3]
                                            };
                                            let q_ch = (cp[3] / cs).clamp(0.0, 1.0);
                                            cell.composite_pixel(
                                                row + px,
                                                rgb,
                                                geom_cov * cs,
                                                q_ch * alpha,
                                                BlendMode::Normal,
                                                None,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    LayerGeom::General { subpaths, rule, .. } => {
                        scaled_subs.clear();
                        for sp in subpaths {
                            let pts: Vec<(f64, f64)> = sp
                                .pts
                                .iter()
                                .map(|&(px, py)| ((px - x0 - shift_x) * sx, (py - y0 - shift_y) * sy))
                                .collect();
                            scaled_subs.push(Subpath {
                                pts,
                                closed: sp.closed,
                            });
                        }
                        if let Some(cov_mask) = rasterize_subpaths(
                            &scaled_subs,
                            res,
                            res,
                            [0, 0, eff_clip_ix1, eff_clip_iy1],
                            *rule,
                        ) {
                            let bw = cov_mask.x1 - cov_mask.x0;
                            for py in cov_mask.y0..cov_mask.y1 {
                                let wy = (((py + 1) as f64).min(eff_clip_fy1) - py as f64)
                                    .clamp(0.0, 1.0) as f32;
                                if wy <= 0.0 {
                                    continue;
                                }
                                let ly = y0 + shift_y + (py as f64 + 0.5) * inv_sy;
                                let srow = py * res;
                                let mrow = (py - cov_mask.y0) * bw;
                                for px in cov_mask.x0..cov_mask.x1 {
                                    let wx = (((px + 1) as f64).min(eff_clip_fx1) - px as f64)
                                        .clamp(0.0, 1.0) as f32;
                                    let geom_cov = cov_mask.cov[mrow + (px - cov_mask.x0)] * wx * wy;
                                    if geom_cov <= 0.0 {
                                        continue;
                                    }
                                    match layer.paint {
                                        LayerPaint::Solid(rgba) => {
                                            cell.composite_pixel(
                                                srow + px,
                                                [rgba[0], rgba[1], rgba[2]],
                                                geom_cov,
                                                rgba[3],
                                                BlendMode::Normal,
                                                None,
                                            );
                                        }
                                        LayerPaint::Nested { child, alpha } => {
                                            let lx = x0 + shift_x + (px as f64 + 0.5) * inv_sx;
                                            let ch = &nodes[child];
                                            let (cu, cv) = ch.inv_matrix.transform(lx, ly);
                                            let (cp, _) = eval_pattern_point(
                                                nodes,
                                                child,
                                                cell_scale * ch.matrix_scale,
                                                cu,
                                                cv,
                                                &mut memo_pref,
                                            );
                                            let cs = cp[4].max(cp[3]).clamp(0.0, 1.0);
                                            if cs > 1e-6 {
                                                let rgb = if cp[3] > 1e-6 {
                                                    let inv_a = 1.0 / cp[3];
                                                    [
                                                        (cp[0] * inv_a).clamp(0.0, 1.0),
                                                        (cp[1] * inv_a).clamp(0.0, 1.0),
                                                        (cp[2] * inv_a).clamp(0.0, 1.0),
                                                    ]
                                                } else {
                                                    [0.0; 3]
                                                };
                                                let q_ch = (cp[3] / cs).clamp(0.0, 1.0);
                                                cell.composite_pixel(
                                                    srow + px,
                                                    rgb,
                                                    geom_cov * cs,
                                                    q_ch * alpha,
                                                    BlendMode::Normal,
                                                    None,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let gs_slice = cell.group_shape.as_deref().unwrap_or(&[]);
    let mut sum = [0.0f64; 5];
    for (i, p) in cell.pixels.iter().enumerate() {
        let a = p[3].clamp(0.0, 1.0) as f64;
        let s = gs_slice.get(i).copied().unwrap_or(p[3]).max(p[3]).clamp(0.0, 1.0) as f64;
        sum[0] += p[0] as f64 * a;
        sum[1] += p[1] as f64 * a;
        sum[2] += p[2] as f64 * a;
        sum[3] += a;
        sum[4] += s;
    }
    let inv_n = 1.0 / (res * res) as f64;
    let avg = [
        (sum[0] * inv_n) as f32,
        (sum[1] * inv_n) as f32,
        (sum[2] * inv_n) as f32,
        (sum[3] * inv_n) as f32,
        (sum[4] * inv_n) as f32,
    ];
    nodes[node_idx].prefiltered_rgba = avg;
    avg
}

type PatternMemoSlot = (u64, u64, [f32; 5], bool);

/// Evaluate a single sample point `(u, v)` in root pattern space by descending the pattern pyramid
/// top-to-bottom with exact Porter-Duff Source-Over compositing through translucent layers,
/// overlapping cells (`BBox > XStep/YStep`, `mosaico_dentro_lejos`), and arbitrary DAG sizes
/// (`mosaicos_ochenta`, `patrones_doscientos_dentro`).
#[inline]
fn eval_pattern_point(
    nodes: &[PatternNode],
    root_idx: usize,
    root_scale: f64,
    u: f64,
    v: f64,
    memo: &mut [PatternMemoSlot],
) -> ([f32; 5], bool) {
    eval_pattern_point_rec(nodes, root_idx, root_scale, u, v, 0, memo)
}

fn eval_pattern_point_rec(
    nodes: &[PatternNode],
    mut cur_idx: usize,
    mut scale: f64,
    mut u: f64,
    mut v: f64,
    rec_depth: usize,
    memo: &mut [PatternMemoSlot],
) -> ([f32; 5], bool) {
    if rec_depth >= 256 {
        return (nodes[cur_idx].prefiltered_rgba, true);
    }

    // Zero-stack iterative tail-descent for non-overlapping opaque nested chains (`5.000 mosaicos encajados`!):
    // Whenever `!node.overlapping` and the topmost matching layer at `(base_lx, base_ly)` is an
    // opaque `LayerPaint::Nested` (`alpha >= 0.9995`) with no underlying fallback layer at `(base_lx, base_ly)`
    // (e.g. 1-layer nested cells), descend in-place in O(1) stack up to 16,384 levels!
    let mut tail_steps = 0usize;
    let mut inherited_fine = false;
    let (node, ku, kv, base_lx, base_ly, mut fine) = loop {
        let n = &nodes[cur_idx];
        if tail_steps >= 16_384 {
            return (n.prefiltered_rgba, true);
        }
        let min_cell_px = scale * n.min_step;
        let f_here = inherited_fine || min_cell_px < 4.0;
        if min_cell_px <= 0.16 {
            return (n.prefiltered_rgba, true);
        }
        let (a_key, b_key) = if cur_idx < memo.len() {
            let a = (u.to_bits() ^ 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((cur_idx as u64) + 1)) | 1;
            let b = v.to_bits() ^ 0xbf58_476d_1ce4_e5b9u64 ^ scale.to_bits().rotate_left(17);
            if memo[cur_idx].0 == a && memo[cur_idx].1 == b {
                return (memo[cur_idx].2, inherited_fine || memo[cur_idx].3);
            }
            (a, b)
        } else {
            (0, 0)
        };
        let tx = (u - n.bbox[0]) * n.inv_xstep;
        let ty = (v - n.bbox[1]) * n.inv_ystep;
        let blx = n.bbox[0] + (tx - tx.floor()) * n.xstep;
        let bly = n.bbox[1] + (ty - ty.floor()) * n.ystep;

        if !n.overlapping && (blx > n.bbox[2] || bly > n.bbox[3]) {
            let res = ([0.0; 5], f_here);
            if cur_idx < memo.len() {
                memo[cur_idx] = (a_key, b_key, res.0, res.1);
            }
            return res;
        }
        if !n.overlapping {
            let mut first_hit: Option<(usize, LayerPaint)> = None;
            let mut second_hit = false;
            for (li, layer) in n.layers_top_first.iter().enumerate() {
                if layer.geom.contains(blx, bly) {
                    if first_hit.is_none() {
                        first_hit = Some((li, layer.paint));
                    } else {
                        second_hit = true;
                        break;
                    }
                }
            }
            match first_hit {
                None => {
                    let res = ([0.0; 5], f_here);
                    if cur_idx < memo.len() {
                        memo[cur_idx] = (a_key, b_key, res.0, res.1);
                    }
                    return res;
                }
                Some((_, LayerPaint::Solid(rgba))) if !second_hit => {
                    let a = rgba[3];
                    let res = ([rgba[0] * a, rgba[1] * a, rgba[2] * a, a, 1.0], f_here);
                    if cur_idx < memo.len() {
                        memo[cur_idx] = (a_key, b_key, res.0, res.1);
                    }
                    return res;
                }
                Some((_, LayerPaint::Nested { child, alpha }))
                    if !second_hit && alpha >= 0.9995 =>
                {
                    let ch = &nodes[child];
                    let (cu, cv) = ch.inv_matrix.transform(blx, bly);
                    cur_idx = child;
                    scale *= ch.matrix_scale;
                    u = cu;
                    v = cv;
                    inherited_fine = f_here;
                    tail_steps += 1;
                    continue;
                }
                _ => {}
            }
        }
        break (n, a_key, b_key, blx, bly, f_here);
    };

    let (kx_lo, kx_hi, ky_lo, ky_hi) = if node.overlapping {
        if node.geom_bbox[0] > node.geom_bbox[2] || node.geom_bbox[1] > node.geom_bbox[3] {
            let res = ([0.0; 5], fine);
            if cur_idx < memo.len() {
                memo[cur_idx] = (ku, kv, res.0, res.1);
            }
            return res;
        }
        let kx0 = ((node.geom_bbox[0] - base_lx) * node.inv_xstep).ceil() as i64;
        let kx1 = ((node.geom_bbox[2] - base_lx) * node.inv_xstep).floor() as i64;
        let ky0 = ((node.geom_bbox[1] - base_ly) * node.inv_ystep).ceil() as i64;
        let ky1 = ((node.geom_bbox[3] - base_ly) * node.inv_ystep).floor() as i64;
        if kx0 > kx1 || ky0 > ky1 {
            let res = ([0.0; 5], fine);
            if cur_idx < memo.len() {
                memo[cur_idx] = (ku, kv, res.0, res.1);
            }
            return res;
        }
        if (kx1 - kx0 + 1).saturating_mul(ky1 - ky0 + 1) > 4096 {
            (kx0, (kx0 + 63).min(kx1), ky0, (ky0 + 63).min(ky1))
        } else {
            (kx0, kx1, ky0, ky1)
        }
    } else {
        (0, 0, 0, 0)
    };

    let mut out = [0.0f32; 4];
    let mut out_shape = 0.0f32;
    'shifts: for ky in ky_lo..=ky_hi {
        let ly = base_ly + (ky as f64) * node.ystep;
        if ly < node.bbox[1] || ly > node.bbox[3] {
            continue;
        }
        for kx in kx_lo..=kx_hi {
            let lx = base_lx + (kx as f64) * node.xstep;
            if lx < node.bbox[0] || lx > node.bbox[2] {
                continue;
            }
            for layer in &node.layers_top_first {
                if !layer.geom.contains(lx, ly) {
                    continue;
                }
                let (src, src_shape) = match layer.paint {
                    LayerPaint::Solid(rgba) => {
                        let a = rgba[3];
                        if a >= 0.9995 && out[3] <= 1e-6 && out_shape <= 1e-6 {
                            let res = ([rgba[0], rgba[1], rgba[2], 1.0, 1.0], fine);
                            if cur_idx < memo.len() {
                                memo[cur_idx] = (ku, kv, res.0, res.1);
                            }
                            return res;
                        }
                        ([rgba[0] * a, rgba[1], rgba[2], a], 1.0f32)
                    }
                    LayerPaint::Nested { child, alpha } => {
                        let ch = &nodes[child];
                        let (cu, cv) = ch.inv_matrix.transform(lx, ly);
                        let (cp, cf) = eval_pattern_point_rec(
                            nodes,
                            child,
                            scale * ch.matrix_scale,
                            cu,
                            cv,
                            rec_depth + 1,
                            memo,
                        );
                        if cf {
                            fine = true;
                        }
                        let s_ch = cp[4].max(cp[3]);
                        if alpha >= 0.9995 {
                            ([cp[0], cp[1], cp[2], cp[3]], s_ch)
                        } else {
                            (
                                [cp[0] * alpha, cp[1] * alpha, cp[2] * alpha, cp[3] * alpha],
                                s_ch,
                            )
                        }
                    }
                };
                let src = match layer.paint {
                    LayerPaint::Solid(rgba) => {
                        let a = rgba[3];
                        [rgba[0] * a, rgba[1] * a, rgba[2] * a, a]
                    }
                    LayerPaint::Nested { .. } => src,
                };
                if src_shape <= 1e-6 && src[3] <= 1e-6 {
                    continue;
                }
                // Top-to-bottom under-compositing: `out = out + (1 - out.a) * src` (premultiplied)
                let rem = 1.0 - out[3];
                out[0] += rem * src[0];
                out[1] += rem * src[1];
                out[2] += rem * src[2];
                out[3] += rem * src[3];
                out_shape += (1.0 - out_shape) * src_shape;
                if out[3] >= 0.9995 && out_shape >= 0.9995 {
                    out[3] = 1.0;
                    out_shape = 1.0;
                    break 'shifts;
                }
            }
        }
    }

    let res = ([out[0], out[1], out[2], out[3], out_shape], fine);
    if cur_idx < memo.len() {
        memo[cur_idx] = (ku, kv, res.0, res.1);
    }
    res
}

fn render_pattern_pyramid(
    interp: &mut Interpreter<'_>,
    root_obj_num: u32,
    root_dev_mat: Matrix,
    mask: &CoverageMask,
    opacity: f32,
) -> bool {
    let Some(root_inv) = root_dev_mat.invert() else {
        return false;
    };

    // 1. Discover and parse the full pattern DAG starting from `root_obj_num` (O(1) stack, up to 16,384 nodes!)
    let mut obj_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut raw_nodes: Vec<RawPatternNode> = Vec::new();
    if !collect_pattern_dag(interp.doc, root_obj_num, &mut obj_to_idx, &mut raw_nodes) {
        return false;
    }

    // 2. Compile dense cache-friendly `Vec<PatternNode>` and compute bottom-up analytical prefiltered cell colors
    let n_nodes = raw_nodes.len();
    let root_idx = obj_to_idx[&root_obj_num];
    let mut nodes: Vec<PatternNode> = Vec::with_capacity(n_nodes);
    for rn in raw_nodes {
        let inv_m = rn.matrix.invert().unwrap_or(Matrix::IDENTITY);
        let [a, b, c, d, _, _] = rn.matrix.0;
        let mscale = 0.5 * (a.hypot(b) + c.hypot(d));
        let layers_top_first: Vec<PatternLayer> = rn
            .layers
            .into_iter()
            .rev()
            .map(|rl| PatternLayer {
                geom: rl.geom,
                paint: match rl.paint_child_obj {
                    Some(cid) => LayerPaint::Nested {
                        child: obj_to_idx[&cid],
                        alpha: rl.paint_alpha,
                    },
                    None => LayerPaint::Solid([
                        rl.paint_solid[0],
                        rl.paint_solid[1],
                        rl.paint_solid[2],
                        rl.paint_alpha,
                    ]),
                },
            })
            .collect();
        let overlapping =
            (rn.bbox[2] - rn.bbox[0]) > rn.xstep + 1e-6 || (rn.bbox[3] - rn.bbox[1]) > rn.ystep + 1e-6;
        let mut gx0 = f64::INFINITY;
        let mut gy0 = f64::INFINITY;
        let mut gx1 = f64::NEG_INFINITY;
        let mut gy1 = f64::NEG_INFINITY;
        for l in &layers_top_first {
            let b = l.geom.bbox();
            gx0 = gx0.min(b[0]);
            gy0 = gy0.min(b[1]);
            gx1 = gx1.max(b[2]);
            gy1 = gy1.max(b[3]);
        }
        let geom_bbox = if gx0 <= gx1 && gy0 <= gy1 {
            [
                gx0.max(rn.bbox[0]),
                gy0.max(rn.bbox[1]),
                gx1.min(rn.bbox[2]),
                gy1.min(rn.bbox[3]),
            ]
        } else {
            [0.0, 0.0, -1.0, -1.0]
        };
        nodes.push(PatternNode {
            bbox: rn.bbox,
            xstep: rn.xstep,
            ystep: rn.ystep,
            inv_xstep: 1.0 / rn.xstep,
            inv_ystep: 1.0 / rn.ystep,
            min_step: rn.xstep.min(rn.ystep),
            overlapping,
            geom_bbox,
            matrix: rn.matrix,
            inv_matrix: inv_m,
            matrix_scale: mscale,
            layers_top_first,
            prefiltered_rgba: [0.0; 5],
        });
    }
    // `raw_nodes` is emitted in iterative post-order (`0..n_nodes`: leaves first, `root_idx` last!).
    // Propagate minimum screen scale top-down in O(N) so we ONLY run the 96×96 cell prefilter on
    // nodes that can actually reach `min_cell_px <= 0.16` (or zoom-peel opacity check), turning
    // `5.000 mosaicos encajados` from O(N^2 * 9216) (220 s) into O(N) (0 ms prefilter)!
    let [ra, rb, rc, rd, _, _] = root_dev_mat.0;
    let init_root_scale = 0.5 * (ra.hypot(rb) + rc.hypot(rd));
    let mut min_scale = vec![f64::INFINITY; n_nodes];
    let mut need_prefilter = vec![false; n_nodes];
    min_scale[root_idx] = init_root_scale;
    for u in (0..=root_idx).rev() {
        let su = min_scale[u];
        if !su.is_finite() {
            continue;
        }
        if su * nodes[u].min_step <= 0.16 {
            need_prefilter[u] = true;
        }
        let multi_layer_zoom = !nodes[u].overlapping
            && nodes[u].layers_top_first.len() > 1
            && su * nodes[u].min_step >= 1e4;
        let len_l = nodes[u].layers_top_first.len();
        for (li, layer) in nodes[u].layers_top_first.iter().enumerate() {
            if let LayerPaint::Nested { child, .. } = layer.paint {
                let cs = su * nodes[child].matrix_scale;
                if cs < min_scale[child] {
                    min_scale[child] = cs;
                }
                if need_prefilter[u] || (multi_layer_zoom && li + 1 < len_l) {
                    need_prefilter[child] = true;
                }
            }
        }
    }
    for u in 0..n_nodes {
        if need_prefilter[u] {
            compute_prefiltered_cell_color_node(u, &mut nodes);
        }
    }

    // 3b. Exact affine-matrix zoom descent: when a single pattern cell dwarfs the viewport
    // (e.g. deep zoom 10^20 where transforming pixels to root space would suffer IEEE-754 f64
    // catastrophic cancellation against non-zero BBox origins), peel off nested pattern levels
    // by composing their affine matrices directly BEFORE pixel evaluation!
    let mut active_idx = root_idx;
    let mut active_dev_mat = root_dev_mat;
    let mut active_inv = root_inv;
    let mut active_scale = init_root_scale;
    for _ in 0..16_384 {
        let node = &nodes[active_idx];
        if node.overlapping {
            break;
        }
        let min_cell_px = active_scale * node.xstep.min(node.ystep);
        if min_cell_px < 1e4 {
            break;
        }
        let corners_dev = [
            (mask.x0 as f64, mask.y0 as f64),
            (mask.x1 as f64, mask.y0 as f64),
            (mask.x1 as f64, mask.y1 as f64),
            (mask.x0 as f64, mask.y1 as f64),
            (0.5 * (mask.x0 + mask.x1) as f64, 0.5 * (mask.y0 + mask.y1) as f64),
        ];
        // Determine cell index `(ix, iy)` of the viewport center
        let (uc, vc) = active_inv.transform(corners_dev[4].0, corners_dev[4].1);
        let ix = ((uc - node.bbox[0]) / node.xstep).floor();
        let iy = ((vc - node.bbox[1]) / node.ystep).floor();
        if !ix.is_finite() || !iy.is_finite() {
            break;
        }
        let tx = ix * node.xstep;
        let ty = iy * node.ystep;
        // Confirm all 4 viewport corners + center fall inside the SAME cell and hit the SAME topmost Nested layer
        let mut common_child: Option<usize> = None;
        let mut all_same_nested = true;
        for &(px, py) in &corners_dev {
            let (u, v) = active_inv.transform(px, py);
            let lx = u - tx;
            let ly = v - ty;
            if lx < node.bbox[0] || lx > node.bbox[2] || ly < node.bbox[1] || ly > node.bbox[3] {
                all_same_nested = false;
                break;
            }
            let mut hit = None;
            for (li, layer) in node.layers_top_first.iter().enumerate() {
                if layer.geom.contains(lx, ly) {
                    hit = Some((li, layer.paint));
                    break;
                }
            }
            match hit {
                Some((li, LayerPaint::Nested { child: cid, alpha }))
                    if alpha >= 0.999
                        && (li + 1 == node.layers_top_first.len()
                            || nodes[cid].prefiltered_rgba[3] >= 0.999) =>
                {
                    match common_child {
                        None => common_child = Some(cid),
                        Some(prev) if prev == cid => {}
                        _ => {
                            all_same_nested = false;
                            break;
                        }
                    }
                }
                _ => {
                    all_same_nested = false;
                    break;
                }
            }
        }
        let Some(cid) = common_child else { break };
        if !all_same_nested {
            break;
        }
        // Exact geometric safety check: confirm no higher-priority layer's boundary comes within
        // the viewport's tiny footprint radius around `(lc_x, lc_y)` (handles hollow stroked borders!).
        let lc_x = uc - tx;
        let lc_y = vc - ty;
        let mut max_r2 = 0.0f64;
        for &(px, py) in &corners_dev[..4] {
            let (u, v) = active_inv.transform(px, py);
            let dx = (u - tx) - lc_x;
            let dy = (v - ty) - lc_y;
            max_r2 = max_r2.max(dx * dx + dy * dy);
        }
        // Small safety pad around viewport circumcircle
        let safe_r2 = (max_r2.sqrt() * 1.05 + 1e-12).powi(2);

        #[inline]
        fn seg_dist2(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
            let abx = bx - ax;
            let aby = by - ay;
            let len2 = abx * abx + aby * aby;
            let t = if len2 > 1e-24 {
                (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = px - (ax + t * abx);
            let dy = py - (ay + t * aby);
            dx * dx + dy * dy
        }

        let mut blocked_by_upper = false;
        for layer in &node.layers_top_first {
            if matches!(layer.paint, LayerPaint::Nested { child: id, .. } if id == cid) {
                break;
            }
            match &layer.geom {
                LayerGeom::Rect(r) => {
                    let dx = if lc_x < r[0] {
                        r[0] - lc_x
                    } else if lc_x > r[2] {
                        lc_x - r[2]
                    } else {
                        0.0
                    };
                    let dy = if lc_y < r[1] {
                        r[1] - lc_y
                    } else if lc_y > r[3] {
                        lc_y - r[3]
                    } else {
                        0.0
                    };
                    if dx * dx + dy * dy <= safe_r2 {
                        blocked_by_upper = true;
                        break;
                    }
                }
                LayerGeom::General { bbox, subpaths, .. } => {
                    let r_pad = safe_r2.sqrt();
                    if lc_x + r_pad < bbox[0]
                        || lc_x - r_pad > bbox[2]
                        || lc_y + r_pad < bbox[1]
                        || lc_y - r_pad > bbox[3]
                    {
                        continue;
                    }
                    // Already verified center is NOT inside `layer.geom`; check distance to every edge
                    'edge_check: for sp in subpaths {
                        let n = sp.pts.len();
                        if n < 2 {
                            continue;
                        }
                        let mut prev = sp.pts[n - 1];
                        for &cur in &sp.pts {
                            if seg_dist2(lc_x, lc_y, prev.0, prev.1, cur.0, cur.1) <= safe_r2 {
                                blocked_by_upper = true;
                                break 'edge_check;
                            }
                            prev = cur;
                        }
                    }
                    if blocked_by_upper {
                        break;
                    }
                }
            }
        }
        if blocked_by_upper {
            break;
        }

        let next_mat = active_dev_mat
            .concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]))
            .concat(nodes[cid].matrix);
        let Some(next_inv) = next_mat.invert() else {
            break;
        };
        active_idx = cid;
        active_dev_mat = next_mat;
        active_inv = next_inv;
        let [na, nb, nc, nd, _, _] = active_dev_mat.0;
        active_scale = 0.5 * (na.hypot(nb) + nc.hypot(nd));
    }

    let root_idx = active_idx;
    let root_inv = active_inv;
    let root_scale = active_scale;

    // 4. Parallel adaptive supersampling across all covered screen pixels
    let bw = mask.x1 - mask.x0;
    let bh = mask.y1 - mask.y0;
    let n_threads = crate::pool::available_threads().min(bh.max(1));
    let rows_per = (bh + n_threads - 1) / n_threads;

    let mut colors = vec![[0.0f32; 5]; bw * bh];
    let nodes_ref = &nodes;

    crate::pool::parallel_chunks_mut(&mut colors, rows_per * bw, |tid, chunk| {
        let row_start = tid * rows_per;
        let row_cnt = chunk.len() / bw;
        const SS_FINE: usize = 16;
        const INV_SS_FINE2: f32 = 1.0 / (SS_FINE * SS_FINE) as f32;
        const EPS: f32 = 1e-4;
        let [ia, ib, ic, id, _, _] = root_inv.0;
        let mut memo = vec![(0u64, 0u64, [0.0f32; 5], false); nodes_ref.len()];

        for dr in 0..row_cnt {
            let py = mask.y0 + row_start + dr;
            let mrow = (row_start + dr) * bw;
            for dc in 0..bw {
                if mask.cov[mrow + dc] <= 0.0 {
                    continue;
                }
                let px = mask.x0 + dc;
                let fx0 = px as f64 + 0.083333333;
                let fx1 = px as f64 + 0.916666667;
                let fy0 = py as f64 + 0.083333333;
                let fy1 = py as f64 + 0.916666667;

                let (u00, v00) = root_inv.transform(fx0, fy0);
                let (c00, f00) = eval_pattern_point(nodes_ref, root_idx, root_scale, u00, v00, &mut memo);
                let (u10, v10) = root_inv.transform(fx1, fy0);
                let (c10, f10) = eval_pattern_point(nodes_ref, root_idx, root_scale, u10, v10, &mut memo);
                let (u01, v01) = root_inv.transform(fx0, fy1);
                let (c01, f01) = eval_pattern_point(nodes_ref, root_idx, root_scale, u01, v01, &mut memo);
                let (u11, v11) = root_inv.transform(fx1, fy1);
                let (c11, f11) = eval_pattern_point(nodes_ref, root_idx, root_scale, u11, v11, &mut memo);
                let (um, vm) = root_inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                let (cm, fm) = eval_pattern_point(nodes_ref, root_idx, root_scale, um, vm, &mut memo);

                let any_fine = f00 || f10 || f01 || f11 || fm;
                let close = |a: [f32; 5], b: [f32; 5]| {
                    (a[0] - b[0]).abs() < EPS
                        && (a[1] - b[1]).abs() < EPS
                        && (a[2] - b[2]).abs() < EPS
                        && (a[3] - b[3]).abs() < EPS
                        && (a[4] - b[4]).abs() < EPS
                };

                if !any_fine
                    && close(c00, cm)
                    && close(c10, cm)
                    && close(c01, cm)
                    && close(c11, cm)
                {
                    chunk[dr * bw + dc] = cm;
                } else {
                    let (ss, inv_ss2) = (SS_FINE, INV_SS_FINE2);
                    let step = 1.0 / ss as f64;
                    let du_x = ia * step;
                    let dv_x = ib * step;
                    let du_y = ic * step;
                    let dv_y = id * step;
                    let (mut row_u, mut row_v) =
                        root_inv.transform(px as f64 + 0.5 * step, py as f64 + 0.5 * step);
                    let mut acc = [0.0f32; 5];
                    for _ in 0..ss {
                        let mut u = row_u;
                        let mut v = row_v;
                        for _ in 0..ss {
                            let (c, _) = eval_pattern_point(nodes_ref, root_idx, root_scale, u, v, &mut memo);
                            acc[0] += c[0];
                            acc[1] += c[1];
                            acc[2] += c[2];
                            acc[3] += c[3];
                            acc[4] += c[4];
                            u += du_x;
                            v += dv_x;
                        }
                        row_u += du_y;
                        row_v += dv_y;
                    }
                    chunk[dr * bw + dc] = [
                        acc[0] * inv_ss2,
                        acc[1] * inv_ss2,
                        acc[2] * inv_ss2,
                        acc[3] * inv_ss2,
                        acc[4] * inv_ss2,
                    ];
                }
            }
        }
    });

    // 5. Composite onto destination surface (preserving separate cell shape vs opacity for knockout groups!)
    let w = interp.surface.width;
    let clip_ref = interp.state.clip.clone();
    let smask_ref = interp.state.soft_mask.clone();
    let mode = interp.state.blend_mode;
    for dr in 0..bh {
        let py = mask.y0 + dr;
        let srow = py * w;
        let mrow = dr * bw;
        for dc in 0..bw {
            let mut cov = mask.cov[mrow + dc];
            if cov <= 0.0 {
                continue;
            }
            let px = mask.x0 + dc;
            if let Some(cl) = &clip_ref {
                cov *= cl.alpha_at(px, py);
                if cov <= 0.0 {
                    continue;
                }
            }
            let p = colors[mrow + dc];
            let pa = p[3].clamp(0.0, 1.0);
            let ps = p[4].max(pa).clamp(0.0, 1.0);
            if ps > 1e-6 && (pa > 1e-6 || interp.surface.knockout) {
                let rgb = if pa > 1e-6 {
                    let inv_a = 1.0 / pa;
                    [
                        (p[0] * inv_a).clamp(0.0, 1.0),
                        (p[1] * inv_a).clamp(0.0, 1.0),
                        (p[2] * inv_a).clamp(0.0, 1.0),
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let q_cell = (pa / ps).clamp(0.0, 1.0);
                interp.surface.composite_pixel(
                    srow + px,
                    rgb,
                    cov * ps,
                    opacity * q_cell,
                    mode,
                    smask_ref.as_deref(),
                );
            }
        }
    }
    true
}

/// Iterative O(1)-stack DAG collector supporting up to 16,384 nested tiling patterns (`5.000 mosaicos encajados`!)
/// and emitting `raw_nodes` in post-order (children always precede parents).
fn collect_pattern_dag(
    doc: &Document,
    root_pat_obj: u32,
    obj_to_idx: &mut HashMap<u32, usize>,
    raw_nodes: &mut Vec<RawPatternNode>,
) -> bool {
    const MAX_DAG_NODES: usize = 16_384;
    struct DagFrame {
        obj_num: u32,
        node: Option<RawPatternNode>,
        children: Vec<u32>,
        next_child: usize,
    }
    // `state`: 1 = visiting (on stack -> cycle!), 2 = finished (in `obj_to_idx`)
    let mut state: HashMap<u32, u8> = HashMap::new();
    let parse_one = |pat_obj_num: u32| -> Option<(RawPatternNode, Vec<u32>)> {
        let pat_arc = doc.get_object(pat_obj_num).ok()?;
        let st = pat_arc.as_stream()?;
        let pat_type = dict_get(&st.dict, b"PatternType")
            .and_then(|o| doc.resolve_i64(o))
            .unwrap_or(0);
        if pat_type != 1 {
            return None;
        }
        let paint_type = dict_get(&st.dict, b"PaintType")
            .and_then(|o| doc.resolve_i64(o))
            .unwrap_or(1);
        if paint_type != 1 {
            return None;
        }
        let xstep = dict_get(&st.dict, b"XStep")
            .and_then(|o| doc.resolve_f64(o))
            .unwrap_or(0.0)
            .abs();
        let ystep = dict_get(&st.dict, b"YStep")
            .and_then(|o| doc.resolve_f64(o))
            .unwrap_or(0.0)
            .abs();
        if xstep < 1e-12 || ystep < 1e-12 {
            return None;
        }
        let bbox = read_pat_bbox(doc, &pat_arc, xstep, ystep);
        let matrix = read_pat_matrix(doc, &pat_arc);
        let pat_res = dict_get(&st.dict, b"Resources")
            .and_then(|res_raw| doc.resolve(res_raw).ok())
            .unwrap_or(PdfObj::Null);
        let mut sub_pats: HashMap<Vec<u8>, u32> = HashMap::new();
        if let Some(pd_raw) = pat_res.dict_get(b"Pattern") {
            if let Ok(pd) = doc.resolve(pd_raw) {
                if let Some(entries) = pd.as_dict() {
                    for (k, v) in entries {
                        if let Some((n, _)) = v.as_ref() {
                            sub_pats.insert(k.clone(), n);
                        }
                    }
                }
            }
        }
        let body = doc.decode_stream(st, 16 * 1024 * 1024).ok()?;
        let cell_tol = (xstep.min(ystep) / 16384.0).clamp(1e-6, 0.01);
        let (layers, children) = parse_pattern_cell(doc, &pat_res, &body, &sub_pats, cell_tol)?;
        Some((
            RawPatternNode {
                bbox,
                xstep,
                ystep,
                matrix,
                layers,
            },
            children,
        ))
    };

    let Some((root_node, root_children)) = parse_one(root_pat_obj) else {
        return false;
    };
    state.insert(root_pat_obj, 1);
    let mut stack = vec![DagFrame {
        obj_num: root_pat_obj,
        node: Some(root_node),
        children: root_children,
        next_child: 0,
    }];

    while let Some(top) = stack.last_mut() {
        if top.next_child < top.children.len() {
            let cid = top.children[top.next_child];
            top.next_child += 1;
            match state.get(&cid).copied() {
                Some(2) => continue,
                Some(1) => return false, // Cycle detected
                _ => {
                    if raw_nodes.len() + stack.len() >= MAX_DAG_NODES {
                        return false;
                    }
                    let Some((cnode, cchildren)) = parse_one(cid) else {
                        return false;
                    };
                    state.insert(cid, 1);
                    stack.push(DagFrame {
                        obj_num: cid,
                        node: Some(cnode),
                        children: cchildren,
                        next_child: 0,
                    });
                }
            }
        } else {
            let done = stack.pop().unwrap();
            if raw_nodes.len() >= MAX_DAG_NODES {
                return false;
            }
            let idx = raw_nodes.len();
            obj_to_idx.insert(done.obj_num, idx);
            raw_nodes.push(done.node.unwrap());
            state.insert(done.obj_num, 2);
        }
    }
    true
}

#[inline]
fn subpaths_bbox(subpaths: &[Subpath]) -> Option<[f64; 4]> {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut any = false;
    for sp in subpaths {
        for &(x, y) in &sp.pts {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            any = true;
        }
    }
    if any {
        Some([x0, y0, x1, y1])
    } else {
        None
    }
}

/// Detect whether a flattened single-contour subpath is a true topological axis-aligned rectangle
/// (`A3-CRIT-02`: rejects bowties, triangles with repeated vertex, open L-shapes, and zero-area paths!).
fn try_subpath_as_rect(sp: &Subpath) -> Option<[f64; 4]> {
    let pts = if sp.pts.len() == 5
        && (sp.pts[0].0 - sp.pts[4].0).abs() < 1e-6
        && (sp.pts[0].1 - sp.pts[4].1).abs() < 1e-6
    {
        &sp.pts[..4]
    } else if sp.pts.len() == 4 {
        &sp.pts[..4]
    } else {
        return None;
    };
    let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    if max_x - min_x <= 1e-6 || max_y - min_y <= 1e-6 {
        return None;
    }
    let mut corner_mask = 0u8;
    let mut prev_horiz: Option<bool> = None;
    for i in 0..4 {
        let (x, y) = pts[i];
        let is_max_x = if (x - min_x).abs() <= 1e-5 {
            0u8
        } else if (x - max_x).abs() <= 1e-5 {
            1u8
        } else {
            return None;
        };
        let is_max_y = if (y - min_y).abs() <= 1e-5 {
            0u8
        } else if (y - max_y).abs() <= 1e-5 {
            2u8
        } else {
            return None;
        };
        corner_mask |= 1u8 << (is_max_x | is_max_y);
        let (nx, ny) = pts[(i + 1) & 3];
        let horiz = (ny - y).abs() <= 1e-5 && (nx - x).abs() > 1e-6;
        let vert = (nx - x).abs() <= 1e-5 && (ny - y).abs() > 1e-6;
        if !(horiz ^ vert) {
            return None;
        }
        if let Some(ph) = prev_horiz {
            if ph == horiz {
                return None;
            }
        }
        prev_horiz = Some(horiz);
    }
    if corner_mask != 0b1111 {
        return None;
    }
    Some([min_x, min_y, max_x, max_y])
}

/// Parse an arbitrary PDF PatternType 1 content stream (rects, polygons, cubic Bézier curves `c`/`v`/`y`,
/// fills, strokes, `cm` transforms, named ColorSpaces like Separation/Indexed/ICCBased, and nested sub-patterns)
/// into general `RawLayer`s.
fn parse_pattern_cell(
    doc: &Document,
    pat_res: &PdfObj,
    body: &[u8],
    sub_pats: &HashMap<Vec<u8>, u32>,
    flat_tol: f64,
) -> Option<(Vec<RawLayer>, Vec<u32>)> {
    parse_pattern_cell_ext(doc, pat_res, body, sub_pats, flat_tol, false, None)
}

fn parse_pattern_cell_ext(
    doc: &Document,
    pat_res: &PdfObj,
    body: &[u8],
    sub_pats: &HashMap<Vec<u8>, u32>,
    flat_tol: f64,
    allow_blend: bool,
    uncolored_rgb: Option<[f32; 3]>,
) -> Option<(Vec<RawLayer>, Vec<u32>)> {
    #[derive(Clone)]
    struct CellState {
        ctm: Matrix,
        fill_cs: ColorSpace,
        stroke_cs: ColorSpace,
        fill_rgb: [f32; 3],
        stroke_rgb: [f32; 3],
        fill_alpha: f32,
        stroke_alpha: f32,
        blend_mode: BlendMode,
        fill_pat: Option<u32>,
        stroke_pat: Option<u32>,
        line_width: f64,
        line_cap: u8,
        line_join: u8,
        miter_limit: f64,
    }

    let init_rgb = uncolored_rgb.unwrap_or([0.0; 3]);
    let init_cs = if uncolored_rgb.is_some() {
        ColorSpace::DeviceRGB
    } else {
        ColorSpace::DeviceGray
    };
    let mut st = CellState {
        ctm: Matrix::IDENTITY,
        fill_cs: init_cs.clone(),
        stroke_cs: init_cs,
        fill_rgb: init_rgb,
        stroke_rgb: init_rgb,
        fill_alpha: 1.0,
        stroke_alpha: 1.0,
        blend_mode: BlendMode::Normal,
        fill_pat: None,
        stroke_pat: None,
        line_width: 1.0,
        line_cap: 0,
        line_join: 0,
        miter_limit: 10.0,
    };
    let mut stack: Vec<CellState> = Vec::new();
    let mut path = Path::default();
    let mut cur_pt: Option<(f64, f64)> = None;
    let mut start_pt: Option<(f64, f64)> = None;
    let mut layers: Vec<RawLayer> = Vec::new();
    let mut children: Vec<u32> = Vec::new();

    let emit_fill = |path: &Path,
                     st: &CellState,
                     rule: FillRule,
                     layers: &mut Vec<RawLayer>| {
        if path.ops.is_empty() {
            return;
        }
        let subs = flatten_path(path, st.ctm, flat_tol);
        if subs.is_empty() {
            return;
        }
        if subs.len() == 1 {
            if let Some(r) = try_subpath_as_rect(&subs[0]) {
                layers.push(RawLayer {
                    geom: LayerGeom::Rect(r),
                    paint_solid: st.fill_rgb,
                    paint_alpha: st.fill_alpha,
                    paint_blend: st.blend_mode,
                    paint_child_obj: st.fill_pat,
                });
                return;
            }
        }
        if let Some(bbox) = subpaths_bbox(&subs) {
            layers.push(RawLayer {
                geom: LayerGeom::General {
                    bbox,
                    subpaths: subs,
                    rule,
                },
                paint_solid: st.fill_rgb,
                paint_alpha: st.fill_alpha,
                paint_blend: st.blend_mode,
                paint_child_obj: st.fill_pat,
            });
        }
    };

    let emit_stroke = |path: &Path, st: &CellState, layers: &mut Vec<RawLayer>| -> bool {
        if path.ops.is_empty() {
            return true;
        }
        // `A3-MEDIO-03`: reject 0-width hairline or anisotropic CTM strokes so full renderer handles them!
        if st.line_width <= 0.0 {
            return false;
        }
        let [a, b, c, d, _, _] = st.ctm.0;
        let sx = a.hypot(b);
        let sy = c.hypot(d);
        let max_s = sx.max(sy);
        if max_s > 1e-9 && ((sx - sy).abs() > 0.02 * max_s || (a * c + b * d).abs() > 0.02 * sx * sy) {
            return false;
        }
        let subs = flatten_path(path, st.ctm, flat_tol);
        if subs.is_empty() {
            return true;
        }
        let lw = (st.line_width * st.ctm.avg_scale()).max(1e-6);
        let stroked = stroke_to_polygons(&subs, lw, st.line_cap, st.line_join, st.miter_limit);
        if let Some(bbox) = subpaths_bbox(&stroked) {
            layers.push(RawLayer {
                geom: LayerGeom::General {
                    bbox,
                    subpaths: stroked,
                    rule: FillRule::NonZero,
                },
                paint_solid: st.stroke_rgb,
                paint_alpha: st.stroke_alpha,
                paint_blend: st.blend_mode,
                paint_child_obj: st.stroke_pat,
            });
        }
        true
    };

    let mut lex = Lexer::new(body, 0);
    let mut args: Vec<PdfObj> = Vec::with_capacity(16);

    while !lex.is_eof() {
        lex.skip_ws_and_comments();
        let Some(b) = lex.peek() else { break };
        match b {
            b'/' => args.push(PdfObj::Name(lex.read_name().ok()?)),
            b'(' => args.push(PdfObj::Str(lex.read_literal_string().ok()?)),
            b'<' | b'[' => args.push(lex.parse_obj().ok()?),
            _ => {
                let word = lex.read_word();
                if word.is_empty() {
                    lex.pos += 1;
                    continue;
                }
                if let Some(i) = parse_i64_strict(word) {
                    args.push(PdfObj::Int(i));
                    continue;
                }
                if let Some(f) = parse_f64_pdf(word) {
                    args.push(PdfObj::Real(f));
                    continue;
                }
                match word {
                    b"q" => stack.push(st.clone()),
                    b"Q" => {
                        if let Some(prev) = stack.pop() {
                            st = prev;
                        }
                    }
                    b"cm" if args.len() >= 6 => {
                        let m = Matrix([
                            args[0].as_f64()?,
                            args[1].as_f64()?,
                            args[2].as_f64()?,
                            args[3].as_f64()?,
                            args[4].as_f64()?,
                            args[5].as_f64()?,
                        ]);
                        st.ctm = st.ctm.concat(m);
                    }
                    b"w" if !args.is_empty() => st.line_width = args[0].as_f64().unwrap_or(1.0),
                    b"J" if !args.is_empty() => {
                        st.line_cap = args[0].as_i64().unwrap_or(0).clamp(0, 2) as u8;
                    }
                    b"j" if !args.is_empty() => {
                        st.line_join = args[0].as_i64().unwrap_or(0).clamp(0, 2) as u8;
                    }
                    b"M" if !args.is_empty() => {
                        st.miter_limit = args[0].as_f64().unwrap_or(10.0).max(1.0);
                    }
                    b"rg" if args.len() >= 3 => {
                        st.fill_cs = ColorSpace::DeviceRGB;
                        st.fill_rgb = [
                            args[0].as_f64()? as f32,
                            args[1].as_f64()? as f32,
                            args[2].as_f64()? as f32,
                        ];
                        st.fill_pat = None;
                    }
                    b"RG" if args.len() >= 3 => {
                        st.stroke_cs = ColorSpace::DeviceRGB;
                        st.stroke_rgb = [
                            args[0].as_f64()? as f32,
                            args[1].as_f64()? as f32,
                            args[2].as_f64()? as f32,
                        ];
                        st.stroke_pat = None;
                    }
                    b"g" if !args.is_empty() => {
                        st.fill_cs = ColorSpace::DeviceGray;
                        let v = args[0].as_f64()? as f32;
                        st.fill_rgb = [v, v, v];
                        st.fill_pat = None;
                    }
                    b"G" if !args.is_empty() => {
                        st.stroke_cs = ColorSpace::DeviceGray;
                        let v = args[0].as_f64()? as f32;
                        st.stroke_rgb = [v, v, v];
                        st.stroke_pat = None;
                    }
                    b"k" if args.len() >= 4 => {
                        st.fill_cs = ColorSpace::DeviceCMYK;
                        st.fill_rgb = ColorSpace::DeviceCMYK.to_rgb(&[
                            args[0].as_f64()?,
                            args[1].as_f64()?,
                            args[2].as_f64()?,
                            args[3].as_f64()?,
                        ]);
                        st.fill_pat = None;
                    }
                    b"K" if args.len() >= 4 => {
                        st.stroke_cs = ColorSpace::DeviceCMYK;
                        st.stroke_rgb = ColorSpace::DeviceCMYK.to_rgb(&[
                            args[0].as_f64()?,
                            args[1].as_f64()?,
                            args[2].as_f64()?,
                            args[3].as_f64()?,
                        ]);
                        st.stroke_pat = None;
                    }
                    b"cs" if !args.is_empty() => {
                        if let Ok(cs) = ColorSpace::from_obj(doc, &args[0], Some(pat_res)) {
                            let init = cs.initial_color();
                            if !init.is_empty() {
                                st.fill_rgb = cs.to_rgb(&init);
                            }
                            st.fill_cs = cs;
                            st.fill_pat = None;
                        }
                    }
                    b"CS" if !args.is_empty() => {
                        if let Ok(cs) = ColorSpace::from_obj(doc, &args[0], Some(pat_res)) {
                            let init = cs.initial_color();
                            if !init.is_empty() {
                                st.stroke_rgb = cs.to_rgb(&init);
                            }
                            st.stroke_cs = cs;
                            st.stroke_pat = None;
                        }
                    }
                    b"gs" if !args.is_empty() => {
                        if let Some(gs_name) = args[0].as_name() {
                            if let Some(gs_dict) = pat_res
                                .dict_get(b"ExtGState")
                                .and_then(|o| doc.resolve(o).ok())
                                .and_then(|d| d.dict_get(gs_name).cloned())
                                .and_then(|o| doc.resolve(&o).ok())
                            {
                                if let Some(ca) = gs_dict.dict_get(b"ca").and_then(|o| doc.resolve_f64(o)) {
                                    st.fill_alpha = (ca as f32).clamp(0.0, 1.0);
                                }
                                if let Some(ca) = gs_dict.dict_get(b"CA").and_then(|o| doc.resolve_f64(o)) {
                                    st.stroke_alpha = (ca as f32).clamp(0.0, 1.0);
                                }
                                if let Some(lw) = gs_dict.dict_get(b"LW").and_then(|o| doc.resolve_f64(o)) {
                                    st.line_width = lw.max(0.0);
                                }
                                if let Some(lc) = gs_dict.dict_get(b"LC").and_then(|o| doc.resolve_i64(o)) {
                                    st.line_cap = lc.clamp(0, 2) as u8;
                                }
                                if let Some(lj) = gs_dict.dict_get(b"LJ").and_then(|o| doc.resolve_i64(o)) {
                                    st.line_join = lj.clamp(0, 2) as u8;
                                }
                                if let Some(ml) = gs_dict.dict_get(b"ML").and_then(|o| doc.resolve_f64(o)) {
                                    st.miter_limit = ml.max(1.0);
                                }
                                // `A3-MEDIO-03`: reject ExtGState dash `/D` in vector pyramid cell parser
                                if gs_dict.dict_get(b"D").is_some() {
                                    return None;
                                }
                                if let Some(bm_obj) = gs_dict.dict_get(b"BM") {
                                    if let Ok(bm_res) = doc.resolve(bm_obj) {
                                        let m = match &bm_res {
                                            PdfObj::Name(n) => BlendMode::from_name(n),
                                            PdfObj::Array(a) => a
                                                .iter()
                                                .filter_map(|it| doc.resolve(it).ok())
                                                .filter_map(|it| {
                                                    it.as_name().and_then(BlendMode::from_name_opt)
                                                })
                                                .next()
                                                .unwrap_or(BlendMode::Normal),
                                            _ => BlendMode::Normal,
                                        };
                                        if m != BlendMode::Normal && !allow_blend {
                                            return None;
                                        }
                                        st.blend_mode = m;
                                    }
                                }
                                if let Some(sm_raw) = gs_dict.dict_get(b"SMask") {
                                    if let Ok(sm_obj) = doc.resolve(sm_raw) {
                                        if sm_obj.as_name() != Some(b"None") && !sm_obj.is_null() {
                                            return None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    b"ri" | b"i" | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {}
                    b"sc" | b"scn" => {
                        if let Some(name) = args.last().and_then(|o| o.as_name()) {
                            // If tint components precede the pattern name (uncolored PaintType 2 sub-pattern),
                            // fall back from the PaintType-1-only pyramid engine to full pattern rendering!
                            if args.len() > 1 {
                                return None;
                            }
                            let cid = *sub_pats.get(name)?;
                            st.fill_pat = Some(cid);
                            if !children.contains(&cid) {
                                children.push(cid);
                            }
                        } else if !args.is_empty() {
                            let mut comps = Vec::with_capacity(args.len());
                            for a in &args {
                                if let Some(v) = a.as_f64() {
                                    comps.push(v);
                                }
                            }
                            if !comps.is_empty() {
                                st.fill_rgb = st.fill_cs.to_rgb(&comps);
                                st.fill_pat = None;
                            }
                        }
                    }
                    b"SC" | b"SCN" => {
                        if let Some(name) = args.last().and_then(|o| o.as_name()) {
                            if args.len() > 1 {
                                return None;
                            }
                            let cid = *sub_pats.get(name)?;
                            st.stroke_pat = Some(cid);
                            if !children.contains(&cid) {
                                children.push(cid);
                            }
                        } else if !args.is_empty() {
                            let mut comps = Vec::with_capacity(args.len());
                            for a in &args {
                                if let Some(v) = a.as_f64() {
                                    comps.push(v);
                                }
                            }
                            if !comps.is_empty() {
                                st.stroke_rgb = st.stroke_cs.to_rgb(&comps);
                                st.stroke_pat = None;
                            }
                        }
                    }
                    b"re" if args.len() >= 4 => {
                        let x = args[0].as_f64()?;
                        let y = args[1].as_f64()?;
                        let w = args[2].as_f64()?;
                        let h = args[3].as_f64()?;
                        path.ops.push(PathOp::MoveTo(x, y));
                        path.ops.push(PathOp::LineTo(x + w, y));
                        path.ops.push(PathOp::LineTo(x + w, y + h));
                        path.ops.push(PathOp::LineTo(x, y + h));
                        path.ops.push(PathOp::Close);
                        cur_pt = Some((x, y));
                        start_pt = Some((x, y));
                    }
                    b"m" if args.len() >= 2 => {
                        let x = args[0].as_f64()?;
                        let y = args[1].as_f64()?;
                        path.ops.push(PathOp::MoveTo(x, y));
                        cur_pt = Some((x, y));
                        start_pt = Some((x, y));
                    }
                    b"l" if args.len() >= 2 => {
                        let x = args[0].as_f64()?;
                        let y = args[1].as_f64()?;
                        path.ops.push(PathOp::LineTo(x, y));
                        cur_pt = Some((x, y));
                    }
                    b"c" if args.len() >= 6 => {
                        let (x1, y1) = (args[0].as_f64()?, args[1].as_f64()?);
                        let (x2, y2) = (args[2].as_f64()?, args[3].as_f64()?);
                        let (x3, y3) = (args[4].as_f64()?, args[5].as_f64()?);
                        path.ops.push(PathOp::CubicTo(x1, y1, x2, y2, x3, y3));
                        cur_pt = Some((x3, y3));
                    }
                    b"v" if args.len() >= 4 => {
                        let (cx, cy) = cur_pt.unwrap_or((0.0, 0.0));
                        let (x2, y2) = (args[0].as_f64()?, args[1].as_f64()?);
                        let (x3, y3) = (args[2].as_f64()?, args[3].as_f64()?);
                        path.ops.push(PathOp::CubicTo(cx, cy, x2, y2, x3, y3));
                        cur_pt = Some((x3, y3));
                    }
                    b"y" if args.len() >= 4 => {
                        let (x1, y1) = (args[0].as_f64()?, args[1].as_f64()?);
                        let (x3, y3) = (args[2].as_f64()?, args[3].as_f64()?);
                        path.ops.push(PathOp::CubicTo(x1, y1, x3, y3, x3, y3));
                        cur_pt = Some((x3, y3));
                    }
                    b"h" => {
                        path.ops.push(PathOp::Close);
                        if let Some(sp) = start_pt {
                            cur_pt = Some(sp);
                        }
                    }
                    b"f" | b"F" => {
                        emit_fill(&path, &st, FillRule::NonZero, &mut layers);
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"f*" => {
                        emit_fill(&path, &st, FillRule::EvenOdd, &mut layers);
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"S" => {
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"s" => {
                        path.ops.push(PathOp::Close);
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"B" => {
                        emit_fill(&path, &st, FillRule::NonZero, &mut layers);
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"B*" => {
                        emit_fill(&path, &st, FillRule::EvenOdd, &mut layers);
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"b" => {
                        path.ops.push(PathOp::Close);
                        emit_fill(&path, &st, FillRule::NonZero, &mut layers);
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"b*" => {
                        path.ops.push(PathOp::Close);
                        emit_fill(&path, &st, FillRule::EvenOdd, &mut layers);
                        if !emit_stroke(&path, &st, &mut layers) { return None; }
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    b"n" => {
                        path.clear();
                        cur_pt = None;
                        start_pt = None;
                    }
                    _ => return None,
                }
                args.clear();
            }
        }
    }

    Some((layers, children))
}

fn read_pat_matrix(doc: &Document, pat_obj: &PdfObj) -> Matrix {
    pat_obj
        .dict_get(b"Matrix")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_array().map(|a| a.to_vec()))
        .filter(|a| a.len() >= 6)
        .map(|a| {
            Matrix([
                doc.resolve_f64(&a[0]).unwrap_or(1.0),
                doc.resolve_f64(&a[1]).unwrap_or(0.0),
                doc.resolve_f64(&a[2]).unwrap_or(0.0),
                doc.resolve_f64(&a[3]).unwrap_or(1.0),
                doc.resolve_f64(&a[4]).unwrap_or(0.0),
                doc.resolve_f64(&a[5]).unwrap_or(0.0),
            ])
        })
        .unwrap_or(Matrix::IDENTITY)
}

fn read_pat_bbox(doc: &Document, pat_obj: &PdfObj, xstep: f64, ystep: f64) -> [f64; 4] {
    pat_obj
        .dict_get(b"BBox")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_array().map(|a| a.to_vec()))
        .filter(|a| a.len() >= 4)
        .map(|a| {
            let x0 = doc.resolve_f64(&a[0]).unwrap_or(0.0);
            let y0 = doc.resolve_f64(&a[1]).unwrap_or(0.0);
            let x1 = doc.resolve_f64(&a[2]).unwrap_or(xstep);
            let y1 = doc.resolve_f64(&a[3]).unwrap_or(ystep);
            [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
        })
        .unwrap_or([0.0, 0.0, xstep, ystep])
}

/// Detect whether a tiling pattern's `/Resources` (or nested non-isolated Form / Pattern `/Resources`)
/// declare any `/ExtGState` with a non-Normal `/BM` blend mode or `/SMask` (`mosaico_diferencia`, `mosaico_dos_modos`).
fn pattern_uses_non_normal_blend(doc: &Document, pat_res: &PdfObj) -> bool {
    fn walk(
        doc: &Document,
        res: &PdfObj,
        depth: usize,
        visited: &mut HashSet<u32>,
        budget: &mut usize,
    ) -> bool {
        if depth > 16 || *budget == 0 {
            return false;
        }
        *budget -= 1;
        let res_owned;
        let res_ref: &PdfObj = if let Some((n, _)) = res.as_ref() {
            if !visited.insert(n) {
                return false;
            }
            match doc.get_object(n) {
                Ok(a) => {
                    res_owned = a;
                    &res_owned
                }
                Err(_) => return false,
            }
        } else {
            res
        };
        if let Some(gs_raw) = res_ref.dict_get(b"ExtGState") {
            if let Ok(gs_dict) = doc.resolve_arc(gs_raw) {
                if let Some(entries) = gs_dict.as_dict() {
                    for (_, v) in entries {
                        if *budget == 0 {
                            break;
                        }
                        *budget -= 1;
                        let Ok(g) = doc.resolve_arc(v) else { continue };
                        if let Some(bm_raw) = g.dict_get(b"BM") {
                            if let Ok(bm_obj) = doc.resolve(bm_raw) {
                                let m = match &bm_obj {
                                    PdfObj::Name(n) => BlendMode::from_name(n),
                                    PdfObj::Array(a) => a
                                        .iter()
                                        .filter_map(|it| doc.resolve(it).ok())
                                        .filter_map(|it| it.as_name().and_then(BlendMode::from_name_opt))
                                        .next()
                                        .unwrap_or(BlendMode::Normal),
                                    _ => BlendMode::Normal,
                                };
                                if m != BlendMode::Normal {
                                    return true;
                                }
                            }
                        }
                        if let Some(sm_raw) = g.dict_get(b"SMask") {
                            if let Ok(sm_obj) = doc.resolve(sm_raw) {
                                if sm_obj.as_name() != Some(b"None") && !sm_obj.is_null() {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(xo_raw) = res_ref.dict_get(b"XObject") {
            if let Ok(xo_dict) = doc.resolve_arc(xo_raw) {
                if let Some(entries) = xo_dict.as_dict() {
                    for (_, v) in entries {
                        if *budget == 0 {
                            break;
                        }
                        let Ok(f_obj) = doc.resolve_arc(v) else { continue };
                        if let Some(st) = f_obj.as_stream() {
                            if st.obj_num != 0 && !visited.insert(st.obj_num) {
                                continue;
                            }
                            if dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) == Some(b"Form") {
                                let is_iso = dict_get(&st.dict, b"Group")
                                    .and_then(|o| doc.resolve_arc(o).ok())
                                    .and_then(|g| g.dict_get(b"I").and_then(|b| b.as_bool()))
                                    .unwrap_or(false);
                                if !is_iso {
                                    if let Some(fres) = dict_get(&st.dict, b"Resources") {
                                        if walk(doc, fres, depth + 1, visited, budget) {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(pat_raw) = res_ref.dict_get(b"Pattern") {
            if let Ok(pat_dict) = doc.resolve_arc(pat_raw) {
                if let Some(entries) = pat_dict.as_dict() {
                    for (_, v) in entries {
                        if *budget == 0 {
                            break;
                        }
                        let Ok(p_obj) = doc.resolve_arc(v) else { continue };
                        if let Some(st) = p_obj.as_stream() {
                            if st.obj_num != 0 && !visited.insert(st.obj_num) {
                                continue;
                            }
                            if let Some(pres) = dict_get(&st.dict, b"Resources") {
                                if walk(doc, pres, depth + 1, visited, budget) {
                                    return true;
                                }
                            }
                        } else if p_obj.dict_get(b"PatternType").and_then(|o| doc.resolve_i64(o)) == Some(2) {
                            // PatternType 2 dictionary with non-Normal `/ExtGState` (`patron_sombreado_multiply`)!
                            if let Some(gs_raw) = p_obj.dict_get(b"ExtGState") {
                                if let Ok(g) = doc.resolve_arc(gs_raw) {
                                    if let Some(bm_raw) = g.dict_get(b"BM") {
                                        if let Ok(bm_obj) = doc.resolve(bm_raw) {
                                            let m = match &bm_obj {
                                                PdfObj::Name(n) => BlendMode::from_name(n),
                                                PdfObj::Array(a) => a
                                                    .iter()
                                                    .filter_map(|it| doc.resolve(it).ok())
                                                    .filter_map(|it| {
                                                        it.as_name().and_then(BlendMode::from_name_opt)
                                                    })
                                                    .next()
                                                    .unwrap_or(BlendMode::Normal),
                                                _ => BlendMode::Normal,
                                            };
                                            if m != BlendMode::Normal {
                                                return true;
                                            }
                                        }
                                    }
                                    if let Some(sm_raw) = g.dict_get(b"SMask") {
                                        if let Ok(sm_obj) = doc.resolve(sm_raw) {
                                            if sm_obj.as_name() != Some(b"None") && !sm_obj.is_null() {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }
    let mut visited = HashSet::new();
    let mut budget = 4096usize;
    walk(doc, pat_res, 0, &mut visited, &mut budget)
}

/// Fast exact parallel vector-cell evaluator for non-isolated Tiling Patterns whose cell uses
/// non-Normal blend modes (`mosaico_diferencia`, `mosaico_dos_modos`, ISO 32000-1 §11.6.2).
/// Works at ANY tile density (even millions of subpixel tiles!) by blending cell layers directly
/// against the live destination backdrop at 4×4 supersamples per pixel!
#[allow(clippy::too_many_arguments)]
fn render_backdrop_blend_pattern(
    interp: &mut Interpreter<'_>,
    st: &crate::pdf::object::PdfStream,
    pat_res: &PdfObj,
    paint_type: i64,
    bb: [f64; 4],
    xstep: f64,
    ystep: f64,
    full_pat_ctm: Matrix,
    mask: &CoverageMask,
    opacity: f32,
    is_stroke: bool,
) -> bool {
    let Some(inv_pat) = full_pat_ctm.invert() else {
        return false;
    };
    let Ok(body) = interp.doc.decode_stream(st, 16 * 1024 * 1024) else {
        return false;
    };
    let uncolored = if paint_type == 2 {
        Some(if is_stroke {
            interp.state.stroke_rgb()
        } else {
            interp.state.fill_rgb()
        })
    } else {
        None
    };
    let empty_sub: HashMap<Vec<u8>, u32> = HashMap::new();
    let cell_tol = (xstep.min(ystep) / 16384.0).clamp(1e-6, 0.01);
    let Some((layers, children)) = parse_pattern_cell_ext(
        interp.doc,
        pat_res,
        &body,
        &empty_sub,
        cell_tol,
        true,
        uncolored,
    ) else {
        return false;
    };
    if !children.is_empty() {
        return false;
    }
    let mw = mask.x1 - mask.x0;
    let mh = mask.y1 - mask.y0;
    if mw == 0 || mh == 0 {
        return true;
    }
    if layers.is_empty() {
        return true;
    }

    let overlapping = (bb[2] - bb[0]) > xstep + 1e-6 || (bb[3] - bb[1]) > ystep + 1e-6;
    let mut gx0 = f64::INFINITY;
    let mut gy0 = f64::INFINITY;
    let mut gx1 = f64::NEG_INFINITY;
    let mut gy1 = f64::NEG_INFINITY;
    for l in &layers {
        let b = l.geom.bbox();
        gx0 = gx0.min(b[0]);
        gy0 = gy0.min(b[1]);
        gx1 = gx1.max(b[2]);
        gy1 = gy1.max(b[3]);
    }
    let geom_bbox = [gx0.max(bb[0]), gy0.max(bb[1]), gx1.min(bb[2]), gy1.min(bb[3])];
    if geom_bbox[0] > geom_bbox[2] || geom_bbox[1] > geom_bbox[3] {
        return true;
    }

    interp.surface.ensure_bg();
    let inv_xstep = 1.0 / xstep;
    let inv_ystep = 1.0 / ystep;
    let outer_mode = interp.state.blend_mode;
    let clip_ref = interp.state.clip.clone();
    let smask_ref = interp.state.soft_mask.clone();
    let w_surf = interp.surface.width;

    // Evaluate each covered pixel against its live initial backdrop `[b0_r, b0_g, b0_b, b0_a]`
    let eval_sample = |u: f64, v: f64, b0: [f32; 4]| -> ([f32; 4], f32) {
        let tx = (u - bb[0]) * inv_xstep;
        let ty = (v - bb[1]) * inv_ystep;
        let base_lx = bb[0] + (tx - tx.floor()) * xstep;
        let base_ly = bb[1] + (ty - ty.floor()) * ystep;
        if !overlapping && (base_lx > bb[2] || base_ly > bb[3]) {
            return (b0, 0.0);
        }
        let (kx_lo, kx_hi, ky_lo, ky_hi) = if overlapping {
            let kx0 = ((geom_bbox[0] - base_lx) * inv_xstep).ceil() as i64;
            let kx1 = ((geom_bbox[2] - base_lx) * inv_xstep).floor() as i64;
            let ky0 = ((geom_bbox[1] - base_ly) * inv_ystep).ceil() as i64;
            let ky1 = ((geom_bbox[3] - base_ly) * inv_ystep).floor() as i64;
            if kx0 > kx1 || ky0 > ky1 {
                return (b0, 0.0);
            }
            if (kx1 - kx0 + 1).saturating_mul(ky1 - ky0 + 1) > 1024 {
                (kx0, (kx0 + 31).min(kx1), ky0, (ky0 + 31).min(ky1))
            } else {
                (kx0, kx1, ky0, ky1)
            }
        } else {
            (0, 0, 0, 0)
        };

        let mut cur = b0;
        let mut ga = 0.0f32;
        // Painter's order: larger `(kx, ky)` (= smaller tile index `(ix - kx, iy - ky)`) painted FIRST!
        for ky in (ky_lo..=ky_hi).rev() {
            let ly = base_ly + (ky as f64) * ystep;
            if ly < bb[1] || ly > bb[3] {
                continue;
            }
            for kx in (kx_lo..=kx_hi).rev() {
                let lx = base_lx + (kx as f64) * xstep;
                if lx < bb[0] || lx > bb[2] {
                    continue;
                }
                for layer in &layers {
                    let a_s = layer.paint_alpha.clamp(0.0, 1.0);
                    if a_s <= 1e-6 || !layer.geom.contains(lx, ly) {
                        continue;
                    }
                    let a_b = cur[3];
                    let a_r = a_b + a_s - a_b * a_s;
                    if a_r > 1e-7 {
                        let s_rgb = layer.paint_solid;
                        let blended = if layer.paint_blend == BlendMode::Normal || a_b <= 1e-7 {
                            s_rgb
                        } else {
                            crate::render::blend::blend_rgb(
                                layer.paint_blend,
                                [cur[0], cur[1], cur[2]],
                                s_rgb,
                            )
                        };
                        let inv_ar = 1.0 / a_r;
                        let k_b = (1.0 - a_s) * a_b;
                        let k_s = (1.0 - a_b) * a_s;
                        let k_both = a_b * a_s;
                        cur = [
                            ((k_b * cur[0] + k_s * s_rgb[0] + k_both * blended[0]) * inv_ar)
                                .clamp(0.0, 1.0),
                            ((k_b * cur[1] + k_s * s_rgb[1] + k_both * blended[1]) * inv_ar)
                                .clamp(0.0, 1.0),
                            ((k_b * cur[2] + k_s * s_rgb[2] + k_both * blended[2]) * inv_ar)
                                .clamp(0.0, 1.0),
                            a_r.clamp(0.0, 1.0),
                        ];
                    }
                    ga = ga + a_s - ga * a_s;
                }
            }
        }
        (cur, ga)
    };

    // Snapshot backdrop over `[mask.x0..mask.x1, mask.y0..mask.y1)` so workers evaluate lock-free in parallel!
    let mut b0_crop = vec![[1.0f32; 4]; mw * mh];
    if interp.surface.knockout {
        if let Some(ref ib) = interp.surface.initial_backdrop {
            for dy in 0..mh {
                let s_off = (mask.y0 + dy) * w_surf + mask.x0;
                b0_crop[dy * mw..(dy + 1) * mw].copy_from_slice(&ib[s_off..s_off + mw]);
            }
        } else {
            b0_crop.fill([0.0; 4]);
        }
    } else if let Some(ref rgb8) = interp.surface.rgb8 {
        const INV255: f32 = 1.0 / 255.0;
        for dy in 0..mh {
            let s_off = ((mask.y0 + dy) * w_surf + mask.x0) * 3;
            let dst_r = &mut b0_crop[dy * mw..(dy + 1) * mw];
            for (px3, d) in rgb8[s_off..s_off + mw * 3].chunks_exact(3).zip(dst_r.iter_mut()) {
                *d = [
                    px3[0] as f32 * INV255,
                    px3[1] as f32 * INV255,
                    px3[2] as f32 * INV255,
                    1.0,
                ];
            }
        }
    } else {
        let premul = interp.surface.premul;
        for dy in 0..mh {
            let s_off = (mask.y0 + dy) * w_surf + mask.x0;
            let dst_r = &mut b0_crop[dy * mw..(dy + 1) * mw];
            for (sp, d) in interp.surface.pixels[s_off..s_off + mw].iter().zip(dst_r.iter_mut()) {
                if premul && sp[3] > 1e-6 {
                    let inv = 1.0 / sp[3];
                    *d = [sp[0] * inv, sp[1] * inv, sp[2] * inv, sp[3]];
                } else {
                    *d = *sp;
                }
            }
        }
    }

    // Output `(isolated_src_rgb, group_alpha)` per pixel after ISO 32000-1 §11.4.5 backdrop removal!
    let mut out_px = vec![[0.0f32; 4]; mw * mh];
    let n_threads = crate::pool::available_threads().min(mh.max(1));
    let rows_per = (mh + n_threads - 1) / n_threads;
    let b0_ref = &b0_crop;

    crate::pool::parallel_chunks_mut(&mut out_px, rows_per * mw, |tid, chunk| {
        let row_start = tid * rows_per;
        let row_cnt = chunk.len() / mw;
        const SS: usize = 4;
        let step = 1.0 / SS as f64;
        let inv_ss2 = 1.0 / (SS * SS) as f32;
        let [ia, ib, ic, id, _, _] = inv_pat.0;
        let du_x = ia * step;
        let dv_x = ib * step;
        let du_y = ic * step;
        let dv_y = id * step;

        for dr in 0..row_cnt {
            let gy = row_start + dr;
            let py = mask.y0 + gy;
            let mrow = gy * mw;
            for dc in 0..mw {
                if mask.cov[mrow + dc] <= 0.0 {
                    continue;
                }
                let px = mask.x0 + dc;
                let b0 = b0_ref[mrow + dc];
                let (mut row_u, mut row_v) =
                    inv_pat.transform(px as f64 + 0.5 * step, py as f64 + 0.5 * step);
                let mut sum_pm = [0.0f32; 3];
                let mut sum_an = 0.0f32;
                let mut sum_ga = 0.0f32;
                for _ in 0..SS {
                    let mut u = row_u;
                    let mut v = row_v;
                    for _ in 0..SS {
                        let (cn, ga) = eval_sample(u, v, b0);
                        sum_pm[0] += cn[0] * cn[3];
                        sum_pm[1] += cn[1] * cn[3];
                        sum_pm[2] += cn[2] * cn[3];
                        sum_an += cn[3];
                        sum_ga += ga;
                        u += du_x;
                        v += dv_x;
                    }
                    row_u += du_y;
                    row_v += dv_y;
                }
                let ga_avg = (sum_ga * inv_ss2).clamp(0.0, 1.0);
                if ga_avg <= 1e-6 {
                    continue;
                }
                let an_avg = (sum_an * inv_ss2).clamp(0.0, 1.0);
                // ISO 32000-1 §11.4.5 non-isolated backdrop removal:
                // `C = C_n + (C_n - C_0) * (a_0 / a_g - a_0)` <=> `a_g * C = a_n * C_n - a_0 * (1 - a_g) * C_0`
                let pm_n = [sum_pm[0] * inv_ss2, sum_pm[1] * inv_ss2, sum_pm[2] * inv_ss2];
                let rem_b0 = b0[3] * (1.0 - ga_avg);
                let inv_ga = 1.0 / ga_avg;
                let _ = an_avg;
                let c_pure = [
                    ((pm_n[0] - rem_b0 * b0[0]) * inv_ga).clamp(0.0, 1.0),
                    ((pm_n[1] - rem_b0 * b0[1]) * inv_ga).clamp(0.0, 1.0),
                    ((pm_n[2] - rem_b0 * b0[2]) * inv_ga).clamp(0.0, 1.0),
                ];
                chunk[dr * mw + dc] = [c_pure[0], c_pure[1], c_pure[2], ga_avg];
            }
        }
    });

    for dy in 0..mh {
        let py = mask.y0 + dy;
        let srow = py * w_surf;
        let mrow = dy * mw;
        for dx in 0..mw {
            let mut cov = mask.cov[mrow + dx];
            if cov <= 0.0 {
                continue;
            }
            let px = mask.x0 + dx;
            if let Some(ref cl) = clip_ref {
                cov *= cl.alpha_at(px, py);
                if cov <= 0.0 {
                    continue;
                }
            }
            let p = out_px[mrow + dx];
            if p[3] > 1e-6 {
                interp.surface.composite_pixel(
                    srow + px,
                    [p[0], p[1], p[2]],
                    cov * p[3],
                    opacity,
                    outer_mode,
                    smask_ref.as_deref(),
                );
            }
        }
    }
    true
}

/// Fast exact Tile-Once-Blit-Parallel renderer for non-overlapping `PatternType 1` cells.
/// Renders the pattern cell ONCE into a compact `tw × th` RGBA buffer via the full `Interpreter`
/// (supporting Image/Form `Do`, text, shadings, paths, clips, PaintType 1 & 2) and tiles it
/// across `mask` in parallel across all CPU cores!
#[allow(clippy::too_many_arguments)]
fn render_single_tile_and_repeat(
    interp: &mut Interpreter<'_>,
    st: &crate::pdf::object::PdfStream,
    pat_res: &PdfObj,
    pat_obj_num: u32,
    paint_type: i64,
    bb: [f64; 4],
    xstep: f64,
    ystep: f64,
    full_pat_ctm: Matrix,
    mask: &CoverageMask,
    opacity: f32,
    is_stroke: bool,
) -> Result<bool> {
    let Some(inv_pat) = full_pat_ctm.invert() else {
        return Ok(false);
    };
    let raw_bb_w = (bb[2] - bb[0]).max(1e-9);
    let raw_bb_h = (bb[3] - bb[1]).max(1e-9);
    let overlapping = raw_bb_w > xstep + 1e-4 || raw_bb_h > ystep + 1e-4;
    // When `BBox > XStep/YStep`, composite overlapping translations into a periodic `XStep × YStep`
    // super-cell anchored at `(bb[0], bb[1])`!
    let (mut bb_w, mut bb_h, cell_top_y) = if overlapping {
        (xstep.max(1e-9), ystep.max(1e-9), bb[1] + ystep)
    } else {
        (raw_bb_w, raw_bb_h, bb[3])
    };
    let tx_px = (full_pat_ctm.0[0] * bb_w).hypot(full_pat_ctm.0[1] * bb_w);
    let ty_px = (full_pat_ctm.0[2] * bb_h).hypot(full_pat_ctm.0[3] * bb_h);
    let step_x_px = (full_pat_ctm.0[0] * xstep).hypot(full_pat_ctm.0[1] * xstep);
    let step_y_px = (full_pat_ctm.0[2] * ystep).hypot(full_pat_ctm.0[3] * ystep);
    if !tx_px.is_finite() || !ty_px.is_finite() || tx_px <= 0.0 || ty_px <= 0.0 {
        return Ok(false);
    }

    // `A3-CRIT-08`: subpixel / 1-px periodic tiling: when the PERIODIC STEP `(xstep, ystep)` is <= 1.05 px,
    // each output pixel integrates >= 1 full periodic cell -> exact area-averaged cell color!
    // Anisotropic 1D micro-tiling (`b8`: `step_x_px <= 1.05` with `step_y_px > 1.05`, or `b8y` swapped)
    // integrates analytically along the subpixel axis into a `1 × th` or `tw × 1` strip while keeping
    // full up-to-2048px resolution along the macroscopic axis!
    let is_micro = step_x_px <= 1.05 && step_y_px <= 1.05;
    let is_micro_x = !is_micro && !overlapping && step_x_px <= 1.05;
    let is_micro_y = !is_micro && !overlapping && step_y_px <= 1.05;
    let is_subpixel_cell = !is_micro
        && !is_micro_x
        && !is_micro_y
        && (tx_px < 1.5 || ty_px < 1.5)
        && !overlapping;
    // Choose crisp tile resolution per axis so anisotropic tiles (e.g. `100×1`) preserve full
    // resolution on the long axis while oversampling only the subpixel axis!
    let ox_cnt = if overlapping {
        (raw_bb_w / xstep).ceil().max(1.0) as usize
    } else {
        1usize
    };
    let oy_cnt = if overlapping {
        (raw_bb_h / ystep).ceil().max(1.0) as usize
    } else {
        1usize
    };
    let use_fold = overlapping && ox_cnt.saturating_mul(oy_cnt) > 64;
    let (mut tw, mut th) = if is_micro {
        (16usize, 16usize)
    } else {
        let mut sx = if is_micro_x || (tx_px < 1.5 && is_subpixel_cell) {
            16.0
        } else if tx_px < 16.0 {
            (tx_px * 2.0).ceil()
        } else {
            tx_px.ceil()
        };
        let mut sy = if is_micro_y || (ty_px < 1.5 && ty_px < 16.0 && is_subpixel_cell) {
            16.0
        } else if ty_px < 16.0 {
            (ty_px * 2.0).ceil()
        } else {
            ty_px.ceil()
        };
        // Support very long & narrow tiling cells (`un mosaico larguísimo y estrecho`, e.g. `20,000 × 4` px!)
        // at full 1:1 resolution up to 65,536 px along the long axis while keeping `tw * th <= 4,194,304`!
        sx = sx.clamp(4.0, 65_536.0);
        sy = sy.clamp(4.0, 65_536.0);
        if sx * sy > 4_194_304.0 {
            let scale = (4_194_304.0 / (sx * sy)).sqrt();
            sx = (sx * scale).floor().clamp(4.0, 65_536.0);
            sy = (sy * scale).floor().clamp(4.0, 65_536.0);
        }
        (sx as usize, sy as usize)
    };
    if use_fold {
        // Bound single full-cell raster `(ox_cnt * tw) × (oy_cnt * th)` within `<= 4_194_304` px (~64 MB max)
        // proportionally across both axes so `198 × 1` anisotropic overlapping cells preserve full `tw`!
        let max_tw = (65_536 / ox_cnt.max(1)).max(1);
        let max_th = (65_536 / oy_cnt.max(1)).max(1);
        tw = tw.min(max_tw);
        th = th.min(max_th);
        let full_area = (ox_cnt.saturating_mul(tw)) as u64 * (oy_cnt.saturating_mul(th)) as u64;
        if full_area > 4_194_304 {
            let scale = (4_194_304.0 / full_area as f64).sqrt();
            tw = ((tw as f64 * scale).floor() as usize).clamp(1, max_tw);
            th = ((th as f64 * scale).floor() as usize).clamp(1, max_th);
            while (ox_cnt.saturating_mul(tw)) as u64 * (oy_cnt.saturating_mul(th)) as u64 > 4_194_304
                && (tw > 1 || th > 1)
            {
                if ox_cnt * tw >= oy_cnt * th && tw > 1 {
                    tw -= 1;
                } else if th > 1 {
                    th -= 1;
                } else {
                    tw = tw.saturating_sub(1).max(1);
                }
            }
        }
    }
    let raw_tw = tw;
    let raw_th = th;
    let eff_tw = if is_micro_x { 1usize } else { raw_tw };
    let eff_th = if is_micro_y { 1usize } else { raw_th };
    if tw.saturating_mul(th) > 4_194_304 {
        return Ok(false);
    }

    let base_rgb = if is_stroke {
        interp.state.stroke_rgb()
    } else {
        interp.state.fill_rgb()
    };
    let tint_q = if paint_type == 2 {
        [
            (base_rgb[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (base_rgb[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (base_rgb[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ]
    } else {
        [0, 0, 0]
    };
    let def_cs_h = crate::render::content::resources_default_cs_hash(interp.doc, pat_res);
    let tile_cache_key = if pat_obj_num != 0 && eff_tw.saturating_mul(eff_th) <= 1_048_576 {
        Some((pat_obj_num, eff_tw, eff_th, paint_type, tint_q, def_cs_h))
    } else {
        None
    };

    // Single-instance (`1 × 1`) uncached giant pattern cell (e.g. Canva full-page vignette/shadow
    // patterns clipped to a smaller card): fall through to the direct `[mask.x0..mask.x1, mask.y0..mask.y1]`
    // renderer to avoid rasterizing + quantizing + resampling unclipped `tw × th` pixels!
    if !overlapping
        && !is_micro
        && !is_micro_x
        && !is_micro_y
        && !is_subpixel_cell
        && tw.saturating_mul(th) >= 65_536
        && !tile_cache_key.map_or(false, |k| interp.cache.pattern_tiles.contains_key(&k))
    {
        let corners = [
            inv_pat.transform(mask.x0 as f64, mask.y0 as f64),
            inv_pat.transform(mask.x1 as f64, mask.y0 as f64),
            inv_pat.transform(mask.x1 as f64, mask.y1 as f64),
            inv_pat.transform(mask.x0 as f64, mask.y1 as f64),
        ];
        let pmin_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let pmax_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let pmin_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let pmax_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let act_ix0 = ((pmin_x + 1e-2 - bb[2]) / xstep).floor() as i64 + 1;
        let act_ix1 = ((pmax_x - 1e-2 - bb[0]) / xstep).ceil() as i64 - 1;
        let act_iy0 = ((pmin_y + 1e-2 - bb[3]) / ystep).floor() as i64 + 1;
        let act_iy1 = ((pmax_y - 1e-2 - bb[1]) / ystep).ceil() as i64 - 1;
        let mask_area = (mask.x1 - mask.x0).saturating_mul(mask.y1 - mask.y0);
        if act_ix1 - act_ix0 <= 0
            && act_iy1 - act_iy0 <= 0
            && (tw.saturating_mul(th) >= 131_072 || mask_area.saturating_mul(2) < tw.saturating_mul(th))
        {
            return Ok(false);
        }
    }

    let tile_arc: std::sync::Arc<crate::render::CachedPatternTile> = if let Some(hit) = tile_cache_key
        .and_then(|k| interp.cache.pattern_tiles.get(&k).cloned())
    {
        hit
    } else {
        let body = interp.doc.decode_stream(st, 16 * 1024 * 1024)?;
        let local_ctm = Matrix([
            tw as f64 / bb_w,
            0.0,
            0.0,
            -(th as f64) / bb_h,
            -bb[0] * (tw as f64 / bb_w),
            cell_top_y * (th as f64 / bb_h),
        ]);
        let tile_surf = Surface {
            width: tw,
            height: th,
            pixels: crate::render::blend::take_filled_f32x4_buffer(
                tw * th,
                [0.0, 0.0, 0.0, 0.0],
            ),
            rgb8: None,
            initial_backdrop: None,
            group_shape: None,
            group_alpha: None,
            isolated: true,
            knockout: false,
            pending_bg: None,
            premul: false,
            dirty_y0: 0,
            dirty_y1: th,
        };

        let saved_surf = std::mem::replace(&mut interp.surface, tile_surf);
        let saved_state = interp.state.clone();
        let saved_path = std::mem::take(&mut interp.path);
        let saved_clip = interp.pending_clip.take();
        let saved_base = interp.base_ctm;

        interp.form_depth += 1;
        if pat_obj_num != 0 {
            interp.active_patterns.push(pat_obj_num);
        }
        if use_fold {
            // Render the full `BBox` cell ONCE at `(ox_cnt * tw) × (oy_cnt * th)` and fold modulo
            // `(tw, th)` (`(XStep, YStep)`) in exact painter's order (`O(cw * ch)` total work!).
            let cw = ox_cnt * tw;
            let ch = oy_cnt * th;
            let cell_top = bb[1] + (oy_cnt as f64) * ystep;
            let sx_cell = tw as f64 / xstep;
            let sy_cell = th as f64 / ystep;
            let full_cell_ctm = Matrix([
                sx_cell,
                0.0,
                0.0,
                -sy_cell,
                -bb[0] * sx_cell,
                cell_top * sy_cell,
            ]);
            let full_surf = Surface {
                width: cw,
                height: ch,
                pixels: crate::render::blend::take_filled_f32x4_buffer(
                    cw * ch,
                    [0.0, 0.0, 0.0, 0.0],
                ),
                rgb8: None,
                initial_backdrop: None,
                group_shape: None,
                group_alpha: None,
                isolated: true,
                knockout: false,
                pending_bg: None,
                premul: false,
                dirty_y0: 0,
                dirty_y1: ch,
            };
            let super_surf = std::mem::replace(&mut interp.surface, full_surf);
            let (cx0, cy0) = full_cell_ctm.transform(bb[0], bb[1]);
            let (cx1, cy1) = full_cell_ctm.transform(bb[2], bb[3]);
            let clip_r = [cx0.min(cx1), cy0.min(cy1), cx0.max(cx1), cy0.max(cy1)];
            let mut st_tile = GraphicsState::new(full_cell_ctm);
            st_tile.clip = Some(std::sync::Arc::new(
                crate::render::state::ClipMask::from_rect(cw, ch, clip_r),
            ));
            if paint_type == 2 {
                st_tile.fill_cs = ColorSpace::DeviceRGB;
                st_tile.stroke_cs = ColorSpace::DeviceRGB;
                st_tile.fill_color =
                    vec![base_rgb[0] as f64, base_rgb[1] as f64, base_rgb[2] as f64];
                st_tile.stroke_color = st_tile.fill_color.clone();
            }
            interp.state = st_tile;
            interp.base_ctm = full_cell_ctm;
            interp.path.clear();
            let _ = interp.execute_stream(&body, pat_res);
            let rendered_cell = std::mem::replace(&mut interp.surface, super_surf);

            // Fold `(ox_cnt × oy_cnt)` blocks into `interp.surface` (`tw × th`) in exact painter's order:
            // `dy` from `-(oy_cnt - 1)` to `0` (`iy` from `oy_cnt - 1` down to `0`),
            // `dx` from `-(ox_cnt - 1)` to `0` (`ix` from `ox_cnt - 1` down to `0`).
            for iy in (0..oy_cnt).rev() {
                let by0 = (oy_cnt - 1 - iy) * th;
                for ix in (0..ox_cnt).rev() {
                    let bx0 = ix * tw;
                    for ty_s in 0..th {
                        let c_row = (by0 + ty_s) * cw + bx0;
                        let s_row = ty_s * tw;
                        for tx_s in 0..tw {
                            let sp = rendered_cell.pixels[c_row + tx_s];
                            let a_s = sp[3];
                            if a_s <= 1e-6 {
                                continue;
                            }
                            crate::render::blend::blend_f32_pixel(
                                &mut interp.surface.pixels[s_row + tx_s],
                                [sp[0], sp[1], sp[2]],
                                a_s,
                                false,
                            );
                        }
                    }
                }
            }
        } else if overlapping {
            let ox_f = (raw_bb_w / xstep).ceil().max(1.0);
            let oy_f = (raw_bb_h / ystep).ceil().max(1.0);
            let ox = ox_f.min(4096.0) as i64;
            let oy = (oy_f.min(4096.0) as i64).min((4096 / ox.max(1)).max(1));
            for dy in (-(oy - 1))..=0 {
                for dx in (-(ox - 1))..=0 {
                    let shift_ctm = local_ctm.concat(Matrix([
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                        dx as f64 * xstep,
                        dy as f64 * ystep,
                    ]));
                    // `A3-CRIT-08` / ISO 32000-1 §8.7.3.1: clip each overlapping tile to its `/BBox`!
                    let (cx0, cy0) = shift_ctm.transform(bb[0], bb[1]);
                    let (cx1, cy1) = shift_ctm.transform(bb[2], bb[3]);
                    let clip_r = [
                        cx0.min(cx1),
                        cy0.min(cy1),
                        cx0.max(cx1),
                        cy0.max(cy1),
                    ];
                    let mut st_tile = GraphicsState::new(shift_ctm);
                    st_tile.clip = Some(std::sync::Arc::new(
                        crate::render::state::ClipMask::from_rect(tw, th, clip_r),
                    ));
                    if paint_type == 2 {
                        st_tile.fill_cs = ColorSpace::DeviceRGB;
                        st_tile.stroke_cs = ColorSpace::DeviceRGB;
                        st_tile.fill_color =
                            vec![base_rgb[0] as f64, base_rgb[1] as f64, base_rgb[2] as f64];
                        st_tile.stroke_color = st_tile.fill_color.clone();
                    }
                    interp.state = st_tile;
                    interp.base_ctm = shift_ctm;
                    interp.path.clear();
                    let _ = interp.execute_stream(&body, pat_res);
                }
            }
        } else {
            let mut st_tile = GraphicsState::new(local_ctm);
            if paint_type == 2 {
                st_tile.fill_cs = ColorSpace::DeviceRGB;
                st_tile.stroke_cs = ColorSpace::DeviceRGB;
                st_tile.fill_color =
                    vec![base_rgb[0] as f64, base_rgb[1] as f64, base_rgb[2] as f64];
                st_tile.stroke_color = st_tile.fill_color.clone();
            }
            interp.state = st_tile;
            interp.base_ctm = local_ctm;
            let _ = interp.execute_stream(&body, pat_res);
        }
        if pat_obj_num != 0 {
            interp.active_patterns.pop();
        }
        interp.form_depth -= 1;

        let mut tile_done = std::mem::replace(&mut interp.surface, saved_surf);
        interp.state = saved_state;
        interp.path = saved_path;
        interp.pending_clip = saved_clip;
        interp.base_ctm = saved_base;

        let raw_px = std::mem::take(&mut tile_done.pixels);
        let px = if is_micro_x {
            let fill_frac_x = (bb_w / xstep).clamp(0.0, 1.0);
            let inv_w = 1.0 / (raw_tw as f64);
            let mut col_px = Vec::with_capacity(raw_th);
            for y in 0..raw_th {
                let row = &raw_px[y * raw_tw..(y + 1) * raw_tw];
                let (mut sr, mut sg, mut sb, mut sa) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for p in row {
                    let a = p[3] as f64;
                    sr += p[0] as f64 * a;
                    sg += p[1] as f64 * a;
                    sb += p[2] as f64 * a;
                    sa += a;
                }
                let avg_a = ((sa * inv_w) * fill_frac_x).clamp(0.0, 1.0) as f32;
                if avg_a > 1e-6 && sa > 1e-9 {
                    col_px.push([
                        (sr / sa).clamp(0.0, 1.0) as f32,
                        (sg / sa).clamp(0.0, 1.0) as f32,
                        (sb / sa).clamp(0.0, 1.0) as f32,
                        avg_a,
                    ]);
                } else {
                    col_px.push([0.0, 0.0, 0.0, 0.0]);
                }
            }
            crate::render::blend::recycle_f32x4_buffer(raw_px);
            col_px
        } else if is_micro_y {
            let fill_frac_y = (bb_h / ystep).clamp(0.0, 1.0);
            let inv_h = 1.0 / (raw_th as f64);
            let mut row_px = Vec::with_capacity(raw_tw);
            for x in 0..raw_tw {
                let (mut sr, mut sg, mut sb, mut sa) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for y in 0..raw_th {
                    let p = raw_px[y * raw_tw + x];
                    let a = p[3] as f64;
                    sr += p[0] as f64 * a;
                    sg += p[1] as f64 * a;
                    sb += p[2] as f64 * a;
                    sa += a;
                }
                let avg_a = ((sa * inv_h) * fill_frac_y).clamp(0.0, 1.0) as f32;
                if avg_a > 1e-6 && sa > 1e-9 {
                    row_px.push([
                        (sr / sa).clamp(0.0, 1.0) as f32,
                        (sg / sa).clamp(0.0, 1.0) as f32,
                        (sb / sa).clamp(0.0, 1.0) as f32,
                        avg_a,
                    ]);
                } else {
                    row_px.push([0.0, 0.0, 0.0, 0.0]);
                }
            }
            crate::render::blend::recycle_f32x4_buffer(raw_px);
            row_px
        } else {
            raw_px
        };
        let uniform = if !px.is_empty() {
            let p0 = px[0];
            if px.iter().all(|p| {
                (p[0] - p0[0]).abs() <= 1e-5
                    && (p[1] - p0[1]).abs() <= 1e-5
                    && (p[2] - p0[2]).abs() <= 1e-5
                    && (p[3] - p0[3]).abs() <= 1e-5
            }) {
                Some(p0)
            } else {
                None
            }
        } else {
            None
        };
        let pm_u8: Vec<[u8; 4]> = if uniform.is_none() && !px.is_empty() {
            px.iter()
                .map(|p| {
                    let a = p[3].clamp(0.0, 1.0);
                    [
                        ((p[0].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u8,
                        ((p[1].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u8,
                        ((p[2].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u8,
                        (a * 255.0 + 0.5) as u8,
                    ]
                })
                .collect()
        } else {
            Vec::new()
        };
        let bytes_est = px.len().saturating_mul(16) + pm_u8.len().saturating_mul(4) + 64;
        let arc = std::sync::Arc::new(crate::render::CachedPatternTile { px, pm_u8, uniform });
        if let Some(k) = tile_cache_key {
            if interp.cache.pattern_tiles.len() < 2048 {
                interp.cache.charge_bytes(bytes_est);
                interp.cache.pattern_tiles.insert(k, std::sync::Arc::clone(&arc));
            }
        }
        arc
    };
    if is_micro_x {
        tw = 1;
        bb_w = xstep.max(1e-9);
    } else if is_micro_y {
        th = 1;
        bb_h = ystep.max(1e-9);
    }
    let tile_pixels_arc = &tile_arc.px;

    let mode = interp.state.blend_mode;
    let clip = interp.state.clip.clone();
    let smask = interp.state.soft_mask.clone();
    let w_surf = interp.surface.width;
    let mw = mask.x1 - mask.x0;
    let mh = mask.y1 - mask.y0;
    if mw == 0 || mh == 0 {
        return Ok(true);
    }

    if is_micro {
        // Subpixel micro-tiling: exact area-weighted average RGBA over the step cell (`7868020`!)
        let mut sr = 0.0f64;
        let mut sg = 0.0f64;
        let mut sb = 0.0f64;
        let mut sa = 0.0f64;
        for p in tile_pixels_arc.iter() {
            let a = p[3] as f64;
            sr += p[0] as f64 * a;
            sg += p[1] as f64 * a;
            sb += p[2] as f64 * a;
            sa += a;
        }
        let n_px = (tw * th) as f64;
        let fill_frac = ((bb_w / xstep) * (bb_h / ystep)).clamp(0.0, 1.0);
        let avg_a = ((sa / n_px) * fill_frac).clamp(0.0, 1.0) as f32;
        if avg_a > 1e-6 && sa > 1e-9 {
            let avg_rgb = [
                (sr / sa).clamp(0.0, 1.0) as f32,
                (sg / sa).clamp(0.0, 1.0) as f32,
                (sb / sa).clamp(0.0, 1.0) as f32,
            ];
            crate::render::raster::fill_surface_solid(
                &mut interp.surface,
                mask,
                avg_rgb,
                (opacity * avg_a).clamp(0.0, 1.0),
                mode,
                clip.as_deref(),
                smask.as_deref(),
            );
        }
        return Ok(true);
    }

    if is_subpixel_cell {
        // `A3-ALTO-16`: exact 8×8 subpixel-integrated tiling for sparse subpixel cells (`BBox < 1.5 px`).
        // Fast O(1) reject skips pixels whose pattern-space footprint cannot intersect `[0..bb_w, 0..bb_h]`.
        interp.surface.ensure_bg();
        let tile_px: &[[f32; 4]] = &tile_pixels_arc;
        let inv_bb_w = tw as f64 / bb_w;
        let inv_bb_h = th as f64 / bb_h;
        let inv_xstep = 1.0 / xstep;
        let inv_ystep = 1.0 / ystep;
        #[inline(always)]
        fn fmod_sub(d: f64, step: f64, inv_step: f64) -> f64 {
            let mut r = d - (d * inv_step).floor() * step;
            if r < 0.0 {
                r += step;
            } else if r >= step {
                r -= step;
            }
            r
        }
        let max_du = (inv_pat.0[0].abs() + inv_pat.0[2].abs()) * 0.55;
        let max_dv = (inv_pat.0[1].abs() + inv_pat.0[3].abs()) * 0.55;
        let nx_sub: usize = if tx_px < 1.5 { 8 } else { 1 };
        let ny_sub: usize = if ty_px < 1.5 { 8 } else { 1 };
        let inv_nx = 1.0 / (nx_sub as f64);
        let inv_ny = 1.0 / (ny_sub as f64);
        let inv_taps = 1.0 / ((nx_sub * ny_sub) as f32);

        for py in mask.y0..mask.y1 {
            let mrow = (py - mask.y0) * mw;
            let srow = py * w_surf;
            for px in mask.x0..mask.x1 {
                let mut cov = mask.cov[mrow + (px - mask.x0)];
                if cov <= 1e-6 {
                    continue;
                }
                if let Some(ref cl) = clip {
                    cov *= cl.alpha_at(px, py);
                    if cov <= 1e-6 {
                        continue;
                    }
                }
                // Quick center reject: if pixel footprint cannot touch `[0..bb_w, 0..bb_h]`, skip!
                let (cu, cv) = inv_pat.transform(px as f64 + 0.5, py as f64 + 0.5);
                let ru = fmod_sub(cu - bb[0], xstep, inv_xstep);
                let rv = fmod_sub(cv - bb[1], ystep, inv_ystep);
                if ru > bb_w + max_du && ru < xstep - max_du {
                    continue;
                }
                if rv > bb_h + max_dv && rv < ystep - max_dv {
                    continue;
                }
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut sa = 0.0f32;
                for sy in 0..ny_sub {
                    let fy = py as f64 + (sy as f64 + 0.5) * inv_ny;
                    for sx in 0..nx_sub {
                        let fx = px as f64 + (sx as f64 + 0.5) * inv_nx;
                        let (pu, pv) = inv_pat.transform(fx, fy);
                        let mu = fmod_sub(pu - bb[0], xstep, inv_xstep);
                        if mu >= bb_w {
                            continue;
                        }
                        let mv = fmod_sub(pv - bb[1], ystep, inv_ystep);
                        if mv >= bb_h {
                            continue;
                        }
                        let tx_i = ((mu * inv_bb_w).floor() as usize).min(tw - 1);
                        let ty_i = (((bb_h - mv) * inv_bb_h).floor() as usize).min(th - 1);
                        let p = tile_px[ty_i * tw + tx_i];
                        let a = p[3];
                        if a > 1e-6 {
                            sr += p[0] * a;
                            sg += p[1] * a;
                            sb += p[2] * a;
                            sa += a;
                        }
                    }
                }
                let avg_a = (sa * inv_taps).clamp(0.0, 1.0);
                if avg_a > 1e-6 && sa > 1e-9 {
                    let rgb = [
                        (sr / sa).clamp(0.0, 1.0),
                        (sg / sa).clamp(0.0, 1.0),
                        (sb / sa).clamp(0.0, 1.0),
                    ];
                    interp.surface.composite_pixel(
                        srow + px,
                        rgb,
                        cov * avg_a,
                        opacity,
                        mode,
                        smask.as_deref(),
                    );
                }
            }
        }
        return Ok(true);
    }

    // Uniform solid-tile fast shortcut (precomputed ONCE per cached tile!):
    if bb_w >= xstep - 1e-6 && bb_h >= ystep - 1e-6 {
        if let Some(p0) = tile_arc.uniform {
            let a = (opacity * p0[3]).clamp(0.0, 1.0);
            if a > 1e-6 {
                crate::render::raster::fill_surface_solid(
                    &mut interp.surface,
                    mask,
                    [p0[0], p0[1], p0[2]],
                    a,
                    mode,
                    clip.as_deref(),
                    smask.as_deref(),
                );
            }
            return Ok(true);
        }
    }

    // Tile-blit across `mask` (parallelized across CPU cores for large regions like `4106394` & `7384872`!)
    interp.surface.ensure_bg();
    let tile_px: &[[f32; 4]] = &tile_arc.px;
    let inv_bb_w = tw as f64 / bb_w;
    let inv_bb_h = th as f64 / bb_h;
    let inv_xstep = 1.0 / xstep;
    let inv_ystep = 1.0 / ystep;
    let use_bilinear = tx_px >= 2.0 && ty_px >= 2.0;

    // Fast Euclidean modulo without libm `fmod` (`rem_euclid`): 1 ARM64 FRINTM instruction!
    #[inline(always)]
    fn fast_mod(d: f64, step: f64, inv_step: f64) -> f64 {
        let mut r = d - (d * inv_step).floor() * step;
        if r < 0.0 {
            r += step;
        } else if r >= step {
            r -= step;
        }
        r
    }

    let is_axis_aligned = inv_pat.0[1].abs() < 1e-9 && inv_pat.0[2].abs() < 1e-9;
    let can_parallel = mw * mh >= 32_768
        && mh >= 16
        && interp.surface.isolated
        && !interp.surface.knockout
        && interp.surface.group_shape.is_none()
        && crate::pool::available_threads() >= 2;

    // Premultiplied `[r*a, g*a, b*a, a]` 8-bit integer fast-path for ALL axis-aligned tiles
    // (reuses `tile_arc.pm_u8` precomputed ONCE on cache miss — zero per-paint allocation!).
    let tile_u8_fast = can_parallel
        && is_axis_aligned
        && interp.surface.rgb8.is_some()
        && mode == BlendMode::Normal
        && smask.is_none()
        && opacity >= 0.9999
        && !tile_arc.pm_u8.is_empty();
    let tile_pm_u8_ref: &[[u8; 4]] = &tile_arc.pm_u8;

    // Precompute premultiplied f32 tile pixels ONLY when needed by non-u8 bilinear path!
    let tile_premul: Vec<[f32; 4]> = if use_bilinear && !tile_u8_fast {
        tile_px
            .iter()
            .map(|p| {
                let a = p[3];
                [p[0] * a, p[1] * a, p[2] * a, a]
            })
            .collect()
    } else {
        Vec::new()
    };
    let tile_pm_ref = &tile_premul;

    // Precompute 1D horizontal tile coordinates ONCE for axis-aligned patterns (eliminates
    // per-pixel `inv_pat.transform` + `floor()` across 12M pixels at `@4000`!).
    let x_lut: Vec<(i32, u16, f32)> = if is_axis_aligned {
        let mut v = Vec::with_capacity(mw);
        let py_mid = mask.y0 as f64 + 0.5;
        for dx in 0..mw {
            let (u, _) = inv_pat.transform((mask.x0 + dx) as f64 + 0.5, py_mid);
            let u_rel = fast_mod(u - bb[0], xstep, inv_xstep);
            if u_rel >= bb_w {
                v.push((-1, 0, 0.0));
            } else {
                let fx = u_rel * inv_bb_w;
                if !use_bilinear {
                    let ix = (fx.floor() as usize).min(tw - 1);
                    v.push((ix as i32, ix as u16, 0.0));
                } else {
                    let su = fx - 0.5;
                    let ix0 = (su.floor() as isize).clamp(0, tw as isize - 1) as usize;
                    let ix1 = (ix0 + 1).min(tw - 1);
                    let tx = (su - ix0 as f64).clamp(0.0, 1.0) as f32;
                    v.push((ix0 as i32, ix1 as u16, tx));
                }
            }
        }
        v
    } else {
        Vec::new()
    };
    let x_lut_ref = &x_lut;
    let x_lut_q: Vec<(i32, u16, u16)> = if tile_u8_fast {
        x_lut
            .iter()
            .map(|&(ix0, ix1, tx)| (ix0, ix1, (tx * 256.0 + 0.5) as u16))
            .collect()
    } else {
        Vec::new()
    };
    let x_lut_q_ref = &x_lut_q;

    let sample_tile_uv = |u: f64, v: f64| -> Option<([f32; 3], f32)> {
        let u_rel = fast_mod(u - bb[0], xstep, inv_xstep);
        let v_rel = fast_mod(v - bb[1], ystep, inv_ystep);
        if u_rel >= bb_w || v_rel >= bb_h {
            return None;
        }
        let fx = u_rel * inv_bb_w;
        let fy = (bb_h - v_rel) * inv_bb_h;
        if !use_bilinear {
            let ix = (fx.floor() as usize).min(tw - 1);
            let iy = (fy.floor() as usize).min(th - 1);
            let p = tile_px[iy * tw + ix];
            if p[3] <= 1e-6 {
                return None;
            }
            return Some(([p[0], p[1], p[2]], p[3]));
        }
        let su = fx - 0.5;
        let sv = fy - 0.5;
        let ix0 = (su.floor() as isize).clamp(0, tw as isize - 1) as usize;
        let iy0 = (sv.floor() as isize).clamp(0, th as isize - 1) as usize;
        let ix1 = (ix0 + 1).min(tw - 1);
        let iy1 = (iy0 + 1).min(th - 1);
        let tx = (su - ix0 as f64).clamp(0.0, 1.0) as f32;
        let ty = (sv - iy0 as f64).clamp(0.0, 1.0) as f32;
        let p00 = tile_pm_ref[iy0 * tw + ix0];
        let p10 = tile_pm_ref[iy0 * tw + ix1];
        let p01 = tile_pm_ref[iy1 * tw + ix0];
        let p11 = tile_pm_ref[iy1 * tw + ix1];
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let a = w00 * p00[3] + w10 * p10[3] + w01 * p01[3] + w11 * p11[3];
        if a <= 1e-6 {
            return None;
        }
        let r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
        let g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
        let b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
        let inv_a = 1.0 / a;
        Some((
            [(r * inv_a).clamp(0.0, 1.0), (g * inv_a).clamp(0.0, 1.0), (b * inv_a).clamp(0.0, 1.0)],
            a.clamp(0.0, 1.0),
        ))
    };

    let sample_tile = |px: usize, py: usize| -> Option<([f32; 3], f32)> {
        let (u, v) = inv_pat.transform(px as f64 + 0.5, py as f64 + 0.5);
        sample_tile_uv(u, v)
    };

    if can_parallel {
        if mode != BlendMode::Normal || smask.is_some() || opacity < 0.999 {
            interp.surface.promote_to_f32();
        }
        let n_threads = crate::pool::available_threads().min(mh);
        let rows_per = (mh + n_threads - 1) / n_threads;
        let n_bands = (mh + rows_per - 1) / rows_per;
        let clip_opt = clip.as_deref();
        let sm_opt = smask.as_deref();
        let is_rgb8 = interp.surface.rgb8.is_some();
        let premul = interp.surface.premul;
        let surf_ptr: usize = if let Some(ref mut rgb8) = interp.surface.rgb8 {
            rgb8.as_mut_ptr() as usize
        } else {
            interp.surface.mark_dirty_rows(mask.y0, mask.y1);
            interp.surface.pixels.as_mut_ptr() as usize
        };
        crate::pool::parallel_for(n_bands, |tid| {
            let ry0 = mask.y0 + tid * rows_per;
            let ry1 = (ry0 + rows_per).min(mask.y1);
            let x0_mid = mask.x0 as f64 + 0.5;

            // Ultra-fast pure integer 8-bit premultiplied SrcOver axis-aligned tile path
            // (handles BOTH opaque AND semi-transparent tiles with ZERO f32 and ZERO `1/a`!)
            if tile_u8_fast && is_rgb8 {
                let tile_opaque = tile_pm_u8_ref.iter().all(|c| c[3] == 255);
                for py in ry0..ry1 {
                    let (_, v) = inv_pat.transform(x0_mid, py as f64 + 0.5);
                    let v_rel = fast_mod(v - bb[1], ystep, inv_ystep);
                    if v_rel >= bb_h {
                        continue;
                    }
                    let fy = (bb_h - v_rel) * inv_bb_h;
                    let (iy0, iy1, ty_q) = if !use_bilinear {
                        let iy = (fy.floor() as usize).min(th - 1);
                        (iy, iy, 0u32)
                    } else {
                        let sv = fy - 0.5;
                        let iy0 = (sv.floor() as isize).clamp(0, th as isize - 1) as usize;
                        let iy1 = (iy0 + 1).min(th - 1);
                        let ty_q = ((sv - iy0 as f64).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                        (iy0, iy1, ty_q)
                    };
                    let it_y = 256u32 - ty_q;
                    let r0_sl = &tile_pm_u8_ref[iy0 * tw..(iy0 + 1) * tw];
                    let r1_sl = &tile_pm_u8_ref[iy1 * tw..(iy1 + 1) * tw];
                    let mrow = &mask.cov[(py - mask.y0) * mw..(py - mask.y0 + 1) * mw];
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (surf_ptr as *mut u8).add((py * w_surf + mask.x0) * 3),
                            mw * 3,
                        )
                    };
                    if tile_opaque && clip_opt.is_none() {
                        for dx in 0..mw {
                            let mc = mrow[dx];
                            if mc <= 0.0 {
                                continue;
                            }
                            let (ix0_i, ix1_u, tx_q) = x_lut_q_ref[dx];
                            if ix0_i < 0 {
                                continue;
                            }
                            let (r8, g8, b8) = if !use_bilinear || (tx_q == 0 && ty_q == 0) {
                                let c = r0_sl[ix0_i as usize];
                                (c[0], c[1], c[2])
                            } else {
                                let c00 = r0_sl[ix0_i as usize];
                                let c10 = r0_sl[ix1_u as usize];
                                let c01 = r1_sl[ix0_i as usize];
                                let c11 = r1_sl[ix1_u as usize];
                                let tx = tx_q as u32;
                                let itx = 256u32 - tx;
                                let w00 = itx * it_y;
                                let w10 = tx * it_y;
                                let w01 = itx * ty_q;
                                let w11 = tx * ty_q;
                                (
                                    ((w00 * c00[0] as u32 + w10 * c10[0] as u32 + w01 * c01[0] as u32 + w11 * c11[0] as u32 + 32768) >> 16) as u8,
                                    ((w00 * c00[1] as u32 + w10 * c10[1] as u32 + w01 * c01[1] as u32 + w11 * c11[1] as u32 + 32768) >> 16) as u8,
                                    ((w00 * c00[2] as u32 + w10 * c10[2] as u32 + w01 * c01[2] as u32 + w11 * c11[2] as u32 + 32768) >> 16) as u8,
                                )
                            };
                            let o = dx * 3;
                            if mc >= 0.9999 {
                                dst_row[o] = r8;
                                dst_row[o + 1] = g8;
                                dst_row[o + 2] = b8;
                            } else {
                                let mc_u = (mc * 255.0 + 0.5) as u32;
                                let inv = 255u32 - mc_u;
                                dst_row[o] = ((r8 as u32 * mc_u + dst_row[o] as u32 * inv + 127) / 255) as u8;
                                dst_row[o + 1] = ((g8 as u32 * mc_u + dst_row[o + 1] as u32 * inv + 127) / 255) as u8;
                                dst_row[o + 2] = ((b8 as u32 * mc_u + dst_row[o + 2] as u32 * inv + 127) / 255) as u8;
                            }
                        }
                        continue;
                    }
                    for dx in 0..mw {
                        let mut mc = mrow[dx];
                        if mc <= 0.0 {
                            continue;
                        }
                        let (ix0_i, ix1_u, tx_q) = x_lut_q_ref[dx];
                        if ix0_i < 0 {
                            continue;
                        }
                        let (rp, gp, bp, ap) = if !use_bilinear {
                            let c = r0_sl[ix0_i as usize];
                            if c[3] == 0 {
                                continue;
                            }
                            (c[0] as u32, c[1] as u32, c[2] as u32, c[3] as u32)
                        } else {
                            let c00 = r0_sl[ix0_i as usize];
                            let c10 = r0_sl[ix1_u as usize];
                            let c01 = r1_sl[ix0_i as usize];
                            let c11 = r1_sl[ix1_u as usize];
                            if (c00[3] | c10[3] | c01[3] | c11[3]) == 0 {
                                continue;
                            }
                            let tx = tx_q as u32;
                            let itx = 256u32 - tx;
                            let w00 = itx * it_y;
                            let w10 = tx * it_y;
                            let w01 = itx * ty_q;
                            let w11 = tx * ty_q;
                            let ap = (w00 * c00[3] as u32 + w10 * c10[3] as u32 + w01 * c01[3] as u32 + w11 * c11[3] as u32 + 32768) >> 16;
                            if ap == 0 {
                                continue;
                            }
                            let rp = (w00 * c00[0] as u32 + w10 * c10[0] as u32 + w01 * c01[0] as u32 + w11 * c11[0] as u32 + 32768) >> 16;
                            let gp = (w00 * c00[1] as u32 + w10 * c10[1] as u32 + w01 * c01[1] as u32 + w11 * c11[1] as u32 + 32768) >> 16;
                            let bp = (w00 * c00[2] as u32 + w10 * c10[2] as u32 + w01 * c01[2] as u32 + w11 * c11[2] as u32 + 32768) >> 16;
                            (rp, gp, bp, ap)
                        };
                        if let Some(cl) = clip_opt {
                            mc *= cl.alpha_at(mask.x0 + dx, py);
                            if mc <= 0.0 {
                                continue;
                            }
                        }
                        let o = dx * 3;
                        if mc >= 0.9999 {
                            if ap >= 255 {
                                dst_row[o] = rp as u8;
                                dst_row[o + 1] = gp as u8;
                                dst_row[o + 2] = bp as u8;
                            } else {
                                let inv = 255u32 - ap;
                                dst_row[o] = (rp + ((dst_row[o] as u32 * inv + 127) / 255)).min(255) as u8;
                                dst_row[o + 1] = (gp + ((dst_row[o + 1] as u32 * inv + 127) / 255)).min(255) as u8;
                                dst_row[o + 2] = (bp + ((dst_row[o + 2] as u32 * inv + 127) / 255)).min(255) as u8;
                            }
                        } else {
                            let mc_u = (mc * 255.0 + 0.5) as u32;
                            let eff_a = (ap * mc_u + 127) / 255;
                            let inv = 255u32 - eff_a;
                            dst_row[o] = (((rp * mc_u + dst_row[o] as u32 * inv + 127) / 255).min(255)) as u8;
                            dst_row[o + 1] = (((gp * mc_u + dst_row[o + 1] as u32 * inv + 127) / 255).min(255)) as u8;
                            dst_row[o + 2] = (((bp * mc_u + dst_row[o + 2] as u32 * inv + 127) / 255).min(255)) as u8;
                        }
                    }
                }
                return;
            }

            for py in ry0..ry1 {
                let srow = py * w_surf;
                let mrow = (py - mask.y0) * mw;
                if is_axis_aligned {
                    let (_, v) = inv_pat.transform(x0_mid, py as f64 + 0.5);
                    let v_rel = fast_mod(v - bb[1], ystep, inv_ystep);
                    if v_rel >= bb_h {
                        continue;
                    }
                    let fy = (bb_h - v_rel) * inv_bb_h;
                    let (iy0, iy1, ty) = if !use_bilinear {
                        let iy = (fy.floor() as usize).min(th - 1);
                        (iy, iy, 0.0f32)
                    } else {
                        let sv = fy - 0.5;
                        let iy0 = (sv.floor() as isize).clamp(0, th as isize - 1) as usize;
                        let iy1 = (iy0 + 1).min(th - 1);
                        let ty = (sv - iy0 as f64).clamp(0.0, 1.0) as f32;
                        (iy0, iy1, ty)
                    };
                    let r0_off = iy0 * tw;
                    let r1_off = iy1 * tw;
                    let one_m_ty = 1.0 - ty;
                    for dx in 0..mw {
                        let mc = mask.cov[mrow + dx];
                        if mc <= 0.0 {
                            continue;
                        }
                        let (ix0_i, ix1_u, tx) = x_lut_ref[dx];
                        if ix0_i < 0 {
                            continue;
                        }
                        let px = mask.x0 + dx;
                        let clip_a = match clip_opt {
                            Some(cl) => cl.alpha_at(px, py),
                            None => 1.0,
                        };
                        if clip_a <= 0.0 {
                            continue;
                        }
                        let (rgb, ta) = if !use_bilinear {
                            let p = tile_px[r0_off + ix0_i as usize];
                            if p[3] <= 1e-6 { continue; }
                            ([p[0], p[1], p[2]], p[3])
                        } else {
                            let ix0 = ix0_i as usize;
                            let ix1 = ix1_u as usize;
                            let p00 = tile_pm_ref[r0_off + ix0];
                            let p10 = tile_pm_ref[r0_off + ix1];
                            let p01 = tile_pm_ref[r1_off + ix0];
                            let p11 = tile_pm_ref[r1_off + ix1];
                            let w00 = (1.0 - tx) * one_m_ty;
                            let w10 = tx * one_m_ty;
                            let w01 = (1.0 - tx) * ty;
                            let w11 = tx * ty;
                            let a = w00 * p00[3] + w10 * p10[3] + w01 * p01[3] + w11 * p11[3];
                            if a <= 1e-6 { continue; }
                            let inv_a = 1.0 / a;
                            let r = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv_a;
                            let g = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv_a;
                            let b = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv_a;
                            ([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)], a.clamp(0.0, 1.0))
                        };
                        let sm_a = match sm_opt {
                            Some(sm) => sm.sample(px, py),
                            None => 1.0,
                        };
                        let a_s = (mc * clip_a * ta * opacity * sm_a).clamp(0.0, 1.0);
                        if a_s <= 1e-6 {
                            continue;
                        }
                        let idx = srow + px;
                        if is_rgb8 {
                            unsafe {
                                let p = (surf_ptr as *mut u8).add(idx * 3);
                                let sl = std::slice::from_raw_parts_mut(p, 3);
                                crate::render::blend::blend_rgb8_pixel(sl, rgb[0], rgb[1], rgb[2], a_s);
                            }
                        } else {
                            unsafe {
                                let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                                if mode == BlendMode::Normal {
                                    crate::render::blend::blend_f32_pixel(d, rgb, a_s, premul);
                                } else {
                                    let a_b = d[3];
                                    let a_r = a_b + a_s - a_b * a_s;
                                    if a_r > 1e-7 {
                                        let bl = crate::render::blend::blend_rgb(mode, [d[0], d[1], d[2]], rgb);
                                        let inv_ar = 1.0 / a_r;
                                        let k_b = (1.0 - a_s) * a_b;
                                        let k_s = (1.0 - a_b) * a_s;
                                        let k_both = a_b * a_s;
                                        d[0] = (k_b * d[0] + k_s * rgb[0] + k_both * bl[0]) * inv_ar;
                                        d[1] = (k_b * d[1] + k_s * rgb[1] + k_both * bl[1]) * inv_ar;
                                        d[2] = (k_b * d[2] + k_s * rgb[2] + k_both * bl[2]) * inv_ar;
                                        d[3] = a_r;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                for px in mask.x0..mask.x1 {
                    let mc = mask.cov[mrow + (px - mask.x0)];
                    if mc <= 0.0 {
                        continue;
                    }
                    let clip_a = match clip_opt {
                        Some(cl) => cl.alpha_at(px, py),
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let Some((rgb, ta)) = sample_tile(px, py) else {
                        continue;
                    };
                    let sm_a = match sm_opt {
                        Some(sm) => sm.sample(px, py),
                        None => 1.0,
                    };
                    let a_s = (mc * clip_a * ta * opacity * sm_a).clamp(0.0, 1.0);
                    if a_s <= 1e-6 {
                        continue;
                    }
                    let idx = srow + px;
                    if is_rgb8 {
                        unsafe {
                            let p = (surf_ptr as *mut u8).add(idx * 3);
                            let sl = std::slice::from_raw_parts_mut(p, 3);
                            crate::render::blend::blend_rgb8_pixel(sl, rgb[0], rgb[1], rgb[2], a_s);
                        }
                    } else {
                        unsafe {
                            let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                            if mode == BlendMode::Normal {
                                crate::render::blend::blend_f32_pixel(d, rgb, a_s, premul);
                            } else {
                                let a_b = d[3];
                                let a_r = a_b + a_s - a_b * a_s;
                                if a_r > 1e-7 {
                                    let bl = crate::render::blend::blend_rgb(mode, [d[0], d[1], d[2]], rgb);
                                    let inv_ar = 1.0 / a_r;
                                    let k_b = (1.0 - a_s) * a_b;
                                    let k_s = (1.0 - a_b) * a_s;
                                    let k_both = a_b * a_s;
                                    d[0] = (k_b * d[0] + k_s * rgb[0] + k_both * bl[0]) * inv_ar;
                                    d[1] = (k_b * d[1] + k_s * rgb[1] + k_both * bl[1]) * inv_ar;
                                    d[2] = (k_b * d[2] + k_s * rgb[2] + k_both * bl[2]) * inv_ar;
                                    d[3] = a_r;
                                }
                            }
                        }
                    }
                }
            }
        });
        return Ok(true);
    }

    for py in mask.y0..mask.y1 {
        let srow = py * w_surf;
        let mrow = (py - mask.y0) * mw;
        for px in mask.x0..mask.x1 {
            let mc = mask.cov[mrow + (px - mask.x0)];
            if mc <= 0.0 {
                continue;
            }
            let clip_a = match &clip {
                Some(cl) => cl.alpha_at(px, py),
                None => 1.0,
            };
            if clip_a <= 0.0 {
                continue;
            }
            let Some((rgb, ta)) = sample_tile(px, py) else {
                continue;
            };
            interp.surface.composite_pixel(
                srow + px,
                rgb,
                mc * clip_a * ta,
                opacity,
                mode,
                smask.as_deref(),
            );
        }
    }
    Ok(true)
}
