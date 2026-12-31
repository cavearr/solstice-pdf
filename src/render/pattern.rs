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
            // ISO 32000-1 §8.7.4.2: PatternType 2 may carry an `/ExtGState` dictionary (`A3-ALTO-16`).
            let mut mode = interp.state.blend_mode;
            let mut eff_opacity = opacity;
            let mut smask = interp.state.soft_mask.clone();
            if let Some(gs_raw) = pat_obj.dict_get(b"ExtGState") {
                if let Ok(gs_obj) = interp.doc.resolve(gs_raw) {
                    if let Some(ca) = gs_obj.dict_get(b"ca").and_then(|o| interp.doc.resolve_f64(o)) {
                        eff_opacity = (eff_opacity * (ca as f32).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    }
                    if let Some(bm_raw) = gs_obj.dict_get(b"BM") {
                        if let Ok(bm_obj) = interp.doc.resolve(bm_raw) {
                            mode = match &bm_obj {
                                PdfObj::Name(n) => BlendMode::from_name(n),
                                PdfObj::Array(a) => a
                                    .iter()
                                    .filter_map(|it| interp.doc.resolve(it).ok())
                                    .filter_map(|it| it.as_name().and_then(BlendMode::from_name_opt))
                                    .next()
                                    .unwrap_or(mode),
                                _ => mode,
                            };
                        }
                    }
                    if let Some(sm_raw) = gs_obj.dict_get(b"SMask") {
                        if let Ok(sm_obj) = interp.doc.resolve(sm_raw) {
                            if sm_obj.as_name() == Some(b"None") || sm_obj.is_null() {
                                smask = None;
                            }
                        }
                    }
                }
            }
            let clip = interp.state.clip.clone();
            paint_shading(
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
            )
        }
        1 => {
            if interp.form_depth >= 24 {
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
                .and_then(|o| o.as_dict().map(|d| !d.is_empty()))
                .unwrap_or(false);
            // `A3-CRIT-08`: check whether the pattern stream actually invokes a sub-pattern (`scn`/`SCN`/`sc`/`SC` + `/Pattern`),
            // avoiding false positives when a cell merely inherits parent `/Resources` containing `/Pattern`!
            let has_sub_patterns = if pat_res_has_patterns {
                if let Ok(body_peek) = interp.doc.decode_stream(st, 2 * 1024 * 1024) {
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
            let overlapping_cell = bb_w > xstep + 1e-4 || bb_h > ystep + 1e-4;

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

            // General Pyramid/Mipmap Tiling Pattern Engine strictly for recursive vector-only tiling patterns
            // (`babel` 42-level DAG; non-recursive leaf patterns use `render_single_tile_and_repeat` below so
            // anisotropic 1D-micro patterns like `XStep=0.02, YStep=200` preserve full long-axis detail!).
            if has_sub_patterns
                && !overlapping_cell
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
            // Allow tile-once-blit-parallel EVEN when `has_sub_patterns` is true if `render_pattern_pyramid`
            // above declined (e.g. a Tiling Pattern whose body paints a PatternType 2 Shading, `3949713`!).
            // Single-cell modulo folding handles up to 1,000,000 overlapping cells (`BBox 100x100, step 1`)
            // in O(cell_pixels), while astronomical BBoxes (`mosaico_lejisimos` 10^30) skip immediately.
            if bb_w > 1e-9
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
            if nx == 0 || ny == 0 || nx.saturating_mul(ny) > 50_000 {
                return Ok(());
            }

            let body = interp.doc.decode_stream(st, 16 * 1024 * 1024)?;
            let w = interp.surface.width;
            let h = interp.surface.height;
            let tmp_surf = Surface {
                width: w,
                height: h,
                pixels: vec![[0.0, 0.0, 0.0, 0.0]; w * h],
                rgb8: None,
                initial_backdrop: None,
                group_shape: None,
                group_alpha: None,
                isolated: true,
                knockout: false,
                pending_bg: None,
                premul: false,
                dirty_y0: 0,
                dirty_y1: h,
            };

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

            // ISO 32000 §8.7.3.1: each tiling pattern cell is clipped to its `/BBox`.
            let mut tile_bbox_path = Path::new();
            tile_bbox_path.rect(bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]);
            let mask_bb = [mask.x0, mask.y0, mask.x1, mask.y1];

            interp.form_depth += 1;
            if pat_obj_num != 0 {
                interp.active_patterns.push(pat_obj_num);
            }
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let tx = ix as f64 * xstep;
                    let ty = iy as f64 * ystep;
                    let tile_ctm = full_pat_ctm.concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
                    let bbox_subs = flatten_path(&tile_bbox_path, tile_ctm, 0.15);
                    let Some(mut tile_cov) = rasterize_subpaths(&bbox_subs, w, h, mask_bb, FillRule::NonZero) else {
                        continue;
                    };
                    let tbw = tile_cov.x1 - tile_cov.x0;
                    let tbh = tile_cov.y1 - tile_cov.y0;
                    let mut row_x0 = vec![w; tbh];
                    let mut row_x1 = vec![0usize; tbh];
                    for ly in 0..tbh {
                        let mrow = ly * tbw;
                        let mut r0 = w;
                        let mut r1 = 0usize;
                        for lx in 0..tbw {
                            if tile_cov.cov[mrow + lx] > 0.0 {
                                let px = tile_cov.x0 + lx;
                                if px < r0 { r0 = px; }
                                if px + 1 > r1 { r1 = px + 1; }
                            }
                        }
                        row_x0[ly] = r0;
                        row_x1[ly] = r1;
                    }
                    let tile_clip = std::sync::Arc::new(crate::render::state::ClipMask {
                        width: w,
                        height: h,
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

            let bw = mask.x1 - mask.x0;
            let clip_ref = interp.state.clip.clone();
            let smask_ref = interp.state.soft_mask.clone();
            let mode = interp.state.blend_mode;
            for py in mask.y0..mask.y1 {
                let srow = py * w;
                let mrow = (py - mask.y0) * bw;
                for px in mask.x0..mask.x1 {
                    let mut cov = mask.cov[mrow + (px - mask.x0)];
                    if cov <= 0.0 {
                        continue;
                    }
                    if let Some(cl) = &clip_ref {
                        cov *= cl.alpha_at(px, py);
                        if cov <= 0.0 {
                            continue;
                        }
                    }
                    let tp = tile_surf.pixels[srow + px];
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
fn compute_prefiltered_cell_color(
    node_idx: usize,
    nodes: &mut [PatternNode],
    resolved_means: &mut [Option<[f32; 5]>],
    visiting: &mut [bool],
) -> [f32; 5] {
    if let Some(rgba) = resolved_means[node_idx] {
        return rgba;
    }
    if visiting[node_idx] {
        return [0.0; 5];
    }
    visiting[node_idx] = true;

    // Resolve all child pattern means bottom-up first so `nodes[child].prefiltered_rgba` is ready
    let child_indices: Vec<usize> = nodes[node_idx]
        .layers_top_first
        .iter()
        .filter_map(|l| match l.paint {
            LayerPaint::Nested { child, .. } => Some(child),
            LayerPaint::Solid(_) => None,
        })
        .collect();
    for cidx in child_indices {
        compute_prefiltered_cell_color(cidx, nodes, resolved_means, visiting);
    }

    let x0 = nodes[node_idx].bbox[0];
    let y0 = nodes[node_idx].bbox[1];
    let sx = PREFILTER_CELL_RES as f64 / nodes[node_idx].xstep.max(1e-12);
    let sy = PREFILTER_CELL_RES as f64 / nodes[node_idx].ystep.max(1e-12);
    let inv_sx = 1.0 / sx;
    let inv_sy = 1.0 / sy;
    let cell_scale = 0.5 * (sx + sy);
    // ISO 32000-1 §8.7.3.1: clip cell geometry strictly to `node.bbox` when `BBox < XStep/YStep`!
    let clip_fx1 = (((nodes[node_idx].bbox[2] - x0).max(0.0)) * sx).clamp(0.0, PREFILTER_CELL_RES as f64);
    let clip_fy1 = (((nodes[node_idx].bbox[3] - y0).max(0.0)) * sy).clamp(0.0, PREFILTER_CELL_RES as f64);
    let clip_ix1 = (clip_fx1.ceil() as usize).min(PREFILTER_CELL_RES);
    let clip_iy1 = (clip_fy1.ceil() as usize).min(PREFILTER_CELL_RES);

    let mut cell = Surface {
        width: PREFILTER_CELL_RES,
        height: PREFILTER_CELL_RES,
        pixels: vec![[0.0, 0.0, 0.0, 0.0]; PREFILTER_CELL_RES * PREFILTER_CELL_RES],
        rgb8: None,
        initial_backdrop: None,
        group_shape: Some(vec![0.0; PREFILTER_CELL_RES * PREFILTER_CELL_RES]),
        group_alpha: None,
        isolated: true,
        knockout: false,
        pending_bg: None,
        premul: false,
        dirty_y0: 0,
        dirty_y1: PREFILTER_CELL_RES,
    };

    let layers_bottom_up: Vec<PatternLayer> = nodes[node_idx]
        .layers_top_first
        .iter()
        .rev()
        .cloned()
        .collect();
    let mut scaled_subs: Vec<Subpath> = Vec::new();
    for layer in &layers_bottom_up {
        match &layer.geom {
            LayerGeom::Rect(r) => {
                let fx0 = ((r[0] - x0) * sx).clamp(0.0, clip_fx1);
                let fx1 = ((r[2] - x0) * sx).clamp(0.0, clip_fx1);
                let fy0 = ((r[1] - y0) * sy).clamp(0.0, clip_fy1);
                let fy1 = ((r[3] - y0) * sy).clamp(0.0, clip_fy1);
                if fx1 <= fx0 || fy1 <= fy0 {
                    continue;
                }
                let ix0 = (fx0.floor() as usize).min(PREFILTER_CELL_RES);
                let ix1 = (fx1.ceil() as usize).min(PREFILTER_CELL_RES);
                let iy0 = (fy0.floor() as usize).min(PREFILTER_CELL_RES);
                let iy1 = (fy1.ceil() as usize).min(PREFILTER_CELL_RES);
                for py in iy0..iy1 {
                    let wy = ((py + 1) as f64).min(fy1) - (py as f64).max(fy0);
                    if wy <= 0.0 {
                        continue;
                    }
                    let ly = y0 + (py as f64 + 0.5) * inv_sy;
                    let row = py * PREFILTER_CELL_RES;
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
                                let lx = x0 + (px as f64 + 0.5) * inv_sx;
                                let ch = &nodes[child];
                                let (cu, cv) = ch.inv_matrix.transform(lx, ly);
                                let (cp, _) = eval_pattern_point(
                                    nodes,
                                    child,
                                    cell_scale * ch.matrix_scale,
                                    cu,
                                    cv,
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
                        .map(|&(px, py)| ((px - x0) * sx, (py - y0) * sy))
                        .collect();
                    scaled_subs.push(Subpath {
                        pts,
                        closed: sp.closed,
                    });
                }
                if let Some(cov_mask) = rasterize_subpaths(
                    &scaled_subs,
                    PREFILTER_CELL_RES,
                    PREFILTER_CELL_RES,
                    [0, 0, clip_ix1, clip_iy1],
                    *rule,
                ) {
                    let bw = cov_mask.x1 - cov_mask.x0;
                    for py in cov_mask.y0..cov_mask.y1 {
                        let wy = (((py + 1) as f64).min(clip_fy1) - py as f64).clamp(0.0, 1.0) as f32;
                        if wy <= 0.0 {
                            continue;
                        }
                        let ly = y0 + (py as f64 + 0.5) * inv_sy;
                        let srow = py * PREFILTER_CELL_RES;
                        let mrow = (py - cov_mask.y0) * bw;
                        for px in cov_mask.x0..cov_mask.x1 {
                            let wx = (((px + 1) as f64).min(clip_fx1) - px as f64).clamp(0.0, 1.0) as f32;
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
                                    let lx = x0 + (px as f64 + 0.5) * inv_sx;
                                    let ch = &nodes[child];
                                    let (cu, cv) = ch.inv_matrix.transform(lx, ly);
                                    let (cp, _) = eval_pattern_point(
                                        nodes,
                                        child,
                                        cell_scale * ch.matrix_scale,
                                        cu,
                                        cv,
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
    let inv_n = 1.0 / (PREFILTER_CELL_RES * PREFILTER_CELL_RES) as f64;
    let avg = [
        (sum[0] * inv_n) as f32,
        (sum[1] * inv_n) as f32,
        (sum[2] * inv_n) as f32,
        (sum[3] * inv_n) as f32,
        (sum[4] * inv_n) as f32,
    ];
    visiting[node_idx] = false;
    resolved_means[node_idx] = Some(avg);
    nodes[node_idx].prefiltered_rgba = avg;
    avg
}

type PatternMemo = [(u64, u64, [f32; 5], bool); 64];

/// Evaluate a single sample point `(u, v)` in root pattern space by descending the pattern pyramid
/// top-to-bottom with exact Porter-Duff Source-Over compositing through translucent layers and
/// transparent gaps of nested sub-patterns (ISO 32000-1 §8.7.3).
/// Returns premultiplied `[r*a, g*a, b*a, a, shape]` and `fine = true` if traversal reached sub-4px cells.
#[inline]
fn eval_pattern_point(
    nodes: &[PatternNode],
    root_idx: usize,
    root_scale: f64,
    u: f64,
    v: f64,
) -> ([f32; 5], bool) {
    let mut memo: PatternMemo = [(0, 0, [0.0; 5], false); 64];
    eval_pattern_point_rec(nodes, root_idx, root_scale, u, v, 0, &mut memo)
}

fn eval_pattern_point_rec(
    nodes: &[PatternNode],
    cur_idx: usize,
    scale: f64,
    u: f64,
    v: f64,
    depth: usize,
    memo: &mut PatternMemo,
) -> ([f32; 5], bool) {
    let node = &nodes[cur_idx];
    if depth >= 96 {
        return (node.prefiltered_rgba, true);
    }
    let min_cell_px = scale * node.min_step;
    let mut fine = min_cell_px < 4.0;
    if min_cell_px <= 0.16 {
        return (node.prefiltered_rgba, true);
    }

    let (ku, kv) = if cur_idx < 64 {
        let a = (u.to_bits() ^ 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((cur_idx as u64) + 1)) | 1;
        let b = v.to_bits() ^ 0xbf58_476d_1ce4_e5b9u64;
        if memo[cur_idx].0 == a && memo[cur_idx].1 == b {
            return (memo[cur_idx].2, memo[cur_idx].3);
        }
        (a, b)
    } else {
        (0, 0)
    };

    // Branchless hardware-accelerated modulo (`FRINTM`) anchored at `bbox[0], bbox[1]`
    let tx = (u - node.bbox[0]) * node.inv_xstep;
    let ty = (v - node.bbox[1]) * node.inv_ystep;
    let lx = node.bbox[0] + (tx - tx.floor()) * node.xstep;
    let ly = node.bbox[1] + (ty - ty.floor()) * node.ystep;

    if lx > node.bbox[2] || ly > node.bbox[3] {
        let res = ([0.0; 5], fine);
        if cur_idx < 64 {
            memo[cur_idx] = (ku, kv, res.0, res.1);
        }
        return res;
    }

    let mut out = [0.0f32; 4];
    let mut out_shape = 0.0f32;
    for layer in &node.layers_top_first {
        if !layer.geom.contains(lx, ly) {
            continue;
        }
        let (src, src_shape) = match layer.paint {
            LayerPaint::Solid(rgba) => {
                let a = rgba[3];
                if a >= 0.9995 && out[3] <= 1e-6 && out_shape <= 1e-6 {
                    let res = ([rgba[0], rgba[1], rgba[2], 1.0, 1.0], fine);
                    if cur_idx < 64 {
                        memo[cur_idx] = (ku, kv, res.0, res.1);
                    }
                    return res;
                }
                ([rgba[0] * a, rgba[1] * a, rgba[2] * a, a], 1.0f32)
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
                    depth + 1,
                    memo,
                );
                if cf {
                    fine = true;
                }
                let s_ch = cp[4].max(cp[3]);
                if alpha >= 0.9995 {
                    ([cp[0], cp[1], cp[2], cp[3]], s_ch)
                } else {
                    ([cp[0] * alpha, cp[1] * alpha, cp[2] * alpha, cp[3] * alpha], s_ch)
                }
            }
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
            break;
        }
    }

    let res = ([out[0], out[1], out[2], out[3], out_shape], fine);
    if cur_idx < 64 {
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

    // 1. Discover and parse the full pattern DAG starting from `root_obj_num`
    let mut obj_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut raw_nodes: Vec<RawPatternNode> = Vec::new();
    let mut active: HashSet<u32> = HashSet::new();
    if !collect_pattern_dag(
        interp.doc,
        root_obj_num,
        &mut obj_to_idx,
        &mut raw_nodes,
        &mut active,
    ) {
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
        let layers_top_first = rn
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
        nodes.push(PatternNode {
            bbox: rn.bbox,
            xstep: rn.xstep,
            ystep: rn.ystep,
            inv_xstep: 1.0 / rn.xstep,
            inv_ystep: 1.0 / rn.ystep,
            min_step: rn.xstep.min(rn.ystep),
            matrix: rn.matrix,
            inv_matrix: inv_m,
            matrix_scale: mscale,
            layers_top_first,
            prefiltered_rgba: [0.0; 5],
        });
    }
    let mut means: Vec<Option<[f32; 5]>> = vec![None; n_nodes];
    let mut visiting = vec![false; n_nodes];
    compute_prefiltered_cell_color(root_idx, &mut nodes, &mut means, &mut visiting);

    // 3b. Exact affine-matrix zoom descent: when a single pattern cell dwarfs the viewport
    // (e.g. deep zoom 10^20 where transforming pixels to root space would suffer IEEE-754 f64
    // catastrophic cancellation against non-zero BBox origins), peel off nested pattern levels
    // by composing their affine matrices directly BEFORE pixel evaluation!
    let mut active_idx = root_idx;
    let mut active_dev_mat = root_dev_mat;
    let mut active_inv = root_inv;
    let [ra, rb, rc, rd, _, _] = active_dev_mat.0;
    let mut active_scale = 0.5 * (ra.hypot(rb) + rc.hypot(rd));
    for _ in 0..96 {
        let node = &nodes[active_idx];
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
                let (c00, f00) = eval_pattern_point(nodes_ref, root_idx, root_scale, u00, v00);
                let (u10, v10) = root_inv.transform(fx1, fy0);
                let (c10, f10) = eval_pattern_point(nodes_ref, root_idx, root_scale, u10, v10);
                let (u01, v01) = root_inv.transform(fx0, fy1);
                let (c01, f01) = eval_pattern_point(nodes_ref, root_idx, root_scale, u01, v01);
                let (u11, v11) = root_inv.transform(fx1, fy1);
                let (c11, f11) = eval_pattern_point(nodes_ref, root_idx, root_scale, u11, v11);
                let (um, vm) = root_inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                let (cm, fm) = eval_pattern_point(nodes_ref, root_idx, root_scale, um, vm);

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
                            let (c, _) = eval_pattern_point(nodes_ref, root_idx, root_scale, u, v);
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

fn collect_pattern_dag(
    doc: &Document,
    pat_obj_num: u32,
    obj_to_idx: &mut HashMap<u32, usize>,
    raw_nodes: &mut Vec<RawPatternNode>,
    active: &mut HashSet<u32>,
) -> bool {
    if obj_to_idx.contains_key(&pat_obj_num) {
        return true;
    }
    if raw_nodes.len() >= 512 || !active.insert(pat_obj_num) {
        return false;
    }
    let Ok(pat_arc) = doc.get_object(pat_obj_num) else {
        return false;
    };
    let Some(st) = pat_arc.as_stream() else {
        return false;
    };
    let pat_type = dict_get(&st.dict, b"PatternType")
        .and_then(|o| o.as_i64())
        .unwrap_or(0);
    if pat_type != 1 {
        return false;
    }
    let xstep = dict_get(&st.dict, b"XStep")
        .and_then(|o| o.as_f64())
        .unwrap_or(0.0)
        .abs();
    let ystep = dict_get(&st.dict, b"YStep")
        .and_then(|o| o.as_f64())
        .unwrap_or(0.0)
        .abs();
    if xstep < 1e-12 || ystep < 1e-12 {
        return false;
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

    let Ok(body) = doc.decode_stream(st, 2 * 1024 * 1024) else {
        return false;
    };
    let cell_tol = (xstep.min(ystep) / 16384.0).clamp(1e-6, 0.01);
    let Some((layers, children)) = parse_pattern_cell(doc, &pat_res, &body, &sub_pats, cell_tol) else {
        return false;
    };

    let idx = raw_nodes.len();
    obj_to_idx.insert(pat_obj_num, idx);
    raw_nodes.push(RawPatternNode {
        bbox,
        xstep,
        ystep,
        matrix,
        layers,
    });

    for cid in children {
        if !collect_pattern_dag(doc, cid, obj_to_idx, raw_nodes, active) {
            return false;
        }
    }
    active.remove(&pat_obj_num);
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
    #[derive(Clone)]
    struct CellState {
        ctm: Matrix,
        fill_cs: ColorSpace,
        stroke_cs: ColorSpace,
        fill_rgb: [f32; 3],
        stroke_rgb: [f32; 3],
        fill_alpha: f32,
        stroke_alpha: f32,
        fill_pat: Option<u32>,
        stroke_pat: Option<u32>,
        line_width: f64,
        line_cap: u8,
        line_join: u8,
        miter_limit: f64,
    }

    let mut st = CellState {
        ctm: Matrix::IDENTITY,
        fill_cs: ColorSpace::DeviceGray,
        stroke_cs: ColorSpace::DeviceGray,
        fill_rgb: [0.0; 3],
        stroke_rgb: [0.0; 3],
        fill_alpha: 1.0,
        stroke_alpha: 1.0,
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
                                        if m != BlendMode::Normal {
                                            return None;
                                        }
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
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
                a[4].as_f64().unwrap_or(0.0),
                a[5].as_f64().unwrap_or(0.0),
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
            let x0 = a[0].as_f64().unwrap_or(0.0);
            let y0 = a[1].as_f64().unwrap_or(0.0);
            let x1 = a[2].as_f64().unwrap_or(xstep);
            let y1 = a[3].as_f64().unwrap_or(ystep);
            [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
        })
        .unwrap_or([0.0, 0.0, xstep, ystep])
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
        let sx = if is_micro_x || (tx_px < 1.5 && is_subpixel_cell) {
            16.0
        } else if tx_px < 16.0 {
            (tx_px * 2.0).ceil()
        } else {
            tx_px.ceil()
        };
        let sy = if is_micro_y || (ty_px < 1.5 && is_subpixel_cell) {
            16.0
        } else if ty_px < 16.0 {
            (ty_px * 2.0).ceil()
        } else {
            ty_px.ceil()
        };
        (sx.clamp(4.0, 2048.0) as usize, sy.clamp(4.0, 2048.0) as usize)
    };
    if use_fold {
        // Bound single full-cell raster `(ox_cnt * tw) × (oy_cnt * th)` within `<= 2048 × 2048` (~64 MB max)
        tw = tw.min((2048 / ox_cnt.max(1)).max(1));
        th = th.min((2048 / oy_cnt.max(1)).max(1));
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
    let tile_cache_key = if pat_obj_num != 0 && eff_tw.saturating_mul(eff_th) <= 1_048_576 {
        Some((pat_obj_num, eff_tw, eff_th, paint_type, tint_q))
    } else {
        None
    };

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
            pixels: vec![[0.0, 0.0, 0.0, 0.0]; tw * th],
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
                pixels: vec![[0.0, 0.0, 0.0, 0.0]; cw * ch],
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

        let tile_done = std::mem::replace(&mut interp.surface, saved_surf);
        interp.state = saved_state;
        interp.path = saved_path;
        interp.pending_clip = saved_clip;
        interp.base_ctm = saved_base;

        let raw_px = tile_done.pixels;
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
            if interp.cache.pattern_tiles.len() < 256 {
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
