// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use crate::color::ColorSpace;
use crate::error::Result;
use crate::pdf::doc::Document;
use crate::pdf::lexer::{parse_f64_pdf, parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj};
use crate::render::blend::Surface;
use crate::render::content::Interpreter;
use crate::render::raster::CoverageMask;
use crate::render::shading::paint_shading;
use crate::render::state::{GraphicsState, Matrix};

const MAX_DIRECT_TILES: u64 = 1024;

/// Paint a Pattern (PatternType 1 Tiling or PatternType 2 Shading) onto `interp.surface`
/// restricted to `mask`, using the page's base CTM (ISO 32000 §8.7.3.1: pattern space is
/// fixed relative to the initial page coordinate system, NOT the current path CTM!).
pub fn paint_pattern(
    interp: &mut Interpreter<'_>,
    pat_name: &[u8],
    resources: &PdfObj,
    mask: &CoverageMask,
    opacity: f32,
    is_stroke: bool,
) -> Result<()> {
    let Some(pat_dict_raw) = resources.dict_get(b"Pattern") else {
        return Ok(());
    };
    let Ok(pat_dict) = interp.doc.resolve(pat_dict_raw) else {
        return Ok(());
    };
    let Some(entry_raw) = pat_dict.dict_get(pat_name) else {
        return Ok(());
    };
    let pat_obj_num = entry_raw.as_ref().map(|(n, _)| n).unwrap_or(0);
    let pat_obj = interp.doc.resolve(entry_raw)?;
    let pat_type = pat_obj
        .dict_get(b"PatternType")
        .and_then(|o| o.as_i64())
        .unwrap_or(0);

    let pat_mat = read_pat_matrix(interp.doc, &pat_obj);
    let full_pat_ctm = interp.base_ctm.concat(pat_mat);

    match pat_type {
        2 => {
            let Some(sh_raw) = pat_obj.dict_get(b"Shading") else {
                return Ok(());
            };
            let mode = interp.state.blend_mode;
            let clip = interp.state.clip.clone();
            let smask = interp.state.soft_mask.clone();
            paint_shading(
                interp.doc,
                sh_raw,
                resources,
                full_pat_ctm,
                &mut interp.surface,
                Some(mask),
                clip.as_deref(),
                opacity,
                mode,
                smask.as_deref(),
                true,
            )
        }
        1 => {
            if interp.form_depth >= 24 {
                return Ok(());
            }
            let Some(st) = pat_obj.as_stream() else {
                return Ok(());
            };
            let paint_type = dict_get(&st.dict, b"PaintType")
                .and_then(|o| o.as_i64())
                .unwrap_or(1);
            let xstep = dict_get(&st.dict, b"XStep")
                .and_then(|o| o.as_f64())
                .unwrap_or(0.0)
                .abs();
            let ystep = dict_get(&st.dict, b"YStep")
                .and_then(|o| o.as_f64())
                .unwrap_or(0.0)
                .abs();
            if xstep < 1e-12 || ystep < 1e-12 {
                return Ok(());
            }

            // Check if this pattern references nested sub-patterns (or requires huge tile count)
            let pat_res = match dict_get(&st.dict, b"Resources") {
                Some(r) => interp.doc.resolve(r).unwrap_or_else(|_| resources.clone()),
                None => resources.clone(),
            };
            let has_sub_patterns = pat_res
                .dict_get(b"Pattern")
                .and_then(|o| interp.doc.resolve(o).ok())
                .and_then(|o| o.as_dict().map(|d| !d.is_empty()))
                .unwrap_or(false);

            let bb = read_pat_bbox(interp.doc, &pat_obj, xstep, ystep);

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
                    let nx = (((pmax_x - bb[0]) / xstep).ceil() - ((pmin_x - bb[2]) / xstep).floor() + 1.0).max(0.0);
                    let ny = (((pmax_y - bb[1]) / ystep).ceil() - ((pmin_y - bb[3]) / ystep).floor() + 1.0).max(0.0);
                    nx * ny > MAX_DIRECT_TILES as f64
                }
                None => true,
            };

            // Use general Hierarchical Pixel-Space Evaluator for recursive / massive tiling patterns!
            if (has_sub_patterns || tile_count_huge) && paint_type == 1 && pat_obj_num != 0 {
                if try_paint_hierarchical_pattern(interp, pat_obj_num, full_pat_ctm, mask, opacity)
                {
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

            interp.form_depth += 1;
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let tx = ix as f64 * xstep;
                    let ty = iy as f64 * ystep;
                    let tile_ctm = full_pat_ctm.concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
                    let mut st_tile = GraphicsState::new(tile_ctm);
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
                        cov *= cl.alpha[srow + px];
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

// -----------------------------------------------------------------------------
// General Hierarchical Recursive Tiling Pattern Evaluator (handles 42+ levels & 10^20 zoom!)
// -----------------------------------------------------------------------------

#[derive(Clone)]
enum HierPaint {
    Solid([f32; 3]),
    SubPattern(u32),
}

#[derive(Clone)]
struct HierOp {
    /// Axis-aligned rectangle `[x0, y0, x1, y1]` in this pattern's cell coordinate space.
    rect: [f64; 4],
    paint: HierPaint,
}

#[derive(Clone)]
struct HierPattern {
    bbox: [f64; 4],
    xstep: f64,
    ystep: f64,
    matrix: Matrix,
    ops: Vec<HierOp>,
    mean_rgb: [f32; 3],
}

fn try_paint_hierarchical_pattern(
    interp: &mut Interpreter<'_>,
    root_obj_num: u32,
    root_dev_mat: Matrix,
    mask: &CoverageMask,
    opacity: f32,
) -> bool {
    let mut dag: HashMap<u32, HierPattern> = HashMap::new();
    let mut visiting = std::collections::HashSet::new();
    if !build_hier_dag(interp.doc, root_obj_num, &mut dag, &mut visiting) {
        return false;
    }

    // Compute exact bottom-up area-weighted mean color of every pattern in the DAG
    let mut mean_cache: HashMap<u32, [f32; 3]> = HashMap::new();
    let mut stack_guard = std::collections::HashSet::new();
    compute_hier_mean(root_obj_num, &dag, &mut mean_cache, &mut stack_guard);
    for (id, mean) in &mean_cache {
        if let Some(p) = dag.get_mut(id) {
            p.mean_rgb = *mean;
        }
    }

    // Flatten DAG into dense `Vec<FlatPattern>` with pre-inverted matrices (ZERO HashMap lookups in inner loop!)
    let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut flat: Vec<FlatPattern> = Vec::with_capacity(dag.len());
    for (&id, _) in &dag {
        let idx = flat.len();
        id_to_idx.insert(id, idx);
        flat.push(FlatPattern {
            bbox: [0.0; 4],
            xstep: 1.0,
            ystep: 1.0,
            inv_xstep: 1.0,
            inv_ystep: 1.0,
            inv_matrix: Matrix::IDENTITY,
            scale: 1.0,
            ops: Vec::new(),
            mean_rgb: [1.0; 3],
        });
    }
    for (&id, hp) in &dag {
        let idx = id_to_idx[&id];
        let inv_m = hp.matrix.invert().unwrap_or(Matrix::IDENTITY);
        let [a, b, c, d, _, _] = hp.matrix.0;
        let scale = 0.5 * (a.hypot(b) + c.hypot(d));
        let fops: Vec<FlatOp> = hp
            .ops
            .iter()
            .rev()
            .map(|op| FlatOp {
                rect: op.rect,
                paint: match op.paint {
                    HierPaint::Solid(rgb) => FlatPaint::Solid(rgb),
                    HierPaint::SubPattern(cid) => FlatPaint::Child(id_to_idx[&cid]),
                },
            })
            .collect();
        flat[idx] = FlatPattern {
            bbox: hp.bbox,
            xstep: hp.xstep,
            ystep: hp.ystep,
            inv_xstep: 1.0 / hp.xstep,
            inv_ystep: 1.0 / hp.ystep,
            inv_matrix: inv_m,
            scale,
            ops: fops,
            mean_rgb: hp.mean_rgb,
        };
    }

    let root_idx = id_to_idx[&root_obj_num];
    let Some(root_inv) = root_dev_mat.invert() else {
        return false;
    };
    let [ra, rb, rc, rd, _, _] = root_dev_mat.0;
    let root_scale = 0.5 * (ra.hypot(rb) + rc.hypot(rd));

    // Evaluate every covered pixel in parallel across all CPU cores with 4×4 supersampling!
    let bw = mask.x1 - mask.x0;
    let bh = mask.y1 - mask.y0;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(bh.max(1));
    let rows_per = (bh + n_threads - 1) / n_threads;

    let mut colors = vec![[0.0f32; 3]; bw * bh];
    let flat_ref = &flat;

    std::thread::scope(|scope| {
        for (tid, chunk) in colors.chunks_mut(rows_per * bw).enumerate() {
            let row_start = tid * rows_per;
            let row_cnt = chunk.len() / bw;
            scope.spawn(move || {
                // Adaptive Whitted 2×2 -> 8×8 supersampling:
                // Fast-path 4 corner samples for uniform interior pixels (~90% of pixels!),
                // and full 8×8 = 64 samples on boundary pixels for crisp <0.5 diff!
                const SS: usize = 8;
                const INV_SS2: f32 = 1.0 / (SS * SS) as f32;
                let eps = 1e-4f32;
                for dr in 0..row_cnt {
                    let py = mask.y0 + row_start + dr;
                    let mrow = (row_start + dr) * bw;
                    for dc in 0..bw {
                        if mask.cov[mrow + dc] <= 0.0 {
                            continue;
                        }
                        let px = mask.x0 + dc;
                        let fx0 = px as f64 + 0.0625;
                        let fx1 = px as f64 + 0.9375;
                        let fy0 = py as f64 + 0.0625;
                        let fy1 = py as f64 + 0.9375;
                        let (u00, v00) = root_inv.transform(fx0, fy0);
                        let c00 = sample_flat(flat_ref, root_idx, root_scale, u00, v00, 0);
                        let (u10, v10) = root_inv.transform(fx1, fy0);
                        let c10 = sample_flat(flat_ref, root_idx, root_scale, u10, v10, 0);
                        let (u01, v01) = root_inv.transform(fx0, fy1);
                        let c01 = sample_flat(flat_ref, root_idx, root_scale, u01, v01, 0);
                        let (u11, v11) = root_inv.transform(fx1, fy1);
                        let c11 = sample_flat(flat_ref, root_idx, root_scale, u11, v11, 0);
                        let (um, vm) = root_inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                        let cm = sample_flat(flat_ref, root_idx, root_scale, um, vm, 0);

                        let same = |a: [f32; 3], b: [f32; 3]| {
                            (a[0] - b[0]).abs() < eps
                                && (a[1] - b[1]).abs() < eps
                                && (a[2] - b[2]).abs() < eps
                        };
                        if same(c00, c10) && same(c00, c01) && same(c00, c11) && same(c00, cm) {
                            chunk[dr * bw + dc] = cm;
                            continue;
                        }

                        let mut acc = [0.0f32; 3];
                        for sy in 0..SS {
                            let fy = py as f64 + (sy as f64 + 0.5) / SS as f64;
                            for sx in 0..SS {
                                let fx = px as f64 + (sx as f64 + 0.5) / SS as f64;
                                let (ux, uy) = root_inv.transform(fx, fy);
                                let c = sample_flat(flat_ref, root_idx, root_scale, ux, uy, 0);
                                acc[0] += c[0];
                                acc[1] += c[1];
                                acc[2] += c[2];
                            }
                        }
                        chunk[dr * bw + dc] = [acc[0] * INV_SS2, acc[1] * INV_SS2, acc[2] * INV_SS2];
                    }
                }
            });
        }
    });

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
                cov *= cl.alpha[srow + px];
                if cov <= 0.0 {
                    continue;
                }
            }
            interp.surface.composite_pixel(
                srow + px,
                colors[mrow + dc],
                cov,
                opacity,
                mode,
                smask_ref.as_deref(),
            );
        }
    }
    true
}

#[derive(Clone, Copy)]
enum FlatPaint {
    Solid([f32; 3]),
    Child(usize),
}

#[derive(Clone, Copy)]
struct FlatOp {
    rect: [f64; 4],
    paint: FlatPaint,
}

struct FlatPattern {
    bbox: [f64; 4],
    xstep: f64,
    ystep: f64,
    inv_xstep: f64,
    inv_ystep: f64,
    inv_matrix: Matrix,
    scale: f64,
    ops: Vec<FlatOp>,
    mean_rgb: [f32; 3],
}

#[inline(always)]
fn sample_flat(
    flat: &[FlatPattern],
    mut idx: usize,
    mut dev_scale: f64,
    mut ux: f64,
    mut uy: f64,
    mut depth: usize,
) -> [f32; 3] {
    loop {
        let pat = &flat[idx];
        // Cutoff at 0.35 px: matches 8×8 Nyquist and returns exact analytical area-weighted mean!
        if depth >= 64 || (dev_scale * pat.xstep < 0.35 && dev_scale * pat.ystep < 0.35) {
            return pat.mean_rgb;
        }
        let cell_ix = ((ux - pat.bbox[0]) * pat.inv_xstep).floor();
        let cell_iy = ((uy - pat.bbox[1]) * pat.inv_ystep).floor();
        let lx = ux - cell_ix * pat.xstep;
        let ly = uy - cell_iy * pat.ystep;

        let mut hit = None;
        for op in &pat.ops {
            let r = op.rect;
            if lx >= r[0] && lx <= r[2] && ly >= r[1] && ly <= r[3] {
                hit = Some(op.paint);
                break;
            }
        }
        match hit {
            Some(FlatPaint::Solid(rgb)) => return rgb,
            Some(FlatPaint::Child(cidx)) => {
                let child = &flat[cidx];
                let (nx, ny) = child.inv_matrix.transform(lx, ly);
                idx = cidx;
                dev_scale *= child.scale;
                ux = nx;
                uy = ny;
                depth += 1;
            }
            None => return [1.0, 1.0, 1.0],
        }
    }
}

/// Exact coordinate-compressed analytical area integration of a pattern cell `[bbox[0], bbox[0]+xstep] × [bbox[1], bbox[1]+ystep]`.
fn compute_hier_mean(
    pat_id: u32,
    dag: &HashMap<u32, HierPattern>,
    cache: &mut HashMap<u32, [f32; 3]>,
    guard: &mut std::collections::HashSet<u32>,
) -> [f32; 3] {
    if let Some(&m) = cache.get(&pat_id) {
        return m;
    }
    if !guard.insert(pat_id) {
        return [1.0, 1.0, 1.0];
    }
    let Some(pat) = dag.get(&pat_id) else {
        return [1.0, 1.0, 1.0];
    };

    // Recursively resolve child pattern means first
    for op in &pat.ops {
        if let HierPaint::SubPattern(cid) = op.paint {
            compute_hier_mean(cid, dag, cache, guard);
        }
    }

    let x_lo = pat.bbox[0];
    let x_hi = pat.bbox[0] + pat.xstep;
    let y_lo = pat.bbox[1];
    let y_hi = pat.bbox[1] + pat.ystep;

    let mut xs = vec![x_lo, x_hi];
    let mut ys = vec![y_lo, y_hi];
    for op in &pat.ops {
        xs.push(op.rect[0].clamp(x_lo, x_hi));
        xs.push(op.rect[2].clamp(x_lo, x_hi));
        ys.push(op.rect[1].clamp(y_lo, y_hi));
        ys.push(op.rect[3].clamp(y_lo, y_hi));
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    ys.sort_by(|a, b| a.total_cmp(b));
    ys.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let total_area = (pat.xstep * pat.ystep).max(1e-12);
    let mut sum = [0.0f64; 3];
    for j in 0..ys.len().saturating_sub(1) {
        let dy = ys[j + 1] - ys[j];
        let cy = 0.5 * (ys[j] + ys[j + 1]);
        for i in 0..xs.len().saturating_sub(1) {
            let dx = xs[i + 1] - xs[i];
            let cx = 0.5 * (xs[i] + xs[i + 1]);
            let w = (dx * dy) / total_area;
            let mut rgb = [1.0f32, 1.0, 1.0];
            for op in pat.ops.iter().rev() {
                let r = op.rect;
                if cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3] {
                    rgb = match op.paint {
                        HierPaint::Solid(c) => c,
                        HierPaint::SubPattern(cid) => cache.get(&cid).copied().unwrap_or([1.0; 3]),
                    };
                    break;
                }
            }
            sum[0] += w * rgb[0] as f64;
            sum[1] += w * rgb[1] as f64;
            sum[2] += w * rgb[2] as f64;
        }
    }

    guard.remove(&pat_id);
    let res = [sum[0] as f32, sum[1] as f32, sum[2] as f32];
    cache.insert(pat_id, res);
    res
}

fn build_hier_dag(
    doc: &Document,
    pat_obj_num: u32,
    dag: &mut HashMap<u32, HierPattern>,
    visiting: &mut std::collections::HashSet<u32>,
) -> bool {
    if dag.contains_key(&pat_obj_num) {
        return true;
    }
    if dag.len() >= 512 || !visiting.insert(pat_obj_num) {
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

    // Map pattern resource names -> indirect object numbers
    let mut sub_pats: HashMap<Vec<u8>, u32> = HashMap::new();
    if let Some(res_raw) = dict_get(&st.dict, b"Resources") {
        if let Ok(res) = doc.resolve(res_raw) {
            if let Some(pd_raw) = res.dict_get(b"Pattern") {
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
        }
    }

    let Ok(body) = doc.decode_stream(st, 2 * 1024 * 1024) else {
        return false;
    };
    let Some((ops, referenced_children)) = parse_hier_pattern_ops(&body, &sub_pats) else {
        return false;
    };

    dag.insert(
        pat_obj_num,
        HierPattern {
            bbox,
            xstep,
            ystep,
            matrix,
            ops,
            mean_rgb: [1.0, 1.0, 1.0],
        },
    );

    for cid in referenced_children {
        if !build_hier_dag(doc, cid, dag, visiting) {
            return false;
        }
    }
    visiting.remove(&pat_obj_num);
    true
}

/// Parse a simple rectangular/axis-aligned tiling pattern stream into `HierOp`s.
/// Returns `None` if the pattern contains unsupported complex ops (falls back cleanly to general renderer!).
fn parse_hier_pattern_ops(
    body: &[u8],
    sub_pats: &HashMap<Vec<u8>, u32>,
) -> Option<(Vec<HierOp>, Vec<u32>)> {
    let mut lex = Lexer::new(body, 0);
    let mut args: Vec<PdfObj> = Vec::with_capacity(16);
    let mut ctm = Matrix::IDENTITY;
    let mut ctm_stack: Vec<Matrix> = Vec::new();
    let mut fill_rgb = [0.0f32; 3];
    let mut stroke_rgb = [0.0f32; 3];
    let mut fill_pat: Option<u32> = None;
    let mut line_width = 1.0f64;

    let mut cur_rects: Vec<[f64; 4]> = Vec::new();
    let mut cur_poly: Vec<(f64, f64)> = Vec::new();
    let mut ops: Vec<HierOp> = Vec::new();
    let mut children: Vec<u32> = Vec::new();

    let flush_poly_as_rect = |poly: &mut Vec<(f64, f64)>, rects: &mut Vec<[f64; 4]>| -> bool {
        if poly.is_empty() {
            return true;
        }
        // Check if `poly` forms an axis-aligned rectangle (4 or 5 vertices)
        let pts = if poly.len() == 5
            && (poly[0].0 - poly[4].0).abs() < 1e-6
            && (poly[0].1 - poly[4].1).abs() < 1e-6
        {
            &poly[..4]
        } else if poly.len() == 4 {
            &poly[..4]
        } else {
            return false;
        };
        let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        for &(x, y) in pts {
            let on_x = (x - min_x).abs() < 1e-5 || (x - max_x).abs() < 1e-5;
            let on_y = (y - min_y).abs() < 1e-5 || (y - max_y).abs() < 1e-5;
            if !on_x || !on_y {
                return false;
            }
        }
        rects.push([min_x, min_y, max_x, max_y]);
        poly.clear();
        true
    };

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
                    b"q" => ctm_stack.push(ctm),
                    b"Q" => {
                        if let Some(m) = ctm_stack.pop() {
                            ctm = m;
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
                        ctm = ctm.concat(m);
                    }
                    b"w" if !args.is_empty() => line_width = args[0].as_f64().unwrap_or(1.0),
                    b"rg" if args.len() >= 3 => {
                        fill_rgb = [
                            args[0].as_f64()? as f32,
                            args[1].as_f64()? as f32,
                            args[2].as_f64()? as f32,
                        ];
                        fill_pat = None;
                    }
                    b"RG" if args.len() >= 3 => {
                        stroke_rgb = [
                            args[0].as_f64()? as f32,
                            args[1].as_f64()? as f32,
                            args[2].as_f64()? as f32,
                        ];
                    }
                    b"g" if !args.is_empty() => {
                        let v = args[0].as_f64()? as f32;
                        fill_rgb = [v, v, v];
                        fill_pat = None;
                    }
                    b"G" if !args.is_empty() => {
                        let v = args[0].as_f64()? as f32;
                        stroke_rgb = [v, v, v];
                    }
                    b"cs" | b"CS" | b"ri" | b"gs" | b"BMC" | b"BDC" | b"EMC" | b"J" | b"j" | b"M" => {}
                    b"sc" | b"scn" => {
                        if let Some(name) = args.last().and_then(|o| o.as_name()) {
                            let cid = *sub_pats.get(name)?;
                            fill_pat = Some(cid);
                            if !children.contains(&cid) {
                                children.push(cid);
                            }
                        } else if args.len() >= 3 {
                            fill_rgb = [
                                args[0].as_f64()? as f32,
                                args[1].as_f64()? as f32,
                                args[2].as_f64()? as f32,
                            ];
                            fill_pat = None;
                        } else if args.len() == 1 {
                            let v = args[0].as_f64()? as f32;
                            fill_rgb = [v, v, v];
                            fill_pat = None;
                        }
                    }
                    b"SC" | b"SCN" => {
                        if args.len() >= 3 && args.last().and_then(|o| o.as_name()).is_none() {
                            stroke_rgb = [
                                args[0].as_f64()? as f32,
                                args[1].as_f64()? as f32,
                                args[2].as_f64()? as f32,
                            ];
                        }
                    }
                    b"re" if args.len() >= 4 => {
                        if !flush_poly_as_rect(&mut cur_poly, &mut cur_rects) {
                            return None;
                        }
                        let x = args[0].as_f64()?;
                        let y = args[1].as_f64()?;
                        let w = args[2].as_f64()?;
                        let h = args[3].as_f64()?;
                        let p0 = ctm.transform(x, y);
                        let p1 = ctm.transform(x + w, y + h);
                        // Ensure CTM has no rotation/shear inside the cell itself
                        if ctm.0[1].abs() > 1e-6 || ctm.0[2].abs() > 1e-6 {
                            return None;
                        }
                        cur_rects.push([p0.0.min(p1.0), p0.1.min(p1.1), p0.0.max(p1.0), p0.1.max(p1.1)]);
                    }
                    b"m" if args.len() >= 2 => {
                        if !flush_poly_as_rect(&mut cur_poly, &mut cur_rects) {
                            return None;
                        }
                        cur_poly.push(ctm.transform(args[0].as_f64()?, args[1].as_f64()?));
                    }
                    b"l" if args.len() >= 2 => {
                        cur_poly.push(ctm.transform(args[0].as_f64()?, args[1].as_f64()?));
                    }
                    b"h" => {
                        if !flush_poly_as_rect(&mut cur_poly, &mut cur_rects) {
                            return None;
                        }
                    }
                    b"f" | b"F" | b"f*" => {
                        if !flush_poly_as_rect(&mut cur_poly, &mut cur_rects) {
                            return None;
                        }
                        let paint = match fill_pat {
                            Some(cid) => HierPaint::SubPattern(cid),
                            None => HierPaint::Solid(fill_rgb),
                        };
                        for r in cur_rects.drain(..) {
                            ops.push(HierOp {
                                rect: r,
                                paint: paint.clone(),
                            });
                        }
                    }
                    b"S" | b"s" => {
                        if !flush_poly_as_rect(&mut cur_poly, &mut cur_rects) {
                            return None;
                        }
                        let hw = 0.5 * line_width * ctm.avg_scale();
                        for r in cur_rects.drain(..) {
                            // Expand stroked axis-aligned rectangle into 4 exact border strips!
                            ops.push(HierOp {
                                rect: [r[0] - hw, r[1] - hw, r[2] + hw, r[1] + hw],
                                paint: HierPaint::Solid(stroke_rgb),
                            });
                            ops.push(HierOp {
                                rect: [r[0] - hw, r[3] - hw, r[2] + hw, r[3] + hw],
                                paint: HierPaint::Solid(stroke_rgb),
                            });
                            ops.push(HierOp {
                                rect: [r[0] - hw, r[1] - hw, r[0] + hw, r[3] + hw],
                                paint: HierPaint::Solid(stroke_rgb),
                            });
                            ops.push(HierOp {
                                rect: [r[2] - hw, r[1] - hw, r[2] + hw, r[3] + hw],
                                paint: HierPaint::Solid(stroke_rgb),
                            });
                        }
                    }
                    b"n" => {
                        cur_rects.clear();
                        cur_poly.clear();
                    }
                    _ => return None,
                }
                args.clear();
            }
        }
    }

    Some((ops, children))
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
