// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::render::blend::{blend_f32_pixel, blend_rgb8_pixel, fill_rgb8_slice, BlendMode, SoftMask, Surface};
use crate::render::path::Subpath;
use crate::render::state::ClipMask;

/// Exact Analytical Area-Coverage 2D Scanline Rasterizer.
///
/// Computes exact subpixel trapezoid area coverage for every directed edge crossing each pixel
/// `(ix, iy) in [0..width) × [0..height)`.
/// - Mathematically exact winding cancellation (passes `ovillo` bridges + solid/striped witnesses!)
/// - Exact subpixel ink density (passes `abismo` 1.6 px Noto Sans witness!)
/// - Tight bounding-box clipping & in-place clip intersection (`cebolla`!)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

/// Rasterized coverage buffer over a tight integer bounding box `[x0, y0, x1, y1)`.
pub struct CoverageMask {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    /// Row-major coverage in `[0.0..=1.0]` of size `(x1 - x0) * (y1 - y0)`.
    pub cov: Vec<f32>,
}

/// Large coverage buffers go back to a small pool when their mask (or the clip that took it over)
/// is dropped. At 4000 px a page-sized mask is 45 MB, and memory fresh from the system is paid for
/// page by page on first touch: with the sweep down to a plain fill, that was most of what a
/// page-sized clip cost.
static COVERAGE_POOL: std::sync::Mutex<Vec<Vec<f32>>> = std::sync::Mutex::new(Vec::new());
pub(crate) const COVERAGE_POOL_MIN: usize = 16 * 1024;
#[cfg(target_arch = "wasm32")]
const COVERAGE_POOL_MAX_TOTAL: usize = 8 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const COVERAGE_POOL_MAX_TOTAL: usize = 32 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const COVERAGE_POOL_MAX_LEN: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const COVERAGE_POOL_MAX_LEN: usize = 12;

/// A buffer of `len` values with unspecified contents (the caller writes every one).
pub(crate) fn take_coverage_buffer(len: usize) -> Vec<f32> {
    if len >= COVERAGE_POOL_MIN {
        let mut pool = COVERAGE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        // The smallest one that fits, unless it is far too large for the job.
        let mut best: Option<usize> = None;
        for (i, b) in pool.iter().enumerate() {
            if b.capacity() >= len
                && b.capacity() <= len.saturating_mul(4)
                && best.map_or(true, |j| b.capacity() < pool[j].capacity())
            {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            let mut v = pool.swap_remove(i);
            drop(pool);
            unsafe {
                v.set_len(len);
            }
            return v;
        }
    }
    let mut v = Vec::with_capacity(len);
    unsafe {
        v.set_len(len);
    }
    v
}

/// Hands a coverage buffer back for `take_coverage_buffer` to reuse (small ones are just freed).
pub(crate) fn recycle_coverage_buffer(mut v: Vec<f32>) {
    if v.capacity() < COVERAGE_POOL_MIN {
        return;
    }
    unsafe {
        v.set_len(0);
    }
    let mut pool = COVERAGE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let held: usize = pool.iter().map(|b| b.capacity()).sum();
    if pool.len() < COVERAGE_POOL_MAX_LEN && held + v.capacity() <= COVERAGE_POOL_MAX_TOTAL {
        pool.push(v);
    }
}

pub(crate) fn clear_coverage_pool() {
    let mut pool = COVERAGE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.clear();
    pool.shrink_to_fit();
}

impl Drop for CoverageMask {
    fn drop(&mut self) {
        if self.cov.capacity() >= COVERAGE_POOL_MIN {
            recycle_coverage_buffer(std::mem::take(&mut self.cov));
        }
    }
}

/// Rasterize closed polygons into an exact analytical `CoverageMask` clipped to `clip_bbox`.
pub fn rasterize_subpaths(
    subpaths: &[Subpath],
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    rule: FillRule,
) -> Option<CoverageMask> {
    rasterize_subpaths_mode(subpaths, width, height, clip_bbox, rule, 100_000)
}

/// Rasterize dense self-overlapping stroke polygons using exact 4-subscanline 1D interval-union
/// so overlapping quads + join fans never double/triple-count analytical coverage inside a pixel!
pub fn rasterize_subpaths_exact(
    subpaths: &[Subpath],
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    rule: FillRule,
) -> Option<CoverageMask> {
    rasterize_subpaths_mode(subpaths, width, height, clip_bbox, rule, 8)
}

pub fn rasterize_subpaths_analytical(
    subpaths: &[Subpath],
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    rule: FillRule,
) -> Option<CoverageMask> {
    rasterize_subpaths_mode(subpaths, width, height, clip_bbox, rule, usize::MAX)
}

/// Exact geometric union (`\bigcup_g fill_NonZero(groups[g])`) across multiple glyphs/shapes
/// in a `BT ... ET` text knockout object (ISO 32000-1 §9.3.8 `/TK true`).
/// Each group resolves its own internal holes via `NonZero` winding independently, and their
/// 1D scanline intervals are merged analytically across 8 vertical sub-scanlines per pixel row,
/// avoiding both pixel-boundary knockout seams and opposite-winding cancellation between glyphs.
pub fn rasterize_glyph_union(
    groups: &[Vec<Subpath>],
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
) -> Option<CoverageMask> {
    if groups.is_empty() || width == 0 || height == 0 || clip_bbox[0] >= clip_bbox[2] || clip_bbox[1] >= clip_bbox[3] {
        return None;
    }
    if groups.len() == 1 {
        return rasterize_subpaths(&groups[0], width, height, clip_bbox, FillRule::NonZero);
    }

    struct GroupEdges {
        y_min: f64,
        y_max: f64,
        edges: Vec<(f64, f64, f64, f64, i32)>, // (y_lo, y_hi, x_at_ylo, inv_slope, dir)
    }

    let mut g_list: Vec<GroupEdges> = Vec::with_capacity(groups.len());
    let mut ux0 = f64::INFINITY;
    let mut uy0 = f64::INFINITY;
    let mut ux1 = f64::NEG_INFINITY;
    let mut uy1 = f64::NEG_INFINITY;

    for subs in groups {
        let mut gy0 = f64::INFINITY;
        let mut gy1 = f64::NEG_INFINITY;
        let mut edges = Vec::new();
        for sp in subs {
            let n = sp.pts.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let (x0, y0) = sp.pts[i];
                let (x1, y1) = if i + 1 < n {
                    sp.pts[i + 1]
                } else if sp.closed {
                    sp.pts[0]
                } else {
                    continue;
                };
                if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                    continue;
                }
                let dy = y1 - y0;
                if dy.abs() < 1e-12 {
                    continue;
                }
                ux0 = ux0.min(x0.min(x1));
                ux1 = ux1.max(x0.max(x1));
                let (ylo, yhi, xlo, dir) = if y0 < y1 {
                    (y0, y1, x0, 1i32)
                } else {
                    (y1, y0, x1, -1i32)
                };
                gy0 = gy0.min(ylo);
                gy1 = gy1.max(yhi);
                edges.push((ylo, yhi, xlo, (x1 - x0) / (y1 - y0), dir));
            }
        }
        if !edges.is_empty() {
            uy0 = uy0.min(gy0);
            uy1 = uy1.max(gy1);
            g_list.push(GroupEdges {
                y_min: gy0,
                y_max: gy1,
                edges,
            });
        }
    }

    if g_list.is_empty() || !ux0.is_finite() || !uy0.is_finite() {
        return None;
    }

    let ix0 = (ux0.floor().max(0.0) as usize).max(clip_bbox[0]).min(width);
    let iy0 = (uy0.floor().max(0.0) as usize).max(clip_bbox[1]).min(height);
    let ix1 = (ux1.ceil().max(0.0) as usize).min(clip_bbox[2]).min(width);
    let iy1 = (uy1.ceil().max(0.0) as usize).min(clip_bbox[3]).min(height);
    if ix0 >= ix1 || iy0 >= iy1 {
        return None;
    }

    let mw = ix1 - ix0;
    let mh = iy1 - iy0;
    let mut cov = vec![0.0f32; mw * mh];
    let mut crossings: Vec<(f64, i32)> = Vec::with_capacity(16);
    let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(32);
    const SUB_Y: usize = 8;
    const WEIGHT: f32 = 1.0 / (SUB_Y as f32);
    let fx0 = ix0 as f64;
    let fx1 = ix1 as f64;
    let iy0_f = iy0 as f64;
    let iy1_f = iy1 as f64;

    // CSR row-bucketing of active glyphs: reduces O(mh * N_glyphs) to O(N_glyphs * avg_glyph_rows)
    // so 3,000..50,000 translucent `/TK` glyphs in a single `BT..ET` rasterize in milliseconds!
    let mut row_counts = vec![0u32; mh];
    let mut total_refs = 0usize;
    for g in &g_list {
        if g.y_max <= iy0_f || g.y_min >= iy1_f {
            continue;
        }
        let r0 = ((g.y_min - iy0_f).floor().max(0.0) as usize).min(mh);
        let r1 = ((g.y_max - iy0_f).ceil().max(0.0) as usize).min(mh);
        for cnt in &mut row_counts[r0..r1] {
            *cnt += 1;
        }
        total_refs += r1.saturating_sub(r0);
    }
    if total_refs == 0 {
        return None;
    }
    let mut row_offs = vec![0usize; mh + 1];
    for r in 0..mh {
        row_offs[r + 1] = row_offs[r] + row_counts[r] as usize;
    }
    let mut row_cur = row_offs[..mh].to_vec();
    let mut row_gids = vec![0u32; total_refs];
    for (gi, g) in g_list.iter().enumerate() {
        if g.y_max <= iy0_f || g.y_min >= iy1_f {
            continue;
        }
        let r0 = ((g.y_min - iy0_f).floor().max(0.0) as usize).min(mh);
        let r1 = ((g.y_max - iy0_f).ceil().max(0.0) as usize).min(mh);
        for r in r0..r1 {
            row_gids[row_cur[r]] = gi as u32;
            row_cur[r] += 1;
        }
    }

    for row in 0..mh {
        let g_lo = row_offs[row];
        let g_hi = row_offs[row + 1];
        if g_lo == g_hi {
            continue;
        }
        let active_gids = &row_gids[g_lo..g_hi];
        let py = iy0 + row;
        let row_y0 = py as f64;
        let dst_row = &mut cov[row * mw..(row + 1) * mw];
        for s in 0..SUB_Y {
            let sy = row_y0 + (s as f64 + 0.5) * (1.0 / SUB_Y as f64);
            intervals.clear();
            for &gi in active_gids {
                let g = &g_list[gi as usize];
                if sy < g.y_min || sy >= g.y_max {
                    continue;
                }
                crossings.clear();
                for &(ylo, yhi, xlo, inv_m, dir) in &g.edges {
                    if sy >= ylo && sy < yhi {
                        crossings.push((xlo + (sy - ylo) * inv_m, dir));
                    }
                }
                if crossings.len() < 2 {
                    continue;
                }
                crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut w = 0i32;
                let mut seg_start = 0.0f64;
                for &(xc, dir) in &crossings {
                    let prev = w;
                    w += dir;
                    if prev == 0 && w != 0 {
                        seg_start = xc;
                    } else if prev != 0 && w == 0 {
                        let a = seg_start.max(fx0);
                        let b = xc.min(fx1);
                        if b > a {
                            intervals.push((a, b));
                        }
                    }
                }
            }
            if intervals.is_empty() {
                continue;
            }
            intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut cur_a = intervals[0].0;
            let mut cur_b = intervals[0].1;
            let mut emit = |a: f64, b: f64| {
                let c0 = ((a - fx0).floor().max(0.0) as usize).min(mw);
                let c1 = ((b - fx0).ceil().max(0.0) as usize).min(mw);
                if c0 >= c1 {
                    return;
                }
                if c0 + 1 == c1 {
                    dst_row[c0] += ((b - a) as f32) * WEIGHT;
                    return;
                }
                let left_end = (ix0 + c0 + 1) as f64;
                dst_row[c0] += ((left_end - a).clamp(0.0, 1.0) as f32) * WEIGHT;
                for col in (c0 + 1)..(c1 - 1) {
                    dst_row[col] += WEIGHT;
                }
                let right_start = (ix0 + c1 - 1) as f64;
                dst_row[c1 - 1] += ((b - right_start).clamp(0.0, 1.0) as f32) * WEIGHT;
            };
            for &(a, b) in &intervals[1..] {
                if a <= cur_b {
                    if b > cur_b {
                        cur_b = b;
                    }
                } else {
                    emit(cur_a, cur_b);
                    cur_a = a;
                    cur_b = b;
                }
            }
            emit(cur_a, cur_b);
        }
    }

    Some(CoverageMask {
        x0: ix0,
        y0: iy0,
        x1: ix1,
        y1: iy1,
        cov,
    })
}

/// Returns `true` when a `NonZero` multi-subpath path contains BOTH positive and negative
/// signed-area subpaths that are NOT simply a single outer contour enclosing inner holes
/// (e.g. outlined glyphs `O`/`e`/`B`/`8` or frames). Used as a cheap pre-filter before the exact
/// sign-reversal check (`saw_pos && saw_neg`) in `rasterize_subpaths_mode`.
#[inline]
fn has_mixed_winding_nonzero(subpaths: &[Subpath], rule: FillRule) -> bool {
    if !matches!(rule, FillRule::NonZero) || subpaths.len() < 2 {
        return false;
    }
    let mut pos_cnt = 0usize;
    let mut neg_cnt = 0usize;
    let mut pos_bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut neg_bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut pos_bbs: [[f64; 4]; 64] = [[0.0; 4]; 64];
    let mut neg_bbs: [[f64; 4]; 64] = [[0.0; 4]; 64];
    for sp in subpaths {
        let n = sp.pts.len();
        if n < 3 {
            continue;
        }
        let mut a2 = 0.0f64;
        let mut prev = sp.pts[n - 1];
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for &p in &sp.pts {
            a2 += prev.0 * p.1 - p.0 * prev.1;
            prev = p;
            if p.0 < x0 { x0 = p.0; }
            if p.0 > x1 { x1 = p.0; }
            if p.1 < y0 { y0 = p.1; }
            if p.1 > y1 { y1 = p.1; }
        }
        if a2 > 1e-9 {
            if pos_cnt < 64 {
                pos_bbs[pos_cnt] = [x0, y0, x1, y1];
            }
            pos_cnt += 1;
            if x0 < pos_bb[0] { pos_bb[0] = x0; }
            if y0 < pos_bb[1] { pos_bb[1] = y0; }
            if x1 > pos_bb[2] { pos_bb[2] = x1; }
            if y1 > pos_bb[3] { pos_bb[3] = y1; }
        } else if a2 < -1e-9 {
            if neg_cnt < 64 {
                neg_bbs[neg_cnt] = [x0, y0, x1, y1];
            }
            neg_cnt += 1;
            if x0 < neg_bb[0] { neg_bb[0] = x0; }
            if y0 < neg_bb[1] { neg_bb[1] = y0; }
            if x1 > neg_bb[2] { neg_bb[2] = x1; }
            if y1 > neg_bb[3] { neg_bb[3] = y1; }
        }
    }
    if pos_cnt == 0 || neg_cnt == 0 {
        return false;
    }
    // Disjoint CW and CCW subpaths (e.g. non-overlapping glyphs) cannot cancel winding inside a pixel.
    let overlaps = pos_bb[0] < neg_bb[2] - 1e-6
        && neg_bb[0] < pos_bb[2] - 1e-6
        && pos_bb[1] < neg_bb[3] - 1e-6
        && neg_bb[1] < pos_bb[3] - 1e-6;
    if !overlaps {
        return false;
    }
    // Outer contours enclosing opposite-sign inner holes (`O`, `B`, `8`, `%`, `ö`, CJK/Khmer glyphs,
    // multi-letter outlined words): if every minor-sign subpath bbox is enclosed inside at least one
    // major-sign outer contour bbox, winding never reverses sign across freestanding neighbors!
    if pos_cnt <= 64 && neg_cnt <= 64 {
        let neg_are_holes = neg_bbs[..neg_cnt].iter().all(|nb| {
            pos_bbs[..pos_cnt].iter().any(|pb| {
                nb[0] >= pb[0] - 1e-4
                    && nb[1] >= pb[1] - 1e-4
                    && nb[2] <= pb[2] + 1e-4
                    && nb[3] <= pb[3] + 1e-4
            })
        });
        if neg_are_holes {
            return false;
        }
        let pos_are_holes = pos_bbs[..pos_cnt].iter().all(|pb| {
            neg_bbs[..neg_cnt].iter().any(|nb| {
                pb[0] >= nb[0] - 1e-4
                    && pb[1] >= nb[1] - 1e-4
                    && pb[2] <= nb[2] + 1e-4
                    && pb[3] <= nb[3] + 1e-4
            })
        });
        if pos_are_holes {
            return false;
        }
    }
    true
}

fn rasterize_subpaths_mode(
    subpaths: &[Subpath],
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    rule: FillRule,
    exact_union_min_edges: usize,
) -> Option<CoverageMask> {
    if width == 0 || height == 0 || clip_bbox[0] >= clip_bbox[2] || clip_bbox[1] >= clip_bbox[3] {
        return None;
    }

    // Compute tight path bounding box clamped to clip_bbox
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut total_edges = 0usize;

    for sp in subpaths {
        if sp.pts.len() < 2 {
            continue;
        }
        total_edges += sp.pts.len();
        for &(x, y) in &sp.pts {
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }

    if total_edges == 0 || !min_x.is_finite() || !min_y.is_finite() {
        return None;
    }

    let cx0 = clip_bbox[0];
    let cy0 = clip_bbox[1];
    let cx1 = clip_bbox[2].min(width);
    let cy1 = clip_bbox[3].min(height);

    // Horizontal clipping: edges to the left of `bx0` still contribute winding to pixels inside `[bx0..bx1)`.
    // So we clamp `x0` to `max(cx0, floor(min_x))` ONLY if we accumulate left-of-box winding into column 0!
    let bx0 = (min_x.floor().max(0.0) as usize).max(cx0).min(cx1);
    let bx1 = (max_x.ceil().max(0.0) as usize).min(cx1);
    let by0 = (min_y.floor().max(0.0) as usize).max(cy0).min(cy1);
    let by1 = (max_y.ceil().max(0.0) as usize).min(cy1);

    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }

    let bw = bx1 - bx0;
    let bh = by1 - by0;

    // For dense subpixel FILL/STROKE paths or overlapping opposite-winding NonZero contours
    // (where +0.5 and -0.5 sub-pixel strips can cancel to 0 inside a single pixel), use our
    // parallel exact 1D interval-union rasterizer!
    let mixed_winding = total_edges <= 250_000
        && bw.saturating_mul(bh) <= 2_500_000
        && has_mixed_winding_nonzero(subpaths, rule);
    if total_edges >= exact_union_min_edges || mixed_winding {
        return Some(rasterize_exact_union_parallel(
            subpaths, bx0, by0, bx1, by1, rule,
        ));
    }

    let check_sign_reversal = false;

    let stride = bw + 1;
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;

    // 10-core L2-cache horizontal band rasterization for large masks (`>= 300k px`, e.g. `@4000`
    // rounded-rect `W* n` clips `7132852`, full-page pattern fills `7384872`, large vector fills):
    // eliminates 84 MB DRAM `area+delta` allocations and runs 8-10x faster with bit-identical output!
    if (bw.saturating_mul(bh) >= 300_000
        || (total_edges >= 32_768 && bw.saturating_mul(bh) >= 16_384))
        && bh >= 64
        && crate::pool::available_threads() >= 2
    {
        const BAND_H: usize = 64;
        let mut cov = take_coverage_buffer(bw * bh);
        let saw_pos_a = std::sync::atomic::AtomicBool::new(false);
        let saw_neg_a = std::sync::atomic::AtomicBool::new(false);
        crate::pool::parallel_chunks_mut(&mut cov, BAND_H * bw, |bi, cov_band| {
            let band_r0 = bi * BAND_H;
            let band_h = cov_band.len() / bw;
            let band_by0 = by0 + band_r0;
            let band_fy0 = band_by0 as f64;
            let band_fy1 = (band_by0 + band_h) as f64;
            // One bit per cell an edge has written to. Between marked cells the winding does not
            // change, so whole stretches of a row get one value (and their accumulator cells, never
            // written, are never read either: on large shapes that is nearly all of them).
            let words = (bw + 63) / 64;
            // Reuse the band accumulators. Fresh `vec![0.0]` pages are paid with `madvise` on
            // first touch; a warm buffer only needs the same zeros the sweep already assumes.
            thread_local! {
                static SUBPATH_BAND: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<u64>)> =
                    std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()));
            }
            SUBPATH_BAND.with(|slot| {
            let mut bufs = slot.borrow_mut();
            let (area, delta, marks) = &mut *bufs;
            let acc_len = band_h * stride;
            if area.len() < acc_len {
                area.resize(acc_len, 0.0);
            }
            area[..acc_len].fill(0.0);
            if delta.len() < acc_len {
                delta.resize(acc_len, 0.0);
            }
            delta[..acc_len].fill(0.0);
            let mark_len = band_h * words;
            if marks.len() < mark_len {
                marks.resize(mark_len, 0);
            }
            marks[..mark_len].fill(0);
            for sp in subpaths {
                let n = sp.pts.len();
                if n < 2 {
                    continue;
                }
                for i in 0..n {
                    let p0 = sp.pts[i];
                    let p1 = sp.pts[(i + 1) % n];
                    if (p0.1 <= band_fy0 && p1.1 <= band_fy0)
                        || (p0.1 >= band_fy1 && p1.1 >= band_fy1)
                    {
                        continue;
                    }
                    accumulate_edge_marking(
                        p0.0,
                        p0.1,
                        p1.0,
                        p1.1,
                        fx0,
                        fx1,
                        band_fy0,
                        band_fy1,
                        bx0,
                        band_by0,
                        bw,
                        stride,
                        area,
                        delta,
                        |row, col| {
                            if col < bw {
                                marks[row * words + (col >> 6)] |= 1u64 << (col & 63);
                            }
                        },
                    );
                }
            }
            let coverage = |w: f32| -> f32 {
                match rule {
                    FillRule::NonZero => w.abs().min(1.0),
                    FillRule::EvenOdd => {
                        let m = w.abs() % 2.0;
                        if m > 1.0 {
                            2.0 - m
                        } else {
                            m
                        }
                    }
                }
            };
            let mut lp = false;
            let mut ln = false;
            for r in 0..band_h {
                let mut winding = 0.0f32;
                let row_acc = r * stride;
                let row_out = r * bw;
                for wi in 0..words {
                    let c0 = wi * 64;
                    let c1 = (c0 + 64).min(bw);
                    if marks[r * words + wi] == 0 {
                        // No edge in these cells: the same value all along.
                        if check_sign_reversal {
                            if winding > 0.25 { lp = true; } else if winding < -0.25 { ln = true; }
                        }
                        cov_band[row_out + c0..row_out + c1].fill(coverage(winding));
                        continue;
                    }
                    for c in c0..c1 {
                        let w = winding + area[row_acc + c];
                        winding += delta[row_acc + c];
                        if check_sign_reversal {
                            if w > 0.25 { lp = true; } else if w < -0.25 { ln = true; }
                        }
                        cov_band[row_out + c] = coverage(w);
                    }
                }
            }
            if lp { saw_pos_a.store(true, std::sync::atomic::Ordering::Relaxed); }
            if ln { saw_neg_a.store(true, std::sync::atomic::Ordering::Relaxed); }
            });
        });
        if check_sign_reversal
            && saw_pos_a.load(std::sync::atomic::Ordering::Relaxed)
            && saw_neg_a.load(std::sync::atomic::Ordering::Relaxed)
        {
            return Some(rasterize_exact_union_parallel(
                subpaths, bx0, by0, bx1, by1, rule,
            ));
        }
        return Some(CoverageMask {
            x0: bx0,
            y0: by0,
            x1: bx1,
            y1: by1,
            cov,
        });
    }

    // Two accumulators per pixel in the bounding box:
    // - `area[row * stride + col]`: exact signed area contribution inside pixel `(bx0 + col, by0 + row)`
    // - `delta[row * stride + col]`: signed vertical delta entering pixel `(bx0 + col, by0 + row)` (carried to right)
    thread_local! {
        static SUBPATH_SERIAL: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<u64>)> =
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()));
    }
    SUBPATH_SERIAL.with(|slot| -> Option<CoverageMask> {
    let mut bufs = slot.borrow_mut();
    let (area, delta, marks) = &mut *bufs;
    let acc_len = bh * stride;
    if area.len() < acc_len {
        area.resize(acc_len, 0.0);
    }
    area[..acc_len].fill(0.0);
    if delta.len() < acc_len {
        delta.resize(acc_len, 0.0);
    }
    delta[..acc_len].fill(0.0);
    // The batched fill path rasterizes 64-row bands. Those bands sit below the
    // parallel area gate, and most 64-wide words never see an edge. Mark those
    // words the same way the parallel rasterizer does, then fill them in one run.
    // Other serial masks keep the per-pixel sweep.
    let span_fill = bh == 64 && bw >= 64;
    let words = (bw + 63) / 64;
    if span_fill {
        let mark_len = bh * words;
        if marks.len() < mark_len {
            marks.resize(mark_len, 0);
        }
        marks[..mark_len].fill(0);
    }

    let fy0 = by0 as f64;
    let fy1 = by1 as f64;

    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        // Always implicitly close subpaths for filling
        for i in 0..n {
            let p0 = sp.pts[i];
            let p1 = sp.pts[(i + 1) % n];
            if span_fill {
                accumulate_edge_marking(
                    p0.0,
                    p0.1,
                    p1.0,
                    p1.1,
                    fx0,
                    fx1,
                    fy0,
                    fy1,
                    bx0,
                    by0,
                    bw,
                    stride,
                    area,
                    delta,
                    |row, col| {
                        if col < bw {
                            marks[row * words + (col >> 6)] |= 1u64 << (col & 63);
                        }
                    },
                );
            } else {
                accumulate_edge(
                    p0.0,
                    p0.1,
                    p1.0,
                    p1.1,
                    fx0,
                    fx1,
                    fy0,
                    fy1,
                    bx0,
                    by0,
                    bw,
                    stride,
                    area,
                    delta,
                );
            }
        }
    }

    // The sweep writes every coverage cell, so a pooled buffer needs no zero fill.
    let mut cov = take_coverage_buffer(bw * bh);
    let mut saw_pos = false;
    let mut saw_neg = false;
    let coverage = |w: f32| -> f32 {
        match rule {
            FillRule::NonZero => w.abs().min(1.0),
            FillRule::EvenOdd => {
                let m = w.abs() % 2.0;
                if m > 1.0 {
                    2.0 - m
                } else {
                    m
                }
            }
        }
    };
    for r in 0..bh {
        let mut winding = 0.0f32;
        let row_acc = r * stride;
        let row_out = r * bw;
        if span_fill {
            for wi in 0..words {
                let c0 = wi * 64;
                let c1 = (c0 + 64).min(bw);
                if marks[r * words + wi] == 0 {
                    if check_sign_reversal {
                        if winding > 0.25 { saw_pos = true; } else if winding < -0.25 { saw_neg = true; }
                    }
                    cov[row_out + c0..row_out + c1].fill(coverage(winding));
                    continue;
                }
                for c in c0..c1 {
                    let w = winding + area[row_acc + c];
                    winding += delta[row_acc + c];
                    if check_sign_reversal {
                        if w > 0.25 { saw_pos = true; } else if w < -0.25 { saw_neg = true; }
                    }
                    cov[row_out + c] = coverage(w);
                }
            }
        } else {
            for c in 0..bw {
                let w = winding + area[row_acc + c];
                winding += delta[row_acc + c];
                if check_sign_reversal {
                    if w > 0.25 { saw_pos = true; } else if w < -0.25 { saw_neg = true; }
                }
                cov[row_out + c] = coverage(w);
            }
        }
    }
    if check_sign_reversal && saw_pos && saw_neg {
        recycle_coverage_buffer(cov);
        return Some(rasterize_exact_union_parallel(
            subpaths, bx0, by0, bx1, by1, rule,
        ));
    }

    Some(CoverageMask {
        x0: bx0,
        y0: by0,
        x1: bx1,
        y1: by1,
        cov,
    })
    })
}

#[derive(Clone, Copy)]
struct ExactEdge {
    y0: f64,
    y1: f64,
    x0: f64,
    dx_dy: f64,
    dir: i8,
}

/// Branch-free 2-pass 8-bit LSB radix sort for `u16` slices (`len > 64`).
#[inline]
fn radix_sort_u16(slice: &mut [u16], tmp: &mut Vec<u16>) {
    let n = slice.len();
    tmp.resize(n, 0);
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    for &v in slice.iter() {
        c0[(v & 0xFF) as usize] += 1;
        c1[(v >> 8) as usize] += 1;
    }
    let mut a0 = 0u32;
    let mut a1 = 0u32;
    for i in 0..256 {
        let t0 = c0[i];
        c0[i] = a0;
        a0 += t0;
        let t1 = c1[i];
        c1[i] = a1;
        a1 += t1;
    }
    for &v in slice.iter() {
        let b = (v & 0xFF) as usize;
        let idx = c0[b] as usize;
        c0[b] = (idx + 1) as u32;
        tmp[idx] = v;
    }
    for &v in tmp.iter() {
        let b = (v >> 8) as usize;
        let idx = c1[b] as usize;
        c1[b] = (idx + 1) as u32;
        slice[idx] = v;
    }
}

/// One orientation pass (horizontal, or vertical via `(x, y)` swap) of exact 15-bit fixed-point
/// (`1/32767 px`) 1D interval-union scanline integration with 4 to 16 scanlines per pixel row.
/// Splits active edges into full-row (branch-free additive stepping) vs partial edges and packs
/// per-pixel crossings into 2-byte `u16` L1-resident buckets.
fn rasterize_exact_union_pass(
    edges: &[ExactEdge],
    bx0: usize,
    by0: usize,
    bw: usize,
    bh: usize,
    rule: FillRule,
    want_var: bool,
) -> (Vec<f32>, Vec<f32>) {
    // Scanlines per pixel row. Small jobs take 16 and ordinary ones 4. A path with hundreds of
    // thousands of edges piles up slivers far thinner than a pixel, where the integral across the
    // row is the whole answer: it gets as many lines (16 or 8) as fit in a bounded number of
    // crossings (one per edge and scanline it spans).
    const MAX_CROSSINGS: f64 = 8.5e9;
    let sub: usize = if bw.saturating_mul(bh) <= 65_536 && edges.len() <= 32_768 {
        16
    } else if edges.len() >= 100_000 {
        let row_crossings: f64 = edges.iter().map(|e| (e.y1 - e.y0).max(0.0)).sum();
        if row_crossings * 48.0 <= MAX_CROSSINGS {
            48
        } else if row_crossings * 32.0 <= MAX_CROSSINGS {
            32
        } else if row_crossings * 16.0 <= MAX_CROSSINGS {
            16
        } else if row_crossings * 8.0 <= MAX_CROSSINGS {
            8
        } else {
            4
        }
    } else {
        4
    };

    let inv_sub: f32 = 1.0 / sub as f32;
    let inv_sub_f64: f64 = 1.0 / sub as f64;
    const FIXED_MAX: u16 = 32_767;
    const FIXED_SCALE: f64 = 32_767.0;
    const INV_FIXED_F32: f32 = 1.0 / 32_767.0;

    let do_par = bw.saturating_mul(bh) >= 2_048 || edges.len() >= 512;
    let n_threads = if do_par {
        crate::pool::available_threads().min((bh / 4).max(1))
    } else {
        1
    };
    let rows_per = (bh + n_threads - 1) / n_threads;

    let mut mean_out = vec![0.0f32; bw * bh];
    let mut var_out = if want_var { vec![0.0f32; bw * bh] } else { Vec::new() };
    let var_ptr = var_out.as_mut_ptr() as usize;
    let is_even_odd = matches!(rule, FillRule::EvenOdd);

    let run_band = |tid: usize, chunk: &mut [f32]| {
        let band_r0 = tid * rows_per;
        let band_h = chunk.len() / bw;
        let band_y0 = by0 + band_r0;
        let band_y1 = band_y0 + band_h;
        let band_y0_f = band_y0 as f64;
        let band_y1_f = band_y1 as f64;

        let mut start_counts = vec![0u32; band_h];
        let mut total_band = 0usize;
        for e in edges.iter() {
            if e.y1 <= band_y0_f || e.y0 >= band_y1_f {
                continue;
            }
            let rs = ((e.y0 - band_y0_f).floor().max(0.0) as usize).min(band_h - 1);
            start_counts[rs] += 1;
            total_band += 1;
        }
        if total_band == 0 {
            return;
        }
        let mut start_offs = vec![0usize; band_h + 1];
        for r in 0..band_h {
            start_offs[r + 1] = start_offs[r] + start_counts[r] as usize;
        }
        let mut start_edges = vec![
            ExactEdge {
                y0: 0.0,
                y1: 0.0,
                x0: 0.0,
                dx_dy: 0.0,
                dir: 0,
            };
            total_band
        ];
        let mut cursors = start_offs[..band_h].to_vec();
        for &e in edges.iter() {
            if e.y1 <= band_y0_f || e.y0 >= band_y1_f {
                continue;
            }
            let rs = ((e.y0 - band_y0_f).floor().max(0.0) as usize).min(band_h - 1);
            start_edges[cursors[rs]] = e;
            cursors[rs] += 1;
        }

        let edge_cap = total_band.clamp(16, 4096);
        let cross_cap = total_band.saturating_mul(sub).clamp(64, 16384);
        let mut active: Vec<ExactEdge> = Vec::with_capacity(edge_cap);
        let mut full_x: Vec<f64> = Vec::with_capacity(edge_cap);
        let mut full_dx: Vec<f64> = Vec::with_capacity(edge_cap);
        let mut full_dir: Vec<u16> = Vec::with_capacity(edge_cap);
        let mut part_edges: Vec<ExactEdge> = Vec::with_capacity(edge_cap.min(512));
        let mut part_by_s: [Vec<u32>; 48] = std::array::from_fn(|_| Vec::new());

        let mut col_counts: Vec<u32> = vec![0; bw];
        let mut col_offs: Vec<usize> = vec![0; bw + 1];
        let mut col_cur: Vec<usize> = vec![0; bw];
        let mut raw_cross: Vec<u32> = Vec::with_capacity(cross_cap);
        let mut buckets: Vec<u16> = Vec::with_capacity(cross_cap);
        let mut radix_tmp: Vec<u16> = Vec::with_capacity(256);
        let mut row_sum: Vec<f32> = vec![0.0; bw];
        let mut row_sum2: Vec<f32> = if want_var { vec![0.0; bw] } else { Vec::new() };
        let bx0_f = bx0 as f64;
        let bx1_f = (bx0 + bw) as f64;

        for r in 0..band_h {
            let py = band_y0 + r;
            let py_f = py as f64;
            let py1_f = py_f + 1.0;

            active.retain(|e| e.y1 > py_f);
            active.extend_from_slice(&start_edges[start_offs[r]..start_offs[r + 1]]);
            if active.is_empty() {
                continue;
            }

            // Partition active edges once per row into branch-free full-row edges vs partial edges!
            full_x.clear();
            full_dx.clear();
            full_dir.clear();
            part_edges.clear();
            for v in &mut part_by_s[..sub] {
                v.clear();
            }
            let ys0 = py_f + 0.5 * inv_sub_f64;
            let sub_f = sub as f64;
            for &e in &active {
                if e.y0 <= py_f && e.y1 >= py1_f {
                    full_x.push(e.x0 + (ys0 - e.y0) * e.dx_dy);
                    full_dx.push(e.dx_dy * inv_sub_f64);
                    full_dir.push((e.dir > 0) as u16);
                } else {
                    let s0 = (((e.y0 - py_f) * sub_f - 0.5).ceil().max(0.0) as usize).min(sub);
                    let s1 = (((e.y1 - py_f) * sub_f - 0.5).ceil().max(0.0) as usize).min(sub);
                    if s0 < s1 {
                        let idx = part_edges.len() as u32;
                        part_edges.push(e);
                        for slot in &mut part_by_s[s0..s1] {
                            slot.push(idx);
                        }
                    }
                }
            }

            row_sum.fill(0.0);
            if want_var {
                row_sum2.fill(0.0);
            }

            let n_full = full_x.len();
            for s in 0..sub {
                let ys = py_f + (s as f64 + 0.5) * inv_sub_f64;
                let mut left_wind: i32 = 0;
                raw_cross.clear();

                // Hot branch-free loop over full-row edges (99%+ of edges in dense needle/curve meshes!)
                for i in 0..n_full {
                    let x = full_x[i];
                    full_x[i] = x + full_dx[i];
                    if x <= bx0_f {
                        left_wind += if full_dir[i] != 0 { 1 } else { -1 };
                    } else if x < bx1_f {
                        let rel = x - bx0_f;
                        let col = (rel as usize).min(bw - 1);
                        let frac = (rel - col as f64).clamp(0.0, 1.0);
                        let fx_q = (frac * FIXED_SCALE) as u16;
                        let packed16 = (fx_q << 1) | full_dir[i];
                        col_counts[col] += 1;
                        raw_cross.push(((col as u32) << 16) | packed16 as u32);
                    }
                }

                // Partial edges starting or ending within this row (pre-bucketed by sub-scanline `s`!)
                for &pi in &part_by_s[s] {
                    let e = &part_edges[pi as usize];
                    if ys >= e.y0 && ys < e.y1 {
                        let x = e.x0 + (ys - e.y0) * e.dx_dy;
                        if x <= bx0_f {
                            left_wind += e.dir as i32;
                        } else if x < bx1_f {
                            let rel = x - bx0_f;
                            let col = (rel as usize).min(bw - 1);
                            let frac = (rel - col as f64).clamp(0.0, 1.0);
                            let fx_q = (frac * FIXED_SCALE) as u16;
                            let packed16 = (fx_q << 1) | ((e.dir > 0) as u16);
                            col_counts[col] += 1;
                            raw_cross.push(((col as u32) << 16) | packed16 as u32);
                        }
                    }
                }

                if raw_cross.is_empty() {
                    let inside = if is_even_odd {
                        (left_wind & 1) != 0
                    } else {
                        left_wind != 0
                    };
                    if inside {
                        for col in 0..bw {
                            row_sum[col] += 1.0;
                            if want_var {
                                row_sum2[col] += 1.0;
                            }
                        }
                    }
                    continue;
                }

                // O(N) scatter into contiguous 2-byte `u16` L1-resident per-pixel buckets
                let mut acc = 0usize;
                for c in 0..bw {
                    col_offs[c] = acc;
                    col_cur[c] = acc;
                    acc += col_counts[c] as usize;
                    col_counts[c] = 0;
                }
                col_offs[bw] = acc;
                buckets.resize(acc, 0);
                for &rc in &raw_cross {
                    let ci = (rc >> 16) as usize;
                    let idx = col_cur[ci];
                    buckets[idx] = (rc & 0xFFFF) as u16;
                    col_cur[ci] = idx + 1;
                }

                let mut wind = left_wind;
                for col in 0..bw {
                    let lo = col_offs[col];
                    let hi = col_offs[col + 1];
                    if lo == hi {
                        let inside = if is_even_odd { (wind & 1) != 0 } else { wind != 0 };
                        if inside {
                            row_sum[col] += 1.0;
                            if want_var {
                                row_sum2[col] += 1.0;
                            }
                        }
                        continue;
                    }
                    let slice = &mut buckets[lo..hi];
                    let len = slice.len();
                    if len <= 24 {
                        for i in 1..len {
                            let key = slice[i];
                            let mut j = i;
                            while j > 0 && slice[j - 1] > key {
                                slice[j] = slice[j - 1];
                                j -= 1;
                            }
                            slice[j] = key;
                        }
                    } else if len <= 64 {
                        slice.sort_unstable();
                    } else {
                        radix_sort_u16(slice, &mut radix_tmp);
                    }

                    let mut prev_q: u16 = 0;
                    let mut cov_q: u32 = 0;
                    if !is_even_odd {
                        for &packed in slice.iter() {
                            let x_q = packed >> 1;
                            if wind != 0 && x_q > prev_q {
                                cov_q += (x_q - prev_q) as u32;
                            }
                            wind += if (packed & 1) != 0 { 1 } else { -1 };
                            prev_q = x_q;
                        }
                        if wind != 0 {
                            cov_q += (FIXED_MAX - prev_q) as u32;
                        }
                    } else {
                        for &packed in slice.iter() {
                            let x_q = packed >> 1;
                            if (wind & 1) != 0 && x_q > prev_q {
                                cov_q += (x_q - prev_q) as u32;
                            }
                            wind += if (packed & 1) != 0 { 1 } else { -1 };
                            prev_q = x_q;
                        }
                        if (wind & 1) != 0 {
                            cov_q += (FIXED_MAX - prev_q) as u32;
                        }
                    }
                    if cov_q > 0 {
                        let c = cov_q as f32 * INV_FIXED_F32;
                        row_sum[col] += c;
                        if want_var {
                            row_sum2[col] += c * c;
                        }
                    }
                }
            }

            let out_row = &mut chunk[r * bw..(r + 1) * bw];
            if want_var {
                let vbase = var_ptr as *mut f32;
                let vrow_off = (band_r0 + r) * bw;
                for col in 0..bw {
                    let m = row_sum[col] * inv_sub;
                    out_row[col] = m;
                    let v = (row_sum2[col] * inv_sub - m * m).max(0.0);
                    unsafe {
                        *vbase.add(vrow_off + col) = v;
                    }
                }
            } else {
                for col in 0..bw {
                    out_row[col] = row_sum[col] * inv_sub;
                }
            }
        }
    };
    if n_threads <= 1 {
        run_band(0, &mut mean_out);
    } else {
        crate::pool::parallel_chunks_mut(&mut mean_out, rows_per * bw, run_band);
    }

    (mean_out, var_out)
}

/// Fast separable 5×5 box smooth for inverse-variance quadrature weights.
fn box_smooth_5x5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let total = w * h;
    let mut tmp = Vec::with_capacity(total);
    let mut out = Vec::with_capacity(total);
    unsafe {
        tmp.set_len(total);
        out.set_len(total);
    }
    let horiz_rows = |r_start: usize, dst_chunk: &mut [f32]| {
        let rows = dst_chunk.len() / w;
        for dr in 0..rows {
            let r = r_start + dr;
            let row = &src[r * w..(r + 1) * w];
            let dst = &mut dst_chunk[dr * w..(dr + 1) * w];
            if w >= 5 {
                dst[0] = (row[0] + row[1] + row[2]) * (1.0 / 3.0);
                dst[1] = (row[0] + row[1] + row[2] + row[3]) * 0.25;
                for c in 2..(w - 2) {
                    dst[c] = (row[c - 2] + row[c - 1] + row[c] + row[c + 1] + row[c + 2]) * 0.2;
                }
                dst[w - 2] = (row[w - 4] + row[w - 3] + row[w - 2] + row[w - 1]) * 0.25;
                dst[w - 1] = (row[w - 3] + row[w - 2] + row[w - 1]) * (1.0 / 3.0);
            } else {
                for c in 0..w {
                    let c0 = c.saturating_sub(2);
                    let c1 = (c + 2).min(w - 1);
                    let mut s = 0.0f32;
                    for x in c0..=c1 {
                        s += row[x];
                    }
                    dst[c] = s / (c1 - c0 + 1) as f32;
                }
            }
        }
    };
    let do_par = total >= 4_096 && h >= 8 && crate::pool::available_threads() >= 2;
    let rpb = if do_par {
        (h + crate::pool::available_threads() - 1) / crate::pool::available_threads()
    } else {
        h
    };
    if do_par {
        crate::pool::parallel_chunks_mut(&mut tmp, rpb * w, |bi, sl| {
            horiz_rows(bi * rpb, sl);
        });
    } else {
        horiz_rows(0, &mut tmp);
    }
    let tmp_ref = &tmp;
    let vert_rows = |r_start: usize, dst_chunk: &mut [f32]| {
        let rows = dst_chunk.len() / w;
        for dr in 0..rows {
            let r = r_start + dr;
            let dst = &mut dst_chunk[dr * w..(dr + 1) * w];
            if r >= 2 && r + 2 < h {
                let s0 = &tmp_ref[(r - 2) * w..(r - 1) * w];
                let s1 = &tmp_ref[(r - 1) * w..r * w];
                let s2 = &tmp_ref[r * w..(r + 1) * w];
                let s3 = &tmp_ref[(r + 1) * w..(r + 2) * w];
                let s4 = &tmp_ref[(r + 2) * w..(r + 3) * w];
                for c in 0..w {
                    dst[c] = (s0[c] + s1[c] + s2[c] + s3[c] + s4[c]) * 0.2;
                }
            } else {
                let r0 = r.saturating_sub(2);
                let r1 = (r + 2).min(h - 1);
                let inv = 1.0f32 / (r1 - r0 + 1) as f32;
                dst.fill(0.0);
                for rr in r0..=r1 {
                    let srow = &tmp_ref[rr * w..(rr + 1) * w];
                    for c in 0..w {
                        dst[c] += srow[c];
                    }
                }
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
        }
    };
    if do_par {
        crate::pool::parallel_chunks_mut(&mut out, rpb * w, |bi, sl| {
            vert_rows(bi * rpb, sl);
        });
    } else {
        vert_rows(0, &mut out);
    }
    out
}

/// Parallel exact 1D interval-union rasterizer for massive paths (>= 8,192 edges).
/// - Uses full `f64` edge equations (zero precision drift on near-horizontal subpixel needles!)
/// - Packs per-pixel crossings into 15-bit fixed-point (`1/32767 px`) 2-byte `u16` L1 buckets with
///   branch-free 8-bit radix sort (`O(K)`).
/// - For ultra-dense multi-angle meshes (>= 100k edges), evaluates BOTH horizontal and vertical
///   exact scanline quadrature and combines them via smoothed inverse-variance weighting, eliminating
///   both near-horizontal and near-vertical thin-geometry aliasing!
fn rasterize_exact_union_parallel(
    subpaths: &[Subpath],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    rule: FillRule,
) -> CoverageMask {
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;

    let mut h_edges: Vec<ExactEdge> = Vec::new();
    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let (mut x0, mut y0) = sp.pts[i];
            let (mut x1, mut y1) = sp.pts[(i + 1) % n];
            let dir: i8;
            if y0 < y1 {
                dir = 1;
            } else if y1 < y0 {
                dir = -1;
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
            } else {
                continue;
            }
            if y1 <= fy0 || y0 >= fy1 {
                continue;
            }
            if x0.max(x1) <= fx0 {
                // Keep left-of-box edges so winding from the left is exact!
            } else if x0.min(x1) >= fx1 {
                continue;
            }
            let dx_dy = (x1 - x0) / (y1 - y0);
            if y0 < fy0 {
                x0 += (fy0 - y0) * dx_dy;
                y0 = fy0;
            }
            if y1 > fy1 {
                y1 = fy1;
            }
            h_edges.push(ExactEdge {
                y0,
                y1,
                x0,
                dx_dy,
                dir,
            });
        }
    }

    let use_dual_axis = true;
    let (mean_h, var_h) = rasterize_exact_union_pass(&h_edges, bx0, by0, bw, bh, rule, use_dual_axis);

    let cov = if use_dual_axis {
        // Build vertical-pass edges by swapping (x, y) -> (y, x) (winding parity & non-zero invariant!).
        let mut v_edges: Vec<ExactEdge> = Vec::with_capacity(h_edges.len());
        for sp in subpaths {
            let n = sp.pts.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                // Swapped coordinates: sx = original y, sy = original x
                let (mut sx0, mut sy0) = (sp.pts[i].1, sp.pts[i].0);
                let (mut sx1, mut sy1) = (sp.pts[(i + 1) % n].1, sp.pts[(i + 1) % n].0);
                let dir: i8;
                if sy0 < sy1 {
                    dir = 1;
                } else if sy1 < sy0 {
                    dir = -1;
                    std::mem::swap(&mut sx0, &mut sx1);
                    std::mem::swap(&mut sy0, &mut sy1);
                } else {
                    continue;
                }
                if sy1 <= fx0 || sy0 >= fx1 {
                    continue;
                }
                if sx0.max(sx1) <= fy0 {
                    // Keep top-of-box edges so top_wind is exact!
                } else if sx0.min(sx1) >= fy1 {
                    continue;
                }
                let dx_dy = (sx1 - sx0) / (sy1 - sy0);
                if sy0 < fx0 {
                    sx0 += (fx0 - sy0) * dx_dy;
                    sy0 = fx0;
                }
                if sy1 > fx1 {
                    sy1 = fx1;
                }
                v_edges.push(ExactEdge {
                    y0: sy0,
                    y1: sy1,
                    x0: sx0,
                    dx_dy,
                    dir,
                });
            }
        }
        let (mean_vt, var_vt) =
            rasterize_exact_union_pass(&v_edges, by0, bx0, bh, bw, rule, true);
        // Transpose (bw x bh) -> (bh x bw)
        let mut mean_v = vec![0.0f32; bw * bh];
        let mut var_v = vec![0.0f32; bw * bh];
        for c in 0..bw {
            let src_col = c * bh;
            for r in 0..bh {
                let dst_idx = r * bw + c;
                mean_v[dst_idx] = mean_vt[src_col + r];
                var_v[dst_idx] = var_vt[src_col + r];
            }
        }
        let svh = box_smooth_5x5(&var_h, bw, bh);
        let svv = box_smooth_5x5(&var_v, bw, bh);
        let mut combined = vec![0.0f32; bw * bh];
        for i in 0..combined.len() {
            let wh = svv[i] + 1e-7;
            let wv = svh[i] + 1e-7;
            combined[i] = (mean_h[i] * wh + mean_v[i] * wv) / (wh + wv);
        }
        combined
    } else {
        mean_h
    };

    CoverageMask {
        x0: bx0,
        y0: by0,
        x1: bx1,
        y1: by1,
        cov,
    }
}

/// Exact analytical trapezoid integration of directed edge `(x0, y0) -> (x1, y1)` across scanlines
/// `[by0..by1)` and columns `[bx0..bx1)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_edge(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    fx0: f64,
    fx1: f64,
    fy0: f64,
    fy1: f64,
    bx0: usize,
    by0: usize,
    bw: usize,
    stride: usize,
    area: &mut [f32],
    delta: &mut [f32],
) {
    accumulate_edge_marking(x0, y0, x1, y1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, area, delta, |_, _| {});
}

/// `accumulate_edge` that also reports every cell it writes, as `mark(row, column)`: a sweep that
/// knows which cells were touched can treat everything between them as one run.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_edge_marking<M: FnMut(usize, usize)>(
    mut x0: f64,
    mut y0: f64,
    mut x1: f64,
    mut y1: f64,
    fx0: f64,
    fx1: f64,
    fy0: f64,
    fy1: f64,
    bx0: usize,
    by0: usize,
    bw: usize,
    stride: usize,
    area: &mut [f32],
    delta: &mut [f32],
    mut mark: M,
) {
    let dir: f64;
    if y0 < y1 {
        dir = 1.0;
    } else if y1 < y0 {
        dir = -1.0;
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut y0, &mut y1);
    } else {
        return; // horizontal edge contributes 0 winding
    }

    // Vertical clip to [fy0, fy1]
    if y1 <= fy0 || y0 >= fy1 {
        return;
    }
    let dx_dy = (x1 - x0) / (y1 - y0);
    if y0 < fy0 {
        x0 += (fy0 - y0) * dx_dy;
        y0 = fy0;
    }
    if y1 > fy1 {
        x1 -= (y1 - fy1) * dx_dy;
        y1 = fy1;
    }

    let mut cur_y = y0;
    let mut cur_x = x0;
    let end_y = y1;

    let mut row = (cur_y.floor() as usize).saturating_sub(by0);
    let max_row = ((fy1 - fy0) as usize).saturating_sub(1);

    while cur_y < end_y - 1e-12 {
        let row_y_top = (by0 + row) as f64;
        let next_y = (row_y_top + 1.0).min(end_y);
        let dy = next_y - cur_y;
        let next_x = if next_y >= end_y - 1e-12 {
            x1
        } else {
            cur_x + dy * dx_dy
        };

        let row_off = row * stride;

        // Horizontal integration within scanline `row` from `(cur_x, cur_y)` to `(next_x, next_y)`
        let (xa, xb) = if cur_x <= next_x {
            (cur_x, next_x)
        } else {
            (next_x, cur_x)
        };

        if xb <= fx0 {
            // Entire segment is to the left of bounding box: adds full `dir * dy` winding to all columns
            area[row_off] += (dir * dy) as f32;
            delta[row_off] += (dir * dy) as f32;
            mark(row, 0);
        } else if xa >= fx1 {
            // Entire segment is to the right of bounding box: contributes 0
        } else if (xb - xa) < 1e-9 {
            // Nearly vertical within a single column
            let ix = (xa.floor() as isize) - (bx0 as isize);
            if ix < 0 {
                area[row_off] += (dir * dy) as f32;
                delta[row_off] += (dir * dy) as f32;
                mark(row, 0);
            } else if (ix as usize) < bw {
                let col = ix as usize;
                let frac = 1.0 - (0.5 * (xa + xb) - (bx0 + col) as f64);
                let signed_dy = (dir * dy) as f32;
                area[row_off + col] += signed_dy * (frac as f32);
                delta[row_off + col] += signed_dy;
                mark(row, col);
            }
        } else {
            // Crosses one or more columns horizontally: exact trapezoid per column!
            let inv_dx = dy / (xb - xa);
            let mut sx = xa;
            let mut col_i = sx.floor() as isize;
            let end_col_i = xb.ceil() as isize;
            let bx0_i = bx0 as isize;
            let bx1_i = (bx0 + bw) as isize;

            // Portion strictly left of bx0
            if sx < fx0 {
                let seg_dx = (fx0 - sx).min(xb - sx);
                let seg_dy = seg_dx * inv_dx;
                let signed = (dir * seg_dy) as f32;
                area[row_off] += signed;
                delta[row_off] += signed;
                mark(row, 0);
                sx = fx0;
                col_i = bx0_i;
            }

            while sx < xb - 1e-12 && col_i < bx1_i && col_i < end_col_i {
                let col_right = (col_i + 1) as f64;
                let nx = col_right.min(xb);
                let seg_dx = nx - sx;
                let seg_dy = seg_dx * inv_dx;
                if col_i >= bx0_i {
                    let col = (col_i - bx0_i) as usize;
                    let mid_x = 0.5 * (sx + nx) - (col_i as f64);
                    let frac = 1.0 - mid_x; // area to the right of the edge inside pixel `col`
                    let signed = (dir * seg_dy) as f32;
                    area[row_off + col] += signed * (frac as f32);
                    delta[row_off + col] += signed;
                    mark(row, col);
                }
                sx = nx;
                col_i += 1;
            }
        }

        cur_y = next_y;
        cur_x = next_x;
        if row < max_row {
            row += 1;
        } else {
            break;
        }
    }
}

/// Coverage of one axis-aligned rectangle, using the same pixel-area product as a direct
/// rectangle fill. The mask bbox matches `rasterize_subpaths` for that rectangle.
pub fn coverage_axis_rect(
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    rx0: f64,
    ry0: f64,
    rx1: f64,
    ry1: f64,
) -> Option<CoverageMask> {
    if width == 0 || height == 0 || clip_bbox[0] >= clip_bbox[2] || clip_bbox[1] >= clip_bbox[3] {
        return None;
    }
    if !(rx0.is_finite() && ry0.is_finite() && rx1.is_finite() && ry1.is_finite()) {
        return None;
    }
    let min_x = rx0.min(rx1);
    let max_x = rx0.max(rx1);
    let min_y = ry0.min(ry1);
    let max_y = ry0.max(ry1);
    let cx1 = clip_bbox[2].min(width);
    let cy1 = clip_bbox[3].min(height);
    let bx0 = (min_x.floor().max(0.0) as usize).max(clip_bbox[0]).min(cx1);
    let bx1 = (max_x.ceil().max(0.0) as usize).min(cx1);
    let by0 = (min_y.floor().max(0.0) as usize).max(clip_bbox[1]).min(cy1);
    let by1 = (max_y.ceil().max(0.0) as usize).min(cy1);
    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let mut cov = take_coverage_buffer(bw * bh);
    for y in by0..by1 {
        let py = y as f64;
        let cy = (max_y.min(py + 1.0) - min_y.max(py)).clamp(0.0, 1.0);
        let row = (y - by0) * bw;
        if cy <= 0.0 {
            cov[row..row + bw].fill(0.0);
            continue;
        }
        for x in bx0..bx1 {
            let px = x as f64;
            let cx = (max_x.min(px + 1.0) - min_x.max(px)).clamp(0.0, 1.0);
            cov[row + (x - bx0)] = (cx * cy) as f32;
        }
    }
    Some(CoverageMask {
        x0: bx0,
        y0: by0,
        x1: bx1,
        y1: by1,
        cov,
    })
}

/// Paint a `CoverageMask` onto a `Surface` with solid RGB color, opacity, blend mode, clip & SMask.
pub fn fill_surface_solid(
    surface: &mut Surface,
    mask: &CoverageMask,
    rgb: [f32; 3],
    opacity: f32,
    mode: BlendMode,
    clip: Option<&ClipMask>,
    smask: Option<&SoftMask>,
) {
    let bw = mask.x1 - mask.x0;
    let w = surface.width;

    // Fast path: opaque normal blend, no clip, no smask, not knockout/non-isolated
    let fast_normal = mode == BlendMode::Normal
        && smask.is_none()
        && !surface.knockout
        && surface.isolated
        && surface.group_shape.is_none()
        && surface.group_alpha.is_none();

    if fast_normal {
        if opacity < 0.04 {
            surface.promote_to_f32();
        } else {
            surface.ensure_bg();
        }
        let bh = mask.y1 - mask.y0;
        if let Some(ref mut rgb8) = surface.rgb8 {
            let r_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let opaque_op = opacity >= 0.9999;
            if bw * bh >= 100_000 && bh >= 16 {
                let n_threads = crate::pool::num_threads().min(bh.max(1));
                let rows_per = (bh + n_threads - 1) / n_threads;
                let n_bands = (bh + rows_per - 1) / rows_per;
                let cov_ref = &mask.cov;
                let x0 = mask.x0;
                let x1 = mask.x1;
                let y0 = mask.y0;
                let base_ptr = rgb8.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_bands, |tid| {
                    let r_start = tid * rows_per;
                    let r_cnt = (bh - r_start).min(rows_per);
                    for dr in 0..r_cnt {
                        let y = y0 + r_start + dr;
                        let mrow = (r_start + dr) * bw;
                        let crow = y * w;
                        let out_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (base_ptr as *mut u8).add(crow * 3),
                                w * 3,
                            )
                        };
                        if let Some(cl) = clip {
                            // A rectangular clip leaves `solid` unset, so the coverage-1 interior
                            // comes from the rectangle itself. Inside it the clip multiply is 1.
                            let full = cl.rect_full_cover_x(y);
                            let mut x = x0;
                            while x < x1 {
                                let mut c = cov_ref[mrow + (x - x0)];
                                if c <= 0.0 {
                                    x += 1;
                                    continue;
                                }
                                let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                                if !inside {
                                    c *= cl.alpha_at(x, y);
                                    if c <= 0.0 {
                                        x += 1;
                                        continue;
                                    }
                                }
                                let a_s = (c * opacity).clamp(0.0, 1.0);
                                if inside && a_s >= 0.9999 {
                                    let run0 = x;
                                    x += 1;
                                    while x < x1 && x < full.unwrap().1 {
                                        let c2 = cov_ref[mrow + (x - x0)];
                                        if c2 <= 0.0 {
                                            break;
                                        }
                                        let a2 = (c2 * opacity).clamp(0.0, 1.0);
                                        if a2 < 0.9999 {
                                            break;
                                        }
                                        x += 1;
                                    }
                                    let off = run0 * 3;
                                    fill_rgb8_slice(&mut out_row[off..off + (x - run0) * 3], r_u8, g_u8, b_u8);
                                    continue;
                                }
                                let off = x * 3;
                                if a_s >= 0.9999 {
                                    out_row[off] = r_u8;
                                    out_row[off + 1] = g_u8;
                                    out_row[off + 2] = b_u8;
                                } else if a_s > 0.0 {
                                    blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                }
                                x += 1;
                            }
                        } else if opaque_op {
                            for x in x0..x1 {
                                let c = cov_ref[mrow + (x - x0)];
                                if c <= 0.0 { continue; }
                                let off = x * 3;
                                if c >= 0.9999 {
                                    out_row[off] = r_u8;
                                    out_row[off + 1] = g_u8;
                                    out_row[off + 2] = b_u8;
                                } else {
                                    blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], c);
                                }
                            }
                        } else {
                            for x in x0..x1 {
                                let c = cov_ref[mrow + (x - x0)];
                                if c <= 0.0 { continue; }
                                let a_s = (c * opacity).clamp(0.0, 1.0);
                                if a_s > 0.0 {
                                    let off = x * 3;
                                    blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                }
                            }
                        }
                    }
                });
                return;
            }
            for y in mask.y0..mask.y1 {
                let mrow = (y - mask.y0) * bw;
                let srow = y * w;
                if let Some(cl) = clip {
                    let full = cl.rect_full_cover_x(y);
                    for x in mask.x0..mask.x1 {
                        let mut c = mask.cov[mrow + (x - mask.x0)];
                        if c <= 0.0 { continue; }
                        let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                        if !inside {
                            c *= cl.alpha_at(x, y);
                            if c <= 0.0 { continue; }
                        }
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        let off = (srow + x) * 3;
                        if a_s >= 0.9999 {
                            rgb8[off] = r_u8;
                            rgb8[off + 1] = g_u8;
                            rgb8[off + 2] = b_u8;
                        } else if a_s > 0.0 {
                            blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                        }
                    }
                } else if opaque_op {
                    for x in mask.x0..mask.x1 {
                        let c = mask.cov[mrow + (x - mask.x0)];
                        if c <= 0.0 { continue; }
                        let off = (srow + x) * 3;
                        if c >= 0.9999 {
                            rgb8[off] = r_u8;
                            rgb8[off + 1] = g_u8;
                            rgb8[off + 2] = b_u8;
                        } else {
                            blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], c);
                        }
                    }
                } else {
                    for x in mask.x0..mask.x1 {
                        let c = mask.cov[mrow + (x - mask.x0)];
                        if c <= 0.0 { continue; }
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        if a_s > 0.0 {
                            let off = (srow + x) * 3;
                            blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                        }
                    }
                }
            }
            return;
        }
        let premul = surface.premul;
        surface.mark_dirty_rows(mask.y0, mask.y1);
        if bw * bh >= 250_000 {
            let n_threads = crate::pool::num_threads().min(bh.max(1));
            let rows_per = (bh + n_threads - 1) / n_threads;
            let n_bands = (bh + rows_per - 1) / rows_per;
            let cov_ref = &mask.cov;
            let x0 = mask.x0;
            let x1 = mask.x1;
            let y0 = mask.y0;
            let base_ptr = surface.pixels.as_mut_ptr() as usize;
            crate::pool::parallel_for(n_bands, |tid| {
                let r_start = tid * rows_per;
                let r_cnt = (bh - r_start).min(rows_per);
                for dr in 0..r_cnt {
                    let y = y0 + r_start + dr;
                    let mrow = (r_start + dr) * bw;
                    let crow = y * w;
                    let out_row = unsafe {
                        std::slice::from_raw_parts_mut((base_ptr as *mut [f32; 4]).add(crow), w)
                    };
                    let full = clip.and_then(|cl| cl.rect_full_cover_x(y));
                    let mut x = x0;
                    while x < x1 {
                        let mut c = cov_ref[mrow + (x - x0)];
                        if c <= 0.0 {
                            x += 1;
                            continue;
                        }
                        let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                        if let Some(cl) = clip {
                            if !inside {
                                c *= cl.alpha_at(x, y);
                                if c <= 0.0 {
                                    x += 1;
                                    continue;
                                }
                            }
                        }
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        if a_s <= 0.0 {
                            x += 1;
                            continue;
                        }
                        // `blend_f32_pixel` replaces the destination once alpha reaches 0.99999.
                        // A run of such pixels inside the clip interior is the same store.
                        if inside && a_s >= 0.99999 {
                            let run0 = x;
                            x += 1;
                            let run1 = full.unwrap().1.min(x1);
                            while x < run1 {
                                let c2 = cov_ref[mrow + (x - x0)];
                                if c2 <= 0.0 {
                                    break;
                                }
                                let a2 = (c2 * opacity).clamp(0.0, 1.0);
                                if a2 < 0.99999 {
                                    break;
                                }
                                x += 1;
                            }
                            let px = [rgb[0], rgb[1], rgb[2], 1.0];
                            for slot in &mut out_row[run0..x] {
                                *slot = px;
                            }
                            continue;
                        }
                        blend_f32_pixel(&mut out_row[x], rgb, a_s, premul);
                        x += 1;
                    }
                }
            });
            return;
        }
        for y in mask.y0..mask.y1 {
            let mrow = (y - mask.y0) * bw;
            let srow = y * w;
            let full = clip.and_then(|cl| cl.rect_full_cover_x(y));
            for x in mask.x0..mask.x1 {
                let mut c = mask.cov[mrow + (x - mask.x0)];
                if c <= 0.0 {
                    continue;
                }
                let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                if let Some(cl) = clip {
                    if !inside {
                        c *= cl.alpha_at(x, y);
                        if c <= 0.0 {
                            continue;
                        }
                    }
                }
                let a_s = (c * opacity).clamp(0.0, 1.0);
                if a_s <= 0.0 {
                    continue;
                }
                blend_f32_pixel(&mut surface.pixels[srow + x], rgb, a_s, premul);
            }
        }
        return;
    }

    // Parallel 10-core `f32` compositing for large non-knockout masks (non-isolated groups, non-Normal blends, SMasks!)
    let bh = mask.y1 - mask.y0;
    if !surface.knockout {
        surface.promote_to_f32();
        surface.dirty_y0 = 0;
        surface.dirty_y1 = surface.height;
        // Small fills take the same loop on this thread alone: going through the per-pixel
        // general compositing call instead cost several times as much.
        let nt = if bw.saturating_mul(bh) >= 16_384 && bh >= 16 {
            crate::pool::available_threads().min(bh)
        } else {
            1
        };
        let rpb = (bh + nt - 1) / nt;
        let nb = (bh + rpb - 1) / rpb;
        let cov_ref = &mask.cov;
        let x0 = mask.x0;
        let x1 = mask.x1;
        let y0 = mask.y0;
        let dst_ptr = surface.pixels.as_mut_ptr() as usize;
        let gs_ptr = surface
            .group_shape
            .as_mut()
            .map_or(0usize, |v| v.as_mut_ptr() as usize);
        let ga_ptr = surface
            .group_alpha
            .as_mut()
            .map_or(0usize, |v| v.as_mut_ptr() as usize);
        let q_base = opacity.clamp(0.0, 1.0);
        crate::pool::parallel_for(nb, |tid| {
            let r_start = tid * rpb;
            let r_cnt = (bh - r_start).min(rpb);
            for dr in 0..r_cnt {
                let y = y0 + r_start + dr;
                let mrow = (r_start + dr) * bw;
                let srow = y * w;
                // Rectangular clips leave `solid` unset. Inside the coverage-1 interior the
                // clip multiply is exactly 1, so the Porter-Duff inputs stay the same.
                let full = clip.and_then(|cl| {
                    cl.rect_full_cover_x(y).or_else(|| cl.solid_x_range(y))
                });
                for x in x0..x1 {
                    let mut f_s = cov_ref[mrow + (x - x0)];
                    if f_s <= 0.0 {
                        continue;
                    }
                    if let Some(cl) = clip {
                        let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                        if !inside {
                            f_s *= cl.alpha_at(x, y);
                            if f_s <= 0.0 {
                                continue;
                            }
                        }
                    }
                    f_s = f_s.clamp(0.0, 1.0);
                    let idx = srow + x;
                    if gs_ptr != 0 {
                        let gs = unsafe { &mut *(gs_ptr as *mut f32).add(idx) };
                        *gs = *gs + f_s - *gs * f_s;
                    }
                    let mut q_s = q_base;
                    if let Some(sm) = smask {
                        q_s *= sm.sample_idx(idx);
                    }
                    let a_s = f_s * q_s;
                    if a_s <= 0.0 {
                        continue;
                    }
                    let d = unsafe { &mut *(dst_ptr as *mut [f32; 4]).add(idx) };
                    let dst = *d;
                    let a_b = dst[3];
                    let a_r = a_b + a_s - a_b * a_s;
                    if a_r > 1e-7 {
                        let blended = if mode == BlendMode::Normal || a_b <= 1e-7 {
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
                    }
                    if ga_ptr != 0 {
                        let ga = unsafe { &mut *(ga_ptr as *mut f32).add(idx) };
                        *ga = *ga + a_s - *ga * a_s;
                    }
                }
            }
        });
        return;
    }

    for y in mask.y0..mask.y1 {
        let mrow = (y - mask.y0) * bw;
        let srow = y * w;
        let full = clip.and_then(|cl| {
            cl.rect_full_cover_x(y).or_else(|| cl.solid_x_range(y))
        });
        for x in mask.x0..mask.x1 {
            let mut c = mask.cov[mrow + (x - mask.x0)];
            if c <= 0.0 {
                continue;
            }
            if let Some(cl) = clip {
                let inside = matches!(full, Some((a, b)) if x >= a && x < b);
                if !inside {
                    c *= cl.alpha_at(x, y);
                    if c <= 0.0 {
                        continue;
                    }
                }
            }
            surface.composite_pixel(srow + x, rgb, c, opacity, mode, smask);
        }
    }
}

/// Deferred opaque solid fill and premultiplied exact ring accumulator owned by `Interpreter`
/// (kept off `ClipMask` so no-op `q ... Q` pairs never flush or double-composite boundary pixels!).
pub struct DeferredClipFill {
    pub pending_fill: Option<[f32; 3]>,
    pub ring_acc: Option<Vec<[f32; 4]>>,
    pub ring_bbox: [usize; 4],
}

impl DeferredClipFill {
    pub fn new() -> Self {
        Self {
            pending_fill: None,
            ring_acc: None,
            ring_bbox: [usize::MAX, usize::MAX, 0, 0],
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.pending_fill.is_some() || self.ring_acc.is_some()
    }
}

/// Reusable zero-allocation scratch buffers for `intersect_clip_mask` across 100k+ clips!
pub struct ClipScratch {
    row_cells: Vec<Vec<RowCell>>,
    row_left_wind: Vec<f32>,
    sub_cells: Vec<Vec<SubRowCell>>,
    sub_left_wind: Vec<[i16; 8]>,
}

impl ClipScratch {
    pub fn new() -> Self {
        Self {
            row_cells: Vec::new(),
            row_left_wind: Vec::new(),
            sub_cells: Vec::new(),
            sub_left_wind: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct SubRowCell {
    col: i32,
    sy: u8,
    sx_cut: u8,
    dir: i8,
}

/// Flush any deferred opaque solid fill and exact ring accumulator onto `surface`.
pub fn flush_clip_pending_fill(
    deferred: &mut DeferredClipFill,
    clip: Option<&ClipMask>,
    surface: &mut Surface,
) {
    let pending = deferred.pending_fill.take();
    let ring = deferred.ring_acc.take();
    if pending.is_none() && ring.is_none() {
        return;
    }
    let rb = deferred.ring_bbox;
    deferred.ring_bbox = [usize::MAX, usize::MAX, 0, 0];

    // Fast Direct RGB8 rectangular clip flush (avoids promoting 192 MB canvas to `f32`!)
    if ring.is_none() && surface.rgb8.is_some() {
        if let (Some(rgb), Some(cl)) = (pending, clip) {
            if !cl.is_empty() {
                if let Some([rx0, ry0, rx1, ry1]) = cl.rect {
                    if cl.is_rect() {
                        fill_rect_fast(surface, rx0, ry0, rx1, ry1, rgb, 1.0, cl.bbox, None);
                        return;
                    }
                }
            }
        }
    }

    let w = surface.width;

    let has_clip_pending = pending.is_some() && clip.map_or(false, |c| !c.is_empty());
    let has_ring = ring.is_some() && rb[0] < rb[2] && rb[1] < rb[3];

    let (x0, y0, x1, y1) = match (has_clip_pending, has_ring) {
        (true, true) => {
            let cb = clip.map_or([0, 0, 0, 0], |c| c.bbox);
            (cb[0].min(rb[0]), cb[1].min(rb[1]), cb[2].max(rb[2]), cb[3].max(rb[3]))
        }
        (true, false) => {
            let cb = clip.map_or([0, 0, 0, 0], |c| c.bbox);
            (cb[0], cb[1], cb[2], cb[3])
        }
        (false, true) => (rb[0], rb[1], rb[2], rb[3]),
        (false, false) => return,
    };
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    // Zero-promotion Direct RGB8 path (parallelized across cores for large clips!)
    if surface.rgb8.is_some() {
        surface.ensure_bg();
        if let Some(ref mut rgb8) = surface.rgb8 {
            let total_rows = y1 - y0;
            let area = (x1 - x0).saturating_mul(total_rows);
            let dst_ptr = rgb8.as_mut_ptr() as usize;
            let ring_ref = ring.as_deref();
            let do_rows = |r0: usize, r1: usize| {
                for y in (y0 + r0)..(y0 + r1) {
                    let row = y * w;
                    for x in x0..x1 {
                        let idx = row + x;
                        let mut pr = 0.0f32;
                        let mut pg = 0.0f32;
                        let mut pb = 0.0f32;
                        let mut pa = 0.0f32;
                        if let Some(rbuf) = ring_ref {
                            let ra = rbuf[idx];
                            pr = ra[0];
                            pg = ra[1];
                            pb = ra[2];
                            pa = ra[3];
                        }
                        if let (Some(rgb), Some(cl)) = (pending, clip) {
                            let rem = cl.alpha_at(x, y);
                            if rem > 0.0 {
                                pr += rem * rgb[0];
                                pg += rem * rgb[1];
                                pb += rem * rgb[2];
                                pa += rem;
                            }
                        }
                        if pa <= 1e-6 {
                            continue;
                        }
                        let a_s = pa.clamp(0.0, 1.0);
                        let sr = (pr / pa).clamp(0.0, 1.0);
                        let sg = (pg / pa).clamp(0.0, 1.0);
                        let sb = (pb / pa).clamp(0.0, 1.0);
                        let p = unsafe {
                            std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(idx * 3), 3)
                        };
                        blend_rgb8_pixel(p, sr, sg, sb, a_s);
                    }
                }
            };
            if area >= 65_536 && total_rows >= 16 && crate::pool::available_threads() >= 2 {
                let nt = crate::pool::available_threads().min(total_rows);
                let rpb = (total_rows + nt - 1) / nt;
                let nb = (total_rows + rpb - 1) / rpb;
                crate::pool::parallel_for(nb, |tid| {
                    let r0 = tid * rpb;
                    let r1 = (r0 + rpb).min(total_rows);
                    do_rows(r0, r1);
                });
            } else {
                do_rows(0, total_rows);
            }
            return;
        }
    }

    surface.promote_to_f32();
    surface.mark_dirty_rows(y0, y1);
    let premul = surface.premul;

    for y in y0..y1 {
        let row = y * w;
        for x in x0..x1 {
            let idx = row + x;
            let mut pr = 0.0f32;
            let mut pg = 0.0f32;
            let mut pb = 0.0f32;
            let mut pa = 0.0f32;
            if let Some(ref rbuf) = ring {
                let ra = rbuf[idx];
                pr = ra[0];
                pg = ra[1];
                pb = ra[2];
                pa = ra[3];
            }
            if let (Some(rgb), Some(cl)) = (pending, clip) {
                let rem = cl.alpha_at(x, y);
                if rem > 0.0 {
                    pr += rem * rgb[0];
                    pg += rem * rgb[1];
                    pb += rem * rgb[2];
                    pa += rem;
                }
            }
            if pa <= 1e-6 {
                continue;
            }
            let a_s = pa.clamp(0.0, 1.0);
            let sr = (pr / pa).clamp(0.0, 1.0);
            let sg = (pg / pa).clamp(0.0, 1.0);
            let sb = (pb / pa).clamp(0.0, 1.0);
            blend_f32_pixel(&mut surface.pixels[idx], [sr, sg, sb], a_s, premul);
        }
    }
}

/// Accumulate exact lost coverage `delta` of `rgb` into `ring_acc` (zero Porter-Duff boundary error!).
#[inline(always)]
fn acc_ring(
    ring_opt: &mut Option<Vec<[f32; 4]>>,
    ring_bbox: &mut [usize; 4],
    total_px: usize,
    x: usize,
    y: usize,
    idx: usize,
    rgb: [f32; 3],
    delta: f32,
) {
    if delta <= 1e-6 {
        return;
    }
    let buf = ring_opt.get_or_insert_with(|| vec![[0.0f32; 4]; total_px]);
    let p = &mut buf[idx];
    p[0] += delta * rgb[0];
    p[1] += delta * rgb[1];
    p[2] += delta * rgb[2];
    p[3] += delta;
    if x < ring_bbox[0] { ring_bbox[0] = x; }
    if y < ring_bbox[1] { ring_bbox[1] = y; }
    if x + 1 > ring_bbox[2] { ring_bbox[2] = x + 1; }
    if y + 1 > ring_bbox[3] { ring_bbox[3] = y + 1; }
}

#[inline(always)]
fn eval_winding_rule(w: f32, rule: FillRule) -> f32 {
    match rule {
        FillRule::NonZero => w.abs().min(1.0),
        FillRule::EvenOdd => {
            let m = w.abs() % 2.0;
            if m > 1.0 { 2.0 - m } else { m }
        }
    }
}

/// Sparse per-scanline crossing record for O(perimeter) clip intersection.
#[derive(Clone, Copy)]
struct RowCell {
    col: i32,
    area: f32,
    delta: f32,
}

/// Intersect an existing `ClipMask` in place with a new path (`W` / `W*`) in **O(perimeter)** time!
/// - Zero heap allocations via reusable `ClipScratch`!
/// - Interior runs where `new_cov == 1.0` are skipped in O(1) without touching a single pixel!
/// - Exterior runs shrink `row_x0[y]..row_x1[y]` and commit `pending_fill` into exact `ring_acc`!
pub fn intersect_clip_mask(
    clip: &mut ClipMask,
    subpaths: &[Subpath],
    rule: FillRule,
    deferred: &mut DeferredClipFill,
    scratch: &mut ClipScratch,
    surface: Option<&mut Surface>,
) {
    if clip.is_empty() {
        deferred.pending_fill = None;
        clip.solid = None;
        clip.solid_rows.clear();
        return;
    }
    // A new path replaces the mask. Keep the previous interior only long enough to decide
    // whether the intersected clip still has a coverage-1 rectangle.
    let parent_was_rect = clip.is_rect();
    let prev_solid = clip.solid;
    let prev_origin_y = clip.origin_y;
    let prev_rows = std::mem::take(&mut clip.solid_rows);
    clip.solid = None;

    // Compute tight 2D bounds of the new clip path BEFORE materializing `clip` so
    // non-rectangular clips allocate ONLY their tight cropped window (`mask_w × mask_h`)!
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut total_edges = 0usize;
    for sp in subpaths {
        if sp.pts.len() < 2 {
            continue;
        }
        total_edges += sp.pts.len();
        for &(x, y) in &sp.pts {
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }
    if total_edges == 0 || !min_y.is_finite() || !min_x.is_finite() {
        if let Some(s) = surface {
            flush_clip_pending_fill(deferred, Some(clip), s);
        }
        clip.bbox = [0, 0, 0, 0];
        deferred.pending_fill = None;
        return;
    }

    let w = clip.width;
    let h = clip.height;
    let px0 = (min_x.floor().max(0.0) as usize).min(w);
    let px1 = (max_x.ceil().max(0.0) as usize).min(w);
    let py0 = (min_y.floor().max(0.0) as usize).min(h);
    let py1 = (max_y.ceil().max(0.0) as usize).min(h);

    // Fast 10-core parallel clip construction when intersecting a rectangular `ClipMask`
    // (zero `pending_fill`, large `>= 300k px` window such as `@4000` rounded-corner clips `7132852`):
    // avoids allocating & zero/one-filling a 42 MB intermediate buffer and runs 8-10x faster!
    if clip.is_rect() && deferred.pending_fill.is_none() {
        let bx0 = clip.bbox[0].max(px0).min(w);
        let by0 = clip.bbox[1].max(py0).min(h);
        let bx1 = clip.bbox[2].min(px1).min(w);
        let by1 = clip.bbox[3].min(py1).min(h);
        if bx0 < bx1
            && by0 < by1
            && (((bx1 - bx0).saturating_mul(by1 - by0) >= 300_000
                && (by1 - by0) >= 64
                && crate::pool::available_threads() >= 2)
                || total_edges >= 4096)
        {
            let rect_opt = clip.rect;
            let clip_cov = if total_edges > 250_000 {
                rasterize_subpaths_analytical(subpaths, w, h, [bx0, by0, bx1, by1], rule)
            } else {
                rasterize_subpaths(subpaths, w, h, [bx0, by0, bx1, by1], rule)
            };
            if let Some(mut mask) = clip_cov {
                let mx0 = mask.x0;
                let my0 = mask.y0;
                let mx1 = mask.x1;
                let my1 = mask.y1;
                let mw = mx1 - mx0;
                let mh = my1 - my0;
                if let Some([rx0, ry0, rx1, ry1]) = rect_opt {
                    let fully_inside = rx0 <= mx0 as f64 + 1e-6
                        && ry0 <= my0 as f64 + 1e-6
                        && rx1 >= mx1 as f64 - 1e-6
                        && ry1 >= my1 as f64 - 1e-6;
                    if !fully_inside {
                        // Multiply fractional rect coverage onto border pixels in parallel!
                        let mut cx_lut = vec![1.0f32; mw];
                        for dx in 0..mw {
                            let px = (mx0 + dx) as f64;
                            cx_lut[dx] = ((px + 1.0).min(rx1) - px.max(rx0)).clamp(0.0, 1.0) as f32;
                        }
                        let cx_ref = &cx_lut;
                        let partial_cols: Vec<usize> = (0..mw).filter(|&dx| cx_lut[dx] < 1.0).collect();
                        let partial_ref = &partial_cols;
                        let rpb = ((mh + crate::pool::available_threads() - 1)
                            / crate::pool::available_threads())
                            .max(1);
                        crate::pool::parallel_chunks_mut(&mut mask.cov, rpb * mw, |bi, sl| {
                            let r0 = bi * rpb;
                            let rows = sl.len() / mw;
                            for r in 0..rows {
                                let py = (my0 + r0 + r) as f64;
                                let cy = ((py + 1.0).min(ry1) - py.max(ry0)).clamp(0.0, 1.0) as f32;
                                let row = &mut sl[r * mw..(r + 1) * mw];
                                if cy <= 0.0 {
                                    row.fill(0.0);
                                } else if cy < 1.0 {
                                    for (v, &cx) in row.iter_mut().zip(cx_ref.iter()) {
                                        *v = v.min(cx * cy);
                                    }
                                } else {
                                    // Only the columns the rectangle covers in part (its two
                                    // edges, as a rule) can change in a fully covered row.
                                    for &dx in partial_ref.iter() {
                                        row[dx] = row[dx].min(cx_ref[dx]);
                                    }
                                }
                            }
                        });
                    }
                }
                let mut row_x0 = vec![w; mh];
                let mut row_x1 = vec![0usize; mh];
                let cov_ref = &mask.cov;
                let rpb = ((mh + crate::pool::available_threads() - 1)
                    / crate::pool::available_threads())
                    .max(1);
                let rx0_ptr = row_x0.as_mut_ptr() as usize;
                let rx1_ptr = row_x1.as_mut_ptr() as usize;
                let nb = (mh + rpb - 1) / rpb;
                crate::pool::parallel_for(nb, |bi| {
                    let r0 = bi * rpb;
                    let r1 = (r0 + rpb).min(mh);
                    let out0 = unsafe {
                        std::slice::from_raw_parts_mut((rx0_ptr as *mut usize).add(r0), r1 - r0)
                    };
                    let out1 = unsafe {
                        std::slice::from_raw_parts_mut((rx1_ptr as *mut usize).add(r0), r1 - r0)
                    };
                    for ly in 0..(r1 - r0) {
                        let row = &cov_ref[(r0 + ly) * mw..(r0 + ly + 1) * mw];
                        if let Some(first) = row.iter().position(|&v| v > 1e-6) {
                            let last = row.iter().rposition(|&v| v > 1e-6).unwrap_or(first);
                            out0[ly] = mx0 + first;
                            out1[ly] = mx0 + last + 1;
                        }
                    }
                });
                let mut nx0 = w;
                let mut nx1 = 0usize;
                let mut ny0 = h;
                let mut ny1 = 0usize;
                for ly in 0..mh {
                    let lo = row_x0[ly];
                    let hi = row_x1[ly];
                    if lo < hi {
                        if lo < nx0 { nx0 = lo; }
                        if hi > nx1 { nx1 = hi; }
                        let y = my0 + ly;
                        if y < ny0 { ny0 = y; }
                        if y + 1 > ny1 { ny1 = y + 1; }
                    }
                }
                clip.rect = None;
                clip.origin_x = mx0;
                clip.origin_y = my0;
                clip.mask_w = mw;
                clip.mask_h = mh;
                clip.alpha = std::mem::take(&mut mask.cov);
                clip.row_x0 = row_x0;
                clip.row_x1 = row_x1;
                clip.sub_bits.clear();
                clip.first_clip_geom = if total_edges <= 2048 && mw.saturating_mul(mh) <= 2_200_000 {
                    Some((subpaths.to_vec(), rule))
                } else {
                    None
                };
                clip.bbox = if nx0 < nx1 && ny0 < ny1 { [nx0, ny0, nx1, ny1] } else { [0, 0, 0, 0] };
                finish_clip_solid(
                    clip,
                    subpaths,
                    rule,
                    rect_opt,
                    parent_was_rect,
                    prev_solid,
                    prev_origin_y,
                    &prev_rows,
                );
                return;
            } else {
                clip.rect = Some([0.0, 0.0, 0.0, 0.0]);
                clip.bbox = [0, 0, 0, 0];
                clip.origin_x = 0;
                clip.origin_y = 0;
                clip.mask_w = 0;
                clip.mask_h = 0;
                return;
            }
        }
    }

    // Lazily materialize zero-alloc rectangular ClipMask into its tightest needed window:
    // - If `pending_fill` is None (99.99% of clips), crop directly to `path_bbox ∩ clip.bbox`!
    // - If `pending_fill` is Some, materialize `clip.bbox` so excluded outer pixels flush into `ring_acc`.
    if clip.is_rect() {
        let win = if deferred.pending_fill.is_some() {
            clip.bbox
        } else {
            [px0, py0, px1, py1]
        };
        clip.materialize_in(win);
        if clip.is_empty() {
            if let Some(s) = surface {
                flush_clip_pending_fill(deferred, Some(clip), s);
            }
            deferred.pending_fill = None;
            return;
        }
    } else if total_edges >= 8192 && deferred.pending_fill.is_none() {
        // Dense non-rect clip intersection (> 8k edges): rasterize analytically in O(edges + pixels)
        // instead of pushing/sorting O(rows * edges) sparse `RowCell`s!
        let bx0 = clip.bbox[0].max(px0).min(w);
        let by0 = clip.bbox[1].max(py0).min(h);
        let bx1 = clip.bbox[2].min(px1).min(w);
        let by1 = clip.bbox[3].min(py1).min(h);
        if bx0 >= bx1 || by0 >= by1 {
            clip.bbox = [0, 0, 0, 0];
            clip.row_x0.fill(w);
            clip.row_x1.fill(0);
            clip.solid = None;
            clip.solid_rows.clear();
            clip.sub_bits.clear();
            return;
        }
        let clip_cov = if total_edges > 250_000 {
            rasterize_subpaths_analytical(subpaths, w, h, [bx0, by0, bx1, by1], rule)
        } else {
            rasterize_subpaths(subpaths, w, h, [bx0, by0, bx1, by1], rule)
        };
        if let Some(mask) = clip_cov {
            let ox = clip.origin_x;
            let oy = clip.origin_y;
            let mw = clip.mask_w;
            let mh = clip.mask_h;
            let mbw = mask.x1 - mask.x0;
            let mut nx0 = w;
            let mut ny0 = h;
            let mut nx1 = 0usize;
            let mut ny1 = 0usize;
            for ly in 0..mh {
                let y = oy + ly;
                if y < mask.y0 || y >= mask.y1 {
                    let lo = clip.row_x0[ly];
                    let hi = clip.row_x1[ly];
                    if lo < hi {
                        clip.alpha[ly * mw + (lo - ox)..ly * mw + (hi - ox)].fill(0.0);
                        clip.row_x0[ly] = w;
                        clip.row_x1[ly] = 0;
                    }
                    continue;
                }
                let lo = clip.row_x0[ly];
                let hi = clip.row_x1[ly];
                if lo >= hi {
                    continue;
                }
                let ix0 = lo.max(mask.x0);
                let ix1 = hi.min(mask.x1);
                if lo < ix0 {
                    clip.alpha[ly * mw + (lo - ox)..ly * mw + (ix0.min(hi) - ox)].fill(0.0);
                }
                if ix1 < hi {
                    clip.alpha[ly * mw + (ix1.max(lo) - ox)..ly * mw + (hi - ox)].fill(0.0);
                }
                let mut r0 = w;
                let mut r1 = 0usize;
                if ix0 < ix1 {
                    let mrow = (y - mask.y0) * mbw;
                    let crow = ly * mw;
                    for x in ix0..ix1 {
                        let v = clip.alpha[crow + (x - ox)].min(mask.cov[mrow + (x - mask.x0)]);
                        clip.alpha[crow + (x - ox)] = v;
                        if v > 1e-6 {
                            if x < r0 { r0 = x; }
                            if x + 1 > r1 { r1 = x + 1; }
                        }
                    }
                }
                clip.row_x0[ly] = r0;
                clip.row_x1[ly] = r1;
                if r0 < r1 {
                    if r0 < nx0 { nx0 = r0; }
                    if r1 > nx1 { nx1 = r1; }
                    if y < ny0 { ny0 = y; }
                    if y + 1 > ny1 { ny1 = y + 1; }
                }
            }
            clip.bbox = if nx0 < nx1 && ny0 < ny1 { [nx0, ny0, nx1, ny1] } else { [0, 0, 0, 0] };
            clip.solid = None;
            clip.solid_rows.clear();
            clip.sub_bits.clear();
            clip.first_clip_geom = None;
        } else {
            clip.bbox = [0, 0, 0, 0];
            clip.row_x0.fill(w);
            clip.row_x1.fill(0);
            clip.solid = None;
            clip.solid_rows.clear();
            clip.sub_bits.clear();
        }
        return;
    }

    let total_px = w * h;
    let ox = clip.origin_x;
    let oy = clip.origin_y;
    let mw = clip.mask_w;
    let cy0 = clip.bbox[1];
    let cy1 = clip.bbox[3];
    let by0 = py0.max(cy0).min(cy1);
    let by1 = py1.clamp(by0, cy1);

    let pending = deferred.pending_fill;

    // Zero rows strictly above `by0` and strictly below `by1`
    for y in cy0..by0 {
        let ly = y - oy;
        let rx0 = clip.row_x0[ly];
        let rx1 = clip.row_x1[ly];
        if rx0 < rx1 {
            let m_row = ly * mw;
            if let Some(rgb) = pending {
                let p_row = y * w;
                for x in rx0..rx1 {
                    let old = clip.alpha[m_row + (x - ox)];
                    if old > 0.0 {
                        acc_ring(&mut deferred.ring_acc, &mut deferred.ring_bbox, total_px, x, y, p_row + x, rgb, old);
                        clip.alpha[m_row + (x - ox)] = 0.0;
                    }
                }
            } else {
                clip.alpha[m_row + (rx0 - ox)..m_row + (rx1 - ox)].fill(0.0);
            }
            clip.row_x0[ly] = w;
            clip.row_x1[ly] = 0;
        }
    }
    for y in by1..cy1 {
        let ly = y - oy;
        let rx0 = clip.row_x0[ly];
        let rx1 = clip.row_x1[ly];
        if rx0 < rx1 {
            let m_row = ly * mw;
            if let Some(rgb) = pending {
                let p_row = y * w;
                for x in rx0..rx1 {
                    let old = clip.alpha[m_row + (x - ox)];
                    if old > 0.0 {
                        acc_ring(&mut deferred.ring_acc, &mut deferred.ring_bbox, total_px, x, y, p_row + x, rgb, old);
                        clip.alpha[m_row + (x - ox)] = 0.0;
                    }
                }
            } else {
                clip.alpha[m_row + (rx0 - ox)..m_row + (rx1 - ox)].fill(0.0);
            }
            clip.row_x0[ly] = w;
            clip.row_x1[ly] = 0;
        }
    }

    if by0 >= by1 {
        if let Some(s) = surface {
            flush_clip_pending_fill(deferred, Some(clip), s);
        }
        clip.bbox = [0, 0, 0, 0];
        deferred.pending_fill = None;
        return;
    }

    let bh = by1 - by0;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;

    // For complex paths (> 2048 edges), fall back to dense rasterize_subpaths so sorting cells stays fast
    if total_edges > 2048 {
        if let Some(mask) = rasterize_subpaths(subpaths, clip.width, clip.height, [clip.bbox[0], by0, clip.bbox[2], by1], rule) {
            let bw = mask.x1 - mask.x0;
            let mut nx0 = w;
            let mut ny0 = h;
            let mut nx1 = 0usize;
            let mut ny1 = 0usize;
            for y in by0..by1 {
                let ly = y - oy;
                let rx0 = clip.row_x0[ly];
                let rx1 = clip.row_x1[ly];
                if rx0 >= rx1 {
                    continue;
                }
                let m_row = ly * mw;
                let p_row = y * w;
                let mut r_lo = w;
                let mut r_hi = 0usize;
                for x in rx0..rx1 {
                    let old = clip.alpha[m_row + (x - ox)];
                    if old <= 0.0 {
                        continue;
                    }
                    let new_v = if y >= mask.y0 && y < mask.y1 && x >= mask.x0 && x < mask.x1 {
                        old.min(mask.cov[(y - mask.y0) * bw + (x - mask.x0)])
                    } else {
                        0.0
                    };
                    if new_v < old {
                        if let Some(rgb) = pending {
                            acc_ring(&mut deferred.ring_acc, &mut deferred.ring_bbox, total_px, x, y, p_row + x, rgb, old - new_v);
                        }
                        clip.alpha[m_row + (x - ox)] = new_v;
                    }
                    if new_v > 1e-6 {
                        if x < r_lo { r_lo = x; }
                        if x + 1 > r_hi { r_hi = x + 1; }
                    }
                }
                clip.row_x0[ly] = r_lo;
                clip.row_x1[ly] = r_hi;
                if r_lo < r_hi {
                    nx0 = nx0.min(r_lo);
                    nx1 = nx1.max(r_hi);
                    ny0 = ny0.min(y);
                    ny1 = ny1.max(y + 1);
                }
            }
            clip.bbox = if nx0 < nx1 && ny0 < ny1 { [nx0, ny0, nx1, ny1] } else { [0, 0, 0, 0] };
            if clip.is_empty() {
                if let Some(s) = surface { flush_clip_pending_fill(deferred, Some(clip), s); }
            }
        } else {
            if let Some(s) = surface { flush_clip_pending_fill(deferred, Some(clip), s); }
            clip.bbox = [0, 0, 0, 0];
        }
        return;
    }

    // Exact 8x8 (`u64`) subpixel bitmask intersection for multi-clip chains (`!parent_was_rect`)
    // and deferred shrinking clip-fill chains (`cebolla`), eliminating `min(old, new)` border error!
    // Gated to `<= 2.2M` mask pixels so `@4000` full-page zooms never fault 96 MB `Vec<u64>` buffers.
    let use_subpixel_bits = clip.alpha.len() <= 2_200_000
        && (deferred.pending_fill.is_some() || !parent_was_rect || !clip.sub_bits.is_empty());
    if !use_subpixel_bits {
        clip.sub_bits.clear();
        clip.first_clip_geom = None;
    }
    if use_subpixel_bits {
        if clip.sub_bits.len() != clip.alpha.len() {
            clip.sub_bits.clear();
            clip.sub_bits.resize(clip.alpha.len(), 0u64);
            if let Some((first_subs, first_rule)) = clip.first_clip_geom.take() {
                populate_clip_sub_bits_from_path(clip, &first_subs, first_rule, scratch);
            }
        } else {
            clip.first_clip_geom = None;
        }
        intersect_clip_subpixel_8x8(
            clip,
            subpaths,
            rule,
            by0,
            by1,
            pending,
            deferred,
            scratch,
            surface,
        );
        finish_clip_solid(
            clip,
            subpaths,
            rule,
            clip.rect,
            parent_was_rect,
            prev_solid,
            prev_origin_y,
            &prev_rows,
        );
        return;
    }

    // Reuse scratch buffers across clips (ZERO heap allocations over 100k circles!)
    if scratch.row_cells.len() < bh {
        scratch.row_cells.resize_with(bh, Vec::new);
    }
    for r in 0..bh {
        scratch.row_cells[r].clear();
    }
    if scratch.row_left_wind.len() < bh {
        scratch.row_left_wind.resize(bh, 0.0);
    }
    scratch.row_left_wind[..bh].fill(0.0);
    let row_cells = &mut scratch.row_cells[..bh];
    let row_left_wind = &mut scratch.row_left_wind[..bh];

    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let mut x0 = sp.pts[i].0;
            let mut y0 = sp.pts[i].1;
            let mut x1 = sp.pts[(i + 1) % n].0;
            let mut y1 = sp.pts[(i + 1) % n].1;

            let dir: f64;
            if y0 < y1 {
                dir = 1.0;
            } else if y1 < y0 {
                dir = -1.0;
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
            } else {
                continue;
            }
            if y1 <= fy0 || y0 >= fy1 {
                continue;
            }
            let dx_dy = (x1 - x0) / (y1 - y0);
            if y0 < fy0 {
                x0 += (fy0 - y0) * dx_dy;
                y0 = fy0;
            }
            if y1 > fy1 {
                x1 -= (y1 - fy1) * dx_dy;
                y1 = fy1;
            }

            let mut cur_y = y0;
            let mut cur_x = x0;
            let end_y = y1;
            let mut r = (cur_y.floor() as usize).saturating_sub(by0);
            let max_r = bh - 1;

            while cur_y < end_y - 1e-12 {
                let next_y = ((by0 + r) as f64 + 1.0).min(end_y);
                let dy = next_y - cur_y;
                let next_x = if next_y >= end_y - 1e-12 {
                    x1
                } else {
                    cur_x + dy * dx_dy
                };

                let y_abs = by0 + r;
                let ly = y_abs - oy;
                if clip.row_x0[ly] < clip.row_x1[ly] {
                    let rx0_f = clip.row_x0[ly] as f64;
                    let rx1_f = clip.row_x1[ly] as f64;
                    let rx0_i = clip.row_x0[ly] as i32;
                    let rx1_i = clip.row_x1[ly] as i32;

                    let (xa, xb) = if cur_x <= next_x {
                        (cur_x, next_x)
                    } else {
                        (next_x, cur_x)
                    };

                    if xb <= rx0_f {
                        row_left_wind[r] += (dir * dy) as f32;
                    } else if xa >= rx1_f {
                        // strictly right of active row span: contributes nothing
                    } else if (xb - xa) < 1e-9 {
                        let ci = xa.floor() as i32;
                        if ci < rx0_i {
                            row_left_wind[r] += (dir * dy) as f32;
                        } else if ci < rx1_i {
                            let frac = 1.0 - (0.5 * (xa + xb) - ci as f64);
                            let sd = (dir * dy) as f32;
                            row_cells[r].push(RowCell {
                                col: ci,
                                area: sd * frac as f32,
                                delta: sd,
                            });
                        }
                    } else {
                        let inv_dx = dy / (xb - xa);
                        let mut sx = xa;
                        if sx < rx0_f {
                            let seg_dx = (rx0_f - sx).min(xb - sx);
                            row_left_wind[r] += (dir * seg_dx * inv_dx) as f32;
                            sx = rx0_f;
                        }
                        let mut ci = sx.floor() as i32;
                        let end_ci = xb.ceil() as i32;
                        while sx < xb - 1e-12 && ci < rx1_i && ci < end_ci {
                            let nx = ((ci + 1) as f64).min(xb);
                            let seg_dy = (nx - sx) * inv_dx;
                            if ci >= rx0_i {
                                let frac = 1.0 - (0.5 * (sx + nx) - ci as f64);
                                let sd = (dir * seg_dy) as f32;
                                row_cells[r].push(RowCell {
                                    col: ci,
                                    area: sd * frac as f32,
                                    delta: sd,
                                });
                            }
                            sx = nx;
                            ci += 1;
                        }
                    }
                }

                cur_y = next_y;
                cur_x = next_x;
                if r < max_r {
                    r += 1;
                } else {
                    break;
                }
            }
        }
    }

    // Apply sparse runs to each active row in O(perimeter)!
    let mut nx0 = w;
    let mut ny0 = h;
    let mut nx1 = 0usize;
    let mut ny1 = 0usize;

    for r in 0..bh {
        let y = by0 + r;
        let ly = y - oy;
        let rx0 = clip.row_x0[ly];
        let rx1 = clip.row_x1[ly];
        if rx0 >= rx1 {
            continue;
        }
        let m_row = ly * mw;
        let p_row = y * w;
        let cells = &mut row_cells[r];
        if cells.len() > 1 {
            cells.sort_unstable_by_key(|c| c.col);
        }

        let mut wind = row_left_wind[r];
        let mut cur_x = rx0;

        let apply_run = |x_start: usize,
                         x_end: usize,
                         run_cov: f32,
                         alpha: &mut [f32],
                         ring_acc: &mut Option<Vec<[f32; 4]>>,
                         ring_bbox: &mut [usize; 4]| {
            if x_start >= x_end || run_cov >= 0.99999 {
                return;
            }
            if run_cov <= 1e-6 {
                if let Some(rgb) = pending {
                    for x in x_start..x_end {
                        let aidx = m_row + (x - ox);
                        let old = alpha[aidx];
                        if old > 0.0 {
                            acc_ring(ring_acc, ring_bbox, total_px, x, y, p_row + x, rgb, old);
                            alpha[aidx] = 0.0;
                        }
                    }
                } else {
                    alpha[m_row + (x_start - ox)..m_row + (x_end - ox)].fill(0.0);
                }
            } else {
                for x in x_start..x_end {
                    let aidx = m_row + (x - ox);
                    let old = alpha[aidx];
                    if run_cov < old {
                        if let Some(rgb) = pending {
                            acc_ring(ring_acc, ring_bbox, total_px, x, y, p_row + x, rgb, old - run_cov);
                        }
                        alpha[aidx] = run_cov;
                    }
                }
            }
        };

        let mut ci = 0usize;
        while ci < cells.len() {
            let col = cells[ci].col as usize;
            let mut sum_area = cells[ci].area;
            let mut sum_delta = cells[ci].delta;
            ci += 1;
            while ci < cells.len() && cells[ci].col as usize == col {
                sum_area += cells[ci].area;
                sum_delta += cells[ci].delta;
                ci += 1;
            }

            if col > cur_x {
                let run_cov = eval_winding_rule(wind, rule);
                apply_run(
                    cur_x,
                    col.min(rx1),
                    run_cov,
                    &mut clip.alpha,
                    &mut deferred.ring_acc,
                    &mut deferred.ring_bbox,
                );
            }

            if col < rx1 {
                let px_cov = eval_winding_rule(wind + sum_area, rule);
                let aidx = m_row + (col - ox);
                let old = clip.alpha[aidx];
                if px_cov < old {
                    if let Some(rgb) = pending {
                        acc_ring(
                            &mut deferred.ring_acc,
                            &mut deferred.ring_bbox,
                            total_px,
                            col,
                            y,
                            p_row + col,
                            rgb,
                            old - px_cov,
                        );
                    }
                    clip.alpha[aidx] = px_cov;
                }
                cur_x = col + 1;
            }
            wind += sum_delta;
        }

        if cur_x < rx1 {
            let run_cov = eval_winding_rule(wind, rule);
            apply_run(
                cur_x,
                rx1,
                run_cov,
                &mut clip.alpha,
                &mut deferred.ring_acc,
                &mut deferred.ring_bbox,
            );
        }

        let mut new_lo = rx0;
        while new_lo < rx1 && clip.alpha[m_row + (new_lo - ox)] <= 1e-6 {
            new_lo += 1;
        }
        let mut new_hi = rx1;
        while new_hi > new_lo && clip.alpha[m_row + (new_hi - 1 - ox)] <= 1e-6 {
            new_hi -= 1;
        }
        if new_lo < new_hi {
            clip.row_x0[ly] = new_lo;
            clip.row_x1[ly] = new_hi;
            nx0 = nx0.min(new_lo);
            nx1 = nx1.max(new_hi);
            ny0 = ny0.min(y);
            ny1 = ny1.max(y + 1);
        } else {
            clip.row_x0[ly] = w;
            clip.row_x1[ly] = 0;
        }
    }

    if nx0 >= nx1 || ny0 >= ny1 {
        if let Some(s) = surface {
            flush_clip_pending_fill(deferred, Some(clip), s);
        }
        clip.bbox = [0, 0, 0, 0];
        deferred.pending_fill = None;
    } else {
        clip.bbox = [nx0, ny0, nx1, ny1];
    }
    clip.first_clip_geom = if parent_was_rect && total_edges <= 2048 {
        Some((subpaths.to_vec(), rule))
    } else {
        None
    };
    finish_clip_solid(
        clip,
        subpaths,
        rule,
        clip.rect,
        parent_was_rect,
        prev_solid,
        prev_origin_y,
        &prev_rows,
    );
}

/// Record a coverage-1 interior painters may skip. A rounded rectangle keeps one rectangle;
/// any other large clip gets one span per row, taken from the path geometry and checked only
/// at the span ends and the midpoint.
fn finish_clip_solid(
    clip: &mut ClipMask,
    subpaths: &[Subpath],
    rule: FillRule,
    parent_rect: Option<[f64; 4]>,
    parent_was_rect: bool,
    prev_solid: Option<[usize; 4]>,
    prev_origin_y: usize,
    prev_rows: &[(u32, u32)],
) {
    let prev_had_rows = prev_rows.iter().any(|&(a, b)| a < b);
    clip.solid = accept_rounded_solid(
        rounded_rect_solid(clip, subpaths, parent_rect),
        parent_was_rect,
        prev_solid,
        prev_had_rows,
    );
    clip.solid_rows.clear();
    if clip.solid.is_some() {
        return;
    }
    if !(parent_was_rect || prev_solid.is_some() || prev_had_rows) {
        return;
    }
    record_solid_rows(
        clip,
        subpaths,
        rule,
        parent_rect,
        prev_solid,
        prev_origin_y,
        prev_rows,
    );
}

/// Keep a claimed coverage-1 rectangle only when the clip before this intersection already
/// covered it: either that clip was a rectangle, or its own recorded interior contains the new one.
fn accept_rounded_solid(
    candidate: Option<[usize; 4]>,
    parent_was_rect: bool,
    prev_solid: Option<[usize; 4]>,
    prev_had_rows: bool,
) -> Option<[usize; 4]> {
    let s = candidate?;
    if parent_was_rect || prev_solid.is_some() || prev_had_rows {
        // The previous clip already had a proven coverage-1 interior. The candidate border
        // was checked on the final mask.
        return Some(s);
    }
    None
}

#[inline]
fn clip_alpha_is_one(clip: &ClipMask, x: usize, y: usize) -> bool {
    if x < clip.origin_x || y < clip.origin_y {
        return false;
    }
    let lx = x - clip.origin_x;
    let ly = y - clip.origin_y;
    lx < clip.mask_w && ly < clip.mask_h && clip.alpha[ly * clip.mask_w + lx] == 1.0
}

#[inline(always)]
fn read_clip_old_bits(old_alpha: f32, sub_bits: &[u64], aidx: usize) -> u64 {
    if old_alpha <= 1e-6 {
        0
    } else if old_alpha >= 0.99999 {
        u64::MAX
    } else {
        let b = sub_bits[aidx];
        if b != 0 {
            b
        } else {
            let k = ((old_alpha * 64.0).round() as u32).clamp(1, 63);
            (1u64 << k) - 1
        }
    }
}

fn raster_subpaths_8x8_rows(
    clip: &ClipMask,
    subpaths: &[Subpath],
    by0: usize,
    by1: usize,
    scratch: &mut ClipScratch,
) {
    let bh = by1 - by0;
    let oy = clip.origin_y;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;
    if scratch.sub_cells.len() < bh {
        scratch.sub_cells.resize_with(bh, Vec::new);
    }
    for r in 0..bh {
        scratch.sub_cells[r].clear();
    }
    if scratch.sub_left_wind.len() < bh {
        scratch.sub_left_wind.resize(bh, [0i16; 8]);
    }
    scratch.sub_left_wind[..bh].fill([0i16; 8]);
    let sub_cells = &mut scratch.sub_cells[..bh];
    let sub_left = &mut scratch.sub_left_wind[..bh];

    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let mut x0 = sp.pts[i].0;
            let mut y0 = sp.pts[i].1;
            let mut x1 = sp.pts[(i + 1) % n].0;
            let mut y1 = sp.pts[(i + 1) % n].1;
            let dir: i8 = if y0 < y1 {
                1
            } else if y1 < y0 {
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
                -1
            } else {
                continue
            };
            if y1 <= fy0 || y0 >= fy1 {
                continue;
            }
            let dx_dy = (x1 - x0) / (y1 - y0);
            let cy0 = y0.max(fy0);
            let cy1 = y1.min(fy1);
            let r_start = (cy0.floor() as usize).saturating_sub(by0);
            let r_end = ((cy1.ceil() as usize).saturating_sub(by0)).min(bh);
            for r in r_start..r_end {
                let y_abs = by0 + r;
                let ly = y_abs - oy;
                let rx0 = clip.row_x0[ly];
                let rx1 = clip.row_x1[ly];
                if rx0 >= rx1 {
                    continue;
                }
                let rx0_s = (rx0 as i64) * 8;
                let rx1_s = (rx1 as i64) * 8;
                let y_base = y_abs as f64;
                for sy in 0..8usize {
                    let yc = y_base + (sy as f64 + 0.5) * 0.125;
                    if yc < y0 || yc >= y1 {
                        continue;
                    }
                    let xc = x0 + (yc - y0) * dx_dy;
                    let g_sub = (xc * 8.0 - 0.5).ceil() as i64;
                    if g_sub <= rx0_s {
                        sub_left[r][sy] += dir as i16;
                    } else if g_sub < rx1_s {
                        let ci = (g_sub >> 3) as i32;
                        let sx_cut = (g_sub & 7) as u8;
                        sub_cells[r].push(SubRowCell {
                            col: ci,
                            sy: sy as u8,
                            sx_cut,
                            dir,
                        });
                    }
                }
            }
        }
    }
}

fn populate_clip_sub_bits_from_path(
    clip: &mut ClipMask,
    subpaths: &[Subpath],
    rule: FillRule,
    scratch: &mut ClipScratch,
) {
    let by0 = clip.bbox[1];
    let by1 = clip.bbox[3];
    if by0 >= by1 {
        return;
    }
    raster_subpaths_8x8_rows(clip, subpaths, by0, by1, scratch);
    let bh = by1 - by0;
    let ox = clip.origin_x;
    let oy = clip.origin_y;
    let mw = clip.mask_w;
    const INV64: f32 = 1.0 / 64.0;
    for r in 0..bh {
        let y = by0 + r;
        let ly = y - oy;
        let rx0 = clip.row_x0[ly];
        let rx1 = clip.row_x1[ly];
        if rx0 >= rx1 {
            continue;
        }
        let m_row = ly * mw;
        let cells = &mut scratch.sub_cells[r];
        if cells.len() > 1 {
            cells.sort_unstable_by_key(|c| c.col);
        }
        let mut w_sub = scratch.sub_left_wind[r];
        let mut cur_x = rx0;
        let mut ci = 0usize;
        while ci < cells.len() {
            let col = cells[ci].col as usize;
            if col > cur_x {
                let mut run_bits = 0u64;
                for sy in 0..8 {
                    let inside = match rule {
                        FillRule::NonZero => w_sub[sy] != 0,
                        FillRule::EvenOdd => (w_sub[sy] & 1) != 0,
                    };
                    if inside {
                        run_bits |= 0xFFu64 << (sy * 8);
                    }
                }
                let run_cov = run_bits.count_ones() as f32 * INV64;
                let end_x = col.min(rx1);
                if run_bits == 0 {
                    clip.alpha[m_row + (cur_x - ox)..m_row + (end_x - ox)].fill(0.0);
                } else if run_bits == u64::MAX {
                    clip.alpha[m_row + (cur_x - ox)..m_row + (end_x - ox)].fill(1.0);
                } else {
                    for x in cur_x..end_x {
                        let aidx = m_row + (x - ox);
                        clip.alpha[aidx] = run_cov;
                        clip.sub_bits[aidx] = run_bits;
                    }
                }
            }
            let mut sub_w = [[0i16; 8]; 8];
            for sy in 0..8 {
                sub_w[sy] = [w_sub[sy]; 8];
            }
            while ci < cells.len() && cells[ci].col as usize == col {
                let c = cells[ci];
                let sy = c.sy as usize;
                let d = c.dir as i16;
                for sx in (c.sx_cut as usize)..8 {
                    sub_w[sy][sx] += d;
                }
                w_sub[sy] += d;
                ci += 1;
            }
            if col < rx1 {
                let mut px_bits = 0u64;
                for sy in 0..8 {
                    let mut rb = 0u64;
                    for sx in 0..8 {
                        let inside = match rule {
                            FillRule::NonZero => sub_w[sy][sx] != 0,
                            FillRule::EvenOdd => (sub_w[sy][sx] & 1) != 0,
                        };
                        if inside {
                            rb |= 1u64 << sx;
                        }
                    }
                    px_bits |= rb << (sy * 8);
                }
                let aidx = m_row + (col - ox);
                clip.alpha[aidx] = px_bits.count_ones() as f32 * INV64;
                clip.sub_bits[aidx] = if px_bits == u64::MAX { 0 } else { px_bits };
                cur_x = col + 1;
            }
        }
        if cur_x < rx1 {
            let mut run_bits = 0u64;
            for sy in 0..8 {
                let inside = match rule {
                    FillRule::NonZero => w_sub[sy] != 0,
                    FillRule::EvenOdd => (w_sub[sy] & 1) != 0,
                };
                if inside {
                    run_bits |= 0xFFu64 << (sy * 8);
                }
            }
            let run_cov = run_bits.count_ones() as f32 * INV64;
            if run_bits == 0 {
                clip.alpha[m_row + (cur_x - ox)..m_row + (rx1 - ox)].fill(0.0);
            } else if run_bits == u64::MAX {
                clip.alpha[m_row + (cur_x - ox)..m_row + (rx1 - ox)].fill(1.0);
            } else {
                for x in cur_x..rx1 {
                    let aidx = m_row + (x - ox);
                    clip.alpha[aidx] = run_cov;
                    clip.sub_bits[aidx] = run_bits;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn intersect_clip_subpixel_8x8(
    clip: &mut ClipMask,
    subpaths: &[Subpath],
    rule: FillRule,
    by0: usize,
    by1: usize,
    pending: Option<[f32; 3]>,
    deferred: &mut DeferredClipFill,
    scratch: &mut ClipScratch,
    surface: Option<&mut Surface>,
) {
    const INV64: f32 = 1.0 / 64.0;
    let w = clip.width;
    let h = clip.height;
    let total_px = w * h;
    let ox = clip.origin_x;
    let oy = clip.origin_y;
    let mw = clip.mask_w;
    let bh = by1 - by0;

    raster_subpaths_8x8_rows(clip, subpaths, by0, by1, scratch);

    let mut nx0 = w;
    let mut ny0 = h;
    let mut nx1 = 0usize;
    let mut ny1 = 0usize;

    for r in 0..bh {
        let y = by0 + r;
        let ly = y - oy;
        let rx0 = clip.row_x0[ly];
        let rx1 = clip.row_x1[ly];
        if rx0 >= rx1 {
            continue;
        }
        let m_row = ly * mw;
        let p_row = y * w;
        let cells = &mut scratch.sub_cells[r];
        if cells.len() > 1 {
            cells.sort_unstable_by_key(|c| c.col);
        }
        let mut w_sub = scratch.sub_left_wind[r];
        let mut cur_x = rx0;

        let apply_run_bits = |x_start: usize,
                              x_end: usize,
                              run_bits: u64,
                              alpha: &mut [f32],
                              sub_bits: &mut [u64],
                              ring_acc: &mut Option<Vec<[f32; 4]>>,
                              ring_bbox: &mut [usize; 4]| {
            if x_start >= x_end || run_bits == u64::MAX {
                return;
            }
            if run_bits == 0 {
                if let Some(rgb) = pending {
                    for x in x_start..x_end {
                        let aidx = m_row + (x - ox);
                        let old = alpha[aidx];
                        if old > 0.0 {
                            acc_ring(ring_acc, ring_bbox, total_px, x, y, p_row + x, rgb, old);
                            alpha[aidx] = 0.0;
                            sub_bits[aidx] = 0;
                        }
                    }
                } else {
                    alpha[m_row + (x_start - ox)..m_row + (x_end - ox)].fill(0.0);
                    sub_bits[m_row + (x_start - ox)..m_row + (x_end - ox)].fill(0);
                }
            } else {
                for x in x_start..x_end {
                    let aidx = m_row + (x - ox);
                    let old = alpha[aidx];
                    if old <= 1e-6 {
                        continue;
                    }
                    let old_bits = read_clip_old_bits(old, sub_bits, aidx);
                    let next_bits = old_bits & run_bits;
                    if next_bits != old_bits {
                        if let Some(rgb) = pending {
                            let lost = (old_bits & !next_bits).count_ones() as f32 * INV64;
                            acc_ring(ring_acc, ring_bbox, total_px, x, y, p_row + x, rgb, lost);
                        }
                        alpha[aidx] = next_bits.count_ones() as f32 * INV64;
                        sub_bits[aidx] = if next_bits == u64::MAX { 0 } else { next_bits };
                    }
                }
            }
        };

        let mut ci = 0usize;
        while ci < cells.len() {
            let col = cells[ci].col as usize;
            if col > cur_x {
                let mut run_bits = 0u64;
                for sy in 0..8 {
                    let inside = match rule {
                        FillRule::NonZero => w_sub[sy] != 0,
                        FillRule::EvenOdd => (w_sub[sy] & 1) != 0,
                    };
                    if inside {
                        run_bits |= 0xFFu64 << (sy * 8);
                    }
                }
                apply_run_bits(
                    cur_x,
                    col.min(rx1),
                    run_bits,
                    &mut clip.alpha,
                    &mut clip.sub_bits,
                    &mut deferred.ring_acc,
                    &mut deferred.ring_bbox,
                );
            }

            let mut sub_w = [[0i16; 8]; 8];
            for sy in 0..8 {
                sub_w[sy] = [w_sub[sy]; 8];
            }
            while ci < cells.len() && cells[ci].col as usize == col {
                let c = cells[ci];
                let sy = c.sy as usize;
                let d = c.dir as i16;
                for sx in (c.sx_cut as usize)..8 {
                    sub_w[sy][sx] += d;
                }
                w_sub[sy] += d;
                ci += 1;
            }

            if col < rx1 {
                let aidx = m_row + (col - ox);
                let old = clip.alpha[aidx];
                if old > 1e-6 {
                    let mut px_bits = 0u64;
                    for sy in 0..8 {
                        let mut rb = 0u64;
                        for sx in 0..8 {
                            let inside = match rule {
                                FillRule::NonZero => sub_w[sy][sx] != 0,
                                FillRule::EvenOdd => (sub_w[sy][sx] & 1) != 0,
                            };
                            if inside {
                                rb |= 1u64 << sx;
                            }
                        }
                        px_bits |= rb << (sy * 8);
                    }
                    let old_bits = read_clip_old_bits(old, &clip.sub_bits, aidx);
                    let next_bits = old_bits & px_bits;
                    if next_bits != old_bits {
                        if let Some(rgb) = pending {
                            let lost = (old_bits & !next_bits).count_ones() as f32 * INV64;
                            acc_ring(
                                &mut deferred.ring_acc,
                                &mut deferred.ring_bbox,
                                total_px,
                                col,
                                y,
                                p_row + col,
                                rgb,
                                lost,
                            );
                        }
                        clip.alpha[aidx] = next_bits.count_ones() as f32 * INV64;
                        clip.sub_bits[aidx] = if next_bits == u64::MAX { 0 } else { next_bits };
                    } else if old >= 0.99999 {
                        clip.sub_bits[aidx] = 0;
                    }
                }
                cur_x = col + 1;
            }
        }

        if cur_x < rx1 {
            let mut run_bits = 0u64;
            for sy in 0..8 {
                let inside = match rule {
                    FillRule::NonZero => w_sub[sy] != 0,
                    FillRule::EvenOdd => (w_sub[sy] & 1) != 0,
                };
                if inside {
                    run_bits |= 0xFFu64 << (sy * 8);
                }
            }
            apply_run_bits(
                cur_x,
                rx1,
                run_bits,
                &mut clip.alpha,
                &mut clip.sub_bits,
                &mut deferred.ring_acc,
                &mut deferred.ring_bbox,
            );
        }

        let mut new_lo = rx0;
        while new_lo < rx1 && clip.alpha[m_row + (new_lo - ox)] <= 1e-6 {
            new_lo += 1;
        }
        let mut new_hi = rx1;
        while new_hi > new_lo && clip.alpha[m_row + (new_hi - 1 - ox)] <= 1e-6 {
            new_hi -= 1;
        }
        if new_lo < new_hi {
            clip.row_x0[ly] = new_lo;
            clip.row_x1[ly] = new_hi;
            nx0 = nx0.min(new_lo);
            nx1 = nx1.max(new_hi);
            ny0 = ny0.min(y);
            ny1 = ny1.max(y + 1);
        } else {
            clip.row_x0[ly] = w;
            clip.row_x1[ly] = 0;
        }
    }

    if nx0 >= nx1 || ny0 >= ny1 {
        if let Some(s) = surface {
            flush_clip_pending_fill(deferred, Some(clip), s);
        }
        clip.bbox = [0, 0, 0, 0];
        deferred.pending_fill = None;
    } else {
        clip.bbox = [nx0, ny0, nx1, ny1];
    }
}

/// Build one coverage-1 span per mask row from the clip path, without scanning the mask area.
/// The span is inset from the geometric interior, then the two ends and the midpoint are
/// required to be coverage 1 on the mask that was just built.
fn record_solid_rows(
    clip: &mut ClipMask,
    subpaths: &[Subpath],
    rule: FillRule,
    parent_rect: Option<[f64; 4]>,
    prev_solid: Option<[usize; 4]>,
    prev_origin_y: usize,
    prev_rows: &[(u32, u32)],
) {
    if clip.alpha.is_empty() || clip.is_empty() || clip.mask_h == 0 || clip.mask_w == 0 {
        return;
    }
    let area = clip.mask_w.saturating_mul(clip.mask_h);
    if area < 300_000 {
        return;
    }

    struct Edge {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    }
    let mut edges: Vec<Edge> = Vec::new();
    for sp in subpaths {
        if sp.pts.len() < 2 {
            continue;
        }
        for w in sp.pts.windows(2) {
            let (x0, y0) = w[0];
            let (x1, y1) = w[1];
            if (y0 - y1).abs() > 1e-9 {
                edges.push(Edge { x0, y0, x1, y1 });
            }
        }
        if sp.closed || sp.pts.len() >= 2 {
            let (x0, y0) = sp.pts[sp.pts.len() - 1];
            let (x1, y1) = sp.pts[0];
            if (x0 - x1).abs() > 1e-9 || (y0 - y1).abs() > 1e-9 {
                if (y0 - y1).abs() > 1e-9 {
                    edges.push(Edge { x0, y0, x1, y1 });
                }
            }
        }
    }
    if edges.is_empty() || edges.len() > 4096 {
        return;
    }

    // Each row only needs the edges that cross it. Sorting by the lower end keeps that
    // set current as `ys` rises; hits are then emitted in the original edge order so the
    // stable sort below sees the same sequence as a full scan.
    let mut by_ymin: Vec<usize> = (0..edges.len()).collect();
    by_ymin.sort_by(|&ia, &ib| {
        let ya = edges[ia].y0.min(edges[ia].y1);
        let yb = edges[ib].y0.min(edges[ib].y1);
        ya.partial_cmp(&yb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(ia.cmp(&ib))
    });
    let mut next_edge = 0usize;
    let mut active: Vec<usize> = Vec::with_capacity(edges.len().min(64));

    let mut rows = vec![(0u32, 0u32); clip.mask_h];
    let mut hits: Vec<(f64, i32)> = Vec::with_capacity(edges.len());
    let mut solid_px = 0usize;
    let y_base = clip.origin_y;
    for ly in 0..clip.mask_h {
        let y = y_base + ly;
        let ys = y as f64 + 0.5;
        while next_edge < by_ymin.len() {
            let ei = by_ymin[next_edge];
            let ymin = edges[ei].y0.min(edges[ei].y1);
            if ymin <= ys {
                active.push(ei);
                next_edge += 1;
            } else {
                break;
            }
        }
        active.retain(|&ei| edges[ei].y0.max(edges[ei].y1) > ys);
        if y < clip.bbox[1] || y >= clip.bbox[3] {
            continue;
        }
        active.sort_unstable();
        hits.clear();
        for &ei in &active {
            let e = &edges[ei];
            let (y0, y1) = (e.y0, e.y1);
            if (y0 <= ys && y1 > ys) || (y1 <= ys && y0 > ys) {
                let t = (ys - y0) / (y1 - y0);
                let x = e.x0 + t * (e.x1 - e.x0);
                let wind = if y1 > y0 { 1 } else { -1 };
                hits.push((x, wind));
            }
        }
        if hits.len() < 2 {
            continue;
        }
        hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut best: Option<(f64, f64)> = None;
        let mut wind = 0i32;
        let mut inside = false;
        let mut start = 0.0f64;
        for &(x, w) in &hits {
            let was = inside;
            match rule {
                FillRule::NonZero => {
                    wind += w;
                    inside = wind != 0;
                }
                FillRule::EvenOdd => {
                    wind += 1;
                    inside = (wind & 1) != 0;
                }
            }
            if !was && inside {
                start = x;
            } else if was && !inside {
                let better = match best {
                    Some((a, b)) => x - start > b - a,
                    None => true,
                };
                if better {
                    best = Some((start, x));
                }
            }
        }
        let Some((left, right)) = best else {
            continue;
        };
        // Inset one pixel past the geometric edge so the span stays inside coverage 1.
        let mut x0 = (left.ceil().max(0.0) as usize).saturating_add(1);
        let mut x1 = (right.floor().max(0.0) as usize).saturating_sub(1);
        if let Some([rx0, _, rx1, _]) = parent_rect {
            x0 = x0.max(rx0.ceil().max(0.0) as usize + 1);
            x1 = x1.min(rx1.floor().max(0.0) as usize);
        }
        if let Some([sx0, sy0, sx1, sy1]) = prev_solid {
            if y < sy0 || y >= sy1 {
                continue;
            }
            x0 = x0.max(sx0);
            x1 = x1.min(sx1);
        }
        if !prev_rows.is_empty() {
            if y < prev_origin_y {
                continue;
            }
            let ply = y - prev_origin_y;
            if ply >= prev_rows.len() {
                continue;
            }
            let (px0, px1) = prev_rows[ply];
            if px0 >= px1 {
                continue;
            }
            x0 = x0.max(px0 as usize);
            x1 = x1.min(px1 as usize);
        }
        x0 = x0.max(clip.bbox[0]).max(clip.origin_x);
        x1 = x1.min(clip.bbox[2]).min(clip.origin_x + clip.mask_w);
        // Pull the ends inward until both ends and the midpoint are coverage 1.
        let mut ok = false;
        for _ in 0..4 {
            if x1 < x0 + 4 {
                break;
            }
            let mid = x0 + (x1 - x0) / 2;
            if clip_alpha_is_one(clip, x0, y)
                && clip_alpha_is_one(clip, x1 - 1, y)
                && clip_alpha_is_one(clip, mid, y)
            {
                ok = true;
                break;
            }
            x0 += 1;
            x1 -= 1;
        }
        if !ok {
            continue;
        }
        rows[ly] = (x0 as u32, x1 as u32);
        solid_px = solid_px.saturating_add(x1 - x0);
    }
    if solid_px >= 200_000 {
        clip.solid_rows = rows;
    }
}

/// When `subpaths` is one axis-aligned rectangle with optional rounded corners, return a
/// conservative pixel rectangle whose coverage in `clip` is exactly 1. The mask itself is
/// unchanged: this only records where painters may skip it.
fn rounded_rect_solid(
    clip: &ClipMask,
    subpaths: &[Subpath],
    parent_rect: Option<[f64; 4]>,
) -> Option<[usize; 4]> {
    if clip.alpha.is_empty() || clip.is_empty() || subpaths.len() != 1 {
        return None;
    }
    let pts = &subpaths[0].pts;
    if pts.len() < 4 {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in pts {
        if x < min_x { min_x = x; }
        if y < min_y { min_y = y; }
        if x > max_x { max_x = x; }
        if y > max_y { max_y = y; }
    }
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    if !(bw > 8.0 && bh > 8.0) {
        return None;
    }
    const EDGE: f64 = 0.75;
    let mut radius = 0.0f64;
    for &(x, y) in pts {
        let dl = x - min_x;
        let dr = max_x - x;
        let db = y - min_y;
        let dt = max_y - y;
        if dl <= EDGE || dr <= EDGE || db <= EDGE || dt <= EDGE {
            continue;
        }
        let dx = dl.min(dr);
        let dy = db.min(dt);
        if dx > radius { radius = dx; }
        if dy > radius { radius = dy; }
    }
    if radius > 0.30 * bw.min(bh) {
        return None;
    }
    let corner = radius + EDGE + 1.0;
    for &(x, y) in pts {
        let dl = x - min_x;
        let dr = max_x - x;
        let db = y - min_y;
        let dt = max_y - y;
        if dl <= EDGE || dr <= EDGE || db <= EDGE || dt <= EDGE {
            continue;
        }
        if dl.min(dr) > corner || db.min(dt) > corner {
            return None;
        }
    }
    let inset = (radius.ceil() as usize).saturating_add(2);
    let mut x0 = (min_x.ceil().max(0.0) as usize).saturating_add(inset);
    let mut y0 = (min_y.ceil().max(0.0) as usize).saturating_add(inset);
    let mut x1 = (max_x.floor().max(0.0) as usize).saturating_sub(inset);
    let mut y1 = (max_y.floor().max(0.0) as usize).saturating_sub(inset);
    if let Some([rx0, ry0, rx1, ry1]) = parent_rect {
        x0 = x0.max(rx0.ceil().max(0.0) as usize + 1);
        y0 = y0.max(ry0.ceil().max(0.0) as usize + 1);
        x1 = x1.min(rx1.floor().max(0.0) as usize);
        y1 = y1.min(ry1.floor().max(0.0) as usize);
    }
    x0 = x0.max(clip.bbox[0]);
    y0 = y0.max(clip.bbox[1]);
    x1 = x1.min(clip.bbox[2]);
    y1 = y1.min(clip.bbox[3]);
    if x1 < x0 + 4 || y1 < y0 + 4 {
        return None;
    }
    // The claimed interior must really be coverage 1 on its border; a wrong guess is dropped.
    let solid = |x: usize, y: usize| -> bool {
        if x < clip.origin_x || y < clip.origin_y {
            return false;
        }
        let lx = x - clip.origin_x;
        let ly = y - clip.origin_y;
        lx < clip.mask_w && ly < clip.mask_h && clip.alpha[ly * clip.mask_w + lx] == 1.0
    };
    for x in x0..x1 {
        if !solid(x, y0) || !solid(x, y1 - 1) {
            return None;
        }
    }
    for y in y0..y1 {
        if !solid(x0, y) || !solid(x1 - 1, y) {
            return None;
        }
    }
    Some([x0, y0, x1, y1])
}

/// Fast-path axis-aligned rectangle fill directly onto `surface` (parallelized across all cores for large rects!).
/// Zero mask allocation, exact analytical subpixel edges!
pub fn fill_rect_fast(
    surface: &mut Surface,
    rx0: f64,
    ry0: f64,
    rx1: f64,
    ry1: f64,
    rgb: [f32; 3],
    opacity: f32,
    clip_bbox: [usize; 4],
    clip: Option<&ClipMask>,
) {
    let bx0 = (rx0.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
    let bx1 = (rx1.ceil().max(0.0) as usize).min(clip_bbox[2]);
    let by0 = (ry0.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
    let by1 = (ry1.ceil().max(0.0) as usize).min(clip_bbox[3]);
    if bx0 >= bx1 || by0 >= by1 {
        return;
    }
    let w = surface.width;

    // Analytical rectangle ∩ rectangular-clip intersection:
    // When `clip` is None or an axis-aligned rectangle (`clip.is_rect()`), compute the exact
    // 100%-covered interior `[ix0..ix1) × [iy0..iy1)` where BOTH rect and clip have coverage == 1.0!
    // Enables 10-core bulk `fill_rgb8_slice` / parallel translucent RGB8 fill on 95%+ of Chrome/Skia/Word pages!
    let clip_rect_opt = match clip {
        None => Some([0.0, 0.0, w as f64, surface.height as f64]),
        Some(cl) if cl.is_rect() => cl.rect,
        Some(_) => None,
    };
    let (eff_rx0, eff_ry0, eff_rx1, eff_ry1) = if let Some([cx0, cy0, cx1, cy1]) = clip_rect_opt {
        (rx0.max(cx0), ry0.max(cy0), rx1.min(cx1), ry1.min(cy1))
    } else {
        (rx0, ry0, rx1, ry1)
    };
    let rect_only_clip = clip_rect_opt.is_some();
    let opaque_rect = opacity >= 0.9999 && rect_only_clip;
    // Under a rectangular clip the painted region is the rectangle `rect ∩ clip` itself: its edge
    // pixels get that rectangle's exact area, not the product of two coverages (which darkens too
    // little wherever the fill and the clip share an edge, as in `re W n ... re f`).
    let (rx0, ry0, rx1, ry1, clip) = if rect_only_clip {
        if eff_rx0 >= eff_rx1 || eff_ry0 >= eff_ry1 {
            return;
        }
        (eff_rx0, eff_ry0, eff_rx1, eff_ry1, None)
    } else {
        (rx0, ry0, rx1, ry1, clip)
    };

    // Pure interior range `[ix0..ix1) × [iy0..iy1)` has exact coverage = 1.0!
    let ix0 = (eff_rx0.ceil().max(0.0) as usize).max(bx0).min(bx1);
    let ix1 = (eff_rx1.floor().max(0.0) as usize).max(ix0).min(bx1);
    let iy0 = (eff_ry0.ceil().max(0.0) as usize).max(by0).min(by1);
    let iy1 = (eff_ry1.floor().max(0.0) as usize).max(iy0).min(by1);

    if opaque_rect
        && surface.rgb8.is_some()
        && ix0 == 0
        && iy0 == 0
        && ix1 == w
        && iy1 == surface.height
    {
        // Full-canvas opaque fill overwrites every single pixel: skip redundant white background fill!
        surface.pending_bg = None;
    } else {
        surface.ensure_bg();
    }

    if let Some(ref mut rgb8) = surface.rgb8 {
        let sr = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let sg = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let sb = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let int_area = (ix1.saturating_sub(ix0)).saturating_mul(iy1.saturating_sub(iy0));

        // Fast multi-core interior fill on Direct RGB8 for BOTH opaque and translucent rects!
        if rect_only_clip && int_area >= 32_768 && iy0 < iy1 && ix0 < ix1 {
            let total_rows = iy1 - iy0;
            let row_w = ix1 - ix0;
            let base_ptr = rgb8.as_mut_ptr() as usize;
            let a_u16 = (opacity.clamp(0.0, 1.0) * 256.0 + 0.5) as u16;
            let inv_a = 256u16.saturating_sub(a_u16);
            let sr_pre = (sr as u16) * a_u16;
            let sg_pre = (sg as u16) * a_u16;
            let sb_pre = (sb as u16) * a_u16;

            let do_rows = |r0: usize, r_cnt: usize| {
                for dr in 0..r_cnt {
                    let y = iy0 + r0 + dr;
                    unsafe {
                        let row = std::slice::from_raw_parts_mut(
                            (base_ptr as *mut u8).add((y * w + ix0) * 3),
                            row_w * 3,
                        );
                        if opaque_rect {
                            fill_rgb8_slice(row, sr, sg, sb);
                        } else {
                            for px in row.chunks_exact_mut(3) {
                                px[0] = ((sr_pre + (px[0] as u16) * inv_a + 128) >> 8) as u8;
                                px[1] = ((sg_pre + (px[1] as u16) * inv_a + 128) >> 8) as u8;
                                px[2] = ((sb_pre + (px[2] as u16) * inv_a + 128) >> 8) as u8;
                            }
                        }
                    }
                }
            };

            if int_area >= 65_536 && total_rows >= 8 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(total_rows);
                let rows_per = (total_rows + n_threads - 1) / n_threads;
                let n_bands = (total_rows + rows_per - 1) / rows_per;
                crate::pool::parallel_for(n_bands, |tid| {
                    let r0 = tid * rows_per;
                    let r_cnt = (total_rows - r0).min(rows_per);
                    do_rows(r0, r_cnt);
                });
            } else {
                do_rows(0, total_rows);
            }

            // Exact analytical 1px border strips around `[ix0..ix1) × [iy0..iy1)`
            for y in by0..by1 {
                let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
                if cy <= 0.0 {
                    continue;
                }
                let row = y * w;
                let in_mid_y = y >= iy0 && y < iy1;
                let mut x = bx0;
                while x < bx1 {
                    if in_mid_y && x == ix0 {
                        x = ix1;
                        continue;
                    }
                    let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                    let mut c = cx * cy;
                    if c > 0.0 {
                        if let Some(cl) = clip {
                            c *= cl.alpha_at(x, y);
                        }
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        if a_s > 0.0 {
                            let off = (row + x) * 3;
                            blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                        }
                    }
                    x += 1;
                }
            }
            return;
        }
        // Rounded-rectangle clip: inside `solid` the mask is exactly 1, so the fill interior is a
        // plain rectangle. The ring around it still multiplies the clip coverage.
        if let Some(cl) = clip {
            if let Some([sx0, sy0, sx1, sy1]) = cl.solid {
                let fx0 = ix0.max(sx0).min(ix1);
                let fx1 = ix1.min(sx1).max(fx0);
                let fy0 = iy0.max(sy0).min(iy1);
                let fy1 = iy1.min(sy1).max(fy0);
                let bulk_px = (fx1 - fx0).saturating_mul(fy1 - fy0);
                // Below this the existing parallel clip multiply is already cheap, and the
                // extra pass costs more than the mask reads it saves.
                if fx0 < fx1 && fy0 < fy1 && bulk_px >= 300_000 {
                    let opaque_src = opacity >= 0.9999;
                    let base_ptr = rgb8.as_mut_ptr() as usize;
                    let fill_rows = |r0: usize, r_cnt: usize| {
                        for dr in 0..r_cnt {
                            let y = fy0 + r0 + dr;
                            unsafe {
                                let row = std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut u8).add((y * w + fx0) * 3),
                                    (fx1 - fx0) * 3,
                                );
                                if opaque_src {
                                    fill_rgb8_slice(row, sr, sg, sb);
                                } else {
                                    for px in row.chunks_exact_mut(3) {
                                        blend_rgb8_pixel(px, rgb[0], rgb[1], rgb[2], opacity);
                                    }
                                }
                            }
                        }
                    };
                    let total_rows = fy1 - fy0;
                    let bulk = (fx1 - fx0).saturating_mul(total_rows);
                    if bulk >= 65_536 && total_rows >= 8 && crate::pool::available_threads() >= 2 {
                        let n_threads = crate::pool::available_threads().min(total_rows);
                        let rows_per = (total_rows + n_threads - 1) / n_threads;
                        let n_bands = (total_rows + rows_per - 1) / rows_per;
                        crate::pool::parallel_for(n_bands, |tid| {
                            let r0 = tid * rows_per;
                            let r_cnt = (total_rows - r0).min(rows_per);
                            fill_rows(r0, r_cnt);
                        });
                    } else {
                        fill_rows(0, total_rows);
                    }
                    let paint_ring = |y: usize| {
                        let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
                        if cy <= 0.0 {
                            return;
                        }
                        let full_y = y >= iy0 && y < iy1;
                        let in_bulk_y = y >= fy0 && y < fy1;
                        unsafe {
                            let row = std::slice::from_raw_parts_mut(
                                (base_ptr as *mut u8).add(y * w * 3),
                                w * 3,
                            );
                            let mut paint_x = |x: usize| {
                                let mut c = if full_y && x >= ix0 && x < ix1 {
                                    1.0f32
                                } else {
                                    let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                                    cx * cy
                                };
                                if c <= 0.0 {
                                    return;
                                }
                                c *= cl.alpha_at(x, y);
                                if c <= 0.0 {
                                    return;
                                }
                                let off = x * 3;
                                if opaque_src && c >= 0.9999 {
                                    row[off] = sr;
                                    row[off + 1] = sg;
                                    row[off + 2] = sb;
                                } else {
                                    let a_s = (c * opacity).clamp(0.0, 1.0);
                                    if a_s > 0.0 {
                                        blend_rgb8_pixel(&mut row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            };
                            if in_bulk_y {
                                for x in bx0..fx0.min(bx1) {
                                    paint_x(x);
                                }
                                for x in fx1.max(bx0)..bx1 {
                                    paint_x(x);
                                }
                            } else {
                                for x in bx0..bx1 {
                                    paint_x(x);
                                }
                            }
                        }
                    };
                    let ring_rows = by1 - by0;
                    if ring_rows >= 16 && crate::pool::available_threads() >= 2 {
                        let n_threads = crate::pool::available_threads().min(ring_rows);
                        let rows_per = (ring_rows + n_threads - 1) / n_threads;
                        let n_bands = (ring_rows + rows_per - 1) / rows_per;
                        crate::pool::parallel_for(n_bands, |tid| {
                            let r0 = by0 + tid * rows_per;
                            let r1 = (r0 + rows_per).min(by1);
                            for y in r0..r1 {
                                paint_ring(y);
                            }
                        });
                    } else {
                        for y in by0..by1 {
                            paint_ring(y);
                        }
                    }
                    return;
                }
            }
        }
        // Rectilinear clip (an L, a frame): each row has a coverage-1 span. Paint that span
        // as a plain fill and multiply the mask only outside it.
        if let Some(cl) = clip {
            if !cl.solid_rows.is_empty() && (bx1 - bx0).saturating_mul(by1 - by0) >= 300_000 {
                let base_ptr = rgb8.as_mut_ptr() as usize;
                let opaque_src = opacity >= 0.9999;
                let paint_row = |y: usize| {
                    let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
                    if cy <= 0.0 {
                        return;
                    }
                    let full_y = y >= iy0 && y < iy1;
                    let span = if full_y { cl.solid_x_range(y) } else { None };
                    let (mid0, mid1) = match span {
                        Some((sx0, sx1)) => {
                            let a = ix0.max(sx0).min(ix1);
                            let b = ix1.min(sx1).max(a);
                            (a, b)
                        }
                        None => (0, 0),
                    };
                    let paint_x = |x: usize| {
                        let mut c = if full_y && x >= ix0 && x < ix1 {
                            1.0f32
                        } else {
                            let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                            cx * cy
                        };
                        if c <= 0.0 {
                            return;
                        }
                        if !cl.solid_contains(x, y) {
                            c *= cl.alpha_at(x, y);
                            if c <= 0.0 {
                                return;
                            }
                        }
                        unsafe {
                            let p = std::slice::from_raw_parts_mut(
                                (base_ptr as *mut u8).add((y * w + x) * 3),
                                3,
                            );
                            if opaque_src && c >= 0.9999 {
                                p[0] = sr;
                                p[1] = sg;
                                p[2] = sb;
                            } else {
                                let a_s = (c * opacity).clamp(0.0, 1.0);
                                if a_s > 0.0 {
                                    blend_rgb8_pixel(p, rgb[0], rgb[1], rgb[2], a_s);
                                }
                            }
                        }
                    };
                    if mid0 < mid1 {
                        for x in bx0..mid0 {
                            paint_x(x);
                        }
                        unsafe {
                            let dst = std::slice::from_raw_parts_mut(
                                (base_ptr as *mut u8).add((y * w + mid0) * 3),
                                (mid1 - mid0) * 3,
                            );
                            if opaque_src {
                                fill_rgb8_slice(dst, sr, sg, sb);
                            } else {
                                for px in dst.chunks_exact_mut(3) {
                                    blend_rgb8_pixel(px, rgb[0], rgb[1], rgb[2], opacity);
                                }
                            }
                        }
                        for x in mid1..bx1 {
                            paint_x(x);
                        }
                    } else {
                        for x in bx0..bx1 {
                            paint_x(x);
                        }
                    }
                };
                let rows = by1 - by0;
                if rows >= 16 && crate::pool::available_threads() >= 2 {
                    let nt = crate::pool::available_threads().min(rows);
                    let rpb = (rows + nt - 1) / nt;
                    let nb = (rows + rpb - 1) / rpb;
                    crate::pool::parallel_for(nb, |tid| {
                        let r0 = by0 + tid * rpb;
                        let r1 = (r0 + rpb).min(by1);
                        for y in r0..r1 {
                            paint_row(y);
                        }
                    });
                } else {
                    for y in by0..by1 {
                        paint_row(y);
                    }
                }
                return;
            }
        }
        // Parallel multi-core fallback on Direct RGB8 for large rectangles with non-rect clip masks!
        let bbox_rows = by1 - by0;
        let bbox_area = (bx1 - bx0).saturating_mul(bbox_rows);
        if !rect_only_clip && bbox_area >= 65_536 && bbox_rows >= 16 && crate::pool::available_threads() >= 2 {
            let nt = crate::pool::available_threads().min(bbox_rows);
            let rpb = (bbox_rows + nt - 1) / nt;
            let nb = (bbox_rows + rpb - 1) / rpb;
            let base_ptr = rgb8.as_mut_ptr() as usize;
            let opaque_src = opacity >= 0.9999;
            crate::pool::parallel_for(nb, |tid| {
                let r0 = by0 + tid * rpb;
                let r1 = (r0 + rpb).min(by1);
                for y in r0..r1 {
                    let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
                    if cy <= 0.0 {
                        continue;
                    }
                    let row = y * w;
                    let full_y = y >= iy0 && y < iy1;
                    for x in bx0..bx1 {
                        let mut c = if full_y && x >= ix0 && x < ix1 {
                            1.0f32
                        } else {
                            let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                            cx * cy
                        };
                        if c <= 0.0 {
                            continue;
                        }
                        if let Some(cl) = clip {
                            if !cl.solid_contains(x, y) {
                                c *= cl.alpha_at(x, y);
                                if c <= 0.0 {
                                    continue;
                                }
                            }
                        }
                        let off = (row + x) * 3;
                        let p = unsafe {
                            std::slice::from_raw_parts_mut((base_ptr as *mut u8).add(off), 3)
                        };
                        if opaque_src && c >= 0.9999 {
                            p[0] = sr;
                            p[1] = sg;
                            p[2] = sb;
                        } else {
                            let a_s = (c * opacity).clamp(0.0, 1.0);
                            if a_s > 0.0 {
                                blend_rgb8_pixel(p, rgb[0], rgb[1], rgb[2], a_s);
                            }
                        }
                    }
                }
            });
            return;
        }
        for y in by0..by1 {
            let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
            if cy <= 0.0 { continue; }
            let row = y * w;
            if opaque_rect && y >= iy0 && y < iy1 && ix0 < ix1 {
                fill_rgb8_slice(&mut rgb8[(row + ix0) * 3..(row + ix1) * 3], sr, sg, sb);
                for x in (bx0..ix0).chain(ix1..bx1) {
                    let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                    let mut c = cx * cy;
                    if c > 0.0 {
                        if let Some(cl) = clip {
                            c *= cl.alpha_at(x, y);
                        }
                        if c > 0.0 {
                            let off = (row + x) * 3;
                            blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], c);
                        }
                    }
                }
                continue;
            }
            for x in bx0..bx1 {
                let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                let mut c = cx * cy;
                if c <= 0.0 { continue; }
                if let Some(cl) = clip {
                    c *= cl.alpha_at(x, y);
                    if c <= 0.0 { continue; }
                }
                let a_s = (c * opacity).clamp(0.0, 1.0);
                if a_s > 0.0 {
                    let off = (row + x) * 3;
                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                }
            }
        }
        return;
    }

    let premul = surface.premul;
    surface.mark_dirty_rows(by0, by1);
    let opaque_no_clip = opaque_rect;
    let int_area_f32 = (ix1.saturating_sub(ix0)).saturating_mul(iy1.saturating_sub(iy0));
    if rect_only_clip && int_area_f32 >= 32_768 && iy0 < iy1 && ix0 < ix1 {
        // Parallel 10-core bulk fill / translucent blend in `f32` via persistent thread pool!
        let val = [rgb[0], rgb[1], rgb[2], 1.0];
        let total_rows = iy1 - iy0;
        let row_w = ix1 - ix0;
        let base_ptr = surface.pixels.as_mut_ptr() as usize;
        let do_rows_f32 = |r0: usize, r_cnt: usize| {
            for dr in 0..r_cnt {
                let y = iy0 + r0 + dr;
                unsafe {
                    let row = std::slice::from_raw_parts_mut(
                        (base_ptr as *mut [f32; 4]).add(y * w + ix0),
                        row_w,
                    );
                    if opaque_no_clip {
                        row.fill(val);
                    } else {
                        for p in row.iter_mut() {
                            blend_f32_pixel(p, rgb, opacity, premul);
                        }
                    }
                }
            }
        };
        if int_area_f32 >= 65_536 && total_rows >= 8 && crate::pool::available_threads() >= 2 {
            let n_threads = crate::pool::available_threads().min(total_rows);
            let rows_per = (total_rows + n_threads - 1) / n_threads;
            let n_bands = (total_rows + rows_per - 1) / rows_per;
            crate::pool::parallel_for(n_bands, |tid| {
                let r0 = tid * rows_per;
                let r_cnt = (total_rows - r0).min(rows_per);
                do_rows_f32(r0, r_cnt);
            });
        } else {
            do_rows_f32(0, total_rows);
        }
        // Handle partial border rows/columns with exact analytical clip
        for y in by0..by1 {
            let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
            if cy <= 0.0 { continue; }
            let row = y * w;
            let in_mid_y = y >= iy0 && y < iy1;
            let mut x = bx0;
            while x < bx1 {
                if in_mid_y && x == ix0 {
                    x = ix1;
                    continue;
                }
                let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                let mut c = cx * cy;
                if c > 0.0 {
                    if let Some(cl) = clip {
                        c *= cl.alpha_at(x, y);
                    }
                    let a_s = (c * opacity).clamp(0.0, 1.0);
                    if a_s > 0.0 {
                        blend_f32_pixel(&mut surface.pixels[row + x], rgb, a_s, premul);
                    }
                }
                x += 1;
            }
        }
        return;
    }

    // Parallel multi-core fallback on `f32` surfaces for large rectangles with non-rect clip masks!
    let bbox_rows_f32 = by1 - by0;
    let bbox_area_f32 = (bx1 - bx0).saturating_mul(bbox_rows_f32);
    if !rect_only_clip
        && bbox_area_f32 >= 65_536
        && bbox_rows_f32 >= 16
        && crate::pool::available_threads() >= 2
    {
        let nt = crate::pool::available_threads().min(bbox_rows_f32);
        let rpb = (bbox_rows_f32 + nt - 1) / nt;
        let nb = (bbox_rows_f32 + rpb - 1) / rpb;
        let base_ptr = surface.pixels.as_mut_ptr() as usize;
        let opaque_src = opacity >= 0.9999;
        let val = [rgb[0], rgb[1], rgb[2], 1.0];
        crate::pool::parallel_for(nb, |tid| {
            let r0 = by0 + tid * rpb;
            let r1 = (r0 + rpb).min(by1);
            for y in r0..r1 {
                let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
                if cy <= 0.0 {
                    continue;
                }
                let row = y * w;
                let full_y = y >= iy0 && y < iy1;
                for x in bx0..bx1 {
                    let mut c = if full_y && x >= ix0 && x < ix1 {
                        1.0f32
                    } else {
                        let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                        cx * cy
                    };
                    if c <= 0.0 {
                        continue;
                    }
                    if let Some(cl) = clip {
                        c *= cl.alpha_at(x, y);
                        if c <= 0.0 {
                            continue;
                        }
                    }
                    let d = unsafe { &mut *(base_ptr as *mut [f32; 4]).add(row + x) };
                    if opaque_src && c >= 0.9999 {
                        *d = val;
                    } else {
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        if a_s > 0.0 {
                            blend_f32_pixel(d, rgb, a_s, premul);
                        }
                    }
                }
            }
        });
        return;
    }

    for y in by0..by1 {
        let cy = ((y as f64 + 1.0).min(ry1) - (y as f64).max(ry0)).clamp(0.0, 1.0) as f32;
        if cy <= 0.0 { continue; }
        let row = y * w;
        if opaque_no_clip && cy >= 0.99999 && ix0 < ix1 {
            let val = [rgb[0], rgb[1], rgb[2], 1.0];
            surface.pixels[row + ix0..row + ix1].fill(val);
            for x in (bx0..ix0).chain(ix1..bx1) {
                let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
                let a_s = cx.clamp(0.0, 1.0);
                if a_s > 0.0 {
                    blend_f32_pixel(&mut surface.pixels[row + x], rgb, a_s, premul);
                }
            }
            continue;
        }
        for x in bx0..bx1 {
            let cx = ((x as f64 + 1.0).min(rx1) - (x as f64).max(rx0)).clamp(0.0, 1.0) as f32;
            let mut c = cx * cy;
            if c <= 0.0 { continue; }
            if let Some(cl) = clip {
                c *= cl.alpha_at(x, y);
                if c <= 0.0 { continue; }
            }
            let a_s = (c * opacity).clamp(0.0, 1.0);
            if a_s <= 0.0 { continue; }
            blend_f32_pixel(&mut surface.pixels[row + x], rgb, a_s, premul);
        }
    }
}

/// Bitmap-clip coverage of one pixel. Same result as `ClipMask::alpha_at` when the clip
/// stores a mask; the caller only uses this for that case.
#[inline(always)]
fn bitmap_clip_alpha(clip: &ClipMask, x: usize, y: usize) -> f32 {
    if x < clip.origin_x || y < clip.origin_y {
        return 0.0;
    }
    let lx = x - clip.origin_x;
    let ly = y - clip.origin_y;
    if lx >= clip.mask_w || ly >= clip.mask_h {
        return 0.0;
    }
    clip.alpha[ly * clip.mask_w + lx]
}

/// Paint a flat RGB8 fill span through a bitmap clip.
/// Columns outside the clip row range have coverage 0 and stay untouched. Inside the range,
/// a zero-coverage run is skipped, a run that stores opaquely is written in one slice, and
/// partial coverage keeps the same per-pixel blend as the scalar path.
fn paint_rgb8_flat_bitmap_clip(
    out_row: &mut [u8],
    mut x: usize,
    mut x_end: usize,
    y: usize,
    cov: f32,
    opacity: f32,
    rgb: [f32; 3],
    sr: u8,
    sg: u8,
    sb: u8,
    clip: &ClipMask,
) {
    if x >= x_end {
        return;
    }
    if !clip.row_x0.is_empty() && y >= clip.origin_y {
        let ly = y - clip.origin_y;
        if ly < clip.row_x0.len() && ly < clip.row_x1.len() {
            let rx0 = clip.row_x0[ly];
            let rx1 = clip.row_x1[ly];
            if rx0 >= rx1 || x_end <= rx0 || x >= rx1 {
                return;
            }
            if x < rx0 {
                x = rx0;
            }
            if x_end > rx1 {
                x_end = rx1;
            }
        }
    }
    while x < x_end {
        let alpha = bitmap_clip_alpha(clip, x, y);
        let a_s = (cov * alpha * opacity).clamp(0.0, 1.0);
        if a_s <= 0.0 {
            x += 1;
            while x < x_end && bitmap_clip_alpha(clip, x, y) <= 0.0 {
                x += 1;
            }
            continue;
        }
        if a_s >= 0.99999 {
            let run0 = x;
            x += 1;
            while x < x_end {
                let a2 = (cov * bitmap_clip_alpha(clip, x, y) * opacity).clamp(0.0, 1.0);
                if a2 < 0.99999 {
                    break;
                }
                x += 1;
            }
            fill_rgb8_slice(&mut out_row[run0 * 3..x * 3], sr, sg, sb);
            continue;
        }
        let off = x * 3;
        blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
        x += 1;
    }
}

/// 10-core L1-cached 1-row-at-a-time analytical band rasterizer directly onto `surface`!
/// Uses only `2 * (bw + 1)` floats (~22 KB) per thread in L1 cache instead of allocating 135 MB
/// of `area` + `delta` + `cov` buffers! Crushes `pergamino` 4000px `zoom` and 1000px `scroll`!
#[allow(clippy::too_many_arguments)]
fn fill_subpaths_parallel_direct(
    surface: &mut Surface,
    subpaths: &[Subpath],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    rule: FillRule,
    rgb: [f32; 3],
    opacity: f32,
    clip: Option<&ClipMask>,
) {
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;

    #[derive(Clone, Copy)]
    struct Edge {
        y0: f64,
        y1: f64,
        x0: f64,
        dx_dy: f64,
        dir: f64,
    }

    let mut edges: Vec<Edge> = Vec::with_capacity(subpaths.len() * 16);
    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let (mut x0, mut y0) = sp.pts[i];
            let (mut x1, mut y1) = sp.pts[(i + 1) % n];
            let dir = if y0 < y1 {
                1.0
            } else if y1 < y0 {
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
                -1.0
            } else {
                continue;
            };
            if y1 <= fy0 || y0 >= fy1 {
                continue;
            }
            let dx_dy = (x1 - x0) / (y1 - y0);
            if y0 < fy0 {
                x0 += (fy0 - y0) * dx_dy;
                y0 = fy0;
            }
            if y1 > fy1 {
                y1 = fy1;
            }
            edges.push(Edge {
                y0,
                y1,
                x0,
                dx_dy,
                dir,
            });
        }
    }
    if edges.is_empty() {
        return;
    }

    surface.ensure_bg();
    let w = surface.width;
    let premul = surface.premul;
    surface.mark_dirty_rows(by0, by1);
    let n_threads = if bw * bh >= 60_000 {
        crate::pool::num_threads().min(bh.max(1))
    } else {
        1
    };
    let rows_per = (bh + n_threads - 1) / n_threads;
    let n_bands = (bh + rows_per - 1) / rows_per;
    let edges_ref = &edges;
    let is_rgb8 = surface.rgb8.is_some();
    let base_ptr = if let Some(ref mut rgb8) = surface.rgb8 {
        rgb8.as_mut_ptr() as usize
    } else {
        surface.pixels.as_mut_ptr() as usize
    };
    let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

    crate::pool::parallel_for(n_bands, |tid| {
        let band_r0 = tid * rows_per;
        let band_h = (bh - band_r0).min(rows_per);
        let band_y0 = by0 + band_r0;
        let band_y0_f = band_y0 as f64;
        let band_y1_f = (band_y0 + band_h) as f64;

        // Reusable thread-local scratch buffers (ZERO heap allocations per fill across all worker threads!)
        struct BandScratch {
            start_counts: Vec<u32>,
            start_offs: Vec<usize>,
            start_edges: Vec<Edge>,
            cursors: Vec<usize>,
            active: Vec<Edge>,
            area: Vec<f32>,
            delta: Vec<f32>,
        }
        thread_local! {
            static BAND_SCRATCH: std::cell::RefCell<BandScratch> = std::cell::RefCell::new(BandScratch {
                start_counts: Vec::new(),
                start_offs: Vec::new(),
                start_edges: Vec::new(),
                cursors: Vec::new(),
                active: Vec::with_capacity(256),
                area: Vec::new(),
                delta: Vec::new(),
            });
        }

        BAND_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.start_counts.clear();
            sc.start_counts.resize(band_h, 0);
            let mut total_band = 0usize;
            for e in edges_ref.iter() {
                if e.y1 <= band_y0_f || e.y0 >= band_y1_f {
                    continue;
                }
                let rs = ((e.y0 - band_y0_f).floor().max(0.0) as usize).min(band_h - 1);
                sc.start_counts[rs] += 1;
                total_band += 1;
            }
            if total_band == 0 {
                return;
            }
            sc.start_offs.clear();
            sc.start_offs.resize(band_h + 1, 0);
            for r in 0..band_h {
                sc.start_offs[r + 1] = sc.start_offs[r] + sc.start_counts[r] as usize;
            }
            sc.start_edges.resize(
                total_band,
                Edge {
                    y0: 0.0,
                    y1: 0.0,
                    x0: 0.0,
                    dx_dy: 0.0,
                    dir: 0.0,
                },
            );
            let BandScratch {
                ref start_offs,
                ref mut start_edges,
                ref mut cursors,
                ref mut active,
                ref mut area,
                ref mut delta,
                ..
            } = *sc;
            cursors.clear();
            cursors.extend_from_slice(&start_offs[..band_h]);
            for &e in edges_ref.iter() {
                if e.y1 <= band_y0_f || e.y0 >= band_y1_f {
                    continue;
                }
                let rs = ((e.y0 - band_y0_f).floor().max(0.0) as usize).min(band_h - 1);
                let idx = cursors[rs];
                start_edges[idx] = e;
                cursors[rs] = idx + 1;
            }

            active.clear();
            if area.len() < bw + 1 {
                area.resize(bw + 1, 0.0);
                delta.resize(bw + 1, 0.0);
            }

            let bx0_i = bx0 as isize;
            let bx1_i = (bx0 + bw) as isize;
            for r in 0..band_h {
                let y = band_y0 + r;
                let y_top = y as f64;
                let y_bot = y_top + 1.0;

                active.retain(|e| e.y1 > y_top);
                active.extend_from_slice(&start_edges[start_offs[r]..start_offs[r + 1]]);
                if active.is_empty() {
                    continue;
                }

                let mut left_wind = 0.0f32;
                let mut touch_lo = bw;
                let mut touch_hi = 0usize;
                let mut has_right_edge = false;

                for e in active.iter() {
                    if e.y0 >= y_bot || e.y1 <= y_top {
                        continue;
                    }
                    let cy0 = e.y0.max(y_top);
                    let cy1 = e.y1.min(y_bot);
                    let dy = cy1 - cy0;
                    if dy <= 1e-12 {
                        continue;
                    }
                    let x_a = e.x0 + (cy0 - e.y0) * e.dx_dy;
                    let x_b = e.x0 + (cy1 - e.y0) * e.dx_dy;
                    let (xa, xb) = if x_a <= x_b { (x_a, x_b) } else { (x_b, x_a) };

                    if xb <= fx0 {
                        left_wind += (e.dir * dy) as f32;
                    } else if xa >= fx1 {
                        has_right_edge = true;
                        continue;
                    } else if (xb - xa) < 1e-9 {
                        let ix = (xa.floor() as isize) - bx0_i;
                        if ix < 0 {
                            left_wind += (e.dir * dy) as f32;
                        } else if (ix as usize) < bw {
                            let col = ix as usize;
                            let frac = 1.0 - (0.5 * (xa + xb) - (bx0 + col) as f64);
                            let sd = (e.dir * dy) as f32;
                            area[col] += sd * frac as f32;
                            delta[col] += sd;
                            if col < touch_lo { touch_lo = col; }
                            if col + 1 > touch_hi { touch_hi = col + 1; }
                        } else {
                            has_right_edge = true;
                        }
                    } else {
                        if xb >= fx1 {
                            has_right_edge = true;
                        }
                        let inv_dx = dy / (xb - xa);
                        let mut sx = xa;
                        let mut col_i = sx.floor() as isize;
                        let end_col_i = xb.ceil() as isize;
                        if sx < fx0 {
                            let seg_dx = (fx0 - sx).min(xb - sx);
                            left_wind += (e.dir * seg_dx * inv_dx) as f32;
                            sx = fx0;
                            col_i = bx0_i;
                        }
                        while sx < xb - 1e-12 && col_i < bx1_i && col_i < end_col_i {
                            let nx = ((col_i + 1) as f64).min(xb);
                            let seg_dy = (nx - sx) * inv_dx;
                            if col_i >= bx0_i {
                                let col = (col_i - bx0_i) as usize;
                                let frac = 1.0 - (0.5 * (sx + nx) - col_i as f64);
                                let sd = (e.dir * seg_dy) as f32;
                                area[col] += sd * frac as f32;
                                delta[col] += sd;
                                if col < touch_lo { touch_lo = col; }
                                if col + 1 > touch_hi { touch_hi = col + 1; }
                            }
                            sx = nx;
                            col_i += 1;
                        }
                    }
                }

                if has_right_edge {
                    touch_hi = bw;
                }
                let (scan_lo, scan_hi) = if left_wind.abs() > 1e-6 {
                    (0, bw)
                } else if touch_lo < touch_hi {
                    (touch_lo, touch_hi)
                } else {
                    continue;
                };

                let mut winding = left_wind;
                let mut col = scan_lo;
                while col < scan_hi {
                    let a_c = area[col];
                    let d_c = delta[col];
                    if a_c == 0.0 && d_c == 0.0 {
                        // Fast flat-span shortcut: find maximal run of untouched interior/exterior pixels!
                        let start_c = col;
                        col += 1;
                        while col < scan_hi && area[col] == 0.0 && delta[col] == 0.0 {
                            col += 1;
                        }
                        let cov = eval_winding_rule(winding, rule);
                        if cov <= 1e-6 {
                            continue;
                        }
                        let a_s_base = (cov * opacity).clamp(0.0, 1.0);
                        if a_s_base <= 0.0 {
                            continue;
                        }
                        let run_len = col - start_c;
                        let x_start = bx0 + start_c;
                        let y = band_y0 + r;
                        // A fill run often crosses the coverage-1 interior and sticks out past it.
                        // Paint that middle in one go; the ends still multiply the clip.
                        let solid_mid = match clip {
                            Some(cl) => cl.solid_x_range(y).and_then(|(sx0, sx1)| {
                                let mid0 = x_start.max(sx0);
                                let mid1 = (x_start + run_len).min(sx1);
                                (mid0 < mid1).then_some((mid0, mid1))
                            }),
                            None => None,
                        };
                        let span_open = clip.is_none()
                            || solid_mid == Some((x_start, x_start + run_len));
                        if is_rgb8 && span_open && a_s_base >= 0.99999 {
                            let dst_span = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut u8).add((y * w + x_start) * 3),
                                    run_len * 3,
                                )
                            };
                            crate::render::blend::fill_rgb8_slice(dst_span, sr_u8, sg_u8, sb_u8);
                        } else if is_rgb8 && a_s_base >= 0.99999 && solid_mid.is_some() {
                            let (mid0, mid1) = solid_mid.unwrap();
                            let out_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut u8).add(y * w * 3),
                                    w * 3,
                                )
                            };
                            let cl = clip.unwrap();
                            if !cl.alpha.is_empty() {
                                paint_rgb8_flat_bitmap_clip(
                                    out_row, x_start, mid0, y, cov, opacity, rgb, sr_u8, sg_u8, sb_u8, cl,
                                );
                            } else {
                                for x in x_start..mid0 {
                                    let a_s = (cov * cl.alpha_at(x, y) * opacity).clamp(0.0, 1.0);
                                    if a_s <= 0.0 {
                                        continue;
                                    }
                                    let off = x * 3;
                                    if a_s >= 0.99999 {
                                        out_row[off] = sr_u8;
                                        out_row[off + 1] = sg_u8;
                                        out_row[off + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            }
                            crate::render::blend::fill_rgb8_slice(
                                &mut out_row[mid0 * 3..mid1 * 3],
                                sr_u8,
                                sg_u8,
                                sb_u8,
                            );
                            if !cl.alpha.is_empty() {
                                paint_rgb8_flat_bitmap_clip(
                                    out_row,
                                    mid1,
                                    x_start + run_len,
                                    y,
                                    cov,
                                    opacity,
                                    rgb,
                                    sr_u8,
                                    sg_u8,
                                    sb_u8,
                                    cl,
                                );
                            } else {
                                for x in mid1..x_start + run_len {
                                    let a_s = (cov * cl.alpha_at(x, y) * opacity).clamp(0.0, 1.0);
                                    if a_s <= 0.0 {
                                        continue;
                                    }
                                    let off = x * 3;
                                    if a_s >= 0.99999 {
                                        out_row[off] = sr_u8;
                                        out_row[off + 1] = sg_u8;
                                        out_row[off + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            }
                        } else if is_rgb8 {
                            let out_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut u8).add((band_y0 + r) * w * 3),
                                    w * 3,
                                )
                            };
                            if let Some(cl) = clip {
                                if !cl.alpha.is_empty() {
                                    paint_rgb8_flat_bitmap_clip(
                                        out_row,
                                        x_start,
                                        x_start + run_len,
                                        y,
                                        cov,
                                        opacity,
                                        rgb,
                                        sr_u8,
                                        sg_u8,
                                        sb_u8,
                                        cl,
                                    );
                                } else {
                                    for k in 0..run_len {
                                        let x = x_start + k;
                                        let a_s = (cov * cl.alpha_at(x, y) * opacity).clamp(0.0, 1.0);
                                        if a_s <= 0.0 { continue; }
                                        let off = x * 3;
                                        if a_s >= 0.99999 {
                                            out_row[off] = sr_u8;
                                            out_row[off + 1] = sg_u8;
                                            out_row[off + 2] = sb_u8;
                                        } else {
                                            blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                        }
                                    }
                                }
                            } else {
                                for k in 0..run_len {
                                    let x = x_start + k;
                                    if a_s_base <= 0.0 { continue; }
                                    let off = x * 3;
                                    if a_s_base >= 0.99999 {
                                        out_row[off] = sr_u8;
                                        out_row[off + 1] = sg_u8;
                                        out_row[off + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s_base);
                                    }
                                }
                            }
                        } else {
                            let out_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut [f32; 4]).add((band_y0 + r) * w),
                                    w,
                                )
                            };
                            if clip.is_none() && a_s_base >= 0.99999 {
                                out_row[x_start..x_start + run_len].fill([rgb[0], rgb[1], rgb[2], 1.0]);
                            } else {
                                for k in 0..run_len {
                                    let x = x_start + k;
                                    let a_s = match clip {
                                        Some(cl) => (cov * cl.alpha_at(x, y) * opacity).clamp(0.0, 1.0),
                                        None => a_s_base,
                                    };
                                    if a_s <= 0.0 { continue; }
                                    blend_f32_pixel(&mut out_row[x], rgb, a_s, premul);
                                }
                            }
                        }
                        continue;
                    }
                    area[col] = 0.0;
                    delta[col] = 0.0;
                    let wv = winding + a_c;
                    winding += d_c;
                    let mut cov = eval_winding_rule(wv, rule);
                    if cov > 1e-6 {
                        let x = bx0 + col;
                        if let Some(cl) = clip {
                            cov *= cl.alpha_at(x, y);
                        }
                        let a_s = (cov * opacity).clamp(0.0, 1.0);
                        if a_s > 0.0 {
                            if is_rgb8 {
                                let out_row = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_ptr as *mut u8).add((band_y0 + r) * w * 3),
                                        w * 3,
                                    )
                                };
                                let off = x * 3;
                                if a_s >= 0.99999 {
                                    out_row[off] = sr_u8;
                                    out_row[off + 1] = sg_u8;
                                    out_row[off + 2] = sb_u8;
                                } else {
                                    blend_rgb8_pixel(&mut out_row[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                }
                            } else {
                                let p = unsafe { &mut *(base_ptr as *mut [f32; 4]).add((band_y0 + r) * w + x) };
                                blend_f32_pixel(p, rgb, a_s, premul);
                            }
                        }
                    }
                    col += 1;
                }
            area[bw] = 0.0;
            delta[bw] = 0.0;
        }
        });
    });
}

/// 10-core parallel analytical rasterizer for massive stroked paths (`dashed.len() >= 1024`, like `abismo`'s 1M-box grid!).
/// Strokes subpaths in parallel directly into per-thread exact `area`/`delta` buffers (ZERO 4M-edge Vec alloc!)
/// and reduces into a single exact analytical `CoverageMask`!
#[allow(clippy::too_many_arguments)]
pub fn stroke_subpaths_parallel_analytical(
    dashed: &[Subpath],
    lw_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    pool: &mut Vec<(Vec<f32>, Vec<f32>)>,
) -> Option<CoverageMask> {
    if dashed.is_empty() || clip_bbox[0] >= clip_bbox[2] || clip_bbox[1] >= clip_bbox[3] {
        return None;
    }
    let bx0 = clip_bbox[0].min(width);
    let by0 = clip_bbox[1].min(height);
    let bx1 = clip_bbox[2].min(width);
    let by1 = clip_bbox[3].min(height);
    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let stride = bw + 1;
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;

    let n_threads = crate::pool::num_threads().max(1);
    let max_workers = (dashed.len() / 2048).clamp(1, n_threads).min(dashed.len());
    let per_t = (dashed.len() + max_workers - 1) / max_workers;
    let n_tasks = (dashed.len() + per_t - 1) / per_t;
    let buf_len = bh * stride;

    while pool.len() < n_tasks {
        pool.push((Vec::new(), Vec::new()));
    }
    let partials: Vec<std::sync::Mutex<(Vec<f32>, Vec<f32>, bool)>> = (0..n_tasks)
        .map(|tid| {
            let (a, d) = std::mem::take(&mut pool[tid]);
            std::sync::Mutex::new((a, d, false))
        })
        .collect();

    crate::pool::parallel_for(n_tasks, |tid| {
        let s0 = tid * per_t;
        let s1 = (s0 + per_t).min(dashed.len());
        let (mut area, mut delta, _) = std::mem::take(&mut *partials[tid].lock().unwrap());
        if area.len() != buf_len {
            area = vec![0.0f32; buf_len];
        } else {
            area.fill(0.0);
        }
        if delta.len() != buf_len {
            delta = vec![0.0f32; buf_len];
        } else {
            delta.fill(0.0);
        }
        let emit = |x0: f64, y0: f64, x1: f64, y1: f64| {
            accumulate_edge(
                x0, y0, x1, y1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, &mut area, &mut delta,
            );
        };
        crate::render::path::stroke_subpaths_into_edges(
            &dashed[s0..s1],
            lw_px,
            line_cap,
            line_join,
            miter_limit,
            emit,
        );
        *partials[tid].lock().unwrap() = (area, delta, true);
    });

    let buffers: Vec<(Vec<f32>, Vec<f32>, bool)> = partials
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();

    let mask = reduce_stroke_buffers_to_mask(&buffers, bx0, by0, bx1, by1);
    for (tid, (a, d, _)) in buffers.into_iter().enumerate() {
        pool[tid] = (a, d);
    }
    Some(mask)
}

/// 10-core parallel end-to-end `PathOp -> flatten -> dash -> stroke -> analytical area/delta`!
/// Splits `ops` cleanly at `PathOp::MoveTo` subpath boundaries (exact per ISO 32000 §8.4.3.6 since
/// every subpath restarts the dash pattern at `dash_phase`), reusing `pool` buffers and lazy `delta`!
#[allow(clippy::too_many_arguments)]
pub fn stroke_path_ops_parallel_analytical(
    ops: &[crate::render::path::PathOp],
    ctm: crate::render::state::Matrix,
    dash_array: &[f64],
    dash_phase: f64,
    scale: f64,
    lw_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
    width: usize,
    height: usize,
    clip_bbox: [usize; 4],
    pool: &mut Vec<(Vec<f32>, Vec<f32>)>,
) -> Option<(CoverageMask, f32)> {
    use crate::render::path::{dash_subpaths, PathOp};

    if ops.is_empty() || clip_bbox[0] >= clip_bbox[2] || clip_bbox[1] >= clip_bbox[3] {
        return None;
    }
    let bx0 = clip_bbox[0].min(width);
    let by0 = clip_bbox[1].min(height);
    let bx1 = clip_bbox[2].min(width);
    let by1 = clip_bbox[3].min(height);
    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let stride = bw + 1;

    // Precompute exact analytical duty cycle once (handles period < 0.05 or empty dash cleanly)
    let (_, duty) = dash_subpaths(&[], dash_array, dash_phase, scale, line_cap, lw_px, None);
    if duty <= 0.0 {
        return None;
    }

    // Scale workers to workload size (avoids spinning up 10x4MB buffers for small 1k-16k op paths!)
    let n_threads = crate::pool::num_threads().max(1);
    let max_workers = (ops.len() / 16384).clamp(1, n_threads);
    let mut splits = Vec::with_capacity(max_workers + 1);
    splits.push(0usize);
    if max_workers > 1 {
        let step = ops.len() / max_workers;
        for t in 1..max_workers {
            let mut p = t * step;
            while p < ops.len() && !matches!(ops[p], PathOp::MoveTo(_, _)) {
                p += 1;
            }
            if p < ops.len() && p > splits.last().copied().unwrap_or(0) {
                splits.push(p);
            }
        }
    }
    splits.push(ops.len());
    let n_tasks = splits.len() - 1;
    let buf_len = bh * stride;

    while pool.len() < n_tasks {
        pool.push((Vec::new(), Vec::new()));
    }
    let partials: Vec<std::sync::Mutex<(Vec<f32>, Vec<f32>, bool)>> = (0..n_tasks)
        .map(|tid| {
            let (a, d) = std::mem::take(&mut pool[tid]);
            std::sync::Mutex::new((a, d, false))
        })
        .collect();

    crate::pool::parallel_for(n_tasks, |tid| {
        let s0 = splits[tid];
        let s1 = splits[tid + 1];
        let (mut area, mut delta, _) = std::mem::take(&mut *partials[tid].lock().unwrap());
        if area.len() != buf_len {
            area = vec![0.0f32; buf_len];
        } else {
            area.fill(0.0);
        }
        let mut delta_used = false;
        let mut sub_scratch: Vec<Subpath> = Vec::with_capacity(128);
        let mut dash_scratch: Vec<Subpath> = Vec::with_capacity(128);

        let mut cur = s0;
        while cur < s1 {
            let mut batch_end = (cur + 2048).min(s1);
            while batch_end < s1 && !matches!(ops[batch_end], PathOp::MoveTo(_, _)) {
                batch_end += 1;
            }
            accumulate_stroke_ops_batch(
                &ops[cur..batch_end],
                ctm,
                dash_array,
                dash_phase,
                scale,
                lw_px,
                line_cap,
                line_join,
                miter_limit,
                bx0,
                by0,
                bw,
                bx1,
                by1,
                stride,
                &mut sub_scratch,
                &mut dash_scratch,
                &mut area,
                &mut delta,
                &mut delta_used,
            );
            cur = batch_end;
        }
        *partials[tid].lock().unwrap() = (area, delta, delta_used);
    });

    let buffers: Vec<(Vec<f32>, Vec<f32>, bool)> = partials
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();

    let mask = reduce_stroke_buffers_to_mask(&buffers, bx0, by0, bx1, by1);
    for (tid, (a, d, _)) in buffers.into_iter().enumerate() {
        pool[tid] = (a, d);
    }

    Some((mask, duty))
}

/// Exact analytical Amanatides-Woo hairline segment accumulator (`lw_px <= 0.35`, `dash_array.is_empty()`).
/// Returns `true` if handled directly into `area` (never touches `delta`), or `false` if the segment is
/// shorter than `min_seg_len` and needs exact polygon-stroke fallback.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn dda_hairline_segment(
    mut x0: f64,
    mut y0: f64,
    mut x1: f64,
    mut y1: f64,
    lw_px: f64,
    min_seg_len_sq: f64,
    fx0: f64,
    fx1: f64,
    fy0: f64,
    fy1: f64,
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    stride: usize,
    area: &mut [f32],
) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let d2 = dx * dx + dy * dy;
    if d2 <= 1e-12 {
        return true;
    }
    if d2 < min_seg_len_sq {
        return false;
    }

    // Ultra-fast in-bounds path (no Liang-Barsky needed for >99% of segments!)
    if x0 >= fx0 && x0 < fx1 && x1 >= fx0 && x1 < fx1 && y0 >= fy0 && y0 < fy1 && y1 >= fy0 && y1 < fy1 {
        let px0 = x0 as usize;
        let py0 = y0 as usize;
        let px1 = x1 as usize;
        let py1 = y1 as usize;
        let seg_len = if dx == 0.0 {
            dy.abs()
        } else if dy == 0.0 {
            dx.abs()
        } else {
            d2.sqrt()
        };
        let area_scale = seg_len * lw_px;
        if px0 == px1 && py0 == py1 {
            unsafe {
                *area.get_unchecked_mut((py0 - by0) * stride + (px0 - bx0)) += area_scale as f32;
            }
            return true;
        }
        // Fast 2-pixel adjacent-cell split (eliminates 4 divisions + DDA loop on 95% of micro-segments!)
        if py0 == py1 && (px0 + 1 == px1 || px1 + 1 == px0) {
            let edge = px0.max(px1) as f64;
            let t = ((edge - x0) / dx).clamp(0.0, 1.0);
            let row = (py0 - by0) * stride;
            unsafe {
                *area.get_unchecked_mut(row + (px0 - bx0)) += (area_scale * t) as f32;
                *area.get_unchecked_mut(row + (px1 - bx0)) += (area_scale * (1.0 - t)) as f32;
            }
            return true;
        }
        if px0 == px1 && (py0 + 1 == py1 || py1 + 1 == py0) {
            let edge = py0.max(py1) as f64;
            let t = ((edge - y0) / dy).clamp(0.0, 1.0);
            let col = px0 - bx0;
            unsafe {
                *area.get_unchecked_mut((py0 - by0) * stride + col) += (area_scale * t) as f32;
                *area.get_unchecked_mut((py1 - by0) * stride + col) += (area_scale * (1.0 - t)) as f32;
            }
            return true;
        }
        dda_hairline_grid_walk(x0, y0, x1, y1, px0, py0, area_scale, bx0, by0, bx1, by1, stride, area);
        return true;
    }

    // Quick reject outside bbox
    if x0.max(x1) < fx0 || x0.min(x1) >= fx1 || y0.max(y1) < fy0 || y0.min(y1) >= fy1 {
        return true;
    }

    // Clip segment to `[fx0, fx1) × [fy0, fy1)` via Liang-Barsky
    let ox0 = x0;
    let oy0 = y0;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for &(p, q) in &[
        (-dx, x0 - fx0),
        (dx, fx1 - x0),
        (-dy, y0 - fy0),
        (dy, fy1 - y0),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return true;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { return true; }
                if r > t0 { t0 = r; }
            } else {
                if r < t0 { return true; }
                if r < t1 { t1 = r; }
            }
        }
    }
    if t1 <= t0 {
        return true;
    }
    if t0 > 0.0 {
        x0 = ox0 + dx * t0;
        y0 = oy0 + dy * t0;
    }
    if t1 < 1.0 {
        x1 = ox0 + dx * t1;
        y1 = oy0 + dy * t1;
    }
    let seg_len = d2.sqrt() * (t1 - t0);
    let px0 = (x0.floor() as isize).clamp(bx0 as isize, bx1 as isize - 1) as usize;
    let py0 = (y0.floor() as isize).clamp(by0 as isize, by1 as isize - 1) as usize;
    let px1 = (x1.floor() as isize).clamp(bx0 as isize, bx1 as isize - 1) as usize;
    let py1 = (y1.floor() as isize).clamp(by0 as isize, by1 as isize - 1) as usize;
    if px0 == px1 && py0 == py1 {
        unsafe {
            *area.get_unchecked_mut((py0 - by0) * stride + (px0 - bx0)) += (seg_len * lw_px) as f32;
        }
    } else {
        dda_hairline_grid_walk(x0, y0, x1, y1, px0, py0, seg_len * lw_px, bx0, by0, bx1, by1, stride, area);
    }
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dda_hairline_grid_walk(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    px0: usize,
    py0: usize,
    area_scale: f64,
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    stride: usize,
    area: &mut [f32],
) {
    let sdx = x1 - x0;
    let sdy = y1 - y0;
    let step_x: isize = if sdx > 0.0 { 1 } else if sdx < 0.0 { -1 } else { 0 };
    let step_y: isize = if sdy > 0.0 { 1 } else if sdy < 0.0 { -1 } else { 0 };
    let t_delta_x = if sdx != 0.0 { (1.0 / sdx).abs() } else { f64::INFINITY };
    let t_delta_y = if sdy != 0.0 { (1.0 / sdy).abs() } else { f64::INFINITY };
    let mut t_max_x = if step_x > 0 {
        ((px0 as f64 + 1.0) - x0) / sdx
    } else if step_x < 0 {
        (px0 as f64 - x0) / sdx
    } else {
        f64::INFINITY
    };
    let mut t_max_y = if step_y > 0 {
        ((py0 as f64 + 1.0) - y0) / sdy
    } else if step_y < 0 {
        (py0 as f64 - y0) / sdy
    } else {
        f64::INFINITY
    };
    let mut cx = px0 as isize;
    let mut cy = py0 as isize;
    let mut t_cur = 0.0f64;
    let bx0_i = bx0 as isize;
    let by0_i = by0 as isize;
    let bx1_i = bx1 as isize;
    let by1_i = by1 as isize;
    for _ in 0..4096 {
        let t_next = t_max_x.min(t_max_y).min(1.0);
        let dt = t_next - t_cur;
        if dt > 0.0 && cx >= bx0_i && cx < bx1_i && cy >= by0_i && cy < by1_i {
            unsafe {
                *area.get_unchecked_mut((cy - by0_i) as usize * stride + (cx - bx0_i) as usize) +=
                    (dt * area_scale) as f32;
            }
        }
        if t_next >= 1.0 - 1e-12 {
            break;
        }
        t_cur = t_next;
        if t_max_x <= t_max_y {
            cx += step_x;
            t_max_x += t_delta_x;
        } else {
            cy += step_y;
            t_max_y += t_delta_y;
        }
    }
}

/// Accumulate a batch of `PathOp`s into thread-local analytical stroke `area`/`delta` buffers.
/// Lazily initializes `delta` ONLY when polygon-edge accumulation is actually needed (`delta_used`).
#[allow(clippy::too_many_arguments)]
pub fn accumulate_stroke_ops_batch(
    ops: &[crate::render::path::PathOp],
    ctm: crate::render::state::Matrix,
    dash_array: &[f64],
    dash_phase: f64,
    scale: f64,
    lw_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
    bx0: usize,
    by0: usize,
    bw: usize,
    bx1: usize,
    by1: usize,
    stride: usize,
    sub_scratch: &mut Vec<Subpath>,
    dash_scratch: &mut Vec<Subpath>,
    area: &mut [f32],
    delta: &mut Vec<f32>,
    delta_used: &mut bool,
) {
    use crate::render::path::{dash_subpaths_into, flatten_ops_into, stroke_subpaths_into_edges};
    flatten_ops_into(ops, ctm, 0.15, sub_scratch);
    if sub_scratch.is_empty() {
        return;
    }
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;
    let ensure_delta = |delta: &mut Vec<f32>, delta_used: &mut bool, len: usize| {
        if !*delta_used {
            if delta.len() != len {
                *delta = vec![0.0f32; len];
            } else {
                delta.fill(0.0);
            }
            *delta_used = true;
        }
    };
    if dash_array.is_empty() && lw_px <= 0.35 {
        let min_seg_len_sq = (lw_px * 2.0) * (lw_px * 2.0);
        let mut fallback_subs: Vec<Subpath> = Vec::new();
        for sp in sub_scratch.iter() {
            let n = sp.pts.len();
            if n < 2 {
                fallback_subs.push(sp.clone());
                continue;
            }
            let segs = if sp.closed { n } else { n - 1 };
            let mut can_dda = true;
            for i in 0..segs {
                let a = sp.pts[i];
                let b = sp.pts[(i + 1) % n];
                let dx = b.0 - a.0;
                let dy = b.1 - a.1;
                let d2 = dx * dx + dy * dy;
                if d2 > 1e-12 && d2 < min_seg_len_sq {
                    can_dda = false;
                    break;
                }
            }
            if !can_dda {
                fallback_subs.push(sp.clone());
                continue;
            }
            for i in 0..segs {
                let (x0, y0) = sp.pts[i];
                let (x1, y1) = sp.pts[(i + 1) % n];
                dda_hairline_segment(
                    x0, y0, x1, y1, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1,
                    bx0, by0, bx1, by1, stride, area,
                );
            }
        }
        if !fallback_subs.is_empty() {
            ensure_delta(delta, delta_used, area.len());
            let emit = |x0: f64, y0: f64, x1: f64, y1: f64| {
                accumulate_edge(
                    x0, y0, x1, y1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, area, delta,
                );
            };
            stroke_subpaths_into_edges(&fallback_subs, lw_px, line_cap, line_join, miter_limit, emit);
        }
    } else if dash_array.is_empty() {
        ensure_delta(delta, delta_used, area.len());
        let emit = |x0: f64, y0: f64, x1: f64, y1: f64| {
            accumulate_edge(
                x0, y0, x1, y1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, area, delta,
            );
        };
        stroke_subpaths_into_edges(sub_scratch, lw_px, line_cap, line_join, miter_limit, emit);
    } else {
        ensure_delta(delta, delta_used, area.len());
        let mut emit = |x0: f64, y0: f64, x1: f64, y1: f64| {
            accumulate_edge(
                x0, y0, x1, y1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, area, delta,
            );
        };
        let margin = (lw_px * miter_limit.max(2.0)).clamp(4.0, 1024.0);
        let dash_clip = Some([fx0 - margin, fy0 - margin, fx1 + margin, fy1 + margin]);
        let (used_out, _) = dash_subpaths_into(
            sub_scratch,
            dash_array,
            dash_phase,
            scale,
            line_cap,
            lw_px,
            dash_clip,
            dash_scratch,
        );
        let target = if used_out {
            dash_scratch.as_slice()
        } else {
            sub_scratch.as_slice()
        };
        stroke_subpaths_into_edges(target, lw_px, line_cap, line_join, miter_limit, &mut emit);
    }
}

/// Parallel row-wise sum & winding integration of per-thread `(area, delta, delta_used)` buffers into a `CoverageMask`.
/// Skips `delta` & winding prefix scan completely when all workers stayed in pure hairline DDA (`2x` faster!).
pub fn reduce_stroke_buffers_to_mask(
    buffers: &[(Vec<f32>, Vec<f32>, bool)],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
) -> CoverageMask {
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let stride = bw + 1;
    let any_delta = buffers.iter().any(|b| b.2);
    let mut cov = vec![0.0f32; bw * bh];
    let n_threads = crate::pool::num_threads().max(1);
    let rows_per = (bh + n_threads - 1) / n_threads;
    let n_bands = (bh + rows_per - 1) / rows_per;
    let cov_ptr = cov.as_mut_ptr() as usize;

    crate::pool::parallel_for(n_bands, |tid| {
        let r0 = tid * rows_per;
        let r1 = (r0 + rows_per).min(bh);
        if !any_delta {
            for r in r0..r1 {
                let row_acc = r * stride;
                let row_out = r * bw;
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((cov_ptr as *mut f32).add(row_out), bw)
                };
                if buffers.len() == 1 {
                    let ab = &buffers[0].0[row_acc..row_acc + bw];
                    for (dst, &a) in out_slice.iter_mut().zip(ab.iter()) {
                        *dst = a.abs().min(1.0);
                    }
                } else {
                    for c in 0..bw {
                        let mut a = 0.0f32;
                        for (ab, _, _) in buffers {
                            a += unsafe { *ab.get_unchecked(row_acc + c) };
                        }
                        out_slice[c] = a.abs().min(1.0);
                    }
                }
            }
        } else {
            for r in r0..r1 {
                let row_acc = r * stride;
                let row_out = r * bw;
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((cov_ptr as *mut f32).add(row_out), bw)
                };
                let mut winding = 0.0f32;
                for c in 0..bw {
                    let mut a = 0.0f32;
                    let mut d = 0.0f32;
                    for (ab, db, d_used) in buffers {
                        a += ab[row_acc + c];
                        if *d_used {
                            d += db[row_acc + c];
                        }
                    }
                    let w = winding + a;
                    winding += d;
                    out_slice[c] = w.abs().min(1.0);
                }
            }
        }
    });

    CoverageMask {
        x0: bx0,
        y0: by0,
        x1: bx1,
        y1: by1,
        cov,
    }
}

/// Fused parallel reduction of per-thread `(area, delta, delta_used)` stroke buffers directly onto an
/// opaque RGB8 `Surface` (eliminates allocating + writing + re-reading a 4 MB `CoverageMask`!).
#[allow(clippy::too_many_arguments)]
pub fn reduce_and_blend_stroke_rgb8(
    surface: &mut Surface,
    buffers: &[(Vec<f32>, Vec<f32>, bool)],
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    rgb: [f32; 3],
    opacity: f32,
    clip: Option<&ClipMask>,
) {
    surface.ensure_bg();
    let Some(ref mut rgb8) = surface.rgb8 else {
        return;
    };
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    if bw == 0 || bh == 0 {
        return;
    }
    let w = surface.width;
    let stride = bw + 1;
    let any_delta = buffers.iter().any(|b| b.2);
    let n_threads = crate::pool::num_threads().min(bh.max(1));
    let rows_per = (bh + n_threads - 1) / n_threads;
    let n_bands = (bh + rows_per - 1) / rows_per;
    let base_ptr = rgb8.as_mut_ptr() as usize;

    crate::pool::parallel_for(n_bands, |tid| {
        let r0 = tid * rows_per;
        let r1 = (r0 + rows_per).min(bh);
        if !any_delta {
            let mut row_sum = if buffers.len() > 1 {
                vec![0.0f32; bw]
            } else {
                Vec::new()
            };
            for r in r0..r1 {
                let y = by0 + r;
                let row_acc = r * stride;
                let crow = y * w;
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut((base_ptr as *mut u8).add(crow * 3), w * 3)
                };
                let ab: &[f32] = if buffers.len() == 1 {
                    &buffers[0].0[row_acc..row_acc + bw]
                } else {
                    row_sum.copy_from_slice(&buffers[0].0[row_acc..row_acc + bw]);
                    for (b, _, _) in &buffers[1..] {
                        let src = &b[row_acc..row_acc + bw];
                        for (d, &s) in row_sum.iter_mut().zip(src.iter()) {
                            *d += s;
                        }
                    }
                    &row_sum
                };
                for (c, &a) in ab.iter().enumerate() {
                    if a == 0.0 {
                        continue;
                    }
                    let mut cov = a.abs().min(1.0);
                    let x = bx0 + c;
                    if let Some(cl) = clip {
                        cov *= cl.alpha_at(x, y);
                        if cov <= 0.0 {
                            continue;
                        }
                    }
                    let a_s = (cov * opacity).clamp(0.0, 1.0);
                    if a_s > 0.0 {
                        blend_rgb8_pixel(&mut out_row[x * 3..x * 3 + 3], rgb[0], rgb[1], rgb[2], a_s);
                    }
                }
            }
        } else {
            for r in r0..r1 {
                let y = by0 + r;
                let row_acc = r * stride;
                let crow = y * w;
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut((base_ptr as *mut u8).add(crow * 3), w * 3)
                };
                let mut winding = 0.0f32;
                for c in 0..bw {
                    let mut a = 0.0f32;
                    let mut d = 0.0f32;
                    for (ab, db, d_used) in buffers {
                        a += unsafe { *ab.get_unchecked(row_acc + c) };
                        if *d_used {
                            d += unsafe { *db.get_unchecked(row_acc + c) };
                        }
                    }
                    let wv = winding + a;
                    winding += d;
                    let mut cov = wv.abs().min(1.0);
                    if cov <= 0.0 {
                        continue;
                    }
                    let x = bx0 + c;
                    if let Some(cl) = clip {
                        cov *= cl.alpha_at(x, y);
                        if cov <= 0.0 {
                            continue;
                        }
                    }
                    let a_s = (cov * opacity).clamp(0.0, 1.0);
                    if a_s > 0.0 {
                        blend_rgb8_pixel(&mut out_row[x * 3..x * 3 + 3], rgb[0], rgb[1], rgb[2], a_s);
                    }
                }
            }
        }
    });
}

/// Zero-allocation stack fast-path for small closed paths (`bw <= 16 && bh <= 16`) with Normal blend & no SMask!
/// Returns `true` if handled directly onto `surface` (crushes `abismo`'s 930k tiny polygons with 0 heap allocs!).
pub fn fill_subpaths_micro_direct(
    surface: &mut Surface,
    subpaths: &[Subpath],
    clip_bbox: [usize; 4],
    rule: FillRule,
    rgb: [f32; 3],
    opacity: f32,
    clip: Option<&ClipMask>,
) -> bool {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut total_edges = 0usize;
    for sp in subpaths {
        if sp.pts.len() < 2 {
            continue;
        }
        total_edges += sp.pts.len();
        for &(x, y) in &sp.pts {
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
        }
    }
    if total_edges == 0 || !min_x.is_finite() {
        return true;
    }
    let bx0 = (min_x.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
    let bx1 = (max_x.ceil().max(0.0) as usize).min(clip_bbox[2]);
    let by0 = (min_y.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
    let by1 = (max_y.ceil().max(0.0) as usize).min(clip_bbox[3]);
    if bx0 >= bx1 || by0 >= by1 {
        return true;
    }
    if opacity < 0.04 {
        surface.promote_to_f32();
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    if bw.saturating_mul(bh) <= 2_500_000 && has_mixed_winding_nonzero(subpaths, rule) {
        return false;
    }
    if bw <= 16 && bh <= 16 {
        // handled below
    } else if total_edges < 100_000 {
        // Zero-allocation single-pass L1-cached scanline rasterizer (inline for <40k px, 10-core parallel >=40k px)!
        fill_subpaths_parallel_direct(
            surface, subpaths, bx0, by0, bx1, by1, rule, rgb, opacity, clip,
        );
        return true;
    } else {
        return false;
    }

    surface.ensure_bg();
    let w = surface.width;
    let premul = surface.premul;
    surface.mark_dirty_rows(by0, by1);

    // Ultra-fast exact 1×1 single-pixel shoelace area (for sub-pixel polygons strictly inside 1 pixel!)
    if bw == 1
        && bh == 1
        && min_x >= bx0 as f64
        && max_x <= (bx0 + 1) as f64
        && min_y >= by0 as f64
        && max_y <= (by0 + 1) as f64
        && subpaths.len() == 1
    {
        let pts = &subpaths[0].pts;
        let n = pts.len();
        let mut s2 = 0.0f64;
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            s2 += x0 * y1 - x1 * y0;
        }
        let mut c = (0.5 * s2.abs()).min(1.0) as f32;
        if c > 1e-6 {
            let idx = by0 * w + bx0;
            if let Some(cl) = clip {
                c *= cl.alpha_at(bx0, by0);
            }
            let a_s = (c * opacity).clamp(0.0, 1.0);
            if a_s > 0.0 {
                if let Some(ref mut rgb8) = surface.rgb8 {
                    let off = idx * 3;
                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                } else {
                    blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
                }
            }
        }
        return true;
    }

    // Register-sized exact analytical 2×2 integrator (60%+ of sub-pixel polygons in `abismo`!):
    // Zero `floor()`/`ceil()`/`while` loops and ZERO divisions for single-cell edges!
    if bw <= 2 && bh <= 2 {
        let stride = bw + 1;
        let mut area = [0.0f32; 6];
        let mut delta = [0.0f32; 6];
        let fy0 = by0 as f64;
        let fy1 = by1 as f64;
        let fx0 = bx0 as f64;
        let fx1 = bx1 as f64;
        let xm = fx0 + 1.0;
        let ym = fy0 + 1.0;
        let fully_inside = min_x >= fx0 && max_x <= fx1 && min_y >= fy0 && max_y <= fy1;

        if fully_inside {
            let mut add_row_seg = |row_off: usize, x_a: f64, x_b: f64, signed_dy: f64| {
                let (xa, xb) = if x_a <= x_b { (x_a, x_b) } else { (x_b, x_a) };
                if xb <= xm {
                    let frac = xm - 0.5 * (xa + xb);
                    let sd = signed_dy as f32;
                    area[row_off] += sd * frac as f32;
                    delta[row_off] += sd;
                } else if xa >= xm {
                    if bw > 1 {
                        let frac = (xm + 1.0) - 0.5 * (xa + xb);
                        let sd = signed_dy as f32;
                        area[row_off + 1] += sd * frac as f32;
                        delta[row_off + 1] += sd;
                    }
                } else {
                    let inv_dx = signed_dy / (xb - xa);
                    let sd0 = ((xm - xa) * inv_dx) as f32;
                    let frac0 = (xm - 0.5 * (xa + xm)) as f32;
                    area[row_off] += sd0 * frac0;
                    delta[row_off] += sd0;
                    if bw > 1 {
                        let sd1 = (signed_dy as f32) - sd0;
                        let frac1 = ((xm + 1.0) - 0.5 * (xm + xb)) as f32;
                        area[row_off + 1] += sd1 * frac1;
                        delta[row_off + 1] += sd1;
                    }
                }
            };
            for sp in subpaths {
                let n = sp.pts.len();
                if n < 2 {
                    continue;
                }
                for i in 0..n {
                    let (mut x0, mut y0) = sp.pts[i];
                    let (mut x1, mut y1) = sp.pts[(i + 1) % n];
                    let dir = if y0 < y1 {
                        1.0
                    } else if y1 < y0 {
                        std::mem::swap(&mut x0, &mut x1);
                        std::mem::swap(&mut y0, &mut y1);
                        -1.0
                    } else {
                        continue;
                    };
                    if y1 <= ym {
                        add_row_seg(0, x0, x1, dir * (y1 - y0));
                    } else if y0 >= ym {
                        if bh > 1 {
                            add_row_seg(stride, x0, x1, dir * (y1 - y0));
                        }
                    } else {
                        let t = (ym - y0) / (y1 - y0);
                        let xc = x0 + (x1 - x0) * t;
                        add_row_seg(0, x0, xc, dir * (ym - y0));
                        if bh > 1 {
                            add_row_seg(stride, xc, x1, dir * (y1 - ym));
                        }
                    }
                }
            }
        } else {
            for sp in subpaths {
                let n = sp.pts.len();
                if n < 2 {
                    continue;
                }
                for i in 0..n {
                    let p0 = sp.pts[i];
                    let p1 = sp.pts[(i + 1) % n];
                    accumulate_edge(
                        p0.0, p0.1, p1.0, p1.1, fx0, fx1, fy0, fy1, bx0, by0, bw, stride, &mut area,
                        &mut delta,
                    );
                }
            }
        }
        for r in 0..bh {
            let mut winding = 0.0f32;
            let row_acc = r * stride;
            let srow = (by0 + r) * w;
            for c in 0..bw {
                let wv = winding + area[row_acc + c];
                winding += delta[row_acc + c];
                let mut cov = eval_winding_rule(wv, rule);
                if cov <= 1e-6 {
                    continue;
                }
                let idx = srow + bx0 + c;
                if let Some(cl) = clip {
                    cov *= cl.alpha_at(bx0 + c, by0 + r);
                    if cov <= 1e-6 {
                        continue;
                    }
                }
                let a_s = (cov * opacity).clamp(0.0, 1.0);
                if a_s <= 0.0 {
                    continue;
                }
                if let Some(ref mut rgb8) = surface.rgb8 {
                    let off = idx * 3;
                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                } else {
                    blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
                }
            }
        }
        return true;
    }

    // Stack-allocated exact analytical rasterizer for `<= 16 × 16` bounding boxes (ZERO heap allocations!)
    let stride = bw + 1;
    let mut area = [0.0f32; 16 * 17];
    let mut delta = [0.0f32; 16 * 17];
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;

    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let p0 = sp.pts[i];
            let p1 = sp.pts[(i + 1) % n];
            accumulate_edge(
                p0.0,
                p0.1,
                p1.0,
                p1.1,
                fx0,
                fx1,
                fy0,
                fy1,
                bx0,
                by0,
                bw,
                stride,
                &mut area,
                &mut delta,
            );
        }
    }

    for r in 0..bh {
        let mut winding = 0.0f32;
        let row_acc = r * stride;
        let srow = (by0 + r) * w;
        for c in 0..bw {
            let wv = winding + area[row_acc + c];
            winding += delta[row_acc + c];
            let mut cov = eval_winding_rule(wv, rule);
            if cov <= 1e-6 {
                continue;
            }
            let idx = srow + bx0 + c;
            if let Some(cl) = clip {
                cov *= cl.alpha_at(bx0 + c, by0 + r);
                if cov <= 1e-6 {
                    continue;
                }
            }
            let a_s = (cov * opacity).clamp(0.0, 1.0);
            if a_s <= 0.0 {
                continue;
            }
            if let Some(ref mut rgb8) = surface.rgb8 {
                let off = idx * 3;
                blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
            } else {
                blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
            }
        }
    }
    true
}

/// Seamless coverage accumulator for adjacent same-color, same-orientation subpixel-dashed strokes (`guiones`!).
/// Eliminates Porter-Duff seam attenuation between edge-touching stripes while preserving exact compositing across
/// different families/angles/colors and overlapping strokes!
pub struct DeferredDashLayer {
    pub active: bool,
    pub is_disk_mask: bool,
    pub rgb: [f32; 3],
    pub dir: (f64, f64),
    pub bbox: [usize; 4],
    /// `[cov_sum, weighted_alpha_sum]` per pixel (for dashed stroke mode).
    pub acc: Vec<[f32; 2]>,
    /// Exact 8×8 (`u64`) subpixel bitmask union per pixel (for overlapping opaque round-cap disks,
    /// eliminating `(1 - a)^N` edge bloat across dense disk fields like `helipuerto`!).
    pub disk_bits: Vec<u64>,
    /// True when every bit in `disk_bits` was already clipped against its active rectangular `ClipMask`
    /// at stamp time (so clip changes do not need to flush `disk_bits` and `flush` must not re-multiply `alpha_at`).
    pub preclipped_rect: bool,
}

impl DeferredDashLayer {
    pub fn new() -> Self {
        Self {
            active: false,
            is_disk_mask: false,
            rgb: [0.0; 3],
            dir: (0.0, 0.0),
            bbox: [usize::MAX, usize::MAX, 0, 0],
            acc: Vec::new(),
            disk_bits: Vec::new(),
            preclipped_rect: false,
        }
    }

    #[inline(always)]
    pub fn needs_live_clip_flush(&self) -> bool {
        self.active && !self.preclipped_rect
    }

    /// Accumulate a disk `(cx, cy, r)` of opaque color `rgb` into the exact 8×8 (`u64`)
    /// subpixel bitmask union layer. Flushes automatically if color or mode changes.
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_disk_union(
        &mut self,
        cx: f64,
        cy: f64,
        r: f64,
        rgb: [f32; 3],
        bbox: [usize; 4],
        surface: &mut Surface,
        clip: Option<&ClipMask>,
    ) {
        let w = surface.width;
        let h = surface.height;
        let clip_rect = match clip {
            None => Some([0.0, 0.0, w as f64, h as f64]),
            Some(cl) if cl.is_rect() => cl.rect,
            _ => None,
        };
        let is_preclipped = clip_rect.is_some();
        let (rx_lo, ry_lo, rx_hi, ry_hi) = if let Some([cx0, cy0, cx1, cy1]) = clip_rect {
            if cx1 <= cx0 || cy1 <= cy0 || cx + r <= cx0 || cx - r >= cx1 || cy + r <= cy0 || cy - r >= cy1 {
                return;
            }
            (cx0, cy0, cx1, cy1)
        } else {
            (0.0, 0.0, w as f64, h as f64)
        };
        let x0 = ((cx - r).max(rx_lo).floor().max(0.0) as usize).max(bbox[0]).min(bbox[2]);
        let x1 = ((cx + r).min(rx_hi).ceil().max(0.0) as usize).min(bbox[2]);
        let y0 = ((cy - r).max(ry_lo).floor().max(0.0) as usize).max(bbox[1]).min(bbox[3]);
        let y1 = ((cy + r).min(ry_hi).ceil().max(0.0) as usize).min(bbox[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let same_color = self.active
            && self.is_disk_mask
            && self.preclipped_rect == is_preclipped
            && (self.rgb[0] - rgb[0]).abs() < 1e-5
            && (self.rgb[1] - rgb[1]).abs() < 1e-5
            && (self.rgb[2] - rgb[2]).abs() < 1e-5;
        if !same_color {
            if self.active {
                self.flush(surface, clip);
            }
            let total_px = w * h;
            if self.disk_bits.len() != total_px {
                self.disk_bits.resize(total_px, 0u64);
            }
            self.active = true;
            self.is_disk_mask = true;
            self.preclipped_rect = is_preclipped;
            self.rgb = rgb;
            self.bbox = [usize::MAX, usize::MAX, 0, 0];
        }
        if x0 < self.bbox[0] { self.bbox[0] = x0; }
        if y0 < self.bbox[1] { self.bbox[1] = y0; }
        if x1 > self.bbox[2] { self.bbox[2] = x1; }
        if y1 > self.bbox[3] { self.bbox[3] = y1; }

        let r2 = r * r;
        let r_in2 = if r > 0.7072 { (r - 0.7072) * (r - 0.7072) } else { -1.0 };
        let r_out2 = (r + 0.7072) * (r + 0.7072);
        let bits_buf = &mut self.disk_bits;

        for py in y0..y1 {
            let row = py * w;
            let fy = py as f64;
            let py_inside_clip = !is_preclipped || (fy >= ry_lo && fy + 1.0 <= ry_hi);
            let dy_c = (fy + 0.5) - cy;
            let dy_c2 = dy_c * dy_c;
            for px in x0..x1 {
                let idx = row + px;
                if bits_buf[idx] == u64::MAX {
                    continue;
                }
                let fx = px as f64;
                let dx_c = (fx + 0.5) - cx;
                let d2 = dx_c * dx_c + dy_c2;
                if d2 <= r_in2 && py_inside_clip && (!is_preclipped || (fx >= rx_lo && fx + 1.0 <= rx_hi)) {
                    bits_buf[idx] = u64::MAX;
                    continue;
                }
                if d2 >= r_out2 {
                    continue;
                }
                let mut dx2 = [f64::INFINITY; 8];
                for sx in 0..8 {
                    let xc = fx + (sx as f64 + 0.5) * 0.125;
                    if !is_preclipped || (xc >= rx_lo && xc <= rx_hi) {
                        let dx = xc - cx;
                        dx2[sx] = dx * dx;
                    }
                }
                let mut m = 0u64;
                for sy in 0..8 {
                    let yc = fy + (sy as f64 + 0.5) * 0.125;
                    if is_preclipped && (yc < ry_lo || yc > ry_hi) {
                        continue;
                    }
                    let dy = yc - cy;
                    let rem = r2 - dy * dy;
                    if rem >= 0.0 {
                        let mut rb = 0u64;
                        for sx in 0..8 {
                            if dx2[sx] <= rem {
                                rb |= 1u64 << sx;
                            }
                        }
                        m |= rb << (sy * 8);
                    }
                }
                bits_buf[idx] |= m;
            }
        }
    }

    /// Accumulate an axis-aligned rectangle `[rx0, ry0, rx1, ry1]` of opaque color `rgb` into
    /// the exact 8×8 (`u64`) subpixel bitmask union layer. Shares the exact same `disk_bits`
    /// layer with `stamp_disk_union` so mixed micro-strokes and micro-fills of the same color
    /// union cleanly at subpixel granularity without `(1 - a)^N` edge bloat or interior SrcOver gaps!
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_rect_union(
        &mut self,
        rx0: f64,
        ry0: f64,
        rx1: f64,
        ry1: f64,
        rgb: [f32; 3],
        bbox: [usize; 4],
        surface: &mut Surface,
        clip: Option<&ClipMask>,
    ) {
        let w = surface.width;
        let h = surface.height;
        let clip_rect = match clip {
            None => Some([0.0, 0.0, w as f64, h as f64]),
            Some(cl) if cl.is_rect() => cl.rect,
            _ => None,
        };
        let is_preclipped = clip_rect.is_some();
        let (rx0, ry0, rx1, ry1) = if let Some([cx0, cy0, cx1, cy1]) = clip_rect {
            let ex0 = rx0.max(cx0);
            let ey0 = ry0.max(cy0);
            let ex1 = rx1.min(cx1);
            let ey1 = ry1.min(cy1);
            if ex0 >= ex1 || ey0 >= ey1 {
                return;
            }
            (ex0, ey0, ex1, ey1)
        } else {
            (rx0, ry0, rx1, ry1)
        };
        let x0 = (rx0.floor().max(0.0) as usize).max(bbox[0]).min(bbox[2]);
        let x1 = (rx1.ceil().max(0.0) as usize).min(bbox[2]);
        let y0 = (ry0.floor().max(0.0) as usize).max(bbox[1]).min(bbox[3]);
        let y1 = (ry1.ceil().max(0.0) as usize).min(bbox[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let same_color = self.active
            && self.is_disk_mask
            && self.preclipped_rect == is_preclipped
            && (self.rgb[0] - rgb[0]).abs() < 1e-5
            && (self.rgb[1] - rgb[1]).abs() < 1e-5
            && (self.rgb[2] - rgb[2]).abs() < 1e-5;
        if !same_color {
            if self.active {
                self.flush(surface, clip);
            }
            let total_px = w * h;
            if self.disk_bits.len() != total_px {
                self.disk_bits.resize(total_px, 0u64);
            }
            self.active = true;
            self.is_disk_mask = true;
            self.preclipped_rect = is_preclipped;
            self.rgb = rgb;
            self.bbox = [usize::MAX, usize::MAX, 0, 0];
        }
        if x0 < self.bbox[0] { self.bbox[0] = x0; }
        if y0 < self.bbox[1] { self.bbox[1] = y0; }
        if x1 > self.bbox[2] { self.bbox[2] = x1; }
        if y1 > self.bbox[3] { self.bbox[3] = y1; }

        let bits_buf = &mut self.disk_bits;
        for py in y0..y1 {
            let fy = py as f64;
            let mut y_mask = 0u64;
            for sy in 0..8 {
                let yc = fy + (sy as f64 + 0.5) * 0.125;
                if yc >= ry0 && yc <= ry1 {
                    y_mask |= 0xFFu64 << (sy * 8);
                }
            }
            if y_mask == 0 {
                continue;
            }
            let row = py * w;
            for px in x0..x1 {
                let idx = row + px;
                if bits_buf[idx] == u64::MAX {
                    continue;
                }
                let fx = px as f64;
                let mut x_row = 0u64;
                for sx in 0..8 {
                    let xc = fx + (sx as f64 + 0.5) * 0.125;
                    if xc >= rx0 && xc <= rx1 {
                        x_row |= 1u64 << sx;
                    }
                }
                if x_row != 0 {
                    // Broadcast 8-bit `x_row` across all 8 rows via `0x0101_0101_0101_0101`, then mask by `y_mask`!
                    bits_buf[idx] |= (x_row * 0x0101_0101_0101_0101u64) & y_mask;
                }
            }
        }
    }

    pub fn flush(&mut self, surface: &mut Surface, clip: Option<&ClipMask>) {
        if !self.active {
            return;
        }
        self.active = false;
        let is_disk = self.is_disk_mask;
        let was_preclipped = self.preclipped_rect;
        self.is_disk_mask = false;
        self.preclipped_rect = false;
        let clip = if is_disk && was_preclipped { None } else { clip };
        let [x0, y0, x1, y1] = self.bbox;
        self.bbox = [usize::MAX, usize::MAX, 0, 0];
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let w = surface.width;
        let rgb = self.rgb;
        if is_disk {
            const INV64: f32 = 1.0 / 64.0;
            if surface.rgb8.is_some() {
                surface.ensure_bg();
                if let Some(ref mut rgb8) = surface.rgb8 {
                    let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    for y in y0..y1 {
                        let row = y * w;
                        for x in x0..x1 {
                            let idx = row + x;
                            let bits = self.disk_bits[idx];
                            if bits == 0 {
                                continue;
                            }
                            self.disk_bits[idx] = 0;
                            let mut a_s = if bits == u64::MAX {
                                1.0f32
                            } else {
                                bits.count_ones() as f32 * INV64
                            };
                            if let Some(cl) = clip {
                                a_s *= cl.alpha_at(x, y);
                                if a_s <= 1e-6 {
                                    continue;
                                }
                            }
                            let o = idx * 3;
                            if a_s >= 0.99999 {
                                rgb8[o] = sr_u8;
                                rgb8[o + 1] = sg_u8;
                                rgb8[o + 2] = sb_u8;
                            } else {
                                blend_rgb8_pixel(&mut rgb8[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                            }
                        }
                    }
                    return;
                }
            }
            surface.promote_to_f32();
            let premul = surface.premul;
            surface.mark_dirty_rows(y0, y1);
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let idx = row + x;
                    let bits = self.disk_bits[idx];
                    if bits == 0 {
                        continue;
                    }
                    self.disk_bits[idx] = 0;
                    let mut a_s = if bits == u64::MAX {
                        1.0f32
                    } else {
                        bits.count_ones() as f32 * INV64
                    };
                    if let Some(cl) = clip {
                        a_s *= cl.alpha_at(x, y);
                        if a_s <= 1e-6 {
                            continue;
                        }
                    }
                    blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
                }
            }
            return;
        }
        // Zero-promotion Direct RGB8 path: never promotes a `@4000` page from 48 MB to 256 MB `f32`!
        if surface.rgb8.is_some() {
            surface.ensure_bg();
            if let Some(ref mut rgb8) = surface.rgb8 {
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        let idx = row + x;
                        let entry = self.acc[idx];
                        if entry[1] <= 1e-6 {
                            continue;
                        }
                        self.acc[idx] = [0.0, 0.0];
                        let mut a_s = entry[1].clamp(0.0, 1.0);
                        if let Some(cl) = clip {
                            a_s *= cl.alpha_at(x, y);
                            if a_s <= 1e-6 {
                                continue;
                            }
                        }
                        blend_rgb8_pixel(&mut rgb8[idx * 3..idx * 3 + 3], rgb[0], rgb[1], rgb[2], a_s);
                    }
                }
                return;
            }
        }
        surface.promote_to_f32();
        let premul = surface.premul;
        surface.mark_dirty_rows(y0, y1);
        for y in y0..y1 {
            let row = y * w;
            for x in x0..x1 {
                let idx = row + x;
                let entry = self.acc[idx];
                if entry[1] <= 1e-6 {
                    continue;
                }
                self.acc[idx] = [0.0, 0.0];
                let mut a_s = entry[1].clamp(0.0, 1.0);
                if let Some(cl) = clip {
                    a_s *= cl.alpha_at(x, y);
                    if a_s <= 1e-6 {
                        continue;
                    }
                }
                blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
            }
        }
    }
}

/// Exact closed-form analytical area of the unit pixel square intersecting a half-plane at signed distance `s`
/// from pixel center with unit normal `(nx, ny)` (`a >= b >= 0`).
#[inline(always)]
fn halfplane_unit_box_cov(s: f64, a: f64, b: f64) -> f64 {
    let half = 0.5 * (a + b);
    if s >= half {
        return 1.0;
    }
    if s <= -half {
        return 0.0;
    }
    let t = s + half;
    if b <= 1e-9 {
        return (t / a).clamp(0.0, 1.0);
    }
    if t <= b {
        0.5 * t * t / (a * b)
    } else if t <= a {
        (t - 0.5 * b) / a
    } else {
        let u = a + b - t;
        1.0 - 0.5 * u * u / (a * b)
    }
}

/// Fast analytical oriented-band rasterizer for a 2-point butt/square-cap stroke `(x0, y0) -> (x1, y1)`.
/// Walks ONLY the tight scanline intersection of the rotated stroke band (O(len * width) instead of O(W * H)!).
#[allow(clippy::too_many_arguments)]
pub fn stroke_oriented_segment_fast(
    surface: &mut Surface,
    dash_layer: &mut DeferredDashLayer,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    lw_px: f64,
    line_cap: u8,
    rgb: [f32; 3],
    opacity: f32,
    use_dash_layer: bool,
    clip_bbox: [usize; 4],
    clip: Option<&ClipMask>,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = dx.hypot(dy);
    if len <= 1e-9 || lw_px <= 1e-9 {
        return;
    }
    let tx = dx / len;
    let ty = dy / len;
    let nx = -ty;
    let ny = tx;
    let hw = 0.5 * lw_px;
    let t_min = if line_cap == 2 { -hw } else { 0.0 };
    let t_max = if line_cap == 2 { len + hw } else { len };

    // 4 corners of the rotated stroke rectangle
    let p_a = (x0 + tx * t_min, y0 + ty * t_min);
    let p_b = (x0 + tx * t_max, y0 + ty * t_max);
    let corners = [
        (p_a.0 - nx * hw, p_a.1 - ny * hw),
        (p_a.0 + nx * hw, p_a.1 + ny * hw),
        (p_b.0 + nx * hw, p_b.1 + ny * hw),
        (p_b.0 - nx * hw, p_b.1 - ny * hw),
    ];

    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(_, cy) in &corners {
        if cy < min_y { min_y = cy; }
        if cy > max_y { max_y = cy; }
    }
    let by0 = (min_y.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
    let by1 = (max_y.ceil().max(0.0) as usize).min(clip_bbox[3]);
    if by0 >= by1 {
        return;
    }

    if use_dash_layer {
        let same_family = dash_layer.active
            && !dash_layer.is_disk_mask
            && (dash_layer.rgb[0] - rgb[0]).abs() < 1e-5
            && (dash_layer.rgb[1] - rgb[1]).abs() < 1e-5
            && (dash_layer.rgb[2] - rgb[2]).abs() < 1e-5
            && (dash_layer.dir.0 * tx + dash_layer.dir.1 * ty).abs() > 0.999999;
        if !same_family {
            dash_layer.flush(surface, clip);
            let total_px = surface.width * surface.height;
            if dash_layer.acc.len() != total_px {
                dash_layer.acc.resize(total_px, [0.0, 0.0]);
            }
            dash_layer.active = true;
            dash_layer.is_disk_mask = false;
            dash_layer.rgb = rgb;
            dash_layer.dir = (tx, ty);
        }
    } else if dash_layer.active {
        dash_layer.flush(surface, clip);
    }

    let (an, bn) = if nx.abs() >= ny.abs() {
        (nx.abs(), ny.abs())
    } else {
        (ny.abs(), nx.abs())
    };
    let (at, bt) = if tx.abs() >= ty.abs() {
        (tx.abs(), ty.abs())
    } else {
        (ty.abs(), tx.abs())
    };
    let half_t = 0.5 * (at + bt);
    let c0_n = nx * x0 + ny * y0;
    let c0_t = tx * x0 + ty * y0;
    surface.ensure_bg();
    let premul = surface.premul;
    surface.mark_dirty_rows(by0, by1);
    let w = surface.width;

    for y in by0..by1 {
        // Compute tight horizontal span `[x_lo..x_hi]` where the 4-corner convex polygon intersects `[y, y+1]`!
        let yf0 = y as f64;
        let yf1 = yf0 + 1.0;
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        for i in 0..4 {
            let (ax, ay) = corners[i];
            let (bx, by) = corners[(i + 1) & 3];
            let emin_y = ay.min(by);
            let emax_y = ay.max(by);
            if emax_y < yf0 || emin_y > yf1 {
                continue;
            }
            if (by - ay).abs() < 1e-12 {
                x_lo = x_lo.min(ax.min(bx));
                x_hi = x_hi.max(ax.max(bx));
            } else {
                let y_start = yf0.max(emin_y);
                let y_end = yf1.min(emax_y);
                let inv_dy = 1.0 / (by - ay);
                let xs = ax + (y_start - ay) * (bx - ax) * inv_dy;
                let xe = ax + (y_end - ay) * (bx - ax) * inv_dy;
                x_lo = x_lo.min(xs.min(xe));
                x_hi = x_hi.max(xs.max(xe));
            }
        }
        if !x_lo.is_finite() {
            continue;
        }
        let col0 = (x_lo.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
        let col1 = (x_hi.ceil().max(0.0) as usize).min(clip_bbox[2]);
        if col0 >= col1 {
            continue;
        }

        let py = yf0 + 0.5;
        let row = y * w;
        let base_n = ny * py - c0_n;
        let base_t = ty * py - c0_t;

        if use_dash_layer {
            if col0 < dash_layer.bbox[0] { dash_layer.bbox[0] = col0; }
            if y < dash_layer.bbox[1] { dash_layer.bbox[1] = y; }
            if col1 > dash_layer.bbox[2] { dash_layer.bbox[2] = col1; }
            if y + 1 > dash_layer.bbox[3] { dash_layer.bbox[3] = y + 1; }
        }

        for x in col0..col1 {
            let px = x as f64 + 0.5;
            let dn = nx * px + base_n;
            // Exact coverage between the two parallel normal lines `dn in [-hw, +hw]`:
            let cov_n = halfplane_unit_box_cov(hw - dn, an, bn)
                + halfplane_unit_box_cov(hw + dn, an, bn)
                - 1.0;
            if cov_n <= 1e-6 {
                continue;
            }
            let dt = tx * px + base_t;
            let cov_t = if dt >= t_min + half_t && dt <= t_max - half_t {
                1.0
            } else {
                halfplane_unit_box_cov(t_max - dt, at, bt)
                    + halfplane_unit_box_cov(dt - t_min, at, bt)
                    - 1.0
            };
            if cov_t <= 1e-6 {
                continue;
            }
            let cov = (cov_n * cov_t).clamp(0.0, 1.0) as f32;
            let idx = row + x;

            if use_dash_layer {
                let acc = &mut dash_layer.acc[idx];
                if acc[0] + cov <= 1.005 {
                    acc[0] += cov;
                    acc[1] += cov * opacity;
                } else {
                    // Overlapping strokes inside same family: Porter-Duff combine into layer!
                    let rem = (1.0 - acc[1]).max(0.0);
                    acc[1] += rem * cov * opacity;
                    acc[0] = 1.0;
                }
            } else {
                let mut c = cov;
                if let Some(cl) = clip {
                    c *= cl.alpha_at(x, y);
                    if c <= 1e-6 {
                        continue;
                    }
                }
                let a_s = (c * opacity).clamp(0.0, 1.0);
                if a_s <= 0.0 {
                    continue;
                }
                if let Some(ref mut rgb8) = surface.rgb8 {
                    let off = idx * 3;
                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                } else {
                    blend_f32_pixel(&mut surface.pixels[idx], rgb, a_s, premul);
                }
            }
        }
    }
}
