// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::render::state::Matrix;

/// 2D Path representation in user space (`f64`), adaptive curve flattening, exact dashing,
/// and stroke-to-outline expansion (including miter joins and zero-length round-cap disks).

#[derive(Debug, Clone, Copy)]
pub enum PathOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    QuadTo(f64, f64, f64, f64),
    CubicTo(f64, f64, f64, f64, f64, f64),
    Close,
}

#[derive(Debug, Clone, Default)]
pub struct Path {
    pub ops: Vec<PathOp>,
    pub cur_x: f64,
    pub cur_y: f64,
    pub start_x: f64,
    pub start_y: f64,
    pub has_cur: bool,
}

const MAX_PATH_OPS: usize = 4_000_000;

impl Path {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.ops.clear();
        self.has_cur = false;
    }

    #[inline]
    pub fn move_to(&mut self, x: f64, y: f64) {
        if let Some(PathOp::MoveTo(px, py)) = self.ops.last_mut() {
            *px = x;
            *py = y;
        } else if self.ops.len() < MAX_PATH_OPS {
            self.ops.push(PathOp::MoveTo(x, y));
        }
        self.cur_x = x;
        self.cur_y = y;
        self.start_x = x;
        self.start_y = y;
        self.has_cur = true;
    }

    #[inline]
    pub fn line_to(&mut self, x: f64, y: f64) {
        if !self.has_cur {
            self.move_to(x, y);
            return;
        }
        if self.ops.len() < MAX_PATH_OPS {
            self.ops.push(PathOp::LineTo(x, y));
        }
        self.cur_x = x;
        self.cur_y = y;
    }

    #[inline]
    pub fn quad_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        if !self.has_cur {
            self.move_to(x1, y1);
        }
        if self.ops.len() < MAX_PATH_OPS {
            self.ops.push(PathOp::QuadTo(x1, y1, x2, y2));
        }
        self.cur_x = x2;
        self.cur_y = y2;
    }

    #[inline]
    pub fn cubic_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        if !self.has_cur {
            self.move_to(x1, y1);
        }
        if self.ops.len() < MAX_PATH_OPS {
            if (x1 - self.cur_x).abs() <= 1e-12
                && (y1 - self.cur_y).abs() <= 1e-12
                && (x2 - x3).abs() <= 1e-12
                && (y2 - y3).abs() <= 1e-12
            {
                self.ops.push(PathOp::LineTo(x3, y3));
            } else {
                self.ops.push(PathOp::CubicTo(x1, y1, x2, y2, x3, y3));
            }
        }
        self.cur_x = x3;
        self.cur_y = y3;
    }

    #[inline]
    pub fn close(&mut self) {
        if self.has_cur {
            if self.ops.len() < MAX_PATH_OPS {
                self.ops.push(PathOp::Close);
            }
            self.cur_x = self.start_x;
            self.cur_y = self.start_y;
        }
    }

    #[inline]
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.move_to(x, y);
        self.line_to(x + w, y);
        self.line_to(x + w, y + h);
        self.line_to(x, y + h);
        self.close();
    }

    pub fn extend_transformed(&mut self, other: &Path, m: Matrix) {
        for &op in &other.ops {
            match op {
                PathOp::MoveTo(x, y) => {
                    let (tx, ty) = m.transform(x, y);
                    self.move_to(tx, ty);
                }
                PathOp::LineTo(x, y) => {
                    let (tx, ty) = m.transform(x, y);
                    self.line_to(tx, ty);
                }
                PathOp::QuadTo(x1, y1, x2, y2) => {
                    let (tx1, ty1) = m.transform(x1, y1);
                    let (tx2, ty2) = m.transform(x2, y2);
                    self.quad_to(tx1, ty1, tx2, ty2);
                }
                PathOp::CubicTo(x1, y1, x2, y2, x3, y3) => {
                    let (tx1, ty1) = m.transform(x1, y1);
                    let (tx2, ty2) = m.transform(x2, y2);
                    let (tx3, ty3) = m.transform(x3, y3);
                    self.cubic_to(tx1, ty1, tx2, ty2, tx3, ty3);
                }
                PathOp::Close => self.close(),
            }
        }
    }
}

/// Flattened polyline subpath in device (pixel) coordinates.
#[derive(Debug, Clone)]
pub struct Subpath {
    pub pts: Vec<(f64, f64)>,
    pub closed: bool,
}

/// Flatten a path transformed by `ctm` into device-space polylines with tolerance `tol` (in px).
pub fn flatten_path(path: &Path, ctm: Matrix, tol: f64) -> Vec<Subpath> {
    let mut subpaths = Vec::new();
    flatten_path_into(path, ctm, tol, &mut subpaths);
    subpaths
}

/// Zero-allocation reusable flattener: clears and reuses existing `Subpath` point vectors in `out`!
pub fn flatten_path_into(path: &Path, ctm: Matrix, tol: f64, out: &mut Vec<Subpath>) {
    flatten_ops_into(&path.ops, ctm, tol, out);
}

pub fn flatten_ops_into(ops: &[PathOp], ctm: Matrix, tol: f64, out: &mut Vec<Subpath>) {
    let tol2 = tol * tol;
    let mut used = 0usize;
    let mut active: Option<usize> = None;

    let ensure_subpath = |out: &mut Vec<Subpath>, used: &mut usize| -> usize {
        let idx = *used;
        *used += 1;
        if idx < out.len() {
            out[idx].pts.clear();
            out[idx].closed = false;
        } else {
            out.push(Subpath {
                pts: Vec::with_capacity(16),
                closed: false,
            });
        }
        idx
    };

    const MAX_FLATTEN_PTS: usize = 4_000_000;
    let mut total_pts = 0usize;
    let mut last_start: Option<(f64, f64)> = None;

    for &op in ops {
        match op {
            PathOp::MoveTo(x, y) => {
                if let Some(ai) = active {
                    if out[ai].pts.is_empty() {
                        used -= 1;
                    }
                }
                let p = ctm.transform(x, y);
                last_start = Some(p);
                let idx = ensure_subpath(out, &mut used);
                out[idx].pts.push(p);
                total_pts += 1;
                active = Some(idx);
            }
            PathOp::LineTo(x, y) => {
                let p = ctm.transform(x, y);
                let idx = match active {
                    Some(ai) => ai,
                    None => {
                        let i = ensure_subpath(out, &mut used);
                        if let Some(sp0) = last_start {
                            out[i].pts.push(sp0);
                            total_pts += 1;
                        }
                        active = Some(i);
                        i
                    }
                };
                out[idx].pts.push(p);
                total_pts += 1;
            }
            PathOp::QuadTo(x1, y1, x2, y2) => {
                let p1 = ctm.transform(x1, y1);
                let p2 = ctm.transform(x2, y2);
                let ai_opt = match active {
                    Some(ai) => Some(ai),
                    None => last_start.map(|sp0| {
                        let i = ensure_subpath(out, &mut used);
                        out[i].pts.push(sp0);
                        total_pts += 1;
                        active = Some(i);
                        i
                    }),
                };
                if let Some(ai) = ai_opt {
                    if total_pts >= MAX_FLATTEN_PTS {
                        out[ai].pts.push(p2);
                        total_pts += 1;
                    } else {
                        let before = out[ai].pts.len();
                        let p0 = *out[ai].pts.last().unwrap_or(&p1);
                        flatten_quad(p0, p1, p2, tol2, 0, &mut out[ai].pts);
                        total_pts += out[ai].pts.len() - before;
                    }
                }
            }
            PathOp::CubicTo(x1, y1, x2, y2, x3, y3) => {
                let p1 = ctm.transform(x1, y1);
                let p2 = ctm.transform(x2, y2);
                let p3 = ctm.transform(x3, y3);
                let ai_opt = match active {
                    Some(ai) => Some(ai),
                    None => last_start.map(|sp0| {
                        let i = ensure_subpath(out, &mut used);
                        out[i].pts.push(sp0);
                        total_pts += 1;
                        active = Some(i);
                        i
                    }),
                };
                if let Some(ai) = ai_opt {
                    if total_pts >= MAX_FLATTEN_PTS {
                        out[ai].pts.push(p3);
                        total_pts += 1;
                    } else {
                        let before = out[ai].pts.len();
                        let p0 = *out[ai].pts.last().unwrap_or(&p1);
                        flatten_cubic(p0, p1, p2, p3, tol2, 0, &mut out[ai].pts);
                        total_pts += out[ai].pts.len() - before;
                    }
                }
            }
            PathOp::Close => {
                if let Some(ai) = active.take() {
                    if out[ai].pts.is_empty() {
                        used -= 1;
                    } else {
                        out[ai].closed = true;
                    }
                }
            }
        }
    }
    if let Some(ai) = active {
        if out[ai].pts.is_empty() {
            used -= 1;
        }
    }
    // Truncate excess subpaths while keeping allocated capacities in `out` when `used <= out.len()`!
    // Note: keep only `used` items visible by truncating; for typical 1-subpath fills `out[0]` is reused forever!
    out.truncate(used);
}

fn flatten_quad(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    tol2: f64,
    depth: u32,
    out: &mut Vec<(f64, f64)>,
) {
    // Deviation from chord p0->p2 is at most 0.5 * dist(p1, mid(p0, p2))
    let mx = 0.5 * (p0.0 + p2.0) - p1.0;
    let my = 0.5 * (p0.1 + p2.1) - p1.1;
    if depth >= 12 || (mx * mx + my * my) <= 4.0 * tol2 {
        out.push(p2);
        return;
    }
    let q0 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
    let q1 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
    let r = (0.5 * (q0.0 + q1.0), 0.5 * (q0.1 + q1.1));
    flatten_quad(p0, q0, r, tol2, depth + 1, out);
    flatten_quad(r, q1, p2, tol2, depth + 1, out);
}

fn flatten_cubic(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    tol2: f64,
    depth: u32,
    out: &mut Vec<(f64, f64)>,
) {
    // Guard against extreme coordinates (> 1e12) or non-finite values whose squared error overflows
    // to `+Inf`/`NaN` and would otherwise force 2^12 = 4096 subdivisions per curve.
    let max_coord = p0.0.abs().max(p0.1.abs()).max(p1.0.abs()).max(p1.1.abs())
        .max(p2.0.abs()).max(p2.1.abs()).max(p3.0.abs()).max(p3.1.abs());
    let max_depth = if max_coord > 1e9 { 6 } else { 16 };
    if depth >= max_depth
        || !p0.0.is_finite()
        || !p0.1.is_finite()
        || !p1.0.is_finite()
        || !p1.1.is_finite()
        || !p2.0.is_finite()
        || !p2.1.is_finite()
        || !p3.0.is_finite()
        || !p3.1.is_finite()
        || max_coord > 1e12
    {
        out.push(p3);
        return;
    }
    // Wang's flatness metric: max(|p0 - 2p1 + p2|, |p1 - 2p2 + p3|)
    let d1x = 3.0 * p1.0 - 2.0 * p0.0 - p3.0;
    let d1y = 3.0 * p1.1 - 2.0 * p0.1 - p3.1;
    let d2x = 3.0 * p2.0 - p0.0 - 2.0 * p3.0;
    let d2y = 3.0 * p2.1 - p0.1 - 2.0 * p3.1;
    let err2 = (d1x * d1x + d1y * d1y).max(d2x * d2x + d2y * d2y);
    if !err2.is_finite() || err2 <= 16.0 * tol2 {
        out.push(p3);
        return;
    }
    let m01 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
    let m12 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
    let m23 = (0.5 * (p2.0 + p3.0), 0.5 * (p2.1 + p3.1));
    let m012 = (0.5 * (m01.0 + m12.0), 0.5 * (m01.1 + m12.1));
    let m123 = (0.5 * (m12.0 + m23.0), 0.5 * (m12.1 + m23.1));
    let mid = (0.5 * (m012.0 + m123.0), 0.5 * (m012.1 + m123.1));
    flatten_cubic(p0, m01, m012, mid, tol2, depth + 1, out);
    flatten_cubic(mid, m123, m23, p3, tol2, depth + 1, out);
}

/// Liang-Barsky parametric clipping of segment `(p0, p1)` against axis-aligned `bbox = [x0, y0, x1, y1]`.
/// Returns `Some((t0, t1))` with `0 <= t0 <= t1 <= 1`, or `None` if completely outside.
#[inline]
fn clip_segment_to_bbox(
    p0: (f64, f64),
    p1: (f64, f64),
    bbox: [f64; 4],
) -> Option<(f64, f64)> {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    let checks = [
        (-dx, p0.0 - bbox[0]),
        (dx, bbox[2] - p0.0),
        (-dy, p0.1 - bbox[1]),
        (dy, bbox[3] - p0.1),
    ];
    for &(p, q) in &checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((t0, t1))
}

/// Locate `(index, dash_remaining, is_on)` at an arbitrary arc-length offset `phase` along `pat`,
/// advancing past any zero-length OFF gaps so `dash_rem` is never `0.0` while `!is_on`.
#[inline]
fn locate_dash_state(pat: &[f64], period: f64, phase: f64) -> (usize, f64, bool) {
    let mut rem = phase.rem_euclid(period);
    if !rem.is_finite() {
        rem = 0.0;
    }
    let mut idx = 0usize;
    while idx + 1 < pat.len() && (rem > pat[idx] || (rem == pat[idx] && pat[idx] > 0.0)) {
        rem -= pat[idx];
        idx += 1;
    }
    let mut dash_rem = (pat[idx] - rem).max(0.0);
    let mut is_on = (idx & 1) == 0;
    let mut guard = 0usize;
    while !is_on && dash_rem <= 1e-12 && guard < pat.len() {
        idx = (idx + 1) % pat.len();
        is_on = (idx & 1) == 0;
        dash_rem = pat[idx];
        guard += 1;
    }
    (idx, dash_rem, is_on)
}

/// Integrate exact ON fraction along `[phase0, phase0 + len]` for short subpaths under a subpixel
/// dash period (`guiones_empiezan`: ISO 32000-1 §8.4.3.6 resets dash phase on every subpath!).
#[inline]
fn exact_short_subpath_duty(
    pat: &[f64],
    period: f64,
    phase0: f64,
    len: f64,
    line_cap: u8,
    lw_px: f64,
) -> f32 {
    if len <= 1e-12 {
        let (_, _, is_on) = locate_dash_state(pat, period, phase0);
        return if is_on { 1.0 } else { 0.0 };
    }
    let cap_ext = if line_cap == 1 || line_cap == 2 { lw_px } else { 0.0 };
    let full_periods = (len / period).floor();
    let rem_len = len - full_periods * period;
    let eff_on_period: f64 = if cap_ext > 0.0 {
        let eff_off: f64 = pat.iter().skip(1).step_by(2).map(|&g| (g - cap_ext).max(0.0)).sum();
        (period - eff_off).clamp(0.0, period)
    } else {
        pat.iter().step_by(2).sum()
    };
    let mut on_total = full_periods * eff_on_period;
    let mut left = rem_len;
    let (mut idx, mut drem, mut is_on) = locate_dash_state(pat, period, phase0);
    let mut steps = 0usize;
    while left > 1e-15 && steps <= pat.len() * 2 + 2 {
        steps += 1;
        if drem <= 1e-15 {
            idx = (idx + 1) % pat.len();
            is_on = (idx & 1) == 0;
            drem = pat[idx];
            continue;
        }
        let take = left.min(drem);
        if is_on {
            on_total += take;
        } else if cap_ext > 0.0 {
            on_total += take.min(cap_ext);
        }
        left -= take;
        drem -= take;
    }
    (on_total / len).clamp(0.0, 1.0) as f32
}

/// Zero-allocation reusable dasher with exact Liang-Barsky viewport clipping and O(1) modular
/// phase skipping for off-screen segment spans (handles 10^9 pt off-page lines in O(1) memory!).
/// Returns `(used_out, duty)`:
/// - `used_out == true`: caller should stroke `out` (which may be empty if clipped out), `duty == 1.0`.
/// - `used_out == false`: caller should stroke the original `subpaths` attenuated by `duty` (subpixel period limit or no dashes).
pub fn dash_subpaths_into(
    subpaths: &[Subpath],
    dash_array: &[f64],
    dash_phase: f64,
    scale: f64,
    line_cap: u8,
    line_width_px: f64,
    clip_bbox: Option<[f64; 4]>,
    out: &mut Vec<Subpath>,
) -> (bool, f32) {
    if dash_array.is_empty() {
        out.clear();
        return (false, 1.0);
    }
    let mut pat_buf = [0.0f64; 32];
    let mut pat_len = 0usize;
    let mut pat_vec = Vec::new();
    let pat: &[f64] = if dash_array.len() <= 16 {
        for &v in dash_array {
            pat_buf[pat_len] = v.max(0.0) * scale;
            pat_len += 1;
        }
        if pat_len % 2 == 1 {
            for i in 0..pat_len {
                pat_buf[pat_len + i] = pat_buf[i];
            }
            pat_len *= 2;
        }
        &pat_buf[..pat_len]
    } else {
        pat_vec.reserve(dash_array.len() * 2);
        for &v in dash_array {
            pat_vec.push(v.max(0.0) * scale);
        }
        if pat_vec.len() % 2 == 1 {
            let copy = pat_vec.clone();
            pat_vec.extend_from_slice(&copy);
        }
        &pat_vec
    };

    let period: f64 = pat.iter().sum();
    if period <= 0.0 || !period.is_finite() {
        // ISO 32000-1 §8.4.3.6 (`A3-ALTO-02`): all-zero dash array `[0 0] 0 d` paints nothing.
        out.clear();
        return (true, 0.0);
    }
    let init_phase = (dash_phase * scale).rem_euclid(period);
    let init_phase = if init_phase.is_finite() { init_phase } else { 0.0 };

    let on_sum: f64 = pat.iter().step_by(2).sum();
    if period < 0.25 {
        let asymp_duty = if line_cap == 1 || line_cap == 2 {
            let eff_off: f64 = pat
                .iter()
                .skip(1)
                .step_by(2)
                .map(|&g| (g - line_width_px).max(0.0))
                .sum();
            (1.0 - eff_off / period).clamp(0.0, 1.0) as f32
        } else {
            (on_sum / period).clamp(0.0, 1.0) as f32
        };
        let mut total_len = 0.0f64;
        let mut weighted_duty = 0.0f64;
        let mut has_short = false;
        for sp in subpaths {
            let n = sp.pts.len();
            if n < 2 {
                continue;
            }
            let sc = if sp.closed { n } else { n - 1 };
            let mut slen = 0.0f64;
            for i in 0..sc {
                let a = sp.pts[i];
                let b = sp.pts[(i + 1) % n];
                let l = (b.0 - a.0).hypot(b.1 - a.1);
                if l.is_finite() {
                    slen += l;
                }
            }
            if slen < 8.0 * period {
                has_short = true;
                let sd = exact_short_subpath_duty(pat, period, init_phase, slen, line_cap, line_width_px) as f64;
                weighted_duty += slen * sd;
            } else {
                weighted_duty += slen * (asymp_duty as f64);
            }
            total_len += slen;
        }
        let duty = if has_short && total_len > 1e-12 {
            (weighted_duty / total_len).clamp(0.0, 1.0) as f32
        } else {
            asymp_duty
        };
        out.clear();
        return (false, duty);
    }

    let mut used = 0usize;
    const MAX_DASHES: usize = 8_000_000;
    let push_dash = |pts_src: &[(f64, f64)], closed: bool, out: &mut Vec<Subpath>, used: &mut usize| {
        if *used >= MAX_DASHES {
            return;
        }
        if *used < out.len() {
            out[*used].pts.clear();
            out[*used].pts.extend_from_slice(pts_src);
            out[*used].closed = closed;
        } else {
            out.push(Subpath {
                pts: pts_src.to_vec(),
                closed,
            });
        }
        *used += 1;
    };

    let mut cur_pts: Vec<(f64, f64)> = Vec::with_capacity(16);

    for sp in subpaths {
        if sp.pts.is_empty() {
            continue;
        }
        let mut arc_phase = init_phase;
        let (mut idx, mut dash_rem, mut is_on) = locate_dash_state(pat, period, arc_phase);
        if sp.pts.len() < 2 {
            // Zero-length subpath (`m h`): emit only if initial dash phase is ON (`A3-ALTO-02`).
            if is_on {
                push_dash(&[sp.pts[0], sp.pts[0]], sp.closed, out, &mut used);
            }
            continue;
        }
        let seg_count = if sp.closed { sp.pts.len() } else { sp.pts.len() - 1 };
        let mut any_nonzero_seg = false;
        let sp_first_dash_idx = used;
        let sp_started_on_nonzero = is_on && dash_rem > 1e-12;
        let mut sp_had_off_gap = !sp_started_on_nonzero;
        let mut sp_ended_in_continuous_on = false;
        cur_pts.clear();

        for s in 0..seg_count {
            let p0 = sp.pts[s];
            let p1 = sp.pts[(s + 1) % sp.pts.len()];
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let seg_len = dx.hypot(dy);
            if seg_len < 1e-12 || !seg_len.is_finite() {
                continue;
            }
            any_nonzero_seg = true;

            // Compute visible parameter interval [t_start, t_end] against clip_bbox
            let (t_start, t_end) = if let Some(bb) = clip_bbox {
                match clip_segment_to_bbox(p0, p1, bb) {
                    Some((ta, tb)) => (ta, tb),
                    None => {
                        // Entire segment is off-screen: flush open dash and advance phase in O(1)!
                        if !cur_pts.is_empty() {
                            push_dash(&cur_pts, false, out, &mut used);
                            cur_pts.clear();
                        }
                        sp_had_off_gap = true;
                        arc_phase = (arc_phase + seg_len).rem_euclid(period);
                        let st = locate_dash_state(pat, period, arc_phase);
                        idx = st.0;
                        dash_rem = st.1;
                        is_on = st.2;
                        continue;
                    }
                }
            } else {
                (0.0, 1.0)
            };

            let dist_start = t_start * seg_len;
            // Re-anchor on clipped endpoints `(q0, q1)` with `local_dist` in `[0.0, vis_len]` so
            // huge off-screen coordinates (e.g. `-1e18`) preserve full 53-bit IEEE-754 mantissa
            // precision on screen and never stall when `step < 0.5 ULP(dist_start)`!
            let q0 = (p0.0 + t_start * dx, p0.1 + t_start * dy);
            let q1 = (p0.0 + t_end * dx, p0.1 + t_end * dy);
            let vdx = q1.0 - q0.0;
            let vdy = q1.1 - q0.1;
            let vis_len = (vdx * vdx + vdy * vdy).sqrt();
            if !vis_len.is_finite() {
                arc_phase = (arc_phase + seg_len.rem_euclid(period)).rem_euclid(period);
                continue;
            }
            let (ux, uy) = if vis_len > 1e-12 {
                (vdx / vis_len, vdy / vis_len)
            } else {
                let inv_len = 1.0 / seg_len;
                (dx * inv_len, dy * inv_len)
            };

            // Skip off-screen prefix in O(1) while preserving exact dash phase
            if dist_start > 1e-12 {
                if !cur_pts.is_empty() {
                    push_dash(&cur_pts, false, out, &mut used);
                    cur_pts.clear();
                }
                sp_had_off_gap = true;
                let phase_at_q0 = (arc_phase + dist_start.rem_euclid(period)).rem_euclid(period);
                let st = locate_dash_state(pat, period, phase_at_q0);
                idx = st.0;
                dash_rem = st.1;
                is_on = st.2;
            }

            let emit_zero_on_dot = |pt: (f64, f64),
                                    ux: f64,
                                    uy: f64,
                                    out: &mut Vec<Subpath>,
                                    used: &mut usize| {
                if line_cap == 2 {
                    let eps = 1e-6;
                    push_dash(
                        &[(pt.0 - ux * eps, pt.1 - uy * eps), (pt.0 + ux * eps, pt.1 + uy * eps)],
                        false,
                        out,
                        used,
                    );
                } else {
                    push_dash(&[pt, pt], false, out, used);
                }
            };

            let mut local_dist = 0.0f64;
            while local_dist < vis_len - 1e-12 && used < MAX_DASHES {
                if !is_on && dash_rem <= 1e-12 {
                    let mut guard = 0;
                    while !is_on && dash_rem <= 1e-12 && guard < pat.len() {
                        idx = (idx + 1) % pat.len();
                        is_on = (idx % 2) == 0;
                        dash_rem = pat[idx];
                        guard += 1;
                    }
                    if !is_on && dash_rem <= 1e-12 {
                        break;
                    }
                }
                if is_on && dash_rem <= 1e-12 {
                    if !cur_pts.is_empty() {
                        push_dash(&cur_pts, false, out, &mut used);
                        cur_pts.clear();
                    }
                    let pt = (q0.0 + ux * local_dist, q0.1 + uy * local_dist);
                    emit_zero_on_dot(pt, ux, uy, out, &mut used);
                    idx = (idx + 1) % pat.len();
                    is_on = (idx % 2) == 0;
                    dash_rem = pat[idx];
                    let mut guard = 0;
                    while !is_on && dash_rem <= 1e-12 && guard < pat.len() {
                        idx = (idx + 1) % pat.len();
                        is_on = (idx % 2) == 0;
                        dash_rem = pat[idx];
                        guard += 1;
                    }
                    if !is_on {
                        sp_had_off_gap = true;
                    }
                    continue;
                }
                let left = vis_len - local_dist;
                let step = left.min(dash_rem);
                let next_dist = local_dist + step;
                if next_dist <= local_dist {
                    break;
                }
                let a = (q0.0 + ux * local_dist, q0.1 + uy * local_dist);
                let b = (q0.0 + ux * next_dist, q0.1 + uy * next_dist);
                if is_on {
                    if cur_pts.is_empty() {
                        cur_pts.push(a);
                    }
                    cur_pts.push(b);
                } else {
                    sp_had_off_gap = true;
                }
                local_dist = next_dist;
                dash_rem -= step;
                if s + 1 == seg_count && t_end >= 1.0 - 1e-12 && (vis_len - local_dist) <= 1e-12 && is_on {
                    sp_ended_in_continuous_on = true;
                }
                if dash_rem <= 1e-12 {
                    let was_on = is_on;
                    idx = (idx + 1) % pat.len();
                    is_on = (idx % 2) == 0;
                    dash_rem = pat[idx];
                    let mut guard = 0;
                    while !is_on && dash_rem <= 1e-12 && guard < pat.len() {
                        idx = (idx + 1) % pat.len();
                        is_on = (idx % 2) == 0;
                        dash_rem = pat[idx];
                        guard += 1;
                    }
                    if was_on && !is_on {
                        sp_had_off_gap = true;
                        if !cur_pts.is_empty() {
                            push_dash(&cur_pts, false, out, &mut used);
                            cur_pts.clear();
                        }
                    }
                    if s + 1 == seg_count
                        && !sp.closed
                        && t_end >= 1.0 - 1e-12
                        && (vis_len - local_dist) <= 1e-12
                        && is_on
                        && dash_rem <= 1e-12
                        && used < MAX_DASHES
                    {
                        emit_zero_on_dot(q1, ux, uy, out, &mut used);
                    }
                }
            }
            // Advance exact phase to end of full unclipped segment in O(1)
            arc_phase = (arc_phase + seg_len.rem_euclid(period)).rem_euclid(period);
            if t_end < 1.0 - 1e-12 {
                if !cur_pts.is_empty() {
                    push_dash(&cur_pts, false, out, &mut used);
                    cur_pts.clear();
                }
                sp_had_off_gap = true;
                let st = locate_dash_state(pat, period, arc_phase);
                idx = st.0;
                dash_rem = st.1;
                is_on = st.2;
            }
        }
        if !any_nonzero_seg {
            if is_on {
                push_dash(&[sp.pts[0], sp.pts[0]], sp.closed, out, &mut used);
            }
        } else if sp.closed && sp_started_on_nonzero && sp_ended_in_continuous_on {
            if !sp_had_off_gap {
                if !cur_pts.is_empty() {
                    push_dash(&cur_pts, true, out, &mut used);
                    cur_pts.clear();
                }
            } else if (!cur_pts.is_empty() || init_phase > 1e-9) && used > sp_first_dash_idx {
                if !cur_pts.is_empty() {
                    let first_tail: Vec<(f64, f64)> = out[sp_first_dash_idx].pts[1..].to_vec();
                    cur_pts.extend_from_slice(&first_tail);
                    out[sp_first_dash_idx].pts.clear();
                    out[sp_first_dash_idx].pts.extend_from_slice(&cur_pts);
                    cur_pts.clear();
                } else if used >= sp_first_dash_idx + 2 && init_phase > 1e-9 {
                    let first_tail: Vec<(f64, f64)> = out[sp_first_dash_idx].pts[1..].to_vec();
                    let last_idx = used - 1;
                    out[last_idx].pts.extend_from_slice(&first_tail);
                    let merged = std::mem::take(&mut out[last_idx].pts);
                    out[sp_first_dash_idx].pts = merged;
                    used -= 1;
                }
            } else if !cur_pts.is_empty() {
                push_dash(&cur_pts, false, out, &mut used);
                cur_pts.clear();
            }
        } else if !cur_pts.is_empty() {
            push_dash(&cur_pts, false, out, &mut used);
            cur_pts.clear();
        }
    }
    out.truncate(used);
    (true, 1.0)
}

/// Apply dash pattern in device space with optional viewport clipping.
/// Returns `(dashed_subpaths, duty_cycle_attenuation)`.
pub fn dash_subpaths(
    subpaths: &[Subpath],
    dash_array: &[f64],
    dash_phase: f64,
    scale: f64,
    line_cap: u8,
    line_width_px: f64,
    clip_bbox: Option<[f64; 4]>,
) -> (Vec<Subpath>, f32) {
    let mut out = Vec::new();
    let (used_out, duty) = dash_subpaths_into(
        subpaths,
        dash_array,
        dash_phase,
        scale,
        line_cap,
        line_width_px,
        clip_bbox,
        &mut out,
    );
    if used_out {
        (out, duty)
    } else {
        (subpaths.to_vec(), duty)
    }
}

/// Zero-heap-allocation stack deduplication set for short strokes (`<= 16` segments/joins,
/// covering `trazo_repasado` and 99.9% of CAD/diagram strokes with 0 mallocs and 0 SipHash!),
/// spilling to `HashSet` only when a single stroke exceeds 16 unique items (`e_ida` 1500×).
enum SmallDedupSet<T: Copy + Default + Eq + std::hash::Hash> {
    None,
    Inline { buf: [T; 16], len: usize },
    Heap(crate::render::FxHashSet<T>),
}

impl<T: Copy + Default + Eq + std::hash::Hash> SmallDedupSet<T> {
    #[inline]
    fn new(active: bool, est: usize) -> Self {
        if !active {
            Self::None
        } else if est <= 16 {
            Self::Inline {
                buf: [T::default(); 16],
                len: 0,
            }
        } else {
            Self::Heap(crate::render::FxHashSet::with_capacity_and_hasher(
                est.min(131_072),
                Default::default(),
            ))
        }
    }

    #[inline]
    fn insert(&mut self, val: T) -> bool {
        match self {
            Self::None => true,
            Self::Inline { buf, len } => {
                for i in 0..*len {
                    if buf[i] == val {
                        return false;
                    }
                }
                if *len < 16 {
                    buf[*len] = val;
                    *len += 1;
                    true
                } else {
                    let mut hs =
                        crate::render::FxHashSet::with_capacity_and_hasher(32, Default::default());
                    for i in 0..16 {
                        hs.insert(buf[i]);
                    }
                    let added = hs.insert(val);
                    *self = Self::Heap(hs);
                    added
                }
            }
            Self::Heap(hs) => hs.insert(val),
        }
    }
}

/// Zero-allocation callback-based stroke expander: reuses scratch buffers across all subpaths
/// and streams every stroke outline edge `(x0, y0, x1, y1)` directly to `on_edge`!
pub fn stroke_subpaths_into_edges<F>(
    subpaths: &[Subpath],
    line_width_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
    mut on_edge: F,
) where
    F: FnMut(f64, f64, f64, f64),
{
    let hw = (line_width_px * 0.5).max(1e-6);
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(32);
    let mut tangents: Vec<(f64, f64)> = Vec::with_capacity(32);
    let mut normals: Vec<(f64, f64)> = Vec::with_capacity(32);
    let mut left: Vec<(f64, f64)> = Vec::with_capacity(64);
    let mut right: Vec<(f64, f64)> = Vec::with_capacity(64);
    let total_raw_pts: usize = subpaths.iter().map(|s| s.pts.len()).sum();
    let has_any_joins = subpaths.iter().any(|s| s.pts.len() >= 3);
    let mut global_seen_segs: SmallDedupSet<((u64, u64), (u64, u64))> =
        SmallDedupSet::new(total_raw_pts >= 3, total_raw_pts);
    let mut global_seen_joins: SmallDedupSet<((u64, u64), (u64, u64), (u64, u64))> =
        SmallDedupSet::new(has_any_joins && total_raw_pts >= 4, total_raw_pts);

    for sp in subpaths {
        if sp.pts.is_empty() {
            continue;
        }
        pts.clear();
        for &p in &sp.pts {
            if let Some(&last) = pts.last() {
                let dx = p.0 - last.0;
                let dy = p.1 - last.1;
                if dx * dx + dy * dy > 1e-18 {
                    pts.push(p);
                }
            } else {
                pts.push(p);
            }
        }
        if sp.closed && pts.len() > 1 {
            let first = pts[0];
            if let Some(&last) = pts.last() {
                let dx = first.0 - last.0;
                let dy = first.1 - last.1;
                if dx * dx + dy * dy <= 1e-18 {
                    pts.pop();
                }
            }
        }

        if pts.len() <= 1 {
            if (sp.pts.len() >= 2 || sp.closed) && line_cap == 1 {
                let d = make_disk_poly(pts[0], hw);
                let n = d.pts.len();
                for i in 0..n {
                    let a = d.pts[i];
                    let b = d.pts[(i + 1) % n];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
            continue;
        }

        let n = pts.len();
        let seg_count = if sp.closed { n } else { n - 1 };

        tangents.clear();
        normals.clear();
        for i in 0..seg_count {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = (dx * dx + dy * dy).sqrt().max(1e-12);
            let tx = dx / len;
            let ty = dy / len;
            tangents.push((tx, ty));
            normals.push((-ty, tx));
        }

        if sp.closed && hw < 0.25 && line_join == 1 {
            // Fast hairline closed polygon: round join with hw < 0.25px is exact bevel (no cross/add_join overhead!)
            left.clear();
            right.clear();
            for i in 0..n {
                let prev_s = (i + n - 1) % n;
                let p = pts[i];
                let n0 = normals[prev_s];
                let n1 = normals[i];
                left.push((p.0 + n0.0 * hw, p.1 + n0.1 * hw));
                left.push((p.0 + n1.0 * hw, p.1 + n1.1 * hw));
                right.push((p.0 - n0.0 * hw, p.1 - n0.1 * hw));
                right.push((p.0 - n1.0 * hw, p.1 - n1.1 * hw));
            }
            let nl = left.len();
            if nl >= 2 {
                for i in 0..nl {
                    let a = left[i];
                    let b = left[(i + 1) % nl];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
            let nr = right.len();
            if nr >= 2 {
                for i in 0..nr {
                    let a = right[nr - 1 - i];
                    let b = right[if i + 1 == nr { nr - 1 } else { nr - 2 - i }];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
            continue;
        }

        // Emit positively-oriented (CCW) convex quads per segment + CCW join fans + CCW end caps.
        // Guarantees NonZero winding >= +1 everywhere covered by the pen — immune to self-intersection
        // winding cancellation on thick strokes, sharp turns, and 180° foldbacks!
        // When `seg_count >= 128`, deduplicate exact bit-identical undirected segments and symmetric
        // join triplets so retraced paths (`e_ida` 1500× back-and-forth) emit each unique polygon once!
        let _ = &mut right;
        for i in 0..seg_count {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if total_raw_pts >= 3 {
                let ka = (a.0.to_bits(), a.1.to_bits());
                let kb = (b.0.to_bits(), b.1.to_bits());
                let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
                if !global_seen_segs.insert(key) {
                    continue;
                }
            }
            let nm = normals[i];
            let q0 = (a.0 - nm.0 * hw, a.1 - nm.1 * hw);
            let q1 = (b.0 - nm.0 * hw, b.1 - nm.1 * hw);
            let q2 = (b.0 + nm.0 * hw, b.1 + nm.1 * hw);
            let q3 = (a.0 + nm.0 * hw, a.1 + nm.1 * hw);
            on_edge(q0.0, q0.1, q1.0, q1.1);
            on_edge(q1.0, q1.1, q2.0, q2.1);
            on_edge(q2.0, q2.1, q3.0, q3.1);
            on_edge(q3.0, q3.1, q0.0, q0.1);
        }

        let join_range = if sp.closed { 0..n } else { 1..(n - 1) };
        for i in join_range {
            let prev_s = (i + n - 1) % n;
            let next_s = i;
            let p = pts[i];
            if has_any_joins && total_raw_pts >= 4 {
                let pa = pts[prev_s];
                let pb = pts[(i + 1) % n];
                let ka = (pa.0.to_bits(), pa.1.to_bits());
                let kc = (p.0.to_bits(), p.1.to_bits());
                let kb = (pb.0.to_bits(), pb.1.to_bits());
                let key = if ka <= kb { (ka, kc, kb) } else { (kb, kc, ka) };
                if !global_seen_joins.insert(key) {
                    continue;
                }
            }
            let n0 = normals[prev_s];
            let n1 = normals[next_s];
            let t0 = tangents[prev_s];
            let t1 = tangents[next_s];
            let cross = t0.0 * t1.1 - t0.1 * t1.0;
            left.clear();
            if cross.abs() < 1e-12 {
                let dot = t0.0 * t1.0 + t0.1 * t1.1;
                if dot < -0.5 && line_join == 1 {
                    let steps =
                        ((hw * 0.8).ceil() as usize).clamp(if hw < 0.5 { 3 } else { 6 }, 24);
                    let a0 = (-n0.1).atan2(-n0.0);
                    left.push(p);
                    for k in 0..=steps {
                        let a = a0 + std::f64::consts::PI * (k as f64 / steps as f64);
                        left.push((p.0 + a.cos() * hw, p.1 + a.sin() * hw));
                    }
                } else {
                    continue;
                }
            } else {
                let (u0, u1) = if cross < 0.0 {
                    (n1, n0)
                } else {
                    ((-n0.0, -n0.1), (-n1.0, -n1.1))
                };
                left.push(p);
                add_join(&mut left, p, u0, u1, hw, line_join, miter_limit, true);
            }
            let nl = left.len();
            if nl >= 3 {
                for k in 0..nl {
                    let a = left[k];
                    let b = left[(k + 1) % nl];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
        }

        if !sp.closed && line_cap != 0 {
            // End cap at pts[n - 1] in direction +t_end
            left.clear();
            build_ccw_cap(&mut left, pts[n - 1], normals[n - 2], tangents[n - 2], hw, line_cap);
            let nl = left.len();
            if nl >= 3 {
                for k in 0..nl {
                    let a = left[k];
                    let b = left[(k + 1) % nl];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
            // Start cap at pts[0] in direction -t_start
            left.clear();
            build_ccw_cap(
                &mut left,
                pts[0],
                (-normals[0].0, -normals[0].1),
                (-tangents[0].0, -tangents[0].1),
                hw,
                line_cap,
            );
            let nl = left.len();
            if nl >= 3 {
                for k in 0..nl {
                    let a = left[k];
                    let b = left[(k + 1) % nl];
                    on_edge(a.0, a.1, b.0, b.1);
                }
            }
        }
    }
}

/// Expand flattened polylines into filled stroke outline polygons.
/// Handles miter/round/bevel joins, butt/round/square caps, and zero-length round-cap disks!
pub fn stroke_to_polygons(
    subpaths: &[Subpath],
    line_width_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
) -> Vec<Subpath> {
    stroke_to_polygons_scaled(subpaths, line_width_px, line_cap, line_join, miter_limit, 1.0)
}

/// Same as `stroke_to_polygons` with `arc_scale` specifying the maximum device-space scale factor
/// (used for non-uniform/anisotropic CTMs so round caps/joins/disks stay smooth after scaling, `A3-ALTO-01`).
pub fn stroke_to_polygons_scaled(
    subpaths: &[Subpath],
    line_width_px: f64,
    line_cap: u8,
    line_join: u8,
    miter_limit: f64,
    arc_scale: f64,
) -> Vec<Subpath> {
    let hw = (line_width_px * 0.5).max(1e-6);
    let eff_hw = (hw * arc_scale.max(1.0)).max(hw);
    let mut polys: Vec<Subpath> = Vec::new();
    let total_raw_pts_p: usize = subpaths.iter().map(|s| s.pts.len()).sum();
    let has_any_joins_p = subpaths.iter().any(|s| s.pts.len() >= 3);
    let mut poly_seen_segs: SmallDedupSet<((u64, u64), (u64, u64))> =
        SmallDedupSet::new(total_raw_pts_p >= 3, total_raw_pts_p);
    let mut poly_seen_joins: SmallDedupSet<((u64, u64), (u64, u64), (u64, u64))> =
        SmallDedupSet::new(has_any_joins_p && total_raw_pts_p >= 4, total_raw_pts_p);

    for sp in subpaths {
        if sp.pts.is_empty() {
            continue;
        }
        // Remove consecutive duplicate points, while detecting degenerate zero-length subpaths
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(sp.pts.len());
        for &p in &sp.pts {
            if let Some(&last) = pts.last() {
                if (p.0 - last.0).hypot(p.1 - last.1) > 1e-9 {
                    pts.push(p);
                }
            } else {
                pts.push(p);
            }
        }
        if sp.closed && pts.len() > 1 {
            let first = pts[0];
            if let Some(&last) = pts.last() {
                if (first.0 - last.0).hypot(first.1 - last.1) <= 1e-9 {
                    pts.pop();
                }
            }
        }

        // ISO 32000 §8.5.3.2: zero-length subpath (`x y m x y l` or closed `x y m h`) with round cap (`1 J`)
        // paints a filled circle of diameter line_width; with butt (`0 J`) or square (`2 J`) cap paints nothing.
        if pts.len() <= 1 {
            if (sp.pts.len() >= 2 || sp.closed) && line_cap == 1 {
                polys.push(make_disk_poly_scaled(pts[0], hw, eff_hw));
            }
            continue;
        }

        let n = pts.len();
        let seg_count = if sp.closed { n } else { n - 1 };

        // Compute unit tangent & left-normal for each segment
        let mut tangents = Vec::with_capacity(seg_count);
        let mut normals = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = (dx * dx + dy * dy).sqrt().max(1e-12);
            let tx = dx / len;
            let ty = dy / len;
            tangents.push((tx, ty));
            normals.push((-ty, tx)); // left normal
        }

        // Emit positively-oriented (CCW) convex quads per segment + CCW join fans + CCW end caps
        // for BOTH closed and open polylines (NonZero union, immune to self-intersection holes!).
        for i in 0..seg_count {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if total_raw_pts_p >= 3 {
                let ka = (a.0.to_bits(), a.1.to_bits());
                let kb = (b.0.to_bits(), b.1.to_bits());
                let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
                if !poly_seen_segs.insert(key) {
                    continue;
                }
            }
            let nm = normals[i];
            polys.push(Subpath {
                pts: vec![
                    (a.0 - nm.0 * hw, a.1 - nm.1 * hw),
                    (b.0 - nm.0 * hw, b.1 - nm.1 * hw),
                    (b.0 + nm.0 * hw, b.1 + nm.1 * hw),
                    (a.0 + nm.0 * hw, a.1 + nm.1 * hw),
                ],
                closed: true,
            });
        }
        let join_range = if sp.closed { 0..n } else { 1..(n - 1) };
        for i in join_range {
            let prev_s = (i + n - 1) % n;
            let next_s = i;
            let p = pts[i];
            if has_any_joins_p && total_raw_pts_p >= 4 {
                let pa = pts[prev_s];
                let pb = pts[(i + 1) % n];
                let ka = (pa.0.to_bits(), pa.1.to_bits());
                let kc = (p.0.to_bits(), p.1.to_bits());
                let kb = (pb.0.to_bits(), pb.1.to_bits());
                let key = if ka <= kb { (ka, kc, kb) } else { (kb, kc, ka) };
                if !poly_seen_joins.insert(key) {
                    continue;
                }
            }
            let n0 = normals[prev_s];
            let n1 = normals[next_s];
            let t0 = tangents[prev_s];
            let t1 = tangents[next_s];
            let cross = t0.0 * t1.1 - t0.1 * t1.0;
            if cross.abs() < 1e-12 {
                let dot = t0.0 * t1.0 + t0.1 * t1.1;
                if dot < -0.5 && line_join == 1 {
                    let steps =
                        ((eff_hw * 0.8).ceil() as usize).clamp(if eff_hw < 0.5 { 3 } else { 6 }, 48);
                    let a0 = (-n0.1).atan2(-n0.0);
                    let mut jp = Vec::with_capacity(steps + 2);
                    jp.push(p);
                    for k in 0..=steps {
                        let a = a0 + std::f64::consts::PI * (k as f64 / steps as f64);
                        jp.push((p.0 + a.cos() * hw, p.1 + a.sin() * hw));
                    }
                    polys.push(Subpath {
                        pts: jp,
                        closed: true,
                    });
                }
                continue;
            }
            let (u0, u1) = if cross < 0.0 {
                (n1, n0)
            } else {
                ((-n0.0, -n0.1), (-n1.0, -n1.1))
            };
            let mut jp = Vec::with_capacity(8);
            jp.push(p);
            add_join_scaled(&mut jp, p, u0, u1, hw, eff_hw, line_join, miter_limit, true);
            polys.push(Subpath {
                pts: jp,
                closed: true,
            });
        }
        if !sp.closed && line_cap != 0 {
            let mut c1 = Vec::with_capacity(16);
            build_ccw_cap_scaled(&mut c1, pts[n - 1], normals[n - 2], tangents[n - 2], hw, eff_hw, line_cap);
            if c1.len() >= 3 {
                polys.push(Subpath {
                    pts: c1,
                    closed: true,
                });
            }
            let mut c0 = Vec::with_capacity(16);
            build_ccw_cap_scaled(
                &mut c0,
                pts[0],
                (-normals[0].0, -normals[0].1),
                (-tangents[0].0, -tangents[0].1),
                hw,
                eff_hw,
                line_cap,
            );
            if c0.len() >= 3 {
                polys.push(Subpath {
                    pts: c0,
                    closed: true,
                });
            }
        }
    }

    polys
}

/// Build a positively-oriented (CCW) convex end-cap polygon at `p` extending in direction `+t`
/// with left normal `n` (butt cap `0` needs no extra polygon since the segment quad ends at `p`).
fn build_ccw_cap(
    out: &mut Vec<(f64, f64)>,
    p: (f64, f64),
    n: (f64, f64),
    t: (f64, f64),
    hw: f64,
    cap: u8,
) {
    build_ccw_cap_scaled(out, p, n, t, hw, hw, cap);
}

fn build_ccw_cap_scaled(
    out: &mut Vec<(f64, f64)>,
    p: (f64, f64),
    n: (f64, f64),
    t: (f64, f64),
    hw: f64,
    eff_hw: f64,
    cap: u8,
) {
    match cap {
        1 => {
            // Round cap: CCW semicircle from -n through +t to +n
            if eff_hw < 0.15 {
                out.push((p.0 - n.0 * hw, p.1 - n.1 * hw));
                out.push((p.0 + t.0 * hw, p.1 + t.1 * hw));
                out.push((p.0 + n.0 * hw, p.1 + n.1 * hw));
                return;
            }
            let steps = ((eff_hw * 0.8).ceil() as usize).clamp(if eff_hw < 0.5 { 3 } else { 6 }, 48);
            let a0 = (-n.1).atan2(-n.0);
            for i in 0..=steps {
                let a = a0 + std::f64::consts::PI * (i as f64 / steps as f64);
                out.push((p.0 + a.cos() * hw, p.1 + a.sin() * hw));
            }
        }
        2 => {
            // Projecting square cap: CCW rectangle from p - n*hw -> p + (t-n)*hw -> p + (t+n)*hw -> p + n*hw
            out.push((p.0 - n.0 * hw, p.1 - n.1 * hw));
            out.push((p.0 + (t.0 - n.0) * hw, p.1 + (t.1 - n.1) * hw));
            out.push((p.0 + (t.0 + n.0) * hw, p.1 + (t.1 + n.1) * hw));
            out.push((p.0 + n.0 * hw, p.1 + n.1 * hw));
        }
        _ => {}
    }
}

fn add_join(
    out: &mut Vec<(f64, f64)>,
    p: (f64, f64),
    n0: (f64, f64),
    n1: (f64, f64),
    hw: f64,
    join: u8,
    miter_limit: f64,
    ccw: bool,
) {
    add_join_scaled(out, p, n0, n1, hw, hw, join, miter_limit, ccw);
}

fn add_join_scaled(
    out: &mut Vec<(f64, f64)>,
    p: (f64, f64),
    n0: (f64, f64),
    n1: (f64, f64),
    hw: f64,
    eff_hw: f64,
    join: u8,
    miter_limit: f64,
    ccw: bool,
) {
    let p0 = (p.0 + n0.0 * hw, p.1 + n0.1 * hw);
    let p1 = (p.0 + n1.0 * hw, p.1 + n1.1 * hw);
    out.push(p0);
    match join {
        0 => {
            // Miter join: miter_ratio = 1 / sin(theta/2) = sqrt(2 / (1 + dot(n0, n1)))
            let dot = (n0.0 * n1.0 + n0.1 * n1.1).clamp(-1.0, 1.0);
            let denom = 1.0 + dot;
            if denom > 1e-12 {
                let inv_sin_half_sq = 2.0 / denom;
                if inv_sin_half_sq <= miter_limit * miter_limit {
                    let scale = hw / (0.5 * denom);
                    let mx = p.0 + 0.5 * (n0.0 + n1.0) * scale;
                    let my = p.1 + 0.5 * (n0.1 + n1.1) * scale;
                    out.push((mx, my));
                }
            }
            out.push(p1);
        }
        1 => {
            // Round join (bevel for sub-pixel hairlines < 0.25px: chord error < 0.02 px, 0 trig calls!)
            if eff_hw < 0.25 {
                out.push(p1);
                return;
            }
            let a0 = n0.1.atan2(n0.0);
            let a1 = n1.1.atan2(n1.0);
            let mut da = a1 - a0;
            if ccw {
                if da < 0.0 {
                    da += std::f64::consts::TAU;
                }
            } else if da > 0.0 {
                da -= std::f64::consts::TAU;
            }
            let steps = ((da.abs() * eff_hw * 0.5).ceil() as usize).clamp(2, 32);
            for i in 1..steps {
                let a = a0 + da * (i as f64 / steps as f64);
                out.push((p.0 + a.cos() * hw, p.1 + a.sin() * hw));
            }
            out.push(p1);
        }
        _ => {
            // Bevel join
            out.push(p1);
        }
    }
}

pub fn make_disk_poly(center: (f64, f64), r: f64) -> Subpath {
    make_disk_poly_scaled(center, r, r)
}

pub fn make_disk_poly_scaled(center: (f64, f64), r: f64, eff_r: f64) -> Subpath {
    let steps = ((eff_r * 3.0).ceil() as usize).clamp(12, 96);
    let mut pts = Vec::with_capacity(steps);
    for i in 0..steps {
        let a = std::f64::consts::TAU * (i as f64 / steps as f64);
        pts.push((center.0 + a.cos() * r, center.1 + a.sin() * r));
    }
    Subpath { pts, closed: true }
}
