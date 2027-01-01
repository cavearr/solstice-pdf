// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::color::ColorSpace;
use crate::pdf::object::PdfObj;
use crate::render::blend::{BlendMode, SoftMask};

/// Pattern bound at `sc`/`scn`/`SC`/`SCN` time (`A3-ALTO-16`, ISO 32000-1 §8.7.3.1):
/// preserves the resolved pattern dictionary/stream, object number, and pattern-space anchor CTM
/// across nested Form XObjects with distinct `/Resources` or `/Matrix`!
#[derive(Clone)]
pub struct BoundPattern {
    pub name: Vec<u8>,
    pub obj_num: u32,
    pub obj: Option<Arc<PdfObj>>,
    pub anchor_base_ctm: Matrix,
}

pub const MAX_GSTATE_DEPTH: usize = 131_072;

/// 2D affine matrix `[a, b, c, d, e, f]` matching PDF row-vector convention:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
#[derive(Debug, Clone, Copy)]
pub struct Matrix(pub [f64; 6]);

impl Matrix {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    #[inline(always)]
    pub fn transform(&self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }

    /// PDF `m1.concat(m2)` = `m2 * m1` (apply `m2` first, then `m1`, as in `cm`: CTM' = M × CTM).
    #[inline]
    pub fn concat(&self, m: Matrix) -> Matrix {
        let [a1, b1, c1, d1, e1, f1] = m.0;
        let [a2, b2, c2, d2, e2, f2] = self.0;
        Matrix([
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ])
    }

    pub fn invert(&self) -> Option<Matrix> {
        let [a, b, c, d, e, f] = self.0;
        let det = a * d - b * c;
        if det.abs() < 1e-30 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        Some(Matrix([
            d * inv,
            -b * inv,
            -c * inv,
            a * inv,
            (c * f - d * e) * inv,
            (b * e - a * f) * inv,
        ]))
    }

    #[inline]
    pub fn avg_scale(&self) -> f64 {
        let [a, b, c, d, _, _] = self.0;
        let sx = (a * a + b * b).sqrt();
        let sy = (c * c + d * d).sqrt();
        0.5 * (sx + sy)
    }

    #[inline]
    pub fn det_abs(&self) -> f64 {
        let [a, b, c, d, _, _] = self.0;
        (a * d - b * c).abs()
    }
}

/// Backward-stable inverse of a 2D affine transform `M(q) = A·q + t` evaluated as `q = A⁻¹·(p - t)`.
/// Avoids catastrophic cancellation from precomputing `-A⁻¹·t` and avoids intermediate reciprocal
/// rounding on axis-aligned (`b = c = 0`) and quarter-turn (`a = d = 0`) frames.
#[derive(Debug, Clone, Copy)]
pub enum StableAffineInv {
    /// Diagonal linear part (`b == 0 && c == 0`): `((x - tx) / a, (y - ty) / d)`.
    Diag { a: f64, d: f64, tx: f64, ty: f64 },
    /// Anti-diagonal linear part (`a == 0 && d == 0`, 90°/270° rotation): `((y - ty) / b, (x - tx) / c)`.
    AntiDiag { b: f64, c: f64, tx: f64, ty: f64 },
    /// General 2×2 inverse applied directly to `(x - tx, y - ty)`.
    General {
        ia: f64,
        ib: f64,
        ic: f64,
        id: f64,
        tx: f64,
        ty: f64,
    },
}

impl StableAffineInv {
    pub fn of(m: Matrix) -> Option<Self> {
        let [a, b, c, d, tx, ty] = m.0;
        if b == 0.0 && c == 0.0 {
            if a.abs() < 1e-30 || d.abs() < 1e-30 || !a.is_finite() || !d.is_finite() {
                return None;
            }
            return Some(Self::Diag { a, d, tx, ty });
        }
        if a == 0.0 && d == 0.0 {
            if b.abs() < 1e-30 || c.abs() < 1e-30 || !b.is_finite() || !c.is_finite() {
                return None;
            }
            return Some(Self::AntiDiag { b, c, tx, ty });
        }
        let det = a * d - b * c;
        if det.abs() < 1e-30 || !det.is_finite() {
            return None;
        }
        Some(Self::General {
            ia: d / det,
            ib: -b / det,
            ic: -c / det,
            id: a / det,
            tx,
            ty,
        })
    }

    #[inline(always)]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        match *self {
            Self::Diag { a, d, tx, ty } => ((x - tx) / a, (y - ty) / d),
            Self::AntiDiag { b, c, tx, ty } => ((y - ty) / b, (x - tx) / c),
            Self::General {
                ia,
                ib,
                ic,
                id,
                tx,
                ty,
            } => {
                let dx = x - tx;
                let dy = y - ty;
                (ia * dx + ic * dy, ib * dx + id * dy)
            }
        }
    }
}

/// Exact inverse of the root page transform: device pixels back to default user space (points).
///
/// The page scale is the rational `px_side / pt_side` (longest side in pixels over longest side in
/// points). Dividing by its rounded `f64` value costs up to one extra ulp per coordinate; evaluating
/// `X * pt_side / px_side` instead yields the correctly rounded page coordinate whenever
/// `X * pt_side` is exact (every pixel centre of every page with integral point sizes), which is
/// what a per-pixel procedural shading needs to stay reproducible down to the last bit.
#[derive(Debug, Clone, Copy)]
pub struct PageDeviceInv {
    /// CropBox `[x0, y0, x1, y1]` exactly as used to build the root CTM.
    pub cb: [f64; 4],
    /// Normalized `/Rotate` (0, 90, 180 or 270).
    pub rotate: i32,
    pub pt_side: f64,
    pub px_side: f64,
    /// Root page CTM (user space → device pixels) that this mapping inverts.
    pub ctm: Matrix,
    /// Integer device offset of the current surface inside the page raster (cropped groups).
    pub off_x: f64,
    pub off_y: f64,
}

impl PageDeviceInv {
    pub fn new(cb: [f64; 4], rotate: i32, pt_side: f64, px_side: f64, ctm: Matrix) -> Self {
        Self {
            cb,
            rotate,
            pt_side,
            px_side,
            ctm,
            off_x: 0.0,
            off_y: 0.0,
        }
    }

    /// This mapping rebased onto `ctm`, if `ctm` is the root page CTM up to an exact whole-pixel
    /// translation (i.e. current user space *is* default page space, possibly seen from a cropped
    /// group surface). `None` for any other transform.
    pub fn rebased_on(&self, ctm: Matrix) -> Option<Self> {
        let r = self.ctm.0;
        let c = ctm.0;
        if !(r[0] == c[0] && r[1] == c[1] && r[2] == c[2] && r[3] == c[3]) {
            return None;
        }
        let ox = r[4] - c[4];
        let oy = r[5] - c[5];
        if !(ox.is_finite() && oy.is_finite()) || ox != ox.round() || oy != oy.round() {
            return None;
        }
        // The offset must be exactly recoverable (no rounding crept into the translation).
        if c[4] + ox != r[4] || c[5] + oy != r[5] || ox.abs() > 1e9 || oy.abs() > 1e9 {
            return None;
        }
        let mut out = *self;
        out.off_x = ox;
        out.off_y = oy;
        Some(out)
    }

    /// Device `(x, y)` (pixels of the current surface) → default user space, one division per axis.
    #[inline(always)]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let u = (x + self.off_x) * self.pt_side / self.px_side;
        let v = (y + self.off_y) * self.pt_side / self.px_side;
        match self.rotate {
            90 => (self.cb[0] + v, self.cb[1] + u),
            180 => (self.cb[2] - u, self.cb[1] + v),
            270 => (self.cb[2] - v, self.cb[3] - u),
            _ => (self.cb[0] + u, self.cb[3] - v),
        }
    }
}

/// Inverse of the linear part of an affine map obtained by Gaussian elimination with partial
/// pivoting (the textbook `A·X = I` solve), applied as `q = A⁻¹·(p − t)`.
#[derive(Debug, Clone, Copy)]
pub struct PivotedAffineInv {
    i00: f64,
    i01: f64,
    i10: f64,
    i11: f64,
    tx: f64,
    ty: f64,
}

impl PivotedAffineInv {
    pub fn of(m: Matrix) -> Option<Self> {
        let [a, b, c, d, tx, ty] = m.0;
        if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
            return None;
        }
        // Rows of `A`: `[a, c]` and `[b, d]`. Partial pivoting on the first column.
        let swap = b.abs() > a.abs();
        let (p11, p12, p21, p22) = if swap { (b, d, a, c) } else { (a, c, b, d) };
        if p11.abs() < 1e-30 {
            return None;
        }
        let l = p21 * (1.0 / p11);
        let u22 = p22 - l * p12;
        if u22.abs() < 1e-30 || !u22.is_finite() {
            return None;
        }
        // Solve `L·U·x = P·e_k` for both unit vectors.
        let solve = |b1: f64, b2: f64| -> (f64, f64) {
            let y2 = b2 - l * b1;
            let x2 = y2 / u22;
            let x1 = (b1 - p12 * x2) / p11;
            (x1, x2)
        };
        let (c0, c1) = if swap {
            (solve(0.0, 1.0), solve(1.0, 0.0))
        } else {
            (solve(1.0, 0.0), solve(0.0, 1.0))
        };
        let out = Self {
            i00: c0.0,
            i10: c0.1,
            i01: c1.0,
            i11: c1.1,
            tx,
            ty,
        };
        if out.i00.is_finite() && out.i01.is_finite() && out.i10.is_finite() && out.i11.is_finite() {
            Some(out)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let dx = x - self.tx;
        let dy = y - self.ty;
        (self.i00 * dx + self.i01 * dy, self.i10 * dx + self.i11 * dy)
    }
}

#[derive(Debug, Clone, Copy)]
enum FirstInv {
    Page(PageDeviceInv),
    Affine(StableAffineInv),
}

/// Two-stage backward-stable inverse mapping device pixel coordinates `(px, py)` through
/// user/page space (`ctm⁻¹`) into shading domain space (`sh_mat⁻¹`) without fusing translations.
#[derive(Debug, Clone, Copy)]
pub struct TwoStepInv {
    first: FirstInv,
    second: Option<PivotedAffineInv>,
}

impl TwoStepInv {
    pub fn from_pair(ctm: Matrix, sh_mat: Matrix, total_mat: Matrix) -> Option<Self> {
        Self::from_pair_on_page(None, ctm, sh_mat, total_mat)
    }

    /// As `from_pair`, but when `page` says that `ctm` is the root page transform the first stage
    /// uses the exact rational page mapping instead of a floating-point inverse of `ctm`.
    pub fn from_pair_on_page(
        page: Option<&PageDeviceInv>,
        ctm: Matrix,
        sh_mat: Matrix,
        total_mat: Matrix,
    ) -> Option<Self> {
        let second = PivotedAffineInv::of(sh_mat);
        if let (Some(pg), Some(s_inv)) = (page.and_then(|p| p.rebased_on(ctm)), second) {
            return Some(Self {
                first: FirstInv::Page(pg),
                second: Some(s_inv),
            });
        }
        if let (Some(c_inv), Some(s_inv)) = (StableAffineInv::of(ctm), second) {
            Some(Self {
                first: FirstInv::Affine(c_inv),
                second: Some(s_inv),
            })
        } else {
            StableAffineInv::of(total_mat).map(|t_inv| Self {
                first: FirstInv::Affine(t_inv),
                second: None,
            })
        }
    }

    #[inline(always)]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let (ux, uy) = match self.first {
            FirstInv::Page(p) => p.apply(x, y),
            FirstInv::Affine(a) => a.apply(x, y),
        };
        match self.second {
            Some(s) => s.apply(ux, uy),
            None => (ux, uy),
        }
    }
}

/// Active pixel clipping mask with tight bounding box, zero-alloc analytical rectangle
/// fast-path (`rect.is_some() && alpha.is_empty()`), tight-origin cropped bitmap storage
/// (`origin_x, origin_y, mask_w, mask_h`), and per-row active spans for O(perimeter) ring-only
/// clip updates (`cebolla`).
#[derive(Clone)]
pub struct ClipMask {
    pub width: usize,
    pub height: usize,
    /// Storage window origin and dimensions for `alpha` (`mask_w * mask_h`) and `row_x0`/`row_x1` (`mask_h`).
    pub origin_x: usize,
    pub origin_y: usize,
    pub mask_w: usize,
    pub mask_h: usize,
    /// Bounding box `[x0, y0, x1, y1)` in page coordinates where `alpha > 0`.
    pub bbox: [usize; 4],
    /// Exact analytical axis-aligned rectangle clip `[min_x, min_y, max_x, max_y]` in device px.
    /// When `alpha.is_empty()`, this clip is purely this rectangle (0 heap bytes!).
    pub rect: Option<[f64; 4]>,
    /// Per-row tight active column range `[row_x0[y - origin_y]..row_x1[y - origin_y])` in page X coords.
    /// Empty while `alpha.is_empty()`.
    pub row_x0: Vec<usize>,
    pub row_x1: Vec<usize>,
    /// Cropped coverage buffer indexed by `(y - origin_y) * mask_w + (x - origin_x)`.
    pub alpha: Vec<f32>,
    /// Pixel rectangle `[x0, y0, x1, y1)` whose coverage is exactly 1, when the clip is a
    /// rectangle with rounded corners. Painters may skip the mask inside it.
    pub solid: Option<[usize; 4]>,
    /// One coverage-1 span `[x0, x1)` per mask row, in page coordinates. Empty when unused.
    /// A row with no solid interior stores `(0, 0)`. Used for rectilinear clips such as an L,
    /// where a single rectangle cannot cover the interior.
    pub solid_rows: Vec<(u32, u32)>,
    /// Lazy 8x8 (`u64`) subpixel border bitmasks indexed by `(y - origin_y) * mask_w + (x - origin_x)`
    /// for multi-clip chains (`cebolla` & crossing `W n ... W n`), eliminating `min(old, new)` border error.
    pub sub_bits: Vec<u64>,
    /// Geometry of the first non-rectangular clip (`<= 2048` edges) while `sub_bits` is unallocated,
    /// allowing zero-overhead analytical coverage for single clips and exact 8x8 upgrade on a 2nd clip.
    pub first_clip_geom: Option<(Vec<crate::render::path::Subpath>, crate::render::raster::FillRule)>,
}

impl Drop for ClipMask {
    fn drop(&mut self) {
        // A medium/large bitmap is worth keeping for the next clip (see `raster::take_coverage_buffer`).
        if self.alpha.capacity() >= crate::render::raster::COVERAGE_POOL_MIN {
            crate::render::raster::recycle_coverage_buffer(std::mem::take(&mut self.alpha));
        }
    }
}

impl ClipMask {
    pub fn full(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            origin_x: 0,
            origin_y: 0,
            mask_w: 0,
            mask_h: 0,
            bbox: [0, 0, width, height],
            rect: Some([0.0, 0.0, width as f64, height as f64]),
            row_x0: Vec::new(),
            row_x1: Vec::new(),
            alpha: Vec::new(),
            solid: None,
            solid_rows: Vec::new(),
            sub_bits: Vec::new(),
            first_clip_geom: None,
        }
    }

    pub fn from_rect(width: usize, height: usize, r: [f64; 4]) -> Self {
        let rx0 = r[0].clamp(0.0, width as f64);
        let ry0 = r[1].clamp(0.0, height as f64);
        let rx1 = r[2].clamp(0.0, width as f64);
        let ry1 = r[3].clamp(0.0, height as f64);
        if rx1 <= rx0 + 1e-6 || ry1 <= ry0 + 1e-6 {
            return Self {
                width,
                height,
                origin_x: 0,
                origin_y: 0,
                mask_w: 0,
                mask_h: 0,
                bbox: [0, 0, 0, 0],
                rect: Some([0.0, 0.0, 0.0, 0.0]),
                row_x0: Vec::new(),
                row_x1: Vec::new(),
                alpha: Vec::new(),
                solid: None,
                solid_rows: Vec::new(),
                sub_bits: Vec::new(),
                first_clip_geom: None,
            };
        }
        let bx0 = (rx0.floor() as usize).min(width);
        let by0 = (ry0.floor() as usize).min(height);
        let bx1 = (rx1.ceil() as usize).min(width);
        let by1 = (ry1.ceil() as usize).min(height);
        Self {
            width,
            height,
            origin_x: 0,
            origin_y: 0,
            mask_w: 0,
            mask_h: 0,
            bbox: [bx0, by0, bx1, by1],
            rect: Some([rx0, ry0, rx1, ry1]),
            row_x0: Vec::new(),
            row_x1: Vec::new(),
            alpha: Vec::new(),
            solid: None,
            solid_rows: Vec::new(),
            sub_bits: Vec::new(),
            first_clip_geom: None,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.bbox[0] >= self.bbox[2] || self.bbox[1] >= self.bbox[3]
    }

    #[inline(always)]
    pub fn is_rect(&self) -> bool {
        self.alpha.is_empty()
    }

    /// Intersect in-place with an axis-aligned rectangle `[min_x, min_y, max_x, max_y]`.
    /// Returns `true` if handled in O(1) zero-alloc rect mode; returns `false` if `alpha` is
    /// already materialized as a bitmap.
    pub fn intersect_rect(&mut self, r: [f64; 4]) -> bool {
        if self.is_empty() {
            return true;
        }
        if !self.alpha.is_empty() {
            return false;
        }
        let cur = self
            .rect
            .unwrap_or([0.0, 0.0, self.width as f64, self.height as f64]);
        let nx0 = cur[0].max(r[0]).clamp(0.0, self.width as f64);
        let ny0 = cur[1].max(r[1]).clamp(0.0, self.height as f64);
        let nx1 = cur[2].min(r[2]).clamp(0.0, self.width as f64);
        let ny1 = cur[3].min(r[3]).clamp(0.0, self.height as f64);
        if nx1 <= nx0 + 1e-6 || ny1 <= ny0 + 1e-6 {
            self.rect = Some([0.0, 0.0, 0.0, 0.0]);
            self.bbox = [0, 0, 0, 0];
        } else {
            self.rect = Some([nx0, ny0, nx1, ny1]);
            self.bbox = [
                (nx0.floor() as usize).min(self.width),
                (ny0.floor() as usize).min(self.height),
                (nx1.ceil() as usize).min(self.width),
                (ny1.ceil() as usize).min(self.height),
            ];
        }
        true
    }

    /// Convert a zero-alloc rectangular clip into a tight-origin cropped pixel bitmap limited to
    /// `window` (intersected with `self.bbox`). Allocates ONLY `(wx1 - wx0) * (wy1 - wy0)` floats!
    pub fn materialize_in(&mut self, window: [usize; 4]) {
        if !self.alpha.is_empty() || self.is_empty() {
            return;
        }
        self.solid = None;
        self.solid_rows.clear();
        self.sub_bits.clear();
        self.first_clip_geom = None;
        let w = self.width;
        let h = self.height;
        let bx0 = self.bbox[0].max(window[0]).min(w);
        let by0 = self.bbox[1].max(window[1]).min(h);
        let bx1 = self.bbox[2].min(window[2]).min(w);
        let by1 = self.bbox[3].min(window[3]).min(h);
        if bx0 >= bx1 || by0 >= by1 {
            self.rect = Some([0.0, 0.0, 0.0, 0.0]);
            self.bbox = [0, 0, 0, 0];
            self.origin_x = 0;
            self.origin_y = 0;
            self.mask_w = 0;
            self.mask_h = 0;
            return;
        }
        let [rx0, ry0, rx1, ry1] = self
            .rect
            .take()
            .unwrap_or([0.0, 0.0, w as f64, h as f64]);
        let mw = bx1 - bx0;
        let mh = by1 - by0;
        self.origin_x = bx0;
        self.origin_y = by0;
        self.mask_w = mw;
        self.mask_h = mh;
        let fully_inside = rx0 <= bx0 as f64 + 1e-6
            && ry0 <= by0 as f64 + 1e-6
            && rx1 >= bx1 as f64 - 1e-6
            && ry1 >= by1 as f64 - 1e-6;
        if fully_inside {
            self.alpha = vec![1.0f32; mw * mh];
            self.row_x0 = vec![bx0; mh];
            self.row_x1 = vec![bx1; mh];
            self.bbox = [bx0, by0, bx1, by1];
            return;
        }
        self.alpha = vec![0.0f32; mw * mh];
        self.row_x0 = vec![w; mh];
        self.row_x1 = vec![0; mh];
        let mut nx0 = w;
        let mut ny0 = h;
        let mut nx1 = 0usize;
        let mut ny1 = 0usize;
        // Precompute interior columns where `cx == 1.0` so each row fills via fast `memset`/`fill`!
        let fx0 = (rx0.floor().max(bx0 as f64) as usize).min(bx1);
        let fx1 = (rx1.ceil().min(bx1 as f64) as usize).max(fx0);
        let full_x0 = (rx0.ceil().max(fx0 as f64) as usize).min(fx1);
        let full_x1 = (rx1.floor().min(fx1 as f64) as usize).max(full_x0);
        for py in by0..by1 {
            let cy = (ry1.min((py + 1) as f64) - ry0.max(py as f64)).clamp(0.0, 1.0);
            if cy <= 1e-6 {
                continue;
            }
            let cy_f = cy as f32;
            let ly = py - by0;
            let row = ly * mw;
            let mut r_lo = w;
            let mut r_hi = 0usize;
            for px in fx0..full_x0 {
                let cx = (rx1.min((px + 1) as f64) - rx0.max(px as f64)).clamp(0.0, 1.0);
                let cov = (cx * cy) as f32;
                if cov > 1e-6 {
                    self.alpha[row + (px - bx0)] = cov;
                    if px < r_lo { r_lo = px; }
                    if px + 1 > r_hi { r_hi = px + 1; }
                }
            }
            if full_x0 < full_x1 {
                self.alpha[row + (full_x0 - bx0)..row + (full_x1 - bx0)].fill(cy_f);
                if full_x0 < r_lo { r_lo = full_x0; }
                if full_x1 > r_hi { r_hi = full_x1; }
            }
            for px in full_x1..fx1 {
                let cx = (rx1.min((px + 1) as f64) - rx0.max(px as f64)).clamp(0.0, 1.0);
                let cov = (cx * cy) as f32;
                if cov > 1e-6 {
                    self.alpha[row + (px - bx0)] = cov;
                    if px < r_lo { r_lo = px; }
                    if px + 1 > r_hi { r_hi = px + 1; }
                }
            }
            self.row_x0[ly] = r_lo;
            self.row_x1[ly] = r_hi;
            if r_lo < r_hi {
                nx0 = nx0.min(r_lo);
                nx1 = nx1.max(r_hi);
                ny0 = ny0.min(py);
                ny1 = ny1.max(py + 1);
            }
        }
        self.bbox = if nx0 < nx1 && ny0 < ny1 {
            [nx0, ny0, nx1, ny1]
        } else {
            [0, 0, 0, 0]
        };
    }

    #[inline(always)]
    pub fn alpha_at(&self, px: usize, py: usize) -> f32 {
        if self.alpha.is_empty() {
            if let Some([rx0, ry0, rx1, ry1]) = self.rect {
                let cx = (rx1.min((px + 1) as f64) - rx0.max(px as f64)).clamp(0.0, 1.0);
                let cy = (ry1.min((py + 1) as f64) - ry0.max(py as f64)).clamp(0.0, 1.0);
                return (cx * cy) as f32;
            }
            return 0.0;
        }
        if px < self.origin_x || py < self.origin_y {
            return 0.0;
        }
        let lx = px - self.origin_x;
        let ly = py - self.origin_y;
        if lx >= self.mask_w || ly >= self.mask_h {
            return 0.0;
        }
        self.alpha[ly * self.mask_w + lx]
    }

    /// Columns `[x0, x1)` of row `y` where a rectangular clip has `alpha_at` exactly 1.
    /// Bitmap clips return `None`: their coverage-1 interior is `solid_x_range`.
    pub fn rect_full_cover_x(&self, y: usize) -> Option<(usize, usize)> {
        if !self.alpha.is_empty() {
            return None;
        }
        let [rx0, ry0, rx1, ry1] = self.rect?;
        let py = y as f64;
        let cy = (ry1.min(py + 1.0) - ry0.max(py)).clamp(0.0, 1.0);
        if cy < 1.0 {
            return None;
        }
        let full = |x: usize| -> bool {
            let px = x as f64;
            let cx = (rx1.min(px + 1.0) - rx0.max(px)).clamp(0.0, 1.0);
            cx >= 1.0
        };
        let mut x0 = if rx0 <= 0.0 {
            0
        } else {
            (rx0.ceil() as usize).min(self.width)
        };
        if x0 > 0 && full(x0 - 1) {
            x0 -= 1;
        }
        while x0 < self.width && !full(x0) {
            x0 += 1;
        }
        let mut x1 = if rx1 <= 0.0 {
            0
        } else {
            (rx1.floor() as usize).min(self.width)
        };
        while x1 < self.width && full(x1) {
            x1 += 1;
        }
        while x1 > x0 && !full(x1 - 1) {
            x1 -= 1;
        }
        if x0 < x1 {
            Some((x0, x1))
        } else {
            None
        }
    }

    /// Coverage-1 column range `[x0, x1)` on row `y`, if this clip recorded one.
    #[inline(always)]
    pub fn solid_x_range(&self, y: usize) -> Option<(usize, usize)> {
        if let Some([sx0, sy0, sx1, sy1]) = self.solid {
            if y >= sy0 && y < sy1 && sx0 < sx1 {
                return Some((sx0, sx1));
            }
        }
        if self.solid_rows.is_empty() || y < self.origin_y {
            return None;
        }
        let ly = y - self.origin_y;
        if ly >= self.solid_rows.len() {
            return None;
        }
        let (a, b) = self.solid_rows[ly];
        if a < b {
            Some((a as usize, b as usize))
        } else {
            None
        }
    }

    /// True when pixel `(x, y)` lies inside a recorded coverage-1 interior.
    #[inline(always)]
    pub fn solid_contains(&self, x: usize, y: usize) -> bool {
        matches!(self.solid_x_range(y), Some((x0, x1)) if x >= x0 && x < x1)
    }

    /// True when every pixel of the half-open span `[x0, x1) × {y}` has clip coverage 1.
    #[inline(always)]
    pub fn solid_span(&self, x0: usize, x1: usize, y: usize) -> bool {
        matches!(self.solid_x_range(y), Some((sx0, sx1)) if x0 >= sx0 && x1 <= sx1)
    }

    #[inline(always)]
    pub fn alpha_at_idx(&self, idx: usize) -> f32 {
        if self.width == 0 {
            return 0.0;
        }
        if !self.alpha.is_empty()
            && self.origin_x == 0
            && self.origin_y == 0
            && self.mask_w == self.width
        {
            return self.alpha.get(idx).copied().unwrap_or(0.0);
        }
        let py = idx / self.width;
        let px = idx - py * self.width;
        self.alpha_at(px, py)
    }

    #[inline]
    pub fn translated_rect(&self, dx: f64, dy: f64, new_w: usize, new_h: usize) -> Option<Self> {
        if self.alpha.is_empty() {
            if let Some([rx0, ry0, rx1, ry1]) = self.rect {
                return Some(Self::from_rect(new_w, new_h, [rx0 + dx, ry0 + dy, rx1 + dx, ry1 + dy]));
            }
        }
        None
    }

    /// Crop and translate ANY `ClipMask` (rectangular OR materialized rounded-rect/arbitrary mask)
    /// into the local `[0..gw, 0..gh)` coordinate system of a cropped transparency group at `(ox, oy)`.
    /// Returns `None` when the cropped window is 100% covered (`alpha == 1.0` everywhere -> unclipped!).
    pub fn translated_crop(&self, ox: usize, oy: usize, gw: usize, gh: usize) -> Option<Self> {
        if gw == 0 || gh == 0 {
            return Some(Self {
                width: gw,
                height: gh,
                origin_x: 0,
                origin_y: 0,
                mask_w: 0,
                mask_h: 0,
                alpha: Vec::new(),
                rect: None,
                bbox: [0, 0, 0, 0],
                row_x0: Vec::new(),
                row_x1: Vec::new(),
                solid: None,
                solid_rows: Vec::new(),
                sub_bits: Vec::new(),
                first_clip_geom: None,
            });
        }
        if self.alpha.is_empty() {
            if let Some([rx0, ry0, rx1, ry1]) = self.rect {
                let nr = [
                    rx0 - ox as f64,
                    ry0 - oy as f64,
                    rx1 - ox as f64,
                    ry1 - oy as f64,
                ];
                if nr[0] <= 0.0 && nr[1] <= 0.0 && nr[2] >= gw as f64 && nr[3] >= gh as f64 {
                    return None;
                }
                return Some(Self::from_rect(gw, gh, nr));
            }
            return Some(Self::from_rect(gw, gh, [0.0, 0.0, 0.0, 0.0]));
        }
        // Fast check: if the entire [ox..ox+gw, oy..oy+gh) window is strictly inside `self`'s solid
        // interior (`alpha >= 0.9999`), return `None` (zero-alloc unclipped fast-path!).
        let ix0 = ox.max(self.origin_x);
        let iy0 = oy.max(self.origin_y);
        let ix1 = (ox + gw).min(self.origin_x + self.mask_w);
        let iy1 = (oy + gh).min(self.origin_y + self.mask_h);
        if ix0 >= ix1 || iy0 >= iy1 {
            return Some(Self::from_rect(gw, gh, [0.0, 0.0, 0.0, 0.0]));
        }
        let fully_in_bounds = ix0 == ox && iy0 == oy && ix1 == ox + gw && iy1 == oy + gh;
        if fully_in_bounds && (!self.solid_rows.is_empty() || self.solid.is_some()) {
            let mut all_solid = true;
            for py in oy..oy + gh {
                match self.solid_x_range(py) {
                    Some((sx0, sx1)) if sx0 <= ox && sx1 >= ox + gw => {}
                    _ => {
                        all_solid = false;
                        break;
                    }
                }
            }
            if all_solid {
                return None;
            }
        }
        if fully_in_bounds {
            let mut all_one = true;
            'check: for py in iy0..iy1 {
                let ly = py - self.origin_y;
                if self.row_x0[ly] > ix0 || self.row_x1[ly] < ix1 {
                    all_one = false;
                    break;
                }
                let row = &self.alpha[ly * self.mask_w + (ix0 - self.origin_x)
                    ..ly * self.mask_w + (ix1 - self.origin_x)];
                for &v in row {
                    if v < 0.9999 {
                        all_one = false;
                        break 'check;
                    }
                }
            }
            if all_one {
                return None;
            }
        }
        let cw = ix1 - ix0;
        let ch = iy1 - iy0;
        let new_ox = ix0 - ox;
        let new_oy = iy0 - oy;
        let mut alpha = vec![0.0f32; cw * ch];
        let mut row_x0 = vec![gw; ch];
        let mut row_x1 = vec![0usize; ch];
        let mut nx0 = gw;
        let mut ny0 = gh;
        let mut nx1 = 0usize;
        let mut ny1 = 0usize;
        for dy in 0..ch {
            let py = iy0 + dy;
            let src_ly = py - self.origin_y;
            let src_row = src_ly * self.mask_w + (ix0 - self.origin_x);
            let dst_row = dy * cw;
            alpha[dst_row..dst_row + cw].copy_from_slice(&self.alpha[src_row..src_row + cw]);
            let mut r_lo = gw;
            let mut r_hi = 0usize;
            for dx in 0..cw {
                if alpha[dst_row + dx] > 1e-6 {
                    let gx = new_ox + dx;
                    if gx < r_lo {
                        r_lo = gx;
                    }
                    if gx + 1 > r_hi {
                        r_hi = gx + 1;
                    }
                }
            }
            row_x0[dy] = r_lo;
            row_x1[dy] = r_hi;
            if r_lo < r_hi {
                let gy = new_oy + dy;
                nx0 = nx0.min(r_lo);
                nx1 = nx1.max(r_hi);
                ny0 = ny0.min(gy);
                ny1 = ny1.max(gy + 1);
            }
        }
        let bbox = if nx0 < nx1 && ny0 < ny1 {
            [nx0, ny0, nx1, ny1]
        } else {
            [0, 0, 0, 0]
        };
        // Keep the coverage-1 interior, moved into the crop's own pixel grid.
        let solid = self.solid.and_then(|[sx0, sy0, sx1, sy1]| {
            let x0 = sx0.saturating_sub(ox).min(gw);
            let y0 = sy0.saturating_sub(oy).min(gh);
            let x1 = sx1.saturating_sub(ox).min(gw);
            let y1 = sy1.saturating_sub(oy).min(gh);
            if sx1 <= ox || sy1 <= oy || sx0 >= ox + gw || sy0 >= oy + gh {
                return None;
            }
            (x1 >= x0 + 4 && y1 >= y0 + 4).then_some([x0, y0, x1, y1])
        });
        let mut solid_rows = Vec::new();
        if solid.is_none() && !self.solid_rows.is_empty() {
            solid_rows = vec![(0u32, 0u32); ch];
            let mut any = false;
            for dy in 0..ch {
                let py = iy0 + dy;
                if let Some((sx0, sx1)) = self.solid_x_range(py) {
                    let a = sx0.max(ix0).saturating_sub(ox);
                    let b = sx1.min(ix1).saturating_sub(ox);
                    if b >= a + 4 && a < gw && b <= gw {
                        solid_rows[dy] = (a as u32, b as u32);
                        any = true;
                    }
                }
            }
            if !any {
                solid_rows.clear();
            }
        }
        Some(Self {
            width: gw,
            height: gh,
            origin_x: new_ox,
            origin_y: new_oy,
            mask_w: cw,
            mask_h: ch,
            alpha,
            rect: None,
            bbox,
            row_x0,
            row_x1,
            solid,
            solid_rows,
            sub_bits: Vec::new(),
            first_clip_geom: None,
        })
    }
}

#[derive(Clone)]
pub struct TextState {
    pub font_name: Vec<u8>,
    pub font_size: f64,
    /// Resolved font object from the scope where `Tf` (or ExtGState `/Font`) was executed,
    /// enabling Form XObjects with empty `/Resources` to inherit the caller's font (ISO 32000 §8.10).
    pub resolved_font: Option<Arc<crate::font::PdfFont>>,
    pub char_space: f64,
    pub word_space: f64,
    pub h_scale: f64,
    pub leading: f64,
    pub render_mode: i32,
    pub rise: f64,
    pub text_matrix: Matrix,
    pub line_matrix: Matrix,
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            font_name: Vec::new(),
            font_size: 12.0,
            resolved_font: None,
            char_space: 0.0,
            word_space: 0.0,
            h_scale: 100.0,
            leading: 0.0,
            render_mode: 0,
            rise: 0.0,
            text_matrix: Matrix::IDENTITY,
            line_matrix: Matrix::IDENTITY,
        }
    }
}

#[derive(Clone)]
pub struct LazyClipChain {
    pub bbox: [usize; 4],
    pub polys: Vec<(Arc<Vec<crate::render::path::Subpath>>, crate::render::raster::FillRule)>,
}

#[derive(Clone)]
pub struct GraphicsState {
    pub ctm: Matrix,
    pub fill_cs: ColorSpace,
    pub stroke_cs: ColorSpace,
    pub fill_color: Vec<f64>,
    pub stroke_color: Vec<f64>,
    pub fill_pattern: Option<BoundPattern>,
    pub stroke_pattern: Option<BoundPattern>,
    pub fill_alpha: f32,
    pub stroke_alpha: f32,
    pub line_width: f64,
    pub line_cap: u8,  // 0=butt, 1=round, 2=square
    pub line_join: u8, // 0=miter, 1=round, 2=bevel
    pub miter_limit: f64,
    /// Copy-on-Write dash array: immune to `guion_q` (40k `q` with 100k dash elements = 0 copy!).
    pub dash_array: Arc<[f64]>,
    pub dash_phase: f64,
    pub blend_mode: BlendMode,
    pub soft_mask: Option<Arc<SoftMask>>,
    pub clip: Option<Arc<ClipMask>>,
    /// Deferred non-rectangular clip polygons materialized lazily over the tight union bbox of
    /// actual paints (or culled in O(V) via Liang-Barsky + Jordan winding when no edge crosses!).
    pub lazy_clips: Option<Arc<LazyClipChain>>,
    /// ISO 32000-1 §8.6.7 Overprint control state (`/OP`, `/op`, `/OPM`).
    pub overprint_stroke: bool,
    pub overprint_fill: bool,
    pub overprint_mode: i32,
    /// ISO 32000-1 §10.4 ExtGState transfer function (`/TR2` / `/TR`), pre-sampled to 256-entry RGB LUT.
    pub transfer: Option<Arc<[[f32; 256]; 3]>>,
    /// ISO 32000-1 §9.3.8 Text knockout flag (`/TK` in `/ExtGState`, default `true`).
    pub text_knockout: bool,
    pub text: TextState,
}

impl GraphicsState {
    pub fn new(initial_ctm: Matrix) -> Self {
        Self {
            ctm: initial_ctm,
            fill_cs: ColorSpace::DeviceGray,
            stroke_cs: ColorSpace::DeviceGray,
            fill_color: vec![0.0],
            stroke_color: vec![0.0],
            fill_pattern: None,
            stroke_pattern: None,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            line_width: 1.0,
            line_cap: 0,
            line_join: 0,
            miter_limit: 10.0,
            dash_array: Arc::from([] as [f64; 0]),
            dash_phase: 0.0,
            blend_mode: BlendMode::Normal,
            soft_mask: None,
            clip: None,
            lazy_clips: None,
            overprint_stroke: false,
            overprint_fill: false,
            overprint_mode: 0,
            transfer: None,
            text_knockout: true,
            text: TextState::default(),
        }
    }

    #[inline]
    pub fn apply_transfer(&self, rgb: [f32; 3]) -> [f32; 3] {
        let Some(ref tr) = self.transfer else {
            return rgb;
        };
        let eval = |lut: &[f32; 256], v: f32| -> f32 {
            let f = v.clamp(0.0, 1.0) * 255.0;
            let i0 = (f as usize).min(255);
            let i1 = (i0 + 1).min(255);
            let t = f - i0 as f32;
            lut[i0] + t * (lut[i1] - lut[i0])
        };
        [eval(&tr[0], rgb[0]), eval(&tr[1], rgb[1]), eval(&tr[2], rgb[2])]
    }

    #[inline]
    pub fn fill_rgb(&self) -> [f32; 3] {
        let rgb = self.fill_cs.to_rgb(&self.fill_color);
        if self.transfer.is_some() {
            self.apply_transfer(rgb)
        } else {
            rgb
        }
    }

    #[inline]
    pub fn stroke_rgb(&self) -> [f32; 3] {
        let rgb = self.stroke_cs.to_rgb(&self.stroke_color);
        if self.transfer.is_some() {
            self.apply_transfer(rgb)
        } else {
            rgb
        }
    }
}
