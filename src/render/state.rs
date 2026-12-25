// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::color::ColorSpace;
use crate::render::blend::{BlendMode, SoftMask};

pub const MAX_GSTATE_DEPTH: usize = 512;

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

/// Active pixel clipping mask with tight bounding box and per-row active spans
/// for O(perimeter) ring-only clip updates (`cebolla`).
#[derive(Clone)]
pub struct ClipMask {
    pub width: usize,
    pub height: usize,
    /// Bounding box `[x0, y0, x1, y1)` where `alpha > 0`.
    pub bbox: [usize; 4],
    /// Per-row tight active column range `[row_x0[y]..row_x1[y])` where `alpha > 0`.
    pub row_x0: Vec<usize>,
    pub row_x1: Vec<usize>,
    pub alpha: Vec<f32>,
}

impl ClipMask {
    pub fn full(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            bbox: [0, 0, width, height],
            row_x0: vec![0; height],
            row_x1: vec![width; height],
            alpha: vec![1.0f32; width * height],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bbox[0] >= self.bbox[2] || self.bbox[1] >= self.bbox[3]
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
pub struct GraphicsState {
    pub ctm: Matrix,
    pub fill_cs: ColorSpace,
    pub stroke_cs: ColorSpace,
    pub fill_color: Vec<f64>,
    pub stroke_color: Vec<f64>,
    pub fill_pattern: Option<Vec<u8>>,
    pub stroke_pattern: Option<Vec<u8>>,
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
            text: TextState::default(),
        }
    }

    #[inline]
    pub fn fill_rgb(&self) -> [f32; 3] {
        self.fill_cs.to_rgb(&self.fill_color)
    }

    #[inline]
    pub fn stroke_rgb(&self) -> [f32; 3] {
        self.stroke_cs.to_rgb(&self.stroke_color)
    }
}
