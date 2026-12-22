// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod blend;
pub mod content;
pub mod path;
pub mod pattern;
pub mod raster;
pub mod shading;
pub mod state;

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::Result;
use crate::font::PdfFont;
use crate::pdf::doc::{Document, PageInfo};

pub struct CachedFormSurface {
    pub width: usize,
    pub height: usize,
    pub bbox: [f64; 4],
    pub pixels: Vec<[f32; 4]>,
}

/// Compact sparse-row RGBA8 stamp for cross-page Form XObjects (`pergamino` border `cenefa`!).
/// Stores only non-transparent pixels as `(idx, [r, g, b, a])` or tight RGBA8 rows for < 0.3ms parallel blit!
pub struct CompactStamp {
    pub width: usize,
    pub height: usize,
    /// Non-transparent pixels `(pixel_idx, [r_u8, g_u8, b_u8, a_u8])` — skips 85%+ transparent interior!
    pub spans: Vec<(u32, [u8; 4])>,
}

/// Cached analytical subpixel-quantized glyph alpha mask (4×4 subpixel grid).
pub struct CachedGlyphMask {
    /// Offset from snapped integer origin `(ix, iy)` to mask top-left `(x0, y0)`.
    pub dx: i32,
    pub dy: i32,
    pub w: usize,
    pub h: usize,
    pub cov: Vec<f32>,
}

/// Persistent cross-page cache (lives across all rendered pages of a Document in a session).
/// Caches decoded fonts, subpixel glyph masks, and resolution-aware Form XObjects.
#[derive(Default)]
pub struct RenderCache {
    pub fonts: HashMap<u32, Arc<PdfFont>>,
    /// Keyed by `(form_obj_num, target_w, target_h)` for isolated transparency group Forms (`fractal`, `infinito`).
    pub isolated_forms: HashMap<(u32, usize, usize), Arc<CachedFormSurface>>,
    /// Keyed by `(form_obj_num, page_w, page_h, ctm_q)` for shared page-level Form stamps (`pergamino`).
    pub page_forms: HashMap<(u32, usize, usize, [i64; 6]), Arc<CompactStamp>>,
    /// Subpixel-quantized glyph alpha mask cache `(font_ptr, key, sx_q, sy_q, sub_x, sub_y)`.
    pub glyph_masks: HashMap<(usize, u32, i32, i32, u8, u8), Arc<CachedGlyphMask>>,
    /// Reusable page pixel buffer (eliminates OS `mmap` page faults across pages in `scroll`!).
    pub surface_buf: Vec<[f32; 4]>,
    /// Reusable Direct RGB8 page buffer (eliminates OS `mmap` page faults across pages in `scroll`!).
    pub rgb8_buf: Vec<u8>,
}

pub fn render_page(doc: &Document, page: &PageInfo, max_side: usize) -> Result<crate::Pixmap> {
    let mut cache = RenderCache::default();
    content::Interpreter::render_page(doc, page, max_side, &mut cache)
}

pub fn render_page_cached(
    doc: &Document,
    page: &PageInfo,
    max_side: usize,
    cache: &mut RenderCache,
) -> Result<crate::Pixmap> {
    content::Interpreter::render_page(doc, page, max_side, cache)
}
