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
    /// Premultiplied `[r*a, g*a, b*a, a]` 2×2 box-filtered mipmap pyramid (level 0 = `width × height`).
    pub mips: Vec<(usize, usize, Vec<[f32; 4]>)>,
}

impl CachedFormSurface {
    /// Build a premultiplied 2×2 mipmap pyramid from a straight-alpha `[r, g, b, a]` surface.
    pub fn from_straight(width: usize, height: usize, bbox: [f64; 4], pixels: Vec<[f32; 4]>) -> Self {
        let mut level0 = Vec::with_capacity(pixels.len());
        for p in pixels {
            let a = p[3].clamp(0.0, 1.0);
            level0.push([p[0] * a, p[1] * a, p[2] * a, a]);
        }
        let mut mips = vec![(width, height, level0)];
        while let Some(&(pw, ph, _)) = mips.last() {
            if pw < 2 || ph < 2 || (pw & 1) != 0 || (ph & 1) != 0 {
                break;
            }
            let nw = pw / 2;
            let nh = ph / 2;
            let Some((_, _, prev)) = mips.last() else {
                break;
            };
            let mut next = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                let r0 = (2 * y) * pw;
                let r1 = (2 * y + 1) * pw;
                for x in 0..nw {
                    let x0 = 2 * x;
                    let p00 = prev[r0 + x0];
                    let p10 = prev[r0 + x0 + 1];
                    let p01 = prev[r1 + x0];
                    let p11 = prev[r1 + x0 + 1];
                    next.push([
                        0.25 * (p00[0] + p10[0] + p01[0] + p11[0]),
                        0.25 * (p00[1] + p10[1] + p01[1] + p11[1]),
                        0.25 * (p00[2] + p10[2] + p01[2] + p11[2]),
                        0.25 * (p00[3] + p10[3] + p01[3] + p11[3]),
                    ]);
                }
            }
            mips.push((nw, nh, next));
        }
        Self {
            width,
            height,
            bbox,
            mips,
        }
    }
}

/// Compact sparse-row RGBA8 stamp for cross-page Form XObjects (`pergamino` border `cenefa`!).
/// Stores only non-transparent pixels as `(idx, [r, g, b, a])` or tight RGBA8 rows for < 0.3ms parallel blit!
pub struct CompactStamp {
    pub width: usize,
    pub height: usize,
    /// Non-transparent pixels `(pixel_idx, [r_u8, g_u8, b_u8, a_u8])` — skips 85%+ transparent interior!
    pub spans: Vec<(u32, [u8; 4])>,
}

/// Cached analytical subpixel-quantized glyph alpha mask (compact 8-bit coverage for 4× L1 density).
pub struct CachedGlyphMask {
    /// Offset from snapped integer origin `(ix, iy)` to mask top-left `(x0, y0)`.
    pub dx: i32,
    pub dy: i32,
    pub w: usize,
    pub h: usize,
    pub cov: Vec<u8>,
}

/// Persistent cross-page cache (lives across all rendered pages of a Document in a session).
/// Caches decoded fonts, subpixel glyph masks, and resolution-aware Form XObjects.
#[derive(Default)]
pub struct RenderCache {
    pub fonts: HashMap<u32, Arc<PdfFont>>,
    /// Keyed by `(form_obj_num, target_w, target_h, inherited_state_hash)` for isolated transparency group Forms (`fractal`, `infinito`).
    pub isolated_forms: HashMap<(u32, usize, usize, u64), Arc<CachedFormSurface>>,
    /// Tracks `obj_num`s of isolated Forms already invoked once, so one-shot Forms never pay
    /// 3.5× oversampling + mipmap pyramid construction while repeated DAG Forms (`fractal`, `infinito`) cache immediately!
    pub seen_isolated_forms: std::collections::HashSet<u32>,
    /// Keyed by `(form_obj_num, page_w, page_h, ctm_q, inherited_state_hash)` for shared page-level Form stamps (`pergamino`).
    pub page_forms: HashMap<(u32, usize, usize, [i64; 6], u64), Arc<CompactStamp>>,
    /// Subpixel-quantized glyph alpha mask cache `(font_ptr, key, sx_q, sy_q, sub_x, sub_y)`.
    pub glyph_masks: HashMap<(usize, u32, i32, i32, u8, u8), Arc<CachedGlyphMask>>,
    /// Cached SoftMasks `(g_obj_num, is_luma, surf_w, surf_h, ctm_q, bc_q, tr_hash)`.
    pub soft_masks: HashMap<(u32, bool, usize, usize, [i64; 6], [u16; 3], u64), Arc<blend::SoftMask>>,
    /// Cached parsed ColorSpaces keyed by indirect object number (avoids re-decoding 4 MB ICC streams in `icc_repetido`!).
    pub color_spaces: HashMap<u32, crate::color::ColorSpace>,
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
