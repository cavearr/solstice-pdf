// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod blend;
pub mod content;
pub mod path;
pub mod pattern;
pub mod raster;
pub mod resample;
pub mod shading;
pub mod state;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Ultra-fast zero-dependency multiplicative FxHasher for hot glyph/mask cache lookups
/// (4× faster than SipHash-1-3 on integer tuple keys in `@4000` dense text pages!).
#[derive(Default)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let v = u64::from_ne_bytes([
                bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
                bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
            ]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ (bytes[i] as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
            i += 1;
        }
        self.0 = h;
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.0 = (self.0.rotate_left(5) ^ (v as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.0 = (self.0.rotate_left(5) ^ (v as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.0 = (self.0.rotate_left(5) ^ (v as u32 as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

pub type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type FxHashSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;

use crate::error::Result;
use crate::font::PdfFont;
use crate::pdf::doc::{Document, PageInfo};

pub struct CachedFormSurface {
    pub width: usize,
    pub height: usize,
    pub bbox: [f64; 4],
    /// Unaveraged straight-alpha `[r, g, b, a]` point samples quantized to `0..=65535`
    /// (`8 bytes/texel`, preserving full unpremultiplied color precision for non-linear
    /// ISO 32000 §11.3 blend modes `Difference` / `Luminosity` across deep Form DAGs).
    pub pixels: Vec<[u16; 4]>,
}

impl CachedFormSurface {
    /// Convert a straight-alpha `[r, g, b, a]` float surface into an unaveraged 16-bit point buffer.
    pub fn from_straight(width: usize, height: usize, bbox: [f64; 4], src: &[[f32; 4]]) -> Self {
        Self::quantize_straight(width, height, bbox, src, false)
    }

    /// Convert a single-object plain Form layer into an unaveraged 16-bit point buffer.
    /// When the painted shape reaches interior coverage (`>= 0.75`), thresholds edge coverage
    /// at `0.5` so texel centers `(x + 0.5, y + 0.5)` carry exact binary `{0, 1}` point-in-shape
    /// alpha instead of pre-averaged edge coverage before non-linear blend modes.
    pub fn from_straight_binary_shape(
        width: usize,
        height: usize,
        bbox: [f64; 4],
        src: &[[f32; 4]],
    ) -> Self {
        let binary = src.iter().any(|p| p[3] >= 0.75);
        Self::quantize_straight(width, height, bbox, src, binary)
    }

    /// Parallel straight-alpha `[f32; 4] -> [u16; 4]` converter for one strip of a strip-tiled Form.
    pub fn quantize_strip_into(src: &[[f32; 4]], dst: &mut [[u16; 4]]) {
        let n = dst.len().min(src.len());
        let conv = |off: usize, out: &mut [[u16; 4]]| {
            let inp = &src[off..off + out.len()];
            for (d, p) in out.iter_mut().zip(inp.iter()) {
                let a = p[3].clamp(0.0, 1.0);
                if a <= 0.0 {
                    *d = [0, 0, 0, 0];
                } else {
                    *d = [
                        (p[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                        (p[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                        (p[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                        (a * 65535.0 + 0.5) as u16,
                    ];
                }
            }
        };
        if n >= 262_144 && crate::pool::available_threads() >= 2 {
            let nt = crate::pool::available_threads();
            let chunk = ((n + nt - 1) / nt).max(16_384);
            crate::pool::parallel_chunks_mut(&mut dst[..n], chunk, |tid, out| {
                conv(tid * chunk, out);
            });
        } else {
            conv(0, &mut dst[..n]);
        }
    }

    fn quantize_straight(
        width: usize,
        height: usize,
        bbox: [f64; 4],
        src: &[[f32; 4]],
        binary_alpha: bool,
    ) -> Self {
        let n = src.len();
        let mut pixels: Vec<[u16; 4]> = Vec::with_capacity(n);
        unsafe {
            pixels.set_len(n);
        }
        let conv_slice = |off: usize, out: &mut [[u16; 4]]| {
            let inp = &src[off..off + out.len()];
            if binary_alpha {
                for (d, p) in out.iter_mut().zip(inp.iter()) {
                    if p[3] >= 0.5 {
                        *d = [
                            (p[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (p[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (p[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            65535,
                        ];
                    } else {
                        *d = [0, 0, 0, 0];
                    }
                }
            } else {
                for (d, p) in out.iter_mut().zip(inp.iter()) {
                    let a = p[3].clamp(0.0, 1.0);
                    if a <= 0.0 {
                        *d = [0, 0, 0, 0];
                    } else {
                        *d = [
                            (p[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (p[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (p[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (a * 65535.0 + 0.5) as u16,
                        ];
                    }
                }
            }
        };
        if n >= 262_144 && crate::pool::available_threads() >= 2 {
            let nt = crate::pool::available_threads();
            let chunk = ((n + nt - 1) / nt).max(16_384);
            crate::pool::parallel_chunks_mut(&mut pixels, chunk, |tid, out| {
                conv_slice(tid * chunk, out);
            });
        } else {
            conv_slice(0, &mut pixels);
        }
        Self {
            width,
            height,
            bbox,
            pixels,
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

/// Cached decoded `/Image` XObject raster buffer (keyed by `(obj_num, scale_shift)`).
/// Avoids redundant JPEG/JPX/Flate/CCITT decompression on zoom (`@1000 -> @4000`) and shared page images!
#[derive(Clone)]
pub struct CachedDecodedImage {
    pub data: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
    pub bpc: Option<usize>,
    pub cs_name: Option<&'static [u8]>,
}

/// Cached rendered tiling pattern cell with pre-baked premultiplied u8 buffer and uniformity flag.
pub struct CachedPatternTile {
    pub px: Vec<[f32; 4]>,
    pub pm_u8: Vec<[u8; 4]>,
    pub uniform: Option<[f32; 4]>,
}

/// Persistent cross-page cache (lives across all rendered pages of a Document in a session).
/// Caches decoded fonts, subpixel glyph masks, ColorSpaces, and resolution-aware Form XObjects
/// under an explicit total heap byte budget (prevents unbounded multi-GB growth in server/scroll workloads).
#[derive(Default)]
pub struct RenderCache {
    pub fonts: HashMap<u32, Arc<PdfFont>>,
    /// Keyed by `(form_obj_num, target_w, target_h, inherited_state_hash)` for isolated transparency group Forms (`fractal`, `infinito`).
    pub isolated_forms: HashMap<(u32, usize, usize, u64), Arc<CachedFormSurface>>,
    /// Plain (non-group) Forms stamped inside cached group DAGs, one premultiplied layer per painting
    /// operator (`true` = stroke, composited with the stroking alpha); same key as `isolated_forms`.
    pub layered_forms: HashMap<(u32, usize, usize, u64), Arc<Vec<(CachedFormSurface, bool)>>>,
    /// Where a plain Form's content splits into single-object layers (`None`: not layerable).
    pub form_layer_plans: HashMap<u32, Option<Arc<(Vec<u8>, Vec<(usize, bool)>)>>>,
    /// Structural classification of Form XObjects (`obj_num -> is_recursive_dag`).
    /// Only true multi-level recursive Form DAGs (`Form -> Form -> Form`, e.g. `fractal`, `infinito`)
    /// use power-of-two oversampled mipmap pyramids; flat/1-level isolated Forms render directly at 1×!
    pub form_dag_kind: HashMap<u32, bool>,
    /// Memoized static checks for `form_resources_normal_blend_only` & `form_resources_opaque_normal_tree`
    /// (`O(1)` across 500-deep Form chains!).
    pub form_normal_blend_only: HashMap<u32, bool>,
    pub form_opaque_normal_tree: HashMap<u32, bool>,
    /// Tracks `obj_num`s of isolated Forms already invoked once inside recursive DAGs.
    pub seen_isolated_forms: std::collections::HashSet<u32>,
    /// Keyed by `(form_obj_num, page_w, page_h, ctm_q, inherited_state_hash)` for shared page-level Form stamps (`pergamino`).
    pub page_forms: HashMap<(u32, usize, usize, [i64; 6], u64), Arc<CompactStamp>>,
    /// Subpixel-quantized glyph alpha mask cache `(font_uid, key, sx_q, sy_q, sub_x, sub_y)` — immune to pointer ABA!
    pub glyph_masks: FxHashMap<(u64, u32, i32, i32, u8, u8), Arc<CachedGlyphMask>>,
    /// Cached SoftMasks `(g_obj_num, is_luma, ox, oy, cw, ch, ctm_q, bc_q, tr_hash)`.
    pub soft_masks: HashMap<(u32, bool, usize, usize, usize, usize, [i64; 6], [u16; 3], u64), Arc<blend::SoftMask>>,
    /// Cached parsed ColorSpaces keyed by indirect object number (avoids re-decoding 4 MB ICC streams in `icc_repetido`!).
    pub color_spaces: HashMap<u32, crate::color::ColorSpace>,
    /// Cached parsed inline ColorSpaces (Separation, DeviceN, Indexed, CalRGB, Lab) keyed by structural hash!
    pub inline_color_spaces: HashMap<u64, crate::color::ColorSpace>,
    /// Cached parsed inline Fonts keyed by structural hash (prevents re-parsing heavy inline fonts on alternating `Tf`).
    pub inline_fonts: HashMap<u64, Arc<PdfFont>>,
    /// Cached decoded Type 3 CharProc stream bodies keyed by indirect stream `obj_num`.
    pub type3_streams: HashMap<u32, Arc<[u8]>>,
    /// Cached uncolored (`d1`) Type 3 glyph alpha masks keyed by `(charproc_obj_num, a_q, b_q, c_q, d_q, sub_x, sub_y)`.
    /// Eliminates silent truncation on dense pages with >50k repeated Type 3 glyphs!
    pub type3_glyph_masks: HashMap<(u32, i64, i64, i64, i64, u8, u8), Arc<CachedGlyphMask>>,
    /// Cached rendered `TilingPattern` cells keyed by `(pat_obj_num, tw, th, paint_type, tint_q, def_cs_hash)`.
    pub pattern_tiles: HashMap<(u32, usize, usize, i64, [u16; 3], u64), Arc<CachedPatternTile>>,
    /// Cached decoded `/Image` XObjects keyed by `(obj_num, scale_shift)` (`scale_shift=0` = full res).
    pub decoded_images: HashMap<(u32, u8), CachedDecodedImage>,
    /// Whether an `/XObject` resource dictionary (by object number) leads to any image, directly
    /// or through its Form XObjects: pages without one skip the image predecoding pass.
    pub xobjects_with_images: HashMap<u32, bool>,
    /// Approximate heap bytes currently held in form/mask/glyph/tile caches (capped at 384 MB).
    pub total_bytes: usize,
    /// Reusable page pixel buffer (eliminates OS `mmap` page faults across pages in `scroll`!).
    pub surface_buf: Vec<[f32; 4]>,
    /// Reusable Direct RGB8 page buffer (eliminates OS `mmap` page faults across pages in `scroll`!).
    pub rgb8_buf: Vec<u8>,
}

impl RenderCache {
    pub const MAX_CACHE_BYTES: usize = 3584 * 1024 * 1024;

    /// Release multi-hundred-MB high-level DAG textures (`>= 30M` texels) once a root recursive
    /// Form finishes rendering so steady-state session RSS stays compact.
    pub fn release_huge_forms(&mut self) {
        let mut freed = 0usize;
        self.isolated_forms.retain(|_, surf| {
            let px = surf.width.saturating_mul(surf.height);
            if px >= 30_000_000 {
                freed = freed.saturating_add(px.saturating_mul(8));
                false
            } else {
                true
            }
        });
        self.layered_forms.retain(|_, layers| {
            let px: usize = layers
                .iter()
                .map(|(s, _)| s.width.saturating_mul(s.height))
                .sum();
            if px >= 30_000_000 {
                freed = freed.saturating_add(px.saturating_mul(8));
                false
            } else {
                true
            }
        });
        self.soft_masks.retain(|k, sm| {
            let px = k.4.saturating_mul(k.5);
            if px >= 30_000_000 {
                freed = freed.saturating_add(sm.alpha.len().saturating_mul(4));
                false
            } else {
                true
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        if freed > 0 || self.total_bytes > 1024 * 1024 * 1024 {
            blend::clear_f32x4_pool();
            raster::clear_coverage_pool();
        }
    }

    /// Charge `added` heap bytes to the render cache; if the total budget is exceeded,
    /// evict heavy surface/mask caches cleanly while preserving font/colorspace tables.
    pub fn charge_bytes(&mut self, added: usize) {
        if self.total_bytes.saturating_add(added) > Self::MAX_CACHE_BYTES {
            self.isolated_forms.clear();
            self.layered_forms.clear();
            self.page_forms.clear();
            self.soft_masks.clear();
            self.glyph_masks.clear();
            self.type3_streams.clear();
            self.pattern_tiles.clear();
            self.decoded_images.clear();
            blend::clear_f32x4_pool();
            raster::clear_coverage_pool();
            self.total_bytes = added;
        } else {
            self.total_bytes = self.total_bytes.saturating_add(added);
        }
    }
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
