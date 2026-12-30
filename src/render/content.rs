// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::color::ColorSpace;
use crate::error::Result;
use crate::font::PdfFont;
use crate::function::PdfFunction;
use crate::pdf::doc::{Document, PageInfo};
use crate::pdf::lexer::{is_delimiter, is_whitespace, is_ws_or_delim, parse_f64_pdf, parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj, PdfStream};
use crate::render::blend::{blend_f32_pixel, blend_rgb8_pixel, BlendMode, SoftMask, Surface};
use crate::render::path::{
    dash_subpaths, flatten_path, flatten_path_into, stroke_to_polygons, Path, PathOp, Subpath,
};
use crate::render::raster::{
    accumulate_stroke_ops_batch, coverage_axis_rect, dda_hairline_segment, fill_rect_fast,
    fill_subpaths_micro_direct, fill_surface_solid, flush_clip_pending_fill, intersect_clip_mask,
    rasterize_glyph_union, rasterize_subpaths,
    rasterize_subpaths_analytical, rasterize_subpaths_exact, reduce_and_blend_stroke_rgb8,
    reduce_stroke_buffers_to_mask, stroke_oriented_segment_fast,
    stroke_path_ops_parallel_analytical, stroke_subpaths_parallel_analytical, ClipScratch,
    DeferredClipFill, DeferredDashLayer, FillRule,
};
use crate::render::state::{ClipMask, GraphicsState, Matrix, MAX_GSTATE_DEPTH};
use crate::render::{CachedFormSurface, CachedGlyphMask, CompactStamp, FxHashMap, RenderCache};

const MAX_FORM_DEPTH: usize = 384;
const MAX_IMAGE_PIXELS: u64 = 64_000_000; // cap for materialized images (gigapixel uses streaming!)

/// Additive subpixel coverage accumulator for consecutive sub-1px axis-aligned image strips
/// (e.g. PostScript/scanner exports slicing an image into 2,000 `0.25 px`-tall strips: prevents
/// uncorrelated Porter-Duff `(1 - 0.25)^4` background bleed while preserving exact optical energy!).
#[derive(Default)]
pub struct SubstripImageLayer {
    pub active: bool,
    pub w: usize,
    pub h: usize,
    pub y0: usize,
    pub y1: usize,
    pub buf: Vec<[f32; 4]>,
}

impl SubstripImageLayer {
    #[inline]
    pub fn ensure(&mut self, w: usize, h: usize) {
        let n = w.saturating_mul(h);
        if self.w != w || self.h != h || self.buf.len() != n {
            self.w = w;
            self.h = h;
            self.buf.clear();
            self.buf.resize(n, [0.0; 4]);
            self.y0 = h;
            self.y1 = 0;
        }
    }

    pub fn flush(&mut self, surface: &mut Surface) {
        if !self.active {
            return;
        }
        self.active = false;
        if self.w != surface.width || self.h != surface.height || self.y0 >= self.y1 {
            self.y0 = self.h;
            self.y1 = 0;
            return;
        }
        surface.ensure_bg();
        let w = self.w;
        let ry0 = self.y0.min(self.h);
        let ry1 = self.y1.min(self.h);
        for py in ry0..ry1 {
            let row = py * w;
            for px in 0..w {
                let s = &mut self.buf[row + px];
                let cov = s[3];
                if cov > 1e-6 {
                    let inv = 1.0 / cov;
                    let rgb = [
                        (s[0] * inv).clamp(0.0, 1.0),
                        (s[1] * inv).clamp(0.0, 1.0),
                        (s[2] * inv).clamp(0.0, 1.0),
                    ];
                    surface.composite_pixel(row + px, rgb, cov.clamp(0.0, 1.0), 1.0, BlendMode::Normal, None);
                }
                *s = [0.0; 4];
            }
        }
        self.y0 = self.h;
        self.y1 = 0;
    }
}

#[derive(Debug, Clone)]
enum ContentToken<'a> {
    Obj(PdfObj),
    Op(&'a [u8]),
    InlineImage {
        dict: Vec<(Vec<u8>, PdfObj)>,
        data: Vec<u8>,
    },
}

/// Speculative execution guard for zero-prescan parallel content-stream execution!
/// Tracks whether any impure operator occurred (`aborted`) and which inherited graphics state
/// slots were read before being overwritten at top-level (`read_before_write` vs `written`).
#[derive(Clone, Copy, Default)]
pub struct SpecGuard {
    pub aborted: bool,
    /// Bitmask: 1=fill_color, 2=stroke_color, 4=font, 8=fill_cs, 16=stroke_cs, 32=leading
    pub read_before_write: u8,
    pub written: u8,
    pub bt_depth: i32,
}

pub struct Interpreter<'a> {
    pub doc: &'a Document,
    pub cache: &'a mut RenderCache,
    pub surface: Surface,
    pub base_ctm: Matrix,
    /// Exact device → default user space mapping of the page being rendered (`None` off-page).
    pub page_inv: Option<crate::render::state::PageDeviceInv>,
    pub state: GraphicsState,
    pub stack: Vec<GraphicsState>,
    pub path: Path,
    pub pending_clip: Option<FillRule>,
    pub text_clip_path: Path,
    pub form_depth: usize,
    /// Active Form XObject object numbers on the current call stack (prevents O(2^d) cycle blowup like `form_doble`).
    pub active_forms: Vec<u32>,
    /// Global per-page budget of non-cached Form XObject executions (prevents exponential acyclic DAG DoS).
    pub total_form_calls: usize,
    pub nested_form_calls: usize,
    /// Active PatternType 1 object numbers on the current call stack (prevents recursive pattern blowup like `patron_propio`).
    pub active_patterns: Vec<u32>,
    /// True screen pixels per pixel of `self.surface` (1.0 at page root; tracks true screen-space
    /// footprint across nested cached Form XObject DAGs so deep sub-pixel Forms stay bounded & Nyquist-exact).
    pub screen_scale: f64,
    /// Hairline width multiplier for `0 w` strokes inside oversampled cached Forms (`A3-ALTO-15`).
    pub hairline_scale: f64,
    /// Stack of visibility flags for BMC/BDC...EMC (false = hidden OCG/OCMD).
    pub oc_stack: Vec<bool>,
    pub hidden_depth: usize,
    pub bx_depth: usize,
    pub deferred_clip: DeferredClipFill,
    pub clip_scratch: ClipScratch,
    pub dash_layer: DeferredDashLayer,
    pub substrip_layer: SubstripImageLayer,
    /// True inside a Type 3 CharProc after `d1` (ISO 32000 §9.6.5: color operators must be ignored).
    pub in_type3_d1: bool,
    /// Cached active `(resources_ptr, font_name, Arc<PdfFont>)` so 1M+ `Tf`/`Tj` calls do zero dict lookups!
    pub active_font: Option<(usize, Vec<u8>, Arc<PdfFont>)>,
    /// Reusable flattening scratch buffer (eliminates 1M+ `Vec<Subpath>` heap allocs in `abismo`/`cebolla`!).
    pub flat_scratch: Vec<Subpath>,
    /// Set while a single-object transparency group is drawn as that object: the opacity, blend
    /// mode and soft mask in force outside it stay in force (see `draw_form_xobject`).
    gs_opacity_locked: bool,
    /// Reusable text byte buffer for zero-alloc `(str) Tj` / `[ (str) ] TJ` fast paths!
    pub str_scratch: Vec<u8>,
    /// Persistent pooled per-worker `(area, delta)` buffers for parallel giant-path strokes
    /// (eliminates repeated 80 MB kernel page-faults + `munmap`s across multi-LOD map layers!).
    pub stroke_pool: Vec<(Vec<f32>, Vec<f32>)>,
    /// Deferred display-list commands (`Fill`, `Stroke`, `GlyphBlit`, `DeferredGlyph`) for 10-core parallel
    /// cold glyph rasterization + geometry prep + 64-row L2-cache horizontal band compositing!
    fill_batch: Vec<BandCmd>,
    /// Deduplicated cold glyph rasterization jobs resolved in parallel in Stage 0 of `flush_fill_batch()`.
    pending_glyphs: Vec<PendingGlyphJob>,
    pending_glyph_idx: FxHashMap<(u64, u32, i32, i32, u8, u8), usize>,
    /// Accumulated glyph groups for an active translucent `BT ... ET` text knockout object (ISO 32000-1 §9.3.8 `/TK true`).
    text_ko_items: Vec<TextKoItem>,
    /// Active speculative purity/state-dependency tracker during parallel worker execution.
    pub spec: Option<SpecGuard>,
}

struct TextKoItem {
    is_stroke: bool,
    rgb: [f32; 3],
    pattern: Option<crate::render::state::BoundPattern>,
    alpha: f32,
    blend_mode: BlendMode,
    clip: Option<Arc<ClipMask>>,
    soft_mask: Option<Arc<SoftMask>>,
    clip_bbox: [usize; 4],
    groups: Vec<Vec<Subpath>>,
}

struct PendingGlyphJob {
    mkey: (u64, u32, i32, i32, u8, u8),
    font: Arc<PdfFont>,
    key_id: u32,
    is_type0: bool,
    sx: f64,
    sy: f64,
    off_x: f64,
    off_y: f64,
    flat_tol: f64,
    faux_bold: Option<(f64, u8, u8, f64)>,
}

enum BandCmd {
    Fill {
        path: Path,
        ctm: Matrix,
        rule: FillRule,
        rgb: [f32; 3],
        opacity: f32,
        clip: Option<Arc<ClipMask>>,
        lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
        clip_bbox: [usize; 4],
    },
    Stroke {
        path: Path,
        ctm: Matrix,
        lw_px: f64,
        cap: u8,
        join: u8,
        miter: f64,
        rgb: [f32; 3],
        opacity: f32,
        clip: Option<Arc<ClipMask>>,
        lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
        clip_bbox: [usize; 4],
    },
    GlyphBlit {
        mask: Arc<CachedGlyphMask>,
        gx0: i64,
        gy0: i64,
        dx_lo: usize,
        dx_hi: usize,
        dy_lo: usize,
        dy_hi: usize,
        rgb: [f32; 3],
        opacity: f32,
        clip: Option<Arc<ClipMask>>,
        lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
    },
    DeferredGlyph {
        job_idx: usize,
        ix: i32,
        iy: i32,
        bbox: [usize; 4],
        rgb: [f32; 3],
        opacity: f32,
        clip: Option<Arc<ClipMask>>,
        lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
    },
}

struct WaveExecState {
    layer_pool: Vec<(Vec<[f32; 4]>, usize, usize)>,
    disk_pool: Vec<(Vec<u64>, [usize; 4])>,
    tail_buf: Vec<u8>,
    carry_pure: Vec<Vec<u8>>,
    fonts_warmed: bool,
}

impl WaveExecState {
    fn new() -> Self {
        Self {
            layer_pool: Vec::new(),
            disk_pool: Vec::new(),
            tail_buf: Vec::new(),
            carry_pure: Vec::new(),
            fonts_warmed: false,
        }
    }
}

enum MultiPathOutcome<'b> {
    Stroked(usize, Option<&'b [u8]>),
    OpenPureToEnd,
    NotStroke(usize),
    NotApplicable,
}

impl<'a> Interpreter<'a> {
    pub fn render_page(
        doc: &'a Document,
        page: &PageInfo,
        max_side: usize,
        cache: &'a mut RenderCache,
    ) -> Result<crate::Pixmap> {
        // The decoded-image cache holds a bounded number of entries and stops taking more (and
        // images stop being decoded ahead) once it is full. A new page starts with room: when the
        // pages before have nearly filled it, their images go.
        if cache.decoded_images.len() > 48 {
            let freed: usize = cache.decoded_images.values().map(|img| img.data.len() + 64).sum();
            cache.decoded_images.clear();
            cache.total_bytes = cache.total_bytes.saturating_sub(freed);
        }
        let cb = page.crop_box;
        let wpt_raw = (cb[2] - cb[0]).abs().max(1e-3);
        let hpt_raw = (cb[3] - cb[1]).abs().max(1e-3);
        let (wpt, hpt) = if page.rotate == 90 || page.rotate == 270 {
            (hpt_raw, wpt_raw)
        } else {
            (wpt_raw, hpt_raw)
        };
        let (wpx, hpx) = crate::fit_pixels(wpt, hpt, max_side);
        // Uniform aspect-preserving scale (`max_side / max(wpt, hpt)`): prevents subpixel
        // anisotropic stretch on non-square pages when the minor dimension rounds to an integer.
        let scale = max_side as f64 / wpt.max(hpt);
        let scale_x = scale;
        let scale_y = scale;

        // Initial CTM maps PDF page user space (CropBox, Y-up) to device pixels (0..wpx, 0..hpx, Y-down)
        let base_ctm = match page.rotate {
            90 => Matrix([
                0.0,
                scale_y,
                scale_x,
                0.0,
                -cb[1] * scale_x,
                -cb[0] * scale_y,
            ]),
            180 => Matrix([
                -scale_x,
                0.0,
                0.0,
                scale_y,
                cb[2] * scale_x,
                -cb[1] * scale_y,
            ]),
            270 => Matrix([
                0.0,
                -scale_y,
                -scale_x,
                0.0,
                cb[3] * scale_x,
                cb[2] * scale_y,
            ]),
            _ => Matrix([
                scale_x,
                0.0,
                0.0,
                -scale_y,
                -cb[0] * scale_x,
                cb[3] * scale_y,
            ]),
        };

        let use_transparent_page = page_may_use_non_normal_blend(doc, &page.resources, &page.dict);
        let surface = if use_transparent_page {
            let reused_f32 = std::mem::take(&mut cache.surface_buf);
            Surface::new_transparent_f32_reused(wpx, hpx, reused_f32)
        } else {
            let reused_rgb8 = std::mem::take(&mut cache.rgb8_buf);
            Surface::new_opaque_white_rgb8_reused(wpx, hpx, reused_rgb8)
        };
        let mut interp = Self {
            doc,
            cache,
            surface,
            base_ctm,
            page_inv: Some(crate::render::state::PageDeviceInv::new(
                cb,
                page.rotate as i32,
                wpt.max(hpt),
                max_side as f64,
                base_ctm,
            )),
            state: GraphicsState::new(base_ctm),
            stack: Vec::with_capacity(32),
            path: Path::new(),
            pending_clip: None,
            text_clip_path: Path::new(),
            form_depth: 0,
            active_forms: Vec::new(),
            total_form_calls: 0,
            nested_form_calls: 0,
            active_patterns: Vec::new(),
            screen_scale: 1.0,
            hairline_scale: 1.0,
            oc_stack: Vec::new(),
            hidden_depth: 0,
            bx_depth: 0,
            deferred_clip: DeferredClipFill::new(),
            clip_scratch: ClipScratch::new(),
            dash_layer: DeferredDashLayer::new(),
            substrip_layer: SubstripImageLayer::default(),
            in_type3_d1: false,
            active_font: None,
            flat_scratch: Vec::with_capacity(8),
            gs_opacity_locked: false,
            str_scratch: Vec::with_capacity(128),
            stroke_pool: Vec::new(),
            fill_batch: Vec::new(),
            pending_glyphs: Vec::new(),
            pending_glyph_idx: FxHashMap::default(),
            text_ko_items: Vec::new(),
            spec: None,
        };
        let use_wave_pipeline = crate::pool::num_threads() >= 2 && wpx * hpx <= 4_000_000;
        let streams = if use_wave_pipeline {
            doc.page_content_streams(page)?
        } else {
            Vec::new()
        };
        let has_giant_flate = streams
            .iter()
            .any(|st| doc.giant_flate_payload(st).is_some());

        if has_giant_flate {
            #[cfg(feature = "trace")]
            let _trace_giant = crate::trace::Phase::new("page: giant streams (whole)");
            let mut wave_st = WaveExecState::new();
            let mut rem_budget = 1536 * 1024 * 1024usize;
            let n_streams = streams.len();
            for (si, st) in streams.iter().enumerate() {
                let is_last_stream = si + 1 == n_streams;
                if let Some(raw) = doc.giant_flate_payload(st) {
                    crate::filter::flate::inflate_zlib_wave_pooled(
                        &raw,
                        rem_budget,
                        |wave_cks, recycle, is_stream_end| {
                            if is_stream_end {
                                if let Some(last) = wave_cks.last_mut() {
                                    last.push(b'\n');
                                }
                            }
                            let is_final = is_last_stream && is_stream_end;
                            interp.execute_wave_chunks(
                                wave_cks,
                                recycle,
                                is_final,
                                &mut wave_st,
                                &page.resources,
                            )
                        },
                    )?;
                } else {
                    let mut cks = match doc.decode_stream_chunks(st, rem_budget) {
                        Ok(c) => c,
                        Err(e @ crate::error::PdfError::Limit(_)) => return Err(e),
                        Err(_) => continue,
                    };
                    let got: usize = cks.iter().map(|c| c.len()).sum();
                    rem_budget = rem_budget.saturating_sub(got);
                    if let Some(last) = cks.last_mut() {
                        last.push(b'\n');
                    }
                    let mut dummy_recycle = Vec::new();
                    interp.execute_wave_chunks(
                        &mut cks,
                        &mut dummy_recycle,
                        is_last_stream,
                        &mut wave_st,
                        &page.resources,
                    )?;
                }
            }
            // Flush any tiny tail or carried chunks if the last stream ended empty
            if !wave_st.tail_buf.is_empty() || !wave_st.carry_pure.is_empty() {
                let mut empty = Vec::new();
                let mut dummy_recycle = Vec::new();
                interp.execute_wave_chunks(
                    &mut empty,
                    &mut dummy_recycle,
                    true,
                    &mut wave_st,
                    &page.resources,
                )?;
            }
        } else if !streams.is_empty() {
            // Reuse already-resolved `/Contents` streams (avoids redundant page-dict & stream lookup in `scroll`!)
            // Coalesce tiny consecutive streams into `~2 MB` buffers so PDFs with 300k tiny `/Contents`
            // streams (`contenidos_miles`) neither allocate 300k Vecs nor launch 15k tiny parallel batches!
            const COALESCE_LIMIT: usize = 2 * 1024 * 1024;
            let mut rem_budget = 1536 * 1024 * 1024usize;
            let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(streams.len().min(64));
            for st in &streams {
                match doc.decode_stream_chunks(st, rem_budget) {
                    Ok(mut cks) => {
                        let got: usize = cks.iter().map(|c| c.len()).sum();
                        rem_budget = rem_budget.saturating_sub(got);
                        if let Some(last) = cks.last_mut() {
                            last.push(b'\n');
                        }
                        for ck in cks {
                            if let Some(prev) = chunks.last_mut() {
                                if prev.len() + ck.len() <= COALESCE_LIMIT {
                                    prev.extend_from_slice(&ck);
                                    continue;
                                }
                            }
                            chunks.push(ck);
                        }
                    }
                    Err(e @ crate::error::PdfError::Limit(_)) => return Err(e),
                    Err(_) => {}
                }
            }
            if chunks.len() == 1 {
                interp.prepare_page_fonts_and_images(&chunks[0], &page.resources);
                interp.execute_stream(&chunks[0], &page.resources)?;
            } else if chunks.len() >= 2 {
                interp.preparse_invoked_fonts(&chunks[0], &page.resources);
                interp.execute_stream_chunks(&mut chunks, &page.resources)?;
            }
        } else {
            let mut chunks = doc.read_page_content_chunks(page, 1536 * 1024 * 1024)?;
            if chunks.len() == 1 {
                interp.prepare_page_fonts_and_images(&chunks[0], &page.resources);
                interp.execute_stream(&chunks[0], &page.resources)?;
            } else if chunks.len() >= 2 {
                interp.preparse_invoked_fonts(&chunks[0], &page.resources);
                interp.execute_stream_chunks(&mut chunks, &page.resources)?;
            }
        }
        #[cfg(feature = "trace")]
        let trace_end = crate::trace::Phase::new("page: final flush + annotations");
        if !interp.text_ko_items.is_empty() {
            interp.flush_text_knockout(&page.resources);
        }
        interp.flush_pending_clip_fill();
        interp.render_annotations(page);
        #[cfg(feature = "trace")]
        drop(trace_end);
        #[cfg(feature = "trace")]
        let _trace_pm = crate::trace::Phase::new("page: surface -> pixmap");
        let pm = interp.surface.to_pixmap();
        if !interp.surface.pixels.is_empty() {
            interp.cache.surface_buf = interp.surface.pixels;
        }
        Ok(pm)
    }

    #[inline]
    pub fn flush_pending_clip_fill(&mut self) {
        self.flush_pending_clip_fill_keep_substrip();
        if self.substrip_layer.active {
            self.substrip_layer.flush(&mut self.surface);
        }
    }

    #[inline]
    pub fn flush_pending_clip_fill_keep_substrip(&mut self) {
        if !self.fill_batch.is_empty() {
            self.flush_fill_batch();
        }
        if self.dash_layer.active {
            self.ensure_clip_materialized();
            self.surface.ensure_bg();
            self.dash_layer
                .flush(&mut self.surface, self.state.clip.as_deref());
        }
        if self.deferred_clip.is_active() {
            self.ensure_clip_materialized();
            self.surface.ensure_bg();
            flush_clip_pending_fill(
                &mut self.deferred_clip,
                self.state.clip.as_deref(),
                &mut self.surface,
            );
        }
    }

    #[inline]
    pub(crate) fn ensure_clip_materialized(&mut self) {
        let Some(lc) = self.state.lazy_clips.take() else {
            return;
        };
        let base_bb = match &self.state.clip {
            Some(c) => c.bbox,
            None => [0, 0, self.surface.width, self.surface.height],
        };
        let win = [
            base_bb[0].max(lc.bbox[0]),
            base_bb[1].max(lc.bbox[1]),
            base_bb[2].min(lc.bbox[2]),
            base_bb[3].min(lc.bbox[3]),
        ];
        self.state.clip = materialize_lazy_clip_window(
            self.surface.width,
            self.surface.height,
            self.state.clip.as_deref(),
            &lc,
            win,
            &mut self.clip_scratch,
        );
    }

    /// Resolve the active clip (including any deferred `lazy_clips`) strictly over `win` without
    /// mutating `self.state.lazy_clips`: returns `Ok(None)` when `win` is 100% covered (unclipped!),
    /// `Err(())` when `win` is 100% clipped out (`cov == 0` everywhere), or `Ok(Some(mask))` cropped to `win`.
    fn resolve_clip_window(&mut self, win: [usize; 4]) -> std::result::Result<Option<Arc<ClipMask>>, ()> {
        let Some(ref lc) = self.state.lazy_clips else {
            if let Some(ref cl) = self.state.clip {
                if cl.is_empty()
                    || win[0] >= cl.bbox[2]
                    || win[2] <= cl.bbox[0]
                    || win[1] >= cl.bbox[3]
                    || win[3] <= cl.bbox[1]
                {
                    return Err(());
                }
            }
            return Ok(self.state.clip.clone());
        };
        let lc_clone = Arc::clone(lc);
        let res = materialize_lazy_clip_window(
            self.surface.width,
            self.surface.height,
            self.state.clip.as_deref(),
            &lc_clone,
            win,
            &mut self.clip_scratch,
        );
        match res {
            Some(ref m) if m.is_empty() => Err(()),
            other => Ok(other),
        }
    }

    /// 10-core parallel cold glyph rasterization + geometry prep + 64-row L2-cache horizontal band
    /// rasterization and exact painter's-order compositing for queued fills, strokes, and glyph masks.
    fn flush_fill_batch(&mut self) {
        if self.fill_batch.is_empty() && self.pending_glyphs.is_empty() {
            return;
        }
        let items = std::mem::take(&mut self.fill_batch);
        let pjobs = std::mem::take(&mut self.pending_glyphs);
        self.pending_glyph_idx.clear();
        #[cfg(feature = "trace")]
        let _trace_guard = crate::trace::FlushGuard::new(items.len(), pjobs.len());
        self.surface.ensure_bg();
        let w = self.surface.width;
        let h = self.surface.height;
        let flat_tol = if w.max(h) > 2000 { 0.32 } else { 0.20 };

        // Stage 0: Resolve all unique cold glyph masks in parallel across all CPU cores (lock-free chunks!)
        let resolved_masks: Vec<Arc<CachedGlyphMask>> = if pjobs.is_empty() {
            Vec::new()
        } else {
            let nj = pjobs.len();
            let mut out: Vec<Option<Arc<CachedGlyphMask>>> = vec![None; nj];
            let pjobs_ref = &pjobs;
            if nj >= 8 && crate::pool::available_threads() >= 2 {
                let nt = crate::pool::available_threads().min(nj);
                let chunk = ((nj + nt - 1) / nt).max(1);
                crate::pool::parallel_chunks_mut(&mut out, chunk, |bi, sl| {
                    let base = bi * chunk;
                    let mut local_subs = Vec::with_capacity(8);
                    for (j, slot) in sl.iter_mut().enumerate() {
                        let job = &pjobs_ref[base + j];
                        *slot = Some(rasterize_pending_glyph(job, &mut local_subs));
                    }
                });
            } else {
                let mut subs = std::mem::take(&mut self.flat_scratch);
                for (j, slot) in out.iter_mut().enumerate() {
                    *slot = Some(rasterize_pending_glyph(&pjobs_ref[j], &mut subs));
                }
                self.flat_scratch = subs;
            }
            let mut vec = Vec::with_capacity(nj);
            for (job, opt) in pjobs.into_iter().zip(out.into_iter()) {
                let mask = opt.unwrap_or_else(|| {
                    Arc::new(CachedGlyphMask { dx: 0, dy: 0, w: 0, h: 0, cov: Vec::new() })
                });
                if self.cache.glyph_masks.len() < 16384 {
                    self.cache.charge_bytes(mask.cov.len() + 64);
                    self.cache.glyph_masks.insert(job.mkey, Arc::clone(&mask));
                }
                vec.push(mask);
            }
            vec
        };

        // Fast single-item / f32-surface fallback (zero thread-pool dispatch overhead!)
        if items.len() == 1 || self.surface.rgb8.is_none() || crate::pool::available_threads() < 2 {
            let mut subs = std::mem::take(&mut self.flat_scratch);
            for item in items {
                match item {
                    BandCmd::Fill { path, ctm, rule, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                        if path.ops.len() <= 6 {
                            if let Some([rx0, ry0, rx1, ry1]) = extract_axis_aligned_rect(&path, ctm) {
                                let bx0 = (rx0.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
                                let by0 = (ry0.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
                                let bx1 = (rx1.ceil().max(0.0) as usize).max(bx0).min(clip_bbox[2]);
                                let by1 = (ry1.ceil().max(0.0) as usize).max(by0).min(clip_bbox[3]);
                                if bx0 < bx1 && by0 < by1 {
                                    let eff_clip = match lazy_clips {
                                        Some(ref lc) => materialize_lazy_clip_window(w, h, clip.as_deref(), lc, [bx0, by0, bx1, by1], &mut self.clip_scratch),
                                        None => clip,
                                    };
                                    if eff_clip.as_ref().map_or(false, |c| c.is_empty()) {
                                        continue;
                                    }
                                    fill_rect_fast(&mut self.surface, rx0, ry0, rx1, ry1, rgb, opacity, [bx0, by0, bx1, by1], eff_clip.as_deref());
                                }
                                continue;
                            }
                        }
                        flatten_path_into(&path, ctm, flat_tol, &mut subs);
                        let Some(pbox) = subpaths_clamped_bbox(&subs, clip_bbox) else { continue; };
                        let eff_clip = match lazy_clips {
                            Some(ref lc) => materialize_lazy_clip_window(w, h, clip.as_deref(), lc, pbox, &mut self.clip_scratch),
                            None => clip,
                        };
                        if eff_clip.as_ref().map_or(false, |c| c.is_empty()) {
                            continue;
                        }
                        if !fill_subpaths_micro_direct(&mut self.surface, &subs, pbox, rule, rgb, opacity, eff_clip.as_deref()) {
                            if let Some(mask) = rasterize_subpaths(&subs, w, h, pbox, rule) {
                                fill_surface_solid(&mut self.surface, &mask, rgb, opacity, BlendMode::Normal, eff_clip.as_deref(), None);
                            }
                        }
                    }
                    BandCmd::Stroke { path, ctm, lw_px, cap, join, miter, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                        flatten_path_into(&path, ctm, 0.15, &mut subs);
                        let polys = stroke_to_polygons(&subs, lw_px, cap, join, miter);
                        let Some(pbox) = subpaths_clamped_bbox(&polys, clip_bbox) else { continue; };
                        let eff_clip = match lazy_clips {
                            Some(ref lc) => materialize_lazy_clip_window(w, h, clip.as_deref(), lc, pbox, &mut self.clip_scratch),
                            None => clip,
                        };
                        if eff_clip.as_ref().map_or(false, |c| c.is_empty()) {
                            continue;
                        }
                        if let Some(mask) = rasterize_subpaths_analytical(&polys, w, h, pbox, FillRule::NonZero) {
                            fill_surface_solid(&mut self.surface, &mask, rgb, opacity, BlendMode::Normal, eff_clip.as_deref(), None);
                        }
                    }
                    BandCmd::GlyphBlit { mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, clip, lazy_clips } => {
                        let eff_clip = match lazy_clips {
                            Some(ref lc) => materialize_lazy_clip_window(w, h, clip.as_deref(), lc, [dx_lo, dy_lo, dx_hi, dy_hi], &mut self.clip_scratch),
                            None => clip,
                        };
                        if eff_clip.as_ref().map_or(false, |c| c.is_empty()) {
                            continue;
                        }
                        blit_glyph_mask_serial(&mut self.surface, &mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, eff_clip.as_deref());
                    }
                    BandCmd::DeferredGlyph { job_idx, ix, iy, bbox, rgb, opacity, clip, lazy_clips } => {
                        let mask = &resolved_masks[job_idx];
                        if mask.w > 0 && mask.h > 0 {
                            let gx0 = (ix as i64).saturating_add(mask.dx as i64);
                            let gy0 = (iy as i64).saturating_add(mask.dy as i64);
                            let dy_lo = gy0.max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                            let dy_hi = gy0.saturating_add(mask.h as i64).max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                            let dx_lo = gx0.max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                            let dx_hi = gx0.saturating_add(mask.w as i64).max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                            if dy_lo < dy_hi && dx_lo < dx_hi {
                                let eff_clip = match lazy_clips {
                                    Some(ref lc) => materialize_lazy_clip_window(w, h, clip.as_deref(), lc, [dx_lo, dy_lo, dx_hi, dy_hi], &mut self.clip_scratch),
                                    None => clip,
                                };
                                if eff_clip.as_ref().map_or(false, |c| c.is_empty()) {
                                    continue;
                                }
                                blit_glyph_mask_serial(&mut self.surface, mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, eff_clip.as_deref());
                            }
                        }
                    }
                }
            }
            self.flat_scratch = subs;
            return;
        }

        // Prepared geometry for 64-row L2-cache horizontal band execution
        enum PrepCmd {
            Poly {
                subs: Vec<Subpath>,
                rule: FillRule,
                analytical: bool,
                rgb: [f32; 3],
                opacity: f32,
                clip: Option<Arc<ClipMask>>,
                lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
                bbox: [usize; 4],
            },
            Rect {
                rx0: f64,
                ry0: f64,
                rx1: f64,
                ry1: f64,
                rgb: [f32; 3],
                opacity: f32,
                clip: Option<Arc<ClipMask>>,
                lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
                bbox: [usize; 4],
            },
            Glyph {
                mask: Arc<CachedGlyphMask>,
                gx0: i64,
                gy0: i64,
                dx_lo: usize,
                dx_hi: usize,
                dy_lo: usize,
                dy_hi: usize,
                rgb: [f32; 3],
                opacity: f32,
                clip: Option<Arc<ClipMask>>,
                lazy_clips: Option<Arc<crate::render::state::LazyClipChain>>,
            },
        }

        // Stage 1: Flatten / stroke geometry & compute tight clamped pixel bboxes (lock-free, zero Mutexes!)
        let n = items.len();
        let geom_count = items
            .iter()
            .filter(|c| matches!(c, BandCmd::Fill { .. } | BandCmd::Stroke { .. }))
            .count();

        let mut cmds: Vec<PrepCmd> = Vec::with_capacity(n);
        let mut min_y = h;
        let mut max_y = 0usize;

        if geom_count < 4 {
            // Fast zero-Mutex, zero-Arc::clone move path for glyph-dominated batches (`@4000` text!)
            let mut subs_scratch = std::mem::take(&mut self.flat_scratch);
            for cmd in items {
                let res = match cmd {
                    BandCmd::Fill { path, ctm, rule, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                        if path.ops.len() <= 6 {
                            if let Some([rx0, ry0, rx1, ry1]) = extract_axis_aligned_rect(&path, ctm) {
                                let bx0 = (rx0.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
                                let by0 = (ry0.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
                                let bx1 = (rx1.ceil().max(0.0) as usize).max(bx0).min(clip_bbox[2]);
                                let by1 = (ry1.ceil().max(0.0) as usize).max(by0).min(clip_bbox[3]);
                                if bx0 < bx1 && by0 < by1 {
                                    Some(PrepCmd::Rect {
                                        rx0, ry0, rx1, ry1,
                                        rgb, opacity, clip, lazy_clips,
                                        bbox: [bx0, by0, bx1, by1],
                                    })
                                } else {
                                    None
                                }
                            } else {
                                flatten_path_into(&path, ctm, flat_tol, &mut subs_scratch);
                                let subs = std::mem::take(&mut subs_scratch);
                                subpaths_clamped_bbox(&subs, clip_bbox).map(|bbox| PrepCmd::Poly {
                                    subs, rule, analytical: false, rgb, opacity, clip, lazy_clips, bbox,
                                })
                            }
                        } else {
                            flatten_path_into(&path, ctm, flat_tol, &mut subs_scratch);
                            let subs = std::mem::take(&mut subs_scratch);
                            subpaths_clamped_bbox(&subs, clip_bbox).map(|bbox| PrepCmd::Poly {
                                subs, rule, analytical: false, rgb, opacity, clip, lazy_clips, bbox,
                            })
                        }
                    }
                    BandCmd::Stroke { path, ctm, lw_px, cap, join, miter, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                        flatten_path_into(&path, ctm, 0.15, &mut subs_scratch);
                        let polys = stroke_to_polygons(&subs_scratch, lw_px, cap, join, miter);
                        subpaths_clamped_bbox(&polys, clip_bbox).map(|bbox| PrepCmd::Poly {
                            subs: polys, rule: FillRule::NonZero, analytical: true,
                            rgb, opacity, clip, lazy_clips, bbox,
                        })
                    }
                    BandCmd::GlyphBlit { mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, clip, lazy_clips } => {
                        Some(PrepCmd::Glyph {
                            mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, clip, lazy_clips,
                        })
                    }
                    BandCmd::DeferredGlyph { job_idx, ix, iy, bbox, rgb, opacity, clip, lazy_clips } => {
                        let mask = &resolved_masks[job_idx];
                        if mask.w > 0 && mask.h > 0 {
                            let gx0 = (ix as i64).saturating_add(mask.dx as i64);
                            let gy0 = (iy as i64).saturating_add(mask.dy as i64);
                            let dy_lo = gy0.max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                            let dy_hi = gy0.saturating_add(mask.h as i64).max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                            let dx_lo = gx0.max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                            let dx_hi = gx0.saturating_add(mask.w as i64).max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                            if dy_lo < dy_hi && dx_lo < dx_hi {
                                Some(PrepCmd::Glyph {
                                    mask: Arc::clone(mask),
                                    gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi,
                                    rgb, opacity, clip, lazy_clips,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                };
                if let Some(c) = res {
                    let (cy0, cy1) = match &c {
                        PrepCmd::Poly { bbox, .. } | PrepCmd::Rect { bbox, .. } => (bbox[1], bbox[3]),
                        PrepCmd::Glyph { dy_lo, dy_hi, .. } => (*dy_lo, *dy_hi),
                    };
                    if cy0 < cy1 {
                        if cy0 < min_y { min_y = cy0; }
                        if cy1 > max_y { max_y = cy1; }
                        cmds.push(c);
                    }
                }
            }
            self.flat_scratch = subs_scratch;
        } else {
            let mut prep_slots: Vec<Option<PrepCmd>> = (0..n).map(|_| None).collect();
            let items_ref = &items;
            let resolved_ref = &resolved_masks;
            let nt = crate::pool::available_threads().min(n);
            let chunk = ((n + nt - 1) / nt).max(1);
            crate::pool::parallel_chunks_mut(&mut prep_slots, chunk, |bi, sl| {
                let base = bi * chunk;
                for (j, slot) in sl.iter_mut().enumerate() {
                    let cmd = &items_ref[base + j];
                    *slot = match cmd {
                        BandCmd::Fill { path, ctm, rule, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                            if path.ops.len() <= 6 {
                                if let Some([rx0, ry0, rx1, ry1]) = extract_axis_aligned_rect(path, *ctm) {
                                    let bx0 = (rx0.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
                                    let by0 = (ry0.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
                                    let bx1 = (rx1.ceil().max(0.0) as usize).max(bx0).min(clip_bbox[2]);
                                    let by1 = (ry1.ceil().max(0.0) as usize).max(by0).min(clip_bbox[3]);
                                    if bx0 < bx1 && by0 < by1 {
                                        Some(PrepCmd::Rect {
                                            rx0, ry0, rx1, ry1,
                                            rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(),
                                            bbox: [bx0, by0, bx1, by1],
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    let subs = flatten_path(path, *ctm, flat_tol);
                                    subpaths_clamped_bbox(&subs, *clip_bbox).map(|bbox| PrepCmd::Poly {
                                        subs, rule: *rule, analytical: false,
                                        rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(), bbox,
                                    })
                                }
                            } else {
                                let subs = flatten_path(path, *ctm, flat_tol);
                                subpaths_clamped_bbox(&subs, *clip_bbox).map(|bbox| PrepCmd::Poly {
                                    subs, rule: *rule, analytical: false,
                                    rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(), bbox,
                                })
                            }
                        }
                        BandCmd::Stroke { path, ctm, lw_px, cap, join, miter, rgb, opacity, clip, lazy_clips, clip_bbox } => {
                            let subs = flatten_path(path, *ctm, 0.15);
                            let polys = stroke_to_polygons(&subs, *lw_px, *cap, *join, *miter);
                            subpaths_clamped_bbox(&polys, *clip_bbox).map(|bbox| PrepCmd::Poly {
                                subs: polys, rule: FillRule::NonZero, analytical: true,
                                rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(), bbox,
                            })
                        }
                        BandCmd::GlyphBlit { mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, clip, lazy_clips } => {
                            Some(PrepCmd::Glyph {
                                mask: Arc::clone(mask),
                                gx0: *gx0, gy0: *gy0,
                                dx_lo: *dx_lo, dx_hi: *dx_hi,
                                dy_lo: *dy_lo, dy_hi: *dy_hi,
                                rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(),
                            })
                        }
                        BandCmd::DeferredGlyph { job_idx, ix, iy, bbox, rgb, opacity, clip, lazy_clips } => {
                            let mask = &resolved_ref[*job_idx];
                            if mask.w > 0 && mask.h > 0 {
                                let gx0 = (*ix as i64).saturating_add(mask.dx as i64);
                                let gy0 = (*iy as i64).saturating_add(mask.dy as i64);
                                let dy_lo = gy0.max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                                let dy_hi = gy0.saturating_add(mask.h as i64).max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                                let dx_lo = gx0.max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                                let dx_hi = gx0.saturating_add(mask.w as i64).max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                                if dy_lo < dy_hi && dx_lo < dx_hi {
                                    Some(PrepCmd::Glyph {
                                        mask: Arc::clone(mask),
                                        gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi,
                                        rgb: *rgb, opacity: *opacity, clip: clip.clone(), lazy_clips: lazy_clips.clone(),
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                    };
                }
            });
            for slot in prep_slots {
                if let Some(c) = slot {
                    let (cy0, cy1) = match &c {
                        PrepCmd::Poly { bbox, .. } | PrepCmd::Rect { bbox, .. } => (bbox[1], bbox[3]),
                        PrepCmd::Glyph { dy_lo, dy_hi, .. } => (*dy_lo, *dy_hi),
                    };
                    if cy0 < cy1 {
                        if cy0 < min_y { min_y = cy0; }
                        if cy1 > max_y { max_y = cy1; }
                        cmds.push(c);
                    }
                }
            }
        }
        if cmds.is_empty() || min_y >= max_y {
            return;
        }

        // Stage 1.5: Resolve deferred non-rectangular `lazy_clips` via O(V) Liang-Barsky + Jordan
        // culling (50 ns unclipped/culled fast-path!) and parallel cropped union-bbox materialization!
        let has_any_lazy = cmds.iter().any(|c| match c {
            PrepCmd::Poly { lazy_clips, .. }
            | PrepCmd::Rect { lazy_clips, .. }
            | PrepCmd::Glyph { lazy_clips, .. } => lazy_clips.is_some(),
        });
        if has_any_lazy {
            struct LazyGroup {
                base_ptr: usize,
                lc_ptr: usize,
                base_clip: Option<Arc<ClipMask>>,
                lc: Arc<crate::render::state::LazyClipChain>,
                union_win: [usize; 4],
                cmd_indices: Vec<usize>,
            }
            let mut groups: Vec<LazyGroup> = Vec::new();
            let mut culled = vec![false; cmds.len()];

            for (ci, cmd) in cmds.iter_mut().enumerate() {
                let (cbox, clip_slot, lc_slot) = match cmd {
                    PrepCmd::Poly { bbox, clip, lazy_clips, .. }
                    | PrepCmd::Rect { bbox, clip, lazy_clips, .. } => (*bbox, clip, lazy_clips),
                    PrepCmd::Glyph { dx_lo, dy_lo, dx_hi, dy_hi, clip, lazy_clips, .. } => {
                        ([*dx_lo, *dy_lo, *dx_hi, *dy_hi], clip, lazy_clips)
                    }
                };
                let Some(lc) = lc_slot.take() else {
                    continue;
                };
                let mut any_outside = false;
                let mut any_crossing = false;
                for (poly, rule) in &lc.polys {
                    match classify_poly_vs_window(poly, *rule, cbox) {
                        PolyWinRel::Outside => {
                            any_outside = true;
                            break;
                        }
                        PolyWinRel::Inside => {}
                        PolyWinRel::Crossing => {
                            any_crossing = true;
                        }
                    }
                }
                if any_outside {
                    culled[ci] = true;
                    continue;
                }
                if !any_crossing {
                    // Every polygon in `lc` covers `cbox` with solid coverage `1.0` -> keep `base_clip` only!
                    continue;
                }
                let base_ptr = clip_slot.as_ref().map_or(0, |a| Arc::as_ptr(a) as usize);
                let lc_ptr = Arc::as_ptr(&lc) as usize;
                if let Some(g) = groups.iter_mut().find(|g| g.base_ptr == base_ptr && g.lc_ptr == lc_ptr) {
                    g.union_win[0] = g.union_win[0].min(cbox[0]);
                    g.union_win[1] = g.union_win[1].min(cbox[1]);
                    g.union_win[2] = g.union_win[2].max(cbox[2]);
                    g.union_win[3] = g.union_win[3].max(cbox[3]);
                    g.cmd_indices.push(ci);
                } else {
                    groups.push(LazyGroup {
                        base_ptr,
                        lc_ptr,
                        base_clip: clip_slot.clone(),
                        lc,
                        union_win: cbox,
                        cmd_indices: vec![ci],
                    });
                }
            }

            if !groups.is_empty() {
                #[cfg(feature = "trace")]
                let _trace_clip = crate::trace::Phase::new("clip: path -> mask");
                let ng = groups.len();
                let mut built: Vec<Option<Option<Arc<ClipMask>>>> = vec![None; ng];
                if ng >= 2 && crate::pool::available_threads() >= 2 {
                    let groups_ref = &groups;
                    crate::pool::parallel_chunks_mut(&mut built, 1, |gi, slot| {
                        let g = &groups_ref[gi];
                        let mut scratch = ClipScratch::new();
                        slot[0] = Some(materialize_lazy_clip_window(
                            w,
                            h,
                            g.base_clip.as_deref(),
                            &g.lc,
                            g.union_win,
                            &mut scratch,
                        ));
                    });
                } else {
                    for (gi, g) in groups.iter().enumerate() {
                        built[gi] = Some(materialize_lazy_clip_window(
                            w,
                            h,
                            g.base_clip.as_deref(),
                            &g.lc,
                            g.union_win,
                            &mut self.clip_scratch,
                        ));
                    }
                }
                for (g, res_opt) in groups.into_iter().zip(built.into_iter()) {
                    let mat = res_opt.unwrap_or(None);
                    let is_empty = mat.as_ref().map_or(false, |m| m.is_empty());
                    for ci in g.cmd_indices {
                        if is_empty {
                            culled[ci] = true;
                        } else {
                            match &mut cmds[ci] {
                                PrepCmd::Poly { clip, .. }
                                | PrepCmd::Rect { clip, .. }
                                | PrepCmd::Glyph { clip, .. } => {
                                    *clip = mat.clone();
                                }
                            }
                        }
                    }
                }
            }

            if culled.iter().any(|&c| c) {
                let mut keep_i = 0usize;
                cmds.retain(|_| {
                    let k = !culled[keep_i];
                    keep_i += 1;
                    k
                });
                min_y = h;
                max_y = 0;
                for c in &cmds {
                    let (cy0, cy1) = match c {
                        PrepCmd::Poly { bbox, .. } | PrepCmd::Rect { bbox, .. } => (bbox[1], bbox[3]),
                        PrepCmd::Glyph { dy_lo, dy_hi, .. } => (*dy_lo, *dy_hi),
                    };
                    if cy0 < cy1 {
                        min_y = min_y.min(cy0);
                        max_y = max_y.max(cy1);
                    }
                }
                if cmds.is_empty() || min_y >= max_y {
                    return;
                }
            }
        }

        // Stage 2: O(N) 64-row horizontal band binning + 10-core L2-cache band rasterization & compositing!
        const BAND_H: usize = 64;
        let span_h = max_y - min_y;
        let n_bands = (span_h + BAND_H - 1) / BAND_H;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
        for (idx, c) in cmds.iter().enumerate() {
            let (cy0, cy1) = match c {
                PrepCmd::Poly { bbox, .. } | PrepCmd::Rect { bbox, .. } => (bbox[1], bbox[3]),
                PrepCmd::Glyph { dy_lo, dy_hi, .. } => (*dy_lo, *dy_hi),
            };
            let b0 = (cy0 - min_y) / BAND_H;
            let b1 = ((cy1 - 1 - min_y) / BAND_H).min(n_bands - 1);
            for b in b0..=b1 {
                bins[b].push(idx as u32);
            }
        }

        let Some(rgb8) = self.surface.rgb8.as_mut() else {
            return;
        };
        let dst_ptr = rgb8.as_mut_ptr() as usize;
        let cmds_ref = &cmds;
        let bins_ref = &bins;

        let exec_band = |bi: usize| {
            let bin = &bins_ref[bi];
            if bin.is_empty() {
                return;
            }
            let r0 = min_y + bi * BAND_H;
            let r1 = (r0 + BAND_H).min(max_y);
            const INV255: f32 = 1.0 / 255.0;

            for &ci in bin {
                match &cmds_ref[ci as usize] {
                    PrepCmd::Rect { rx0, ry0, rx1, ry1, rgb, opacity, clip, bbox, .. } => {
                        let lo = r0.max(bbox[1]);
                        let hi = r1.min(bbox[3]);
                        if lo >= hi { continue; }
                        let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let op = *opacity;
                        let bx0 = bbox[0];
                        let bx1 = bbox[2];
                        // Exact rect-clip absorption: if `clip` is rectangular, intersect rect bounds
                        // analytically ONCE so `fill_rgb8_slice` runs at full memory bandwidth!
                        let (erx0, ery0, erx1, ery1, cl_ref) = match clip.as_deref() {
                            Some(cl) if cl.is_rect() => {
                                if let Some(cr) = cl.rect {
                                    (rx0.max(cr[0]), ry0.max(cr[1]), rx1.min(cr[2]), ry1.min(cr[3]), None)
                                } else {
                                    (*rx0, *ry0, *rx1, *ry1, None)
                                }
                            }
                            other => (*rx0, *ry0, *rx1, *ry1, other),
                        };
                        if erx0 >= erx1 || ery0 >= ery1 { continue; }
                        let ix0_full = (erx0.ceil().max(bx0 as f64) as usize).min(bx1);
                        let ix1_full = (erx1.floor().max(ix0_full as f64) as usize).min(bx1);
                        for py in lo..hi {
                            let cov_y = ((py as f64 + 1.0).min(ery1) - (py as f64).max(ery0)).clamp(0.0, 1.0) as f32;
                            if cov_y <= 1e-6 { continue; }
                            let row_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add((py * w + bx0) * 3),
                                    (bx1 - bx0) * 3,
                                )
                            };
                            if cl_ref.is_none() && op >= 0.9999 && cov_y >= 0.9999 {
                                for px in bx0..ix0_full {
                                    let cov_x = ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32;
                                    if cov_x > 1e-6 {
                                        let o = (px - bx0) * 3;
                                        blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], cov_x);
                                    }
                                }
                                if ix0_full < ix1_full {
                                    let o0 = (ix0_full - bx0) * 3;
                                    let o1 = (ix1_full - bx0) * 3;
                                    crate::render::blend::fill_rgb8_slice(&mut row_slice[o0..o1], sr_u8, sg_u8, sb_u8);
                                }
                                for px in ix1_full..bx1 {
                                    let cov_x = ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32;
                                    if cov_x > 1e-6 {
                                        let o = (px - bx0) * 3;
                                        blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], cov_x);
                                    }
                                }
                            } else if let Some(cl) = cl_ref {
                                // Direct row-sliced bitmap clip (zero per-pixel `alpha_at` branches!)
                                if py < cl.origin_y || py >= cl.origin_y + cl.mask_h { continue; }
                                let ly = py - cl.origin_y;
                                let r_lo = bx0.max(cl.row_x0[ly]).max(cl.origin_x);
                                let r_hi = bx1.min(cl.row_x1[ly]).min(cl.origin_x + cl.mask_w);
                                if r_lo >= r_hi { continue; }
                                let cl_row = &cl.alpha[ly * cl.mask_w + (r_lo - cl.origin_x)..ly * cl.mask_w + (r_hi - cl.origin_x)];
                                let full_y_op = op >= 0.9999 && cov_y >= 0.9999;
                                let y_op = cov_y * op;
                                if full_y_op {
                                    // Inside a proven coverage-1 interior the clip multiply is a no-op.
                                    if let Some((sx0, sx1)) = cl.solid_x_range(py) {
                                        let mid0 = r_lo.max(sx0).max(ix0_full);
                                        let mid1 = r_hi.min(sx1).min(ix1_full);
                                        if mid0 < mid1 {
                                            let paint = |px: usize, row_slice: &mut [u8]| {
                                                let ca = cl.alpha[(py - cl.origin_y) * cl.mask_w + (px - cl.origin_x)];
                                                if ca <= 1e-6 {
                                                    return;
                                                }
                                                let o = (px - bx0) * 3;
                                                if px >= ix0_full && px < ix1_full {
                                                    if ca >= 0.9999 {
                                                        row_slice[o] = sr_u8;
                                                        row_slice[o + 1] = sg_u8;
                                                        row_slice[o + 2] = sb_u8;
                                                    } else {
                                                        blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], ca);
                                                    }
                                                } else {
                                                    let cov_x = ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32;
                                                    let a_s = cov_x * ca;
                                                    if a_s > 1e-6 {
                                                        blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                                    }
                                                }
                                            };
                                            for px in r_lo..mid0 {
                                                paint(px, row_slice);
                                            }
                                            let o0 = (mid0 - bx0) * 3;
                                            let o1 = (mid1 - bx0) * 3;
                                            crate::render::blend::fill_rgb8_slice(&mut row_slice[o0..o1], sr_u8, sg_u8, sb_u8);
                                            for px in mid1..r_hi {
                                                paint(px, row_slice);
                                            }
                                            continue;
                                        }
                                    }
                                    for (i, &ca) in cl_row.iter().enumerate() {
                                        if ca <= 1e-6 { continue; }
                                        let px = r_lo + i;
                                        let o = (px - bx0) * 3;
                                        if px >= ix0_full && px < ix1_full {
                                            if ca >= 0.9999 {
                                                row_slice[o] = sr_u8;
                                                row_slice[o + 1] = sg_u8;
                                                row_slice[o + 2] = sb_u8;
                                            } else {
                                                blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], ca);
                                            }
                                        } else {
                                            let cov_x = ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32;
                                            let a_s = cov_x * ca;
                                            if a_s > 1e-6 {
                                                blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                            }
                                        }
                                    }
                                } else {
                                    for (i, &ca) in cl_row.iter().enumerate() {
                                        if ca <= 1e-6 { continue; }
                                        let px = r_lo + i;
                                        let cov_x = if px >= ix0_full && px < ix1_full {
                                            1.0
                                        } else {
                                            ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32
                                        };
                                        let a_s = (cov_x * y_op * ca).clamp(0.0, 1.0);
                                        if a_s <= 1e-6 { continue; }
                                        let o = (px - bx0) * 3;
                                        if a_s >= 0.99999 {
                                            row_slice[o] = sr_u8;
                                            row_slice[o + 1] = sg_u8;
                                            row_slice[o + 2] = sb_u8;
                                        } else {
                                            blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                        }
                                    }
                                }
                            } else {
                                let y_op = cov_y * op;
                                for px in bx0..bx1 {
                                    let cov_x = if px >= ix0_full && px < ix1_full {
                                        1.0
                                    } else {
                                        ((px as f64 + 1.0).min(erx1) - (px as f64).max(erx0)).clamp(0.0, 1.0) as f32
                                    };
                                    if cov_x <= 1e-6 { continue; }
                                    let a_s = (cov_x * y_op).clamp(0.0, 1.0);
                                    let o = (px - bx0) * 3;
                                    if a_s >= 0.99999 {
                                        row_slice[o] = sr_u8;
                                        row_slice[o + 1] = sg_u8;
                                        row_slice[o + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut row_slice[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            }
                        }
                    }
                    PrepCmd::Poly { subs, rule, analytical, rgb, opacity, clip, bbox, .. } => {
                        let lo = r0.max(bbox[1]);
                        let hi = r1.min(bbox[3]);
                        if lo >= hi { continue; }
                        let band_box = [bbox[0], lo, bbox[2], hi];
                        let mask_opt = if *analytical {
                            rasterize_subpaths_analytical(subs, w, h, band_box, *rule)
                        } else {
                            rasterize_subpaths(subs, w, h, band_box, *rule)
                        };
                        let Some(mask) = mask_opt else { continue; };
                        let mw = mask.x1 - mask.x0;
                        let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let op = *opacity;
                        let cl_ref = clip.as_deref();
                        for y in mask.y0..mask.y1 {
                            let mrow = (y - mask.y0) * mw;
                            let cov_row = &mask.cov[mrow..mrow + mw];
                            let dst_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add((y * w + mask.x0) * 3),
                                    mw * 3,
                                )
                            };
                            if let Some(cl) = cl_ref {
                                if !cl.is_rect() {
                                    if y < cl.origin_y || y >= cl.origin_y + cl.mask_h { continue; }
                                    let ly = y - cl.origin_y;
                                    let r_lo = mask.x0.max(cl.row_x0[ly]).max(cl.origin_x);
                                    let r_hi = mask.x1.min(cl.row_x1[ly]).min(cl.origin_x + cl.mask_w);
                                    if r_lo >= r_hi { continue; }
                                    let cl_row = &cl.alpha[ly * cl.mask_w + (r_lo - cl.origin_x)..ly * cl.mask_w + (r_hi - cl.origin_x)];
                                    let d0 = r_lo - mask.x0;
                                    let c_sub = &cov_row[d0..d0 + (r_hi - r_lo)];
                                    for (i, (&c, &ca)) in c_sub.iter().zip(cl_row.iter()).enumerate() {
                                        if c <= 1e-6 || ca <= 1e-6 { continue; }
                                        let a_s = (c * op * ca).clamp(0.0, 1.0);
                                        if a_s <= 1e-6 { continue; }
                                        let o = (d0 + i) * 3;
                                        if a_s >= 0.99999 {
                                            dst_row[o] = sr_u8;
                                            dst_row[o + 1] = sg_u8;
                                            dst_row[o + 2] = sb_u8;
                                        } else {
                                            blend_rgb8_pixel(&mut dst_row[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                        }
                                    }
                                    continue;
                                }
                                for (dx, &c) in cov_row.iter().enumerate() {
                                    if c <= 1e-6 { continue; }
                                    let a_s = (c * op * cl.alpha_at(mask.x0 + dx, y)).clamp(0.0, 1.0);
                                    if a_s <= 1e-6 { continue; }
                                    let o = dx * 3;
                                    if a_s >= 0.99999 {
                                        dst_row[o] = sr_u8;
                                        dst_row[o + 1] = sg_u8;
                                        dst_row[o + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut dst_row[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            } else {
                                for (dx, &c) in cov_row.iter().enumerate() {
                                    if c <= 1e-6 { continue; }
                                    let a_s = (c * op).clamp(0.0, 1.0);
                                    let o = dx * 3;
                                    if a_s >= 0.99999 {
                                        dst_row[o] = sr_u8;
                                        dst_row[o + 1] = sg_u8;
                                        dst_row[o + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut dst_row[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            }
                        }
                    }
                    PrepCmd::Glyph { mask, gx0, gy0, dx_lo, dx_hi, dy_lo, dy_hi, rgb, opacity, clip, .. } => {
                        let lo = r0.max(*dy_lo);
                        let hi = r1.min(*dy_hi);
                        if lo >= hi { continue; }
                        let mc_start = (*dx_lo as i64 - *gx0) as usize;
                        let vis_w = *dx_hi - *dx_lo;
                        let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        let op = *opacity;
                        let cl_ref = clip.as_deref();
                        if cl_ref.is_none() && op >= 0.999 {
                            if (sr_u8 | sg_u8 | sb_u8) == 0 {
                                // Fast branch for solid black text (~90% of all PDF body glyphs)
                                for py in lo..hi {
                                    let mrow = ((py as i64 - *gy0) as usize) * mask.w + mc_start;
                                    let cov_row = &mask.cov[mrow..mrow + vis_w];
                                    let dst_row = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_ptr as *mut u8).add((py * w + *dx_lo) * 3),
                                            vis_w * 3,
                                        )
                                    };
                                    for (dc, &c8) in cov_row.iter().enumerate() {
                                        if c8 == 0 { continue; }
                                        let o = dc * 3;
                                        if c8 == 255 {
                                            dst_row[o] = 0;
                                            dst_row[o + 1] = 0;
                                            dst_row[o + 2] = 0;
                                        } else {
                                            let inv = (255u32 - c8 as u32) * 257;
                                            dst_row[o] = ((dst_row[o] as u32 * inv + 32768) >> 16) as u8;
                                            dst_row[o + 1] = ((dst_row[o + 1] as u32 * inv + 32768) >> 16) as u8;
                                            dst_row[o + 2] = ((dst_row[o + 2] as u32 * inv + 32768) >> 16) as u8;
                                        }
                                    }
                                }
                            } else {
                                let sr32 = sr_u8 as u32;
                                let sg32 = sg_u8 as u32;
                                let sb32 = sb_u8 as u32;
                                for py in lo..hi {
                                    let mrow = ((py as i64 - *gy0) as usize) * mask.w + mc_start;
                                    let cov_row = &mask.cov[mrow..mrow + vis_w];
                                    let dst_row = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_ptr as *mut u8).add((py * w + *dx_lo) * 3),
                                            vis_w * 3,
                                        )
                                    };
                                    for (dc, &c8) in cov_row.iter().enumerate() {
                                        if c8 == 0 { continue; }
                                        let o = dc * 3;
                                        if c8 == 255 {
                                            dst_row[o] = sr_u8;
                                            dst_row[o + 1] = sg_u8;
                                            dst_row[o + 2] = sb_u8;
                                        } else {
                                            let a = c8 as u32;
                                            let inv = 255u32 - a;
                                            dst_row[o] = ((sr32 * a + dst_row[o] as u32 * inv + 127) / 255) as u8;
                                            dst_row[o + 1] = ((sg32 * a + dst_row[o + 1] as u32 * inv + 127) / 255) as u8;
                                            dst_row[o + 2] = ((sb32 * a + dst_row[o + 2] as u32 * inv + 127) / 255) as u8;
                                        }
                                    }
                                }
                            }
                        } else {
                            for py in lo..hi {
                                let mrow = ((py as i64 - *gy0) as usize) * mask.w + mc_start;
                                let cov_row = &mask.cov[mrow..mrow + vis_w];
                                let dst_row = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_ptr as *mut u8).add((py * w + *dx_lo) * 3),
                                        vis_w * 3,
                                    )
                                };
                                    for (dc, &c8) in cov_row.iter().enumerate() {
                                        if c8 == 0 { continue; }
                                        let mut a_s = (c8 as f32 * INV255 * op).clamp(0.0, 1.0);
                                        if let Some(cl) = cl_ref {
                                            let px = *dx_lo + dc;
                                            let inside = cl.solid_contains(px, py);
                                            if !inside {
                                                a_s *= cl.alpha_at(px, py);
                                            }
                                            if a_s <= 1e-6 { continue; }
                                        }
                                    let o = dc * 3;
                                    if a_s >= 0.99999 {
                                        dst_row[o] = sr_u8;
                                        dst_row[o + 1] = sg_u8;
                                        dst_row[o + 2] = sb_u8;
                                    } else {
                                        blend_rgb8_pixel(&mut dst_row[o..o + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        if n_bands >= 2 && (cmds.len() >= 24 || geom_count >= 2 || w * h >= 2_000_000) {
            crate::pool::parallel_for(n_bands, exec_band);
        } else {
            for bi in 0..n_bands {
                exec_band(bi);
            }
        }
    }

    /// Zero-allocation fast content stream interpreter!
    /// Numeric operands & hot path/color/state/text operators (`m, l, c, v, y, h, re, f, f*, S, rg, RG,
    /// sc, SC, scn, SCN, g, G, k, K, w, J, j, M, q, Q, cm, W, W*, n, BT, ET, Td, TD, Tm, T*`) run on a
    /// stack `[f64; 8]` array with ZERO `PdfObj` allocations, falling back seamlessly to `Lexer` for
    /// names, strings, arrays, dicts, and inline images.
    pub fn execute_stream(&mut self, data: &[u8], resources: &PdfObj) -> Result<()> {
        self.execute_stream_with_mode(data, resources, false)
    }

    fn execute_stream_with_mode(
        &mut self,
        data: &[u8],
        resources: &PdfObj,
        keep_batch: bool,
    ) -> Result<()> {
        // Invalidate raw-pointer font cache across stream boundaries: nested forms, soft masks,
        // Type 3 glyphs, and patterns pass stack-allocated `PdfObj` resources that can reuse the
        // exact same stack address across sequential invocations.
        self.active_font = None;
        // For large top-level streams (>= 4 MB, e.g. `abismo` / `helipuerto`),
        // run our Blelloch parallel pure-segment executor across all CPU cores!
        let res = if data.len() >= 4 * 1024 * 1024
            && self.form_depth == 0
            && self.hidden_depth == 0
            && self.surface.isolated
            && !self.surface.knockout
            && self.surface.width * self.surface.height <= 4_000_000
            && crate::pool::num_threads() >= 2
        {
            self.execute_stream_parallel(data, resources)
        } else {
            self.execute_stream_serial(data, resources)
        };
        if self.spec.is_none() && (!keep_batch || cfg!(feature = "legacy-flush")) {
            self.flush_pending_clip_fill();
        }
        self.active_font = None;
        res
    }

    fn execute_stream_serial(&mut self, data: &[u8], resources: &PdfObj) -> Result<()> {
        let len = data.len();
        let mut pos = 0usize;
        let mut nums = [0.0f64; 8];
        let mut n_nums = 0usize;
        let mut operands: Vec<PdfObj> = Vec::with_capacity(16);
        let mut next_par_path_probe = 0usize;

        while pos < len {
            if let Some(ref sp) = self.spec {
                if sp.aborted {
                    return Ok(());
                }
            }
            // Skip whitespace and `%comment` inline
            loop {
                while pos < len && is_whitespace(data[pos]) {
                    pos += 1;
                }
                if pos < len && data[pos] == b'%' {
                    while pos < len && data[pos] != b'\n' && data[pos] != b'\r' {
                        pos += 1;
                    }
                } else {
                    break;
                }
            }
            if pos >= len {
                break;
            }

            // 10-core parallel parser (and direct parse+stroke!) for giant pure path-construction runs (>= 1 MB)!
            if self.form_depth == 0
                && operands.is_empty()
                && n_nums == 0
                && pos >= next_par_path_probe
                && len - pos >= 1024 * 1024
            {
                match self.try_parallel_path_run_or_stroke(&data[pos..]) {
                    Ok(consumed) => {
                        pos += consumed;
                        next_par_path_probe = pos;
                        continue;
                    }
                    Err(skip) => {
                        next_par_path_probe = pos + skip.max(256 * 1024);
                    }
                }
            }

            let b = data[pos];

            // Fast numeric literal (`0..9`, `.`, `+`, `-`) -> stack `nums` array!
            if b.is_ascii_digit() || b == b'.' || b == b'+' || b == b'-' {
                let start = pos;
                let (val, end_pos, ok) = fast_parse_number(data, pos);
                if ok {
                    pos = end_pos;
                    if operands.is_empty() && n_nums < 8 {
                        nums[n_nums] = val;
                        n_nums += 1;
                    } else {
                        for &x in &nums[..n_nums] {
                            if operands.len() < 64 {
                                operands.push(PdfObj::Real(x));
                            }
                        }
                        n_nums = 0;
                        if operands.len() < 64 {
                            operands.push(PdfObj::Real(val));
                        }
                    }
                    continue;
                } else {
                    pos = start;
                }
            }

            // Fast inline 1-byte path-construction operators (`m`, `l`, `c`, `v`, `y`, `h`) ->
            // bypasses `match word` and `dispatch_fast_numeric` on 25M+ path ops!
            if !is_delimiter(b) {
                if operands.is_empty() && (pos + 1 == len || is_ws_or_delim(data[pos + 1])) {
                    match b {
                        b'm' if n_nums == 2 => {
                            self.path.move_to(nums[0], nums[1]);
                            n_nums = 0;
                            pos += 1;
                            continue;
                        }
                        b'l' if n_nums == 2 => {
                            self.path.line_to(nums[0], nums[1]);
                            n_nums = 0;
                            pos += 1;
                            continue;
                        }
                        b'c' if n_nums == 6 => {
                            self.path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]);
                            n_nums = 0;
                            pos += 1;
                            continue;
                        }
                        b'v' if n_nums == 4 => {
                            let (cx, cy) = (self.path.cur_x, self.path.cur_y);
                            self.path.cubic_to(cx, cy, nums[0], nums[1], nums[2], nums[3]);
                            n_nums = 0;
                            pos += 1;
                            continue;
                        }
                        b'y' if n_nums == 4 => {
                            self.path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[2], nums[3]);
                            n_nums = 0;
                            pos += 1;
                            continue;
                        }
                        b'h' if n_nums == 0 => {
                            self.path.close();
                            pos += 1;
                            continue;
                        }
                        b'f' | b'F' if n_nums == 0 => {
                            if let Some(ref mut sp) = self.spec {
                                sp.read_before_write |= (1 | 8) & !sp.written;
                            }
                            if self.hidden_depth == 0 {
                                self.paint_fill(FillRule::NonZero, resources);
                            }
                            self.apply_pending_clip();
                            self.path.clear();
                            pos += 1;
                            continue;
                        }
                        _ => {}
                    }
                }
                let start = pos;
                while pos < len && !is_ws_or_delim(data[pos]) {
                    pos += 1;
                }
                let word = &data[start..pos];
                match word {
                    b"true" => {
                        flush_nums_to_objs(&nums, &mut n_nums, &mut operands);
                        if operands.len() < 64 {
                            operands.push(PdfObj::Bool(true));
                        }
                    }
                    b"false" => {
                        flush_nums_to_objs(&nums, &mut n_nums, &mut operands);
                        if operands.len() < 64 {
                            operands.push(PdfObj::Bool(false));
                        }
                    }
                    b"null" => {
                        flush_nums_to_objs(&nums, &mut n_nums, &mut operands);
                        if operands.len() < 64 {
                            operands.push(PdfObj::Null);
                        }
                    }
                    b"BI" => {
                        if let Some(ref mut sp) = self.spec {
                            sp.aborted = true;
                            return Ok(());
                        }
                        n_nums = 0;
                        operands.clear();
                        let mut lex = Lexer::new(data, pos);
                        if let ContentToken::InlineImage { dict, data: img_data } =
                            read_inline_image(&mut lex)
                        {
                            pos = lex.pos;
                            if self.hidden_depth == 0 {
                                self.flush_pending_clip_fill_keep_substrip();
                                self.draw_inline_image(&dict, &img_data, resources);
                            }
                        } else {
                            pos = lex.pos;
                        }
                    }
                    b"BT" if operands.is_empty() && n_nums == 0 => {
                        // Ultra-fast fused `BT /Font sz Tf x y Td (plain_str) Tj ET` path!
                        // Eliminates 6 outer-loop dispatches and matrix round-trips on 1.5M+ labels!
                        if let Some(next_pos) = self.try_fused_bt_tf_td_tj_et(data, pos, resources) {
                            pos = next_pos;
                            continue;
                        }
                        self.dispatch_fast_numeric(b"BT", &[], resources);
                    }
                    _ => {
                        if operands.is_empty() && self.dispatch_fast_numeric(word, &nums[..n_nums], resources) {
                            n_nums = 0;
                        } else {
                            flush_nums_to_objs(&nums, &mut n_nums, &mut operands);
                            self.dispatch_op(word, &operands, resources);
                            operands.clear();
                        }
                    }
                }
                continue;
            }

            // Zero-allocation fast paths for the 3 hottest text patterns in large PDFs (`abismo`!):
            // 1) `/FontName <size> Tf` (no `#xx` hex escapes -> zero `PdfObj::Name` alloc!)
            if b == b'/' && operands.is_empty() && n_nums == 0 {
                let mut p = pos + 1;
                let mut has_hash = false;
                while p < len && !is_whitespace(data[p]) && !is_delimiter(data[p]) {
                    if data[p] == b'#' {
                        has_hash = true;
                        break;
                    }
                    p += 1;
                }
                if !has_hash && p > pos + 1 {
                    let name_slice = &data[pos + 1..p];
                    let p_after_name = skip_ws_comments(data, p);
                    if p_after_name < len {
                        let nb = data[p_after_name];
                        // Zero-alloc inline `/DeviceRGB cs`/`CS`, `/DeviceGray cs`/`CS`, `/DeviceCMYK cs`/`CS`
                        if !Self::resources_has_default_cs(resources)
                            && p_after_name + 2 <= len
                            && ((nb == b'c' && data[p_after_name + 1] == b's')
                                || (nb == b'C' && data[p_after_name + 1] == b'S'))
                            && (p_after_name + 2 == len
                                || is_whitespace(data[p_after_name + 2])
                                || is_delimiter(data[p_after_name + 2]))
                        {
                            let is_fill = nb == b'c';
                            let dev_cs = match name_slice {
                                b"DeviceRGB" => Some((ColorSpace::DeviceRGB, &[0.0, 0.0, 0.0][..])),
                                b"DeviceGray" => Some((ColorSpace::DeviceGray, &[0.0][..])),
                                b"DeviceCMYK" => Some((ColorSpace::DeviceCMYK, &[0.0, 0.0, 0.0, 1.0][..])),
                                _ => None,
                            };
                            if let Some((cs, init_sl)) = dev_cs {
                                if let Some(ref mut sp) = self.spec {
                                    if self.stack.is_empty() {
                                        sp.written |= if is_fill { 1 | 8 } else { 2 | 16 };
                                    }
                                }
                                if !self.in_type3_d1 {
                                    if is_fill {
                                        self.state.fill_cs = cs;
                                        self.state.fill_color.clear();
                                        self.state.fill_color.extend_from_slice(init_sl);
                                        self.state.fill_pattern = None;
                                    } else {
                                        self.state.stroke_cs = cs;
                                        self.state.stroke_color.clear();
                                        self.state.stroke_color.extend_from_slice(init_sl);
                                        self.state.stroke_pattern = None;
                                    }
                                }
                                pos = p_after_name + 2;
                                continue;
                            }
                        }
                        if nb.is_ascii_digit() || nb == b'.' || nb == b'+' || nb == b'-' {
                            let (sz, p_after_sz, ok) = fast_parse_number(data, p_after_name);
                            if ok {
                                let p_op = skip_ws_comments(data, p_after_sz);
                                if p_op + 2 <= len
                                    && data[p_op] == b'T'
                                    && data[p_op + 1] == b'f'
                                    && (p_op + 2 == len
                                        || is_whitespace(data[p_op + 2])
                                        || is_delimiter(data[p_op + 2]))
                                {
                                    let changed = self.state.text.font_name.as_slice() != name_slice;
                                    if changed {
                                        self.state.text.font_name.clear();
                                        self.state.text.font_name.extend_from_slice(name_slice);
                                    }
                                    self.state.text.font_size = sz;
                                    if changed || self.state.text.resolved_font.is_none() {
                                        let res_ptr = resources as *const PdfObj as usize;
                                        let hit = match self.active_font {
                                            Some((rp, ref cname, ref f))
                                                if rp == res_ptr && cname.as_slice() == name_slice =>
                                            {
                                                Some(Arc::clone(f))
                                            }
                                            _ => None,
                                        };
                                        self.state.text.resolved_font = hit.or_else(|| {
                                            let f = self.lookup_font_in_resources(name_slice, resources)?;
                                            self.active_font = Some((
                                                res_ptr,
                                                name_slice.to_vec(),
                                                Arc::clone(&f),
                                            ));
                                            Some(f)
                                        });
                                    }
                                    if let Some(ref mut sp) = self.spec {
                                        if self.stack.is_empty() {
                                            sp.written |= 4;
                                        }
                                    }
                                    pos = p_op + 2;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 2) `(literal) Tj` or `<hex> Tj` (zero `PdfObj::Str` allocation AND zero-copy for plain ASCII literals!)
            if (b == b'(' || (b == b'<' && pos + 1 < len && data[pos + 1] != b'<'))
                && operands.is_empty()
                && n_nums == 0
            {
                // Ultra-fast zero-copy path for plain `(abc)` literals without `\` or nested `(`!
                if b == b'(' {
                    let mut p = pos + 1;
                    let mut plain = true;
                    while p < len {
                        let c = unsafe { *data.as_ptr().add(p) };
                        if c == b')' {
                            break;
                        }
                        if c == b'\\' || c == b'(' || c == b'\r' {
                            plain = false;
                            break;
                        }
                        p += 1;
                    }
                    if plain && p < len {
                        let p_op = skip_ws_comments(data, p + 1);
                        if p_op + 2 <= len
                            && data[p_op] == b'T'
                            && data[p_op + 1] == b'j'
                            && (p_op + 2 == len
                                || is_whitespace(data[p_op + 2])
                                || is_delimiter(data[p_op + 2]))
                        {
                            if let Some(ref mut sp) = self.spec {
                                sp.read_before_write |= (1 | 4 | 8) & !sp.written;
                            }
        if self.dash_layer.active || self.deferred_clip.is_active() {
            if self.dash_layer.active {
                self.surface.ensure_bg();
                self.dash_layer.flush(&mut self.surface, self.state.clip.as_deref());
            }
            if self.deferred_clip.is_active() {
                self.surface.ensure_bg();
                flush_clip_pending_fill(&mut self.deferred_clip, self.state.clip.as_deref(), &mut self.surface);
            }
        }
                            if self.ensure_active_font(resources) {
                                if let Some(cached) = self.active_font.take() {
                                    self.render_glyph_run(&cached.2, &data[pos + 1..p], resources);
                                    self.active_font = Some(cached);
                                }
                            }
                            pos = p_op + 2;
                            continue;
                        }
                    }
                }
                if let Some(p_after_str) = fast_read_string_into(data, pos, &mut self.str_scratch) {
                    let p_op = skip_ws_comments(data, p_after_str);
                    if p_op + 2 <= len
                        && data[p_op] == b'T'
                        && data[p_op + 1] == b'j'
                        && (p_op + 2 == len
                            || is_whitespace(data[p_op + 2])
                            || is_delimiter(data[p_op + 2]))
                    {
                        if let Some(ref mut sp) = self.spec {
                            sp.read_before_write |= (1 | 4 | 8) & !sp.written;
                        }
                        if self.dash_layer.active || self.deferred_clip.is_active() {
                            if self.dash_layer.active {
                                self.surface.ensure_bg();
                                self.dash_layer.flush(&mut self.surface, self.state.clip.as_deref());
                            }
                            if self.deferred_clip.is_active() {
                                self.surface.ensure_bg();
                                flush_clip_pending_fill(&mut self.deferred_clip, self.state.clip.as_deref(), &mut self.surface);
                            }
                        }
                        if self.ensure_active_font(resources) {
                            if let Some(cached) = self.active_font.take() {
                                let tmp = std::mem::take(&mut self.str_scratch);
                                self.render_glyph_run(&cached.2, &tmp, resources);
                                self.str_scratch = tmp;
                                self.active_font = Some(cached);
                            }
                        }
                        pos = p_op + 2;
                        continue;
                    }
                }
            }

            // 3) `[ (str) num ... ] TJ` (zero `PdfObj::Array` / `PdfObj::Str` allocation!)
            if b == b'[' && operands.is_empty() && n_nums == 0 {
                if let Some(p_end_arr) = fast_find_simple_tj_end(data, pos) {
                    let p_op = skip_ws_comments(data, p_end_arr);
                    if p_op + 2 <= len
                        && data[p_op] == b'T'
                        && data[p_op + 1] == b'J'
                        && (p_op + 2 == len
                            || is_whitespace(data[p_op + 2])
                            || is_delimiter(data[p_op + 2]))
                    {
                        if let Some(ref mut sp) = self.spec {
                            sp.read_before_write |= (1 | 4 | 8) & !sp.written;
                        }
                        if self.dash_layer.active || self.deferred_clip.is_active() {
                            if self.dash_layer.active {
                                self.surface.ensure_bg();
                                self.dash_layer.flush(&mut self.surface, self.state.clip.as_deref());
                            }
                            if self.deferred_clip.is_active() {
                                self.surface.ensure_bg();
                                flush_clip_pending_fill(&mut self.deferred_clip, self.state.clip.as_deref(), &mut self.surface);
                            }
                        }
                        let cached = if self.ensure_active_font(resources) {
                            self.active_font.take()
                        } else {
                            None
                        };
                        let vertical = cached.as_ref().map(|c| c.2.is_vertical()).unwrap_or(false);
                        let fs = self.state.text.font_size;
                        let hs = self.state.text.h_scale / 100.0;
                        let mut ap = pos + 1;
                        while ap < p_end_arr - 1 {
                            ap = skip_ws_comments(data, ap);
                            if ap >= p_end_arr - 1 {
                                break;
                            }
                            let ab = data[ap];
                            if ab == b'(' {
                                // Fast zero-copy plain `(...)` inside `[...] TJ`!
                                let mut pe = ap + 1;
                                let mut plain = true;
                                while pe < p_end_arr - 1 {
                                    let c = unsafe { *data.as_ptr().add(pe) };
                                    if c == b')' {
                                        break;
                                    }
                                    if c == b'\\' || c == b'(' || c == b'\r' {
                                        plain = false;
                                        break;
                                    }
                                    pe += 1;
                                }
                                if plain && pe < p_end_arr - 1 {
                                    if let Some(ref c) = cached {
                                        self.render_glyph_run(&c.2, &data[ap + 1..pe], resources);
                                    }
                                    ap = pe + 1;
                                    continue;
                                }
                                if let Some(next_p) =
                                    fast_read_string_into(data, ap, &mut self.str_scratch)
                                {
                                    if let Some(ref c) = cached {
                                        let tmp = std::mem::take(&mut self.str_scratch);
                                        self.render_glyph_run(&c.2, &tmp, resources);
                                        self.str_scratch = tmp;
                                    }
                                    ap = next_p;
                                    continue;
                                }
                            } else if ab == b'<' {
                                if let Some(next_p) =
                                    fast_read_string_into(data, ap, &mut self.str_scratch)
                                {
                                    if let Some(ref c) = cached {
                                        let tmp = std::mem::take(&mut self.str_scratch);
                                        self.render_glyph_run(&c.2, &tmp, resources);
                                        self.str_scratch = tmp;
                                    }
                                    ap = next_p;
                                    continue;
                                }
                            } else if ab.is_ascii_digit() || ab == b'.' || ab == b'+' || ab == b'-' {
                                let (adj, next_p, ok) = fast_parse_number(data, ap);
                                if ok {
                                    let delta = -adj / 1000.0 * fs;
                                    let m = if vertical {
                                        Matrix([1.0, 0.0, 0.0, 1.0, 0.0, delta])
                                    } else {
                                        Matrix([1.0, 0.0, 0.0, 1.0, delta * hs, 0.0])
                                    };
                                    self.state.text.text_matrix =
                                        self.state.text.text_matrix.concat(m);
                                    ap = next_p;
                                    continue;
                                }
                            }
                            ap += 1;
                        }
                        if cached.is_some() {
                            self.active_font = cached;
                        }
                        pos = p_op + 2;
                        continue;
                    }
                }
            }

            // Delimiter token (`/Name`, `(str)`, `<hex>`, `[array]`, `<<dict>>`, etc.) via standard Lexer
            flush_nums_to_objs(&nums, &mut n_nums, &mut operands);
            let mut lex = Lexer::new(data, pos);
            if let Some(tok) = next_content_token(&mut lex) {
                pos = lex.pos;
                match tok {
                    ContentToken::Obj(o) => {
                        if operands.len() < 64 {
                            operands.push(o);
                        }
                    }
                    ContentToken::InlineImage { dict, data: img_data } => {
                        operands.clear();
                        if self.hidden_depth == 0 {
                            self.flush_pending_clip_fill();
                            self.draw_inline_image(&dict, &img_data, resources);
                        }
                    }
                    ContentToken::Op(op) => {
                        self.dispatch_op(op, &operands, resources);
                        operands.clear();
                    }
                }
            } else {
                break;
            }
        }
        // Sub-slice serial execution MUST NOT flush `deferred_clip`, `dash_layer`, or `fill_batch`
        // across chunk/wave boundaries (callers flush at stream/scope end or before parallel batches).
        Ok(())
    }

    /// Zero-copy parallel chunked stream executor!
    /// Aligns chunk boundaries with ~150-byte prefix copies onto safe paint (`f`/`S`/`ET`) or subpath (`h`/`re`) cuts,
    /// eliminating the 515 MB contiguous copy AND `find_safe_paint_cut` 32 MB serial scans!
    pub fn execute_stream_chunks(&mut self, chunks: &mut Vec<Vec<u8>>, resources: &PdfObj) -> Result<()> {
        let mut wave_st = WaveExecState::new();
        let mut recycle = Vec::new();
        self.execute_wave_chunks(chunks, &mut recycle, true, &mut wave_st, resources)
    }

    /// Persistent wave-pipelined chunk executor: executes a wave of decoded chunks while reusing
    /// `wave_st.layer_pool` across waves, carrying tiny partial operators (`tail_buf`) and any
    /// cross-wave open giant pure-path chunks (`carry_pure`) with ZERO extra RAM overhead!
    fn execute_wave_chunks(
        &mut self,
        chunks: &mut Vec<Vec<u8>>,
        recycle_bin: &mut Vec<Vec<u8>>,
        is_final: bool,
        wave_st: &mut WaveExecState,
        resources: &PdfObj,
    ) -> Result<()> {
        self.active_font = None;
        let n_threads = crate::pool::num_threads();

        // Take any carried pure-path chunks and partial tail from the previous wave
        let mut prev_carry = std::mem::take(&mut wave_st.carry_pure);
        let mut bridge: Vec<u8> = Vec::new();
        let mut first_start = 0usize;

        if !wave_st.tail_buf.is_empty() {
            bridge = std::mem::take(&mut wave_st.tail_buf);
            if !chunks.is_empty() && !chunks[0].is_empty() {
                let next = &chunks[0];
                let lim16 = next.len().min(16 * 1024);
                let cut = find_safe_paint_cut(next, 0, lim16)
                    .or_else(|| find_subpath_end_cut(next, 0, lim16))
                    .or_else(|| {
                        let lim256 = next.len().min(256 * 1024);
                        find_safe_paint_cut(next, 0, lim256)
                            .or_else(|| find_subpath_end_cut(next, 0, lim256))
                    });
                if let Some(c) = cut {
                    bridge.extend_from_slice(&next[..c]);
                    first_start = c;
                } else {
                    bridge.extend_from_slice(next);
                    first_start = next.len();
                }
            }
        }

        // 1) Parallel zero-copy boundary alignment across `chunks[0..m]`!
        let m = chunks.len();
        let cut_offsets: Vec<std::sync::atomic::AtomicUsize> = (0..m)
            .map(|_| std::sync::atomic::AtomicUsize::new(usize::MAX))
            .collect();
        if m >= 2 {
            let chunks_ref: &[Vec<u8>] = chunks;
            crate::pool::parallel_for(m - 1, |ci| {
                let next = &chunks_ref[ci + 1];
                if next.is_empty() {
                    cut_offsets[ci].store(0, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let lim16 = next.len().min(16 * 1024);
                let c = find_safe_paint_cut(next, 0, lim16)
                    .or_else(|| find_subpath_end_cut(next, 0, lim16))
                    .or_else(|| {
                        let lim256 = next.len().min(256 * 1024);
                        find_safe_paint_cut(next, 0, lim256)
                            .or_else(|| find_subpath_end_cut(next, 0, lim256))
                    });
                if let Some(v) = c {
                    cut_offsets[ci].store(v, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }

        let mut starts = vec![0usize; m];
        if m > 0 {
            starts[0] = first_start;
        }
        let mut merged_mask = vec![false; m];
        for ci in 0..m.saturating_sub(1) {
            let cut = cut_offsets[ci].load(std::sync::atomic::Ordering::Relaxed);
            if cut != usize::MAX && cut <= chunks[ci + 1].len() {
                let mut target = ci;
                while target > 0 && merged_mask[target] {
                    target -= 1;
                }
                if target == 0 && starts[0] == chunks[0].len() && !bridge.is_empty() {
                    bridge.extend_from_slice(&chunks[ci + 1][..cut]);
                } else {
                    let (left, right) = chunks.split_at_mut(ci + 1);
                    left[target].extend_from_slice(&right[0][..cut]);
                }
                starts[ci + 1] = cut;
            } else {
                let mut target = ci;
                while target > 0 && merged_mask[target] {
                    target -= 1;
                }
                if target == 0 && starts[0] == chunks[0].len() && !bridge.is_empty() {
                    bridge.extend_from_slice(&chunks[ci + 1][starts[ci + 1]..]);
                } else {
                    let (left, right) = chunks.split_at_mut(ci + 1);
                    left[target].extend_from_slice(&right[0][starts[ci + 1]..]);
                }
                starts[ci + 1] = chunks[ci + 1].len();
                merged_mask[ci + 1] = true;
            }
        }

        // Collect non-empty slices: `prev_carry` + `bridge` + `chunks`
        let mut raw_segs: Vec<&[u8]> = Vec::with_capacity(prev_carry.len() + m + 2);
        for pc in &prev_carry {
            if !pc.is_empty() {
                raw_segs.push(pc.as_slice());
            }
        }
        if !bridge.is_empty() {
            raw_segs.push(bridge.as_slice());
        }
        for (c, &s) in chunks.iter().zip(starts.iter()) {
            if s < c.len() {
                raw_segs.push(&c[s..]);
            }
        }
        if raw_segs.is_empty() {
            recycle_bin.extend(prev_carry.drain(..));
            return Ok(());
        }

        // If `!is_final`, trim the tiny trailing partial command after the last safe cut into `wave_st.tail_buf`
        if !is_final {
            if let Some(last) = raw_segs.pop() {
                let search_from = last.len().saturating_sub(256 * 1024);
                let cut_opt = rfind_safe_paint_cut(&last[search_from..])
                    .or_else(|| rfind_subpath_end_cut(&last[search_from..], last.len() - search_from))
                    .map(|rel| search_from + rel);
                if let Some(cut) = cut_opt {
                    if cut > 0 {
                        raw_segs.push(&last[..cut]);
                    }
                    if cut < last.len() {
                        wave_st.tail_buf.extend_from_slice(&last[cut..]);
                    }
                } else {
                    wave_st.tail_buf.extend_from_slice(last);
                }
            }
        }
        if raw_segs.is_empty() {
            recycle_bin.extend(prev_carry.drain(..));
            return Ok(());
        }

        if n_threads < 2
            || self.form_depth != 0
            || self.hidden_depth != 0
            || !self.surface.isolated
            || self.surface.knockout
            || self.surface.width * self.surface.height > 4_000_000
        {
            for seg in raw_segs {
                self.execute_stream_serial(seg, resources)?;
            }
            recycle_bin.extend(prev_carry.drain(..));
            self.active_font = None;
            return Ok(());
        }

        // Subdivide large non-open-path chunks (> 5 MB) into ~3.2 MB pieces in parallel
        // so heterogeneous P+E cores stay 100% balanced even across mixed building/text chunks!
        let sub_cuts: Vec<std::sync::Mutex<Vec<usize>>> = (0..raw_segs.len())
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        {
            let raw_ref = &raw_segs;
            crate::pool::parallel_for(raw_segs.len(), |ri| {
                let s = raw_ref[ri];
                if s.len() <= 2_200_000 {
                    return;
                }
                if s[..128].iter().all(|&b| is_pure_path_byte(b)) {
                    return;
                }
                let pieces = (s.len() / 1_500_000).max(2);
                let step = s.len() / pieces;
                let mut v = Vec::new();
                let mut last = 0usize;
                for p in 1..pieces {
                    let approx = p * step;
                    if approx <= last + 512 * 1024 {
                        continue;
                    }
                    let lim = (approx + 64 * 1024).min(s.len());
                    if let Some(c) = find_safe_paint_cut(s, approx, lim) {
                        if c > last + 512 * 1024 && c + 64 * 1024 < s.len() {
                            v.push(c);
                            last = c;
                        }
                    }
                }
                if !v.is_empty() {
                    *sub_cuts[ri].lock().unwrap() = v;
                }
            });
        }
        let mut segs: Vec<&[u8]> = Vec::with_capacity(raw_segs.len() * 2);
        for (s, mc) in raw_segs.into_iter().zip(sub_cuts.into_iter()) {
            let cs = mc.into_inner().unwrap();
            if cs.is_empty() {
                segs.push(s);
            } else {
                let mut prev = 0usize;
                for c in cs {
                    segs.push(&s[prev..c]);
                    prev = c;
                }
                if prev < s.len() {
                    segs.push(&s[prev..]);
                }
            }
        }

        // On the final wave, split the very last segment near its tail so a tiny witness block
        // doesn't serialize a whole chunk!
        if is_final {
            if let Some(&last_seg) = segs.last() {
                if last_seg.len() > 2 * 1024 * 1024 {
                    let near_tail = last_seg.len() - 512 * 1024;
                    if let Some(c) = find_safe_paint_cut(last_seg, near_tail, last_seg.len() - 64 * 1024) {
                        if c > 512 * 1024 && c < last_seg.len() {
                            segs.pop();
                            segs.push(&last_seg[..c]);
                            segs.push(&last_seg[c..]);
                        }
                    }
                }
            }
        }

        // Pre-warm fonts in `resources` ONCE across all waves!
        if !wave_st.fonts_warmed {
            wave_st.fonts_warmed = true;
            if let Some(fdict_raw) = resources.dict_get(b"Font") {
                if let Ok(fdict) = self.doc.resolve(fdict_raw) {
                    if let Some(entries) = fdict.as_dict() {
                        for (_, v) in entries.iter().take(256) {
                            if let Some((obj_num, _)) = v.as_ref() {
                                if !self.cache.fonts.contains_key(&obj_num) {
                                    if let Ok(f) = PdfFont::from_obj(self.doc, v) {
                                        self.cache.fonts.insert(obj_num, Arc::new(f));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let w = self.surface.width;
        let h = self.surface.height;
        let total_px = w * h;
        // Match wave width + bridge (`28` on 10 cores) so every wave executes in ONE single speculative batch!
        let batch_cap = (n_threads * 2 + 8).clamp(20, 28);
        let layer_pool = &mut wave_st.layer_pool;

        let is_pure_path_head = |s: &[u8]| -> bool {
            s.len() >= 128 && s[..128].iter().all(|&b| is_pure_path_byte(b))
        };
        let is_pure_path_tail = |s: &[u8]| -> bool {
            s.len() >= 512 * 1024 && s[s.len() - 256..].iter().all(|&b| is_pure_path_byte(b))
        };

        let mut carry_out_slices: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < segs.len() {

            // Mixed segment with non-path prefix + giant pure-path tail: split cleanly!
            if !is_pure_path_head(segs[idx]) && is_pure_path_tail(segs[idx]) {
                if let Some(p_start) = rfind_pure_path_tail_start(segs[idx]) {
                    let s = segs[idx];
                    if p_start > 0 && s.len() - p_start >= 1024 {
                        let prefix = &s[..p_start];
                        let tail = &s[p_start..];
                        let piece = (prefix.len() / n_threads).clamp(256 * 1024, 2 * 1024 * 1024);
                        let mut repl = subdivide_slice_for_parallel(prefix, piece);
                        repl.push(tail);
                        segs.splice(idx..=idx, repl);
                        continue;
                    }
                }
            }

            // Fast multi-chunk direct stroke for giant paths spanning 1+ chunks (pooled, zero-`PathOp`!)
            if is_pure_path_head(segs[idx]) {
                match self.try_parallel_path_chunks_stroke(&segs[idx..]) {
                    MultiPathOutcome::Stroked(consumed_segs, trailing_opt) => {
                        if let Some(tr) = trailing_opt {
                            let trimmed = tr.trim_ascii_start();
                            if !trimmed.is_empty() {
                                let last_i = idx + consumed_segs - 1;
                                if !is_pure_path_head(trimmed) && trimmed.len() > 768 * 1024 {
                                    let piece = (trimmed.len() / n_threads).clamp(256 * 1024, 2 * 1024 * 1024);
                                    let repl = subdivide_slice_for_parallel(trimmed, piece);
                                    segs.splice(last_i..=last_i, repl);
                                } else {
                                    segs[last_i] = trimmed;
                                }
                                idx = last_i;
                                continue;
                            }
                        }
                        idx += consumed_segs;
                        continue;
                    }
                    MultiPathOutcome::OpenPureToEnd if !is_final => {
                        // Entire remainder `segs[idx..]` is an open giant pure path continuing into the next wave!
                        // Defer it untouched so Wave `w+1` strokes or fills ALL chunks together with 0 assumptions!
                        for &s in &segs[idx..] {
                            carry_out_slices.push((s.as_ptr() as usize, s.len()));
                        }
                        break;
                    }
                    MultiPathOutcome::NotStroke(n_pure) if n_pure >= 1 => {
                        // Giant non-stroked pure path (e.g. `f` or `W n` clip): run its `n_pure`
                        // pure chunks serially ONCE without O(N^2) re-scanning on each chunk!
                        let take = n_pure.min(segs.len() - idx);
                        for k in 0..take {
                            self.execute_stream_serial(segs[idx + k], resources)?;
                        }
                        idx += take;
                        continue;
                    }
                    _ => {}
                }
            }

            // If a huge segment starts with a short impure prefix (e.g. page setup / underlay figures +
            // clipping before millions of pure objects), split off ONLY the short impure head so the
            // remaining multi-megabyte body executes in parallel across all cores!
            if !is_pure_path_head(segs[idx])
                && is_spec_head_impure(segs[idx])
                && segs[idx].len() > 256 * 1024
            {
                let s = segs[idx];
                let mut probe = 4096usize.min(s.len());
                let mut split_at = None;
                while probe < s.len().min(128 * 1024) {
                    let lim = (probe + 16 * 1024).min(s.len());
                    if let Some(c) = find_safe_paint_cut(s, probe, lim) {
                        if c < s.len() - 64 * 1024 && !is_spec_head_impure(&s[c..]) {
                            split_at = Some(c);
                            break;
                        }
                        probe = (c + 2048).max(probe * 2);
                    } else {
                        probe *= 2;
                    }
                }
                if let Some(c) = split_at {
                    let head = &s[..c];
                    let tail = &s[c..];
                    segs.splice(idx..=idx, [head, tail]);
                    self.execute_stream_serial(segs[idx], resources)?;
                    idx += 1;
                    continue;
                }
            }

            // Can we launch a zero-prescan Speculative Parallel Batch here?
            let base_ok = self.path.is_empty()
                && self.pending_clip.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.state.fill_pattern.is_none()
                && self.state.stroke_pattern.is_none()
                && self.state.fill_alpha >= 0.9999
                && self.state.stroke_alpha >= 0.9999
                && !is_pure_path_head(segs[idx])
                && !is_pure_path_tail(segs[idx])
                && !is_spec_head_impure(segs[idx]);

            // Collect up to `batch_cap` candidate segments (stopping before any giant path chunk!)
            let mut end_run = idx;
            if base_ok {
                while end_run < segs.len()
                    && (end_run - idx) < batch_cap
                    && !is_pure_path_head(segs[end_run])
                    && !is_pure_path_tail(segs[end_run])
                {
                    end_run += 1;
                }
            }
            let run_len = end_run - idx;
            // If we have fewer chunks than `batch_cap` (e.g. 10 chunks on 8P+2E cores totaling >= 8 MB),
            // dynamically subdivide the large segments so P-cores take 2 pieces and E-cores never stall the tail!
            let run_bytes: usize = segs[idx..end_run].iter().map(|s| s.len()).sum();
            let want_split = base_ok
                && ((run_len >= 1 && run_len < n_threads && run_bytes >= 1024 * 1024)
                    || (run_len >= n_threads && run_len < batch_cap && run_bytes >= 8 * 1024 * 1024));
            if want_split {
                let target_cnt = if run_bytes >= 8 * 1024 * 1024 { batch_cap } else { n_threads };
                let target_piece = (run_bytes / target_cnt).clamp(256 * 1024, 2 * 1024 * 1024);
                let mut expanded: Vec<&[u8]> = Vec::with_capacity(target_cnt + 4);
                let mut did_split = false;
                for &s in &segs[idx..end_run] {
                    if s.len() > target_piece * 3 / 2 {
                        let parts = subdivide_slice_for_parallel(s, target_piece);
                        if parts.len() > 1 {
                            did_split = true;
                        }
                        expanded.extend(parts);
                    } else {
                        expanded.push(s);
                    }
                }
                if did_split {
                    segs.splice(idx..end_run, expanded);
                    continue;
                }
            }
            if run_len < 2 || run_bytes < 64 * 1024 {
                self.execute_stream_serial(segs[idx], resources)?;
                idx += 1;
                continue;
            }

            if !self.fill_batch.is_empty() {
                self.flush_fill_batch();
            }
            self.ensure_clip_materialized();
            if self.deferred_clip.is_active() {
                self.surface.ensure_bg();
                flush_clip_pending_fill(
                    &mut self.deferred_clip,
                    self.state.clip.as_deref(),
                    &mut self.surface,
                );
            }
            if self.dash_layer.active && !self.dash_layer.is_disk_mask {
                self.surface.ensure_bg();
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            while layer_pool.len() < run_len {
                layer_pool.push((Vec::new(), h, 0));
            }
            let disk_pool = &mut wave_st.disk_pool;
            while disk_pool.len() < run_len {
                disk_pool.push((Vec::new(), [usize::MAX, usize::MAX, 0, 0]));
            }

            // Predict entry states in ~1 µs per segment by scanning ONLY the last 2 KB of each segment!
            let mut pred_states = Vec::with_capacity(run_len);
            let mut cur_pred = self.state.clone();
            for k in 0..run_len {
                pred_states.push(cur_pred.clone());
                predict_tail_state(segs[idx + k], &mut cur_pred);
            }

            let base_ctm = self.base_ctm;
            let page_inv = self.page_inv;
            let doc_ref = self.doc;
            let shared_fonts = self.cache.fonts.clone();
            let states_ref = &pred_states;

            struct WorkerOut {
                buf: Vec<[f32; 4]>,
                dirty_y0: usize,
                dirty_y1: usize,
                disk_bits: Vec<u64>,
                disk_bbox: [usize; 4],
                /// `Some((rgb, bbox))` when this chunk wrote ONLY to its 8×8 subpixel union bitmask
                /// (`sub.surface` untouched), allowing exact lossless cross-chunk `|=` merging!
                pure_disk: Option<([f32; 3], [usize; 4])>,
                valid_pure: bool,
                read_before_write: u8,
                written: u8,
                exit_state: GraphicsState,
            }
            let active_in: Vec<std::sync::Mutex<(Vec<[f32; 4]>, usize, usize)>> = (0..run_len)
                .map(|k| std::sync::Mutex::new(std::mem::take(&mut layer_pool[k])))
                .collect();
            let active_disk_in: Vec<std::sync::Mutex<(Vec<u64>, [usize; 4])>> = (0..run_len)
                .map(|k| std::sync::Mutex::new(std::mem::take(&mut disk_pool[k])))
                .collect();
            let active_out: Vec<std::sync::Mutex<Option<WorkerOut>>> =
                (0..run_len).map(|_| std::sync::Mutex::new(None)).collect();

            let run_segs = &segs[idx..end_run];
            // LPT scheduling: dispatch longest segments to P-cores first (keeps `outs[k]` in exact order!)
            let mut dispatch_order: Vec<usize> = (0..run_len).collect();
            dispatch_order.sort_unstable_by(|&a, &b| run_segs[b].len().cmp(&run_segs[a].len()));
            let order_ref = &dispatch_order;
            crate::pool::parallel_for(run_len, |oi| {
                let k = order_ref[oi];
                let (mut buf, py0, py1) = std::mem::take(&mut *active_in[k].lock().unwrap());
                if buf.len() != total_px {
                    buf = vec![[0.0, 0.0, 0.0, 0.0]; total_px];
                } else if py0 < py1 {
                    let y0 = py0.min(h);
                    let y1 = py1.min(h);
                    if y0 < y1 {
                        buf[y0 * w..y1 * w].fill([0.0, 0.0, 0.0, 0.0]);
                    }
                }
                let (mut d_bits, d_prev_bb) =
                    std::mem::take(&mut *active_disk_in[k].lock().unwrap());
                if d_bits.len() == total_px && d_prev_bb[1] < d_prev_bb[3] {
                    let y0 = d_prev_bb[1].min(h);
                    let y1 = d_prev_bb[3].min(h);
                    if y0 < y1 {
                        d_bits[y0 * w..y1 * w].fill(0u64);
                    }
                }
                let mut local_cache = RenderCache {
                    fonts: shared_fonts.clone(),
                    ..RenderCache::default()
                };
                let mut dash_layer = DeferredDashLayer::new();
                dash_layer.disk_bits = d_bits;
                let mut sub = Interpreter {
                    doc: doc_ref,
                    cache: &mut local_cache,
                    surface: Surface {
                        width: w,
                        height: h,
                        pixels: buf,
                        rgb8: None,
                        initial_backdrop: None,
                        group_shape: None,
                        group_alpha: None,
                        isolated: true,
                        knockout: false,
                        pending_bg: None,
                        premul: true,
                        dirty_y0: h,
                        dirty_y1: 0,
                    },
                    base_ctm,
                    page_inv,
                    state: states_ref[k].clone(),
                    stack: Vec::with_capacity(8),
                    path: Path::new(),
                    pending_clip: None,
                    text_clip_path: Path::new(),
                    form_depth: 1,
                    active_forms: Vec::new(),
                    total_form_calls: 0,
                    nested_form_calls: 0,
                    active_patterns: Vec::new(),
                    screen_scale: 1.0,
                    hairline_scale: 1.0,
                    oc_stack: Vec::new(),
                    hidden_depth: 0,
                    bx_depth: 0,
                    deferred_clip: DeferredClipFill::new(),
                    clip_scratch: ClipScratch::new(),
                    dash_layer,
                    substrip_layer: SubstripImageLayer::default(),
                    in_type3_d1: false,
                    active_font: None,
                    flat_scratch: Vec::with_capacity(8),
                    gs_opacity_locked: false,
                    str_scratch: Vec::with_capacity(128),
                    stroke_pool: Vec::new(),
                    fill_batch: Vec::new(),
                    pending_glyphs: Vec::new(),
                    pending_glyph_idx: FxHashMap::default(),
                    text_ko_items: Vec::new(),
                    spec: Some(SpecGuard::default()),
                };
                let ok_exec = sub.execute_stream_serial(run_segs[k], resources).is_ok();
                if !sub.fill_batch.is_empty() {
                    sub.flush_fill_batch();
                }
                if sub.substrip_layer.active {
                    sub.substrip_layer.flush(&mut sub.surface);
                }
                if sub.deferred_clip.is_active() {
                    sub.surface.ensure_bg();
                    flush_clip_pending_fill(
                        &mut sub.deferred_clip,
                        sub.state.clip.as_deref(),
                        &mut sub.surface,
                    );
                }
                let sp = sub.spec.unwrap_or_default();
                let valid_pure = ok_exec
                    && !sp.aborted
                    && sp.bt_depth == 0
                    && sub.stack.is_empty()
                    && sub.path.is_empty()
                    && sub.pending_clip.is_none();
                let is_pure_disk = valid_pure
                    && sub.dash_layer.active
                    && sub.dash_layer.is_disk_mask
                    && sub.surface.dirty_y0 >= sub.surface.dirty_y1
                    && sub.dash_layer.bbox[0] < sub.dash_layer.bbox[2]
                    && sub.dash_layer.bbox[1] < sub.dash_layer.bbox[3];
                let pure_disk = if is_pure_disk {
                    Some((sub.dash_layer.rgb, sub.dash_layer.bbox))
                } else {
                    if sub.dash_layer.active {
                        sub.surface.ensure_bg();
                        sub.dash_layer
                            .flush(&mut sub.surface, sub.state.clip.as_deref());
                    }
                    None
                };
                let disk_bbox = if is_pure_disk {
                    sub.dash_layer.bbox
                } else {
                    [usize::MAX, usize::MAX, 0, 0]
                };
                *active_out[k].lock().unwrap() = Some(WorkerOut {
                    buf: sub.surface.pixels,
                    dirty_y0: sub.surface.dirty_y0,
                    dirty_y1: sub.surface.dirty_y1,
                    disk_bits: sub.dash_layer.disk_bits,
                    disk_bbox,
                    pure_disk,
                    valid_pure,
                    read_before_write: sp.read_before_write,
                    written: sp.written,
                    exit_state: sub.state,
                });
            });

            // Validate speculative results in exact sequential order (`0..run_len`)!
            let mut outs: Vec<WorkerOut> = active_out
                .into_iter()
                .map(|m| m.into_inner().unwrap().unwrap())
                .collect();
            let mut valid_len = 0usize;
            let mut cur_state = self.state.clone();
            for k in 0..run_len {
                let wo = &outs[k];
                if !wo.valid_pure {
                    break;
                }
                let rbw = wo.read_before_write;
                let ps = &pred_states[k];
                let state_ok = ((rbw & 1) == 0 || ps.fill_color == cur_state.fill_color)
                    && ((rbw & 8) == 0 || cs_eq(&ps.fill_cs, &cur_state.fill_cs))
                    && ((rbw & 2) == 0 || ps.stroke_color == cur_state.stroke_color)
                    && ((rbw & 16) == 0 || cs_eq(&ps.stroke_cs, &cur_state.stroke_cs))
                    && ((rbw & 4) == 0
                        || (ps.text.font_name == cur_state.text.font_name
                            && (ps.text.font_size - cur_state.text.font_size).abs() < 1e-9))
                    && ((rbw & 32) == 0
                        || (ps.text.leading - cur_state.text.leading).abs() < 1e-9);
                if !state_ok {
                    break;
                }
                // `A3-CRIT-06`: commit ONLY state fields actually written by worker `k` (`wo.written`),
                // never clobbering `cur_state` with stale `pred_states[k]` values from untouched slots!
                let wr = wo.written;
                if (wr & 8) != 0 {
                    cur_state.fill_cs = wo.exit_state.fill_cs.clone();
                    cur_state.fill_pattern = wo.exit_state.fill_pattern.clone();
                }
                if (wr & 1) != 0 {
                    cur_state.fill_color = wo.exit_state.fill_color.clone();
                    cur_state.fill_pattern = wo.exit_state.fill_pattern.clone();
                }
                if (wr & 16) != 0 {
                    cur_state.stroke_cs = wo.exit_state.stroke_cs.clone();
                    cur_state.stroke_pattern = wo.exit_state.stroke_pattern.clone();
                }
                if (wr & 2) != 0 {
                    cur_state.stroke_color = wo.exit_state.stroke_color.clone();
                    cur_state.stroke_pattern = wo.exit_state.stroke_pattern.clone();
                }
                if (wr & 4) != 0 {
                    cur_state.text.font_name = wo.exit_state.text.font_name.clone();
                    cur_state.text.font_size = wo.exit_state.text.font_size;
                    cur_state.text.resolved_font = wo.exit_state.text.resolved_font.clone();
                }
                if (wr & 32) != 0 {
                    cur_state.text.leading = wo.exit_state.text.leading;
                }
                valid_len += 1;
            }

            // Always return ALL buffers + dirty bounds to `layer_pool` & `disk_pool`
            let mut pure_disks: Vec<Option<([f32; 3], [usize; 4])>> = Vec::with_capacity(run_len);
            for (k, wo) in outs.drain(..).enumerate() {
                layer_pool[k] = (wo.buf, wo.dirty_y0, wo.dirty_y1);
                disk_pool[k] = (wo.disk_bits, wo.disk_bbox);
                pure_disks.push(wo.pure_disk);
            }

            if valid_len > 0 {
                // Commit `0..valid_len` in exact painter's order, merging contiguous pure-disk runs
                // via lossless parallel 8×8 (`u64`) bitwise-OR into `self.dash_layer` (eliminating
                // cross-chunk `SrcOver` seams & `(1 - a)^N` edge bloat across 591 MB streams like `helipuerto`!)
                let mut pos = 0usize;
                while pos < valid_len {
                    if let Some((d_rgb, _)) = pure_disks[pos] {
                        let mut end_d = pos + 1;
                        while end_d < valid_len {
                            if let Some((nr, _)) = pure_disks[end_d] {
                                if (nr[0] - d_rgb[0]).abs() < 1e-5
                                    && (nr[1] - d_rgb[1]).abs() < 1e-5
                                    && (nr[2] - d_rgb[2]).abs() < 1e-5
                                {
                                    end_d += 1;
                                    continue;
                                }
                            }
                            break;
                        }
                        let same_self = self.dash_layer.active
                            && self.dash_layer.is_disk_mask
                            && (self.dash_layer.rgb[0] - d_rgb[0]).abs() < 1e-5
                            && (self.dash_layer.rgb[1] - d_rgb[1]).abs() < 1e-5
                            && (self.dash_layer.rgb[2] - d_rgb[2]).abs() < 1e-5;
                        if !same_self {
                            if self.dash_layer.active {
                                self.surface.ensure_bg();
                                self.dash_layer
                                    .flush(&mut self.surface, self.state.clip.as_deref());
                            }
                            if self.dash_layer.disk_bits.len() != total_px {
                                self.dash_layer.disk_bits.resize(total_px, 0u64);
                            }
                            self.dash_layer.active = true;
                            self.dash_layer.is_disk_mask = true;
                            self.dash_layer.rgb = d_rgb;
                            self.dash_layer.bbox = [usize::MAX, usize::MAX, 0, 0];
                        }
                        let mut ux0 = usize::MAX;
                        let mut uy0 = usize::MAX;
                        let mut ux1 = 0usize;
                        let mut uy1 = 0usize;
                        for k in pos..end_d {
                            if let Some((_, bb)) = pure_disks[k] {
                                if bb[0] < ux0 { ux0 = bb[0]; }
                                if bb[1] < uy0 { uy0 = bb[1]; }
                                if bb[2] > ux1 { ux1 = bb[2]; }
                                if bb[3] > uy1 { uy1 = bb[3]; }
                            }
                        }
                        if ux0 < ux1 && uy0 < uy1 {
                            if ux0 < self.dash_layer.bbox[0] { self.dash_layer.bbox[0] = ux0; }
                            if uy0 < self.dash_layer.bbox[1] { self.dash_layer.bbox[1] = uy0; }
                            if ux1 > self.dash_layer.bbox[2] { self.dash_layer.bbox[2] = ux1; }
                            if uy1 > self.dash_layer.bbox[3] { self.dash_layer.bbox[3] = uy1; }
                            let span_h = uy1 - uy0;
                            let rows_per = (span_h + n_threads - 1) / n_threads;
                            let n_bands = (span_h + rows_per - 1) / rows_per;
                            let dst_ptr = self.dash_layer.disk_bits.as_mut_ptr() as usize;
                            let d_slice = &disk_pool[pos..end_d];
                            crate::pool::parallel_for(n_bands, |tid| {
                                let r0 = uy0 + tid * rows_per;
                                let r1 = (r0 + rows_per).min(uy1);
                                for (src_bits, bb) in d_slice {
                                    let lo = r0.max(bb[1]);
                                    let hi = r1.min(bb[3]);
                                    if lo >= hi {
                                        continue;
                                    }
                                    let cx0 = bb[0];
                                    let cx1 = bb[2];
                                    for y in lo..hi {
                                        let row = y * w;
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (dst_ptr as *mut u64).add(row + cx0),
                                                cx1 - cx0,
                                            )
                                        };
                                        let src = &src_bits[row + cx0..row + cx1];
                                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                            *d |= s;
                                        }
                                    }
                                }
                            });
                        }
                        pos = end_d;
                        continue;
                    }
                    let mut end_s = pos + 1;
                    while end_s < valid_len && pure_disks[end_s].is_none() {
                        end_s += 1;
                    }
                    if self.dash_layer.active {
                        self.surface.ensure_bg();
                        self.dash_layer
                            .flush(&mut self.surface, self.state.clip.as_deref());
                    }
                    // Dirty-band parallel premultiplied compositing: each row ONLY visits layers touching it!
                    self.surface.ensure_bg();
                    let layers_slice = &layer_pool[pos..end_s];
                    let mut min_y = h;
                    let mut max_y = 0usize;
                    for &(_, dy0, dy1) in layers_slice {
                        if dy0 < dy1 {
                            if dy0 < min_y { min_y = dy0; }
                            if dy1 > max_y { max_y = dy1; }
                        }
                    }
                    let max_y = max_y.min(h);
                    if min_y < max_y {
                        let span_h = max_y - min_y;
                        let rows_per = (span_h + n_threads - 1) / n_threads;
                        let n_bands = (span_h + rows_per - 1) / rows_per;
                        if let Some(ref mut rgb8) = self.surface.rgb8 {
                            let dst_ptr = rgb8.as_mut_ptr() as usize;
                            crate::pool::parallel_for(n_bands, |tid| {
                                let r0 = min_y + tid * rows_per;
                                let r1 = (r0 + rows_per).min(max_y);
                                for &(ref layer, dy0, dy1) in layers_slice {
                                    let lo = r0.max(dy0);
                                    let hi = r1.min(dy1);
                                    if lo >= hi {
                                        continue;
                                    }
                                    let p0 = lo * w;
                                    let p1 = hi * w;
                                    let src = &layer[p0..p1];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_ptr as *mut u8).add(p0 * 3),
                                            (p1 - p0) * 3,
                                        )
                                    };
                                    for (i, &s) in src.iter().enumerate() {
                                        let a_s = s[3];
                                        if a_s <= 0.0 {
                                            continue;
                                        }
                                        let o = i * 3;
                                        if a_s >= 0.99999 {
                                            dst[o] = (s[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                            dst[o + 1] = (s[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                            dst[o + 2] = (s[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        } else {
                                            let inv = 1.0 - a_s;
                                            dst[o] = (dst[o] as f32 * inv + s[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                            dst[o + 1] = (dst[o + 1] as f32 * inv + s[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                            dst[o + 2] = (dst[o + 2] as f32 * inv + s[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                        }
                                    }
                                }
                            });
                        } else {
                            let dst_ptr = self.surface.pixels.as_mut_ptr() as usize;
                            self.surface.mark_dirty_rows(min_y, max_y);
                            crate::pool::parallel_for(n_bands, |tid| {
                                let r0 = min_y + tid * rows_per;
                                let r1 = (r0 + rows_per).min(max_y);
                                for &(ref layer, dy0, dy1) in layers_slice {
                                    let lo = r0.max(dy0);
                                    let hi = r1.min(dy1);
                                    if lo >= hi {
                                        continue;
                                    }
                                    let p0 = lo * w;
                                    let p1 = hi * w;
                                    let src = &layer[p0..p1];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_ptr as *mut [f32; 4]).add(p0),
                                            p1 - p0,
                                        )
                                    };
                                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                        let a_s = s[3];
                                        if a_s <= 0.0 {
                                            continue;
                                        }
                                        if a_s >= 0.99999 {
                                            *d = s;
                                        } else {
                                            let a_b = d[3];
                                            let a_r = a_b + a_s - a_b * a_s;
                                            let inv = 1.0 / a_r;
                                            let kb = a_b * (1.0 - a_s);
                                            d[0] = (kb * d[0] + s[0]) * inv;
                                            d[1] = (kb * d[1] + s[1]) * inv;
                                            d[2] = (kb * d[2] + s[2]) * inv;
                                            d[3] = a_r;
                                        }
                                    }
                                }
                            });
                        }
                    }
                    pos = end_s;
                }
                self.state = cur_state;
                idx += valid_len;
            } else {
                // First segment in batch was genuinely impure -> run serially!
                self.execute_stream_serial(segs[idx], resources)?;
                idx += 1;
            }
        }
        // Release borrows of `prev_carry`, `bridge`, and `chunks`, then zero-copy carry any open pure-path chunks!
        drop(segs);
        if !carry_out_slices.is_empty() {
            for (ptr, len) in carry_out_slices {
                if len == 0 {
                    continue;
                }
                let mut moved = false;
                for v in &mut prev_carry {
                    if !v.is_empty() && v.as_ptr() as usize == ptr && v.len() == len {
                        wave_st.carry_pure.push(std::mem::take(v));
                        moved = true;
                        break;
                    }
                }
                if !moved {
                    for v in chunks.iter_mut() {
                        if !v.is_empty() && v.as_ptr() as usize == ptr && v.len() == len {
                            wave_st.carry_pure.push(std::mem::take(v));
                            moved = true;
                            break;
                        }
                    }
                }
                if !moved {
                    let s = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                    wave_st.carry_pure.push(s.to_vec());
                }
            }
        }
        for v in prev_carry.drain(..) {
            if v.capacity() >= 256 * 1024 {
                recycle_bin.push(v);
            }
        }
        if is_final {
            self.flush_pending_clip_fill();
        }
        self.active_font = None;
        Ok(())
    }

    /// Direct zero-allocation parallel parse+stroke for a giant path spanning 1+ consecutive Flate chunks!
    /// Uses persistent `self.stroke_pool` buffers, skips `delta` allocation/reduction for hairline DDA,
    /// parses directly `&[u8] -> dda_hairline_segment` with ZERO `PathOp`/`Subpath` intermediates,
    /// and returns `(consumed_segs, trailing_after_s)` so trailing paths continue directly without `Vec<PathOp>`!
    fn try_parallel_path_chunks_stroke<'b>(
        &mut self,
        rem_segs: &[&'b [u8]],
    ) -> MultiPathOutcome<'b> {
        if rem_segs.is_empty()
            || self.pending_clip.is_some()
            || self.state.stroke_pattern.is_some()
            || self.hidden_depth != 0
        {
            return MultiPathOutcome::NotApplicable;
        }
        // Check if `rem_segs[0]` starts as pure path bytes (handle tiny bridge slices < 128 B too!)
        let is_pure_head_seg = |s: &[u8]| -> bool {
            if s.is_empty() {
                false
            } else if s.len() < 128 {
                s.iter().all(|&b| is_pure_path_byte(b))
            } else {
                s[..128].iter().all(|&b| is_pure_path_byte(b))
            }
        };
        let is_pure_ends_seg = |s: &[u8]| -> bool {
            if s.is_empty() {
                true
            } else if s.len() <= 256 {
                s.iter().all(|&b| is_pure_path_byte(b))
            } else {
                s[..128].iter().all(|&b| is_pure_path_byte(b))
                    && s[s.len() - 128..].iter().all(|&b| is_pure_path_byte(b))
            }
        };
        if !is_pure_head_seg(rem_segs[0]) {
            return MultiPathOutcome::NotApplicable;
        }
        // Bound `max_scan` in < 1 µs: stop at the FIRST chunk whose head OR tail isn't pure path bytes
        // (avoids scanning 250 MB of unrelated future chunks on every call!).
        let mut max_scan = 0usize;
        for seg in rem_segs.iter().take(64) {
            max_scan += 1;
            if !is_pure_ends_seg(seg) {
                break;
            }
        }
        // Parallel scan across `rem_segs[..max_scan]`, sub-chunking large segments (> 4 MB) across ALL cores!
        let mut scan_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(max_scan * 4);
        let n_scan_threads = crate::pool::num_threads().max(1);
        for (ci, seg) in rem_segs[..max_scan].iter().enumerate() {
            if seg.len() > 4 * 1024 * 1024 && max_scan < n_scan_threads {
                let parts = n_scan_threads;
                let step = (seg.len() + parts - 1) / parts;
                let mut s0 = 0usize;
                while s0 < seg.len() {
                    let s1 = (s0 + step).min(seg.len());
                    scan_tasks.push((ci, s0, s1));
                    s0 = s1;
                }
            } else {
                scan_tasks.push((ci, 0, seg.len()));
            }
        }
        let chunk_stops: Vec<std::sync::atomic::AtomicUsize> = (0..max_scan)
            .map(|ci| std::sync::atomic::AtomicUsize::new(rem_segs[ci].len()))
            .collect();
        let tasks_ref = &scan_tasks;
        crate::pool::parallel_for(scan_tasks.len(), |ti| {
            let (ci, s0, s1) = tasks_ref[ti];
            let seg = rem_segs[ci];
            let ptr = seg.as_ptr();
            let mut i = s0;
            let mut prev = if s0 > 0 { seg[s0 - 1] } else { 0u8 };
            // 8-byte unrolled branchless pure-path LUT + SWAR `'c'`-detector (4× faster than byte-by-byte!)
            while i + 8 <= s1 {
                unsafe {
                    let w = (ptr.add(i) as *const u64).read_unaligned();
                    let xc = w ^ 0x6363_6363_6363_6363u64;
                    let has_c = (xc.wrapping_sub(0x0101_0101_0101_0101) & !xc & 0x8080_8080_8080_8080) != 0;
                    let b0 = *ptr.add(i);
                    let b1 = *ptr.add(i + 1);
                    let b2 = *ptr.add(i + 2);
                    let b3 = *ptr.add(i + 3);
                    let b4 = *ptr.add(i + 4);
                    let b5 = *ptr.add(i + 5);
                    let b6 = *ptr.add(i + 6);
                    let b7 = *ptr.add(i + 7);
                    let ok = PURE_PATH_LUT[b0 as usize]
                        & PURE_PATH_LUT[b1 as usize]
                        & PURE_PATH_LUT[b2 as usize]
                        & PURE_PATH_LUT[b3 as usize]
                        & PURE_PATH_LUT[b4 as usize]
                        & PURE_PATH_LUT[b5 as usize]
                        & PURE_PATH_LUT[b6 as usize]
                        & PURE_PATH_LUT[b7 as usize];
                    if ok != 0 && !has_c && !(prev == b'c' && b0 == b'm') {
                        prev = b7;
                        i += 8;
                        continue;
                    }
                }
                for j in i..(i + 8) {
                    let b = seg[j];
                    if !is_pure_path_byte(b) || (prev == b'c' && b == b'm') {
                        chunk_stops[ci].fetch_min(j, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    prev = b;
                }
                i += 8;
            }
            while i < s1 {
                let b = seg[i];
                if !is_pure_path_byte(b) || (prev == b'c' && b == b'm') {
                    chunk_stops[ci].fetch_min(i, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                prev = b;
                i += 1;
            }
        });
        let mut pure_chunks: Vec<&'b [u8]> = Vec::new();
        let mut trailing_after_s: Option<&'b [u8]> = None;
        let mut consumed = 0usize;
        let mut saw_s = false;
        let mut total_pure_bytes = 0usize;
        for ci in 0..max_scan {
            let seg = rem_segs[ci];
            let stop_idx = chunk_stops[ci].load(std::sync::atomic::Ordering::Relaxed);
            if stop_idx == seg.len() {
                pure_chunks.push(seg);
                total_pure_bytes += seg.len();
                consumed += 1;
            } else if stop_idx < seg.len()
                && seg[stop_idx] == b'S'
                && (stop_idx + 1 == seg.len()
                    || is_whitespace(seg[stop_idx + 1])
                    || is_delimiter(seg[stop_idx + 1]))
            {
                if stop_idx > 0 {
                    pure_chunks.push(&seg[..stop_idx]);
                    total_pure_bytes += stop_idx;
                }
                if stop_idx + 1 < seg.len() {
                    trailing_after_s = Some(&seg[stop_idx + 1..]);
                }
                consumed += 1;
                saw_s = true;
                break;
            } else {
                if consumed >= 1 {
                    return MultiPathOutcome::NotStroke(consumed + 1);
                }
                return MultiPathOutcome::NotApplicable;
            }
        }
        if !saw_s {
            if consumed == rem_segs.len() && total_pure_bytes >= 512 * 1024 {
                return MultiPathOutcome::OpenPureToEnd;
            }
            if consumed >= 2 {
                return MultiPathOutcome::NotStroke(consumed);
            }
            return MultiPathOutcome::NotApplicable;
        }
        if pure_chunks.is_empty() || (consumed < 2 && total_pure_bytes < 512 * 1024) {
            return MultiPathOutcome::NotApplicable;
        }

        // Partition each pure chunk into ~1 MB sub-slices at `h`/`re` boundaries for 10-core work stealing!
        let mut sub_slices: Vec<(&[u8], bool)> = Vec::new();
        for (ci, &pc) in pure_chunks.iter().enumerate() {
            let mut cur = 0usize;
            while cur < pc.len() {
                if pc.len() - cur <= 1024 * 1024 {
                    sub_slices.push((&pc[cur..], ci > 0 || cur > 0));
                    break;
                }
                let approx = cur + 1024 * 1024;
                if let Some(c) = find_subpath_end_cut(pc, approx, pc.len()) {
                    sub_slices.push((&pc[cur..c], ci > 0 || cur > 0));
                    cur = c;
                } else {
                    sub_slices.push((&pc[cur..], ci > 0 || cur > 0));
                    break;
                }
            }
        }
        let k = sub_slices.len();
        let bbox = self.clip_bbox();
        let bx0 = bbox[0].min(self.surface.width);
        let by0 = bbox[1].min(self.surface.height);
        let bx1 = bbox[2].min(self.surface.width);
        let by1 = bbox[3].min(self.surface.height);
        if bx0 >= bx1 || by0 >= by1 {
            self.path.clear();
            return MultiPathOutcome::Stroked(consumed, trailing_after_s);
        }

        let bw = bx1 - bx0;
        let bh = by1 - by0;
        let stride = bw + 1;
        let buf_len = bh * stride;
        let scale = self.state.ctm.avg_scale();
        let lw_px = if self.state.line_width == 0.0 { 1.0 } else { (self.state.line_width * scale).max(1e-6) };
        let (_, duty) = dash_subpaths(
            &[],
            &self.state.dash_array,
            self.state.dash_phase,
            scale,
            self.state.line_cap,
            lw_px,
            None,
        );

        let ctm = self.state.ctm;
        let dash_array = &self.state.dash_array;
        let dash_phase = self.state.dash_phase;
        let line_cap = self.state.line_cap;
        let line_join = self.state.line_join;
        let miter_limit = self.state.miter_limit;
        let hairline_fast = dash_array.is_empty() && lw_px <= 0.35;
        let init0 = if self.path.has_cur {
            Some((self.path.cur_x, self.path.cur_y, self.path.start_x, self.path.start_y))
        } else {
            None
        };
        let prior_ops = &self.path.ops;
        let mut prior_cuts: Vec<usize> = Vec::new();
        if !prior_ops.is_empty() {
            prior_cuts.push(0);
            let mut cur = 0usize;
            while cur < prior_ops.len() {
                let mut be = (cur + 4096).min(prior_ops.len());
                while be < prior_ops.len() && !matches!(prior_ops[be], PathOp::MoveTo(_, _)) {
                    be += 1;
                }
                prior_cuts.push(be);
                cur = be;
            }
        }
        let n_prior_batches = prior_cuts.len().saturating_sub(1);
        let next_prior = std::sync::atomic::AtomicUsize::new(0);
        let prior_cuts_ref = &prior_cuts;
        let n_threads = crate::pool::num_threads();
        let work_bytes = total_pure_bytes + prior_ops.len() * 24;
        let ideal_workers = (work_bytes / 400_000).clamp(1, n_threads);
        let n_workers = ideal_workers.min(k.max(n_prior_batches).max(1));
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let slices_ref = &sub_slices;

        // Reuse persistent pooled `(area, delta)` buffers across calls (ZERO repeated `mmap`/`munmap`!)
        while self.stroke_pool.len() < n_workers {
            self.stroke_pool.push((Vec::new(), Vec::new()));
        }
        let partials: Vec<std::sync::Mutex<(Vec<f32>, Vec<f32>, bool)>> = (0..n_workers)
            .map(|wid| {
                let (a, d) = std::mem::take(&mut self.stroke_pool[wid]);
                std::sync::Mutex::new((a, d, false))
            })
            .collect();

        crate::pool::parallel_for(n_workers, |wid| {
            let (mut area, mut delta, _) = std::mem::take(&mut *partials[wid].lock().unwrap());
            if area.len() != buf_len {
                area = vec![0.0f32; buf_len];
            } else {
                area.fill(0.0);
            }
            let mut delta_used = false;
            let mut sub_scratch: Vec<Subpath> = Vec::with_capacity(64);
            let mut dash_scratch: Vec<Subpath> = Vec::with_capacity(64);
            loop {
                let pid = next_prior.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if pid >= n_prior_batches {
                    break;
                }
                accumulate_stroke_ops_batch(
                    &prior_ops[prior_cuts_ref[pid]..prior_cuts_ref[pid + 1]],
                    ctm, dash_array, dash_phase, scale, lw_px, line_cap, line_join, miter_limit,
                    bx0, by0, bw, bx1, by1, stride, &mut sub_scratch, &mut dash_scratch,
                    &mut area, &mut delta, &mut delta_used,
                );
            }
            loop {
                if failed.load(std::sync::atomic::Ordering::Relaxed) {
                    *partials[wid].lock().unwrap() = (area, delta, delta_used);
                    return;
                }
                let cid = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= k {
                    break;
                }
                let (chunk, req_m) = slices_ref[cid];
                let ok = if hairline_fast {
                    stream_parse_hairline_dda(
                        chunk,
                        req_m,
                        if cid == 0 { init0 } else { None },
                        ctm, lw_px, line_cap, line_join, miter_limit,
                        bx0, by0, bw, bx1, by1, stride,
                        &mut sub_scratch, &mut dash_scratch,
                        &mut area, &mut delta, &mut delta_used,
                    )
                } else {
                    parse_path_ops_chunk_batched(
                        chunk,
                        req_m,
                        if cid == 0 { init0 } else { None },
                        |batch| {
                            accumulate_stroke_ops_batch(
                                batch, ctm, dash_array, dash_phase, scale, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, &mut sub_scratch, &mut dash_scratch,
                                &mut area, &mut delta, &mut delta_used,
                            );
                        },
                    )
                };
                if !ok {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    *partials[wid].lock().unwrap() = (area, delta, delta_used);
                    return;
                }
            }
            *partials[wid].lock().unwrap() = (area, delta, delta_used);
        });

        let mut buffers = Vec::with_capacity(n_workers);
        for m in partials {
            buffers.push(m.into_inner().unwrap());
        }
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            for (wid, (a, d, _)) in buffers.into_iter().enumerate() {
                self.stroke_pool[wid] = (a, d);
            }
            return MultiPathOutcome::NotApplicable;
        }
        self.path.clear();
        if duty > 0.0 {
            if self.dash_layer.active {
                self.ensure_clip_materialized();
                self.dash_layer.flush(&mut self.surface, self.state.clip.as_deref());
            }
            self.flush_pending_clip_fill();
            self.ensure_clip_materialized();
            let rgb = self.state.stroke_rgb();
            if self.surface.rgb8.is_some()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.surface.isolated
                && !self.surface.knockout
            {
                reduce_and_blend_stroke_rgb8(
                    &mut self.surface,
                    &buffers,
                    bx0,
                    by0,
                    bx1,
                    by1,
                    rgb,
                    self.state.stroke_alpha * duty,
                    self.state.clip.as_deref(),
                );
            } else {
                let mask = reduce_stroke_buffers_to_mask(&buffers, bx0, by0, bx1, by1);
                fill_surface_solid(
                    &mut self.surface,
                    &mask,
                    rgb,
                    self.state.stroke_alpha * duty,
                    self.state.blend_mode,
                    self.state.clip.as_deref(),
                    self.state.soft_mask.as_deref(),
                );
            }
        }
        for (wid, (a, d, _)) in buffers.into_iter().enumerate() {
            self.stroke_pool[wid] = (a, d);
        }
        MultiPathOutcome::Stroked(consumed, trailing_after_s)
    }

    /// Blelloch-style parallel pure-segment content stream executor for giant streams (>= 16 MB).
    /// Partitions the stream at provably safe paint boundaries, verifies per-segment purity in parallel,
    /// renders contiguous pure runs onto local transparent surfaces across all 10 cores, and composites
    /// them in exact painter's order (associativity of Porter-Duff SrcOver!).
    fn execute_stream_parallel(&mut self, data: &[u8], resources: &PdfObj) -> Result<()> {
        let n_threads = crate::pool::num_threads();
        let target_segs = (n_threads * 4).min(data.len() / (2 * 1024 * 1024)).max(2);
        let seg_size = data.len() / target_segs;

        // 1) Find provably safe top-level paint boundaries in PARALLEL across all CPU cores!
        let n_probes = target_segs.saturating_sub(1);
        let probe_cuts: Vec<std::sync::atomic::AtomicUsize> = (0..n_probes)
            .map(|_| std::sync::atomic::AtomicUsize::new(usize::MAX))
            .collect();
        crate::pool::parallel_for(n_probes, |pi| {
            let approx = (pi + 1) * seg_size;
            let limit = (approx + 4 * 1024 * 1024).min(data.len());
            if let Some(c) = find_safe_paint_cut(data, approx, limit) {
                probe_cuts[pi].store(c, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let mut cuts = Vec::with_capacity(target_segs + 2);
        cuts.push(0usize);
        for pc in &probe_cuts {
            let c = pc.load(std::sync::atomic::Ordering::Relaxed);
            if c != usize::MAX && c > cuts.last().copied().unwrap_or(0) + 512 * 1024 && c + 64 * 1024 < data.len() {
                cuts.push(c);
            }
        }
        // Add an extra near-tail cut so a tiny trailing witness block (e.g. final 80 KB with `q W Q`)
        // doesn't force the entire final 15 MB segment into serial execution!
        if data.len() > 2 * 1024 * 1024 {
            let near_tail = data.len() - 512 * 1024;
            if near_tail > cuts.last().copied().unwrap_or(0) + 512 * 1024 {
                if let Some(c) = find_safe_paint_cut(data, near_tail, data.len() - 64 * 1024) {
                    if c > cuts.last().copied().unwrap_or(0) + 512 * 1024 {
                        cuts.push(c);
                    }
                }
            }
        }
        cuts.push(data.len());
        let n_segs = cuts.len() - 1;
        if n_segs < 2 {
            return self.execute_stream_serial(data, resources);
        }

        // 2) Classify purity & exit scalar state of all segments in parallel (~15ms for 515 MB!)
        // Segments > 32 MB contain a single giant multi-MB path/op (no paint cut found for >4 MB) and
        // execute via our 10-core parallel path parser, so skip slow single-thread scanning on them!
        let infos: Vec<std::sync::Mutex<Option<SegInfo>>> =
            (0..n_segs).map(|_| std::sync::Mutex::new(None)).collect();
        crate::pool::parallel_for(n_segs, |i| {
            let seg = &data[cuts[i]..cuts[i + 1]];
            let info = if seg.len() > 32 * 1024 * 1024 {
                SegInfo {
                    pure: false,
                    end_fill_cs: None,
                    end_fill_color: None,
                    end_stroke_cs: None,
                    end_stroke_color: None,
                    end_font: None,
                    end_leading: None,
                }
            } else {
                scan_segment_info(seg)
            };
            *infos[i].lock().unwrap() = Some(info);
        });
        let seg_infos: Vec<SegInfo> = infos
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();

        // Pre-warm all fonts in `resources` into `self.cache.fonts` so workers share `Arc<PdfFont>` lock-free!
        if let Some(fdict_raw) = resources.dict_get(b"Font") {
            if let Ok(fdict) = self.doc.resolve(fdict_raw) {
                if let Some(entries) = fdict.as_dict() {
                    for (_, v) in entries.iter().take(256) {
                        if let Some((obj_num, _)) = v.as_ref() {
                            if !self.cache.fonts.contains_key(&obj_num) {
                                if let Ok(f) = PdfFont::from_obj(self.doc, v) {
                                    self.cache.fonts.insert(obj_num, Arc::new(f));
                                }
                            }
                        }
                    }
                }
            }
        }

        let w = self.surface.width;
        let h = self.surface.height;
        let total_px = w * h;
        // Reusable worker layer buffers (allocated at most ONCE per worker slot across all batches!)
        // Match wave width + bridge (`28` on 10 cores) so every wave executes in ONE single speculative batch!
        let batch_cap = (n_threads * 2 + 8).clamp(20, 28);
        let mut layer_pool: Vec<Vec<[f32; 4]>> = Vec::with_capacity(batch_cap);

        // 3) Execute segments in exact order, parallelizing contiguous pure runs!
        let mut idx = 0usize;
        while idx < n_segs {
            let can_parallel_here = seg_infos[idx].pure
                && self.path.is_empty()
                && self.pending_clip.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.state.fill_pattern.is_none()
                && self.state.stroke_pattern.is_none()
                && self.state.fill_alpha >= 0.9999
                && self.state.stroke_alpha >= 0.9999;

            if !can_parallel_here {
                self.execute_stream_serial(&data[cuts[idx]..cuts[idx + 1]], resources)?;
                idx += 1;
                continue;
            }

            // Collect contiguous pure run `[idx..end_run)` (capped to `n_threads` to keep peak RAM & zeroing minimal!)
            let mut end_run = idx + 1;
            while end_run < n_segs
                && (end_run - idx) < n_threads
                && seg_infos[end_run].pure
            {
                end_run += 1;
            }
            let run_len = end_run - idx;
            if run_len < 2 {
                self.execute_stream_serial(&data[cuts[idx]..cuts[idx + 1]], resources)?;
                idx += 1;
                continue;
            }

            self.flush_pending_clip_fill();
            self.ensure_clip_materialized();

            // Reserve empty slots (each worker allocates & faults its own 16 MB buffer IN PARALLEL!)
            while layer_pool.len() < run_len {
                layer_pool.push(Vec::new());
            }

            // Propagate exact entry GraphicsState across `[idx..end_run)`
            let mut states = Vec::with_capacity(run_len + 1);
            states.push(self.state.clone());
            for k in 0..run_len {
                let mut next = states[k].clone();
                seg_infos[idx + k].apply_exit_state(&mut next);
                states.push(next);
            }

            let base_ctm = self.base_ctm;
            let page_inv = self.page_inv;
            let doc_ref = self.doc;
            let shared_fonts = self.cache.fonts.clone();
            let states_ref = &states;
            let cuts_ref = &cuts;

            let mut active_layers: Vec<std::sync::Mutex<Vec<[f32; 4]>>> = (0..run_len)
                .map(|k| std::sync::Mutex::new(std::mem::take(&mut layer_pool[k])))
                .collect();

            crate::pool::parallel_for(run_len, |k| {
                let mut buf = std::mem::take(&mut *active_layers[k].lock().unwrap());
                if buf.len() != total_px {
                    buf = vec![[0.0, 0.0, 0.0, 0.0]; total_px];
                } else {
                    buf.fill([0.0, 0.0, 0.0, 0.0]);
                }
                let mut local_cache = RenderCache {
                    fonts: shared_fonts.clone(),
                    ..RenderCache::default()
                };
                let mut sub = Interpreter {
                    doc: doc_ref,
                    cache: &mut local_cache,
                    surface: Surface {
                        width: w,
                        height: h,
                        pixels: buf,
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
                    },
                    base_ctm,
                    page_inv,
                    state: states_ref[k].clone(),
                    stack: Vec::with_capacity(8),
                    path: Path::new(),
                    pending_clip: None,
                    text_clip_path: Path::new(),
                    form_depth: 1,
                    active_forms: Vec::new(),
                    total_form_calls: 0,
                    nested_form_calls: 0,
                    active_patterns: Vec::new(),
                    screen_scale: 1.0,
                    hairline_scale: 1.0,
                    oc_stack: Vec::new(),
                    hidden_depth: 0,
                    bx_depth: 0,
                    deferred_clip: DeferredClipFill::new(),
                    clip_scratch: ClipScratch::new(),
                    dash_layer: DeferredDashLayer::new(),
                    substrip_layer: SubstripImageLayer::default(),
                    in_type3_d1: false,
                    active_font: None,
                    flat_scratch: Vec::with_capacity(8),
                    gs_opacity_locked: false,
                    str_scratch: Vec::with_capacity(128),
                    stroke_pool: Vec::new(),
                    fill_batch: Vec::new(),
                    pending_glyphs: Vec::new(),
                    pending_glyph_idx: FxHashMap::default(),
                    text_ko_items: Vec::new(),
                    spec: None,
                };
                let seg = &data[cuts_ref[idx + k]..cuts_ref[idx + k + 1]];
                let _ = sub.execute_stream_serial(seg, resources);
                if !sub.text_ko_items.is_empty() {
                    sub.flush_text_knockout(resources);
                }
                sub.flush_pending_clip_fill();
                *active_layers[k].lock().unwrap() = sub.surface.pixels;
            });

            // Composite finished layers in EXACT painter's order `0..run_len` in parallel across pixel bands!
            for k in 0..run_len {
                if let Ok(g) = active_layers[k].get_mut() {
                    layer_pool[k] = std::mem::take(g);
                }
            }
            let total_px = w * h;
            let chunk_px = (total_px + n_threads - 1) / n_threads;
            let n_bands = (total_px + chunk_px - 1) / chunk_px;
            self.surface.ensure_bg();
            let layers_slice = &layer_pool[..run_len];
            if let Some(ref mut rgb8) = self.surface.rgb8 {
                let dst_ptr = rgb8.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_bands, |tid| {
                    let p0 = tid * chunk_px;
                    let p1 = (p0 + chunk_px).min(total_px);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut u8).add(p0 * 3),
                            (p1 - p0) * 3,
                        )
                    };
                    for layer in layers_slice {
                        let src = &layer[p0..p1];
                        for (i, &s) in src.iter().enumerate() {
                            let a_s = s[3];
                            if a_s <= 0.0 { continue; }
                            blend_rgb8_pixel(&mut dst[i * 3..i * 3 + 3], s[0], s[1], s[2], a_s);
                        }
                    }
                });
            } else {
                let dst_ptr = self.surface.pixels.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_bands, |tid| {
                    let p0 = tid * chunk_px;
                    let p1 = (p0 + chunk_px).min(total_px);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dst_ptr as *mut [f32; 4]).add(p0), p1 - p0)
                    };
                    for layer in layers_slice {
                        let src = &layer[p0..p1];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            let a_s = s[3];
                            if a_s <= 0.0 {
                                continue;
                            }
                            if a_s >= 0.99999 {
                                *d = s;
                            } else {
                                let a_b = d[3];
                                let a_r = a_b + a_s - a_b * a_s;
                                let inv = 1.0 / a_r;
                                let kb = a_b * (1.0 - a_s);
                                d[0] = (kb * d[0] + a_s * s[0]) * inv;
                                d[1] = (kb * d[1] + a_s * s[1]) * inv;
                                d[2] = (kb * d[2] + a_s * s[2]) * inv;
                                d[3] = a_r;
                            }
                        }
                    }
                });
            }

            if let Some(st) = states.pop() {
                self.state = st;
            }
            idx = end_run;
        }
        Ok(())
    }

    /// Zero-allocation fast dispatch for pure-numeric hot operators.
    /// Returns `true` if handled, `false` to fall back to general `dispatch_op`.
    #[inline]
    fn dispatch_fast_numeric(&mut self, op: &[u8], a: &[f64], resources: &PdfObj) -> bool {
        let n = a.len();
        // Fast path construction (runs millions of times in `abismo`, `helipuerto`, `ovillo`, `cebolla`!)
        match op {
            b"m" if n >= 2 => {
                self.path.move_to(a[0], a[1]);
                return true;
            }
            b"l" if n >= 2 => {
                self.path.line_to(a[0], a[1]);
                return true;
            }
            b"c" if n >= 6 => {
                self.path.cubic_to(a[0], a[1], a[2], a[3], a[4], a[5]);
                return true;
            }
            b"v" if n >= 4 => {
                let (cx, cy) = (self.path.cur_x, self.path.cur_y);
                self.path.cubic_to(cx, cy, a[0], a[1], a[2], a[3]);
                return true;
            }
            b"y" if n >= 4 => {
                self.path.cubic_to(a[0], a[1], a[2], a[3], a[2], a[3]);
                return true;
            }
            b"h" => {
                self.path.close();
                return true;
            }
            b"re" if n >= 4 => {
                self.path.rect(a[0], a[1], a[2], a[3]);
                return true;
            }
            b"f" | b"F" => {
                if let Some(ref mut sp) = self.spec {
                    sp.read_before_write |= (1 | 8) & !sp.written;
                }
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::NonZero, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"f*" => {
                if let Some(ref mut sp) = self.spec {
                    sp.read_before_write |= (1 | 8) & !sp.written;
                }
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::EvenOdd, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"S" => {
                if let Some(ref mut sp) = self.spec {
                    sp.read_before_write |= (2 | 16) & !sp.written;
                }
                if self.hidden_depth == 0 {
                    self.paint_stroke(resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"s" => {
                if let Some(ref mut sp) = self.spec {
                    sp.read_before_write |= (2 | 16) & !sp.written;
                }
                self.path.close();
                if self.hidden_depth == 0 {
                    self.paint_stroke(resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"n" => {
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"W" => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.pending_clip = Some(FillRule::NonZero);
                return true;
            }
            b"W*" => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.pending_clip = Some(FillRule::EvenOdd);
                return true;
            }
            b"d1" => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.in_type3_d1 = true;
                // `A3-ALTO-08` (ISO 32000-1 §9.6.5): uncolored Type 3 glyphs paint strokes/fills
                // using the active text fill color/pattern.
                self.state.stroke_cs = self.state.fill_cs.clone();
                self.state.stroke_color = self.state.fill_color.clone();
                self.state.stroke_pattern = self.state.fill_pattern.clone();
                return true;
            }
            b"d0" => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                return true;
            }
            b"rg" if n >= 3 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 1 | 8;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.fill_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultRGB", ColorSpace::DeviceRGB, 3, resources)
                    } else {
                        ColorSpace::DeviceRGB
                    };
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.extend_from_slice(&a[..3]);
                }
                return true;
            }
            b"RG" if n >= 3 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 2 | 16;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.stroke_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultRGB", ColorSpace::DeviceRGB, 3, resources)
                    } else {
                        ColorSpace::DeviceRGB
                    };
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.extend_from_slice(&a[..3]);
                }
                return true;
            }
            b"g" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 1 | 8;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.fill_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultGray", ColorSpace::DeviceGray, 1, resources)
                    } else {
                        ColorSpace::DeviceGray
                    };
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.push(a[0]);
                }
                return true;
            }
            b"G" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 2 | 16;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.stroke_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultGray", ColorSpace::DeviceGray, 1, resources)
                    } else {
                        ColorSpace::DeviceGray
                    };
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.push(a[0]);
                }
                return true;
            }
            b"k" if n >= 4 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 1 | 8;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.fill_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultCMYK", ColorSpace::DeviceCMYK, 4, resources)
                    } else {
                        ColorSpace::DeviceCMYK
                    };
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.extend_from_slice(&a[..4]);
                }
                return true;
            }
            b"K" if n >= 4 => {
                if let Some(ref mut sp) = self.spec {
                    if Self::resources_has_default_cs(resources) {
                        sp.aborted = true;
                        return true;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 2 | 16;
                    }
                }
                if !self.in_type3_d1 {
                    self.state.stroke_cs = if Self::resources_has_default_cs(resources) {
                        self.resolve_default_cs(b"DefaultCMYK", ColorSpace::DeviceCMYK, 4, resources)
                    } else {
                        ColorSpace::DeviceCMYK
                    };
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.extend_from_slice(&a[..4]);
                }
                return true;
            }
            b"sc" | b"scn" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    if (sp.written & 8) == 0 {
                        sp.read_before_write |= 8;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 1;
                    }
                }
                self.state.fill_pattern = None;
                self.state.fill_color.clear();
                self.state.fill_color.extend_from_slice(&a[..n]);
                return true;
            }
            b"SC" | b"SCN" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    if (sp.written & 16) == 0 {
                        sp.read_before_write |= 16;
                    }
                    if self.stack.is_empty() {
                        sp.written |= 2;
                    }
                }
                self.state.stroke_pattern = None;
                self.state.stroke_color.clear();
                self.state.stroke_color.extend_from_slice(&a[..n]);
                return true;
            }
            b"q" => {
                if self.stack.len() < MAX_GSTATE_DEPTH {
                    self.stack.push(self.state.clone());
                }
                return true;
            }
            b"Q" => {
                if let Some(ref mut sp) = self.spec {
                    if self.stack.is_empty() {
                        sp.aborted = true;
                        return true;
                    }
                }
                if let Some(prev) = self.stack.pop() {
                    let same_clip = match (&self.state.clip, &prev.clip) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    } && match (&self.state.lazy_clips, &prev.lazy_clips) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    };
                    // Queued fills and glyphs carry their own clip, so only the layers that are
                    // resolved against the live clip have to be flushed before it changes.
                    if !same_clip
                        && (cfg!(feature = "legacy-flush") || self.dash_layer.active || self.deferred_clip.is_active())
                    {
                        self.flush_pending_clip_fill();
                    }
                    self.state = prev;
                }
                return true;
            }
            b"cm" if n >= 6 => {
                if let Some(ref mut sp) = self.spec {
                    if (a[0] - 1.0).abs() > 1e-9
                        || a[1].abs() > 1e-9
                        || a[2].abs() > 1e-9
                        || (a[3] - 1.0).abs() > 1e-9
                        || a[4].abs() > 1e-9
                        || a[5].abs() > 1e-9
                    {
                        sp.aborted = true;
                        return true;
                    }
                }
                let m = Matrix([a[0], a[1], a[2], a[3], a[4], a[5]]);
                self.state.ctm = self.state.ctm.concat(m);
                return true;
            }
            b"w" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.line_width = a[0].max(0.0);
                return true;
            }
            b"J" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.line_cap = a[0].clamp(0.0, 2.0) as u8;
                return true;
            }
            b"j" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.line_join = a[0].clamp(0.0, 2.0) as u8;
                return true;
            }
            b"M" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.miter_limit = a[0].max(1.0);
                return true;
            }
            b"BT" => {
                if let Some(ref mut sp) = self.spec {
                    sp.bt_depth += 1;
                }
                if !self.text_ko_items.is_empty() {
                    self.flush_text_knockout(resources);
                }
                self.state.text.text_matrix = Matrix::IDENTITY;
                self.state.text.line_matrix = Matrix::IDENTITY;
                if !self.text_clip_path.is_empty() {
                    self.text_clip_path.clear();
                }
                return true;
            }
            b"ET" => {
                if let Some(ref mut sp) = self.spec {
                    sp.bt_depth -= 1;
                    if sp.bt_depth < 0 {
                        sp.aborted = true;
                        return true;
                    }
                }
                if !self.text_ko_items.is_empty() {
                    self.flush_text_knockout(resources);
                }
                if !self.text_clip_path.is_empty() {
                    self.ensure_clip_materialized();
                    let subs = flatten_path(&self.text_clip_path, Matrix::IDENTITY, 0.15);
                    if self.state.clip.as_ref().map_or(false, |c| Arc::strong_count(c) > 1) {
                        self.flush_pending_clip_fill();
                    }
                    let clip_arc = self.state.clip.get_or_insert_with(|| {
                        Arc::new(ClipMask::full(self.surface.width, self.surface.height))
                    });
                    intersect_clip_mask(
                        Arc::make_mut(clip_arc),
                        &subs,
                        FillRule::NonZero,
                        &mut self.deferred_clip,
                        &mut self.clip_scratch,
                        Some(&mut self.surface),
                    );
                    self.text_clip_path.clear();
                }
                return true;
            }
            b"Td" if n >= 2 => {
                let lm = self.state.text.line_matrix;
                let nm = Matrix([
                    lm.0[0],
                    lm.0[1],
                    lm.0[2],
                    lm.0[3],
                    lm.0[0] * a[0] + lm.0[2] * a[1] + lm.0[4],
                    lm.0[1] * a[0] + lm.0[3] * a[1] + lm.0[5],
                ]);
                self.state.text.line_matrix = nm;
                self.state.text.text_matrix = nm;
                return true;
            }
            b"TD" if n >= 2 => {
                if let Some(ref mut sp) = self.spec {
                    if self.stack.is_empty() {
                        sp.written |= 32;
                    }
                }
                self.state.text.leading = -a[1];
                let m = Matrix([1.0, 0.0, 0.0, 1.0, a[0], a[1]]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                return true;
            }
            b"Tm" if n >= 6 => {
                let m = Matrix([a[0], a[1], a[2], a[3], a[4], a[5]]);
                self.state.text.line_matrix = m;
                self.state.text.text_matrix = m;
                return true;
            }
            b"T*" => {
                if let Some(ref mut sp) = self.spec {
                    if (sp.written & 32) == 0 {
                        sp.read_before_write |= 32;
                    }
                }
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                return true;
            }
            b"Tc" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.text.char_space = a[0];
                return true;
            }
            b"Tw" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.text.word_space = a[0];
                return true;
            }
            b"Tz" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.text.h_scale = a[0];
                return true;
            }
            b"TL" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.text.leading = a[0];
                return true;
            }
            b"Tr" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    if a[0].abs() > 1e-6 {
                        sp.aborted = true;
                        return true;
                    }
                }
                self.state.text.render_mode = a[0].clamp(0.0, 7.0) as i32;
                return true;
            }
            b"Ts" if n >= 1 => {
                if let Some(ref mut sp) = self.spec {
                    sp.aborted = true;
                    return true;
                }
                self.state.text.rise = a[0];
                return true;
            }
            b"B" | b"B*" | b"b" | b"b*" => {
                if let Some(ref mut sp) = self.spec {
                    sp.read_before_write |= (1 | 2 | 8 | 16) & !sp.written;
                }
                let close = op[0] == b'b';
                let rule = if op.len() == 2 && op[1] == b'*' {
                    FillRule::EvenOdd
                } else {
                    FillRule::NonZero
                };
                if close {
                    self.path.close();
                }
                if self.hidden_depth == 0 {
                    self.paint_fill_and_stroke(rule, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            _ => false,
        }
    }

    fn dispatch_op(&mut self, op: &[u8], args: &[PdfObj], resources: &PdfObj) {
        if let Some(ref mut sp) = self.spec {
            match op {
                b"cs" if !Self::resources_has_default_cs(resources)
                    && args.len() == 1
                    && matches!(
                        args[0].as_name(),
                        Some(b"DeviceRGB") | Some(b"DeviceGray") | Some(b"DeviceCMYK")
                    ) =>
                {
                    if self.stack.is_empty() {
                        sp.written |= 1 | 8;
                    }
                }
                b"CS" if !Self::resources_has_default_cs(resources)
                    && args.len() == 1
                    && matches!(
                        args[0].as_name(),
                        Some(b"DeviceRGB") | Some(b"DeviceGray") | Some(b"DeviceCMYK")
                    ) =>
                {
                    if self.stack.is_empty() {
                        sp.written |= 2 | 16;
                    }
                }
                b"ri" => {}
                b"Tf" if args.len() >= 2 => {
                    if self.stack.is_empty() {
                        sp.written |= 4;
                    }
                }
                b"Tj" | b"TJ" => {
                    sp.read_before_write |= (1 | 4 | 8) & !sp.written;
                }
                _ => {
                    sp.aborted = true;
                    return;
                }
            }
        }
        // Marked content & compatibility operators run even while hidden!
        match op {
            b"BX" => {
                self.bx_depth = self.bx_depth.saturating_add(1);
                return;
            }
            b"EX" => {
                self.bx_depth = self.bx_depth.saturating_sub(1);
                return;
            }
            b"BMC" => {
                self.oc_stack.push(true);
                return;
            }
            b"BDC" => {
                let mut visible = true;
                if args.len() >= 2 && args[0].as_name() == Some(b"OC") {
                    if let Some(prop_name) = args[1].as_name() {
                        if let Some(props_raw) = resources.dict_get(b"Properties") {
                            if let Ok(props) = self.doc.resolve_arc(props_raw) {
                                if let Some(oc_obj) = props.dict_get(prop_name) {
                                    visible = self.doc.is_oc_visible(oc_obj);
                                }
                            }
                        }
                    } else {
                        visible = self.doc.is_oc_visible(&args[1]);
                    }
                }
                self.oc_stack.push(visible);
                if !visible {
                    self.hidden_depth += 1;
                }
                return;
            }
            b"EMC" => {
                if let Some(was_vis) = self.oc_stack.pop() {
                    if !was_vis {
                        self.hidden_depth = self.hidden_depth.saturating_sub(1);
                    }
                }
                return;
            }
            _ => {}
        }

        // Graphics state ops run even while hidden to keep stack balanced
        match op {
            b"q" => {
                // O(1) push: do NOT flush deferred clip fill on `q` (no-op `q Q` pairs stay zero-cost and exact!)
                if self.stack.len() < MAX_GSTATE_DEPTH {
                    self.stack.push(self.state.clone());
                }
                return;
            }
            b"Q" => {
                if let Some(prev) = self.stack.pop() {
                    let same_clip = match (&self.state.clip, &prev.clip) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    } && match (&self.state.lazy_clips, &prev.lazy_clips) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    };
                    // Queued fills and glyphs carry their own clip, so only the layers that are
                    // resolved against the live clip have to be flushed before it changes.
                    if !same_clip
                        && (cfg!(feature = "legacy-flush") || self.dash_layer.active || self.deferred_clip.is_active())
                    {
                        self.flush_pending_clip_fill();
                    }
                    self.state = prev;
                }
                return;
            }
            b"cm" if args.len() >= 6 => {
                let m = Matrix([
                    num(args, 0, 1.0),
                    num(args, 1, 0.0),
                    num(args, 2, 0.0),
                    num(args, 3, 1.0),
                    num(args, 4, 0.0),
                    num(args, 5, 0.0),
                ]);
                self.state.ctm = self.state.ctm.concat(m);
                return;
            }
            b"w" if !args.is_empty() => {
                self.state.line_width = num(args, 0, 1.0).max(0.0);
                return;
            }
            b"J" if !args.is_empty() => {
                self.state.line_cap = num(args, 0, 0.0).clamp(0.0, 2.0) as u8;
                return;
            }
            b"j" if !args.is_empty() => {
                self.state.line_join = num(args, 0, 0.0).clamp(0.0, 2.0) as u8;
                return;
            }
            b"M" if !args.is_empty() => {
                self.state.miter_limit = num(args, 0, 10.0).max(1.0);
                return;
            }
            b"d" if args.len() >= 2 => {
                if let Some(arr) = args[0].as_array() {
                    let v: Vec<f64> = arr
                        .iter()
                        .take(1024)
                        .filter_map(|o| o.as_f64())
                        .collect();
                    self.state.dash_array = Arc::from(v);
                }
                self.state.dash_phase = num(args, 1, 0.0);
                return;
            }
            b"gs" if !args.is_empty() => {
                if let Some(name) = args[0].as_name() {
                    self.apply_extgstate(name, resources);
                }
                return;
            }
            // Color spaces & colors (ISO 32000-1 §8.6.3 Table 74 initial color values)
            b"CS" if !args.is_empty() => {
                if let Ok(cs) = self.resolve_colorspace_cached(&args[0], resources) {
                    let init = cs.initial_color();
                    self.state.stroke_cs = cs;
                    self.state.stroke_color = init;
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"cs" if !args.is_empty() => {
                if let Ok(cs) = self.resolve_colorspace_cached(&args[0], resources) {
                    let init = cs.initial_color();
                    self.state.fill_cs = cs;
                    self.state.fill_color = init;
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"d1" => {
                self.in_type3_d1 = true;
                self.state.stroke_cs = self.state.fill_cs.clone();
                self.state.stroke_color = self.state.fill_color.clone();
                self.state.stroke_pattern = self.state.fill_pattern.clone();
                return;
            }
            b"d0" => {
                return;
            }
            b"G" if !args.is_empty() => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs =
                        self.resolve_default_cs(b"DefaultGray", ColorSpace::DeviceGray, 1, resources);
                    self.state.stroke_color = vec![num(args, 0, 0.0)];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"g" if !args.is_empty() => {
                if !self.in_type3_d1 {
                    self.state.fill_cs =
                        self.resolve_default_cs(b"DefaultGray", ColorSpace::DeviceGray, 1, resources);
                    self.state.fill_color = vec![num(args, 0, 0.0)];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"RG" if args.len() >= 3 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs =
                        self.resolve_default_cs(b"DefaultRGB", ColorSpace::DeviceRGB, 3, resources);
                    self.state.stroke_color = vec![num(args, 0, 0.0), num(args, 1, 0.0), num(args, 2, 0.0)];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"rg" if args.len() >= 3 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs =
                        self.resolve_default_cs(b"DefaultRGB", ColorSpace::DeviceRGB, 3, resources);
                    self.state.fill_color = vec![num(args, 0, 0.0), num(args, 1, 0.0), num(args, 2, 0.0)];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"K" if args.len() >= 4 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs =
                        self.resolve_default_cs(b"DefaultCMYK", ColorSpace::DeviceCMYK, 4, resources);
                    self.state.stroke_color = vec![
                        num(args, 0, 0.0),
                        num(args, 1, 0.0),
                        num(args, 2, 0.0),
                        num(args, 3, 0.0),
                    ];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"k" if args.len() >= 4 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs =
                        self.resolve_default_cs(b"DefaultCMYK", ColorSpace::DeviceCMYK, 4, resources);
                    self.state.fill_color = vec![
                        num(args, 0, 0.0),
                        num(args, 1, 0.0),
                        num(args, 2, 0.0),
                        num(args, 3, 0.0),
                    ];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"SC" | b"SCN" => {
                if !self.in_type3_d1 {
                    if let Some(pat) = args.last().and_then(|o| o.as_name()) {
                        let resolved = resources
                            .dict_get(b"Pattern")
                            .and_then(|o| self.doc.resolve_arc(o).ok())
                            .and_then(|d| d.dict_get(pat).cloned())
                            .and_then(|e| {
                                let num = e.as_ref().map(|(n, _)| n).unwrap_or(0);
                                self.doc.resolve(&e).ok().map(|obj| (num, Arc::new(obj)))
                            });
                        self.state.stroke_pattern = Some(crate::render::state::BoundPattern {
                            name: pat.to_vec(),
                            obj_num: resolved.as_ref().map_or(0, |(n, _)| *n),
                            obj: resolved.map(|(_, o)| o),
                            anchor_base_ctm: self.base_ctm,
                        });
                        self.state.stroke_color = args[..args.len() - 1]
                            .iter()
                            .filter_map(|o| o.as_f64())
                            .collect();
                    } else {
                        self.state.stroke_pattern = None;
                        self.state.stroke_color = args.iter().filter_map(|o| o.as_f64()).collect();
                    }
                }
                return;
            }
            b"sc" | b"scn" => {
                if !self.in_type3_d1 {
                    if let Some(pat) = args.last().and_then(|o| o.as_name()) {
                        let resolved = resources
                            .dict_get(b"Pattern")
                            .and_then(|o| self.doc.resolve_arc(o).ok())
                            .and_then(|d| d.dict_get(pat).cloned())
                            .and_then(|e| {
                                let num = e.as_ref().map(|(n, _)| n).unwrap_or(0);
                                self.doc.resolve(&e).ok().map(|obj| (num, Arc::new(obj)))
                            });
                        self.state.fill_pattern = Some(crate::render::state::BoundPattern {
                            name: pat.to_vec(),
                            obj_num: resolved.as_ref().map_or(0, |(n, _)| *n),
                            obj: resolved.map(|(_, o)| o),
                            anchor_base_ctm: self.base_ctm,
                        });
                        self.state.fill_color = args[..args.len() - 1]
                            .iter()
                            .filter_map(|o| o.as_f64())
                            .collect();
                    } else {
                        self.state.fill_pattern = None;
                        self.state.fill_color = args.iter().filter_map(|o| o.as_f64()).collect();
                    }
                }
                return;
            }
            _ => {}
        }

        // Path construction
        match op {
            b"m" if args.len() >= 2 => {
                self.path.move_to(num(args, 0, 0.0), num(args, 1, 0.0));
                return;
            }
            b"l" if args.len() >= 2 => {
                self.path.line_to(num(args, 0, 0.0), num(args, 1, 0.0));
                return;
            }
            b"c" if args.len() >= 6 => {
                self.path.cubic_to(
                    num(args, 0, 0.0),
                    num(args, 1, 0.0),
                    num(args, 2, 0.0),
                    num(args, 3, 0.0),
                    num(args, 4, 0.0),
                    num(args, 5, 0.0),
                );
                return;
            }
            b"v" if args.len() >= 4 => {
                let (cx, cy) = (self.path.cur_x, self.path.cur_y);
                self.path.cubic_to(
                    cx,
                    cy,
                    num(args, 0, 0.0),
                    num(args, 1, 0.0),
                    num(args, 2, 0.0),
                    num(args, 3, 0.0),
                );
                return;
            }
            b"y" if args.len() >= 4 => {
                let (x3, y3) = (num(args, 2, 0.0), num(args, 3, 0.0));
                self.path
                    .cubic_to(num(args, 0, 0.0), num(args, 1, 0.0), x3, y3, x3, y3);
                return;
            }
            b"h" => {
                self.path.close();
                return;
            }
            b"re" if args.len() >= 4 => {
                self.path.rect(
                    num(args, 0, 0.0),
                    num(args, 1, 0.0),
                    num(args, 2, 0.0),
                    num(args, 3, 0.0),
                );
                return;
            }
            b"W" => {
                self.pending_clip = Some(FillRule::NonZero);
                return;
            }
            b"W*" => {
                self.pending_clip = Some(FillRule::EvenOdd);
                return;
            }
            _ => {}
        }

        // Painting operators (skip painting if hidden by OCG/OCMD, still apply pending clip & clear path!)
        match op {
            b"f" | b"F" => {
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::NonZero, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"f*" => {
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::EvenOdd, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"S" => {
                if self.hidden_depth == 0 {
                    self.paint_stroke(resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"s" => {
                self.path.close();
                if self.hidden_depth == 0 {
                    self.paint_stroke(resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"B" => {
                if self.hidden_depth == 0 {
                    self.paint_fill_and_stroke(FillRule::NonZero, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"B*" => {
                if self.hidden_depth == 0 {
                    self.paint_fill_and_stroke(FillRule::EvenOdd, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"b" => {
                self.path.close();
                if self.hidden_depth == 0 {
                    self.paint_fill_and_stroke(FillRule::NonZero, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"b*" => {
                self.path.close();
                if self.hidden_depth == 0 {
                    self.paint_fill_and_stroke(FillRule::EvenOdd, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
            }
            b"n" => {
                self.apply_pending_clip();
                self.path.clear();
            }
            b"sh" if !args.is_empty() => {
                // `A3-BAJO-02` (ISO 32000-1 §9.6.5 Table 113): `sh` is forbidden after `d1` in uncolored Type 3 glyphs.
                if self.hidden_depth == 0 && !self.in_type3_d1 {
                    self.flush_pending_clip_fill();
                    if let Some(name) = args[0].as_name() {
                        self.exec_shading(name, resources);
                    }
                }
            }
            b"Do" if !args.is_empty() => {
                if self.hidden_depth == 0 {
                    if let Some(name) = args[0].as_name() {
                        self.exec_xobject(name, resources);
                    }
                }
            }
            // Text object & state operators (ISO 32000 §9.3–§9.4)
            b"BT" => {
                if !self.text_ko_items.is_empty() {
                    self.flush_text_knockout(resources);
                }
                self.state.text.text_matrix = Matrix::IDENTITY;
                self.state.text.line_matrix = Matrix::IDENTITY;
                self.text_clip_path.clear();
            }
            b"ET" => {
                if !self.text_ko_items.is_empty() {
                    self.flush_text_knockout(resources);
                }
                if !self.text_clip_path.is_empty() {
                    self.ensure_clip_materialized();
                    let subs = flatten_path(&self.text_clip_path, Matrix::IDENTITY, 0.15);
                    if self.state.clip.as_ref().map_or(false, |c| Arc::strong_count(c) > 1) {
                        self.flush_pending_clip_fill();
                    }
                    let clip_arc = self.state.clip.get_or_insert_with(|| {
                        Arc::new(ClipMask::full(self.surface.width, self.surface.height))
                    });
                    intersect_clip_mask(
                        Arc::make_mut(clip_arc),
                        &subs,
                        FillRule::NonZero,
                        &mut self.deferred_clip,
                        &mut self.clip_scratch,
                        Some(&mut self.surface),
                    );
                    self.text_clip_path.clear();
                }
            }
            b"Tf" if args.len() >= 2 => {
                if let Some(fnm) = args[0].as_name() {
                    if self.state.text.font_name.as_slice() != fnm {
                        self.state.text.font_name.clear();
                        self.state.text.font_name.extend_from_slice(fnm);
                    }
                    // Eagerly resolve in the defining scope so nested Form XObjects with empty
                    // `/Resources` inherit the caller's font seamlessly (ISO 32000-1 §8.10).
                    self.state.text.resolved_font = self.lookup_font_in_resources(fnm, resources);
                }
                self.state.text.font_size = num(args, 1, 12.0);
            }
            b"Tc" if !args.is_empty() => self.state.text.char_space = num(args, 0, 0.0),
            b"Tw" if !args.is_empty() => self.state.text.word_space = num(args, 0, 0.0),
            b"Tz" if !args.is_empty() => self.state.text.h_scale = num(args, 0, 100.0),
            b"TL" if !args.is_empty() => self.state.text.leading = num(args, 0, 0.0),
            b"Tr" if !args.is_empty() => {
                self.state.text.render_mode = num(args, 0, 0.0).clamp(0.0, 7.0) as i32;
            }
            b"Ts" if !args.is_empty() => self.state.text.rise = num(args, 0, 0.0),
            b"Td" if args.len() >= 2 => {
                let m = Matrix([1.0, 0.0, 0.0, 1.0, num(args, 0, 0.0), num(args, 1, 0.0)]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
            }
            b"TD" if args.len() >= 2 => {
                let ty = num(args, 1, 0.0);
                self.state.text.leading = -ty;
                let m = Matrix([1.0, 0.0, 0.0, 1.0, num(args, 0, 0.0), ty]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
            }
            b"Tm" if args.len() >= 6 => {
                let m = Matrix([
                    num(args, 0, 1.0),
                    num(args, 1, 0.0),
                    num(args, 2, 0.0),
                    num(args, 3, 1.0),
                    num(args, 4, 0.0),
                    num(args, 5, 0.0),
                ]);
                self.state.text.line_matrix = m;
                self.state.text.text_matrix = m;
            }
            b"T*" => {
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
            }
            b"Tj" if !args.is_empty() => {
                if self.dash_layer.active || self.deferred_clip.is_active() {
                    self.flush_pending_clip_fill();
                }
                if let Some(s) = args[0].as_str() {
                    self.show_text_bytes(s, resources);
                }
            }
            b"'" if !args.is_empty() => {
                if self.dash_layer.active || self.deferred_clip.is_active() {
                    self.flush_pending_clip_fill();
                }
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                if let Some(s) = args[0].as_str() {
                    self.show_text_bytes(s, resources);
                }
            }
            b"\"" if args.len() >= 3 => {
                if self.dash_layer.active || self.deferred_clip.is_active() {
                    self.flush_pending_clip_fill();
                }
                self.state.text.word_space = num(args, 0, 0.0);
                self.state.text.char_space = num(args, 1, 0.0);
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                if let Some(s) = args[2].as_str() {
                    self.show_text_bytes(s, resources);
                }
            }
            b"TJ" if !args.is_empty() => {
                if self.dash_layer.active || self.deferred_clip.is_active() {
                    self.flush_pending_clip_fill();
                }
                if let Some(arr) = args[0].as_array() {
                    self.show_text_array(arr, resources);
                }
            }
            _ => {
                // Unknown operators (e.g. inside BX/EX or unimplemented yet) ignored cleanly
            }
        }
    }

    fn clip_bbox(&self) -> [usize; 4] {
        let base = match &self.state.clip {
            Some(c) => c.bbox,
            None => [0, 0, self.surface.width, self.surface.height],
        };
        if let Some(ref lc) = self.state.lazy_clips {
            let x0 = base[0].max(lc.bbox[0]);
            let y0 = base[1].max(lc.bbox[1]);
            let x1 = base[2].min(lc.bbox[2]).max(x0);
            let y1 = base[3].min(lc.bbox[3]).max(y0);
            [x0, y0, x1, y1]
        } else {
            base
        }
    }

    #[inline]
    fn ensure_active_font(&mut self, resources: &PdfObj) -> bool {
        let fname = &self.state.text.font_name;
        if fname.is_empty() {
            return false;
        }
        let res_ptr = resources as *const PdfObj as usize;
        if let Some((rp, ref cached_name, _)) = self.active_font {
            if rp == res_ptr && cached_name.as_slice() == fname.as_slice() {
                return true;
            }
        }
        self.resolve_current_font(resources).is_some()
    }

    fn lookup_font_in_resources(&mut self, fname: &[u8], resources: &PdfObj) -> Option<Arc<PdfFont>> {
        let fdict_raw = resources.dict_get(b"Font")?;
        let fdict_arc;
        let fdict: &PdfObj = if matches!(fdict_raw, PdfObj::Ref(..)) {
            fdict_arc = self.doc.resolve_arc(fdict_raw).ok()?;
            &fdict_arc
        } else {
            fdict_raw
        };
        let entry = fdict.dict_get(fname)?;
        if let Some((obj_num, _)) = entry.as_ref() {
            if let Some(cached) = self.cache.fonts.get(&obj_num) {
                Some(Arc::clone(cached))
            } else {
                let f = Arc::new(PdfFont::from_obj(self.doc, entry).ok()?);
                self.cache.fonts.insert(obj_num, Arc::clone(&f));
                Some(f)
            }
        } else {
            let h = hash_pdf_obj_for_cache(entry, 0);
            if let Some(cached) = self.cache.inline_fonts.get(&h) {
                return Some(Arc::clone(cached));
            }
            let f = Arc::new(PdfFont::from_obj(self.doc, entry).ok()?);
            if self.cache.inline_fonts.len() >= 256 {
                self.cache.inline_fonts.clear();
            }
            self.cache.inline_fonts.insert(h, Arc::clone(&f));
            Some(f)
        }
    }

    fn resolve_current_font(&mut self, resources: &PdfObj) -> Option<Arc<PdfFont>> {
        let fname = &self.state.text.font_name;
        if fname.is_empty() {
            return None;
        }
        let res_ptr = resources as *const PdfObj as usize;
        if let Some((rp, ref cached_name, ref font)) = self.active_font {
            if rp == res_ptr && cached_name.as_slice() == fname.as_slice() {
                return Some(Arc::clone(font));
            }
        }
        // Synthetic font set via `/ExtGState /Font [obj_ref size]` (ISO 32000 §8.4.5 Table 58)
        if let Some(rest) = fname.strip_prefix(b"__gs_font_") {
            if let Ok(obj_num) = std::str::from_utf8(rest).unwrap_or("").parse::<u32>() {
                if let Some(cached) = self.cache.fonts.get(&obj_num) {
                    let f = Arc::clone(cached);
                    self.active_font = Some((res_ptr, fname.clone(), Arc::clone(&f)));
                    return Some(f);
                }
            }
            return None;
        }
        let fname_owned = fname.clone();
        if let Some(font) = self.lookup_font_in_resources(&fname_owned, resources) {
            self.state.text.resolved_font = Some(Arc::clone(&font));
            self.active_font = Some((res_ptr, fname_owned, Arc::clone(&font)));
            return Some(font);
        }
        // Inherit font resolved in an enclosing content stream (e.g. Form XObject with `/Resources << >>`)
        if let Some(inherited) = self.state.text.resolved_font.clone() {
            self.active_font = Some((res_ptr, fname_owned, Arc::clone(&inherited)));
            return Some(inherited);
        }
        None
    }

    fn show_text_array(&mut self, arr: &[PdfObj], resources: &PdfObj) {
        let font = self.resolve_current_font(resources);
        let vertical = font.as_ref().map(|f| f.is_vertical()).unwrap_or(false);
        let fs = self.state.text.font_size;
        let hs = self.state.text.h_scale / 100.0;
        for item in arr {
            if let Some(s) = item.as_str() {
                if let Some(ref f) = font {
                    self.render_glyph_run(f, s, resources);
                }
            } else if let Some(adj) = item.as_f64() {
                let delta = -adj / 1000.0 * fs;
                let m = if vertical {
                    Matrix([1.0, 0.0, 0.0, 1.0, 0.0, delta])
                } else {
                    Matrix([1.0, 0.0, 0.0, 1.0, delta * hs, 0.0])
                };
                self.state.text.text_matrix = self.state.text.text_matrix.concat(m);
            }
        }
    }

    fn paint_text_subpaths_immediate(
        &mut self,
        subs: &[Subpath],
        bbox: [usize; 4],
        do_fill: bool,
        do_stroke: bool,
        rgb: [f32; 3],
        resources: &PdfObj,
    ) {
        if !self.fill_batch.is_empty() {
            self.flush_fill_batch();
        }
        self.ensure_clip_materialized();
        if do_fill {
            if let Some(mask) = rasterize_subpaths(
                subs,
                self.surface.width,
                self.surface.height,
                bbox,
                FillRule::NonZero,
            ) {
                if let Some(pat_name) = self.state.fill_pattern.clone() {
                    let alpha = self.state.fill_alpha;
                    let _ = crate::render::pattern::paint_pattern(
                        self, &pat_name, resources, &mask, alpha, false,
                    );
                } else {
                    fill_surface_solid(
                        &mut self.surface,
                        &mask,
                        rgb,
                        self.state.fill_alpha,
                        self.state.blend_mode,
                        self.state.clip.as_deref(),
                        self.state.soft_mask.as_deref(),
                    );
                }
            }
        }
        if do_stroke {
            let scale = self.state.ctm.avg_scale();
            let lw_px = if self.state.line_width == 0.0 {
                self.hairline_scale
            } else {
                (self.state.line_width * scale).max(1e-6)
            };
            let (dashed, duty) = dash_subpaths(
                subs,
                &self.state.dash_array,
                self.state.dash_phase,
                scale,
                self.state.line_cap,
                lw_px,
                None,
            );
            if duty > 0.0 && !dashed.is_empty() {
                let polys = stroke_to_polygons(
                    &dashed,
                    lw_px,
                    self.state.line_cap,
                    self.state.line_join,
                    self.state.miter_limit,
                );
                if let Some(mut mask) = rasterize_subpaths(
                    &polys,
                    self.surface.width,
                    self.surface.height,
                    bbox,
                    FillRule::NonZero,
                ) {
                    let alpha = if self.surface.knockout && duty < 0.9999 {
                        for v in &mut mask.cov {
                            *v *= duty;
                        }
                        self.state.stroke_alpha
                    } else {
                        self.state.stroke_alpha * duty
                    };
                    if let Some(pat_name) = self.state.stroke_pattern.clone() {
                        let _ = crate::render::pattern::paint_pattern(
                            self, &pat_name, resources, &mask, alpha, true,
                        );
                    } else {
                        let srgb = self.state.stroke_rgb();
                        fill_surface_solid(
                            &mut self.surface,
                            &mask,
                            srgb,
                            alpha,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                    }
                }
            }
        }
    }

    fn push_text_ko_group(
        &mut self,
        is_stroke: bool,
        rgb: [f32; 3],
        pattern: Option<crate::render::state::BoundPattern>,
        alpha: f32,
        clip_bbox: [usize; 4],
        subs: Vec<Subpath>,
    ) {
        self.ensure_clip_materialized();
        let clip = self.state.clip.clone();
        let soft_mask = self.state.soft_mask.clone();
        let blend_mode = self.state.blend_mode;
        let same_as_last = self.text_ko_items.last().map_or(false, |last| {
            let same_pat = match (&last.pattern, &pattern) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.obj_num != 0 && a.obj_num == b.obj_num && a.anchor_base_ctm.0 == b.anchor_base_ctm.0
                }
                _ => false,
            };
            let same_clip = match (&last.clip, &clip) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            let same_smask = match (&last.soft_mask, &soft_mask) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            last.is_stroke == is_stroke
                && (last.rgb[0] - rgb[0]).abs() < 1e-5
                && (last.rgb[1] - rgb[1]).abs() < 1e-5
                && (last.rgb[2] - rgb[2]).abs() < 1e-5
                && same_pat
                && (last.alpha - alpha).abs() < 1e-5
                && last.blend_mode == blend_mode
                && same_clip
                && same_smask
        });
        if same_as_last {
            if let Some(last) = self.text_ko_items.last_mut() {
                last.groups.push(subs);
            }
        } else {
            self.text_ko_items.push(TextKoItem {
                is_stroke,
                rgb,
                pattern,
                alpha,
                blend_mode,
                clip,
                soft_mask,
                clip_bbox,
                groups: vec![subs],
            });
        }
    }

    fn flush_text_knockout(&mut self, resources: &PdfObj) {
        if self.text_ko_items.is_empty() {
            return;
        }
        let items = std::mem::take(&mut self.text_ko_items);
        if !self.fill_batch.is_empty() {
            self.flush_fill_batch();
        }
        self.surface.ensure_bg();
        let sw = self.surface.width;
        let sh = self.surface.height;
        let mut prepared = Vec::with_capacity(items.len());
        for item in items {
            if let Some(mask) = rasterize_glyph_union(&item.groups, sw, sh, item.clip_bbox) {
                prepared.push((item, mask));
            }
        }
        if prepared.is_empty() {
            return;
        }
        if prepared.len() == 1 {
            let (item, mask) = prepared.pop().unwrap();
            if let Some(pat) = item.pattern {
                let saved_bm = self.state.blend_mode;
                let saved_clip = self.state.clip.clone();
                let saved_sm = self.state.soft_mask.clone();
                self.state.blend_mode = item.blend_mode;
                self.state.clip = item.clip;
                self.state.soft_mask = item.soft_mask;
                let _ = crate::render::pattern::paint_pattern(
                    self,
                    &pat,
                    resources,
                    &mask,
                    item.alpha,
                    item.is_stroke,
                );
                self.state.blend_mode = saved_bm;
                self.state.clip = saved_clip;
                self.state.soft_mask = saved_sm;
            } else {
                fill_surface_solid(
                    &mut self.surface,
                    &mask,
                    item.rgb,
                    item.alpha,
                    item.blend_mode,
                    item.clip.as_deref(),
                    item.soft_mask.as_deref(),
                );
            }
            return;
        }

        // Multiple distinct translucent paint styles inside a single `/TK true` `BT ... ET` object:
        // execute inside a temporary non-isolated knockout group (ISO 32000-1 §9.3.8 & §11.4.6).
        let can_crop = prepared
            .iter()
            .all(|(it, _)| it.pattern.is_none() && it.soft_mask.is_none());
        if can_crop {
            let mut ox = sw;
            let mut oy = sh;
            let mut x1 = 0usize;
            let mut y1 = 0usize;
            for (_, m) in &prepared {
                ox = ox.min(m.x0);
                oy = oy.min(m.y0);
                x1 = x1.max(m.x1);
                y1 = y1.max(m.y1);
            }
            if ox < x1 && oy < y1 {
                let gw = x1 - ox;
                let gh = y1 - oy;
                let mut ko_surf = Surface::new_group_cropped(&self.surface, false, true, ox, oy, gw, gh);
                for (item, mut mask) in prepared {
                    mask.x0 -= ox;
                    mask.y0 -= oy;
                    mask.x1 -= ox;
                    mask.y1 -= oy;
                    let cropped_clip = item
                        .clip
                        .as_ref()
                        .and_then(|cl| cl.translated_crop(ox, oy, gw, gh));
                    fill_surface_solid(
                        &mut ko_surf,
                        &mask,
                        item.rgb,
                        item.alpha,
                        item.blend_mode,
                        cropped_clip.as_ref(),
                        None,
                    );
                }
                self.surface
                    .composite_group_cropped(&ko_surf, ox, oy, 1.0, BlendMode::Normal, None);
            }
        } else {
            let ko_surf = Surface::new_group(&self.surface, false, true);
            let parent_surf = std::mem::replace(&mut self.surface, ko_surf);
            let saved_bm = self.state.blend_mode;
            let saved_clip = self.state.clip.clone();
            let saved_sm = self.state.soft_mask.clone();
            for (item, mask) in prepared {
                if let Some(pat) = item.pattern {
                    self.state.blend_mode = item.blend_mode;
                    self.state.clip = item.clip;
                    self.state.soft_mask = item.soft_mask;
                    let _ = crate::render::pattern::paint_pattern(
                        self,
                        &pat,
                        resources,
                        &mask,
                        item.alpha,
                        item.is_stroke,
                    );
                } else {
                    fill_surface_solid(
                        &mut self.surface,
                        &mask,
                        item.rgb,
                        item.alpha,
                        item.blend_mode,
                        item.clip.as_deref(),
                        item.soft_mask.as_deref(),
                    );
                }
            }
            self.state.blend_mode = saved_bm;
            self.state.clip = saved_clip;
            self.state.soft_mask = saved_sm;
            let finished = std::mem::replace(&mut self.surface, parent_surf);
            self.surface
                .composite_group(&finished, 1.0, BlendMode::Normal, None);
        }
    }

    fn show_text_bytes(&mut self, bytes: &[u8], resources: &PdfObj) {
        if let Some(font) = self.resolve_current_font(resources) {
            self.render_glyph_run(&font, bytes, resources);
        }
    }

    fn render_glyph_run(&mut self, font: &Arc<PdfFont>, bytes: &[u8], resources: &PdfObj) {
        let fs = self.state.text.font_size;
        let hs = self.state.text.h_scale / 100.0;
        let rise = self.state.text.rise;
        let cs = self.state.text.char_space;
        let ws = self.state.text.word_space;
        let rmode = self.state.text.render_mode;
        let vertical = font.is_vertical();

        let do_fill = matches!(rmode, 0 | 2 | 4 | 6);
        let do_stroke = matches!(rmode, 1 | 2 | 5 | 6);
        let do_clip = matches!(rmode, 4 | 5 | 6 | 7);

        // Ultra-fast cached glyph path for all non-Type3 fonts (TrueType, CFF, Type1, Type0/CID)!
        // Uses lock-free / cached glyph outlines + exact O(1) subpixel ink area (< 0.7 px) +
        // 4×4 subpixel-quantized glyph alpha mask cache (0.7..48 px) -> crushes `abismo` 1.14M labels & 50k Noto Sans!
        if self.hidden_depth == 0 {
            if self.substrip_layer.active {
                self.substrip_layer.flush(&mut self.surface);
            }
            self.surface.ensure_bg();
        }
        if !font.is_type3() {
            let rgb = self.state.fill_rgb();
            let stroke_rgb = self.state.stroke_rgb();
            let same_fill_stroke = (rgb[0] - stroke_rgb[0]).abs() < 1e-4
                && (rgb[1] - stroke_rgb[1]).abs() < 1e-4
                && (rgb[2] - stroke_rgb[2]).abs() < 1e-4;
            let fast_solid_fill_only = self.hidden_depth == 0
                && do_fill
                && !do_stroke
                && !do_clip
                && self.state.fill_pattern.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.surface.isolated
                && !self.surface.knockout
                && self.surface.group_shape.is_none()
                && self.text_ko_items.is_empty()
                && (self.state.fill_alpha >= 0.999 || !self.state.text_knockout);
            // Cache faux-bold `2 Tr` (Fill+Stroke with matching opaque solid color & normal blend, e.g. `6152984`)!
            let fast_solid_fill_stroke = self.hidden_depth == 0
                && do_fill
                && do_stroke
                && !do_clip
                && same_fill_stroke
                && self.state.dash_array.is_empty()
                && self.state.fill_pattern.is_none()
                && self.state.stroke_pattern.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.surface.isolated
                && !self.surface.knockout
                && self.surface.group_shape.is_none()
                && self.text_ko_items.is_empty()
                && self.state.fill_alpha >= 0.999
                && self.state.stroke_alpha >= 0.999;
            let fast_solid_fill = fast_solid_fill_only;
            let faux_bold_lw_px = if fast_solid_fill_stroke {
                let sc = self.state.ctm.avg_scale();
                if self.state.line_width == 0.0 {
                    1.0
                } else {
                    (self.state.line_width * sc).max(1e-6)
                }
            } else {
                0.0
            };

            let bbox = self.clip_bbox();
            let opacity = self.state.fill_alpha;
            let font_uid = if fast_solid_fill_stroke {
                let lw_q = (faux_bold_lw_px * 100.0).round().clamp(0.0, 65535.0) as u64;
                let cap_join = ((self.state.line_cap as u64) << 2) | (self.state.line_join as u64);
                font.uid ^ 0x5452_3200_0000_0000 ^ (lw_q << 16) ^ (cap_join << 40)
            } else {
                font.uid
            };
            let stroke_cap = self.state.line_cap;
            let stroke_join = self.state.line_join;
            let stroke_miter = self.state.miter_limit;
            let ko_active = self.state.text_knockout
                && self.hidden_depth == 0
                && ((do_fill && self.state.fill_alpha > 1e-6 && self.state.fill_alpha < 0.999)
                    || (do_stroke && self.state.stroke_alpha > 1e-6 && self.state.stroke_alpha < 0.999)
                    || self.state.blend_mode != BlendMode::Normal
                    || !self.text_ko_items.is_empty());
            let per_glyph_non_ko = !self.state.text_knockout
                && self.hidden_depth == 0
                && ((do_fill && self.state.fill_alpha < 0.999)
                    || (do_stroke && self.state.stroke_alpha < 0.999)
                    || self.state.blend_mode != BlendMode::Normal
                    || (do_fill && do_stroke && !same_fill_stroke));
            let mut combined_dev_path = Path::new();

            // Hoist invariant linear transform, scale_px, and area_scale ONCE per glyph run!
            // Fast translation-only path skips 3 matrix multiplies when `text_matrix` has identity linear part!
            let tm = self.state.text.text_matrix;
            let ctm = self.state.ctm;
            let tm_is_trans = tm.0[0] == 1.0 && tm.0[1] == 0.0 && tm.0[2] == 0.0 && tm.0[3] == 1.0;
            let (trm0, ctm_tm_lin) = if tm_is_trans && rise == 0.0 && hs == 1.0 {
                let tx0 = ctm.0[0] * tm.0[4] + ctm.0[2] * tm.0[5] + ctm.0[4];
                let ty0 = ctm.0[1] * tm.0[4] + ctm.0[3] * tm.0[5] + ctm.0[5];
                (
                    Matrix([ctm.0[0] * fs, ctm.0[1] * fs, ctm.0[2] * fs, ctm.0[3] * fs, tx0, ty0]),
                    [ctm.0[0], ctm.0[1], ctm.0[2], ctm.0[3]],
                )
            } else {
                let ctm_tm = ctm.concat(tm);
                (
                    ctm_tm.concat(Matrix([fs * hs, 0.0, 0.0, fs, 0.0, rise])),
                    [ctm_tm.0[0], ctm_tm.0[1], ctm_tm.0[2], ctm_tm.0[3]],
                )
            };
            let scale_px = trm0.avg_scale();
            let det_abs_g = trm0.det_abs() * 1e-6;
            let base_subpixel = fast_solid_fill && scale_px < 0.7;

            if base_subpixel && bbox[0] < bbox[2] && bbox[1] < bbox[3] {
                if !self.fill_batch.is_empty() {
                    self.flush_fill_batch();
                }
                self.ensure_clip_materialized();
                // Ultra-fast O(1) subpixel ink density loop: flat 4 KB L1D metrics + same-pixel batching!
                let [a, b_m, c_m, d_m, mut tx, mut ty] = trm0.0;
                let g00 = a * 0.001;
                let g01 = b_m * 0.001;
                let g10 = c_m * 0.001;
                let g11 = d_m * 0.001;
                let [ca, cb, cc, cd] = ctm_tm_lin;
                let sw = self.surface.width;
                let premul = self.surface.premul;
                let bx0 = bbox[0] as f64;
                let by0 = bbox[1] as f64;
                let bx1 = bbox[2] as f64;
                let by1 = bbox[3] as f64;
                let mut total_dx_t = 0.0f64;
                let mut total_dy_t = 0.0f64;
                let mut min_py = self.surface.dirty_y0;
                let mut max_py = self.surface.dirty_y1;

                if !font.is_type0 && !vertical && cs == 0.0 && ws == 0.0 {
                    // Ultra-hot flat 4 KB L1D table path for simple 1-byte fonts (zero `OnceLock` per char,
                    // batches consecutive glyphs hitting the same pixel into ONE pixel write!).
                    let metrics = font.simple_subpixel_metrics();
                    let fs_hs_001 = 0.001 * fs * hs;
                    let step_tx_unit = ca * fs_hs_001;
                    let step_ty_unit = cb * fs_hs_001;
                    let mut last_idx = usize::MAX;
                    let mut last_py = 0usize;
                    let mut acc_cov = 0.0f32;
                    let mut total_adv = 0.0f64;
                    let clip_ref = self.state.clip.as_deref();
                    let det_f32 = det_abs_g as f32;

                    for &code in bytes {
                        let (area_1000, adv_x, cx_g, cy_g) = metrics[code as usize];
                        if area_1000 > 0.0 {
                            let px_f = g00 * cx_g as f64 + g10 * cy_g as f64 + tx;
                            let py_f = g01 * cx_g as f64 + g11 * cy_g as f64 + ty;
                            if px_f >= bx0 && px_f < bx1 && py_f >= by0 && py_f < by1 {
                                let py = py_f as usize;
                                let idx = py * sw + (px_f as usize);
                                let cov = (area_1000 * det_f32).min(1.0);
                                if idx == last_idx {
                                    acc_cov = (acc_cov + cov).min(1.0);
                                } else {
                                    if last_idx != usize::MAX && acc_cov > 1e-6 {
                                        let mut c = acc_cov;
                                        if let Some(cl) = clip_ref { c *= cl.alpha_at_idx(last_idx); }
                                        let a_s = (c * opacity).clamp(0.0, 1.0);
                                        if a_s > 1e-6 {
                                            if let Some(ref mut rgb8) = self.surface.rgb8 {
                                                let off = last_idx * 3;
                                                blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                            } else {
                                                if last_py < min_py { min_py = last_py; }
                                                if last_py + 1 > max_py { max_py = last_py + 1; }
                                                blend_f32_pixel(&mut self.surface.pixels[last_idx], rgb, a_s, premul);
                                            }
                                        }
                                    }
                                    last_idx = idx;
                                    last_py = py;
                                    acc_cov = cov;
                                }
                            }
                        }
                        let adv_f = adv_x as f64;
                        total_adv += adv_f;
                        tx += step_tx_unit * adv_f;
                        ty += step_ty_unit * adv_f;
                    }
                    if last_idx != usize::MAX && acc_cov > 1e-6 {
                        let mut c = acc_cov;
                        if let Some(cl) = clip_ref { c *= cl.alpha_at_idx(last_idx); }
                        let a_s = (c * opacity).clamp(0.0, 1.0);
                        if a_s > 1e-6 {
                            if let Some(ref mut rgb8) = self.surface.rgb8 {
                                let off = last_idx * 3;
                                blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                            } else {
                                if last_py < min_py { min_py = last_py; }
                                if last_py + 1 > max_py { max_py = last_py + 1; }
                                blend_f32_pixel(&mut self.surface.pixels[last_idx], rgb, a_s, premul);
                            }
                        }
                    }
                    self.surface.dirty_y0 = min_py;
                    self.surface.dirty_y1 = max_py;
                    let dtx = total_adv * fs_hs_001;
                    self.state.text.text_matrix.0[4] += self.state.text.text_matrix.0[0] * dtx;
                    self.state.text.text_matrix.0[5] += self.state.text.text_matrix.0[1] * dtx;
                    return;
                }

                let mut emit_sub = |cg: &crate::font::CachedGlyph, is_space: bool| {
                    if cg.area_1000 > 0.0 {
                        let cx_g = 0.5 * (cg.bbox[0] + cg.bbox[2]) + cg.origin_offset.0;
                        let cy_g = 0.5 * (cg.bbox[1] + cg.bbox[3]) + cg.origin_offset.1;
                        let px_f = g00 * cx_g + g10 * cy_g + tx;
                        let py_f = g01 * cx_g + g11 * cy_g + ty;
                        if px_f >= bx0 && px_f < bx1 && py_f >= by0 && py_f < by1 {
                            let px = px_f as usize;
                            let py = py_f as usize;
                            let idx = py * sw + px;
                            let mut cov = (cg.area_1000 * det_abs_g).min(1.0) as f32;
                            if let Some(ref cl) = self.state.clip {
                                cov *= cl.alpha_at(px, py);
                            }
                            let a_s = (cov * opacity).clamp(0.0, 1.0);
                            if a_s > 1e-6 {
                                if let Some(ref mut rgb8) = self.surface.rgb8 {
                                    let off = idx * 3;
                                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                } else {
                                    if py < min_py { min_py = py; }
                                    if py + 1 > max_py { max_py = py + 1; }
                                    blend_f32_pixel(&mut self.surface.pixels[idx], rgb, a_s, premul);
                                }
                            }
                        }
                    }
                    let extra_ws = if is_space { ws } else { 0.0 };
                    let (dtx, dty) = if vertical {
                        (0.0, (cg.advance.1 * 0.001) * fs + cs + extra_ws)
                    } else {
                        (((cg.advance.0 * 0.001) * fs + cs + extra_ws) * hs, 0.0)
                    };
                    total_dx_t += dtx;
                    total_dy_t += dty;
                    tx += ca * dtx + cc * dty;
                    ty += cb * dtx + cd * dty;
                };

                if font.is_type0 {
                    if let Some(ref cm) = font.cmap {
                        if cm.is_identity {
                            // Zero-allocation Identity-H/V 2-byte big-endian CID loop!
                            for pair in bytes.chunks_exact(2) {
                                let cid = u16::from_be_bytes([pair[0], pair[1]]) as u32;
                                if let Some(cg) = font.get_cid_fast(cid) {
                                    emit_sub(cg, false);
                                } else {
                                    let cg = font.get_cid_cached(cid);
                                    emit_sub(&cg, false);
                                }
                            }
                        } else {
                            let is_1byte = cm.codespaces.iter().any(|c| c.len == 1 && 0x20 >= c.lo && 0x20 <= c.hi);
                            for (code, cid) in cm.decode_cids(bytes) {
                                if let Some(cg) = font.get_cid_fast(cid) {
                                    emit_sub(cg, is_1byte && code == 0x20);
                                } else {
                                    let cg = font.get_cid_cached(cid);
                                    emit_sub(&cg, is_1byte && code == 0x20);
                                }
                            }
                        }
                    } else {
                        for &b in bytes {
                            let cid = b as u32;
                            if let Some(cg) = font.get_cid_fast(cid) {
                                emit_sub(cg, b == 0x20);
                            } else {
                                let cg = font.get_cid_cached(cid);
                                emit_sub(&cg, b == 0x20);
                            }
                        }
                    }
                } else {
                    for &code in bytes {
                        let cg = font.get_simple_cached(code);
                        emit_sub(cg, code == 0x20);
                    }
                }
                self.surface.dirty_y0 = min_py;
                self.surface.dirty_y1 = max_py;
                self.state.text.text_matrix = self
                    .state
                    .text
                    .text_matrix
                    .concat(Matrix([1.0, 0.0, 0.0, 1.0, total_dx_t, total_dy_t]));
                return;
            }

            // Helper closure to advance text matrix after each glyph
            let advance_tm = |tm: &mut Matrix, adv: (f64, f64), is_space: bool| {
                let extra_ws = if is_space { ws } else { 0.0 };
                let (tx, ty) = if vertical {
                    (0.0, (adv.1 / 1000.0) * fs + cs + extra_ws)
                } else {
                    (((adv.0 / 1000.0) * fs + cs + extra_ws) * hs, 0.0)
                };
                *tm = tm.concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
            };

            let mut render_one = |interp: &mut Self, key_id: u32, cg: &crate::font::CachedGlyph, is_space: bool| {
                let trm = interp
                    .state
                    .ctm
                    .concat(interp.state.text.text_matrix)
                    .concat(Matrix([fs * hs, 0.0, 0.0, fs, 0.0, rise]));

                if !cg.path.is_empty() && bbox[0] < bbox[2] && bbox[1] < bbox[3] {
                    let gmat = trm.concat(Matrix([
                        0.001,
                        0.0,
                        0.0,
                        0.001,
                        cg.origin_offset.0 * 0.001,
                        cg.origin_offset.1 * 0.001,
                    ]));
                    let scale_px = trm.avg_scale();

                    if fast_solid_fill && scale_px < 0.7 && cg.area_1000 > 0.0 {
                        if !interp.fill_batch.is_empty() {
                            interp.flush_fill_batch();
                        }
                        interp.ensure_clip_materialized();
                        // Exact analytical O(1) subpixel ink density (zero flatten/raster/alloc!)
                        let cx_g = 0.5 * (cg.bbox[0] + cg.bbox[2]);
                        let cy_g = 0.5 * (cg.bbox[1] + cg.bbox[3]);
                        let (px_f, py_f) = gmat.transform(cx_g, cy_g);
                        if px_f >= bbox[0] as f64
                            && px_f < bbox[2] as f64
                            && py_f >= bbox[1] as f64
                            && py_f < bbox[3] as f64
                        {
                            let px = px_f as usize;
                            let py = py_f as usize;
                            let idx = py * interp.surface.width + px;
                            let mut cov = (cg.area_1000 * gmat.det_abs()).min(1.0) as f32;
                            if let Some(ref cl) = interp.state.clip {
                                cov *= cl.alpha_at(px, py);
                            }
                            let a_s = (cov * opacity).clamp(0.0, 1.0);
                            if a_s > 1e-6 {
                                if let Some(ref mut rgb8) = interp.surface.rgb8 {
                                    let off = idx * 3;
                                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                } else {
                                    let premul = interp.surface.premul;
                                    interp.surface.mark_dirty_rows(py, py + 1);
                                    blend_f32_pixel(&mut interp.surface.pixels[idx], rgb, a_s, premul);
                                }
                            }
                        }
                    } else if (fast_solid_fill || fast_solid_fill_stroke)
                        && scale_px >= 0.7
                        && scale_px <= 180.0
                        && gmat.0[1].abs() < 1e-6
                        && gmat.0[2].abs() < 1e-6
                        && (cg.bbox[2] - cg.bbox[0]).abs() * gmat.0[0].abs() <= 496.0
                        && (cg.bbox[3] - cg.bbox[1]).abs() * gmat.0[3].abs() <= 496.0
                    {
                        // Adaptive subpixel-quantized analytical glyph alpha mask cache up to 180 px:
                        // - `< 28 px`: full 4×4 subpixel grid (crisp `@1000` body text & `infinito` labels)
                        // - `28..72 px`: 2×4 subpixel grid (cuts cold `@4000` glyph misses in HALF while
                        //   keeping exact 1/4 px vertical baseline alignment across horizontal text lines!)
                        // - `>= 72 px`: 2×2 subpixel grid (still preserves vertical subpixel accuracy)
                        let (sx_steps, sy_steps, flat_tol) = if scale_px < 46.0 {
                            (4.0f64, 4.0f64, 0.06)
                        } else if scale_px < 72.0 {
                            (2.0f64, 4.0f64, 0.08)
                        } else {
                            (2.0f64, 2.0f64, 0.10)
                        };
                        let sx_q = (gmat.0[0] * 10000.0).round() as i32;
                        let sy_q = (gmat.0[3] * 10000.0).round() as i32;
                        let ix = gmat.0[4].floor().clamp(i32::MIN as f64 + 1024.0, i32::MAX as f64 - 1024.0) as i32;
                        let sub_x = (((gmat.0[4] - ix as f64) * sx_steps).floor() as i32)
                            .clamp(0, sx_steps as i32 - 1) as u8;
                        let (iy, sub_y) = if sy_steps <= 1.0 {
                            (
                                gmat.0[5]
                                    .floor()
                                    .clamp(i32::MIN as f64 + 1024.0, i32::MAX as f64 - 1024.0)
                                    as i32,
                                0u8,
                            )
                        } else {
                            let i = gmat.0[5]
                                .floor()
                                .clamp(i32::MIN as f64 + 1024.0, i32::MAX as f64 - 1024.0)
                                as i32;
                            let s = (((gmat.0[5] - i as f64) * sy_steps).floor() as i32)
                                .clamp(0, sy_steps as i32 - 1) as u8;
                            (i, s)
                        };
                        let mkey = (font_uid, key_id, sx_q, sy_q, sub_x, sub_y);
                        // RGB8 pages and isolated float group surfaces both keep painter's order
                        // in `fill_batch`; cold glyph masks are rasterized in parallel at flush.
                        let on_group = interp.surface.rgb8.is_none()
                            && interp.surface.isolated
                            && !interp.surface.knockout
                            && interp.surface.group_shape.is_none()
                            && interp.spec.is_none();
                        let can_batch = interp.surface.isolated
                            && !interp.surface.knockout
                            && interp.surface.group_shape.is_none()
                            && interp.spec.is_none()
                            && (interp.surface.rgb8.is_some() || on_group);
                        let surf_px = interp.surface.width.saturating_mul(interp.surface.height);

                        if let Some(cached) = interp.cache.glyph_masks.get(&mkey).cloned() {
                            let gmask = cached;
                            if gmask.w > 0 && gmask.h > 0 {
                                let gx0 = (ix as i64).saturating_add(gmask.dx as i64);
                                let gy0 = (iy as i64).saturating_add(gmask.dy as i64);
                                let sw = interp.surface.width;
                                let premul = interp.surface.premul;
                                let dy_lo = gy0.max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                                let dy_hi = gy0
                                    .saturating_add(gmask.h as i64)
                                    .max(bbox[1] as i64)
                                    .min(bbox[3] as i64) as usize;
                                let dx_lo = gx0.max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                                let dx_hi = gx0
                                    .saturating_add(gmask.w as i64)
                                    .max(bbox[0] as i64)
                                    .min(bbox[2] as i64) as usize;
                                if dy_lo < dy_hi && dx_lo < dx_hi {
                                    if can_batch && (on_group || !interp.fill_batch.is_empty() || surf_px >= 2_000_000) {
                                        interp.fill_batch.push(BandCmd::GlyphBlit {
                                            mask: gmask,
                                            gx0,
                                            gy0,
                                            dx_lo,
                                            dx_hi,
                                            dy_lo,
                                            dy_hi,
                                            rgb,
                                            opacity,
                                            clip: interp.state.clip.clone(),
                                            lazy_clips: interp.state.lazy_clips.clone(),
                                        });
                                        if interp.fill_batch.len() >= 4096 {
                                            interp.flush_fill_batch();
                                        }
                                    } else {
                                        if !interp.fill_batch.is_empty() {
                                            interp.flush_fill_batch();
                                        }
                                        interp.ensure_clip_materialized();
                                        let clip_ref = interp.state.clip.as_deref();
                                        let mr_start = (dy_lo as i64 - gy0) as usize;
                                        let mc_start = (dx_lo as i64 - gx0) as usize;
                                        let vis_w = dx_hi - dx_lo;
                                        let vis_h = dy_hi - dy_lo;
                                        let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        const INV255: f32 = 1.0 / 255.0;
                                        if let Some(ref mut rgb8) = interp.surface.rgb8 {
                                            if clip_ref.is_none() && opacity >= 0.999 {
                                                let sr32 = sr_u8 as u32;
                                                let sg32 = sg_u8 as u32;
                                                let sb32 = sb_u8 as u32;
                                                for dr in 0..vis_h {
                                                    let py = dy_lo + dr;
                                                    let srow = py * sw + dx_lo;
                                                    let mrow = (mr_start + dr) * gmask.w + mc_start;
                                                    let cov_row = &gmask.cov[mrow..mrow + vis_w];
                                                    for (dc, &c8) in cov_row.iter().enumerate() {
                                                        if c8 == 0 {
                                                            continue;
                                                        }
                                                        let off = (srow + dc) * 3;
                                                        if c8 == 255 {
                                                            rgb8[off] = sr_u8;
                                                            rgb8[off + 1] = sg_u8;
                                                            rgb8[off + 2] = sb_u8;
                                                        } else {
                                                            let a = c8 as u32;
                                                            let inv = 255u32 - a;
                                                            rgb8[off] = ((sr32 * a + rgb8[off] as u32 * inv + 127) / 255) as u8;
                                                            rgb8[off + 1] = ((sg32 * a + rgb8[off + 1] as u32 * inv + 127) / 255) as u8;
                                                            rgb8[off + 2] = ((sb32 * a + rgb8[off + 2] as u32 * inv + 127) / 255) as u8;
                                                        }
                                                    }
                                                }
                                            } else {
                                                for dr in 0..vis_h {
                                                    let py = dy_lo + dr;
                                                    let srow = py * sw;
                                                    let mrow = (mr_start + dr) * gmask.w + mc_start;
                                                    for dc in 0..vis_w {
                                                        let c8 = gmask.cov[mrow + dc];
                                                        if c8 == 0 {
                                                            continue;
                                                        }
                                                        let mut c = c8 as f32 * INV255;
                                                        let px = dx_lo + dc;
                                                        if let Some(cl) = clip_ref {
                                                            c *= cl.alpha_at(px, py);
                                                            if c <= 1e-6 {
                                                                continue;
                                                            }
                                                        }
                                                        let a_s = (c * opacity).clamp(0.0, 1.0);
                                                        if a_s <= 0.0 {
                                                            continue;
                                                        }
                                                        let off = (srow + px) * 3;
                                                        if a_s >= 0.99999 {
                                                            rgb8[off] = sr_u8;
                                                            rgb8[off + 1] = sg_u8;
                                                            rgb8[off + 2] = sb_u8;
                                                        } else {
                                                            blend_rgb8_pixel(
                                                                &mut rgb8[off..off + 3],
                                                                rgb[0],
                                                                rgb[1],
                                                                rgb[2],
                                                                a_s,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            interp.surface.mark_dirty_rows(dy_lo, dy_hi);
                                            for dr in 0..vis_h {
                                                let py = dy_lo + dr;
                                                let srow = py * sw;
                                                let mrow = (mr_start + dr) * gmask.w + mc_start;
                                                for dc in 0..vis_w {
                                                    let c8 = gmask.cov[mrow + dc];
                                                    if c8 == 0 {
                                                        continue;
                                                    }
                                                    let mut c = c8 as f32 * INV255;
                                                    let px = dx_lo + dc;
                                                    if let Some(cl) = clip_ref {
                                                        c *= cl.alpha_at(px, py);
                                                        if c <= 1e-6 {
                                                            continue;
                                                        }
                                                    }
                                                    let a_s = (c * opacity).clamp(0.0, 1.0);
                                                    if a_s <= 0.0 {
                                                        continue;
                                                    }
                                                    blend_f32_pixel(
                                                        &mut interp.surface.pixels[srow + px],
                                                        rgb,
                                                        a_s,
                                                        premul,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if can_batch && (on_group || surf_px >= 1_800_000 || !interp.fill_batch.is_empty()) {
                            // Cold glyph miss: defer rasterization to Stage 0 of `flush_fill_batch()`
                            // so all unique cold glyphs rasterize in parallel across all 10 CPU cores!
                            let job_idx = if let Some(&existing) = interp.pending_glyph_idx.get(&mkey) {
                                existing
                            } else {
                                let idx = interp.pending_glyphs.len();
                                let off_x = (sub_x as f64 + 0.5) / sx_steps;
                                let off_y = (sub_y as f64 + 0.5) / sy_steps;
                                interp.pending_glyphs.push(PendingGlyphJob {
                                    mkey,
                                    font: Arc::clone(&font),
                                    key_id,
                                    is_type0: font.is_type0,
                                    sx: gmat.0[0],
                                    sy: gmat.0[3],
                                    off_x,
                                    off_y,
                                    flat_tol,
                                    faux_bold: if fast_solid_fill_stroke {
                                        Some((faux_bold_lw_px, stroke_cap, stroke_join, stroke_miter))
                                    } else {
                                        None
                                    },
                                });
                                interp.pending_glyph_idx.insert(mkey, idx);
                                idx
                            };
                            interp.fill_batch.push(BandCmd::DeferredGlyph {
                                job_idx,
                                ix,
                                iy,
                                bbox,
                                rgb,
                                opacity,
                                clip: interp.state.clip.clone(),
                                lazy_clips: interp.state.lazy_clips.clone(),
                            });
                            if interp.fill_batch.len() >= 4096 || interp.pending_glyphs.len() >= 512 {
                                interp.flush_fill_batch();
                            }
                        } else {
                            let off_x = (sub_x as f64 + 0.5) / sx_steps;
                            let off_y = (sub_y as f64 + 0.5) / sy_steps;
                            let mut subs = std::mem::take(&mut interp.flat_scratch);
                            let gmask = rasterize_glyph_mask(
                                cg,
                                gmat.0[0],
                                gmat.0[3],
                                off_x,
                                off_y,
                                flat_tol,
                                if fast_solid_fill_stroke {
                                    Some((faux_bold_lw_px, stroke_cap, stroke_join, stroke_miter))
                                } else {
                                    None
                                },
                                &mut subs,
                            );
                            interp.flat_scratch = subs;
                            if interp.cache.glyph_masks.len() < 16384 {
                                interp.cache.charge_bytes(gmask.cov.len() + 64);
                                interp.cache.glyph_masks.insert(mkey, Arc::clone(&gmask));
                            }
                            if gmask.w > 0 && gmask.h > 0 {
                                let gx0 = (ix as i64).saturating_add(gmask.dx as i64);
                                let gy0 = (iy as i64).saturating_add(gmask.dy as i64);
                                let dy_lo = gy0.max(bbox[1] as i64).min(bbox[3] as i64) as usize;
                                let dy_hi = gy0
                                    .saturating_add(gmask.h as i64)
                                    .max(bbox[1] as i64)
                                    .min(bbox[3] as i64) as usize;
                                let dx_lo = gx0.max(bbox[0] as i64).min(bbox[2] as i64) as usize;
                                let dx_hi = gx0
                                    .saturating_add(gmask.w as i64)
                                    .max(bbox[0] as i64)
                                    .min(bbox[2] as i64) as usize;
                                if dy_lo < dy_hi && dx_lo < dx_hi {
                                    if !interp.fill_batch.is_empty() {
                                        interp.flush_fill_batch();
                                    }
                                    interp.ensure_clip_materialized();
                                    blit_glyph_mask_serial(
                                        &mut interp.surface,
                                        &gmask,
                                        gx0,
                                        gy0,
                                        dx_lo,
                                        dx_hi,
                                        dy_lo,
                                        dy_hi,
                                        rgb,
                                        opacity,
                                        interp.state.clip.as_deref(),
                                    );
                                }
                            }
                        }
                    } else {
                        if do_clip {
                            interp.text_clip_path.extend_transformed(&cg.path, gmat);
                        }
                        if interp.hidden_depth == 0 && (do_fill || do_stroke) {
                            if ko_active {
                                let subs_g = flatten_path(&cg.path, gmat, 0.15);
                                if !subs_g.is_empty() {
                                    if do_fill && (interp.state.fill_alpha > 1e-6 || interp.state.blend_mode != BlendMode::Normal) {
                                        let fill_subs = if do_stroke { subs_g.clone() } else { subs_g };
                                        let pat = interp.state.fill_pattern.clone();
                                        let alpha = interp.state.fill_alpha;
                                        interp.push_text_ko_group(false, rgb, pat, alpha, bbox, fill_subs);
                                    }
                                    if do_stroke && (interp.state.stroke_alpha > 1e-6 || interp.state.blend_mode != BlendMode::Normal) {
                                        let subs_s = flatten_path(&cg.path, gmat, 0.15);
                                        let scale = interp.state.ctm.avg_scale();
                                        let lw_px = if interp.state.line_width == 0.0 {
                                            interp.hairline_scale
                                        } else {
                                            (interp.state.line_width * scale).max(1e-6)
                                        };
                                        let (dashed, duty) = dash_subpaths(
                                            &subs_s,
                                            &interp.state.dash_array,
                                            interp.state.dash_phase,
                                            scale,
                                            interp.state.line_cap,
                                            lw_px,
                                            None,
                                        );
                                        if duty > 0.0 && !dashed.is_empty() {
                                            let polys = stroke_to_polygons(
                                                &dashed,
                                                lw_px,
                                                interp.state.line_cap,
                                                interp.state.line_join,
                                                interp.state.miter_limit,
                                            );
                                            if !polys.is_empty() {
                                                let pat = interp.state.stroke_pattern.clone();
                                                let alpha = interp.state.stroke_alpha * duty;
                                                interp.push_text_ko_group(true, stroke_rgb, pat, alpha, bbox, polys);
                                            }
                                        }
                                    }
                                }
                            } else if per_glyph_non_ko {
                                let subs_g = flatten_path(&cg.path, gmat, 0.15);
                                if !subs_g.is_empty() {
                                    interp.paint_text_subpaths_immediate(&subs_g, bbox, do_fill, do_stroke, rgb, resources);
                                }
                            } else {
                                combined_dev_path.extend_transformed(&cg.path, gmat);
                            }
                        }
                    }
                }
                advance_tm(&mut interp.state.text.text_matrix, cg.advance, is_space);
            };

            if font.is_type0 {
                if let Some(ref cm) = font.cmap {
                    if cm.is_identity {
                        for pair in bytes.chunks_exact(2) {
                            let cid = u16::from_be_bytes([pair[0], pair[1]]) as u32;
                            if let Some(cg) = font.get_cid_fast(cid) {
                                render_one(self, cid, cg, false);
                            } else {
                                let cg = font.get_cid_cached(cid);
                                render_one(self, cid, &cg, false);
                            }
                        }
                    } else {
                        // ISO 32000-1 §9.3.3: Tw word spacing ONLY applies to single-byte code 0x20, NOT multi-byte codes!
                        let is_1byte_cmap = cm.codespaces.iter().any(|cs| cs.len == 1 && 0x20 >= cs.lo && 0x20 <= cs.hi);
                        for (code, cid) in cm.decode_cids(bytes) {
                            if let Some(cg) = font.get_cid_fast(cid) {
                                render_one(self, cid, cg, is_1byte_cmap && code == 0x20);
                            } else {
                                let cg = font.get_cid_cached(cid);
                                render_one(self, cid, &cg, is_1byte_cmap && code == 0x20);
                            }
                        }
                    }
                } else {
                    for &b in bytes {
                        let cid = b as u32;
                        if let Some(cg) = font.get_cid_fast(cid) {
                            render_one(self, cid, cg, b == 0x20);
                        } else {
                            let cg = font.get_cid_cached(cid);
                            render_one(self, cid, &cg, b == 0x20);
                        }
                    }
                }
            } else {
                for &code in bytes {
                    let cg = font.get_simple_cached(code);
                    render_one(self, code as u32, cg, code == 0x20);
                }
            }

            if self.hidden_depth == 0 && !combined_dev_path.is_empty() && bbox[0] < bbox[2] && bbox[1] < bbox[3] {
                let subs = flatten_path(&combined_dev_path, Matrix::IDENTITY, 0.15);
                self.paint_text_subpaths_immediate(&subs, bbox, do_fill, do_stroke, rgb, resources);
            }
            return;
        }

        // Type 3 font fallback (ISO 32000-1 §9.3.6: `Tr` text rendering mode does NOT affect Type 3 fonts!)
        self.ensure_clip_materialized();
        let glyphs = font.decode_glyphs(bytes);
        let mut combined_dev_path = Path::new();

        for (gi, g) in glyphs.into_iter().enumerate() {
            let is_space = bytes.get(gi) == Some(&0x20);
            let trm = self
                .state
                .ctm
                .concat(self.state.text.text_matrix)
                .concat(Matrix([fs * hs, 0.0, 0.0, fs, 0.0, rise]));

            if let Some((ref t3_st, t3_mat, ref t3_res)) = g.type3_stream {
                const MAX_TOTAL_TYPE3_CALLS: usize = 50_000;
                let skip_none = self.state.fill_pattern.is_none()
                    && self.state.fill_cs.is_none_colorant();
                if self.hidden_depth == 0
                    && !skip_none
                    && self.form_depth < MAX_FORM_DEPTH
                    && (t3_st.obj_num == 0 || !self.active_forms.contains(&t3_st.obj_num))
                {
                    let glyph_ctm = trm.concat(t3_mat);
                    let need_isolated_d1 = self.state.fill_alpha < 0.9999
                        || self.state.blend_mode != BlendMode::Normal
                        || self.state.soft_mask.is_some()
                        || self.surface.knockout;
                    let can_cache_d1 = t3_st.obj_num != 0 && self.state.fill_pattern.is_none();
                    let ix = glyph_ctm.0[4].floor() as i32;
                    let iy = glyph_ctm.0[5].floor() as i32;
                    let sub_x = ((glyph_ctm.0[4] - ix as f64) * 4.0).floor().clamp(0.0, 3.0) as u8;
                    let sub_y = ((glyph_ctm.0[5] - iy as f64) * 4.0).floor().clamp(0.0, 3.0) as u8;
                    let t3_mask_key = (
                        t3_st.obj_num,
                        (glyph_ctm.0[0] * 100_000.0).round() as i64,
                        (glyph_ctm.0[1] * 100_000.0).round() as i64,
                        (glyph_ctm.0[2] * 100_000.0).round() as i64,
                        (glyph_ctm.0[3] * 100_000.0).round() as i64,
                        sub_x,
                        sub_y,
                    );

                    // Fast cached uncolored (`d1`) Type 3 glyph mask hit: O(1) blit, zero `total_form_calls`
                    // consumption, eliminates silent truncation on dense >50k Type 3 glyph pages!
                    if can_cache_d1 {
                        if let Some(cm) = self.cache.type3_glyph_masks.get(&t3_mask_key).cloned() {
                            if cm.w > 0 && cm.h > 0 {
                                let dst_x0 = ix + cm.dx;
                                let dst_y0 = iy + cm.dy;
                                self.flush_pending_clip_fill();
                                self.surface.ensure_bg();
                                let cbb = self.clip_bbox();
                                let rgb = self.state.fill_rgb();
                                let opacity = self.state.fill_alpha;
                                let mode = self.state.blend_mode;
                                let clip = self.state.clip.as_deref();
                                let smask = self.state.soft_mask.as_deref();
                                let sw = self.surface.width;
                                for my in 0..cm.h {
                                    let py = dst_y0 + my as i32;
                                    if py < cbb[1] as i32 || py >= cbb[3] as i32 {
                                        continue;
                                    }
                                    let pyu = py as usize;
                                    let srow = pyu * sw;
                                    let mrow = my * cm.w;
                                    for mx in 0..cm.w {
                                        let cv = cm.cov[mrow + mx];
                                        if cv == 0 {
                                            continue;
                                        }
                                        let px = dst_x0 + mx as i32;
                                        if px < cbb[0] as i32 || px >= cbb[2] as i32 {
                                            continue;
                                        }
                                        let pxu = px as usize;
                                        let mut cov = cv as f32 * (1.0 / 255.0);
                                        if let Some(cl) = clip {
                                            cov *= cl.alpha_at(pxu, pyu);
                                            if cov <= 1e-6 {
                                                continue;
                                            }
                                        }
                                        self.surface.composite_pixel(srow + pxu, rgb, cov, opacity, mode, smask);
                                    }
                                }
                            }
                            // Advance text matrix below
                            let w_add = if is_space { ws } else { 0.0 };
                            let (tx, ty) = if vertical {
                                (0.0, (g.advance.1 / 1000.0) * fs + cs + w_add)
                            } else {
                                (((g.advance.0 / 1000.0) * fs + cs + w_add) * hs, 0.0)
                            };
                            self.state.text.text_matrix = self
                                .state
                                .text
                                .text_matrix
                                .concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
                            continue;
                        }
                    }

                    if self.total_form_calls < MAX_TOTAL_TYPE3_CALLS {
                        self.total_form_calls += 1;
                        let body_opt: Option<Arc<[u8]>> = if t3_st.obj_num != 0 {
                            if let Some(hit) = self.cache.type3_streams.get(&t3_st.obj_num) {
                                Some(Arc::clone(hit))
                            } else if let Ok(mut dec) = self.doc.decode_stream(t3_st, 4 * 1024 * 1024) {
                                while dec.last().map_or(false, |b| b.is_ascii_whitespace()) {
                                    dec.pop();
                                }
                                let arc: Arc<[u8]> = Arc::from(dec);
                                if self.cache.type3_streams.len() < 1024 {
                                    self.cache.charge_bytes(arc.len() + 32);
                                    self.cache.type3_streams.insert(t3_st.obj_num, Arc::clone(&arc));
                                }
                                Some(arc)
                            } else {
                                None
                            }
                        } else {
                            self.doc
                                .decode_stream(t3_st, 4 * 1024 * 1024)
                                .ok()
                                .map(|mut dec| {
                                    while dec.last().map_or(false, |b| b.is_ascii_whitespace()) {
                                        dec.pop();
                                    }
                                    Arc::from(dec)
                                })
                        };

                        if let Some(body) = body_opt {
                            let extra_calls = body.len() / 2048;
                            self.total_form_calls = self.total_form_calls.saturating_add(extra_calls);
                            let res_use = if t3_res.as_dict().map(|d| !d.is_empty()).unwrap_or(false) {
                                t3_res
                            } else {
                                resources
                            };

                            // `A3-ALTO-08` (ISO 32000-1 §9.6.5 & §11.7.4.4): uncolored `d1` Type 3 glyph
                            // must compose ONCE as a single unified shape mask when alpha < 1 / BM != Normal /
                            // SMask / Knockout — and we also cache small `d1` glyph masks to beat >50k calls!
                            let d1_bbox_opt = parse_type3_d1_bbox(&body);
                            let use_mask_surface = d1_bbox_opt.is_some()
                                && (need_isolated_d1 || (can_cache_d1 && self.cache.type3_glyph_masks.len() < 4096));

                            let mut rendered_via_mask = false;
                            if use_mask_surface {
                                let cbb = self.clip_bbox();
                                let [gx0, gy0, gx1, gy1] = if let Some(d1bb) = d1_bbox_opt {
                                    if (d1bb[2] - d1bb[0]).abs() > 1e-6 && (d1bb[3] - d1bb[1]).abs() > 1e-6 {
                                        let cs4 = [
                                            glyph_ctm.transform(d1bb[0], d1bb[1]),
                                            glyph_ctm.transform(d1bb[2], d1bb[1]),
                                            glyph_ctm.transform(d1bb[2], d1bb[3]),
                                            glyph_ctm.transform(d1bb[0], d1bb[3]),
                                        ];
                                        let mnx = cs4.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                        let mxx = cs4.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                        let mny = cs4.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                                        let mxy = cs4.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                                        let pad = (self.state.line_width * glyph_ctm.avg_scale()).ceil().clamp(2.0, 32.0);
                                        [
                                            ((mnx - pad).floor().max(0.0) as usize).min(self.surface.width),
                                            ((mny - pad).floor().max(0.0) as usize).min(self.surface.height),
                                            ((mxx + pad).ceil().max(0.0) as usize).min(self.surface.width),
                                            ((mxy + pad).ceil().max(0.0) as usize).min(self.surface.height),
                                        ]
                                    } else {
                                        cbb
                                    }
                                } else {
                                    cbb
                                };
                                let mw = gx1.saturating_sub(gx0);
                                let mh = gy1.saturating_sub(gy0);
                                if mw > 0 && mh > 0 && mw.saturating_mul(mh) <= 1_000_000 && (need_isolated_d1 || mw.saturating_mul(mh) <= 65_536) {
                                    rendered_via_mask = true;
                                    let mask_surf = Surface {
                                        width: mw,
                                        height: mh,
                                        pixels: vec![[0.0, 0.0, 0.0, 0.0]; mw * mh],
                                        rgb8: None,
                                        initial_backdrop: None,
                                        group_shape: None,
                                        group_alpha: None,
                                        isolated: true,
                                        knockout: false,
                                        pending_bg: None,
                                        premul: false,
                                        dirty_y0: 0,
                                        dirty_y1: mh,
                                    };
                                    self.flush_pending_clip_fill();
                                    let saved_surf = std::mem::replace(&mut self.surface, mask_surf);
                                    let saved_state = self.state.clone();
                                    let saved_path = std::mem::take(&mut self.path);
                                    let saved_clip = self.pending_clip.take();
                                    let saved_d1 = self.in_type3_d1;

                                    self.in_type3_d1 = false;
                                    let mut shift_ctm = glyph_ctm;
                                    shift_ctm.0[4] -= gx0 as f64;
                                    shift_ctm.0[5] -= gy0 as f64;
                                    self.state.ctm = shift_ctm;
                                    self.state.clip = None;
                                    self.state.lazy_clips = None;
                                    self.state.soft_mask = None;
                                    self.state.fill_alpha = 1.0;
                                    self.state.stroke_alpha = 1.0;
                                    self.state.blend_mode = BlendMode::Normal;
                                    self.state.fill_cs = ColorSpace::DeviceRGB;
                                    self.state.fill_color = vec![1.0, 1.0, 1.0];
                                    self.state.fill_pattern = None;
                                    self.state.stroke_cs = ColorSpace::DeviceRGB;
                                    self.state.stroke_color = vec![1.0, 1.0, 1.0];
                                    self.state.stroke_pattern = None;

                                    self.form_depth += 1;
                                    if t3_st.obj_num != 0 {
                                        self.active_forms.push(t3_st.obj_num);
                                    }
                                    let _ = self.execute_stream(&body, res_use);
                                    self.flush_pending_clip_fill();
                                    if t3_st.obj_num != 0 {
                                        self.active_forms.pop();
                                    }
                                    self.form_depth -= 1;

                                    let done_mask = std::mem::replace(&mut self.surface, saved_surf);
                                    self.in_type3_d1 = saved_d1;
                                    self.state = saved_state;
                                    self.path = saved_path;
                                    self.pending_clip = saved_clip;

                                    // Compute tight non-zero bbox for caching & fast blitting
                                    let mut tx0 = mw;
                                    let mut ty0 = mh;
                                    let mut tx1 = 0usize;
                                    let mut ty1 = 0usize;
                                    for y in 0..mh {
                                        let row = y * mw;
                                        for x in 0..mw {
                                            if done_mask.pixels[row + x][3] > 1e-4 {
                                                if x < tx0 { tx0 = x; }
                                                if x + 1 > tx1 { tx1 = x + 1; }
                                                if y < ty0 { ty0 = y; }
                                                if y + 1 > ty1 { ty1 = y + 1; }
                                            }
                                        }
                                    }
                                    if tx0 < tx1 && ty0 < ty1 {
                                        let tw = tx1 - tx0;
                                        let th = ty1 - ty0;
                                        if let Some(pat_name) = self.state.fill_pattern.clone() {
                                            let mut cov_f = Vec::with_capacity(tw * th);
                                            for y in ty0..ty1 {
                                                let row = y * mw;
                                                for x in tx0..tx1 {
                                                    cov_f.push(done_mask.pixels[row + x][3].clamp(0.0, 1.0));
                                                }
                                            }
                                            let cmask = crate::render::raster::CoverageMask {
                                                x0: gx0 + tx0,
                                                y0: gy0 + ty0,
                                                x1: gx0 + tx1,
                                                y1: gy0 + ty1,
                                                cov: cov_f,
                                            };
                                            let alpha = self.state.fill_alpha;
                                            let _ = crate::render::pattern::paint_pattern(
                                                self, &pat_name, resources, &cmask, alpha, false,
                                            );
                                        } else {
                                            let mut cov_u8 = Vec::with_capacity(tw * th);
                                            for y in ty0..ty1 {
                                                let row = y * mw;
                                                for x in tx0..tx1 {
                                                    cov_u8.push((done_mask.pixels[row + x][3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                                                }
                                            }
                                            let rgb = self.state.fill_rgb();
                                            let opacity = self.state.fill_alpha;
                                            let mode = self.state.blend_mode;
                                            let clip = self.state.clip.as_deref();
                                            let smask = self.state.soft_mask.as_deref();
                                            self.surface.ensure_bg();
                                            let sw = self.surface.width;
                                            for y in 0..th {
                                                let pyu = gy0 + ty0 + y;
                                                if pyu < cbb[1] || pyu >= cbb[3] {
                                                    continue;
                                                }
                                                let srow = pyu * sw;
                                                let mrow = y * tw;
                                                for x in 0..tw {
                                                    let cv = cov_u8[mrow + x];
                                                    if cv == 0 {
                                                        continue;
                                                    }
                                                    let pxu = gx0 + tx0 + x;
                                                    if pxu < cbb[0] || pxu >= cbb[2] {
                                                        continue;
                                                    }
                                                    let mut cov = cv as f32 * (1.0 / 255.0);
                                                    if let Some(cl) = clip {
                                                        cov *= cl.alpha_at(pxu, pyu);
                                                        if cov <= 1e-6 {
                                                            continue;
                                                        }
                                                    }
                                                    self.surface.composite_pixel(srow + pxu, rgb, cov, opacity, mode, smask);
                                                }
                                            }
                                            if can_cache_d1
                                                && tw.saturating_mul(th) <= 65_536
                                                && self.cache.type3_glyph_masks.len() < 4096
                                                && gx0 > 0
                                                && gy0 > 0
                                                && gx1 < self.surface.width
                                                && gy1 < self.surface.height
                                            {
                                                let cm = Arc::new(CachedGlyphMask {
                                                    dx: (gx0 + tx0) as i32 - ix,
                                                    dy: (gy0 + ty0) as i32 - iy,
                                                    w: tw,
                                                    h: th,
                                                    cov: cov_u8,
                                                });
                                                self.cache.charge_bytes(tw * th + 64);
                                                self.cache.type3_glyph_masks.insert(t3_mask_key, cm);
                                            }
                                        }
                                    } else if can_cache_d1 && self.cache.type3_glyph_masks.len() < 4096 {
                                        let cm = Arc::new(CachedGlyphMask {
                                            dx: 0,
                                            dy: 0,
                                            w: 0,
                                            h: 0,
                                            cov: Vec::new(),
                                        });
                                        self.cache.type3_glyph_masks.insert(t3_mask_key, cm);
                                    }
                                }
                            }

                            if !rendered_via_mask {
                                let saved_state = self.state.clone();
                                let saved_path = std::mem::take(&mut self.path);
                                let saved_clip = self.pending_clip.take();
                                let saved_d1 = self.in_type3_d1;
                                self.in_type3_d1 = false;
                                self.state.ctm = glyph_ctm;
                                self.form_depth += 1;
                                if t3_st.obj_num != 0 {
                                    self.active_forms.push(t3_st.obj_num);
                                }
                                let _ = self.execute_stream(&body, res_use);
                                if t3_st.obj_num != 0 {
                                    self.active_forms.pop();
                                }
                                self.form_depth -= 1;
                                self.in_type3_d1 = saved_d1;
                                self.state = saved_state;
                                self.path = saved_path;
                                self.pending_clip = saved_clip;
                            }
                        }
                    }
                }
            } else if let Some(ref gpath) = g.path {
                if !gpath.is_empty() {
                    let gmat = trm.concat(Matrix([
                        0.001,
                        0.0,
                        0.0,
                        0.001,
                        g.origin_offset.0 * 0.001,
                        g.origin_offset.1 * 0.001,
                    ]));
                    if do_clip {
                        self.text_clip_path.extend_transformed(gpath, gmat);
                    }
                    if self.hidden_depth == 0 && (do_fill || do_stroke) {
                        combined_dev_path.extend_transformed(gpath, gmat);
                    }
                }
            }

            let w_add = if is_space { ws } else { 0.0 };
            let (tx, ty) = if vertical {
                (0.0, (g.advance.1 / 1000.0) * fs + cs + w_add)
            } else {
                (((g.advance.0 / 1000.0) * fs + cs + w_add) * hs, 0.0)
            };
            self.state.text.text_matrix = self
                .state
                .text
                .text_matrix
                .concat(Matrix([1.0, 0.0, 0.0, 1.0, tx, ty]));
        }

        if self.hidden_depth == 0 && !combined_dev_path.is_empty() {
            let bbox = self.clip_bbox();
            if bbox[0] < bbox[2] && bbox[1] < bbox[3] {
                let subs = flatten_path(&combined_dev_path, Matrix::IDENTITY, 0.15);
                if do_fill {
                    if let Some(mask) = rasterize_subpaths(
                        &subs,
                        self.surface.width,
                        self.surface.height,
                        bbox,
                        FillRule::NonZero,
                    ) {
                        if let Some(pat_name) = self.state.fill_pattern.clone() {
                            let alpha = self.state.fill_alpha;
                            let _ = crate::render::pattern::paint_pattern(
                                self, &pat_name, resources, &mask, alpha, false,
                            );
                        } else {
                            let rgb = self.state.fill_rgb();
                            fill_surface_solid(
                                &mut self.surface,
                                &mask,
                                rgb,
                                self.state.fill_alpha,
                                self.state.blend_mode,
                                self.state.clip.as_deref(),
                                self.state.soft_mask.as_deref(),
                            );
                        }
                    }
                }
                if do_stroke {
                    let scale = self.state.ctm.avg_scale();
                    let lw_px = if self.state.line_width == 0.0 { 1.0 } else { (self.state.line_width * scale).max(1e-6) };
                    let polys = stroke_to_polygons(
                        &subs,
                        lw_px,
                        self.state.line_cap,
                        self.state.line_join,
                        self.state.miter_limit,
                    );
                    if let Some(mask) = rasterize_subpaths(
                        &polys,
                        self.surface.width,
                        self.surface.height,
                        bbox,
                        FillRule::NonZero,
                    ) {
                        let rgb = self.state.stroke_rgb();
                        fill_surface_solid(
                            &mut self.surface,
                            &mask,
                            rgb,
                            self.state.stroke_alpha,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                    }
                }
            }
        }
    }

    fn exec_shading(&mut self, name: &[u8], resources: &PdfObj) {
        if self.substrip_layer.active {
            self.substrip_layer.flush(&mut self.surface);
        }
        self.ensure_clip_materialized();
        self.surface.ensure_bg();
        let Some(sh_dict_raw) = resources.dict_get(b"Shading") else {
            return;
        };
        let Ok(sh_dict) = self.doc.resolve(sh_dict_raw) else {
            return;
        };
        let Some(entry_raw) = sh_dict.dict_get(name) else {
            return;
        };
        let ctm = self.state.ctm;
        let opacity = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let clip = self.state.clip.clone();
        let smask = self.state.soft_mask.clone();
        let page_inv = self.page_inv;
        let _ = crate::render::shading::paint_shading(
            self.doc,
            entry_raw,
            resources,
            ctm,
            page_inv.as_ref(),
            &mut self.surface,
            None,
            clip.as_deref(),
            opacity,
            mode,
            smask.as_deref(),
            false,
        );
    }

    /// ISO 32000-1 §11.7.4.4: Combined fill-and-stroke (`B`/`B*`/`b`/`b*`) is a single graphics object.
    /// When transparent, non-Normal blend, soft-masked, or inside a non-isolated/knockout group,
    /// fill and stroke are composited inside an implicit non-isolated knockout group so the stroke
    /// knocks out the underlying fill rather than blending over it.
    fn paint_fill_and_stroke(&mut self, rule: FillRule, resources: &PdfObj) {
        if self.path.is_empty() {
            return;
        }
        let needs_knockout = self.state.stroke_alpha < 0.9999
            || self.state.fill_alpha < 0.9999
            || self.state.blend_mode != BlendMode::Normal
            || self.state.soft_mask.is_some()
            || self.state.stroke_pattern.is_some()
            || !self.surface.isolated
            || self.surface.knockout;

        if !needs_knockout {
            self.paint_fill_inner(rule, resources, false);
            self.paint_stroke(resources);
            return;
        }

        self.flush_pending_clip_fill();
        self.surface.promote_to_f32();
        let saved_smask = self.state.soft_mask.take();
        let child_surf = Surface::new_group(&self.surface, false, true);
        let parent_surf = std::mem::replace(&mut self.surface, child_surf);

        self.paint_fill_inner(rule, resources, false);
        self.paint_stroke(resources);

        let finished_child = std::mem::replace(&mut self.surface, parent_surf);
        self.surface.composite_group(
            &finished_child,
            1.0,
            BlendMode::Normal,
            saved_smask.as_deref(),
        );
        self.state.soft_mask = saved_smask;
    }

    #[inline]
    fn resources_has_default_cs(resources: &PdfObj) -> bool {
        let Some(cs_raw) = resources.dict_get(b"ColorSpace") else {
            return false;
        };
        if let Some(d) = cs_raw.as_dict() {
            d.iter().any(|(k, _)| {
                matches!(k.as_slice(), b"DefaultGray" | b"DefaultRGB" | b"DefaultCMYK")
            })
        } else {
            matches!(cs_raw, PdfObj::Ref(..))
        }
    }

    fn resolve_default_cs(
        &mut self,
        default_key: &[u8],
        fallback: ColorSpace,
        expected_n: usize,
        resources: &PdfObj,
    ) -> ColorSpace {
        if let Some(cs_dict_raw) = resources.dict_get(b"ColorSpace") {
            let cs_arc;
            let cs_dict: &PdfObj = if matches!(cs_dict_raw, PdfObj::Ref(..)) {
                match self.doc.resolve_arc(cs_dict_raw) {
                    Ok(a) => {
                        cs_arc = a;
                        &cs_arc
                    }
                    Err(_) => return fallback,
                }
            } else {
                cs_dict_raw
            };
            if let Some(entry) = cs_dict.dict_get(default_key) {
                if !matches!(
                    entry.as_name(),
                    Some(b"DeviceGray" | b"DeviceRGB" | b"DeviceCMYK" | b"G" | b"RGB" | b"CMYK" | b"Pattern")
                ) {
                    if let Ok(cs) = self.resolve_colorspace_cached(entry, resources) {
                        if cs.num_components() == expected_n {
                            return cs;
                        }
                    }
                }
            }
        }
        fallback
    }

    fn resolve_colorspace_cached(&mut self, obj: &PdfObj, resources: &PdfObj) -> Result<ColorSpace> {
        let mut cache_key: Option<u32> = None;
        let mut inline_hash: Option<u64> = None;
        if let Some((n, _)) = obj.as_ref() {
            cache_key = Some(n);
        } else if let Some(name) = obj.as_name() {
            match name {
                b"DeviceGray" => {
                    return Ok(self.resolve_default_cs(
                        b"DefaultGray",
                        ColorSpace::DeviceGray,
                        1,
                        resources,
                    ));
                }
                b"DeviceRGB" => {
                    return Ok(self.resolve_default_cs(
                        b"DefaultRGB",
                        ColorSpace::DeviceRGB,
                        3,
                        resources,
                    ));
                }
                b"DeviceCMYK" => {
                    return Ok(self.resolve_default_cs(
                        b"DefaultCMYK",
                        ColorSpace::DeviceCMYK,
                        4,
                        resources,
                    ));
                }
                b"Pattern" => return Ok(ColorSpace::Pattern(None)),
                _ => {
                    let mut found_in_res = false;
                    if let Some(cs_dict_raw) = resources.dict_get(b"ColorSpace") {
                        if let Ok(cs_dict) = self.doc.resolve_arc(cs_dict_raw) {
                            if let Some(entry) = cs_dict.dict_get(name) {
                                found_in_res = true;
                                if let Some((n, _)) = entry.as_ref() {
                                    cache_key = Some(n);
                                } else if let Some(arr) = entry.as_array() {
                                    if arr.len() >= 2 && arr[0].as_name() == Some(b"ICCBased") {
                                        if let Some((n, _)) = arr[1].as_ref() {
                                            cache_key = Some(n | 0x8000_0000);
                                        }
                                    } else {
                                        inline_hash = Some(hash_pdf_obj_for_cache(entry, 0));
                                    }
                                }
                            }
                        }
                    }
                    if !found_in_res {
                        match name {
                            b"G" => {
                                return Ok(self.resolve_default_cs(
                                    b"DefaultGray",
                                    ColorSpace::DeviceGray,
                                    1,
                                    resources,
                                ));
                            }
                            b"RGB" => {
                                return Ok(self.resolve_default_cs(
                                    b"DefaultRGB",
                                    ColorSpace::DeviceRGB,
                                    3,
                                    resources,
                                ));
                            }
                            b"CMYK" => {
                                return Ok(self.resolve_default_cs(
                                    b"DefaultCMYK",
                                    ColorSpace::DeviceCMYK,
                                    4,
                                    resources,
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
        } else if matches!(obj, PdfObj::Array(_)) {
            inline_hash = Some(hash_pdf_obj_for_cache(obj, 0));
        }
        if let Some(k) = cache_key {
            if let Some(hit) = self.cache.color_spaces.get(&k) {
                return Ok(hit.clone());
            }
        }
        if let Some(h) = inline_hash {
            if let Some(hit) = self.cache.inline_color_spaces.get(&h) {
                return Ok(hit.clone());
            }
        }
        let cs = ColorSpace::from_obj(self.doc, obj, Some(resources))?;
        if let Some(k) = cache_key {
            if self.cache.color_spaces.len() < 1024 {
                self.cache.color_spaces.insert(k, cs.clone());
            }
        } else if let Some(h) = inline_hash {
            if self.cache.inline_color_spaces.len() >= 1024 {
                self.cache.inline_color_spaces.clear();
            }
            self.cache.inline_color_spaces.insert(h, cs.clone());
        }
        Ok(cs)
    }

    fn paint_fill(&mut self, rule: FillRule, resources: &PdfObj) {
        self.paint_fill_inner(rule, resources, true);
    }

    fn paint_fill_inner(&mut self, rule: FillRule, resources: &PdfObj, allow_batch: bool) {
        if self.path.is_empty() {
            return;
        }
        if self.substrip_layer.active {
            self.substrip_layer.flush(&mut self.surface);
        }
        // `A3-ALTO-09` (ISO 32000-1 §8.6.6.4–5): `/Separation /None` and all-`/None` `/DeviceN` paint nothing.
        if self.state.fill_pattern.is_none() && self.state.fill_cs.is_none_colorant() {
            return;
        }
        let bbox = self.clip_bbox();
        if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
            return;
        }

        // Fast deferred opaque fill for shrinking clip chains (`cebolla`!):
        // When an opaque normal-blend solid fill covers the ENTIRE active `clip.bbox`,
        // record it as `clip.pending_fill` in O(1); lost rings commit automatically when clip shrinks!
        if self.state.fill_pattern.is_none()
            && self.state.fill_alpha >= 0.9999
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout
            && (self.state.clip.is_some() || self.state.lazy_clips.is_some())
            && path_covers_bbox(&self.path, self.state.ctm, bbox)
        {
            if !self.fill_batch.is_empty() {
                self.flush_fill_batch();
            }
            self.ensure_clip_materialized();
            if self.dash_layer.active {
                self.surface.ensure_bg();
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            self.deferred_clip.pending_fill = Some(self.state.fill_rgb());
            return;
        }

        let fast_solid = self.state.fill_pattern.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout
            && self.surface.group_shape.is_none();

        // Subpixel union batching for tiny opaque Normal-blend axis-aligned rectangles (`re f` / 4-pt rect `f`):
        // When an 8×8 subpixel union layer is already active with the same color OR the rect is subpixel-sized
        // (`<= 0.75×0.75 px`), union its exact 8×8 subpixel bitmask into `dash_layer` instead of flushing
        // and SrcOver-blending (eliminates both `(1 - a)^N` edge bloat and interior SrcOver seams when
        // micro-disks and micro-squares are interleaved, e.g. CAD hatch / `helipuerto`!).
        if fast_solid
            && self.state.fill_alpha >= 0.9999
            && self.pending_clip.is_none()
            && self.path.ops.len() <= 6
            && self.surface.width.saturating_mul(self.surface.height) <= 4_000_000
        {
            if let Some([rx0, ry0, rx1, ry1]) = extract_axis_aligned_rect(&self.path, self.state.ctm) {
                let rw = rx1 - rx0;
                let rh = ry1 - ry0;
                let rgb = self.state.fill_rgb();
                let same_active = self.dash_layer.active
                    && self.dash_layer.is_disk_mask
                    && (self.dash_layer.rgb[0] - rgb[0]).abs() < 1e-5
                    && (self.dash_layer.rgb[1] - rgb[1]).abs() < 1e-5
                    && (self.dash_layer.rgb[2] - rgb[2]).abs() < 1e-5;
                if (same_active && rw <= 4.0 && rh <= 4.0) || (rw <= 0.75 && rh <= 0.75) {
                    if !self.fill_batch.is_empty() {
                        self.flush_fill_batch();
                    }
                    self.ensure_clip_materialized();
                    if self.deferred_clip.is_active() {
                        self.surface.ensure_bg();
                        flush_clip_pending_fill(
                            &mut self.deferred_clip,
                            self.state.clip.as_deref(),
                            &mut self.surface,
                        );
                    }
                    self.dash_layer.stamp_rect_union(
                        rx0,
                        ry0,
                        rx1,
                        ry1,
                        rgb,
                        bbox,
                        &mut self.surface,
                        self.state.clip.as_deref(),
                    );
                    return;
                }
            }
        }

        // Defer solid fills (clipped OR unclipped!) on high-res RGB8 surfaces (`>= 250k px`)
        // into our 10-core 64-row L2-cache banded display list!
        // Skip only if full-page untouched `pending_bg` replace applies (instant O(1)) or `pending_clip` is armed.
        let is_full_bg_replace = self.fill_batch.is_empty()
            && self.surface.pending_bg.is_some()
            && self.state.fill_alpha >= 0.9999
            && self.state.clip.is_none()
            && self.state.lazy_clips.is_none()
            && self.path.ops.len() <= 6;
        if allow_batch
            && fast_solid
            && !is_full_bg_replace
            && self.pending_clip.is_none()
            && self.surface.rgb8.is_some()
            && self.surface.width * self.surface.height >= 250_000
            && self.form_depth <= 2
            && !self.path.ops.is_empty()
            && self.spec.is_none()
        {
            if self.dash_layer.active {
                self.ensure_clip_materialized();
                self.surface.ensure_bg();
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            if self.deferred_clip.is_active() {
                self.ensure_clip_materialized();
                self.surface.ensure_bg();
                flush_clip_pending_fill(
                    &mut self.deferred_clip,
                    self.state.clip.as_deref(),
                    &mut self.surface,
                );
            }
            self.fill_batch.push(BandCmd::Fill {
                path: std::mem::take(&mut self.path),
                ctm: self.state.ctm,
                rule,
                rgb: self.state.fill_rgb(),
                opacity: self.state.fill_alpha,
                clip: self.state.clip.clone(),
                lazy_clips: self.state.lazy_clips.clone(),
                clip_bbox: bbox,
            });
            if self.fill_batch.len() >= 2048 {
                self.flush_fill_batch();
            }
            return;
        }

        self.flush_pending_clip_fill();
        self.ensure_clip_materialized();

        // Fast-path axis-aligned single rectangle fill (zero mask allocation + deferred full-page bg!)
        // A single rectangle NEVER has > 6 PathOps -> skip scanning 8+ vertex polygons!
        if fast_solid && self.path.ops.len() <= 6 {
            if let Some([rx0, ry0, rx1, ry1]) = extract_axis_aligned_rect(&self.path, self.state.ctm) {
                let rgb = self.state.fill_rgb();
                // If an opaque unclipped full-page fill covers the entire untouched surface,
                // simply replace `pending_bg` in O(1) — avoids double-writing 181 MB on 4000px `zoom`!
                if self.surface.pending_bg.is_some()
                    && self.state.fill_alpha >= 0.9999
                    && self.state.clip.is_none()
                    && rx0 <= 0.0
                    && ry0 <= 0.0
                    && rx1 >= self.surface.width as f64
                    && ry1 >= self.surface.height as f64
                {
                    self.surface.pending_bg = Some([rgb[0], rgb[1], rgb[2], 1.0]);
                    return;
                }
                self.surface.ensure_bg();
                fill_rect_fast(
                    &mut self.surface,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                    rgb,
                    self.state.fill_alpha,
                    bbox,
                    self.state.clip.as_deref(),
                );
                return;
            }
        }
        // Non-isolated groups cannot take the isolated rectangle path, but an axis-aligned
        // rectangle still has pixel-area coverage. The group blend stays in `fill_surface_solid`.
        if !self.surface.isolated
            && !self.surface.knockout
            && self.surface.rgb8.is_none()
            && self.state.fill_pattern.is_none()
            && self.path.ops.len() <= 6
        {
            if let Some([rx0, ry0, rx1, ry1]) =
                extract_axis_aligned_rect(&self.path, self.state.ctm)
            {
                self.surface.ensure_bg();
                if let Some(mask) = coverage_axis_rect(
                    self.surface.width,
                    self.surface.height,
                    bbox,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                ) {
                    let rgb = self.state.fill_rgb();
                    fill_surface_solid(
                        &mut self.surface,
                        &mask,
                        rgb,
                        self.state.fill_alpha,
                        self.state.blend_mode,
                        self.state.clip.as_deref(),
                        self.state.soft_mask.as_deref(),
                    );
                }
                return;
            }
        }
        self.surface.ensure_bg();

        // Reuse `self.flat_scratch` to eliminate 1M+ `Vec<Subpath>` heap allocs in `abismo`!
        let mut subs = std::mem::take(&mut self.flat_scratch);
        let flat_tol = if self.surface.width.max(self.surface.height) > 2000 {
            0.35
        } else {
            0.22
        };
        flatten_path_into(&self.path, self.state.ctm, flat_tol, &mut subs);

        // Zero-allocation stack micro-polygon rasterizer (`<= 16×16 px`) AND 10-core parallel L1-cached band rasterizer!
        if fast_solid
            && fill_subpaths_micro_direct(
                &mut self.surface,
                &subs,
                bbox,
                rule,
                self.state.fill_rgb(),
                self.state.fill_alpha,
                self.state.clip.as_deref(),
            )
        {
            self.flat_scratch = subs;
            return;
        }

        let mask_opt =
            rasterize_subpaths(&subs, self.surface.width, self.surface.height, bbox, rule);
        self.flat_scratch = subs;
        let Some(mask) = mask_opt else {
            return;
        };
        if let Some(pat_name) = self.state.fill_pattern.clone() {
            let alpha = self.state.fill_alpha;
            let _ = crate::render::pattern::paint_pattern(self, &pat_name, resources, &mask, alpha, false);
            return;
        }
        let rgb = self.state.fill_rgb();
        fill_surface_solid(
            &mut self.surface,
            &mask,
            rgb,
            self.state.fill_alpha,
            self.state.blend_mode,
            self.state.clip.as_deref(),
            self.state.soft_mask.as_deref(),
        );
    }

    fn paint_stroke(&mut self, resources: &PdfObj) {
        if self.path.is_empty() {
            return;
        }
        // `A3-ALTO-09` & `A3-ALTO-05`: `/Separation /None` and `/CA 0` (non-knockout) paint nothing!
        if self.state.stroke_pattern.is_none() && self.state.stroke_cs.is_none_colorant() {
            return;
        }
        if self.state.stroke_alpha <= 0.0 && !self.surface.knockout {
            return;
        }
        let bbox = self.clip_bbox();
        if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
            return;
        }
        self.surface.ensure_bg();
        if self.deferred_clip.is_active() {
            flush_clip_pending_fill(
                &mut self.deferred_clip,
                self.state.clip.as_deref(),
                &mut self.surface,
            );
        }
        let scale = self.state.ctm.avg_scale();
        // `A3-ALTO-01`: detect CTM anisotropy/shear BEFORE all fast paths (`stamp_disk_direct`, `>=4096`, `0 w` dashed)!
        let [ca, cb_m, cc, cd, _, _] = self.state.ctm.0;
        let sx = (ca * ca + cb_m * cb_m).sqrt();
        let sy = (cc * cc + cd * cd).sqrt();
        let max_s = sx.max(sy);
        let has_anisotropy = max_s > 1e-6
            && ((sx - sy).abs() > 0.02 * max_s || (ca * cc + cb_m * cd).abs() > 0.02 * sx * sy);

        // Queue solid non-dashed strokes (clipped OR unclipped!) into our 10-core 64-row L2-band display list!
        let stroke_fast_solid = self.state.stroke_pattern.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout;
        if stroke_fast_solid
            && !has_anisotropy
            && self.state.dash_array.is_empty()
            && self.pending_clip.is_none()
            && self.surface.rgb8.is_some()
            && self.surface.width * self.surface.height >= 250_000
            && self.form_depth <= 2
            && self.path.ops.len() >= 2
            && self.path.ops.len() < 4096
            && !(self.state.line_cap == 1 && self.path.ops.len() == 2)
            && self.spec.is_none()
        {
            if self.dash_layer.active {
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            let lw_px = if self.state.line_width == 0.0 {
                self.hairline_scale
            } else {
                (self.state.line_width * scale).max(1e-6)
            };
            self.fill_batch.push(BandCmd::Stroke {
                path: std::mem::take(&mut self.path),
                ctm: self.state.ctm,
                lw_px,
                cap: self.state.line_cap,
                join: self.state.line_join,
                miter: self.state.miter_limit,
                rgb: self.state.stroke_rgb(),
                opacity: self.state.stroke_alpha,
                clip: self.state.clip.clone(),
                lazy_clips: self.state.lazy_clips.clone(),
                clip_bbox: bbox,
            });
            if self.fill_batch.len() >= 2048 {
                self.flush_fill_batch();
            }
            return;
        }

        // Flush deferred display-list batch before non-batched stroke paths (keep `dash_layer` alive if dashed)
        if !self.fill_batch.is_empty() {
            self.flush_fill_batch();
        }
        self.ensure_clip_materialized();

        // Direct zero-length & ultra-short round-cap disk stamper (ISO 32000 §8.5.3.2):
        // Handles BOTH single-disk (`ops.len() == 2`) AND multi-disk zero-length `S` paths,
        // and uses an exact 8×8 (`u64`) subpixel bitmask union layer (`dash_layer`) for consecutive
        // opaque Normal-blend same-color disks so overlapping disk fields (`helipuerto`) never suffer
        // `(1 - a)^N` edge bloat!
        if !has_anisotropy
            && self.state.line_cap == 1
            && self.state.dash_array.is_empty()
            && self.state.stroke_pattern.is_none()
            && self.path.ops.len() >= 2
            && (self.path.ops.len() & 1) == 0
        {
            let r = if self.state.line_width == 0.0 {
                0.5 * self.hairline_scale
            } else {
                (0.5 * self.state.line_width * scale).max(1e-6)
            };
            let tol = 0.08 * r;
            let tol2 = tol * tol;
            let mut all_disks = true;
            for pair in self.path.ops.chunks_exact(2) {
                match (pair[0], pair[1]) {
                    (PathOp::MoveTo(x0, y0), PathOp::LineTo(x1, y1)) => {
                        let (cx0, cy0) = self.state.ctm.transform(x0, y0);
                        let (cx1, cy1) = self.state.ctm.transform(x1, y1);
                        let dx = cx1 - cx0;
                        let dy = cy1 - cy0;
                        if dx * dx + dy * dy > tol2 {
                            all_disks = false;
                            break;
                        }
                    }
                    (PathOp::MoveTo(_, _), PathOp::Close) => {}
                    _ => {
                        all_disks = false;
                        break;
                    }
                }
            }
            if all_disks {
                let use_union = self.state.stroke_alpha >= 0.9999
                    && self.state.blend_mode == BlendMode::Normal
                    && self.state.soft_mask.is_none()
                    && self.surface.isolated
                    && !self.surface.knockout
                    && self.surface.group_shape.is_none()
                    && self.surface.width.saturating_mul(self.surface.height) <= 4_000_000;
                let rgb = self.state.stroke_rgb();
                if use_union {
                    for pair in self.path.ops.chunks_exact(2) {
                        let (cx, cy) = match (pair[0], pair[1]) {
                            (PathOp::MoveTo(x0, y0), PathOp::LineTo(x1, y1)) => {
                                let (cx0, cy0) = self.state.ctm.transform(x0, y0);
                                let (cx1, cy1) = self.state.ctm.transform(x1, y1);
                                (0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1))
                            }
                            (PathOp::MoveTo(x0, y0), PathOp::Close) => {
                                self.state.ctm.transform(x0, y0)
                            }
                            _ => continue,
                        };
                        self.dash_layer.stamp_disk_union(
                            cx,
                            cy,
                            r,
                            rgb,
                            bbox,
                            &mut self.surface,
                            self.state.clip.as_deref(),
                        );
                    }
                    return;
                } else if self.path.ops.len() == 2 && self.surface.group_shape.is_none() {
                    let (cx, cy) = match (self.path.ops[0], self.path.ops[1]) {
                        (PathOp::MoveTo(x0, y0), PathOp::LineTo(x1, y1)) => {
                            let (cx0, cy0) = self.state.ctm.transform(x0, y0);
                            let (cx1, cy1) = self.state.ctm.transform(x1, y1);
                            (0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1))
                        }
                        (PathOp::MoveTo(x0, y0), PathOp::Close) => self.state.ctm.transform(x0, y0),
                        _ => unreachable!(),
                    };
                    if self.dash_layer.active {
                        self.dash_layer
                            .flush(&mut self.surface, self.state.clip.as_deref());
                    }
                    stamp_disk_direct(
                        &mut self.surface,
                        cx,
                        cy,
                        r,
                        rgb,
                        self.state.stroke_alpha,
                        self.state.blend_mode,
                        bbox,
                        self.state.clip.as_deref(),
                        self.state.soft_mask.as_deref(),
                    );
                    return;
                }
            }
        }

        // Massive stroked path (e.g. `abismo`'s 1M-box hairline grids):
        // End-to-end 10-core parallel flatten + dash + stroke directly into pooled area/delta buffers!
        // For non-hairline strokes (`lw_px > 0.5`), keep up to 65k PathOps on the exact 1D interval-union
        // path (`rasterize_subpaths_exact`) so multi-thousand-vertex overlapping strokes (`e_ida`, rosettes)
        // never double-count AA boundary coverage or suffer `f32` winding drift.
        let lw_px_est = if self.state.line_width == 0.0 {
            self.hairline_scale
        } else {
            (self.state.line_width * scale).max(1e-6)
        };
        let massive_ops_thresh = if lw_px_est <= 0.5 { 4096 } else { 65_536 };
        if !has_anisotropy && self.path.ops.len() >= massive_ops_thresh {
            if self.dash_layer.active {
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            let lw_px = lw_px_est;
            let Some((mut mask, duty)) = stroke_path_ops_parallel_analytical(
                &self.path.ops,
                self.state.ctm,
                &self.state.dash_array,
                self.state.dash_phase,
                scale,
                lw_px,
                self.state.line_cap,
                self.state.line_join,
                self.state.miter_limit,
                self.surface.width,
                self.surface.height,
                bbox,
                &mut self.stroke_pool,
            ) else {
                return;
            };
            let alpha = if self.surface.knockout && duty < 0.9999 {
                for v in &mut mask.cov {
                    *v *= duty;
                }
                self.state.stroke_alpha
            } else {
                self.state.stroke_alpha * duty
            };
            if let Some(pat_name) = self.state.stroke_pattern.clone() {
                let _ = crate::render::pattern::paint_pattern(
                    self, &pat_name, resources, &mask, alpha, true,
                );
            } else {
                let rgb = self.state.stroke_rgb();
                fill_surface_solid(
                    &mut self.surface,
                    &mask,
                    rgb,
                    alpha,
                    self.state.blend_mode,
                    self.state.clip.as_deref(),
                    self.state.soft_mask.as_deref(),
                );
            }
            return;
        }

        // Non-uniform / sheared CTM stroking (ISO 32000 §8.4.3.2 & §8.4.3.6 `A3-ALTO-01`):
        // stroke (and dash!) in user space then transform by CTM!
        let is_non_uniform = has_anisotropy
            && (self.state.line_width > 0.0 || !self.state.dash_array.is_empty());

        if is_non_uniform {
            if self.dash_layer.active {
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            let tol_u = (0.15 / max_s).clamp(1e-4, 2.0);
            let subs_u = flatten_path(&self.path, Matrix::IDENTITY, tol_u);
            let (mut dashed_u, duty) = dash_subpaths(
                &subs_u,
                &self.state.dash_array,
                self.state.dash_phase,
                1.0,
                self.state.line_cap,
                self.state.line_width,
                None,
            );
            if duty <= 0.0 || dashed_u.is_empty() {
                return;
            }
            let polys = if self.state.line_width == 0.0 {
                let ctm = self.state.ctm;
                for sp in &mut dashed_u {
                    for pt in &mut sp.pts {
                        *pt = ctm.transform(pt.0, pt.1);
                    }
                }
                stroke_to_polygons(
                    &dashed_u,
                    self.hairline_scale,
                    self.state.line_cap,
                    self.state.line_join,
                    self.state.miter_limit,
                )
            } else {
                let mut p = crate::render::path::stroke_to_polygons_scaled(
                    &dashed_u,
                    self.state.line_width,
                    self.state.line_cap,
                    self.state.line_join,
                    self.state.miter_limit,
                    max_s,
                );
                let ctm = self.state.ctm;
                for sp in &mut p {
                    for pt in &mut sp.pts {
                        *pt = ctm.transform(pt.0, pt.1);
                    }
                }
                p
            };
            if let Some(mut mask) = rasterize_subpaths_analytical(
                &polys,
                self.surface.width,
                self.surface.height,
                bbox,
                FillRule::NonZero,
            ) {
                let alpha = if self.surface.knockout && duty < 0.9999 {
                    for v in &mut mask.cov {
                        *v *= duty;
                    }
                    self.state.stroke_alpha
                } else {
                    self.state.stroke_alpha * duty
                };
                if let Some(pat_name) = self.state.stroke_pattern.clone() {
                    let _ = crate::render::pattern::paint_pattern(
                        self, &pat_name, resources, &mask, alpha, true,
                    );
                } else {
                    let rgb = self.state.stroke_rgb();
                    fill_surface_solid(
                        &mut self.surface,
                        &mask,
                        rgb,
                        alpha,
                        self.state.blend_mode,
                        self.state.clip.as_deref(),
                        self.state.soft_mask.as_deref(),
                    );
                }
            }
            return;
        }

        let subs = flatten_path(&self.path, self.state.ctm, 0.15);
        let lw_px = if self.state.line_width == 0.0 {
            self.hairline_scale
        } else {
            (self.state.line_width * scale).max(1e-6)
        };
        let cb = self.clip_bbox();
        let margin = (lw_px * self.state.miter_limit.max(2.0)).clamp(4.0, 1024.0);
        let dash_clip = Some([
            cb[0] as f64 - margin,
            cb[1] as f64 - margin,
            cb[2] as f64 + margin,
            cb[3] as f64 + margin,
        ]);
        let (dashed, duty) = dash_subpaths(
            &subs,
            &self.state.dash_array,
            self.state.dash_phase,
            scale,
            self.state.line_cap,
            lw_px,
            dash_clip,
        );
        if duty <= 0.0 || dashed.is_empty() {
            return;
        }

        // Fast analytical oriented-band rasterizer for 2-point butt/square-cap strokes (`guiones`: 150× faster & <0.15 dif!)
        if (self.state.line_cap == 0 || self.state.line_cap == 2)
            && self.state.stroke_pattern.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout
            && self.surface.group_shape.is_none()
            && dashed.len() == 1
            && dashed[0].pts.len() == 2
        {
            let p0 = dashed[0].pts[0];
            let p1 = dashed[0].pts[1];
            let rgb = self.state.stroke_rgb();
            stroke_oriented_segment_fast(
                &mut self.surface,
                &mut self.dash_layer,
                p0.0,
                p0.1,
                p1.0,
                p1.1,
                lw_px,
                self.state.line_cap,
                rgb,
                self.state.stroke_alpha * duty,
                duty < 0.9999,
                bbox,
                self.state.clip.as_deref(),
            );
            return;
        }

        if self.substrip_layer.active {
            self.substrip_layer.flush(&mut self.surface);
        }
        if self.dash_layer.active {
            self.dash_layer
                .flush(&mut self.surface, self.state.clip.as_deref());
        }
        let fast_solid = self.state.stroke_pattern.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout
            && self.surface.group_shape.is_none();

        let massive_dash_thresh = if lw_px <= 0.5 { 1024 } else { 16_384 };
        let mask_opt = if dashed.len() >= massive_dash_thresh {
            // Massive stroked path (`abismo`'s 1M-box grid!): 10-core parallel analytical stroke (30× faster!)
            stroke_subpaths_parallel_analytical(
                &dashed,
                lw_px,
                self.state.line_cap,
                self.state.line_join,
                self.state.miter_limit,
                self.surface.width,
                self.surface.height,
                bbox,
                &mut self.stroke_pool,
            )
        } else {
            let raw_segs: usize = dashed
                .iter()
                .map(|s| {
                    if s.closed {
                        s.pts.len()
                    } else {
                        s.pts.len().saturating_sub(1)
                    }
                })
                .sum();
            let polys = stroke_to_polygons(
                &dashed,
                lw_px,
                self.state.line_cap,
                self.state.line_join,
                self.state.miter_limit,
            );
            if fast_solid
                && polys.len() < 128
                && raw_segs < 128
                && fill_subpaths_micro_direct(
                    &mut self.surface,
                    &polys,
                    bbox,
                    FillRule::NonZero,
                    self.state.stroke_rgb(),
                    self.state.stroke_alpha * duty,
                    self.state.clip.as_deref(),
                )
            {
                return;
            }
            // For dense multi-segment strokes (`polys.len() >= 128 || raw_segs >= 128`, e.g. `fractal`/`infinito`
            // 300-curve rosettes and `e_ida` 1500-pass back-and-forth strokes), use exact 1D interval-union
            // rasterization so overlapping segment quads and round join fans never double-count AA coverage!
            if (polys.len() >= 128 || raw_segs >= 128) && lw_px >= 0.10 {
                rasterize_subpaths_exact(
                    &polys,
                    self.surface.width,
                    self.surface.height,
                    bbox,
                    FillRule::NonZero,
                )
            } else {
                rasterize_subpaths_analytical(
                    &polys,
                    self.surface.width,
                    self.surface.height,
                    bbox,
                    FillRule::NonZero,
                )
            }
        };
        let Some(mut mask) = mask_opt else {
            return;
        };
        let alpha = if self.surface.knockout && duty < 0.9999 {
            for v in &mut mask.cov {
                *v *= duty;
            }
            self.state.stroke_alpha
        } else {
            self.state.stroke_alpha * duty
        };
        if let Some(pat_name) = self.state.stroke_pattern.clone() {
            let _ = crate::render::pattern::paint_pattern(self, &pat_name, resources, &mask, alpha, true);
            return;
        }
        let rgb = self.state.stroke_rgb();
        fill_surface_solid(
            &mut self.surface,
            &mask,
            rgb,
            alpha,
            self.state.blend_mode,
            self.state.clip.as_deref(),
            self.state.soft_mask.as_deref(),
        );
    }

    fn apply_pending_clip(&mut self) {
        let Some(rule) = self.pending_clip.take() else {
            return;
        };
        if self.path.is_empty() {
            return;
        }
        // Zero-alloc fast path for ANY axis-aligned rectangle clip (emitted hundreds of times
        // per page by Word/Quartz/InDesign for page frames & table cells, e.g. `re W* n`):
        // 1) If it covers `cur_bbox`, it's a pure no-op!
        // 2) If it's a sub-page rectangle and no deferred clip fill / bitmap clip is active,
        //    update `ClipMask` in O(1) with 0 heap bytes instead of allocating a 50 MB alpha mask!
        let cur_bbox = self.clip_bbox();
        if let Some(rect) = path_as_axis_aligned_rect(&self.path, self.state.ctm) {
            if rect[0] <= cur_bbox[0] as f64 + 1e-3
                && rect[1] <= cur_bbox[1] as f64 + 1e-3
                && rect[2] >= cur_bbox[2] as f64 - 1e-3
                && rect[3] >= cur_bbox[3] as f64 - 1e-3
            {
                return;
            }
            if !self.deferred_clip.is_active()
                && self.state.lazy_clips.is_none()
                && self.state.clip.as_ref().map_or(true, |c| c.is_rect())
            {
                // A rectangular clip costs nothing to copy: queued fills and glyphs keep the clip
                // they were issued under and the batch survives the change (documents that wrap
                // every text run in `q re W n ... Q` would otherwise flush it every few glyphs).
                if cfg!(feature = "legacy-flush") && !self.fill_batch.is_empty() {
                    self.flush_fill_batch();
                }
                if self.dash_layer.active {
                    if !self.fill_batch.is_empty() {
                        self.flush_fill_batch();
                    }
                    self.surface.ensure_bg();
                    self.dash_layer
                        .flush(&mut self.surface, self.state.clip.as_deref());
                }
                if let Some(ref mut clip_arc) = self.state.clip {
                    Arc::make_mut(clip_arc).intersect_rect(rect);
                } else {
                    self.state.clip = Some(Arc::new(ClipMask::from_rect(
                        self.surface.width,
                        self.surface.height,
                        rect,
                    )));
                }
                return;
            }
        }
        // Queued fills, strokes, and glyphs in `self.fill_batch` carry their own `Arc<ClipMask>`
        // snapshot: keep the batch alive across non-rectangular `W`/`W* n` clips unless a live-clip
        // layer (`dash_layer` / `deferred_clip`) is active or `fill_batch` is the sole extra owner
        // of a large bitmap `ClipMask` not already shared on `self.stack`.
        let batch_sole_large_clip_owner = !self.fill_batch.is_empty()
            && self.state.clip.as_ref().map_or(false, |c| {
                !c.is_rect()
                    && c.alpha.len() >= 250_000
                    && Arc::strong_count(c) > 1
                    && !self
                        .stack
                        .iter()
                        .rev()
                        .any(|s| s.clip.as_ref().map_or(false, |sc| Arc::ptr_eq(sc, c)))
            });
        if (cfg!(feature = "legacy-flush")
            || self.dash_layer.active
            || self.deferred_clip.is_active()
            || batch_sole_large_clip_owner)
            && !self.fill_batch.is_empty()
        {
            self.flush_fill_batch();
        }
        if self.dash_layer.active {
            self.surface.ensure_bg();
            self.dash_layer
                .flush(&mut self.surface, self.state.clip.as_deref());
        }
        let mut subs = std::mem::take(&mut self.flat_scratch);
        let clip_tol = if self.path.ops.len() <= 32 { 0.04 } else { 0.15 };
        flatten_path_into(&self.path, self.state.ctm, clip_tol, &mut subs);
        let total_edges: usize = subs.iter().map(|sp| sp.pts.len()).sum();

        // Defer non-rectangular clip mask rasterization (`lazy_clips`) when no live-clip layer is
        // active: paints will cull in 50 ns via O(V) Liang-Barsky + Jordan winding or materialize
        // strictly over the tight union bbox of crossing paints (60x smaller than full-page @4000!).
        if !cfg!(feature = "legacy-flush")
            && !self.deferred_clip.is_active()
            && !self.dash_layer.active
            && total_edges <= 1024
        {
            let new_bb = subpaths_clamped_bbox(&subs, cur_bbox).unwrap_or([0, 0, 0, 0]);
            let poly_arc = Arc::new(subs);
            if let Some(ref mut lc_arc) = self.state.lazy_clips {
                let lc = Arc::make_mut(lc_arc);
                lc.bbox = new_bb;
                lc.polys.push((poly_arc, rule));
            } else {
                self.state.lazy_clips = Some(Arc::new(crate::render::state::LazyClipChain {
                    bbox: new_bb,
                    polys: vec![(poly_arc, rule)],
                }));
            }
            return;
        }

        self.ensure_clip_materialized();
        if self.deferred_clip.is_active()
            && self.state.clip.as_ref().map_or(false, |c| Arc::strong_count(c) > 1)
        {
            self.flush_pending_clip_fill();
        }
        let clip_arc = self
            .state
            .clip
            .get_or_insert_with(|| Arc::new(ClipMask::full(self.surface.width, self.surface.height)));
        let clip_mut = Arc::make_mut(clip_arc);
        {
            #[cfg(feature = "trace")]
            let _trace_clip = crate::trace::Phase::new("clip: path -> mask");
            intersect_clip_mask(
                clip_mut,
                &subs,
                rule,
                &mut self.deferred_clip,
                &mut self.clip_scratch,
                Some(&mut self.surface),
            );
        }
        self.flat_scratch = subs;
    }

    fn apply_extgstate(&mut self, name: &[u8], resources: &PdfObj) {
        let Some(gs_dict_raw) = resources.dict_get(b"ExtGState") else {
            return;
        };
        let Ok(gs_dict) = self.doc.resolve_arc(gs_dict_raw) else {
            return;
        };
        let Some(entry_raw) = gs_dict.dict_get(name) else {
            return;
        };
        let Ok(gs) = self.doc.resolve_arc(entry_raw) else {
            return;
        };

        // Inside a single-object group drawn as that object these four only restate the group's
        // initial values (that was checked), and what counts is what the group was invoked with.
        let opacity_locked = self.gs_opacity_locked;
        if !opacity_locked {
            if let Some(ca) = gs.dict_get(b"ca").and_then(|o| self.doc.resolve_f64(o)) {
                self.state.fill_alpha = ca.clamp(0.0, 1.0) as f32;
            }
            if let Some(ca) = gs.dict_get(b"CA").and_then(|o| self.doc.resolve_f64(o)) {
                self.state.stroke_alpha = ca.clamp(0.0, 1.0) as f32;
            }
        }
        if let Some(lw) = gs.dict_get(b"LW").and_then(|o| self.doc.resolve_f64(o)) {
            self.state.line_width = lw.max(0.0);
        }
        if let Some(lc) = gs.dict_get(b"LC").and_then(|o| self.doc.resolve_i64(o)) {
            self.state.line_cap = lc.clamp(0, 2) as u8;
        }
        if let Some(lj) = gs.dict_get(b"LJ").and_then(|o| self.doc.resolve_i64(o)) {
            self.state.line_join = lj.clamp(0, 2) as u8;
        }
        if let Some(ml) = gs.dict_get(b"ML").and_then(|o| self.doc.resolve_f64(o)) {
            self.state.miter_limit = ml.max(1.0);
        }
        if let Some(tk) = gs
            .dict_get(b"TK")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
        {
            self.state.text_knockout = tk;
        }
        if let Some(d_raw) = gs.dict_get(b"D") {
            if let Ok(PdfObj::Array(arr)) = self.doc.resolve(d_raw) {
                if arr.len() >= 2 {
                    if let Ok(PdfObj::Array(dash_arr)) = self.doc.resolve(&arr[0]) {
                        let mut vals = Vec::with_capacity(dash_arr.len().min(4096));
                        for item in dash_arr.iter().take(4096) {
                            vals.push(self.doc.resolve_f64(item).unwrap_or(0.0).max(0.0));
                        }
                        self.state.dash_array = Arc::from(vals);
                    }
                    self.state.dash_phase = self.doc.resolve_f64(&arr[1]).unwrap_or(0.0);
                }
            }
        }
        if let Some(font_raw) = gs.dict_get(b"Font") {
            if let Ok(PdfObj::Array(arr)) = self.doc.resolve(font_raw) {
                if arr.len() >= 2 {
                    let size = self.doc.resolve_f64(&arr[1]).unwrap_or(12.0);
                    if let Some(fname) = arr[0].as_name() {
                        self.state.text.font_name.clear();
                        self.state.text.font_name.extend_from_slice(fname);
                        self.state.text.font_size = size;
                        self.state.text.resolved_font =
                            self.lookup_font_in_resources(fname, resources);
                    } else if let Some((obj_num, _)) = arr[0].as_ref() {
                        if !self.cache.fonts.contains_key(&obj_num) {
                            if let Ok(f) = PdfFont::from_obj(self.doc, &arr[0]) {
                                self.cache.fonts.insert(obj_num, Arc::new(f));
                            }
                        }
                        self.state.text.font_name = format!("__gs_font_{obj_num}").into_bytes();
                        self.state.text.font_size = size;
                        self.state.text.resolved_font = self.cache.fonts.get(&obj_num).cloned();
                    }
                }
            }
        }
        if let Some(bm_obj) = gs.dict_get(b"BM").filter(|_| !opacity_locked) {
            if let Ok(bm_res) = self.doc.resolve(bm_obj) {
                let chosen = match &bm_res {
                    PdfObj::Name(n) => Some(BlendMode::from_name(n)),
                    PdfObj::Array(a) => {
                        let mut found = None;
                        for item in a {
                            if let Ok(it) = self.doc.resolve(item) {
                                if let Some(n) = it.as_name() {
                                    if let Some(m) = BlendMode::from_name_opt(n) {
                                        found = Some(m);
                                        break;
                                    }
                                }
                            }
                        }
                        Some(found.unwrap_or(BlendMode::Normal))
                    }
                    _ => None,
                };
                if let Some(m) = chosen {
                    self.state.blend_mode = m;
                }
            }
        }
        if let Some(op_s) = gs
            .dict_get(b"OP")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
        {
            self.state.overprint_stroke = op_s;
            // ISO 32000-1 Table 58: if /OP is specified and /op is omitted, /op inherits /OP
            if gs.dict_get(b"op").is_none() {
                self.state.overprint_fill = op_s;
            }
        }
        if let Some(op_f) = gs
            .dict_get(b"op")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
        {
            self.state.overprint_fill = op_f;
        }
        if let Some(opm) = gs.dict_get(b"OPM").and_then(|o| self.doc.resolve_i64(o)) {
            self.state.overprint_mode = opm as i32;
        }
        // ISO 32000-1 Table 58: /TR2 takes precedence over /TR when both are present
        if let Some(tr_raw) = gs.dict_get(b"TR2").or_else(|| gs.dict_get(b"TR")) {
            if let Ok(tr_obj) = self.doc.resolve(tr_raw) {
                match &tr_obj {
                    PdfObj::Name(n) if n == b"Default" || n == b"Identity" => {
                        self.state.transfer = None;
                    }
                    PdfObj::Array(arr) if arr.len() >= 3 => {
                        let mut luts = [[0.0f32; 256]; 3];
                        let mut any_non_id = false;
                        for ch in 0..3 {
                            let f_opt = self
                                .doc
                                .resolve(&arr[ch])
                                .ok()
                                .filter(|o| o.as_name() != Some(b"Identity"))
                                .and_then(|o| PdfFunction::from_obj(self.doc, &o).ok());
                            let mut out = [0.0f64; 4];
                            for i in 0..256 {
                                let x = i as f64 / 255.0;
                                let y = if let Some(ref f) = f_opt {
                                    if f.eval(&[x], &mut out) >= 1 {
                                        out[0].clamp(0.0, 1.0)
                                    } else {
                                        x
                                    }
                                } else {
                                    x
                                };
                                if (y - x).abs() > 1e-4 {
                                    any_non_id = true;
                                }
                                luts[ch][i] = y as f32;
                            }
                        }
                        self.state.transfer = if any_non_id { Some(Arc::new(luts)) } else { None };
                    }
                    _ => {
                        if let Ok(f) = PdfFunction::from_obj(self.doc, &tr_obj) {
                            let mut luts = [[0.0f32; 256]; 3];
                            let mut out = [0.0f64; 4];
                            let mut any_non_id = false;
                            for i in 0..256 {
                                let x = i as f64 / 255.0;
                                let y = if f.eval(&[x], &mut out) >= 1 {
                                    out[0].clamp(0.0, 1.0)
                                } else {
                                    x
                                };
                                if (y - x).abs() > 1e-4 {
                                    any_non_id = true;
                                }
                                luts[0][i] = y as f32;
                                luts[1][i] = y as f32;
                                luts[2][i] = y as f32;
                            }
                            self.state.transfer =
                                if any_non_id { Some(Arc::new(luts)) } else { None };
                        }
                    }
                }
            }
        }
        if let Some(sm_raw) = gs.dict_get(b"SMask").filter(|_| !opacity_locked) {
            if let Ok(sm_obj) = self.doc.resolve(sm_raw) {
                if sm_obj.as_name() == Some(b"None") || sm_obj.is_null() {
                    self.state.soft_mask = None;
                } else if sm_obj.as_dict().is_some() {
                    if let Some(sm) = self.build_soft_mask(&sm_obj, resources) {
                        self.state.soft_mask = Some(sm);
                    }
                }
            }
        }
    }

    /// Luminosity soft mask whose group paints a single opaque DeviceGray image, nearest-neighbour.
    /// Returns `None` when the group is anything else, so the caller renders `/G` normally.
    fn luminosity_mask_from_gray_image(
        &mut self,
        g_stream: &PdfStream,
        parent_res: &PdfObj,
        ox: usize,
        oy: usize,
        cw: usize,
        ch: usize,
        bc: [f32; 3],
        g_isolated: bool,
    ) -> Option<Vec<f32>> {
        if g_stream.obj_num != 0 && self.active_forms.contains(&g_stream.obj_num) {
            return None;
        }
        #[cfg(feature = "trace")]
        let _trace_gray = crate::trace::Phase::new("softmask: gray image");
        let body = self.doc.decode_stream(g_stream, 1 << 20).ok()?;
        let mut lex = Lexer::new(&body, 0);
        let mut names: Vec<Vec<u8>> = Vec::new();
        let mut nums: Vec<f64> = Vec::new();
        let mut cm: Option<[f64; 6]> = None;
        let mut image_name: Option<Vec<u8>> = None;
        let mut saw_q = false;
        let mut saw_q_end = false;
        let mut saw_gs = false;
        let mut saw_ri = false;
        while let Some(tok) = next_content_token(&mut lex) {
            match tok {
                ContentToken::Obj(PdfObj::Name(n)) => names.push(n),
                ContentToken::Obj(PdfObj::Int(v)) => nums.push(v as f64),
                ContentToken::Obj(PdfObj::Real(v)) => nums.push(v),
                ContentToken::Op(op) => match op {
                    b"q" if !saw_q && cm.is_none() && image_name.is_none() => saw_q = true,
                    b"gs" if !saw_gs && names.len() == 1 && image_name.is_none() => {
                        saw_gs = true;
                        let gs_name = names.pop()?;
                        if !self.extgstate_is_neutral(g_stream, parent_res, &gs_name) {
                            return None;
                        }
                    }
                    // `/Intent ri` does not change DeviceGray samples. The mask group may still
                    // name a rendering intent before painting its single gray image.
                    b"ri" if names.len() == 1
                        && nums.is_empty()
                        && image_name.is_none()
                        && matches!(
                            names[0].as_slice(),
                            b"Perceptual"
                                | b"RelativeColorimetric"
                                | b"AbsoluteColorimetric"
                                | b"Saturation"
                        ) =>
                    {
                        names.clear();
                        saw_ri = true;
                    }
                    b"cm" if cm.is_none() && nums.len() == 6 && image_name.is_none() => {
                        cm = Some([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]]);
                        nums.clear();
                    }
                    b"Do" if image_name.is_none() && names.len() == 1 && nums.is_empty() => {
                        image_name = names.pop();
                    }
                    b"Q" if saw_q && !saw_q_end && image_name.is_some() => saw_q_end = true,
                    _ => return None,
                },
                _ => return None,
            }
        }
        if !nums.is_empty() || !names.is_empty() || saw_q != saw_q_end {
            return None;
        }
        // At the pasar side the full `/G` render of these small mask crops is already cheap.
        // The gray shortcut pays off once the crop is large, as on `ampliar`.
        if saw_ri && cw.saturating_mul(ch) < 250_000 {
            return None;
        }
        let image_name = image_name?;
        let cm = cm?;
        if cm[1].abs() >= 1e-6 || cm[2].abs() >= 1e-6 || cm[0].abs() < 1e-9 || cm[3].abs() < 1e-9 {
            return None;
        }

        let form_res = dict_get(&g_stream.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok());
        let res: &PdfObj = form_res.as_deref().unwrap_or(parent_res);
        let xo = res.dict_get(b"XObject").and_then(|o| self.doc.resolve_arc(o).ok())?;
        let img_obj = xo.dict_get(&image_name)?;
        let img = self.doc.resolve(img_obj).ok()?;
        let st = img.as_stream()?;
        if dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) != Some(b"Image") {
            return None;
        }
        if dict_get(&st.dict, b"ImageMask").and_then(|o| o.as_bool()).unwrap_or(false)
            || dict_get(&st.dict, b"SMask").is_some()
            || dict_get(&st.dict, b"Mask").is_some()
            || dict_get(&st.dict, b"Matte").is_some()
            || dict_get(&st.dict, b"OC").is_some()
        {
            return None;
        }
        let bpc = dict_get(&st.dict, b"BitsPerComponent")
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(8);
        if bpc != 8 {
            return None;
        }
        let cs_name = dict_get(&st.dict, b"ColorSpace")
            .or_else(|| dict_get(&st.dict, b"CS"))
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_name().map(|n| n.to_vec()));
        if cs_name.as_deref() != Some(b"DeviceGray") {
            return None;
        }
        if let Some(dec) = dict_get(&st.dict, b"Decode").or_else(|| dict_get(&st.dict, b"D")) {
            let arr = self.doc.resolve(dec).ok()?;
            let a = arr.as_array()?;
            if a.len() != 2 {
                return None;
            }
            let d0 = self.doc.resolve_f64(&a[0])?;
            let d1 = self.doc.resolve_f64(&a[1])?;
            if d0.abs() > 1e-6 || (d1 - 1.0).abs() > 1e-6 {
                return None;
            }
        }
        let iw = dict_get(&st.dict, b"Width").and_then(|o| self.doc.resolve_i64(o))? as usize;
        let ih = dict_get(&st.dict, b"Height").and_then(|o| self.doc.resolve_i64(o))? as usize;
        if iw == 0 || ih == 0 || iw.saturating_mul(ih) > 16_000_000 {
            return None;
        }

        let mut ctm = self.state.ctm;
        ctm.0[4] -= ox as f64;
        ctm.0[5] -= oy as f64;
        if let Some(m) = read_form_matrix_opt(self.doc, g_stream) {
            ctm = ctm.concat(m);
        }
        // Same bbox clip `render_form_body` installs on the cropped mask surface.
        let clip = if let Some(bb) = read_form_bbox(self.doc, g_stream) {
            let (ax, ay) = ctm.transform(bb[0], bb[1]);
            let (bx, by) = ctm.transform(bb[2], bb[3]);
            let rect = [ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)];
            let noop = rect[0] <= 1e-4
                && rect[1] <= 1e-4
                && rect[2] >= cw as f64 - 1e-4
                && rect[3] >= ch as f64 - 1e-4;
            if noop {
                None
            } else {
                Some(ClipMask::from_rect(cw, ch, rect))
            }
        } else {
            None
        };
        ctm = ctm.concat(Matrix(cm));
        if ctm.0[1].abs() >= 1e-6 || ctm.0[2].abs() >= 1e-6 {
            return None;
        }
        let inv = ctm.invert()?;

        let p0 = ctm.transform(0.0, 0.0);
        let p1 = ctm.transform(1.0, 0.0);
        let p2 = ctm.transform(1.0, 1.0);
        let p3 = ctm.transform(0.0, 1.0);
        let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
        let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
        let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
        let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
        let cb = clip.as_ref().map(|c| c.bbox).unwrap_or([0, 0, cw, ch]);
        let x0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
        let x1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
        let y0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
        let y1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let dst_w = x1 - x0;
        let dst_h = y1 - y0;
        // Same box-filter gate as `blit_image_impl`: axis-aligned and source larger than 1.5× dest.
        let use_box = (iw > dst_w.saturating_mul(3) / 2 || ih > dst_h.saturating_mul(3) / 2)
            && (iw as u64).saturating_mul(ih as u64) <= MAX_IMAGE_PIXELS;
        // Scaled JPEG IDCT would change the samples the normal image path decodes.
        let screen_w = (p1.0 - p0.0).hypot(p1.1 - p0.1);
        let screen_h = (p3.0 - p0.0).hypot(p3.1 - p0.1);
        let pixels = (iw as u64).saturating_mul(ih as u64);
        let is_dct = dict_get(&st.dict, b"Filter")
            .and_then(|o| self.doc.resolve(o).ok())
            .map(|o| match o {
                PdfObj::Name(n) => n == b"DCTDecode" || n == b"DCT",
                PdfObj::Array(a) if a.len() == 1 => {
                    matches!(a[0].as_name(), Some(b"DCTDecode" | b"DCT"))
                }
                _ => false,
            })
            .unwrap_or(false);
        if is_dct && pixels >= 200_000 && iw >= 256 && ih >= 256 {
            let ratio_x = iw as f64 / screen_w.max(1.0);
            let ratio_y = ih as f64 / screen_h.max(1.0);
            if ratio_x >= 2.0 && ratio_y >= 2.0 {
                return None;
            }
        }

        let cached_arc: Option<Arc<Vec<u8>>>;
        let owned_data: Vec<u8>;
        let data: &[u8] = if st.obj_num != 0 {
            if let Some(hit) = self.cache.decoded_images.get(&(st.obj_num, 0)).cloned() {
                // A converted cache entry (`bpc` / `cs_name`) is no longer raw DeviceGray samples.
                if hit.bpc.is_none()
                    && hit.cs_name.is_none()
                    && hit.width == iw
                    && hit.height == ih
                    && hit.data.len() >= iw * ih
                {
                    cached_arc = Some(hit.data);
                    cached_arc.as_ref().unwrap().as_slice()
                } else {
                    return None;
                }
            } else if is_dct {
                let raw = self.doc.stream_decrypted_bytes(st);
                let ct = dict_get(&st.dict, b"DecodeParms")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| match o {
                        PdfObj::Dict(_) => o
                            .dict_get(b"ColorTransform")
                            .and_then(|v| self.doc.resolve_i64(v)),
                        PdfObj::Array(a) => a.iter().rev().find_map(|item| {
                            self.doc.resolve_arc(item).ok().and_then(|d| {
                                d.dict_get(b"ColorTransform")
                                    .and_then(|v| self.doc.resolve_i64(v))
                            })
                        }),
                        _ => None,
                    });
                let (dw, dh, nf, dec) =
                    crate::filter::jpeg::decode_jpeg_scaled_with_ct(&raw, 0, ct, 64 * 1024 * 1024).ok()?;
                if nf != 1 || dw != iw || dh != ih || dec.len() < iw * ih {
                    return None;
                }
                owned_data = dec;
                &owned_data
            } else {
                let row = iw;
                let max_out = ih.saturating_mul(row + 4).saturating_add(65_536).min(64 * 1024 * 1024);
                let dec = self.doc.decode_stream(st, max_out).ok()?;
                if dec.len() < iw * ih {
                    return None;
                }
                owned_data = dec;
                &owned_data
            }
        } else {
            return None;
        };

        let mut lut = [0.0f32; 256];
        let mut tbl = [[0u8; 3]; 256];
        for s in 0..256 {
            let g = (s as f64 / 255.0) as f32;
            lut[s] = g;
            let u = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            tbl[s] = [u, u, u];
        }
        let outside = (0.3 * bc[0] + 0.59 * bc[1] + 0.11 * bc[2]).clamp(0.0, 1.0);
        let mut alpha = vec![outside; cw * ch];
        let clip_ref = clip.as_ref();
        let mask_of = |rgb: [f32; 3], cov: f32| -> Option<f32> {
            let a_s = cov.clamp(0.0, 1.0);
            if a_s <= 1e-6 {
                return None;
            }
            let mut p = if g_isolated {
                [0.0, 0.0, 0.0, 0.0]
            } else {
                [bc[0], bc[1], bc[2], 1.0]
            };
            crate::render::blend::blend_f32_pixel(&mut p, rgb, a_s, false);
            let a = p[3].clamp(0.0, 1.0);
            let r = p[0] * a + bc[0] * (1.0 - a);
            let g = p[1] * a + bc[1] * (1.0 - a);
            let b = p[2] * a + bc[2] * (1.0 - a);
            Some((0.3 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0))
        };
        let run_par_mask = dst_h.saturating_mul(dst_w) >= 32_768
            && dst_h >= 16
            && crate::pool::available_threads() >= 2;
        if use_box {
            let mut box_x = Vec::with_capacity(dst_w);
            let py_mid = y0 as f64 + 0.5;
            for px in x0..x1 {
                let (a0, _) = inv.transform(px as f64, py_mid);
                let (a1, _) = inv.transform((px + 1) as f64, py_mid);
                let span = (a1 - a0).abs();
                let lo = a0.min(a1).clamp(0.0, 1.0);
                let hi = a0.max(a1).clamp(0.0, 1.0);
                if hi <= lo || span <= 1e-12 {
                    box_x.push((0usize, 0usize, 1usize, 0.0f32));
                } else {
                    let frac = ((hi - lo) / span).clamp(0.0, 1.0) as f32;
                    let i0 = ((lo * iw as f64).floor() as usize).min(iw - 1);
                    let i1 = ((hi * iw as f64).ceil() as usize).clamp(1, iw);
                    let i1 = i1.max(i0 + 1).min(iw);
                    let step = ((i1 - i0) / 8).max(1);
                    box_x.push((i0, i1, step, frac));
                }
            }
            let box_x = &box_x;
            let tbl = &tbl;
            let eval_box_row = |py: usize, row: &mut [f32]| {
                let (_, b0) = inv.transform(x0 as f64 + 0.5, py as f64);
                let (_, b1) = inv.transform(x0 as f64 + 0.5, (py + 1) as f64);
                let span = (b1 - b0).abs();
                let lo = b0.min(b1).clamp(0.0, 1.0);
                let hi = b0.max(b1).clamp(0.0, 1.0);
                if hi <= lo || span <= 1e-12 {
                    return;
                }
                let frac_y = ((hi - lo) / span).clamp(0.0, 1.0) as f32;
                let iy0 = (((1.0 - hi) * ih as f64).floor() as usize).min(ih - 1);
                let iy1 = (((1.0 - lo) * ih as f64).ceil() as usize).clamp(1, ih);
                let iy1 = iy1.max(iy0 + 1).min(ih);
                let step_y = ((iy1 - iy0) / 8).max(1);
                for dx in 0..dst_w {
                    let px = x0 + dx;
                    let (ix0, ix1, step_x, frac_x) = box_x[dx];
                    if ix0 >= ix1 {
                        continue;
                    }
                    let clip_a = match clip_ref {
                        Some(cl) => cl.alpha_at(px, py),
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let (mut r_u, mut g_u, mut b_u, mut cnt_u) = (0u32, 0u32, 0u32, 0u32);
                    let mut ey = iy0;
                    while ey < iy1 {
                        let roff = ey * iw;
                        let mut ex = ix0;
                        while ex < ix1 {
                            let c = tbl[data[roff + ex] as usize];
                            r_u += c[0] as u32;
                            g_u += c[1] as u32;
                            b_u += c[2] as u32;
                            cnt_u += 1;
                            ex += step_x;
                        }
                        ey += step_y;
                    }
                    if cnt_u > 0 {
                        let half = cnt_u >> 1;
                        const INV255: f32 = 1.0 / 255.0;
                        let rgb = [
                            ((r_u + half) / cnt_u) as u8 as f32 * INV255,
                            ((g_u + half) / cnt_u) as u8 as f32 * INV255,
                            ((b_u + half) / cnt_u) as u8 as f32 * INV255,
                        ];
                        let cov = (frac_x * frac_y * clip_a).clamp(0.0, 1.0);
                        if let Some(v) = mask_of(rgb, cov) {
                            row[px] = v;
                        }
                    }
                }
            };
            let active_slice = &mut alpha[y0 * cw..y1 * cw];
            if run_par_mask {
                crate::pool::parallel_chunks_mut(active_slice, cw, |dy, row| {
                    eval_box_row(y0 + dy, row);
                });
            } else {
                for (dy, row) in active_slice.chunks_mut(cw).enumerate() {
                    eval_box_row(y0 + dy, row);
                }
            }
        } else {
            let lut = &lut;
            let eval_nn_row = |py: usize, row: &mut [f32]| {
                let (_, v) = inv.transform(x0 as f64 + 0.5, py as f64 + 0.5);
                if !(0.0..=1.0).contains(&v) {
                    return;
                }
                let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                for px in x0..x1 {
                    let clip_a = match clip_ref {
                        Some(cl) => cl.alpha_at(px, py),
                        None => 1.0,
                    };
                    if clip_a <= 1e-6 {
                        continue;
                    }
                    let (u, _) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let ix = ((u * iw as f64).floor() as usize).min(iw - 1);
                    let g = lut[data[iy * iw + ix] as usize];
                    let c = clip_a.clamp(0.0, 1.0);
                    let r = g * c + bc[0] * (1.0 - c);
                    let gg = g * c + bc[1] * (1.0 - c);
                    let b = g * c + bc[2] * (1.0 - c);
                    row[px] = (0.3 * r + 0.59 * gg + 0.11 * b).clamp(0.0, 1.0);
                }
            };
            let active_slice = &mut alpha[y0 * cw..y1 * cw];
            if run_par_mask {
                crate::pool::parallel_chunks_mut(active_slice, cw, |dy, row| {
                    eval_nn_row(y0 + dy, row);
                });
            } else {
                for (dy, row) in active_slice.chunks_mut(cw).enumerate() {
                    eval_nn_row(y0 + dy, row);
                }
            }
        }
        Some(alpha)
    }

    fn extgstate_is_neutral(&self, g_stream: &PdfStream, parent_res: &PdfObj, name: &[u8]) -> bool {
        let form_res = dict_get(&g_stream.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok());
        let res: &PdfObj = form_res.as_deref().unwrap_or(parent_res);
        let Some(eg) = res.dict_get(b"ExtGState").and_then(|o| self.doc.resolve_arc(o).ok()) else {
            return false;
        };
        let Some(raw) = eg.dict_get(name) else {
            return false;
        };
        let Ok(obj) = self.doc.resolve(raw) else {
            return false;
        };
        if let Some(sm) = obj.dict_get(b"SMask") {
            let none = sm.as_name() == Some(b"None")
                || self.doc.resolve(sm).ok().map(|o| o.is_null() || o.as_name() == Some(b"None")).unwrap_or(false);
            if !none {
                return false;
            }
        }
        for key in [b"ca".as_slice(), b"CA".as_slice()] {
            if let Some(v) = obj.dict_get(key).and_then(|o| self.doc.resolve_f64(o)) {
                if (v - 1.0).abs() > 1e-4 {
                    return false;
                }
            }
        }
        if let Some(bm) = obj.dict_get(b"BM").and_then(|o| self.doc.resolve(o).ok()) {
            if bm.as_name() != Some(b"Normal") {
                return false;
            }
        }
        for key in [b"OP".as_slice(), b"op".as_slice()] {
            if obj.dict_get(key).and_then(|o| self.doc.resolve(o).ok()).and_then(|o| o.as_bool()) == Some(true) {
                return false;
            }
        }
        true
    }

    /// True when a Form XObject's content stream contains no painting operator.
    /// `Do` is followed into nested forms; images, text showing, fills, strokes, and
    /// shadings count as paint. Unknown operators are treated as paint.
    fn form_paints_nothing(&self, st: &PdfStream, parent_res: &PdfObj, depth: usize) -> bool {
        if depth > 8 || st.data_len > 256 * 1024 {
            return false;
        }
        if st.obj_num != 0 && self.active_forms.contains(&st.obj_num) {
            return false;
        }
        let Ok(body) = self.doc.decode_stream(st, 4 * 1024 * 1024) else {
            return false;
        };
        let form_res = dict_get(&st.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok());
        let res: &PdfObj = form_res.as_deref().unwrap_or(parent_res);
        let mut lex = Lexer::new(&body, 0);
        let mut last_name: Option<Vec<u8>> = None;
        while let Some(tok) = next_content_token(&mut lex) {
            match tok {
                ContentToken::Obj(PdfObj::Name(n)) => last_name = Some(n),
                ContentToken::Obj(_) => {}
                ContentToken::InlineImage { .. } => return false,
                ContentToken::Op(op) => {
                    if matches!(
                        op,
                        b"S" | b"s"
                            | b"f"
                            | b"F"
                            | b"f*"
                            | b"B"
                            | b"B*"
                            | b"b"
                            | b"b*"
                            | b"sh"
                            | b"Tj"
                            | b"TJ"
                            | b"'"
                            | b"\""
                    ) {
                        return false;
                    }
                    if op == b"Do" {
                        let Some(name) = last_name.take() else {
                            return false;
                        };
                        let Some(xo) = res.dict_get(b"XObject").and_then(|o| self.doc.resolve_arc(o).ok()) else {
                            return false;
                        };
                        let Some(entry) = xo.dict_get(&name) else {
                            return false;
                        };
                        let Ok(obj) = self.doc.resolve_arc(entry) else {
                            return false;
                        };
                        let Some(child) = obj.as_stream() else {
                            return false;
                        };
                        match dict_get(&child.dict, b"Subtype").and_then(|o| o.as_name()) {
                            Some(b"Image") => return false,
                            Some(b"Form") => {
                                if !self.form_paints_nothing(child, res, depth + 1) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    } else if !matches!(
                        op,
                        b"q" | b"Q"
                            | b"cm"
                            | b"w"
                            | b"J"
                            | b"j"
                            | b"M"
                            | b"d"
                            | b"ri"
                            | b"gs"
                            | b"cs"
                            | b"CS"
                            | b"sc"
                            | b"SC"
                            | b"scn"
                            | b"SCN"
                            | b"g"
                            | b"G"
                            | b"rg"
                            | b"RG"
                            | b"k"
                            | b"K"
                            | b"re"
                            | b"m"
                            | b"l"
                            | b"c"
                            | b"v"
                            | b"y"
                            | b"h"
                            | b"W"
                            | b"W*"
                            | b"n"
                            | b"BT"
                            | b"ET"
                            | b"Tf"
                            | b"Td"
                            | b"TD"
                            | b"Tm"
                            | b"T*"
                            | b"Tc"
                            | b"Tw"
                            | b"Tz"
                            | b"TL"
                            | b"Tr"
                            | b"Ts"
                            | b"BMC"
                            | b"BDC"
                            | b"EMC"
                            | b"MP"
                            | b"DP"
                            | b"BX"
                            | b"EX"
                            | b"d0"
                            | b"d1"
                            | b"i"
                    ) {
                        return false;
                    }
                    last_name = None;
                }
            }
        }
        true
    }

    fn build_soft_mask(&mut self, sm_dict: &PdfObj, parent_res: &PdfObj) -> Option<Arc<SoftMask>> {
        #[cfg(feature = "trace")]
        let _trace_sm = crate::trace::Phase::new("softmask: build");
        if self.form_depth >= MAX_FORM_DEPTH {
            return None;
        }
        let subtype = sm_dict.dict_get(b"S").and_then(|o| o.as_name()).unwrap_or(b"Alpha");
        let is_luma = subtype == b"Luminosity";
        let g_raw = sm_dict.dict_get(b"G")?;
        let g_obj = self.doc.resolve(g_raw).ok()?;
        let g_stream = g_obj.as_stream()?;
        if g_stream.obj_num != 0 && self.active_forms.contains(&g_stream.obj_num) {
            return None;
        }

        // Optional backdrop color /BC and /Group attributes (`/I`, `/K`, `/CS`) per ISO 32000-1 §11.6.5.2 (`A3-ALTO-03`)
        let g_group = dict_get(&g_stream.dict, b"Group").and_then(|o| self.doc.resolve(o).ok());
        let g_isolated = g_group
            .as_ref()
            .and_then(|g| g.dict_get(b"I").and_then(|o| self.doc.resolve(o).ok()))
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let g_knockout = g_group
            .as_ref()
            .and_then(|g| g.dict_get(b"K").and_then(|o| self.doc.resolve(o).ok()))
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let g_cs = g_group
            .as_ref()
            .and_then(|g| g.dict_get(b"CS"))
            .and_then(|c| ColorSpace::from_obj(self.doc, c, Some(parent_res)).ok());
        let bc = match sm_dict.dict_get(b"BC").and_then(|o| self.doc.resolve(o).ok()) {
            Some(PdfObj::Array(arr)) if !arr.is_empty() => {
                let vals: Vec<f64> = arr
                    .iter()
                    .map(|o| self.doc.resolve_f64(o).unwrap_or(0.0))
                    .collect();
                if let Some(ref cs) = g_cs {
                    cs.to_rgb(&vals)
                } else if vals.len() >= 4 {
                    crate::color::cmyk_swop_to_srgb(
                        vals[0].clamp(0.0, 1.0),
                        vals[1].clamp(0.0, 1.0),
                        vals[2].clamp(0.0, 1.0),
                        vals[3].clamp(0.0, 1.0),
                    )
                } else if vals.len() >= 3 {
                    [
                        vals[0].clamp(0.0, 1.0) as f32,
                        vals[1].clamp(0.0, 1.0) as f32,
                        vals[2].clamp(0.0, 1.0) as f32,
                    ]
                } else {
                    let g = vals[0].clamp(0.0, 1.0) as f32;
                    [g, g, g]
                }
            }
            // ISO 32000-1 §11.6.5.2 Table 144: when `/BC` is omitted, the initial backdrop is black
            // (luminosity 0.0) regardless of the group's color space (including additive vs subtractive CMYK!).
            _ => [0.0, 0.0, 0.0],
        };

        // Optional transfer function /TR (structural hash enables caching inline `/TR` too!)
        let tr_raw = sm_dict.dict_get(b"TR");
        let tr_hash: u64 = match tr_raw {
            None => 0,
            Some(PdfObj::Name(n)) if n == b"Identity" => 0,
            Some(PdfObj::Ref(num, gen)) => ((*num as u64) << 16) ^ (*gen as u64) ^ 0x5452_0001,
            Some(other) => hash_pdf_obj_for_cache(other, 0) ^ 0x5452_0002,
        };
        let tr_func = tr_raw.and_then(|o| PdfFunction::from_obj(self.doc, o).ok());

        let w = self.surface.width;
        let h = self.surface.height;
        let ctm_q = self.state.ctm.0.map(|v| (v * 1e4).round() as i64);
        let bc_q = [
            (bc[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (bc[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (bc[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ];
        let cache_key = if g_stream.obj_num != 0 && tr_hash != u64::MAX {
            Some((g_stream.obj_num, is_luma, w, h, ctm_q, bc_q, tr_hash))
        } else {
            None
        };
        if let Some(ref k) = cache_key {
            if let Some(hit) = self.cache.soft_masks.get(k) {
                return Some(Arc::clone(hit));
            }
        }

        // Compute exact outside value (where /G renders nothing: alpha = 0 over /BC backdrop)
        let mut outside_val = if is_luma {
            (0.3 * bc[0] + 0.59 * bc[1] + 0.11 * bc[2]).clamp(0.0, 1.0)
        } else {
            0.0f32
        };
        if let Some(tr) = &tr_func {
            let mut tr_out = [0.0f64; 4];
            if tr.eval(&[outside_val as f64], &mut tr_out) >= 1 {
                outside_val = tr_out[0].clamp(0.0, 1.0) as f32;
            }
        }

        // A `/G` that paints nothing leaves the mask at the backdrop value everywhere:
        // luminosity of `/BC`, or alpha 0. The sampled mask is that constant, including
        // outside the form box, so the full group render is unnecessary.
        if self.form_paints_nothing(g_stream, parent_res, 0) {
            let sm = Arc::new(SoftMask {
                width: w,
                height: h,
                origin_x: 0,
                origin_y: 0,
                crop_w: 0,
                crop_h: 0,
                outside_val,
                alpha: Vec::new(),
            });
            if let Some(k) = cache_key {
                if self.cache.soft_masks.len() < 64 {
                    self.cache.charge_bytes(64);
                    self.cache.soft_masks.insert(k, Arc::clone(&sm));
                }
            }
            return Some(sm);
        }

        // A luminosity mask whose `/G` paints one opaque DeviceGray image can be sampled
        // straight into the mask. The blit of that image onto the mask backdrop, followed by
        // the luminosity conversion, produces the same values when the image is the only paint.
        if is_luma && tr_func.is_none() && !g_knockout {
            if let Some(bb) = read_form_bbox(self.doc, g_stream) {
                let g_ctm = match read_form_matrix_opt(self.doc, g_stream) {
                    Some(m) => self.state.ctm.concat(m),
                    None => self.state.ctm,
                };
                let corners = [
                    g_ctm.transform(bb[0], bb[1]),
                    g_ctm.transform(bb[2], bb[1]),
                    g_ctm.transform(bb[2], bb[3]),
                    g_ctm.transform(bb[0], bb[3]),
                ];
                let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                let gx0 = (min_x.floor().max(0.0) as usize).min(w);
                let gy0 = (min_y.floor().max(0.0) as usize).min(h);
                let gx1 = (max_x.ceil().max(0.0) as usize).min(w);
                let gy1 = (max_y.ceil().max(0.0) as usize).min(h);
                if gx0 < gx1 && gy0 < gy1 {
                    if let Some(alpha) = self.luminosity_mask_from_gray_image(
                        g_stream,
                        parent_res,
                        gx0,
                        gy0,
                        gx1 - gx0,
                        gy1 - gy0,
                        bc,
                        g_isolated,
                    ) {
                        let sm = Arc::new(SoftMask {
                            width: w,
                            height: h,
                            origin_x: gx0,
                            origin_y: gy0,
                            crop_w: gx1 - gx0,
                            crop_h: gy1 - gy0,
                            outside_val,
                            alpha,
                        });
                        if let Some(k) = cache_key {
                            if self.cache.soft_masks.len() < 64 && (gx1 - gx0) * (gy1 - gy0) <= 17_000_000 {
                                self.cache.charge_bytes((gx1 - gx0) * (gy1 - gy0) * 4 + 64);
                                self.cache.soft_masks.insert(k, Arc::clone(&sm));
                            }
                        }
                        return Some(sm);
                    }
                }
            }
        }

        #[cfg(feature = "trace")]
        let _trace_g = crate::trace::Phase::new("softmask: render G");

        // Crop SoftMask surface tightly to /G's transformed /BBox (avoids 190 MB full-page allocs!)
        let (ox, oy, cw, ch) = if let Some(bb) = read_form_bbox(self.doc, g_stream) {
            let g_ctm = match read_form_matrix_opt(self.doc, g_stream) {
                Some(m) => self.state.ctm.concat(m),
                None => self.state.ctm,
            };
            let corners = [
                g_ctm.transform(bb[0], bb[1]),
                g_ctm.transform(bb[2], bb[1]),
                g_ctm.transform(bb[2], bb[3]),
                g_ctm.transform(bb[0], bb[3]),
            ];
            let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
            let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let gx0 = (min_x.floor().max(0.0) as usize).min(w);
            let gy0 = (min_y.floor().max(0.0) as usize).min(h);
            let gx1 = (max_x.ceil().max(0.0) as usize).min(w);
            let gy1 = (max_y.ceil().max(0.0) as usize).min(h);
            if gx0 >= gx1 || gy0 >= gy1 {
                let sm = Arc::new(SoftMask {
                    width: w,
                    height: h,
                    origin_x: 0,
                    origin_y: 0,
                    crop_w: 0,
                    crop_h: 0,
                    outside_val,
                    alpha: Vec::new(),
                });
                if let Some(k) = cache_key {
                    if self.cache.soft_masks.len() < 64 {
                        self.cache.soft_masks.insert(k, Arc::clone(&sm));
                    }
                }
                return Some(sm);
            }
            (gx0, gy0, gx1 - gx0, gy1 - gy0)
        } else {
            (0, 0, w, h)
        };

        let init_bg = if is_luma && !g_isolated {
            [bc[0], bc[1], bc[2], 1.0]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        let mut child_surf = Surface {
            width: cw,
            height: ch,
            pixels: vec![init_bg; cw * ch],
            rgb8: None,
            initial_backdrop: if g_knockout || (is_luma && !g_isolated) {
                Some(vec![init_bg; cw * ch])
            } else {
                None
            },
            group_shape: None,
            group_alpha: None,
            isolated: g_isolated || !is_luma,
            knockout: g_knockout,
            pending_bg: None,
            premul: false,
            dirty_y0: 0,
            dirty_y1: ch,
        };

        // Render the /G Form XObject onto cropped `child_surf` shifted by `(-ox, -oy)`.
        // `A3-ALTO-03` (ISO 32000-1 §11.6.5.1): preserve caller's `self.path` & `self.pending_clip`
        // and evaluate `/G` in a clean default `GraphicsState` (inheriting ONLY shifted CTM)!
        self.flush_pending_clip_fill();
        let saved_surf = std::mem::replace(&mut self.surface, child_surf);
        let saved_state = self.state.clone();
        let saved_path = std::mem::take(&mut self.path);
        let saved_clip = self.pending_clip.take();
        let saved_base = self.base_ctm;
        let mut shifted_ctm = saved_state.ctm;
        shifted_ctm.0[4] -= ox as f64;
        shifted_ctm.0[5] -= oy as f64;
        self.state = GraphicsState::new(shifted_ctm);
        self.base_ctm.0[4] -= ox as f64;
        self.base_ctm.0[5] -= oy as f64;
        self.form_depth += 1;
        if g_stream.obj_num != 0 {
            self.active_forms.push(g_stream.obj_num);
        }
        let _ = self.render_form_body(g_stream, parent_res);
        self.flush_pending_clip_fill();
        if g_stream.obj_num != 0 {
            self.active_forms.pop();
        }
        self.form_depth -= 1;
        self.state = saved_state;
        self.path = saved_path;
        self.pending_clip = saved_clip;
        self.base_ctm = saved_base;
        child_surf = std::mem::replace(&mut self.surface, saved_surf);

        let n_px = cw * ch;
        let mut alpha = vec![0.0f32; n_px];
        #[cfg(feature = "trace")]
        let _trace_sm_luma = crate::trace::Phase::new("softmask: luminosity");
        let src_px = &child_surf.pixels;
        let tr_ref = tr_func.as_ref();
        let convert_smask_slice = |start: usize, dst: &mut [f32]| {
            let mut tr_out = [0.0f64; 4];
            for (i, out_a) in dst.iter_mut().enumerate() {
                let p = src_px[start + i];
                let a = p[3].clamp(0.0, 1.0);
                let mut val = if is_luma {
                    let r = p[0] * a + bc[0] * (1.0 - a);
                    let g = p[1] * a + bc[1] * (1.0 - a);
                    let b = p[2] * a + bc[2] * (1.0 - a);
                    (0.3 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0)
                } else {
                    a
                };
                if let Some(tr) = tr_ref {
                    let n = tr.eval(&[val as f64], &mut tr_out);
                    if n >= 1 {
                        val = tr_out[0].clamp(0.0, 1.0) as f32;
                    }
                }
                *out_a = val;
            }
        };
        if n_px >= 32_768 && crate::pool::available_threads() >= 2 {
            let nt = crate::pool::available_threads().min(ch.max(1));
            let chunk = ((n_px + nt - 1) / nt).max(4096);
            crate::pool::parallel_chunks_mut(&mut alpha, chunk, |tid, sl| {
                convert_smask_slice(tid * chunk, sl);
            });
        } else {
            convert_smask_slice(0, &mut alpha);
        }

        let sm = Arc::new(SoftMask {
            width: w,
            height: h,
            origin_x: ox,
            origin_y: oy,
            crop_w: cw,
            crop_h: ch,
            outside_val,
            alpha,
        });
        if let Some(k) = cache_key {
            if self.cache.soft_masks.len() < 64 && cw * ch <= 17_000_000 {
                self.cache.charge_bytes(cw * ch * 4 + 64);
                self.cache.soft_masks.insert(k, Arc::clone(&sm));
            }
        }
        Some(sm)
    }

    fn exec_xobject(&mut self, name: &[u8], resources: &PdfObj) {
        self.surface.ensure_bg();
        let Some(xo_dict_raw) = resources.dict_get(b"XObject") else {
            return;
        };
        let xo_arc;
        let xo_dict: &PdfObj = if matches!(xo_dict_raw, PdfObj::Ref(..)) {
            let Ok(a) = self.doc.resolve_arc(xo_dict_raw) else {
                return;
            };
            xo_arc = a;
            &xo_arc
        } else {
            xo_dict_raw
        };
        let Some(entry_raw) = xo_dict.dict_get(name) else {
            return;
        };
        let Ok(xo_obj) = self.doc.resolve_arc(entry_raw) else {
            return;
        };
        let Some(st) = xo_obj.as_stream() else {
            return;
        };
        let subtype = dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name());
        match subtype {
            Some(b"Form") => {
                if self.substrip_layer.active {
                    self.substrip_layer.flush(&mut self.surface);
                }
                self.draw_form_xobject(st, resources);
            }
            Some(b"Image") => {
                self.flush_pending_clip_fill_keep_substrip();
                self.draw_image_xobject(st, resources);
            }
            _ => {}
        }
    }

    /// Render page `/Annots` appearance streams (`/AP /N`) and synthesized fallback appearances
    /// per ISO 32000-1 §12.5.3–§12.5.6 (`A3-ALTO-18`).
    /// Respects annotation flags (`/F`: Hidden=2, NoRotate=16, NoView=32), `/OC` visibility, and `/AS` sub-states.
    fn render_annotations(&mut self, page: &PageInfo) {
        let Some(annots_raw) = page.dict.dict_get(b"Annots") else {
            return;
        };
        let Ok(annots_obj) = self.doc.resolve(annots_raw) else {
            return;
        };
        let Some(annots) = annots_obj.as_array() else {
            return;
        };
        // `A3-ALTO-18`: clear any unclosed BMC/BDC/Type 3 state left by the page content stream!
        self.hidden_depth = 0;
        self.oc_stack.clear();
        self.in_type3_d1 = false;

        for item in annots.iter().take(32768) {
            let Ok(annot) = self.doc.resolve(item) else {
                continue;
            };
            // ISO 32000 Table 165: bit 2 (Hidden = 2) and bit 6 (NoView = 32) suppress rendering
            let flags = annot
                .dict_get(b"F")
                .and_then(|o| self.doc.resolve_i64(o))
                .unwrap_or(0);
            if (flags & (2 | 32)) != 0 {
                continue;
            }
            if let Some(oc) = annot.dict_get(b"OC") {
                if !self.doc.is_oc_visible(oc) {
                    continue;
                }
            }
            let Some(rect_arr) = annot
                .dict_get(b"Rect")
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|o| o.as_array().map(|a| a.to_vec()))
            else {
                continue;
            };
            if rect_arr.len() < 4 {
                continue;
            }
            let x0 = self.doc.resolve_f64(&rect_arr[0]).unwrap_or(0.0);
            let y0 = self.doc.resolve_f64(&rect_arr[1]).unwrap_or(0.0);
            let x1 = self.doc.resolve_f64(&rect_arr[2]).unwrap_or(0.0);
            let y1 = self.doc.resolve_f64(&rect_arr[3]).unwrap_or(0.0);
            let (rx0, rx1) = (x0.min(x1), x0.max(x1));
            let (ry0, ry1) = (y0.min(y1), y0.max(y1));
            if rx1 <= rx0 || ry1 <= ry0 {
                continue;
            }
            let no_rotate = (flags & 16) != 0 && page.rotate != 0;

            let ap_stream_opt = annot
                .dict_get(b"AP")
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|ap_dict| ap_dict.dict_get(b"N").cloned())
                .and_then(|n_raw| self.doc.resolve(&n_raw).ok())
                .and_then(|n_obj| match n_obj {
                    PdfObj::Stream(st) => Some(st),
                    PdfObj::Dict(_) => {
                        let as_name = annot
                            .dict_get(b"AS")
                            .and_then(|o| self.doc.resolve(o).ok())
                            .and_then(|o| o.as_name().map(|s| s.to_vec()))?;
                        match n_obj
                            .dict_get(&as_name)
                            .and_then(|o| self.doc.resolve(o).ok())
                        {
                            Some(PdfObj::Stream(st)) => Some(st),
                            _ => None,
                        }
                    }
                    _ => None,
                });

            if let Some(ap_stream) = ap_stream_opt {
                let Some(bb) = read_form_bbox(self.doc, &ap_stream) else {
                    continue;
                };
                let fmat = read_form_matrix(self.doc, &ap_stream);
                let corners = [
                    fmat.transform(bb[0], bb[1]),
                    fmat.transform(bb[2], bb[1]),
                    fmat.transform(bb[2], bb[3]),
                    fmat.transform(bb[0], bb[3]),
                ];
                let tx0 = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                let tx1 = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                let ty0 = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                let ty1 = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                let tw = tx1 - tx0;
                let th = ty1 - ty0;
                if tw.abs() < 1e-9 || th.abs() < 1e-9 {
                    continue;
                }
                let final_ctm = if no_rotate {
                    // ISO 32000-1 §12.5.3 Fig. 61: keep appearance upright in device view,
                    // anchored at the transformed upper-left corner `(rx0, ry1)` of `/Rect`!
                    let (px_tl, py_tl) = self.base_ctm.transform(rx0, ry1);
                    let dev_scale = self.base_ctm.avg_scale();
                    let sx = ((rx1 - rx0) * dev_scale) / tw;
                    let sy = ((ry1 - ry0) * dev_scale) / th;
                    Matrix([sx, 0.0, 0.0, -sy, px_tl - tx0 * sx, py_tl + ty1 * sy])
                } else {
                    let sx = (rx1 - rx0) / tw;
                    let sy = (ry1 - ry0) / th;
                    let a_mat = Matrix([sx, 0.0, 0.0, sy, rx0 - tx0 * sx, ry0 - ty0 * sy]);
                    self.base_ctm.concat(a_mat)
                };

                self.flush_pending_clip_fill();
                self.state = GraphicsState::new(final_ctm);
                self.path.clear();
                self.pending_clip = None;
                self.draw_form_xobject(&ap_stream, &page.resources);
                self.flush_pending_clip_fill();
            } else {
                // `A3-ALTO-18`: synthesize standard geometric appearance when `/AP` is absent (ISO §12.5.6)
                self.render_synthetic_annotation(&annot, [rx0, ry0, rx1, ry1], no_rotate, &page.resources);
            }
        }
    }

    fn render_synthetic_annotation(
        &mut self,
        annot: &PdfObj,
        rect: [f64; 4],
        no_rotate: bool,
        page_res: &PdfObj,
    ) {
        let Some(subtype) = annot
            .dict_get(b"Subtype")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_name().map(|s| s.to_vec()))
        else {
            return;
        };
        let read_color = |key: &[u8]| -> Option<(ColorSpace, Vec<f64>)> {
            let arr = annot
                .dict_get(key)
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|o| o.as_array().map(|a| a.to_vec()))?;
            let vals: Vec<f64> = arr
                .iter()
                .map(|o| self.doc.resolve_f64(o).unwrap_or(0.0).clamp(0.0, 1.0))
                .collect();
            match vals.len() {
                1 => Some((ColorSpace::DeviceGray, vals)),
                3 => Some((ColorSpace::DeviceRGB, vals)),
                4 => Some((ColorSpace::DeviceCMYK, vals)),
                _ => None,
            }
        };
        let stroke_col = read_color(b"C");
        let fill_col = read_color(b"IC");
        let ca = annot
            .dict_get(b"CA")
            .and_then(|o| self.doc.resolve_f64(o))
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let border_w = annot
            .dict_get(b"BS")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|bs| bs.dict_get(b"W").and_then(|w| self.doc.resolve_f64(w)))
            .or_else(|| {
                annot
                    .dict_get(b"Border")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_array().and_then(|a| a.get(2)).and_then(|w| self.doc.resolve_f64(w)))
            })
            .unwrap_or(1.0)
            .max(0.0);

        let [rx0, ry0, rx1, ry1] = rect;
        let annot_ctm = if no_rotate {
            let (px_tl, py_tl) = self.base_ctm.transform(rx0, ry1);
            let s = self.base_ctm.avg_scale();
            Matrix([s, 0.0, 0.0, -s, px_tl - rx0 * s, py_tl + ry1 * s])
        } else {
            self.base_ctm
        };

        self.flush_pending_clip_fill();
        self.state = GraphicsState::new(annot_ctm);
        self.state.fill_alpha = ca;
        self.state.stroke_alpha = ca;
        self.state.line_width = border_w;
        self.path.clear();
        self.pending_clip = None;

        match subtype.as_slice() {
            b"Square" => {
                let inset = border_w * 0.5;
                let x0 = rx0 + inset;
                let y0 = ry0 + inset;
                let w = (rx1 - rx0 - border_w).max(0.0);
                let h = (ry1 - ry0 - border_w).max(0.0);
                if let Some((cs, col)) = fill_col {
                    self.state.fill_cs = cs;
                    self.state.fill_color = col;
                    self.path.clear();
                    self.path.rect(x0, y0, w, h);
                    self.paint_fill(FillRule::NonZero, page_res);
                }
                if border_w > 0.0 {
                    if let Some((cs, col)) = stroke_col {
                        self.state.stroke_cs = cs;
                        self.state.stroke_color = col;
                        self.path.clear();
                        self.path.rect(x0, y0, w, h);
                        self.paint_stroke(page_res);
                    }
                }
            }
            b"Circle" => {
                let inset = border_w * 0.5;
                let cx = 0.5 * (rx0 + rx1);
                let cy = 0.5 * (ry0 + ry1);
                let rx = ((rx1 - rx0) * 0.5 - inset).max(0.0);
                let ry = ((ry1 - ry0) * 0.5 - inset).max(0.0);
                if rx > 0.0 && ry > 0.0 {
                    const K: f64 = 0.5522847498307936;
                    let kx = rx * K;
                    let ky = ry * K;
                    let build_ellipse = |p: &mut Path| {
                        p.clear();
                        p.move_to(cx + rx, cy);
                        p.ops.push(PathOp::CubicTo(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry));
                        p.ops.push(PathOp::CubicTo(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy));
                        p.ops.push(PathOp::CubicTo(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry));
                        p.ops.push(PathOp::CubicTo(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy));
                        p.close();
                    };
                    if let Some((cs, col)) = fill_col {
                        self.state.fill_cs = cs;
                        self.state.fill_color = col;
                        build_ellipse(&mut self.path);
                        self.paint_fill(FillRule::NonZero, page_res);
                    }
                    if border_w > 0.0 {
                        if let Some((cs, col)) = stroke_col {
                            self.state.stroke_cs = cs;
                            self.state.stroke_color = col;
                            build_ellipse(&mut self.path);
                            self.paint_stroke(page_res);
                        }
                    }
                }
            }
            b"Line" => {
                if border_w > 0.0 {
                    if let (Some((cs, col)), Some(l_arr)) = (
                        stroke_col,
                        annot
                            .dict_get(b"L")
                            .and_then(|o| self.doc.resolve(o).ok())
                            .and_then(|o| o.as_array().map(|a| a.to_vec())),
                    ) {
                        if l_arr.len() >= 4 {
                            let lx0 = self.doc.resolve_f64(&l_arr[0]).unwrap_or(0.0);
                            let ly0 = self.doc.resolve_f64(&l_arr[1]).unwrap_or(0.0);
                            let lx1 = self.doc.resolve_f64(&l_arr[2]).unwrap_or(0.0);
                            let ly1 = self.doc.resolve_f64(&l_arr[3]).unwrap_or(0.0);
                            self.state.stroke_cs = cs;
                            self.state.stroke_color = col;
                            self.path.clear();
                            self.path.move_to(lx0, ly0);
                            self.path.line_to(lx1, ly1);
                            self.paint_stroke(page_res);
                        }
                    }
                }
            }
            b"Highlight" | b"Underline" | b"StrikeOut" => {
                if let Some((cs, col)) = stroke_col {
                    let qp = annot
                        .dict_get(b"QuadPoints")
                        .and_then(|o| self.doc.resolve(o).ok())
                        .and_then(|o| o.as_array().map(|a| a.to_vec()))
                        .unwrap_or_default();
                    if subtype.as_slice() == b"Highlight" {
                        self.state.fill_cs = cs;
                        self.state.fill_color = col;
                        self.state.blend_mode = BlendMode::Multiply;
                        self.surface.promote_to_f32();
                        self.path.clear();
                        if qp.len() >= 8 {
                            for q in qp.chunks_exact(8) {
                                let pts: Vec<f64> = q
                                    .iter()
                                    .map(|o| self.doc.resolve_f64(o).unwrap_or(0.0))
                                    .collect();
                                self.path.move_to(pts[0], pts[1]);
                                self.path.line_to(pts[2], pts[3]);
                                self.path.line_to(pts[6], pts[7]);
                                self.path.line_to(pts[4], pts[5]);
                                self.path.close();
                            }
                        } else {
                            self.path.rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                        }
                        self.paint_fill(FillRule::NonZero, page_res);
                    } else {
                        self.state.stroke_cs = cs;
                        self.state.stroke_color = col;
                        self.state.line_width = border_w.max(1.0);
                        self.path.clear();
                        for q in qp.chunks_exact(8) {
                            let pts: Vec<f64> = q
                                .iter()
                                .map(|o| self.doc.resolve_f64(o).unwrap_or(0.0))
                                .collect();
                            if subtype.as_slice() == b"Underline" {
                                self.path.move_to(pts[4], pts[5]);
                                self.path.line_to(pts[6], pts[7]);
                            } else {
                                self.path.move_to(0.5 * (pts[0] + pts[4]), 0.5 * (pts[1] + pts[5]));
                                self.path.line_to(0.5 * (pts[2] + pts[6]), 0.5 * (pts[3] + pts[7]));
                            }
                        }
                        self.paint_stroke(page_res);
                    }
                }
            }
            b"Ink" => {
                if border_w > 0.0 {
                    if let (Some((cs, col)), Some(il_arc)) = (
                        stroke_col,
                        annot
                            .dict_get(b"InkList")
                            .and_then(|o| self.doc.resolve_arc(o).ok()),
                    ) {
                        if let Some(il) = il_arc.as_array() {
                            self.state.stroke_cs = cs;
                            self.state.stroke_color = col;
                            self.path.clear();
                            const MAX_INK_VERTS: usize = 250_000;
                            let mut total_verts = 0usize;
                            let mut seen_refs: std::collections::HashSet<(u32, u16)> =
                                std::collections::HashSet::new();
                            for stroke_obj in il {
                                if total_verts >= MAX_INK_VERTS {
                                    break;
                                }
                                if let Some(rkey) = stroke_obj.as_ref() {
                                    if !seen_refs.insert(rkey) {
                                        continue;
                                    }
                                }
                                if let Ok(pts_arc) = self.doc.resolve_arc(stroke_obj) {
                                    if let Some(pts) = pts_arc.as_array() {
                                        for (k, pair) in pts.chunks_exact(2).enumerate() {
                                            if total_verts >= MAX_INK_VERTS {
                                                break;
                                            }
                                            let px = self.doc.resolve_f64(&pair[0]).unwrap_or(0.0);
                                            let py = self.doc.resolve_f64(&pair[1]).unwrap_or(0.0);
                                            if k == 0 {
                                                self.path.move_to(px, py);
                                            } else {
                                                self.path.line_to(px, py);
                                            }
                                            total_verts += 1;
                                        }
                                    }
                                }
                            }
                            self.paint_stroke(page_res);
                        }
                    }
                }
            }
            _ => {}
        }
        self.path.clear();
        self.flush_pending_clip_fill();
    }

    fn draw_form_xobject(&mut self, st: &PdfStream, parent_res: &PdfObj) {
        // A transparency group that paints one object and nothing else is that object painted with
        // the opacity, blend mode and soft mask the group is invoked with: no surface of its own,
        // no compositing pass. (Illustrator wraps every translucent shape in such a group.)
        // Not when painting it straight would turn the 8-bit page canvas into a float one (a blend
        // mode or a soft mask does that): a small group surface is far cheaper than that.
        if st.obj_num != 0
            && st.data_len <= 64 * 1024
            && !self.gs_opacity_locked
            && dict_get(&st.dict, b"Group").is_some()
            && (self.surface.rgb8.is_none()
                || (self.state.blend_mode == BlendMode::Normal && self.state.soft_mask.is_none()))
            && self
                .form_layer_plan(st, parent_res)
                .map_or(false, |plan| plan.1.len() == 1)
        {
            self.gs_opacity_locked = true;
            self.draw_form_xobject_as(st, parent_res, true);
            self.gs_opacity_locked = false;
            return;
        }
        self.draw_form_xobject_as(st, parent_res, false);
    }

    /// The content of a Form made only of path painting with neutral graphics states, cut after
    /// each painting operator (`None` for any other Form). Remembered per Form.
    #[allow(clippy::type_complexity)]
    fn form_layer_plan(
        &mut self,
        st: &PdfStream,
        parent_res: &PdfObj,
    ) -> Option<Arc<(Vec<u8>, Vec<(usize, bool)>)>> {
        if let Some(p) = self.cache.form_layer_plans.get(&st.obj_num) {
            return p.clone();
        }
        let form_res = dict_get(&st.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok());
        let res: &PdfObj = form_res.as_deref().unwrap_or(parent_res);
        let plan = if st.data_len <= 1024 * 1024 {
            self.doc
                .decode_stream(st, 4 * 1024 * 1024)
                .ok()
                .and_then(|body| plain_form_layer_cuts(self.doc, &body, res).map(|cuts| Arc::new((body, cuts))))
        } else {
            None
        };
        if self.cache.form_layer_plans.len() < 4096 {
            self.cache.form_layer_plans.insert(st.obj_num, plan.clone());
        }
        plan
    }

    /// `as_plain`: draw a transparency group as an ordinary Form (see `draw_form_xobject`).
    fn draw_form_xobject_as(&mut self, st: &PdfStream, parent_res: &PdfObj, as_plain: bool) {
        if self.form_depth >= MAX_FORM_DEPTH {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.form_depth == 24 {
            // Hop once onto a 64 MB scoped worker stack so 300+ deeply nested Forms (`forms_trescientos`)
            // can never overflow the default 8 MB macOS/Linux main-thread stack!
            let _ = std::thread::scope(|s| {
                if let Ok(handle) = std::thread::Builder::new()
                    .stack_size(64 * 1024 * 1024)
                    .spawn_scoped(s, || self.draw_form_xobject_as_body(st, parent_res, as_plain))
                {
                    let _ = handle.join();
                }
            });
            return;
        }
        self.draw_form_xobject_as_body(st, parent_res, as_plain);
    }

    fn draw_form_xobject_as_body(&mut self, st: &PdfStream, parent_res: &PdfObj, as_plain: bool) {
        if self.form_depth >= MAX_FORM_DEPTH {
            return;
        }
        if st.obj_num != 0 && self.active_forms.contains(&st.obj_num) {
            return;
        }
        if let Some(oc) = dict_get(&st.dict, b"OC") {
            if !self.doc.is_oc_visible(oc) {
                return;
            }
        }

        let group_info = dict_get(&st.dict, b"Group")
            .and_then(|o| self.doc.resolve(o).ok())
            .filter(|g| !as_plain && g.dict_get(b"S").and_then(|o| o.as_name()) == Some(b"Transparency"));

        // Empty non-group Form XObject is a strict no-op (makes `bbox_repetida` 100k calls O(1)!)
        if st.data_len == 0 && group_info.is_none() {
            return;
        }

        // A plain Form repeated inside a cached group DAG: one texture per painted object.
        if group_info.is_none()
            && !as_plain
            && st.obj_num != 0
            && self.screen_scale < 0.999
            && self.form_depth >= 1
            && self.state.fill_pattern.is_none()
            && self.state.stroke_pattern.is_none()
            && self.try_draw_layered_plain_form(st, parent_res)
        {
            return;
        }

        // Resolution-aware Isolated Form XObject cache ONLY for true multi-level recursive Form DAGs
        // (`Form -> Form -> Form`, e.g. `fractal` 48.8M rosettes, `infinito` 3125 rosettes!).
        // Flat or 1-level isolated transparency groups (e.g. InDesign page/chart groups `3949072`,
        // `3949713`, `7132852`) MUST stay on the exact 1× tightly-cropped direct group path below
        // instead of exploding to 3.7× (2048–4096px) + mipmap pyramids!
        if let Some(ref gdict) = group_info {
            let isolated = gdict.dict_get(b"I").and_then(|o| o.as_bool()).unwrap_or(false);
            let knockout = gdict.dict_get(b"K").and_then(|o| o.as_bool()).unwrap_or(false);
            if isolated
                && !knockout
                && st.obj_num != 0
                && self.state.fill_pattern.is_none()
                && self.state.stroke_pattern.is_none()
            {
                let is_recursive_dag = if let Some(&cached_dag) = self.cache.form_dag_kind.get(&st.obj_num) {
                    cached_dag
                } else {
                    let dag = is_form_multilevel_dag(self.doc, st);
                    self.cache.form_dag_kind.insert(st.obj_num, dag);
                    dag
                };
                // Inside an active recursive DAG (`form_depth >= 1`), leaf isolated Forms invoked >= 2×
                // (e.g. level 1 of `fractal`/`infinito`) also enter the mipmap cache!
                // Inside a cached DAG raster every copy of a leaf group comes from the same texture
                // (the first one included, so all copies are reconstructed alike).
                let nested_leaf_repeat = if !is_recursive_dag && self.form_depth >= 1 && self.screen_scale < 0.999 {
                    let seen = self.cache.seen_isolated_forms.contains(&st.obj_num);
                    if !seen {
                        self.cache.seen_isolated_forms.insert(st.obj_num);
                    }
                    true
                } else {
                    false
                };
                let has_nested_xobjects = is_recursive_dag;
                if is_recursive_dag || nested_leaf_repeat {
                if let Some(bb) = read_form_bbox(self.doc, st) {
                    let form_mat = read_form_matrix(self.doc, st);
                    let total_ctm = self.state.ctm.concat(form_mat);
                    let corners = [
                        total_ctm.transform(bb[0], bb[1]),
                        total_ctm.transform(bb[2], bb[1]),
                        total_ctm.transform(bb[2], bb[3]),
                        total_ctm.transform(bb[0], bb[3]),
                    ];
                    let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                    let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                    let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                    let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                    // Cull completely off-screen forms
                    if max_x <= 0.0
                        || min_x >= self.surface.width as f64
                        || max_y <= 0.0
                        || min_y >= self.surface.height as f64
                    {
                        return;
                    }
                    // Rotation-invariant true screen-space extent of the Form's X/Y axes!
                    // Tracks `screen_scale` across recursive Form DAGs so each level renders at
                    // 4× its true screen footprint (up to 2048 px) with exact mipmap pyramids!
                    let edge_w = (corners[1].0 - corners[0].0).hypot(corners[1].1 - corners[0].1);
                    let edge_h = (corners[3].0 - corners[0].0).hypot(corners[3].1 - corners[0].1);
                    let screen_w = edge_w * self.screen_scale;
                    let screen_h = edge_h * self.screen_scale;
                    let max_screen = if has_nested_xobjects {
                        1050.0
                    } else {
                        750.0
                    };
                    if screen_w <= max_screen && screen_h <= max_screen {
                        // Unaveraged 24x24 point-sampling across recursive Form DAGs
                        // (ISO 32000-1 §11.3: blend at unaveraged sample points, average only at final pixels).
                        const DAG_SS: usize = 24;
                        const BUCKETS: [usize; 6] = [2048, 3072, 4096, 6144, 8192, 12288];
                        let min_b = 2048usize;
                        let cap_b = 12288usize;
                        let pick_bucket = |screen: f64| -> usize {
                            let target = (screen * DAG_SS as f64 - 1e-6).ceil().max(min_b as f64) as usize;
                            BUCKETS.iter().copied().find(|&b| b >= target && b <= cap_b).unwrap_or(cap_b)
                        };
                        let bw_pt = (bb[2] - bb[0]).max(1e-6);
                        let bh_pt = (bb[3] - bb[1]).max(1e-6);

                        // Direct strip-tiled 24x24 float evaluation for an upright, pixel-aligned root Form
                        // (renders 32 output rows at a time in a single ~297 MB float buffer — zero 2 GB root texture!).
                        if self.form_depth == 0 && self.screen_scale >= 0.999 {
                            let [ta, tb, tc, td, _, _] = total_ctm.0;
                            let upright = tb.abs() <= 1e-9 * ta.abs() && tc.abs() <= 1e-9 * td.abs();
                            let on_grid = [min_x, max_x, min_y, max_y].iter().all(|v| (v - v.round()).abs() < 1e-6);
                            let tl = total_ctm.transform(bb[0], bb[3]);
                            let br = total_ctm.transform(bb[2], bb[1]);
                            let same_orient = (tl.0 - min_x).abs() < 1e-5
                                && (tl.1 - min_y).abs() < 1e-5
                                && (br.0 - max_x).abs() < 1e-5
                                && (br.1 - max_y).abs() < 1e-5;
                            let dx0_i = min_x.round() as isize;
                            let dy0_i = min_y.round() as isize;
                            let dx1_i = max_x.round() as isize;
                            let dy1_i = max_y.round() as isize;
                            if upright
                                && on_grid
                                && same_orient
                                && dx0_i >= 0
                                && dy0_i >= 0
                                && dx1_i > dx0_i
                                && dy1_i > dy0_i
                                && (dx1_i as usize) <= self.surface.width
                                && (dy1_i as usize) <= self.surface.height
                            {
                                let dx0 = dx0_i as usize;
                                let dy0 = dy0_i as usize;
                                let dx1 = dx1_i as usize;
                                let dy1 = dy1_i as usize;
                                let out_w = dx1 - dx0;
                                let out_h = dy1 - dy0;
                                let rw = out_w * DAG_SS;
                                let rh = out_h * DAG_SS;
                                if rw >= min_b && rh >= min_b && rw <= 25_000 && rh <= 25_000 {
                                    let cb = self.clip_bbox();
                                    let vis_y0 = dy0.max(cb[1]).min(dy1);
                                    let vis_y1 = dy1.min(cb[3]).max(vis_y0);
                                    let vis_x0 = dx0.max(cb[0]).min(dx1);
                                    let vis_x1 = dx1.min(cb[2]).max(vis_x0);
                                    if vis_x0 >= vis_x1 || vis_y0 >= vis_y1 {
                                        return;
                                    }
                                    let Ok(body) = self.doc.decode_stream(st, 64 * 1024 * 1024) else {
                                        return;
                                    };
                                    let form_res = match dict_get(&st.dict, b"Resources") {
                                        Some(r) => self.doc.resolve(r).unwrap_or_else(|_| parent_res.clone()),
                                        None => parent_res.clone(),
                                    };
                                    self.flush_pending_clip_fill();
                                    let Ok(clip_arc) = self.resolve_clip_window([vis_x0, vis_y0, vis_x1, vis_y1]) else {
                                        return;
                                    };
                                    let opacity = self.state.fill_alpha;
                                    let mode = self.state.blend_mode;
                                    let smask_arc = self.state.soft_mask.clone();
                                    self.surface.ensure_bg();
                                    if mode != BlendMode::Normal
                                        || !self.surface.isolated
                                        || self.surface.knockout
                                        || opacity < 0.04
                                    {
                                        self.surface.promote_to_f32();
                                    }

                                    let local_ctm = Matrix([
                                        rw as f64 / bw_pt,
                                        0.0,
                                        0.0,
                                        -(rh as f64) / bh_pt,
                                        -bb[0] * (rw as f64 / bw_pt),
                                        bb[3] * (rh as f64 / bh_pt),
                                    ]);
                                    const BAND_OUT_H: usize = 32;
                                    let max_strip_h = BAND_OUT_H.min(vis_y1 - vis_y0) * DAG_SS;
                                    let mut strip_buf = vec![[0.0f32; 4]; rw * max_strip_h];
                                    let inv_s2 = 1.0f32 / (DAG_SS * DAG_SS) as f32;

                                    let mut py_band = vis_y0;
                                    while py_band < vis_y1 {
                                        let cur_out_h = (vis_y1 - py_band).min(BAND_OUT_H);
                                        let sh_strip = cur_out_h * DAG_SS;
                                        let ty0 = (py_band - dy0) * DAG_SS;
                                        let n_strip_px = rw * sh_strip;
                                        if py_band > vis_y0 {
                                            let nt = crate::pool::available_threads();
                                            let ck = ((n_strip_px + nt - 1) / nt).max(16_384);
                                            crate::pool::parallel_chunks_mut(
                                                &mut strip_buf[..n_strip_px],
                                                ck,
                                                |_, sl| sl.fill([0.0; 4]),
                                            );
                                        }
                                        let mut strip_ctm = local_ctm;
                                        strip_ctm.0[5] -= ty0 as f64;
                                        let child_surf = Surface {
                                            width: rw,
                                            height: sh_strip,
                                            pixels: strip_buf,
                                            rgb8: None,
                                            initial_backdrop: None,
                                            group_shape: None,
                                            group_alpha: None,
                                            isolated: true,
                                            knockout: false,
                                            pending_bg: None,
                                            premul: false,
                                            dirty_y0: 0,
                                            dirty_y1: sh_strip,
                                        };
                                        let saved_surf = std::mem::replace(&mut self.surface, child_surf);
                                        let saved_state = self.state.clone();
                                        let saved_path = std::mem::take(&mut self.path);
                                        let saved_clip = self.pending_clip.take();
                                        let saved_base = self.base_ctm;
                                        let saved_page_inv = self.page_inv.take();
                                        let saved_screen_scale = self.screen_scale;
                                        let saved_hairline = self.hairline_scale;

                                        let mut child_state = saved_state.clone();
                                        child_state.ctm = strip_ctm;
                                        child_state.clip = None;
            child_state.lazy_clips = None;
                                        child_state.fill_alpha = 1.0;
                                        child_state.stroke_alpha = 1.0;
                                        child_state.blend_mode = BlendMode::Normal;
                                        child_state.soft_mask = None;
                                        self.state = child_state;
                                        self.base_ctm = strip_ctm;
                                        self.screen_scale = (screen_w / rw as f64).max(screen_h / rh as f64);
                                        self.hairline_scale = ((rw as f64 / screen_w.max(1.0))
                                            .max(rh as f64 / screen_h.max(1.0)))
                                            .clamp(1.0, 24.0);
                                        self.form_depth += 1;
                                        if st.obj_num != 0 {
                                            self.active_forms.push(st.obj_num);
                                        }
                                        let _ = self.execute_stream(&body, &form_res);
                                        self.flush_pending_clip_fill();
                                        if st.obj_num != 0 {
                                            self.active_forms.pop();
                                        }
                                        self.form_depth -= 1;

                                        let done = std::mem::replace(&mut self.surface, saved_surf);
                                        self.state = saved_state;
                                        self.path = saved_path;
                                        self.pending_clip = saved_clip;
                                        self.base_ctm = saved_base;
                                        self.page_inv = saved_page_inv;
                                        self.screen_scale = saved_screen_scale;
                                        self.hairline_scale = saved_hairline;
                                        strip_buf = done.pixels;

                                        let dw = self.surface.width;
                                        let clip_ref = clip_arc.as_deref();
                                        let sm_ref = smask_arc.as_deref();
                                        let sbuf_ref = &strip_buf[..n_strip_px];
                                        if let Some(ref mut rgb8) = self.surface.rgb8 {
                                            if self.surface.isolated && !self.surface.knockout && mode == BlendMode::Normal {
                                                let dst_ptr = rgb8.as_mut_ptr() as usize;
                                                crate::pool::parallel_for(cur_out_h, |ry| {
                                                    let py = py_band + ry;
                                                    let ty_base = ry * DAG_SS;
                                                    let srow = py * dw;
                                                    for px in vis_x0..vis_x1 {
                                                        let clip_a = clip_ref.map_or(1.0, |c| c.alpha_at(px, py));
                                                        if clip_a <= 0.0 {
                                                            continue;
                                                        }
                                                        let sm_a = sm_ref.map_or(1.0, |s| s.sample(px, py));
                                                        if sm_a <= 0.0 {
                                                            continue;
                                                        }
                                                        let tx_base = (px - dx0) * DAG_SS;
                                                        let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                                        for sy in 0..DAG_SS {
                                                            let row = &sbuf_ref[(ty_base + sy) * rw + tx_base..(ty_base + sy) * rw + tx_base + DAG_SS];
                                                            for p in row {
                                                                let a = p[3];
                                                                if a > 0.0 {
                                                                    sr += p[0] * a;
                                                                    sg += p[1] * a;
                                                                    sb += p[2] * a;
                                                                    sa += a;
                                                                }
                                                            }
                                                        }
                                                        let a_avg = sa * inv_s2;
                                                        if a_avg <= 1e-6 {
                                                            continue;
                                                        }
                                                        let a_s = (a_avg * clip_a * opacity * sm_a).clamp(0.0, 1.0);
                                                        if a_s <= 0.0 {
                                                            continue;
                                                        }
                                                        let inv_sa = 1.0 / sa;
                                                        let sl = unsafe {
                                                            std::slice::from_raw_parts_mut(
                                                                (dst_ptr as *mut u8).add((srow + px) * 3),
                                                                3,
                                                            )
                                                        };
                                                        blend_rgb8_pixel(
                                                            sl,
                                                            (sr * inv_sa).clamp(0.0, 1.0),
                                                            (sg * inv_sa).clamp(0.0, 1.0),
                                                            (sb * inv_sa).clamp(0.0, 1.0),
                                                            a_s,
                                                        );
                                                    }
                                                });
                                                py_band += cur_out_h;
                                                continue;
                                            }
                                        }
                                        self.surface.promote_to_f32();
                                        self.surface.mark_dirty_rows(py_band, py_band + cur_out_h);
                                        let premul = self.surface.premul;
                                        let can_par_f32 = self.surface.isolated
                                            && !self.surface.knockout
                                            && (!premul || mode == BlendMode::Normal);
                                        if can_par_f32 {
                                            let dst_ptr = self.surface.pixels.as_mut_ptr() as usize;
                                            crate::pool::parallel_for(cur_out_h, |ry| {
                                                let py = py_band + ry;
                                                let ty_base = ry * DAG_SS;
                                                let srow = py * dw;
                                                let base = dst_ptr as *mut [f32; 4];
                                                for px in vis_x0..vis_x1 {
                                                    let clip_a = clip_ref.map_or(1.0, |c| c.alpha_at(px, py));
                                                    if clip_a <= 0.0 {
                                                        continue;
                                                    }
                                                    let sm_a = sm_ref.map_or(1.0, |s| s.sample(px, py));
                                                    if sm_a <= 0.0 {
                                                        continue;
                                                    }
                                                    let tx_base = (px - dx0) * DAG_SS;
                                                    let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                                    for sy in 0..DAG_SS {
                                                        let row = &sbuf_ref[(ty_base + sy) * rw + tx_base..(ty_base + sy) * rw + tx_base + DAG_SS];
                                                        for p in row {
                                                            let a = p[3];
                                                            if a > 0.0 {
                                                                sr += p[0] * a;
                                                                sg += p[1] * a;
                                                                sb += p[2] * a;
                                                                sa += a;
                                                            }
                                                        }
                                                    }
                                                    let a_avg = sa * inv_s2;
                                                    if a_avg <= 1e-6 {
                                                        continue;
                                                    }
                                                    let a_s = (a_avg * clip_a * opacity * sm_a).clamp(0.0, 1.0);
                                                    if a_s <= 0.0 {
                                                        continue;
                                                    }
                                                    let inv_sa = 1.0 / sa;
                                                    let rgb = [
                                                        (sr * inv_sa).clamp(0.0, 1.0),
                                                        (sg * inv_sa).clamp(0.0, 1.0),
                                                        (sb * inv_sa).clamp(0.0, 1.0),
                                                    ];
                                                    unsafe {
                                                        let d = &mut *base.add(srow + px);
                                                        if mode == BlendMode::Normal {
                                                            blend_f32_pixel(d, rgb, a_s, premul);
                                                        } else {
                                                            let a_b = d[3];
                                                            let a_r = a_b + a_s - a_b * a_s;
                                                            if a_r > 1e-7 {
                                                                let blended = crate::render::blend::blend_rgb(mode, [d[0], d[1], d[2]], rgb);
                                                                let inv_ar = 1.0 / a_r;
                                                                let k_b = (1.0 - a_s) * a_b;
                                                                let k_s = (1.0 - a_b) * a_s;
                                                                let k_both = a_b * a_s;
                                                                d[0] = (k_b * d[0] + k_s * rgb[0] + k_both * blended[0]) * inv_ar;
                                                                d[1] = (k_b * d[1] + k_s * rgb[1] + k_both * blended[1]) * inv_ar;
                                                                d[2] = (k_b * d[2] + k_s * rgb[2] + k_both * blended[2]) * inv_ar;
                                                                d[3] = a_r;
                                                            }
                                                        }
                                                    }
                                                }
                                            });
                                        } else {
                                            for ry in 0..cur_out_h {
                                                let py = py_band + ry;
                                                let ty_base = ry * DAG_SS;
                                                let srow = py * dw;
                                                for px in vis_x0..vis_x1 {
                                                    let clip_a = clip_ref.map_or(1.0, |c| c.alpha_at(px, py));
                                                    if clip_a <= 0.0 {
                                                        continue;
                                                    }
                                                    let tx_base = (px - dx0) * DAG_SS;
                                                    let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                                    for sy in 0..DAG_SS {
                                                        let row = &sbuf_ref[(ty_base + sy) * rw + tx_base..(ty_base + sy) * rw + tx_base + DAG_SS];
                                                        for p in row {
                                                            let a = p[3];
                                                            if a > 0.0 {
                                                                sr += p[0] * a;
                                                                sg += p[1] * a;
                                                                sb += p[2] * a;
                                                                sa += a;
                                                            }
                                                        }
                                                    }
                                                    let a_avg = sa * inv_s2;
                                                    if a_avg <= 1e-6 {
                                                        continue;
                                                    }
                                                    let inv_sa = 1.0 / sa;
                                                    let rgb = [
                                                        (sr * inv_sa).clamp(0.0, 1.0),
                                                        (sg * inv_sa).clamp(0.0, 1.0),
                                                        (sb * inv_sa).clamp(0.0, 1.0),
                                                    ];
                                                    self.surface.composite_pixel(
                                                        srow + px,
                                                        rgb,
                                                        a_avg * clip_a,
                                                        opacity,
                                                        mode,
                                                        sm_ref,
                                                    );
                                                }
                                            }
                                        }
                                        py_band += cur_out_h;
                                    }
                                    self.cache.release_huge_forms();
                                    return;
                                }
                            }
                        }

                        let rw = pick_bucket(screen_w);
                        let rh = pick_bucket(screen_h);
                        let state_hash = inherited_form_state_hash_with(&self.state, false);
                        let key = (st.obj_num, rw, rh, state_hash);
                        let cached = if let Some(hit) = self.cache.isolated_forms.get(&key) {
                            Arc::clone(hit)
                        } else {
                            let local_ctm = Matrix([
                                rw as f64 / bw_pt,
                                0.0,
                                0.0,
                                -(rh as f64) / bh_pt,
                                -bb[0] * (rw as f64 / bw_pt),
                                bb[3] * (rh as f64 / bh_pt),
                            ]);
                            let form_res = match dict_get(&st.dict, b"Resources") {
                                Some(r) => self.doc.resolve(r).unwrap_or_else(|_| parent_res.clone()),
                                None => parent_res.clone(),
                            };
                            let body_opt = self.doc.decode_stream(st, 64 * 1024 * 1024).ok();
                            self.flush_pending_clip_fill();

                            // Strip-tiled construction for > 4096x4096 point buffers (caps transient float buffer at ~200 MB!)
                            let built_surf = if rw.saturating_mul(rh) > 4096 * 4096 {
                                const STRIP_H: usize = 1024;
                                let mut out_u16: Vec<[u16; 4]> = Vec::with_capacity(rw * rh);
                                unsafe {
                                    out_u16.set_len(rw * rh);
                                }
                                let mut strip_buf = vec![[0.0f32; 4]; rw * STRIP_H.min(rh)];
                                let mut ty0 = 0usize;
                                while ty0 < rh {
                                    let sh_s = (rh - ty0).min(STRIP_H);
                                    let n_s = rw * sh_s;
                                    if ty0 > 0 {
                                        let nt = crate::pool::available_threads();
                                        let ck = ((n_s + nt - 1) / nt).max(16_384);
                                        crate::pool::parallel_chunks_mut(&mut strip_buf[..n_s], ck, |_, sl| {
                                            sl.fill([0.0; 4]);
                                        });
                                    }
                                    let mut strip_ctm = local_ctm;
                                    strip_ctm.0[5] -= ty0 as f64;
                                    let child_surf = Surface {
                                        width: rw,
                                        height: sh_s,
                                        pixels: strip_buf,
                                        rgb8: None,
                                        initial_backdrop: None,
                                        group_shape: None,
                                        group_alpha: None,
                                        isolated: true,
                                        knockout: false,
                                        pending_bg: None,
                                        premul: false,
                                        dirty_y0: 0,
                                        dirty_y1: sh_s,
                                    };
                                    let saved_surf = std::mem::replace(&mut self.surface, child_surf);
                                    let saved_state = self.state.clone();
                                    let saved_path = std::mem::take(&mut self.path);
                                    let saved_clip = self.pending_clip.take();
                                    let saved_base = self.base_ctm;
                                    let saved_page_inv = self.page_inv.take();
                                    let saved_screen_scale = self.screen_scale;
                                    let saved_hairline = self.hairline_scale;

                                    let mut child_state = saved_state.clone();
                                    child_state.ctm = strip_ctm;
                                    child_state.clip = None;
            child_state.lazy_clips = None;
                                    child_state.fill_alpha = 1.0;
                                    child_state.stroke_alpha = 1.0;
                                    child_state.blend_mode = BlendMode::Normal;
                                    child_state.soft_mask = None;
                                    self.state = child_state;
                                    self.base_ctm = strip_ctm;
                                    self.screen_scale = (screen_w / rw as f64).max(screen_h / rh as f64);
                                    self.hairline_scale = ((rw as f64 / screen_w.max(1.0))
                                        .max(rh as f64 / screen_h.max(1.0)))
                                        .clamp(1.0, 24.0);
                                    self.form_depth += 1;
                                    if st.obj_num != 0 {
                                        self.active_forms.push(st.obj_num);
                                    }
                                    if let Some(ref body) = body_opt {
                                        let _ = self.execute_stream(body, &form_res);
                                    }
                                    self.flush_pending_clip_fill();
                                    if st.obj_num != 0 {
                                        self.active_forms.pop();
                                    }
                                    self.form_depth -= 1;

                                    let done = std::mem::replace(&mut self.surface, saved_surf);
                                    self.state = saved_state;
                                    self.path = saved_path;
                                    self.pending_clip = saved_clip;
                                    self.base_ctm = saved_base;
                                    self.page_inv = saved_page_inv;
                                    self.screen_scale = saved_screen_scale;
                                    self.hairline_scale = saved_hairline;
                                    strip_buf = done.pixels;
                                    CachedFormSurface::quantize_strip_into(
                                        &strip_buf[..n_s],
                                        &mut out_u16[ty0 * rw..(ty0 + sh_s) * rw],
                                    );
                                    ty0 += sh_s;
                                }
                                CachedFormSurface {
                                    width: rw,
                                    height: rh,
                                    bbox: bb,
                                    pixels: out_u16,
                                }
                            } else {
                                let child_surf = Surface {
                                    width: rw,
                                    height: rh,
                                    pixels: vec![[0.0, 0.0, 0.0, 0.0]; rw * rh],
                                    rgb8: None,
                                    initial_backdrop: None,
                                    group_shape: None,
                                    group_alpha: None,
                                    isolated: true,
                                    knockout: false,
                                    pending_bg: None,
                                    premul: false,
                                    dirty_y0: 0,
                                    dirty_y1: rh,
                                };
                                let saved_surf = std::mem::replace(&mut self.surface, child_surf);
                                let saved_state = self.state.clone();
                                let saved_path = std::mem::take(&mut self.path);
                                let saved_clip = self.pending_clip.take();
                                let saved_base = self.base_ctm;
                                let saved_page_inv = self.page_inv.take();
                                let saved_screen_scale = self.screen_scale;
                                let saved_hairline = self.hairline_scale;

                                let mut child_state = saved_state.clone();
                                child_state.ctm = local_ctm;
                                child_state.clip = None;
            child_state.lazy_clips = None;
                                child_state.fill_alpha = 1.0;
                                child_state.stroke_alpha = 1.0;
                                child_state.blend_mode = BlendMode::Normal;
                                child_state.soft_mask = None;
                                self.state = child_state;
                                self.base_ctm = local_ctm;
                                self.screen_scale = (screen_w / rw as f64).max(screen_h / rh as f64);
                                self.hairline_scale = ((rw as f64 / screen_w.max(1.0))
                                    .max(rh as f64 / screen_h.max(1.0)))
                                    .clamp(1.0, 24.0);
                                self.form_depth += 1;
                                if st.obj_num != 0 {
                                    self.active_forms.push(st.obj_num);
                                }
                                if let Some(ref body) = body_opt {
                                    let _ = self.execute_stream(body, &form_res);
                                }
                                self.flush_pending_clip_fill();
                                if st.obj_num != 0 {
                                    self.active_forms.pop();
                                }
                                self.form_depth -= 1;

                                let done = std::mem::replace(&mut self.surface, saved_surf);
                                self.state = saved_state;
                                self.path = saved_path;
                                self.pending_clip = saved_clip;
                                self.base_ctm = saved_base;
                                self.page_inv = saved_page_inv;
                                self.screen_scale = saved_screen_scale;
                                self.hairline_scale = saved_hairline;
                                CachedFormSurface::from_straight(rw, rh, bb, done.pixels)
                            };

                            let is_huge_root = self.form_depth == 0 && (rw > 4096 || rh > 4096);
                            let entry = Arc::new(built_surf);
                            if !is_huge_root && self.cache.isolated_forms.len() < 256 {
                                let est = rw.saturating_mul(rh).saturating_mul(8);
                                self.cache.charge_bytes(est);
                                self.cache.isolated_forms.insert(key, Arc::clone(&entry));
                            }
                            entry
                        };

                        self.flush_pending_clip_fill();
                        self.ensure_clip_materialized();
                        blit_cached_form(
                            &mut self.surface,
                            &cached,
                            total_ctm,
                            self.state.fill_alpha,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                            self.screen_scale >= 0.999,
                        );
                        if self.form_depth == 0 {
                            self.cache.release_huge_forms();
                        }
                        return;
                    }
                }
                }
            }
        }

        // Cross-page Form XObject compact sparse RGBA8 stamp cache (`pergamino` cenefa!):
        // Skips 85%+ transparent interior for < 0.3ms blits on `scroll`, and renders directly
        // without allocating a 181 MB temporary surface on huge `> 4M px` single-page zooms!
        // Never stamp-cache a non-group Form that (directly or via nested XObjects/Patterns)
        // declares `/ExtGState` with non-Normal blend modes or `/SMask`, which must compose
        // directly against the live page backdrop (ISO 32000-1 §8.10 / §11.3)!
        let form_has_extgstate = if group_info.is_none() && self.form_depth == 0 && st.obj_num != 0 && st.data_len >= 1024 {
            let mut visited = std::collections::HashSet::new();
            let mut budget = 64usize;
            match dict_get(&st.dict, b"Resources") {
                Some(r) => self
                    .doc
                    .resolve_arc(r)
                    .ok()
                    .map(|o| resources_may_blend_or_smask(self.doc, &o, 0, &mut visited, &mut budget))
                    .unwrap_or(true),
                None => resources_may_blend_or_smask(self.doc, parent_res, 0, &mut visited, &mut budget),
            }
        } else {
            false
        };
        if group_info.is_none()
            && self.form_depth == 0
            && st.obj_num != 0
            && st.data_len >= 1024
            && !form_has_extgstate
            && self.state.fill_pattern.is_none()
            && self.state.stroke_pattern.is_none()
            && self.surface.width * self.surface.height <= 4_000_000
            && self.state.clip.is_none()
            && self.state.lazy_clips.is_none()
            && self.state.soft_mask.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.fill_alpha >= 0.999
            && self.state.stroke_alpha >= 0.999
        {
            let ctm_q = self.state.ctm.0.map(|v| (v * 1e5).round() as i64);
            let state_hash = inherited_form_state_hash(&self.state);
            let key = (st.obj_num, self.surface.width, self.surface.height, ctm_q, state_hash);
            if let Some(stamp) = self.cache.page_forms.get(&key).cloned() {
                self.flush_pending_clip_fill();
                blit_compact_stamp(&mut self.surface, &stamp);
                return;
            }
            if self.cache.page_forms.len() < 16 {
                let w = self.surface.width;
                let h = self.surface.height;
                let stamp_surf = Surface {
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
                self.flush_pending_clip_fill();
                let saved_surf = std::mem::replace(&mut self.surface, stamp_surf);
                let saved_state = self.state.clone();
                let saved_stack = std::mem::take(&mut self.stack);
                let saved_path = std::mem::take(&mut self.path);
                let saved_clip = self.pending_clip.take();
                self.active_font = None;
                self.form_depth += 1;
                if st.obj_num != 0 {
                    self.active_forms.push(st.obj_num);
                }
                let _ = self.render_form_body(st, parent_res);
                if st.obj_num != 0 {
                    self.active_forms.pop();
                }
                self.form_depth -= 1;
                let done = std::mem::replace(&mut self.surface, saved_surf);
                self.state = saved_state;
                self.stack = saved_stack;
                self.path = saved_path;
                self.pending_clip = saved_clip;
                self.active_font = None;

                let mut spans = Vec::with_capacity(done.pixels.len() / 6);
                for (idx, p) in done.pixels.iter().enumerate() {
                    let a = p[3];
                    if a <= 1e-4 {
                        continue;
                    }
                    spans.push((
                        idx as u32,
                        [
                            (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (p[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (p[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ],
                    ));
                }
                let stamp = Arc::new(CompactStamp {
                    width: w,
                    height: h,
                    spans,
                });
                let stamp_bytes = stamp.spans.len().saturating_mul(8) + 64;
                blit_compact_stamp(&mut self.surface, &stamp);
                self.cache.charge_bytes(stamp_bytes);
                self.cache.page_forms.insert(key, stamp);
                return;
            }
        }

        // Guard against non-cached exponential acyclic Form XObject DAGs (`k^d` DoS like `forms_curva` 10^15)
        // while allowing 1.5M explicit root-level stamps (`forms_cien_mil`, `do_millon`)!
        const MAX_TOTAL_FORM_CALLS: usize = 1_500_000;
        const MAX_NESTED_FORM_CALLS: usize = 32_768;
        if self.total_form_calls >= MAX_TOTAL_FORM_CALLS {
            return;
        }
        if self.form_depth >= 1 {
            if self.nested_form_calls >= MAX_NESTED_FORM_CALLS {
                return;
            }
            self.nested_form_calls += 1;
        }
        self.total_form_calls += 1;

        let saved_state = self.state.clone();
        let saved_stack = std::mem::take(&mut self.stack);
        let saved_path = std::mem::take(&mut self.path);
        let saved_clip = self.pending_clip.take();
        self.active_font = None;
        self.form_depth += 1;
        if st.obj_num != 0 {
            self.active_forms.push(st.obj_num);
        }

        if let Some(gdict) = group_info {
            let isolated = gdict.dict_get(b"I").and_then(|o| o.as_bool()).unwrap_or(false);
            let knockout = gdict.dict_get(b"K").and_then(|o| o.as_bool()).unwrap_or(false);
            let group_opacity = saved_state.fill_alpha;
            let group_mode = saved_state.blend_mode;
            let group_smask = saved_state.soft_mask.clone();

            // ISO 32000-1 §11.4.4–§11.4.6 Exact Transparency Group Pass-Through Elision:
            let can_elide_group = !self.surface.knockout
                && group_opacity >= 0.9999
                && group_mode == BlendMode::Normal
                && group_smask.is_none()
                && if !knockout {
                    !isolated || {
                        let mut visited = std::collections::HashSet::new();
                        let mut budget = 64usize;
                        form_resources_normal_blend_only(
                            self.doc,
                            st,
                            parent_res,
                            0,
                            &mut visited,
                            &mut budget,
                        )
                    }
                } else {
                    !isolated && form_resources_opaque_normal_leaf(self.doc, st, parent_res)
                };

            if can_elide_group {
                self.state.fill_alpha = 1.0;
                self.state.stroke_alpha = 1.0;
                self.state.blend_mode = BlendMode::Normal;
                self.state.soft_mask = None;
                let _ = self.render_form_body_with_mode(st, parent_res, true);
                if st.obj_num != 0 {
                    self.active_forms.pop();
                }
                self.form_depth -= 1;
                self.state = saved_state;
                self.stack = saved_stack;
                self.path = saved_path;
                self.pending_clip = saved_clip;
                self.active_font = None;
                return;
            }
            self.flush_pending_clip_fill();

            // Tightly crop the transparency group surface to the Form's transformed /BBox
            // intersected with the active clip bbox (works for BOTH rectangular AND arbitrary/rounded clips)!
            let crop_box = if let Some(bb) = read_form_bbox(self.doc, st) {
                let g_ctm = match read_form_matrix_opt(self.doc, st) {
                    Some(m) => self.state.ctm.concat(m),
                    None => self.state.ctm,
                };
                let corners = [
                    g_ctm.transform(bb[0], bb[1]),
                    g_ctm.transform(bb[2], bb[1]),
                    g_ctm.transform(bb[2], bb[3]),
                    g_ctm.transform(bb[0], bb[3]),
                ];
                let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                let cb = self.clip_bbox();
                let gx0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
                let gy0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
                let gx1 = (max_x.ceil().max(0.0) as usize).max(gx0).min(cb[2]);
                let gy1 = (max_y.ceil().max(0.0) as usize).max(gy0).min(cb[3]);
                Some((gx0, gy0, gx1 - gx0, gy1 - gy0))
            } else {
                None
            };

            if let Some((ox, oy, gw, gh)) = crop_box {
                if gw == 0 || gh == 0 {
                    if st.obj_num != 0 {
                        self.active_forms.pop();
                    }
                    self.form_depth -= 1;
                    self.state = saved_state;
                    self.stack = saved_stack;
                    self.path = saved_path;
                    self.pending_clip = saved_clip;
                    self.active_font = None;
                    return;
                }
                let Ok(cropped_parent_clip) = self.resolve_clip_window([ox, oy, ox + gw, oy + gh]) else {
                    if st.obj_num != 0 {
                        self.active_forms.pop();
                    }
                    self.form_depth -= 1;
                    self.state = saved_state;
                    self.stack = saved_stack;
                    self.path = saved_path;
                    self.pending_clip = saved_clip;
                    self.active_font = None;
                    return;
                };
                #[cfg(feature = "trace")]
                let _trace_galloc = crate::trace::Phase::new("group: alloc cropped");
                let child_surf =
                    Surface::new_group_cropped(&self.surface, isolated, knockout, ox, oy, gw, gh);
                #[cfg(feature = "trace")]
                drop(_trace_galloc);
                let parent_surf = std::mem::replace(&mut self.surface, child_surf);
                let saved_base = self.base_ctm;

                self.state.ctm.0[4] -= ox as f64;
                self.state.ctm.0[5] -= oy as f64;
                self.base_ctm.0[4] -= ox as f64;
                self.base_ctm.0[5] -= oy as f64;
                if let Some(ref mut fp) = self.state.fill_pattern {
                    fp.anchor_base_ctm.0[4] -= ox as f64;
                    fp.anchor_base_ctm.0[5] -= oy as f64;
                }
                if let Some(ref mut sp) = self.state.stroke_pattern {
                    sp.anchor_base_ctm.0[4] -= ox as f64;
                    sp.anchor_base_ctm.0[5] -= oy as f64;
                }
                self.state.lazy_clips = None;
                self.state.clip = cropped_parent_clip.and_then(|cl| cl.translated_crop(ox, oy, gw, gh).map(Arc::new));
                self.state.fill_alpha = 1.0;
                self.state.stroke_alpha = 1.0;
                self.state.blend_mode = BlendMode::Normal;
                self.state.soft_mask = None;

                let _ = self.render_form_body(st, parent_res);

                self.base_ctm = saved_base;
                let finished_child = std::mem::replace(&mut self.surface, parent_surf);
                #[cfg(feature = "trace")]
                let _trace_gcomp = crate::trace::Phase::new("group: composite cropped");
                self.surface.composite_group_cropped(
                    &finished_child,
                    ox,
                    oy,
                    group_opacity,
                    group_mode,
                    group_smask.as_deref(),
                );
            } else {
                self.ensure_clip_materialized();
                let child_surf = Surface::new_group(&self.surface, isolated, knockout);
                let parent_surf = std::mem::replace(&mut self.surface, child_surf);

                self.state.fill_alpha = 1.0;
                self.state.stroke_alpha = 1.0;
                self.state.blend_mode = BlendMode::Normal;
                self.state.soft_mask = None;

                let _ = self.render_form_body(st, parent_res);

                let finished_child = std::mem::replace(&mut self.surface, parent_surf);
                self.surface.composite_group(
                    &finished_child,
                    group_opacity,
                    group_mode,
                    group_smask.as_deref(),
                );
            }
        } else {
            let _ = self.render_form_body_with_mode(st, parent_res, true);
        }

        if st.obj_num != 0 {
            self.active_forms.pop();
        }
        self.form_depth -= 1;
        self.state = saved_state;
        self.stack = saved_stack;
        self.path = saved_path;
        self.pending_clip = saved_clip;
        self.active_font = None;
    }

    /// Draw a plain (non-group) Form from a cache of object layers: each painting operator of its
    /// content is rasterized once, alone, into a premultiplied mip pyramid, and every use of the
    /// Form composites those layers in order with the caller's own alpha constants, blend mode,
    /// clip and soft mask, exactly as its objects would be composited one by one (ISO 32000-1
    /// §11.6.6: a Form that is not a group contributes its objects individually).
    /// Returns `false` when the Form does not qualify and must be interpreted directly.
    fn try_draw_layered_plain_form(&mut self, st: &PdfStream, parent_res: &PdfObj) -> bool {
        let Some(bb) = read_form_bbox(self.doc, st) else {
            return false;
        };
        let bw_pt = bb[2] - bb[0];
        let bh_pt = bb[3] - bb[1];
        if !(bw_pt > 1e-6 && bh_pt > 1e-6) {
            return false;
        }
        let total_ctm = self.state.ctm.concat(read_form_matrix(self.doc, st));
        let corners = [
            total_ctm.transform(bb[0], bb[1]),
            total_ctm.transform(bb[2], bb[1]),
            total_ctm.transform(bb[2], bb[3]),
            total_ctm.transform(bb[0], bb[3]),
        ];
        if corners.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
            return false;
        }
        // Footprint in texels of the raster being drawn (already supersampled): point-sampled at 2048.
        let edge_w = (corners[1].0 - corners[0].0).hypot(corners[1].1 - corners[0].1);
        let edge_h = (corners[3].0 - corners[0].0).hypot(corners[3].1 - corners[0].1);
        if !(edge_w <= 25_000.0 && edge_h <= 25_000.0) {
            return false;
        }
        let pick = |texels: f64| -> usize { ((texels - 1e-6).ceil().max(2048.0) as usize).next_power_of_two().min(2048) };
        let (rw, rh) = (pick(edge_w), pick(edge_h));

        let Some(plan) = self.form_layer_plan(st, parent_res) else {
            return false;
        };

        let key = (st.obj_num, rw, rh, inherited_form_state_hash_with(&self.state, false));
        let layers = if let Some(hit) = self.cache.layered_forms.get(&key) {
            Arc::clone(hit)
        } else {
            let local_ctm = Matrix([
                rw as f64 / bw_pt,
                0.0,
                0.0,
                -(rh as f64) / bh_pt,
                -bb[0] * (rw as f64 / bw_pt),
                bb[3] * (rh as f64 / bh_pt),
            ]);
            let blank = |w: usize, h: usize| Surface {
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
            self.flush_pending_clip_fill();
            let saved_surf = std::mem::replace(&mut self.surface, blank(rw, rh));
            let saved_state = self.state.clone();
            let saved_stack_len = self.stack.len();
            let saved_path = std::mem::take(&mut self.path);
            let saved_clip = self.pending_clip.take();
            let saved_base = self.base_ctm;
            let saved_screen_scale = self.screen_scale;
            let saved_hairline = self.hairline_scale;

            let mut child_state = saved_state.clone();
            child_state.ctm = local_ctm;
            child_state.clip = None;
            child_state.lazy_clips = None;
            child_state.fill_alpha = 1.0;
            child_state.stroke_alpha = 1.0;
            child_state.blend_mode = BlendMode::Normal;
            child_state.soft_mask = None;
            self.state = child_state;
            self.base_ctm = local_ctm;
            let screen_w = edge_w * saved_screen_scale;
            let screen_h = edge_h * saved_screen_scale;
            self.screen_scale = (screen_w / rw as f64).max(screen_h / rh as f64);
            self.hairline_scale = ((rw as f64 / screen_w.max(1.0)).max(rh as f64 / screen_h.max(1.0))).clamp(1.0, 16.0);
            self.form_depth += 1;
            self.active_forms.push(st.obj_num);
            let form_res = match dict_get(&st.dict, b"Resources") {
                Some(r) => self.doc.resolve(r).unwrap_or_else(|_| parent_res.clone()),
                None => parent_res.clone(),
            };
            let (body, cuts) = (&plan.0, &plan.1);
            let mut built = Vec::with_capacity(cuts.len());
            let mut start = 0usize;
            self.active_font = None;
            for &(end, is_stroke) in cuts {
                let _ = self.execute_stream_serial(&body[start..end], &form_res);
                self.flush_pending_clip_fill();
                let done = std::mem::replace(&mut self.surface, blank(rw, rh));
                built.push((CachedFormSurface::from_straight_binary_shape(rw, rh, bb, done.pixels), is_stroke));
                start = end;
            }
            self.active_font = None;
            self.active_forms.pop();
            self.form_depth -= 1;
            self.surface = saved_surf;
            self.stack.truncate(saved_stack_len);
            self.state = saved_state;
            self.path = saved_path;
            self.pending_clip = saved_clip;
            self.base_ctm = saved_base;
            self.screen_scale = saved_screen_scale;
            self.hairline_scale = saved_hairline;

            let entry = Arc::new(built);
            if self.cache.layered_forms.len() < 256 {
                self.cache
                    .charge_bytes(rw.saturating_mul(rh).saturating_mul(8).saturating_mul(entry.len()));
                self.cache.layered_forms.insert(key, Arc::clone(&entry));
            }
            entry
        };

        self.flush_pending_clip_fill();
        self.ensure_clip_materialized();
        for (layer, is_stroke) in layers.iter() {
            let alpha = if *is_stroke { self.state.stroke_alpha } else { self.state.fill_alpha };
            blit_cached_form(
                &mut self.surface,
                layer,
                total_ctm,
                alpha,
                self.state.blend_mode,
                self.state.clip.as_deref(),
                self.state.soft_mask.as_deref(),
                false,
            );
        }
        true
    }

    fn render_form_body(&mut self, st: &PdfStream, parent_res: &PdfObj) -> Result<()> {
        self.render_form_body_with_mode(st, parent_res, false)
    }

    fn render_form_body_with_mode(
        &mut self,
        st: &PdfStream,
        parent_res: &PdfObj,
        keep_batch: bool,
    ) -> Result<()> {
        if let Some(m) = read_form_matrix_opt(self.doc, st) {
            self.state.ctm = self.state.ctm.concat(m);
        }
        // Clip to /BBox (zero-clone via `get_object` for indirect `/BBox`, zero-alloc rect clip!)
        if let Some([x0, y0, x1, y1]) = read_form_bbox(self.doc, st) {
            let axis_aligned_rect = if self.state.ctm.0[1].abs() < 1e-6
                && self.state.ctm.0[2].abs() < 1e-6
            {
                let (ax, ay) = self.state.ctm.transform(x0, y0);
                let (bx, by) = self.state.ctm.transform(x1, y1);
                let (min_x, max_x) = if ax < bx { (ax, bx) } else { (bx, ax) };
                let (min_y, max_y) = if ay < by { (ay, by) } else { (by, ay) };
                Some([min_x, min_y, max_x, max_y])
            } else {
                None
            };
            let is_noop_bbox = if let Some([min_x, min_y, max_x, max_y]) = axis_aligned_rect {
                let cb = self.clip_bbox();
                min_x <= cb[0] as f64 + 1e-4
                    && min_y <= cb[1] as f64 + 1e-4
                    && max_x >= cb[2] as f64 - 1e-4
                    && max_y >= cb[3] as f64 - 1e-4
            } else {
                false
            };
            if !is_noop_bbox {
                if cfg!(feature = "legacy-flush") && !self.fill_batch.is_empty() {
                    self.flush_fill_batch();
                }
                if self.dash_layer.active {
                    if !self.fill_batch.is_empty() {
                        self.flush_fill_batch();
                    }
                    self.ensure_clip_materialized();
                    self.surface.ensure_bg();
                    self.dash_layer
                        .flush(&mut self.surface, self.state.clip.as_deref());
                }
                if let Some(rect) = axis_aligned_rect {
                    if !self.deferred_clip.is_active()
                        && self.state.lazy_clips.is_none()
                        && self.state.clip.as_ref().map_or(true, |c| c.is_rect())
                    {
                        if let Some(ref mut clip_arc) = self.state.clip {
                            Arc::make_mut(clip_arc).intersect_rect(rect);
                        } else {
                            self.state.clip = Some(Arc::new(ClipMask::from_rect(
                                self.surface.width,
                                self.surface.height,
                                rect,
                            )));
                        }
                    } else if !cfg!(feature = "legacy-flush") && !self.deferred_clip.is_active() {
                        let mut p = Path::new();
                        p.rect(x0, y0, x1 - x0, y1 - y0);
                        let subs = flatten_path(&p, self.state.ctm, 0.15);
                        let new_bb = subpaths_clamped_bbox(&subs, self.clip_bbox()).unwrap_or([0, 0, 0, 0]);
                        let poly_arc = Arc::new(subs);
                        if let Some(ref mut lc_arc) = self.state.lazy_clips {
                            let lc = Arc::make_mut(lc_arc);
                            lc.bbox = new_bb;
                            lc.polys.push((poly_arc, FillRule::NonZero));
                        } else {
                            self.state.lazy_clips = Some(Arc::new(crate::render::state::LazyClipChain {
                                bbox: new_bb,
                                polys: vec![(poly_arc, FillRule::NonZero)],
                            }));
                        }
                    } else {
                        if !self.fill_batch.is_empty() {
                            self.flush_fill_batch();
                        }
                        self.ensure_clip_materialized();
                        let mut p = Path::new();
                        p.rect(x0, y0, x1 - x0, y1 - y0);
                        let subs = flatten_path(&p, self.state.ctm, 0.15);
                        let clip_arc = self.state.clip.get_or_insert_with(|| {
                            Arc::new(ClipMask::full(self.surface.width, self.surface.height))
                        });
                        intersect_clip_mask(
                            Arc::make_mut(clip_arc),
                            &subs,
                            FillRule::NonZero,
                            &mut self.deferred_clip,
                            &mut self.clip_scratch,
                            Some(&mut self.surface),
                        );
                    }
                } else if !cfg!(feature = "legacy-flush") && !self.deferred_clip.is_active() {
                    let mut p = Path::new();
                    p.rect(x0, y0, x1 - x0, y1 - y0);
                    let subs = flatten_path(&p, self.state.ctm, 0.15);
                    let new_bb = subpaths_clamped_bbox(&subs, self.clip_bbox()).unwrap_or([0, 0, 0, 0]);
                    let poly_arc = Arc::new(subs);
                    if let Some(ref mut lc_arc) = self.state.lazy_clips {
                        let lc = Arc::make_mut(lc_arc);
                        lc.bbox = new_bb;
                        lc.polys.push((poly_arc, FillRule::NonZero));
                    } else {
                        self.state.lazy_clips = Some(Arc::new(crate::render::state::LazyClipChain {
                            bbox: new_bb,
                            polys: vec![(poly_arc, FillRule::NonZero)],
                        }));
                    }
                } else {
                    if !self.fill_batch.is_empty() {
                        self.flush_fill_batch();
                    }
                    self.ensure_clip_materialized();
                    let mut p = Path::new();
                    p.rect(x0, y0, x1 - x0, y1 - y0);
                    let subs = flatten_path(&p, self.state.ctm, 0.15);
                    let clip_arc = self.state.clip.get_or_insert_with(|| {
                        Arc::new(ClipMask::full(self.surface.width, self.surface.height))
                    });
                    intersect_clip_mask(
                        Arc::make_mut(clip_arc),
                        &subs,
                        FillRule::NonZero,
                        &mut self.deferred_clip,
                        &mut self.clip_scratch,
                        Some(&mut self.surface),
                    );
                }
            }
        }

        let form_res_arc = dict_get(&st.dict, b"Resources")
            .and_then(|r| self.doc.resolve_arc(r).ok());
        let form_res: &PdfObj = match &form_res_arc {
            Some(a) => a,
            None => parent_res,
        };
        let saved_base = self.base_ctm;
        self.base_ctm = self.state.ctm;
        let form_max = if self.form_depth <= 1 {
            1536 * 1024 * 1024
        } else {
            128 * 1024 * 1024
        };
        let res = if self.form_depth <= 1
            && crate::pool::num_threads() >= 2
            && self.surface.width * self.surface.height <= 4_000_000
        {
            if let Some(payload) = self.doc.giant_flate_payload(st) {
                let mut wave_st = WaveExecState::new();
                let r = crate::filter::flate::inflate_zlib_wave_pooled(
                    &payload,
                    form_max,
                    |wave_cks, recycle, is_stream_end| {
                        if is_stream_end {
                            if let Some(last) = wave_cks.last_mut() {
                                last.push(b'\n');
                            }
                        }
                        self.execute_wave_chunks(
                            wave_cks,
                            recycle,
                            is_stream_end,
                            &mut wave_st,
                            form_res,
                        )
                    },
                );
                if r.is_ok() && (!wave_st.tail_buf.is_empty() || !wave_st.carry_pure.is_empty()) {
                    let mut empty = Vec::new();
                    let mut dummy_recycle = Vec::new();
                    self.execute_wave_chunks(
                        &mut empty,
                        &mut dummy_recycle,
                        true,
                        &mut wave_st,
                        form_res,
                    )
                } else {
                    r
                }
            } else {
                let mut chunks = self.doc.decode_stream_chunks(st, form_max)?;
                if chunks.len() == 1 {
                    if self.form_depth == 0 || chunks[0].len() >= 512 {
                        self.preparse_invoked_fonts(&chunks[0], form_res);
                        self.predecode_invoked_images(&chunks[0], form_res);
                    }
                    self.execute_stream_with_mode(&chunks[0], form_res, keep_batch)
                } else if chunks.len() >= 2 {
                    self.execute_stream_chunks(&mut chunks, form_res)
                } else {
                    Ok(())
                }
            }
        } else {
            let mut chunks = self.doc.decode_stream_chunks(st, form_max)?;
            if chunks.len() == 1 {
                if self.form_depth <= 2 && (self.form_depth == 0 || chunks[0].len() >= 512) {
                    self.preparse_invoked_fonts(&chunks[0], form_res);
                    self.predecode_invoked_images(&chunks[0], form_res);
                }
                self.execute_stream_with_mode(&chunks[0], form_res, keep_batch)
            } else if chunks.len() >= 2 {
                self.execute_stream_chunks(&mut chunks, form_res)
            } else {
                Ok(())
            }
        };
        self.base_ctm = saved_base;
        if keep_batch && !cfg!(feature = "legacy-flush") {
            if self.dash_layer.active {
                if !self.fill_batch.is_empty() {
                    self.flush_fill_batch();
                }
                self.ensure_clip_materialized();
                self.surface.ensure_bg();
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            if self.deferred_clip.is_active() {
                if !self.fill_batch.is_empty() {
                    self.flush_fill_batch();
                }
                self.ensure_clip_materialized();
                self.surface.ensure_bg();
                flush_clip_pending_fill(
                    &mut self.deferred_clip,
                    self.state.clip.as_deref(),
                    &mut self.surface,
                );
            }
        } else {
            self.flush_pending_clip_fill();
        }
        res
    }

    #[cfg(feature = "trace")]
    fn draw_image_xobject(&mut self, st: &PdfStream, resources: &PdfObj) {
        let t0 = std::time::Instant::now();
        let before = crate::trace::blit_ms();
        self.draw_image_xobject_impl(st, resources);
        let total = t0.elapsed().as_secs_f64() * 1000.0;
        let blit = crate::trace::blit_ms() - before;
        crate::trace::add_image_ms(total);
        if !crate::trace::verbose() {
            return;
        }
        let geti = |k: &[u8]| dict_get(&st.dict, k).and_then(|o| self.doc.resolve_i64(o)).unwrap_or(0);
        let filt = dict_get(&st.dict, b"Filter").map(|o| format!("{:?}", self.doc.resolve(o).ok())).unwrap_or_default();
        let m = self.state.ctm.0;
        eprintln!(
            "[trace] image obj {:5} {}x{} bpc {} -> {:.0}x{:.0} px  total {:7.3} ms (decode+setup {:7.3}, blit {:7.3})  smask={} cs={:.40} {:.60}",
            st.obj_num, geti(b"Width"), geti(b"Height"), geti(b"BitsPerComponent"),
            m[0].hypot(m[1]), m[2].hypot(m[3]), total, total - blit, blit,
            dict_get(&st.dict, b"SMask").is_some(),
            dict_get(&st.dict, b"ColorSpace").map(|o| format!("{:?}", o)).unwrap_or_default(),
            filt.replace('\n', " ")
        );
    }

    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    fn draw_image_xobject(&mut self, st: &PdfStream, resources: &PdfObj) {
        self.draw_image_xobject_impl(st, resources)
    }

    fn draw_image_xobject_impl(&mut self, st: &PdfStream, resources: &PdfObj) {
        // ISO 32000-1 §8.11.3.2: Optional Content (/OC) on an Image XObject hides it when off.
        if let Some(oc_raw) = dict_get(&st.dict, b"OC") {
            if !self.doc.is_oc_visible(oc_raw) {
                return;
            }
        }
        let w = dict_get(&st.dict, b"Width")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        let h = dict_get(&st.dict, b"Height")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        if w <= 0 || h <= 0 {
            return;
        }
        // Guard against hostile `ancho_gigante` (e.g. 2^31 × 2^31 where stream has only a few bytes)
        if w > 500_000 || h > 500_000 {
            return;
        }
        // Early pre-decode culling: if the transformed image quad is completely outside the active
        // clip/page bounding box, skip decoding the compressed JPX/JPEG/Flate stream altogether!
        let p0 = self.state.ctm.transform(0.0, 0.0);
        let p1 = self.state.ctm.transform(1.0, 0.0);
        let p2 = self.state.ctm.transform(1.0, 1.0);
        let p3 = self.state.ctm.transform(0.0, 1.0);
        let img_min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
        let img_max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
        let img_min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
        let img_max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
        let cb = self.clip_bbox();
        if img_max_x <= cb[0] as f64
            || img_min_x >= cb[2] as f64
            || img_max_y <= cb[1] as f64
            || img_min_y >= cb[3] as f64
        {
            return;
        }
        // Fast hit on persistent cross-render / parallel pre-decoded image cache (`scale_shift = 0` full res)!
        if st.obj_num != 0 {
            if let Some(hit) = self.cache.decoded_images.get(&(st.obj_num, 0)).cloned() {
                if hit.bpc.is_some() || hit.cs_name.is_some() {
                    let mut synth_dict = st.dict.clone();
                    if let Some(cs_name) = hit.cs_name {
                        synth_dict.retain(|(k, _)| k != b"ColorSpace" && k != b"CS");
                        synth_dict.push((b"ColorSpace".to_vec(), PdfObj::Name(cs_name.to_vec())));
                        // Clear CMYK `/Decode` when pre-converted to sRGB8
                        if cs_name == b"DeviceRGB" {
                            synth_dict.retain(|(k, _)| k != b"Decode" && k != b"D");
                        }
                    }
                    if let Some(bpc) = hit.bpc {
                        synth_dict.retain(|(k, _)| k != b"BitsPerComponent" && k != b"BPC");
                        synth_dict.push((b"BitsPerComponent".to_vec(), PdfObj::Int(bpc as i64)));
                    }
                    self.blit_image(&synth_dict, &hit.data, hit.width, hit.height, resources);
                } else {
                    self.blit_image(&st.dict, &hit.data, hit.width, hit.height, resources);
                }
                return;
            }
        }
        let has_color_key_mask =
            dict_get(&st.dict, b"Mask").is_some() && dict_get(&st.dict, b"SMask").is_none();
        let screen_w = (p1.0 - p0.0).hypot(p1.1 - p0.1);
        let screen_h = (p3.0 - p0.0).hypot(p3.1 - p0.1);
        // Direct `/JPXDecode` fast path: supports omitted `/ColorSpace`/`/BitsPerComponent` (ISO 32000 §7.4.9)
        // and native JPEG 2000 multi-resolution DWT downscaling for giant images (e.g. 12608×16806)!
        // Disable pre-decode downscaling when `/Mask` color-key masking is active (ISO 32000-1 §8.9.6.4).
        let is_direct_jpx = dict_get(&st.dict, b"Filter")
            .and_then(|o| self.doc.resolve(o).ok())
            .map(|o| match o {
                PdfObj::Name(n) => n == b"JPXDecode",
                PdfObj::Array(a) if a.len() == 1 => a[0].as_name() == Some(b"JPXDecode"),
                _ => false,
            })
            .unwrap_or(false);
        if is_direct_jpx {
            let pdf_cs = dict_get(&st.dict, b"ColorSpace")
                .and_then(|cso| self.resolve_colorspace_cached(cso, resources).ok());
            let pdf_ncomp = pdf_cs.as_ref().map(|c| c.num_components());
            let pdf_bpc = dict_get(&st.dict, b"BitsPerComponent")
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|o| o.as_i64())
                .map(|v| v.clamp(1, 16) as usize);
            let screen_span = screen_w.max(screen_h);
            // Never discard JPX wavelet resolution levels on `/Indexed` images (averaging palette
            // indices corrupts colors, e.g. `issue12213`) or `/Mask` color-keyed images!
            let is_indexed = matches!(pdf_cs, Some(ColorSpace::Indexed { .. }));
            let hint = if has_color_key_mask || is_indexed {
                None
            } else {
                Some(
                    ((screen_span * 0.80).ceil() as usize)
                        .clamp(128, self.surface.width.max(self.surface.height).max(1024)),
                )
            };
            // Resolution-bucketed JPX cache key (12× speedup on repeated/warm JPX pages like `1811795|21`!)
            let jpx_key: u8 = match hint {
                None => 0,
                Some(hv) => 0x80 | ((hv / 128).clamp(0, 127) as u8),
            };
            if st.obj_num != 0 {
                if let Some(hit) = self.cache.decoded_images.get(&(st.obj_num, jpx_key)).cloned() {
                    let mut synth_dict = st.dict.clone();
                    if let Some(cs_name) = hit.cs_name {
                        if pdf_cs.is_none() {
                            synth_dict.push((b"ColorSpace".to_vec(), PdfObj::Name(cs_name.to_vec())));
                        }
                    }
                    if let Some(bpc) = hit.bpc {
                        if pdf_bpc != Some(bpc) {
                            synth_dict.retain(|(k, _)| k != b"BitsPerComponent" && k != b"BPC");
                            synth_dict.push((b"BitsPerComponent".to_vec(), PdfObj::Int(bpc as i64)));
                        }
                    }
                    self.blit_image(&synth_dict, &hit.data, hit.width, hit.height, resources);
                    return;
                }
            }
            let payload = self.doc.stream_decrypted_bytes(st);
            let Ok(jpx_img) = crate::filter::jpx::decode_jpx_image(
                &payload,
                hint,
                pdf_ncomp,
                pdf_bpc,
                256 * 1024 * 1024,
            ) else {
                return;
            };
            let cs_name_opt: Option<&'static [u8]> = if pdf_cs.is_none() {
                Some(match jpx_img.ncomp {
                    1 => b"DeviceGray",
                    4 => b"DeviceCMYK",
                    _ => b"DeviceRGB",
                })
            } else {
                None
            };
            let mut synth_dict = st.dict.clone();
            if let Some(cs_name) = cs_name_opt {
                synth_dict.push((b"ColorSpace".to_vec(), PdfObj::Name(cs_name.to_vec())));
            }
            // `A2-ALTO-03`: always reflect the actual output `jpx_img.bpc` (e.g. 12-bit JPX normalized
            // to 16-bit big-endian!) so `blit_image` never reads 16-bit data with a 12-bit stride.
            if pdf_bpc != Some(jpx_img.bpc) {
                synth_dict.retain(|(k, _)| k != b"BitsPerComponent" && k != b"BPC");
                synth_dict.push((b"BitsPerComponent".to_vec(), PdfObj::Int(jpx_img.bpc as i64)));
            }
            self.blit_image(&synth_dict, &jpx_img.data, jpx_img.width, jpx_img.height, resources);
            if st.obj_num != 0
                && jpx_img.data.len() <= 24 * 1024 * 1024
                && self.cache.decoded_images.len() < 128
            {
                let len = jpx_img.data.len();
                self.cache.charge_bytes(len + 64);
                self.cache.decoded_images.insert(
                    (st.obj_num, jpx_key),
                    crate::render::CachedDecodedImage {
                        data: Arc::new(jpx_img.data),
                        width: jpx_img.width,
                        height: jpx_img.height,
                        bpc: Some(jpx_img.bpc),
                        cs_name: cs_name_opt,
                    },
                );
            }
            return;
        }

        // Exact 1-color solid Indexed (`hival == 0`) fast-path: every pixel has index 0!
        // Avoids inflating & box-filtering 1M-pixel solid Flate images (e.g. `3309453|p7`).
        let is_img_mask = dict_get(&st.dict, b"ImageMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        if !is_img_mask
            && dict_get(&st.dict, b"SMask").is_none()
            && dict_get(&st.dict, b"Mask").is_none()
        {
            if let Some(cso) = dict_get(&st.dict, b"ColorSpace") {
                if let Ok(cs @ ColorSpace::Indexed { hival: 0, .. }) =
                    ColorSpace::from_obj(self.doc, cso, Some(resources))
                {
                    let rgb = cs.to_rgb(&[0.0]);
                    let mut p = Path::new();
                    p.rect(0.0, 0.0, 1.0, 1.0);
                    let bbox = self.clip_bbox();
                    let opacity = self.state.fill_alpha;
                    let mode = self.state.blend_mode;
                    if let Some(r) = path_as_axis_aligned_rect(&p, self.state.ctm) {
                        if mode == BlendMode::Normal
                            && self.state.soft_mask.is_none()
                            && self.surface.isolated
                            && !self.surface.knockout
                            && self.surface.group_shape.is_none()
                            && self.surface.group_alpha.is_none()
                        {
                            self.flush_pending_clip_fill();
                            self.ensure_clip_materialized();
                            fill_rect_fast(
                                &mut self.surface,
                                r[0],
                                r[1],
                                r[2],
                                r[3],
                                rgb,
                                opacity,
                                bbox,
                                self.state.clip.as_deref(),
                            );
                            return;
                        }
                    }
                    let subs = flatten_path(&p, self.state.ctm, 0.15);
                    if let Some(mask) = rasterize_subpaths(
                        &subs,
                        self.surface.width,
                        self.surface.height,
                        bbox,
                        FillRule::NonZero,
                    ) {
                        self.flush_pending_clip_fill();
                        self.ensure_clip_materialized();
                        fill_surface_solid(
                            &mut self.surface,
                            &mask,
                            rgb,
                            opacity,
                            mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                    }
                    return;
                }
            }
        }

        let dct_color_transform: Option<i64> = dict_get(&st.dict, b"DecodeParms")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| match o {
                PdfObj::Dict(d) => d.get(b"ColorTransform").and_then(|v| self.doc.resolve_i64(v)),
                PdfObj::Array(a) => a.iter().rev().find_map(|item| {
                    self.doc
                        .resolve_arc(item)
                        .ok()
                        .and_then(|d| d.dict_get(b"ColorTransform").and_then(|v| self.doc.resolve_i64(v)))
                }),
                _ => None,
            });
        let pixels = (w as u64).saturating_mul(h as u64);
        if pixels > MAX_IMAGE_PIXELS {
            // Giant image (> 64 MP):
            // 1) Direct `/DCTDecode` OR 2-stage `[/FlateDecode /DCTDecode]` JPEG -> exact DC-only 1/8× box-downscaling (~15 ms, ~4 MB RAM)!
            // 2) Direct `/FlateDecode` -> streaming Inflate + exact box-filter downsampling (axis-aligned & rotated)!
            let giant_dct_mode: u8 = dict_get(&st.dict, b"Filter")
                .and_then(|o| self.doc.resolve(o).ok())
                .map(|o| match o {
                    PdfObj::Name(n) if n == b"DCTDecode" || n == b"DCT" => 1,
                    PdfObj::Array(a) if a.len() == 1 => {
                        if matches!(a[0].as_name(), Some(b"DCTDecode" | b"DCT")) { 1 } else { 0 }
                    }
                    PdfObj::Array(a) if a.len() == 2 => {
                        if matches!(a[0].as_name(), Some(b"FlateDecode" | b"Fl"))
                            && matches!(a[1].as_name(), Some(b"DCTDecode" | b"DCT"))
                        {
                            2
                        } else {
                            0
                        }
                    }
                    _ => 0,
                })
                .unwrap_or(0);
            if giant_dct_mode != 0 {
                let raw_bytes = self.doc.stream_decrypted_bytes(st);
                let payload_opt: Option<Vec<u8>> = if giant_dct_mode == 1 {
                    Some(raw_bytes)
                } else {
                    crate::filter::flate::inflate_zlib(&raw_bytes, 128 * 1024 * 1024).ok()
                };
                if let Some(payload) = payload_opt {
                    if !has_color_key_mask {
                        if let Ok((dw, dh, _nf, data)) =
                            crate::filter::jpeg::decode_jpeg_downscaled_8x_with_ct(
                                &payload,
                                dct_color_transform,
                            )
                        {
                            self.blit_image(&st.dict, &data, dw, dh, resources);
                            return;
                        }
                    }
                    if pixels <= 300_000_000 {
                        let shift = if has_color_key_mask { 0 } else { 2 };
                        if let Ok((dw, dh, _nf, decoded)) =
                            crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                                &payload,
                                shift,
                                dct_color_transform,
                                512 * 1024 * 1024,
                            )
                        {
                            self.blit_image(&st.dict, &decoded, dw, dh, resources);
                        }
                    }
                }
                return;
            }
            // `A2-ALTO-04..06`: try streaming Flate for unindexed 8-bit/1-bit standard Flate images;
            // otherwise (CCITT/JBIG2/LZW/RLE, 2/4/16 bpc, unrotated CMYK, /Indexed, non-default /Decode),
            // decode if total decoded bytes <= 96 MB (e.g. 67 MP 1-bit = 8.4 MB!) and downsample with exact
            // color/palette/Decode evaluation BEFORE box averaging!
            if !self.draw_giant_flate_image(st, w as usize, h as usize, resources) {
                self.draw_giant_decoded_image(st, w as usize, h as usize, resources);
            }
            return;
        }
        // Exact 1/2× and 1/4× box-IDCT fast path for large `/DCTDecode` and `[ /FlateDecode /DCTDecode ]`
        // JPEGs drawn smaller than native resolution (never used on `/Indexed` or `/Mask` images!).
        let img_is_indexed = dict_get(&st.dict, b"ColorSpace")
            .and_then(|cso| self.doc.resolve_arc(cso).ok())
            .and_then(|o| match &*o {
                PdfObj::Array(a) => a.first().and_then(|x| x.as_name()).map(|n| n == b"Indexed" || n == b"I"),
                _ => None,
            })
            .unwrap_or(false);
        let dct_mode: u8 = dict_get(&st.dict, b"Filter")
            .and_then(|o| self.doc.resolve(o).ok())
            .map(|o| match o {
                PdfObj::Name(n) if n == b"DCTDecode" || n == b"DCT" => 1,
                PdfObj::Array(a) if a.len() == 1 => {
                    if matches!(a[0].as_name(), Some(b"DCTDecode" | b"DCT")) { 1 } else { 0 }
                }
                PdfObj::Array(a) if a.len() == 2 => {
                    if matches!(a[0].as_name(), Some(b"FlateDecode" | b"Fl"))
                        && matches!(a[1].as_name(), Some(b"DCTDecode" | b"DCT"))
                    {
                        2
                    } else {
                        0
                    }
                }
                _ => 0,
            })
            .unwrap_or(0);
        let parms_ok_for_scaled_dct = match dict_get(&st.dict, b"DecodeParms")
            .and_then(|o| self.doc.resolve(o).ok())
        {
            None | Some(PdfObj::Null) => true,
            Some(PdfObj::Dict(_)) if dct_mode == 1 => true,
            Some(PdfObj::Array(a)) => {
                let mut ok = true;
                for item in &a {
                    if let Ok(d) = self.doc.resolve(item) {
                        if d.dict_get(b"Predictor").and_then(|p| self.doc.resolve_i64(p)).unwrap_or(1) > 1 {
                            ok = false;
                            break;
                        }
                    }
                }
                ok
            }
            _ => false,
        };
        if dct_mode != 0
            && !is_img_mask
            && !has_color_key_mask
            && !img_is_indexed
            && pixels <= MAX_IMAGE_PIXELS
            && pixels >= 200_000
            && w >= 256
            && h >= 256
            && parms_ok_for_scaled_dct
        {
            let ratio_x = w as f64 / screen_w.max(1.0);
            let ratio_y = h as f64 / screen_h.max(1.0);
            // `A2-MEDIO-09`: never downscale below destination resolution (`>= 4.0` for 1/4, `>= 2.0` for 1/2)!
            let scale_shift = if ratio_x >= 4.0 && ratio_y >= 4.0 {
                2
            } else if ratio_x >= 2.0 && ratio_y >= 2.0 {
                1
            } else {
                0
            };
            // Check if image ALSO has a large pure-DCT 8-bit `/SMask`: decode BOTH JPEGs concurrently on 2 cores!
            let smask_dct_info = if dct_mode == 1
                && pixels >= 262_144
                && crate::pool::available_threads() >= 2
            {
                dict_get(&st.dict, b"SMask")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_stream().cloned())
                    .and_then(|sm_st| {
                        let sw = dict_get(&sm_st.dict, b"Width")
                            .and_then(|o| self.doc.resolve(o).ok())
                            .and_then(|o| o.as_i64())? as usize;
                        let sh = dict_get(&sm_st.dict, b"Height")
                            .and_then(|o| self.doc.resolve(o).ok())
                            .and_then(|o| o.as_i64())? as usize;
                        let sbpc = dict_get(&sm_st.dict, b"BitsPerComponent")
                            .and_then(|o| self.doc.resolve(o).ok())
                            .and_then(|o| o.as_i64())
                            .unwrap_or(8);
                        if sbpc != 8 || sw.saturating_mul(sh) < 262_144 || sm_st.obj_num == 0 {
                            return None;
                        }
                        let pure_dct = dict_get(&sm_st.dict, b"Filter")
                            .or_else(|| dict_get(&sm_st.dict, b"F"))
                            .and_then(|o| self.doc.resolve(o).ok())
                            .map(|f| match f {
                                PdfObj::Name(n) => n == b"DCTDecode" || n == b"DCT",
                                PdfObj::Array(a) => a.len() == 1 && matches!(&a[0], PdfObj::Name(n) if n == b"DCTDecode" || n == b"DCT"),
                                _ => false,
                            })
                            .unwrap_or(false);
                        if !pure_dct {
                            return None;
                        }
                        let dst_max = screen_w.max(screen_h).ceil().max(1.0) as usize;
                        let src_max = sw.max(sh);
                        let sm_shift: usize = if src_max >= dst_max.saturating_mul(4) {
                            2
                        } else if src_max >= dst_max.saturating_mul(2) {
                            1
                        } else {
                            0
                        };
                        if self.cache.decoded_images.contains_key(&(sm_st.obj_num, sm_shift as u8)) {
                            return None;
                        }
                        Some((sm_st, sm_shift))
                    })
            } else {
                None
            };

            if scale_shift > 0 || smask_dct_info.is_some() {
                let s_key = scale_shift as u8;
                let cached_main = if st.obj_num != 0 {
                    self.cache.decoded_images.get(&(st.obj_num, s_key)).cloned()
                } else {
                    None
                };
                if let (Some(hit), None) = (cached_main, smask_dct_info.as_ref()) {
                    self.blit_image(&st.dict, &hit.data, hit.width, hit.height, resources);
                    return;
                }
                let raw_payload = self.doc.stream_decrypted_bytes(st);
                let jpeg_bytes_opt = if dct_mode == 1 {
                    Some(raw_payload)
                } else {
                    crate::filter::flate::inflate_zlib(&raw_payload, 64 * 1024 * 1024).ok()
                };
                if let Some(payload) = jpeg_bytes_opt {
                    let main_res: Option<(usize, usize, Vec<u8>)> = if let Some((sm_st, sm_shift)) = smask_dct_info {
                        let sm_raw = self.doc.stream_decrypted_bytes(&sm_st);
                        let main_slot = std::sync::Mutex::new(None);
                        let sm_slot = std::sync::Mutex::new(None);
                        crate::pool::parallel_for(2, |tid| {
                            if tid == 0 {
                                if let Ok((dw, dh, _nf, data)) = crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                                    &payload,
                                    scale_shift,
                                    dct_color_transform,
                                    256 * 1024 * 1024,
                                ) {
                                    *main_slot.lock().unwrap() = Some((dw, dh, data));
                                }
                            } else if let Ok((dw, dh, nf, dec)) = crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                                &sm_raw,
                                sm_shift,
                                None,
                                64 * 1024 * 1024,
                            ) {
                                if nf == 1 && dec.len() >= dw * dh {
                                    *sm_slot.lock().unwrap() = Some((dw, dh, dec));
                                }
                            }
                        });
                        if let Some((sdw, sdh, sdec)) = sm_slot.into_inner().unwrap() {
                            if sdec.len() <= 16 * 1024 * 1024 && self.cache.decoded_images.len() < 64 {
                                self.cache.charge_bytes(sdec.len() + 64);
                                self.cache.decoded_images.insert(
                                    (sm_st.obj_num, sm_shift as u8),
                                    crate::render::CachedDecodedImage {
                                        data: Arc::new(sdec),
                                        width: sdw,
                                        height: sdh,
                                        bpc: Some(8),
                                        cs_name: None,
                                    },
                                );
                            }
                        }
                        main_slot.into_inner().unwrap()
                    } else {
                        crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                            &payload,
                            scale_shift,
                            dct_color_transform,
                            256 * 1024 * 1024,
                        )
                        .ok()
                        .map(|(dw, dh, _nf, data)| (dw, dh, data))
                    };
                    if let Some((dw, dh, data)) = main_res {
                        self.blit_image(&st.dict, &data, dw, dh, resources);
                        if st.obj_num != 0 && data.len() <= 16 * 1024 * 1024 && self.cache.decoded_images.len() < 64 {
                            let len = data.len();
                            self.cache.charge_bytes(len + 64);
                            self.cache.decoded_images.insert(
                                (st.obj_num, s_key),
                                crate::render::CachedDecodedImage {
                                    data: Arc::new(data),
                                    width: dw,
                                    height: dh,
                                    bpc: None,
                                    cs_name: None,
                                },
                            );
                        }
                        return;
                    }
                }
            }
        }

        // Exact image decoded byte limit (`A2-CRIT-04`): avoid inflating 2.4 GB Flate bombs for a 16 MB image!
        let bpc_est = dict_get(&st.dict, b"BitsPerComponent")
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(if is_img_mask { 1 } else { 8 })
            .clamp(1, 16) as usize;
        let ncomp_est = if is_img_mask {
            1usize
        } else {
            dict_get(&st.dict, b"ColorSpace")
                .and_then(|cso| self.resolve_colorspace_cached(cso, resources).ok())
                .map(|c| c.num_components())
                .unwrap_or(4)
                .clamp(1, 32)
        };
        let row_bytes_est = ((w as usize).saturating_mul(ncomp_est).saturating_mul(bpc_est) + 7) / 8;
        // Include `+ 4` bytes/row headroom for PNG predictor filter bytes + trailing padding
        let img_max_out = (h as usize)
            .saturating_mul(row_bytes_est.saturating_add(4))
            .saturating_add(65_536)
            .min(256 * 1024 * 1024);

        let decoded = match self.doc.decode_stream(st, img_max_out) {
            Ok(d) => d,
            Err(crate::error::PdfError::Limit(_)) => {
                // Bounded prefix fallback for single-Flate images with huge trailing padding/bombs (`A2-CRIT-04`):
                // inflate ONLY the exact bytes needed for `w × h` raster (+ optional predictor)!
                if let Some(raw_flate) = self.doc.stream_flate_payload(st) {
                    let dp = dict_get(&st.dict, b"DecodeParms")
                        .and_then(|o| self.doc.resolve(o).ok())
                        .and_then(|o| match o {
                            PdfObj::Dict(_) => Some(o),
                            PdfObj::Array(a) if !a.is_empty() => self.doc.resolve(&a[0]).ok(),
                            _ => None,
                        });
                    let predictor = dp
                        .as_ref()
                        .and_then(|p| p.dict_get(b"Predictor"))
                        .and_then(|o| self.doc.resolve_i64(o))
                        .unwrap_or(1);
                    let extra_per_row = if (10..=15).contains(&predictor) { 1usize } else { 0usize };
                    let exact_raw = (h as usize).saturating_mul(row_bytes_est.saturating_add(extra_per_row));
                    if exact_raw > 0 && exact_raw <= 256 * 1024 * 1024 {
                        if let Ok(mut pref) = crate::filter::flate::inflate_zlib_prefix(&raw_flate, exact_raw) {
                            if predictor > 1 {
                                let p_cols = dp
                                    .as_ref()
                                    .and_then(|p| p.dict_get(b"Columns"))
                                    .and_then(|o| self.doc.resolve_i64(o))
                                    .unwrap_or(w) as usize;
                                let p_colors = dp
                                    .as_ref()
                                    .and_then(|p| p.dict_get(b"Colors"))
                                    .and_then(|o| self.doc.resolve_i64(o))
                                    .unwrap_or(ncomp_est as i64) as usize;
                                let p_bpc = dp
                                    .as_ref()
                                    .and_then(|p| p.dict_get(b"BitsPerComponent"))
                                    .and_then(|o| self.doc.resolve_i64(o))
                                    .unwrap_or(bpc_est as i64) as usize;
                                if let Ok(unpred) = crate::filter::flate::apply_predictor(
                                    pref.clone(),
                                    predictor,
                                    p_colors,
                                    p_bpc,
                                    p_cols,
                                ) {
                                    pref = unpred;
                                }
                            }
                            pref
                        } else {
                            return;
                        }
                    } else {
                        return;
                    }
                } else {
                    return;
                }
            }
            Err(_) => return,
        };
        self.blit_image(&st.dict, &decoded, w as usize, h as usize, resources);
        if st.obj_num != 0
            && decoded.len() <= 24 * 1024 * 1024
            && self.cache.decoded_images.len() < 128
            && !self.cache.decoded_images.contains_key(&(st.obj_num, 0))
        {
            let len = decoded.len();
            self.cache.charge_bytes(len + 64);
            self.cache.decoded_images.insert(
                (st.obj_num, 0),
                crate::render::CachedDecodedImage {
                    data: Arc::new(decoded),
                    width: w as usize,
                    height: h as usize,
                    bpc: None,
                    cs_name: None,
                },
            );
        }
    }

    /// Invoked-only parallel `/Image` XObject pre-decoder:
    /// Scans the page content stream in ~5 µs for `/Name Do` invocations; if `>= 2` heavy
    /// `/Image` XObjects (`data_len >= 4 KB`, `<= 12 MP`) are actually invoked on this page and
    /// not yet cached, decodes them in parallel across all CPU cores into `self.cache.decoded_images`!
    /// Never touches unused XObjects, Forms, or Fonts, and adds ~0 µs overhead on 0/1-image pages.
    /// Parallel cold font pre-parser: scans `stream` (~5 µs) for invoked `/FontName <size> Tf`
    /// operators and parses all uncached indirect fonts concurrently across all 10 CPU cores!
    fn preparse_invoked_fonts(&mut self, stream: &[u8], resources: &PdfObj) {
        if crate::pool::available_threads() < 2 || stream.is_empty() {
            return;
        }
        let Some(fdict_raw) = resources.dict_get(b"Font") else {
            return;
        };
        let fdict_arc;
        let fdict: &PdfObj = if matches!(fdict_raw, PdfObj::Ref(..)) {
            let Ok(a) = self.doc.resolve_arc(fdict_raw) else {
                return;
            };
            fdict_arc = a;
            &fdict_arc
        } else {
            fdict_raw
        };
        let Some(entries) = fdict.as_dict() else {
            return;
        };
        if entries.len() < 2 {
            return;
        }
        let scan = &stream[..stream.len().min(512 * 1024)];
        let n = scan.len();
        let mut invoked: std::collections::HashSet<&[u8]> = std::collections::HashSet::new();
        let mut i = 0usize;
        while i + 2 <= n {
            if scan[i] == b'T'
                && scan[i + 1] == b'f'
                && (i == 0 || matches!(scan[i - 1], b' ' | b'\t' | b'\r' | b'\n'))
                && (i + 2 >= n
                    || matches!(
                        scan[i + 2],
                        b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'[' | b'(' | b'<' | b'%'
                    ))
            {
                // Walk backwards over whitespace -> font size number -> whitespace -> `/Name`
                let mut p = i;
                while p > 0 && matches!(scan[p - 1], b' ' | b'\t' | b'\r' | b'\n') {
                    p -= 1;
                }
                let num_end = p;
                while p > 0
                    && (scan[p - 1].is_ascii_digit()
                        || matches!(scan[p - 1], b'.' | b'+' | b'-'))
                {
                    p -= 1;
                }
                if p < num_end {
                    while p > 0 && matches!(scan[p - 1], b' ' | b'\t' | b'\r' | b'\n') {
                        p -= 1;
                    }
                    let e = p;
                    while p > 0
                        && !matches!(
                            scan[p - 1],
                            b' ' | b'\t'
                                | b'\r'
                                | b'\n'
                                | b'/'
                                | b'['
                                | b']'
                                | b'('
                                | b')'
                                | b'<'
                                | b'>'
                                | b'%'
                        )
                    {
                        p -= 1;
                    }
                    if p > 0 && scan[p - 1] == b'/' && p < e {
                        invoked.insert(&scan[p..e]);
                    }
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        if invoked.len() < 2 {
            return;
        }
        let mut seen = std::collections::HashSet::new();
        let mut jobs: Vec<(u32, PdfObj)> = Vec::new();
        for &name in &invoked {
            let Some(val) = fdict.dict_get(name) else {
                continue;
            };
            if let Some((obj_num, _)) = val.as_ref() {
                if !self.cache.fonts.contains_key(&obj_num) && seen.insert(obj_num) {
                    jobs.push((obj_num, val.clone()));
                    if jobs.len() >= 64 {
                        break;
                    }
                }
            }
        }
        if jobs.len() < 2 {
            return;
        }
        let doc_ref = self.doc;
        let jobs_ref = &jobs;
        let mut parsed: Vec<Option<Arc<PdfFont>>> = vec![None; jobs.len()];
        crate::pool::parallel_chunks_mut(&mut parsed, 1, |idx, sl| {
            if let Ok(f) = PdfFont::from_obj(doc_ref, &jobs_ref[idx].1) {
                sl[0] = Some(Arc::new(f));
            }
        });
        for ((obj_num, _), opt) in jobs.into_iter().zip(parsed.into_iter()) {
            if let Some(f) = opt {
                self.cache.fonts.insert(obj_num, f);
            }
        }
    }

    /// Page start: decode the coming images on the pool while the invoked fonts are parsed.
    fn prepare_page_fonts_and_images(&mut self, stream: &[u8], resources: &PdfObj) {
        let jobs = self.plan_invoked_images(stream, resources);
        if jobs.is_empty() {
            self.preparse_invoked_fonts(stream, resources);
            return;
        }
        let results: Vec<std::sync::Mutex<Option<crate::render::CachedDecodedImage>>> =
            (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let jobs_ref = &jobs;
        let results_ref = &results;
        let doc_ref = self.doc;
        let decode = |idx: usize| {
            if let Some(img) = decode_planned_image(doc_ref, &jobs_ref[idx]) {
                *results_ref[idx].lock().unwrap() = Some(img);
            }
        };
        let pending = crate::pool::fork(jobs.len(), &decode);
        self.preparse_invoked_fonts(stream, resources);
        drop(pending);
        self.store_predecoded_images(&jobs, results);
    }

    /// Decodes ahead, on all cores, the images this content stream is about to draw.
    ///
    /// A light pass over the stream follows `q`, `Q`, `cm`, `Do` and `gs` (into small Form XObjects
    /// and soft-mask Forms too) to learn which images come and how large each will be on the page.
    /// That tells which decoding the drawing code will ask for, a JPEG reduced to a half or a
    /// quarter or the whole image, and under which cache key it will look for it. The images and
    /// their soft masks are then decoded together. The pass only has to be right for speed: a
    /// decoding nobody asks for is merely wasted, and one that is missing is done when the image
    /// is drawn.
    fn predecode_invoked_images(&mut self, stream: &[u8], resources: &PdfObj) {
        let jobs = self.plan_invoked_images(stream, resources);
        if jobs.is_empty() {
            return;
        }
        let results: Vec<std::sync::Mutex<Option<crate::render::CachedDecodedImage>>> =
            (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let jobs_ref = &jobs;
        let results_ref = &results;
        let doc_ref = self.doc;
        crate::pool::parallel_for(jobs.len(), |idx| {
            if let Some(img) = decode_planned_image(doc_ref, &jobs_ref[idx]) {
                *results_ref[idx].lock().unwrap() = Some(img);
            }
        });
        self.store_predecoded_images(&jobs, results);
    }

    fn plan_invoked_images(&mut self, stream: &[u8], resources: &PdfObj) -> Vec<ImageJob> {
        #[cfg(feature = "trace")]
        let _trace_pre = crate::trace::Phase::new("images: plan + predecode");
        if stream.len() > 256 * 1024
            || crate::pool::available_threads() < 2
            || self.cache.decoded_images.len() >= 112
        {
            return Vec::new();
        }
        // Nothing to do on the many pages that neither draw an XObject nor install a soft mask.
        if !stream.windows(2).any(|w| w == b"Do" || w == b"gs") {
            return Vec::new();
        }
        if !self.resources_may_draw_images(resources, 0) {
            return Vec::new();
        }
        let mut plan = ImagePlan::default();
        self.plan_stream_images(stream, resources, self.state.ctm, 0, &mut plan);
        // A pass that already had two images was predecoded before soft-mask planning existed,
        // and those DeviceCMYK samples were converted to sRGB in the worker. Keep that for the
        // same passes. A pass that only reaches two jobs because a soft mask was followed, or
        // that has a single image, caches the filter output unchanged so the drawing stays the
        // one the page produced when the image was decoded on demand.
        let legacy = plan.jobs.iter().filter(|j| !j.from_soft_mask).count() >= 2;
        for job in &mut plan.jobs {
            job.convert_cmyk = legacy && !job.from_soft_mask;
        }
        plan.jobs
    }

    fn store_predecoded_images(
        &mut self,
        jobs: &[ImageJob],
        results: Vec<std::sync::Mutex<Option<crate::render::CachedDecodedImage>>>,
    ) {
        for (job, slot) in jobs.iter().zip(results) {
            if let Some(img) = slot.into_inner().unwrap() {
                if self.cache.decoded_images.len() < 128 {
                    let len = img.data.len();
                    self.cache.charge_bytes(len + 64);
                    self.cache.decoded_images.insert((job.st.obj_num, job.key), img);
                }
            }
        }
    }
}

/// Decode one planned image. Free function so a `fork` can run it while fonts are parsed.
fn decode_planned_image(
    doc_ref: &crate::pdf::doc::Document,
    job: &ImageJob,
) -> Option<crate::render::CachedDecodedImage> {
    match job.kind {
                ImageJobKind::Full { cmyk_inv_mask, max_out } => {
                    let Ok(data) = doc_ref.decode_stream(&job.st, max_out) else {
                        return None;
                    };
                    let expected = job.w.saturating_mul(job.h).saturating_mul(4);
                    match cmyk_inv_mask {
                        // 8-bit DeviceCMYK goes to sRGB here, in the worker, but only when this
                        // pass would already have been predecoded before single images and soft
                        // masks were included. Otherwise the samples stay as the filters left
                        // them: box-filtering CMYK and box-filtering the converted RGB are not
                        // the same colour.
                        Some(inv_mask)
                            if job.convert_cmyk
                                && data.len() >= expected
                                && expected > 0
                                && job.w * job.h * 3 <= 16 * 1024 * 1024 =>
                        {
                            let mut rgb = vec![0u8; job.w * job.h * 3];
                            for (dst, src) in rgb.chunks_exact_mut(3).zip(data[..expected].chunks_exact(4)) {
                                let c = crate::color::cmyk_swop_to_srgb_u8(
                                    src[0] ^ inv_mask,
                                    src[1] ^ inv_mask,
                                    src[2] ^ inv_mask,
                                    src[3] ^ inv_mask,
                                );
                                dst.copy_from_slice(&c);
                            }
                            Some(crate::render::CachedDecodedImage {
                                data: Arc::new(rgb),
                                width: job.w,
                                height: job.h,
                                bpc: Some(8),
                                cs_name: Some(b"DeviceRGB"),
                            })
                        }
                        _ if data.len() <= 24 * 1024 * 1024 => Some(crate::render::CachedDecodedImage {
                            data: Arc::new(data),
                            width: job.w,
                            height: job.h,
                            bpc: None,
                            cs_name: None,
                        }),
                        _ => None,
                    }
                }
                ImageJobKind::Dct { shift, flate_wrapped, color_transform } => {
                    let raw = doc_ref.stream_decrypted_bytes(&job.st);
                    let payload = if flate_wrapped {
                        match crate::filter::flate::inflate_zlib(&raw, 64 * 1024 * 1024) {
                            Ok(v) => v,
                            Err(_) => return None,
                        }
                    } else {
                        raw
                    };
                    match crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                        &payload,
                        shift,
                        color_transform,
                        256 * 1024 * 1024,
                    ) {
                        Ok((dw, dh, _nf, data)) if data.len() <= 16 * 1024 * 1024 => {
                            Some(crate::render::CachedDecodedImage {
                                data: Arc::new(data),
                                width: dw,
                                height: dh,
                                bpc: None,
                                cs_name: None,
                            })
                        }
                        _ => None,
                    }
                }
                ImageJobKind::Jpx { hint, ncomp, bpc, name_colour_space } => {
                    let payload = doc_ref.stream_decrypted_bytes(&job.st);
                    match crate::filter::jpx::decode_jpx_image(&payload, hint, ncomp, bpc, 256 * 1024 * 1024) {
                        Ok(img) if img.data.len() <= 24 * 1024 * 1024 => {
                            // Without a /ColorSpace in the image dictionary, the components say.
                            let cs_name: Option<&'static [u8]> = if name_colour_space {
                                Some(match img.ncomp {
                                    1 => b"DeviceGray",
                                    4 => b"DeviceCMYK",
                                    _ => b"DeviceRGB",
                                })
                            } else {
                                None
                            };
                            Some(crate::render::CachedDecodedImage {
                                data: Arc::new(img.data),
                                width: img.width,
                                height: img.height,
                                bpc: Some(img.bpc),
                                cs_name,
                            })
                        }
                        _ => None,
                    }
                }
                ImageJobKind::MaskFull { bpc } => match doc_ref.decode_stream(&job.st, 64 * 1024 * 1024) {
                    Ok(data) if data.len() <= 8 * 1024 * 1024 => Some(crate::render::CachedDecodedImage {
                        data: Arc::new(data),
                        width: job.w,
                        height: job.h,
                        bpc: Some(bpc),
                        cs_name: None,
                    }),
                    _ => None,
                },
                ImageJobKind::MaskDct { shift } => {
                    let raw = doc_ref.stream_decrypted_bytes(&job.st);
                    match crate::filter::jpeg::decode_jpeg_scaled_with_ct(&raw, shift, None, 64 * 1024 * 1024) {
                        Ok((dw, dh, 1, data)) if data.len() >= dw * dh && data.len() <= 8 * 1024 * 1024 => {
                            Some(crate::render::CachedDecodedImage {
                                data: Arc::new(data),
                                width: dw,
                                height: dh,
                                bpc: Some(8),
                                cs_name: None,
                            })
                        }
                        _ => None,
                    }
                }
    }
}

impl<'a> Interpreter<'a> {
    /// Whether the XObjects of `resources` include an image, or a Form that may draw one. Decided
    /// from the resource dictionaries alone and remembered per dictionary: a document that stamps
    /// the same image-free Form on every page pays for this once.
    fn resources_may_draw_images(&mut self, resources: &PdfObj, depth: usize) -> bool {
        let mut xobj_found = false;
        if let Some(xobj_raw) = resources.dict_get(b"XObject") {
            let dict_num = xobj_raw.as_ref().map(|(n, _)| n);
            if let Some(n) = dict_num {
                if let Some(&known) = self.cache.xobjects_with_images.get(&n) {
                    return known || self.extgstate_may_draw_images(resources, depth);
                }
            }
            if let Ok(xobj_dict) = self.doc.resolve_arc(xobj_raw) {
                if let Some(entries) = xobj_dict.as_dict() {
                    for (_, val) in entries.iter().take(256) {
                        let Ok(obj) = self.doc.resolve_arc(val) else {
                            continue;
                        };
                        let Some(st) = obj.as_stream() else {
                            continue;
                        };
                        xobj_found = match dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) {
                            Some(b"Image") => true,
                            Some(b"Form") => match dict_get(&st.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok()) {
                                // Its own resources say (past a few levels, assume so). Without any it draws
                                // with the ones being examined here, which adds nothing.
                                Some(form_res) if depth < 3 => self.resources_may_draw_images(&form_res, depth + 1),
                                Some(_) => true,
                                None => false,
                            },
                            _ => false,
                        };
                        if xobj_found {
                            break;
                        }
                    }
                    if entries.len() > 256 {
                        xobj_found = true;
                    }
                }
            }
            if let Some(n) = dict_num {
                if self.cache.xobjects_with_images.len() < 4096 {
                    self.cache.xobjects_with_images.insert(n, xobj_found);
                }
            }
        }
        xobj_found || self.extgstate_may_draw_images(resources, depth)
    }

    /// Whether any `/ExtGState` soft-mask Form of `resources` may draw an image.
    fn extgstate_may_draw_images(&mut self, resources: &PdfObj, depth: usize) -> bool {
        if depth >= 3 {
            return resources.dict_get(b"ExtGState").is_some();
        }
        let Some(gs_raw) = resources.dict_get(b"ExtGState") else {
            return false;
        };
        let Ok(gs_dict) = self.doc.resolve_arc(gs_raw) else {
            return false;
        };
        let Some(entries) = gs_dict.as_dict() else {
            return false;
        };
        for (_, val) in entries.iter().take(64) {
            let Ok(gs) = self.doc.resolve_arc(val) else {
                continue;
            };
            let Some(sm_raw) = gs.dict_get(b"SMask") else {
                continue;
            };
            let Ok(sm) = self.doc.resolve_arc(sm_raw) else {
                continue;
            };
            let Some(g_raw) = sm.dict_get(b"G") else {
                continue;
            };
            let Ok(g_obj) = self.doc.resolve_arc(g_raw) else {
                continue;
            };
            let Some(st) = g_obj.as_stream() else {
                continue;
            };
            match dict_get(&st.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok()) {
                Some(form_res) => {
                    if self.resources_may_draw_images(&form_res, depth + 1) {
                        return true;
                    }
                }
                None => {
                    if self.resources_may_draw_images(resources, depth + 1) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Follows `q`, `Q`, `cm` and `Do` through `stream` and notes, for every image it would draw,
    /// the decodings to prepare (see `predecode_invoked_images`).
    fn plan_stream_images(
        &mut self,
        stream: &[u8],
        resources: &PdfObj,
        base: Matrix,
        depth: usize,
        plan: &mut ImagePlan,
    ) {
        let xobj_dict = resources
            .dict_get(b"XObject")
            .and_then(|r| self.doc.resolve_arc(r).ok());
        let entries = xobj_dict.as_ref().and_then(|d| d.as_dict()).unwrap_or(&[]);
        if entries.is_empty() && resources.dict_get(b"ExtGState").is_none() {
            return;
        }
        #[inline(always)]
        fn is_delim(b: u8) -> bool {
            matches!(
                b,
                b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0 | b'/' | b'[' | b']' | b'(' | b')' | b'<' | b'>' | b'{' | b'}' | b'%'
            )
        }
        let n = stream.len();
        let mut ctm = base;
        let mut stack: Vec<Matrix> = Vec::new();
        // The last six numbers seen (as spans: they are only read if a `cm` follows) and the last name.
        let mut nums = [(0usize, 0usize); 6];
        let mut n_nums = 0usize;
        let mut name: Option<(usize, usize)> = None;
        let mut i = 0usize;
        while i < n {
            let b = stream[i];
            match b {
                b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0 => i += 1,
                b'%' => {
                    while i < n && stream[i] != b'\n' && stream[i] != b'\r' {
                        i += 1;
                    }
                }
                b'(' => {
                    let mut open = 1usize;
                    i += 1;
                    while i < n && open > 0 {
                        match stream[i] {
                            b'\\' => i += 1,
                            b'(' => open += 1,
                            b')' => open -= 1,
                            _ => {}
                        }
                        i += 1;
                    }
                    n_nums = 0;
                    name = None;
                }
                b'<' => {
                    if i + 1 < n && stream[i + 1] == b'<' {
                        i += 2;
                    } else {
                        while i < n && stream[i] != b'>' {
                            i += 1;
                        }
                        i += 1;
                    }
                    n_nums = 0;
                    name = None;
                }
                b'>' | b'[' | b']' | b'{' | b'}' | b')' => {
                    i += 1;
                    n_nums = 0;
                    name = None;
                }
                b'/' => {
                    let s = i + 1;
                    i = s;
                    while i < n && !is_delim(stream[i]) {
                        i += 1;
                    }
                    name = Some((s, i));
                    n_nums = 0;
                }
                b'0'..=b'9' | b'+' | b'-' | b'.' => {
                    let s = i;
                    i += 1;
                    while i < n && !is_delim(stream[i]) {
                        i += 1;
                    }
                    if n_nums == 6 {
                        nums.rotate_left(1);
                        n_nums = 5;
                    }
                    nums[n_nums] = (s, i);
                    n_nums += 1;
                    name = None;
                }
                _ => {
                    let s = i;
                    while i < n && !is_delim(stream[i]) {
                        i += 1;
                    }
                    match &stream[s..i] {
                        b"q" => {
                            if stack.len() < 64 {
                                stack.push(ctm);
                            }
                        }
                        b"Q" => {
                            if let Some(m) = stack.pop() {
                                ctm = m;
                            }
                        }
                        b"cm" if n_nums == 6 => {
                            let mut m = [0.0f64; 6];
                            let mut ok = true;
                            for (v, &(a, e)) in m.iter_mut().zip(nums.iter()) {
                                match std::str::from_utf8(&stream[a..e]).ok().and_then(|t| t.parse::<f64>().ok()) {
                                    Some(x) if x.is_finite() => *v = x,
                                    _ => ok = false,
                                }
                            }
                            if !ok {
                                return;
                            }
                            ctm = ctm.concat(Matrix(m));
                        }
                        b"Do" => {
                            if let Some((a, e)) = name {
                                let key = &stream[a..e];
                                if let Some((_, val)) = entries.iter().find(|(k, _)| k.as_slice() == key) {
                                    self.plan_xobject(val, resources, ctm, depth, plan);
                                }
                            }
                        }
                        b"gs" => {
                            if let Some((a, e)) = name {
                                self.plan_gs_soft_mask(&stream[a..e], resources, ctm, depth, plan);
                            }
                        }
                        // Inline image data follows: telling it from operators is not worth it here.
                        b"BI" => return,
                        _ => {}
                    }
                    n_nums = 0;
                    name = None;
                    if plan.jobs.len() >= 48 || plan.forms_left == 0 {
                        return;
                    }
                }
            }
        }
    }

    /// If `/gs` installs a soft mask, plan the images drawn by its `/G` Form.
    fn plan_gs_soft_mask(
        &mut self,
        name: &[u8],
        resources: &PdfObj,
        ctm: Matrix,
        depth: usize,
        plan: &mut ImagePlan,
    ) {
        let Some(gs_raw) = resources.dict_get(b"ExtGState") else {
            return;
        };
        let Ok(gs_dict) = self.doc.resolve_arc(gs_raw) else {
            return;
        };
        let Some(entry) = gs_dict.dict_get(name) else {
            return;
        };
        let Ok(gs) = self.doc.resolve_arc(entry) else {
            return;
        };
        let Some(sm_raw) = gs.dict_get(b"SMask") else {
            return;
        };
        let Ok(sm) = self.doc.resolve_arc(sm_raw) else {
            return;
        };
        if sm.as_name() == Some(b"None") || sm.is_null() {
            return;
        }
        let Some(g_raw) = sm.dict_get(b"G") else {
            return;
        };
        plan.soft_mask_depth += 1;
        self.plan_xobject(g_raw, resources, ctm, depth, plan);
        plan.soft_mask_depth -= 1;
    }

    fn plan_xobject(&mut self, val: &PdfObj, resources: &PdfObj, ctm: Matrix, depth: usize, plan: &mut ImagePlan) {
        let Ok(obj) = self.doc.resolve_arc(val) else {
            return;
        };
        let Some(st) = obj.as_stream() else {
            return;
        };
        match dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) {
            Some(b"Image") => self.plan_image(st, resources, ctm, plan),
            Some(b"Form")
                if depth < 3
                    && st.obj_num != 0
                    && st.data_len <= 64 * 1024
                    && plan.forms_left > 0
                    && plan.forms_seen.insert(st.obj_num) =>
            {
                plan.forms_left -= 1;
                let form_ctm = ctm.concat(read_form_matrix(self.doc, st));
                let form_res = dict_get(&st.dict, b"Resources").and_then(|r| self.doc.resolve_arc(r).ok());
                // Nothing to learn from a Form whose resources hold no image: its content is not read.
                if let Some(fr) = form_res.as_ref() {
                    if !self.resources_may_draw_images(fr, depth + 1) {
                        return;
                    }
                }
                let Ok(body) = self.doc.decode_stream(st, 1024 * 1024) else {
                    return;
                };
                if body.len() > 256 * 1024 {
                    return;
                }
                match form_res {
                    Some(fr) => self.plan_stream_images(&body, &fr, form_ctm, depth + 1, plan),
                    None => self.plan_stream_images(&body, resources, form_ctm, depth + 1, plan),
                }
            }
            _ => {}
        }
    }

    /// The decodings `draw_image_xobject` will ask for when it draws `st` under `ctm`.
    fn plan_image(&mut self, st: &PdfStream, resources: &PdfObj, ctm: Matrix, plan: &mut ImagePlan) {
        if st.obj_num == 0 {
            return;
        }
        let w = dict_get(&st.dict, b"Width").and_then(|o| self.doc.resolve_i64(o)).unwrap_or(0);
        let h = dict_get(&st.dict, b"Height").and_then(|o| self.doc.resolve_i64(o)).unwrap_or(0);
        if w <= 0 || h <= 0 || w > 500_000 || h > 500_000 {
            return;
        }
        let pixels = (w as u64).saturating_mul(h as u64);
        if pixels > MAX_IMAGE_PIXELS {
            return;
        }
        let (w, h) = (w as usize, h as usize);
        // Where it lands: nothing to prepare for an image that falls off the page.
        let p0 = ctm.transform(0.0, 0.0);
        let p1 = ctm.transform(1.0, 0.0);
        let p2 = ctm.transform(1.0, 1.0);
        let p3 = ctm.transform(0.0, 1.0);
        let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
        let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
        let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
        let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
        if !(max_x > 0.0 && max_y > 0.0 && min_x < self.surface.width as f64 && min_y < self.surface.height as f64) {
            return;
        }
        let screen_w = (p1.0 - p0.0).hypot(p1.1 - p0.1);
        let screen_h = (p3.0 - p0.0).hypot(p3.1 - p0.1);

        let is_mask = dict_get(&st.dict, b"ImageMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let filter = dict_get(&st.dict, b"Filter").and_then(|o| self.doc.resolve(o).ok());
        let is_dct = |o: &PdfObj| matches!(o.as_name(), Some(b"DCTDecode" | b"DCT"));
        let (is_jpx, dct_mode): (bool, u8) = match &filter {
            Some(PdfObj::Name(nm)) => (nm == b"JPXDecode", if nm == b"DCTDecode" || nm == b"DCT" { 1 } else { 0 }),
            Some(PdfObj::Array(a)) if a.len() == 1 => {
                (a[0].as_name() == Some(b"JPXDecode"), if is_dct(&a[0]) { 1 } else { 0 })
            }
            Some(PdfObj::Array(a)) if a.len() == 2 => (
                false,
                if matches!(a[0].as_name(), Some(b"FlateDecode" | b"Fl")) && is_dct(&a[1]) { 2 } else { 0 },
            ),
            _ => (false, 0),
        };
        if is_jpx {
            // Decoded at the resolution its size on the page asks for, by the same rule as there.
            let pdf_cs =
                dict_get(&st.dict, b"ColorSpace").and_then(|cso| self.resolve_colorspace_cached(cso, resources).ok());
            let colour_keyed = dict_get(&st.dict, b"Mask").is_some() && dict_get(&st.dict, b"SMask").is_none();
            let hint = if colour_keyed || matches!(pdf_cs, Some(ColorSpace::Indexed { .. })) {
                None
            } else {
                Some(
                    ((screen_w.max(screen_h) * 0.80).ceil() as usize)
                        .clamp(128, self.surface.width.max(self.surface.height).max(1024)),
                )
            };
            let key: u8 = match hint {
                None => 0,
                Some(hv) => 0x80 | ((hv / 128).clamp(0, 127) as u8),
            };
            if plan.seen.contains(&(st.obj_num, key)) {
                plan.mark_direct(st.obj_num, key);
            } else if !self.cache.decoded_images.contains_key(&(st.obj_num, key)) {
                let bpc = dict_get(&st.dict, b"BitsPerComponent")
                    .and_then(|o| self.doc.resolve_i64(o))
                    .map(|v| v.clamp(1, 16) as usize);
                plan.push(
                    ImageJob {
                        st: st.clone(),
                        key,
                        kind: ImageJobKind::Jpx {
                            hint,
                            ncomp: pdf_cs.as_ref().map(|c| c.num_components()),
                            bpc,
                            name_colour_space: pdf_cs.is_none(),
                        },
                        w,
                        h,
                        from_soft_mask: false,
                        convert_cmyk: false,
                    },
                    pixels,
                );
            }
            return;
        }
        let pdf_cs = if is_mask {
            None
        } else {
            dict_get(&st.dict, b"ColorSpace").and_then(|cso| self.resolve_colorspace_cached(cso, resources).ok())
        };
        if matches!(pdf_cs, Some(ColorSpace::Indexed { hival: 0, .. })) {
            return;
        }
        let img_is_indexed = matches!(pdf_cs, Some(ColorSpace::Indexed { .. }));
        let sm_stream = dict_get(&st.dict, b"SMask")
            .and_then(|o| self.doc.resolve_arc(o).ok())
            .and_then(|o| o.as_stream().cloned());
        let has_color_key_mask = dict_get(&st.dict, b"Mask").is_some() && dict_get(&st.dict, b"SMask").is_none();
        let decode_parms = dict_get(&st.dict, b"DecodeParms").and_then(|o| self.doc.resolve(o).ok());

        // A large JPEG drawn at half its size or less is decoded reduced, by the same rule as there.
        let mut scale_shift = 0usize;
        if dct_mode != 0
            && !is_mask
            && !has_color_key_mask
            && !img_is_indexed
            && pixels >= 200_000
            && w >= 256
            && h >= 256
        {
            let parms_ok = match &decode_parms {
                None | Some(PdfObj::Null) => true,
                Some(PdfObj::Dict(_)) if dct_mode == 1 => true,
                Some(PdfObj::Array(a)) => a.iter().all(|item| {
                    self.doc.resolve(item).map_or(true, |d| {
                        d.dict_get(b"Predictor").and_then(|pr| self.doc.resolve_i64(pr)).unwrap_or(1) <= 1
                    })
                }),
                _ => false,
            };
            if parms_ok {
                let ratio_x = w as f64 / screen_w.max(1.0);
                let ratio_y = h as f64 / screen_h.max(1.0);
                scale_shift = if ratio_x >= 4.0 && ratio_y >= 4.0 {
                    2
                } else if ratio_x >= 2.0 && ratio_y >= 2.0 {
                    1
                } else {
                    0
                };
            }
        }
        let key = scale_shift as u8;
        let have_whole = self.cache.decoded_images.contains_key(&(st.obj_num, 0));
        if plan.seen.contains(&(st.obj_num, key)) {
            plan.mark_direct(st.obj_num, key);
        }
        if !have_whole && !self.cache.decoded_images.contains_key(&(st.obj_num, key)) && !plan.seen.contains(&(st.obj_num, key)) {
            let kind = if scale_shift > 0 {
                let color_transform = match &decode_parms {
                    Some(PdfObj::Dict(d)) => d.get(b"ColorTransform").and_then(|v| self.doc.resolve_i64(v)),
                    Some(PdfObj::Array(a)) => a.iter().rev().find_map(|item| {
                        self.doc
                            .resolve_arc(item)
                            .ok()
                            .and_then(|d| d.dict_get(b"ColorTransform").and_then(|v| self.doc.resolve_i64(v)))
                    }),
                    _ => None,
                };
                Some(ImageJobKind::Dct {
                    shift: scale_shift,
                    flate_wrapped: dct_mode == 2,
                    color_transform,
                })
            } else if (st.data_len >= 4096 || dct_mode != 0) && pixels <= 6_000_000 {
                // JPEG streams under 4 KB still cost a full decode. On `3949072` page 13 the
                // first visit hits the cache for every DCT image at or above that gate and
                // decodes the smaller ones serially while the page is drawn.
                let pdf_ncomp = pdf_cs.as_ref().map(|c| c.num_components());
                let bpc = dict_get(&st.dict, b"BitsPerComponent")
                    .and_then(|o| self.doc.resolve_i64(o))
                    .map_or(if is_mask { 1 } else { 8 }, |v| v.clamp(1, 16) as usize);
                let cmyk_inv_mask = if !is_mask
                    && bpc == 8
                    && matches!(pdf_cs, Some(ColorSpace::DeviceCMYK))
                    && dict_get(&st.dict, b"Mask").is_none()
                {
                    match dict_get(&st.dict, b"Decode").and_then(|o| self.doc.resolve(o).ok()) {
                        None => Some(0x00u8),
                        Some(PdfObj::Array(a)) if a.len() >= 8 => {
                            let vals: Vec<f64> = a.iter().take(8).filter_map(|v| self.doc.resolve_f64(v)).collect();
                            let pairs_are = |lo: f64, hi: f64| {
                                vals.len() == 8
                                    && vals.chunks_exact(2).all(|pr| (pr[0] - lo).abs() < 1e-4 && (pr[1] - hi).abs() < 1e-4)
                            };
                            if pairs_are(0.0, 1.0) {
                                Some(0x00u8)
                            } else if pairs_are(1.0, 0.0) {
                                Some(0xFFu8)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let row_bytes = (w.saturating_mul(pdf_ncomp.unwrap_or(4).clamp(1, 32)).saturating_mul(bpc) + 7) / 8;
                let max_out = h.saturating_mul(row_bytes + 4).saturating_add(65_536).min(32 * 1024 * 1024);
                // Larger than what the cache keeps: it would be decoded here for nothing.
                if h.saturating_mul(row_bytes) > 24 * 1024 * 1024 {
                    None
                } else {
                    Some(ImageJobKind::Full { cmyk_inv_mask, max_out })
                }
            } else {
                None
            };
            if let Some(kind) = kind {
                plan.push(
                    ImageJob {
                        st: st.clone(),
                        key,
                        kind,
                        w,
                        h,
                        from_soft_mask: false,
                        convert_cmyk: false,
                    },
                    pixels >> (2 * scale_shift),
                );
            }
        }

        // Its soft mask, which the drawing code decodes on its own.
        if let Some(sm_st) = sm_stream {
            if sm_st.obj_num == 0 {
                return;
            }
            let sw = dict_get(&sm_st.dict, b"Width").and_then(|o| self.doc.resolve_i64(o)).unwrap_or(0);
            let sh = dict_get(&sm_st.dict, b"Height").and_then(|o| self.doc.resolve_i64(o)).unwrap_or(0);
            let sbpc = dict_get(&sm_st.dict, b"BitsPerComponent")
                .and_then(|o| self.doc.resolve_i64(o))
                .unwrap_or(8)
                .clamp(1, 16) as usize;
            if sw <= 0 || sh <= 0 || sw > 500_000 || sh > 500_000 {
                return;
            }
            let (sw, sh) = (sw as usize, sh as usize);
            let s_pixels = (sw as u64) * (sh as u64);
            if s_pixels.saturating_mul(sbpc as u64) / 8 > 8 * 1024 * 1024 {
                return;
            }
            let pure_dct = match dict_get(&sm_st.dict, b"Filter")
                .or_else(|| dict_get(&sm_st.dict, b"F"))
                .and_then(|o| self.doc.resolve(o).ok())
            {
                Some(PdfObj::Name(nm)) => nm == b"DCTDecode" || nm == b"DCT",
                Some(PdfObj::Array(a)) => a.len() == 1 && is_dct(&a[0]),
                _ => false,
            };
            // Flate masks under 2 KB stay on the drawing path. A small JPEG mask is still a
            // serial decode on the first visit of the same page, and the mask decoder asks
            // for the same full-resolution samples this job stores.
            if sm_st.data_len < 2048 && !pure_dct {
                return;
            }
            let (s_key, s_kind) = if pure_dct && sbpc == 8 {
                let dst_max = screen_w.max(screen_h).ceil().max(1.0) as usize;
                let src_max = sw.max(sh);
                let shift = if src_max >= dst_max.saturating_mul(4) {
                    2
                } else if src_max >= dst_max.saturating_mul(2) {
                    1
                } else {
                    0
                };
                (shift as u8, ImageJobKind::MaskDct { shift })
            } else {
                (0u8, ImageJobKind::MaskFull { bpc: sbpc })
            };
            if !self.cache.decoded_images.contains_key(&(sm_st.obj_num, s_key)) && !plan.seen.contains(&(sm_st.obj_num, s_key)) {
                plan.push(
                    ImageJob {
                        st: sm_st,
                        key: s_key,
                        kind: s_kind,
                        w: sw,
                        h: sh,
                        from_soft_mask: false,
                        convert_cmyk: false,
                    },
                    s_pixels,
                );
            }
        }
    }

    /// Streaming exact box-filter downsampler for multi-gigabyte Flate images (`gigapixel`).
    /// Never materializes the uncompressed image in RAM (~20 MB peak) and computes the exact
    /// area-averaged pixel color (matches `referencia.ref_gigapixel` to ~0.00!).
    /// Returns `true` if handled, `false` if caller should fall back to `draw_giant_decoded_image`.
    fn draw_giant_flate_image(&mut self, st: &PdfStream, iw: usize, ih: usize, resources: &PdfObj) -> bool {
        let is_mask = dict_get(&st.dict, b"ImageMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let bpc = dict_get(&st.dict, b"BitsPerComponent")
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(if is_mask { 1 } else { 8 });
        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else {
            match dict_get(&st.dict, b"ColorSpace") {
                Some(cso) => ColorSpace::from_obj(self.doc, cso, Some(resources))
                    .unwrap_or(ColorSpace::DeviceRGB),
                None => ColorSpace::DeviceRGB,
            }
        };
        // `A2-ALTO-06`: never box-average raw /Indexed palette indices before color lookup —
        // fall through to `draw_giant_decoded_image`! Linear `/Decode` commutes with box-averaging
        // and is applied directly below (so giant images with identity or custom `/Decode` stay streaming!).
        if !is_mask && matches!(cs, ColorSpace::Indexed { .. }) {
            return false;
        }
        if bpc == 1 {
            // Only use streaming 1-bit Flate if plain Flate with no TIFF predictor
            let has_tiff = flate_decode_parms(self.doc, &st.dict)
                .and_then(|p| p.dict_get(b"Predictor").and_then(|o| self.doc.resolve_i64(o)))
                .unwrap_or(1)
                == 2;
            if self.doc.stream_flate_payload(st).is_some() && !has_tiff {
                self.draw_giant_flate_1bit(st, iw, ih, is_mask, resources);
                return true;
            }
            return false;
        }
        if bpc != 8 {
            return false;
        }
        let Some(raw) = self.doc.stream_flate_payload(st) else {
            return false;
        };
        let ncomp = cs.num_components();
        let is_rotated = self.state.ctm.0[1].abs() > 1e-6 || self.state.ctm.0[2].abs() > 1e-6;
        if ncomp != 1 && ncomp != 3 && ncomp != 4 {
            return false;
        }

        // Parse optional `/Decode` array (`[d0, d1, ...]`, linear per channel — commutes with box average!)
        let decode_arr: Option<Vec<f64>> = dict_get(&st.dict, b"Decode")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| {
                o.as_array().map(|a| {
                    a.iter()
                        .map(|v| self.doc.resolve_f64(v).unwrap_or(0.0))
                        .collect::<Vec<f64>>()
                })
            })
            .filter(|v| v.len() >= ncomp * 2);

        // Parse optional `/DecodeParms` matching the `/FlateDecode` entry (supports `[/ASCII85Decode /FlateDecode]`!)
        let decode_parms = flate_decode_parms(self.doc, &st.dict);
        let predictor = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"Predictor"))
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(1);
        let is_png_pred = (10..=15).contains(&predictor);
        let is_tiff_pred = predictor == 2;
        if predictor > 1 && !is_png_pred && !is_tiff_pred {
            return false;
        }
        let pred_colors = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"Colors"))
            .and_then(|o| self.doc.resolve_i64(o))
            .map(|v| v.max(1) as usize)
            .unwrap_or(ncomp);
        let pred_bpc = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"BitsPerComponent"))
            .and_then(|o| self.doc.resolve_i64(o))
            .map(|v| v.max(1) as usize)
            .unwrap_or(bpc as usize);
        let pred_bpp = ((pred_colors * pred_bpc) + 7) / 8;

        // Compute destination bounding box on device surface
        let corners = [
            self.state.ctm.transform(0.0, 0.0),
            self.state.ctm.transform(1.0, 0.0),
            self.state.ctm.transform(1.0, 1.0),
            self.state.ctm.transform(0.0, 1.0),
        ];
        let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

        let cb = self.clip_bbox();
        let dx0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
        let dx1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
        let dy0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
        let dy1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
        if dx0 >= dx1 || dy0 >= dy1 {
            return true;
        }

        // Non-axis-aligned OR 4-channel CMYK (`A2-ALTO-05`) giant Flate image: stream-downsample in source space to
        // a compact box-filtered image (<= 1536 px max side, ~5 MB RAM) and blit via general affine `blit_image`!
        if is_rotated || ncomp == 4 {
            self.draw_giant_flate_image_general(
                st,
                iw,
                ih,
                ncomp,
                is_png_pred,
                is_tiff_pred,
                pred_bpp,
                resources,
            );
            return true;
        }

        let dst_w = dx1 - dx0;
        let dst_h = dy1 - dy0;
        let span_x = (max_x - min_x).max(1e-9);
        let span_y = (max_y - min_y).max(1e-9);
        let flip_x = self.state.ctm.0[0] < 0.0;
        // PDF image row 0 is at top (v = 1.0), which maps to min_y when ctm.d < 0 (normal Y-down device)
        let flip_y = self.state.ctm.0[3] > 0.0;

        // Precompute exact fractional horizontal source interval `[sx_lo, sx_hi]` per destination column!
        struct ColSpan {
            i0: usize,
            i1: usize, // exclusive
            w_first: f64,
            w_last: f64,
            cov_x: f64,
        }
        let mut col_spans = Vec::with_capacity(dst_w);
        for px in dx0..dx1 {
            let ox0 = (px as f64).max(min_x);
            let ox1 = ((px + 1) as f64).min(max_x);
            let cov_x = (ox1 - ox0).max(0.0);
            if cov_x <= 0.0 {
                col_spans.push(ColSpan {
                    i0: 0,
                    i1: 0,
                    w_first: 0.0,
                    w_last: 0.0,
                    cov_x: 0.0,
                });
                continue;
            }
            let u0 = ((ox0 - min_x) / span_x).clamp(0.0, 1.0);
            let u1 = ((ox1 - min_x) / span_x).clamp(0.0, 1.0);
            let (s0, s1) = if flip_x {
                ((1.0 - u1) * iw as f64, (1.0 - u0) * iw as f64)
            } else {
                (u0 * iw as f64, u1 * iw as f64)
            };
            let i0 = (s0.floor() as usize).min(iw - 1);
            let i1 = (s1.ceil() as usize).clamp(i0 + 1, iw);
            let w_first = if i0 + 1 == i1 {
                s1 - s0
            } else {
                (i0 + 1) as f64 - s0
            };
            let w_last = if i0 + 1 == i1 {
                0.0
            } else {
                s1 - (i1 - 1) as f64
            };
            col_spans.push(ColSpan {
                i0,
                i1,
                w_first,
                w_last,
                cov_x,
            });
        }

        // Accumulators `[r, g, b, w]` in f64 for exact numerical stability
        let mut acc = vec![[0.0f64; 4]; dst_w * dst_h];
        let mut cov_xy = vec![0.0f64; dst_w * dst_h];
        let row_bytes = iw * ncomp;
        let in_row_bytes = if is_png_pred { row_bytes + 1 } else { row_bytes };
        let mut row_buf = Vec::with_capacity(in_row_bytes);
        let mut prev_decoded = if is_png_pred { vec![0u8; row_bytes] } else { Vec::new() };
        let mut cur_decoded = if is_png_pred || is_tiff_pred { vec![0u8; row_bytes] } else { Vec::new() };
        let mut cur_row = 0usize;
        let dy_per_src = span_y / ih as f64;
        let col_spans_ref = &col_spans;

        // Fast register-carried streaming unpredictor for PNG (10..=15) and TIFF (2) scanlines
        #[inline]
        fn unpredict_png_row(src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) {
            let filter = src[0];
            let payload = &src[1..];
            let n = dst.len();
            match filter {
                0 => {
                    dst.copy_from_slice(payload);
                }
                1 => {
                    // Sub
                    if bpp == 3 {
                        let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
                        let mut i = 0;
                        while i + 3 <= n {
                            r = r.wrapping_add(payload[i]);
                            g = g.wrapping_add(payload[i + 1]);
                            b = b.wrapping_add(payload[i + 2]);
                            dst[i] = r;
                            dst[i + 1] = g;
                            dst[i + 2] = b;
                            i += 3;
                        }
                        while i < n {
                            dst[i] = payload[i].wrapping_add(if i >= 3 { dst[i - 3] } else { 0 });
                            i += 1;
                        }
                    } else if bpp == 1 {
                        let mut a = 0u8;
                        for i in 0..n {
                            a = a.wrapping_add(payload[i]);
                            dst[i] = a;
                        }
                    } else {
                        for i in 0..bpp.min(n) {
                            dst[i] = payload[i];
                        }
                        for i in bpp..n {
                            dst[i] = payload[i].wrapping_add(dst[i - bpp]);
                        }
                    }
                }
                2 => {
                    // Up — auto-vectorizes cleanly to NEON `vaddq_u8` (16 bytes/cycle)!
                    for i in 0..n {
                        dst[i] = payload[i].wrapping_add(prev[i]);
                    }
                }
                3 => {
                    // Average
                    if bpp == 3 {
                        let (mut r, mut g, mut b) = (0u16, 0u16, 0u16);
                        let mut i = 0;
                        while i + 3 <= n {
                            r = (payload[i] as u16 + ((r + prev[i] as u16) >> 1)) & 0xFF;
                            g = (payload[i + 1] as u16 + ((g + prev[i + 1] as u16) >> 1)) & 0xFF;
                            b = (payload[i + 2] as u16 + ((b + prev[i + 2] as u16) >> 1)) & 0xFF;
                            dst[i] = r as u8;
                            dst[i + 1] = g as u8;
                            dst[i + 2] = b as u8;
                            i += 3;
                        }
                        while i < n {
                            let a = if i >= 3 { dst[i - 3] as u16 } else { 0 };
                            dst[i] = payload[i].wrapping_add(((a + prev[i] as u16) >> 1) as u8);
                            i += 1;
                        }
                    } else {
                        for i in 0..n {
                            let a = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                            let b = prev[i] as u16;
                            dst[i] = payload[i].wrapping_add(((a + b) >> 1) as u8);
                        }
                    }
                }
                4 => {
                    // Paeth
                    #[inline(always)]
                    fn paeth(a: i32, b: i32, c: i32) -> u8 {
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        if pa <= pb && pa <= pc {
                            a as u8
                        } else if pb <= pc {
                            b as u8
                        } else {
                            c as u8
                        }
                    }
                    if bpp == 3 {
                        let (mut ar, mut ag, mut ab) = (0i32, 0i32, 0i32);
                        let (mut cr, mut cg, mut cb) = (0i32, 0i32, 0i32);
                        let mut i = 0;
                        while i + 3 <= n {
                            let br = prev[i] as i32;
                            let bg = prev[i + 1] as i32;
                            let bb = prev[i + 2] as i32;
                            let nr = payload[i].wrapping_add(paeth(ar, br, cr));
                            let ng = payload[i + 1].wrapping_add(paeth(ag, bg, cg));
                            let nb = payload[i + 2].wrapping_add(paeth(ab, bb, cb));
                            dst[i] = nr;
                            dst[i + 1] = ng;
                            dst[i + 2] = nb;
                            ar = nr as i32; ag = ng as i32; ab = nb as i32;
                            cr = br; cg = bg; cb = bb;
                            i += 3;
                        }
                        while i < n {
                            let a = if i >= 3 { dst[i - 3] as i32 } else { 0 };
                            let b = prev[i] as i32;
                            let c = if i >= 3 { prev[i - 3] as i32 } else { 0 };
                            dst[i] = payload[i].wrapping_add(paeth(a, b, c));
                            i += 1;
                        }
                    } else {
                        for i in 0..n {
                            let a = if i >= bpp { dst[i - bpp] as i32 } else { 0 };
                            let b = prev[i] as i32;
                            let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                            dst[i] = payload[i].wrapping_add(paeth(a, b, c));
                        }
                    }
                }
                _ => {
                    dst.copy_from_slice(payload);
                }
            }
        }

        #[inline]
        fn unpredict_tiff_row(src: &[u8], dst: &mut [u8], bpp: usize) {
            let n = dst.len();
            if bpp == 3 {
                let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
                let mut i = 0;
                while i + 3 <= n {
                    r = r.wrapping_add(src[i]);
                    g = g.wrapping_add(src[i + 1]);
                    b = b.wrapping_add(src[i + 2]);
                    dst[i] = r;
                    dst[i + 1] = g;
                    dst[i + 2] = b;
                    i += 3;
                }
                while i < n {
                    dst[i] = src[i].wrapping_add(if i >= 3 { dst[i - 3] } else { 0 });
                    i += 1;
                }
            } else {
                for i in 0..bpp.min(n) {
                    dst[i] = src[i];
                }
                for i in bpp..n {
                    dst[i] = src[i].wrapping_add(dst[i - bpp]);
                }
            }
        }

        let reduce_row = |src_row: &[u8], row_rgb: &mut [[f64; 4]]| {
            if ncomp == 3 {
                for (c, cs_span) in col_spans_ref.iter().enumerate() {
                    if cs_span.i0 >= cs_span.i1 {
                        row_rgb[c] = [0.0; 4];
                        continue;
                    }
                    let p0 = cs_span.i0 * 3;
                    let wf = cs_span.w_first;
                    let mut sr = src_row[p0] as f64 * wf;
                    let mut sg = src_row[p0 + 1] as f64 * wf;
                    let mut sb = src_row[p0 + 2] as f64 * wf;
                    let mut sw = wf;
                    if cs_span.i1 > cs_span.i0 + 1 {
                        let mid_end = cs_span.i1 - 1;
                        let mut mr = 0u64;
                        let mut mg = 0u64;
                        let mut mb = 0u64;
                        let mut ptr = (cs_span.i0 + 1) * 3;
                        let end_ptr = mid_end * 3;
                        while ptr < end_ptr {
                            mr += src_row[ptr] as u64;
                            mg += src_row[ptr + 1] as u64;
                            mb += src_row[ptr + 2] as u64;
                            ptr += 3;
                        }
                        let nmid = (mid_end - (cs_span.i0 + 1)) as f64;
                        sr += mr as f64;
                        sg += mg as f64;
                        sb += mb as f64;
                        sw += nmid;
                        let wl = cs_span.w_last;
                        let pl = mid_end * 3;
                        sr += src_row[pl] as f64 * wl;
                        sg += src_row[pl + 1] as f64 * wl;
                        sb += src_row[pl + 2] as f64 * wl;
                        sw += wl;
                    }
                    row_rgb[c] = [sr, sg, sb, sw];
                }
            } else {
                for (c, cs_span) in col_spans_ref.iter().enumerate() {
                    if cs_span.i0 >= cs_span.i1 {
                        row_rgb[c] = [0.0; 4];
                        continue;
                    }
                    let wf = cs_span.w_first;
                    let mut sg = src_row[cs_span.i0] as f64 * wf;
                    let mut sw = wf;
                    if cs_span.i1 > cs_span.i0 + 1 {
                        let mid_end = cs_span.i1 - 1;
                        let mut mg = 0u64;
                        for &b in &src_row[cs_span.i0 + 1..mid_end] {
                            mg += b as u64;
                        }
                        sg += mg as f64;
                        sw += (mid_end - (cs_span.i0 + 1)) as f64;
                        let wl = cs_span.w_last;
                        sg += src_row[mid_end] as f64 * wl;
                        sw += wl;
                    }
                    row_rgb[c] = [sg, sg, sg, sw];
                }
            }
        };

        let mut single_row_rgb = vec![[0.0f64; 4]; dst_w];
        // Reusable small staging buffer for batch-parallel reduction of PNG-predicted rows (64 rows ~ 9 MB in L3!)
        let batch_cap = 64usize;
        let mut png_batch: Vec<u8> = if is_png_pred {
            Vec::with_capacity(batch_cap * row_bytes)
        } else {
            Vec::new()
        };
        let max_stream_bytes = (ih as u64)
            .saturating_mul(in_row_bytes as u64)
            .min(16u64 * 1024 * 1024 * 1024);
        let _ = crate::filter::flate::inflate_zlib_streaming(&raw, max_stream_bytes, |chunk| {
            let mut off = 0usize;

            // Complete any partial row carried over from the previous chunk
            if !row_buf.is_empty() && cur_row < ih {
                let need = in_row_bytes - row_buf.len();
                let take = need.min(chunk.len());
                row_buf.extend_from_slice(&chunk[..take]);
                off += take;
                if row_buf.len() == in_row_bytes {
                    let src_row: &[u8] = if is_png_pred {
                        unpredict_png_row(&row_buf, &prev_decoded, &mut cur_decoded, pred_bpp);
                        std::mem::swap(&mut prev_decoded, &mut cur_decoded);
                        &prev_decoded
                    } else if is_tiff_pred {
                        unpredict_tiff_row(&row_buf, &mut cur_decoded, pred_bpp);
                        &cur_decoded
                    } else {
                        &row_buf
                    };
                    let ry = if flip_y { ih - 1 - cur_row } else { cur_row };
                    let y_top = min_y + ry as f64 * dy_per_src;
                    let y_bot = y_top + dy_per_src;
                    let py_start = (y_top.floor().max(0.0) as usize).max(dy0).min(dy1);
                    let py_end = (y_bot.ceil().max(0.0) as usize).max(py_start).min(dy1);
                    if py_start < py_end {
                        reduce_row(src_row, &mut single_row_rgb);
                        for py in py_start..py_end {
                            let wy = ((py + 1) as f64).min(y_bot) - (py as f64).max(y_top);
                            if wy <= 0.0 { continue; }
                            let arow = (py - dy0) * dst_w;
                            for c in 0..dst_w {
                                let rr = single_row_rgb[c];
                                if rr[3] > 0.0 {
                                    let a = &mut acc[arow + c];
                                    a[0] += rr[0] * wy;
                                    a[1] += rr[1] * wy;
                                    a[2] += rr[2] * wy;
                                    a[3] += rr[3] * wy;
                                    cov_xy[arow + c] += wy * col_spans_ref[c].cov_x;
                                }
                            }
                        }
                    }
                    row_buf.clear();
                    cur_row += 1;
                }
            }

            // Process all complete rows in `chunk[off..]`
            let avail_rows = ((chunk.len() - off) / in_row_bytes).min(ih - cur_row);
            if is_png_pred {
                // Unpredict in cache-friendly batches of up to 64 rows, then reduce each batch in parallel across all cores!
                let mut rem = avail_rows;
                while rem > 0 {
                    let take_rows = rem.min(batch_cap);
                    let base_row = cur_row;
                    png_batch.clear();
                    png_batch.resize(take_rows * row_bytes, 0);
                    for r in 0..take_rows {
                        let raw_r = &chunk[off + r * in_row_bytes..off + (r + 1) * in_row_bytes];
                        let dst_r = &mut png_batch[r * row_bytes..(r + 1) * row_bytes];
                        unpredict_png_row(raw_r, &prev_decoded, dst_r, pred_bpp);
                        prev_decoded.copy_from_slice(dst_r);
                    }
                    if take_rows >= 8 {
                        let batch_slice = png_batch.as_slice();
                        let n_threads = crate::pool::num_threads().min(take_rows);
                        let per_t = (take_rows + n_threads - 1) / n_threads;
                        let n_tasks = (take_rows + per_t - 1) / per_t;
                        let partials: Vec<std::sync::Mutex<Vec<(usize, Vec<[f64; 4]>, f64)>>> =
                            (0..n_tasks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
                        crate::pool::parallel_for(n_tasks, |tid| {
                            let r0 = tid * per_t;
                            let r1 = (r0 + per_t).min(take_rows);
                            let mut tmp_rgb = vec![[0.0f64; 4]; dst_w];
                            let mut local_py: Vec<(usize, Vec<[f64; 4]>, f64)> = Vec::with_capacity(8);
                            for r in r0..r1 {
                                let srow_idx = base_row + r;
                                let ry = if flip_y { ih - 1 - srow_idx } else { srow_idx };
                                let y_top = min_y + ry as f64 * dy_per_src;
                                let y_bot = y_top + dy_per_src;
                                let py_start = (y_top.floor().max(0.0) as usize).max(dy0).min(dy1);
                                let py_end = (y_bot.ceil().max(0.0) as usize).max(py_start).min(dy1);
                                if py_start >= py_end { continue; }
                                let src_row = &batch_slice[r * row_bytes..(r + 1) * row_bytes];
                                reduce_row(src_row, &mut tmp_rgb);
                                for py in py_start..py_end {
                                    let wy = ((py + 1) as f64).min(y_bot) - (py as f64).max(y_top);
                                    if wy <= 0.0 { continue; }
                                    let entry = if let Some(idx_e) = local_py.iter().rposition(|e| e.0 == py) {
                                        &mut local_py[idx_e]
                                    } else {
                                        let idx_e = local_py.len();
                                        local_py.push((py, vec![[0.0f64; 4]; dst_w], 0.0));
                                        &mut local_py[idx_e]
                                    };
                                    entry.2 += wy;
                                    for c in 0..dst_w {
                                        let rr = tmp_rgb[c];
                                        if rr[3] > 0.0 {
                                            let a = &mut entry.1[c];
                                            a[0] += rr[0] * wy;
                                            a[1] += rr[1] * wy;
                                            a[2] += rr[2] * wy;
                                            a[3] += rr[3] * wy;
                                        }
                                    }
                                }
                            }
                            *partials[tid].lock().unwrap() = local_py;
                        });
                        for m in partials {
                            for (py, row_acc, wy_sum) in m.into_inner().unwrap() {
                                let arow = (py - dy0) * dst_w;
                                for c in 0..dst_w {
                                    let rr = row_acc[c];
                                    if rr[3] > 0.0 {
                                        let a = &mut acc[arow + c];
                                        a[0] += rr[0];
                                        a[1] += rr[1];
                                        a[2] += rr[2];
                                        a[3] += rr[3];
                                        cov_xy[arow + c] += wy_sum * col_spans_ref[c].cov_x;
                                    }
                                }
                            }
                        }
                    } else {
                        for r in 0..take_rows {
                            let srow_idx = base_row + r;
                            let ry = if flip_y { ih - 1 - srow_idx } else { srow_idx };
                            let y_top = min_y + ry as f64 * dy_per_src;
                            let y_bot = y_top + dy_per_src;
                            let py_start = (y_top.floor().max(0.0) as usize).max(dy0).min(dy1);
                            let py_end = (y_bot.ceil().max(0.0) as usize).max(py_start).min(dy1);
                            if py_start < py_end {
                                let src_row = &png_batch[r * row_bytes..(r + 1) * row_bytes];
                                reduce_row(src_row, &mut single_row_rgb);
                                for py in py_start..py_end {
                                    let wy = ((py + 1) as f64).min(y_bot) - (py as f64).max(y_top);
                                    if wy <= 0.0 { continue; }
                                    let arow = (py - dy0) * dst_w;
                                    for c in 0..dst_w {
                                        let rr = single_row_rgb[c];
                                        if rr[3] > 0.0 {
                                            let a = &mut acc[arow + c];
                                            a[0] += rr[0] * wy;
                                            a[1] += rr[1] * wy;
                                            a[2] += rr[2] * wy;
                                            a[3] += rr[3] * wy;
                                            cov_xy[arow + c] += wy * col_spans_ref[c].cov_x;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    off += take_rows * in_row_bytes;
                    cur_row += take_rows;
                    rem -= take_rows;
                }
            } else if avail_rows >= 8 {
                let rows_slice = &chunk[off..off + avail_rows * row_bytes];
                let base_row = cur_row;
                let n_threads = crate::pool::num_threads().min(avail_rows);
                let per_t = (avail_rows + n_threads - 1) / n_threads;
                let n_tasks = (avail_rows + per_t - 1) / per_t;
                // Each task reduces its contiguous range of source rows into a tiny local sparse-py buffer!
                let partials: Vec<std::sync::Mutex<Vec<(usize, Vec<[f64; 4]>, f64)>>> =
                    (0..n_tasks).map(|_| std::sync::Mutex::new(Vec::new())).collect();

                crate::pool::parallel_for(n_tasks, |tid| {
                    let r0 = tid * per_t;
                    let r1 = (r0 + per_t).min(avail_rows);
                    let mut tmp_rgb = vec![[0.0f64; 4]; dst_w];
                    let mut tiff_tmp = if is_tiff_pred { vec![0u8; row_bytes] } else { Vec::new() };
                    let mut local_py: Vec<(usize, Vec<[f64; 4]>, f64)> = Vec::with_capacity(16);

                    for r in r0..r1 {
                        let srow_idx = base_row + r;
                        let ry = if flip_y { ih - 1 - srow_idx } else { srow_idx };
                        let y_top = min_y + ry as f64 * dy_per_src;
                        let y_bot = y_top + dy_per_src;
                        let py_start = (y_top.floor().max(0.0) as usize).max(dy0).min(dy1);
                        let py_end = (y_bot.ceil().max(0.0) as usize).max(py_start).min(dy1);
                        if py_start >= py_end {
                            continue;
                        }
                        let raw_row = &rows_slice[r * row_bytes..(r + 1) * row_bytes];
                        let src_row = if is_tiff_pred {
                            unpredict_tiff_row(raw_row, &mut tiff_tmp, pred_bpp);
                            &tiff_tmp
                        } else {
                            raw_row
                        };
                        reduce_row(src_row, &mut tmp_rgb);
                        for py in py_start..py_end {
                            let wy = ((py + 1) as f64).min(y_bot) - (py as f64).max(y_top);
                            if wy <= 0.0 { continue; }
                            let entry = if let Some(idx_e) = local_py.iter().rposition(|e| e.0 == py) {
                                &mut local_py[idx_e]
                            } else {
                                let idx_e = local_py.len();
                                local_py.push((py, vec![[0.0f64; 4]; dst_w], 0.0));
                                &mut local_py[idx_e]
                            };
                            entry.2 += wy;
                            for c in 0..dst_w {
                                let rr = tmp_rgb[c];
                                if rr[3] > 0.0 {
                                    let a = &mut entry.1[c];
                                    a[0] += rr[0] * wy;
                                    a[1] += rr[1] * wy;
                                    a[2] += rr[2] * wy;
                                    a[3] += rr[3] * wy;
                                }
                            }
                        }
                    }
                    *partials[tid].lock().unwrap() = local_py;
                });

                for m in partials {
                    for (py, row_acc, wy_sum) in m.into_inner().unwrap() {
                        let arow = (py - dy0) * dst_w;
                        for c in 0..dst_w {
                            let rr = row_acc[c];
                            if rr[3] > 0.0 {
                                let a = &mut acc[arow + c];
                                a[0] += rr[0];
                                a[1] += rr[1];
                                a[2] += rr[2];
                                a[3] += rr[3];
                                cov_xy[arow + c] += wy_sum * col_spans_ref[c].cov_x;
                            }
                        }
                    }
                }
                off += avail_rows * row_bytes;
                cur_row += avail_rows;
            } else {
                for _ in 0..avail_rows {
                    let raw_row = &chunk[off..off + row_bytes];
                    let src_row = if is_tiff_pred {
                        unpredict_tiff_row(raw_row, &mut cur_decoded, pred_bpp);
                        &cur_decoded
                    } else {
                        raw_row
                    };
                    let ry = if flip_y { ih - 1 - cur_row } else { cur_row };
                    let y_top = min_y + ry as f64 * dy_per_src;
                    let y_bot = y_top + dy_per_src;
                    let py_start = (y_top.floor().max(0.0) as usize).max(dy0).min(dy1);
                    let py_end = (y_bot.ceil().max(0.0) as usize).max(py_start).min(dy1);
                    if py_start < py_end {
                        reduce_row(src_row, &mut single_row_rgb);
                        for py in py_start..py_end {
                            let wy = ((py + 1) as f64).min(y_bot) - (py as f64).max(y_top);
                            if wy <= 0.0 { continue; }
                            let arow = (py - dy0) * dst_w;
                            for c in 0..dst_w {
                                let rr = single_row_rgb[c];
                                if rr[3] > 0.0 {
                                    let a = &mut acc[arow + c];
                                    a[0] += rr[0] * wy;
                                    a[1] += rr[1] * wy;
                                    a[2] += rr[2] * wy;
                                    a[3] += rr[3] * wy;
                                    cov_xy[arow + c] += wy * col_spans_ref[c].cov_x;
                                }
                            }
                        }
                    }
                    off += row_bytes;
                    cur_row += 1;
                }
            }

            if off < chunk.len() && cur_row < ih {
                row_buf.extend_from_slice(&chunk[off..]);
            }
            Ok(())
        });

        // Composite accumulated exact box-filtered image onto `self.surface`
        self.flush_pending_clip_fill();
        let Ok(clip_ref) = self.resolve_clip_window([dx0, dy0, dx0 + dst_w, dy0 + dst_h]) else {
            return true;
        };
        let w_surf = self.surface.width;
        let opacity = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let smask_ref = self.state.soft_mask.clone();
        for dr in 0..dst_h {
            let py = dy0 + dr;
            let srow = py * w_surf;
            let arow = dr * dst_w;
            for dc in 0..dst_w {
                let a = acc[arow + dc];
                if a[3] <= 0.0 {
                    continue;
                }
                let px = dx0 + dc;
                let mut cov = cov_xy[arow + dc].clamp(0.0, 1.0) as f32;
                if let Some(cl) = &clip_ref {
                    cov *= cl.alpha_at(px, py);
                }
                if cov <= 0.0 {
                    continue;
                }
                let inv = 1.0 / (a[3] * 255.0);
                let rgb = if let Some(ref dec) = decode_arr {
                    if ncomp == 1 {
                        let g = dec[0] + (a[0] * inv) * (dec[1] - dec[0]);
                        cs.to_rgb(&[g])
                    } else {
                        let c0 = dec[0] + (a[0] * inv) * (dec[1] - dec[0]);
                        let c1 = dec[2] + (a[1] * inv) * (dec[3] - dec[2]);
                        let c2 = dec[4] + (a[2] * inv) * (dec[5] - dec[4]);
                        cs.to_rgb(&[c0, c1, c2])
                    }
                } else if matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray) {
                    [
                        (a[0] * inv).clamp(0.0, 1.0) as f32,
                        (a[1] * inv).clamp(0.0, 1.0) as f32,
                        (a[2] * inv).clamp(0.0, 1.0) as f32,
                    ]
                } else if ncomp == 1 {
                    cs.to_rgb(&[a[0] * inv])
                } else {
                    cs.to_rgb(&[a[0] * inv, a[1] * inv, a[2] * inv])
                };
                self.surface
                    .composite_pixel(srow + px, rgb, cov, opacity, mode, smask_ref.as_deref());
            }
        }
        true
    }

    /// General bounded fallback for giant (`> 64 MP`) non-Flate / 1-2-4-16 bpc / Indexed / custom-Decode
    /// images (`A2-ALTO-04`, `A2-ALTO-05`, `A2-ALTO-06`): decodes when raw raster fits within 128 MB
    /// (e.g. 67 MP 1-bit CCITT/JBIG2/LZW = 8.4 MB!), converts each pixel through `/ColorSpace` + `/Decode`
    /// BEFORE box-averaging into a crisp `<= 1536 px` RGB8 (or 8-bit mask) image, then blits via `blit_image`!
    fn draw_giant_decoded_image(&mut self, st: &PdfStream, iw: usize, ih: usize, resources: &PdfObj) {
        let is_mask = dict_get(&st.dict, b"ImageMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let bpc = dict_get(&st.dict, b"BitsPerComponent")
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(if is_mask { 1 } else { 8 })
            .clamp(1, 16) as usize;
        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else if let Some(cso) = dict_get(&st.dict, b"ColorSpace") {
            ColorSpace::from_obj(self.doc, cso, Some(resources)).unwrap_or(ColorSpace::DeviceRGB)
        } else {
            ColorSpace::DeviceRGB
        };
        let ncomp = if is_mask { 1 } else { cs.num_components().max(1) };
        let row_bytes = (iw.saturating_mul(ncomp).saturating_mul(bpc) + 7) / 8;
        let total_bytes = ih.saturating_mul(row_bytes);
        if total_bytes == 0 || total_bytes > 128 * 1024 * 1024 {
            return;
        }
        let Ok(decoded) = self.doc.decode_stream(st, total_bytes.saturating_add(65_536)) else {
            return;
        };
        if decoded.is_empty() {
            return;
        }

        let max_target = self.surface.width.max(self.surface.height).clamp(512, 1536);
        let scale_f = (max_target as f64 / iw.max(ih) as f64).min(1.0);
        let tw = ((iw as f64 * scale_f).round() as usize).clamp(1, iw);
        let th = ((ih as f64 * scale_f).round() as usize).clamp(1, ih);

        let default_dec = || -> Vec<(f64, f64)> {
            match &cs {
                ColorSpace::Indexed { .. } => vec![(0.0, ((1u32 << bpc) - 1) as f64)],
                _ => cs.default_decode(),
            }
        };
        let decode: Vec<(f64, f64)> = match dict_get(&st.dict, b"Decode") {
            Some(dobj) => {
                let res = self.doc.resolve(dobj).unwrap_or(PdfObj::Null);
                if let Some(arr) = res.as_array() {
                    let mut pairs = Vec::new();
                    let mut i = 0;
                    while i + 1 < arr.len() {
                        pairs.push((
                            self.doc.resolve_f64(&arr[i]).unwrap_or(0.0),
                            self.doc.resolve_f64(&arr[i + 1]).unwrap_or(1.0),
                        ));
                        i += 2;
                    }
                    if pairs.is_empty() { default_dec() } else { pairs }
                } else {
                    default_dec()
                }
            }
            None => default_dec(),
        };
        let max_sample = ((1u32 << bpc) - 1).max(1) as f64;

        let mut x_bounds = Vec::with_capacity(tw + 1);
        for tx in 0..=tw {
            x_bounds.push((tx as u64 * iw as u64 / tw as u64) as usize);
        }
        let mut y_bounds = Vec::with_capacity(th + 1);
        for ty in 0..=th {
            y_bounds.push((ty as u64 * ih as u64 / th as u64) as usize);
        }

        if is_mask {
            let (d0, d1) = decode.first().copied().unwrap_or((0.0, 1.0));
            let mut alpha = vec![0u8; tw * th];
            for ty in 0..th {
                let y0 = y_bounds[ty];
                let y1 = y_bounds[ty + 1].max(y0 + 1).min(ih);
                let sy_step = ((y1 - y0) / 8).max(1);
                for tx in 0..tw {
                    let x0 = x_bounds[tx];
                    let x1 = x_bounds[tx + 1].max(x0 + 1).min(iw);
                    let sx_step = ((x1 - x0) / 8).max(1);
                    let mut painted = 0u32;
                    let mut total = 0u32;
                    let mut sy = y0;
                    while sy < y1 {
                        let roff = sy * row_bytes;
                        let mut sx = x0;
                        while sx < x1 {
                            let s = read_pixel_component(&decoded, roff, sx, bpc);
                            if d0 + (s as f64 / max_sample) * (d1 - d0) < 0.5 {
                                painted += 1;
                            }
                            total += 1;
                            sx += sx_step;
                        }
                        sy += sy_step;
                    }
                    if total > 0 {
                        alpha[ty * tw + tx] = ((painted as f64 / total as f64) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
            self.blit_coverage_mask_8bit(&alpha, tw, th, resources);
            return;
        }

        // Precompute 1-channel LUT when ncomp == 1 && bpc <= 8 (fast exact /Indexed & Gray!)
        let lut_1ch: Option<[[f32; 3]; 256]> = if ncomp == 1 && bpc <= 8 {
            let mut tbl = [[0.0f32; 3]; 256];
            let (d0, d1) = decode.first().copied().unwrap_or((0.0, 1.0));
            let n_entries = (1usize << bpc).min(256);
            for s in 0..n_entries {
                let v = d0 + (s as f64 / max_sample) * (d1 - d0);
                tbl[s] = cs.to_rgb(&[v]);
            }
            Some(tbl)
        } else {
            None
        };

        let mut out_rgb = vec![0u8; tw * th * 3];
        let mut comp_vals = [0.0f64; 8];
        for ty in 0..th {
            let y0 = y_bounds[ty];
            let y1 = y_bounds[ty + 1].max(y0 + 1).min(ih);
            let sy_step = ((y1 - y0) / 8).max(1);
            for tx in 0..tw {
                let x0 = x_bounds[tx];
                let x1 = x_bounds[tx + 1].max(x0 + 1).min(iw);
                let sx_step = ((x1 - x0) / 8).max(1);
                let (mut sr, mut sg, mut sb, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
                let mut sy = y0;
                while sy < y1 {
                    let roff = sy * row_bytes;
                    let mut sx = x0;
                    while sx < x1 {
                        let rgb = if let Some(ref lut) = lut_1ch {
                            let s = read_pixel_component(&decoded, roff, sx, bpc);
                            lut[(s as usize).min(255)]
                        } else {
                            for c in 0..ncomp.min(8) {
                                let s = read_pixel_component(&decoded, roff, sx * ncomp + c, bpc);
                                let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                                comp_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                            }
                            cs.to_rgb(&comp_vals[..ncomp.min(8)])
                        };
                        sr += rgb[0];
                        sg += rgb[1];
                        sb += rgb[2];
                        cnt += 1;
                        sx += sx_step;
                    }
                    sy += sy_step;
                }
                if cnt > 0 {
                    let inv = 255.0 / cnt as f32;
                    let o = (ty * tw + tx) * 3;
                    out_rgb[o] = (sr * inv + 0.5).clamp(0.0, 255.0) as u8;
                    out_rgb[o + 1] = (sg * inv + 0.5).clamp(0.0, 255.0) as u8;
                    out_rgb[o + 2] = (sb * inv + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
        let synth_dict = vec![
            (b"ColorSpace".to_vec(), PdfObj::Name(b"DeviceRGB".to_vec())),
            (b"BitsPerComponent".to_vec(), PdfObj::Int(8)),
        ];
        self.blit_image(&synth_dict, &out_rgb, tw, th, resources);
    }

    /// Streaming box-filter downsampler for rotated/sheared giant Flate images (> 64 MP).
    /// Reduces `(iw, ih)` -> `(tw, th)` (max side `<= 1536`, peak RAM ~7 MB) in a single
    /// streaming Inflate pass, then delegates to general affine `blit_image`!
    #[allow(clippy::too_many_arguments)]
    fn draw_giant_flate_image_general(
        &mut self,
        st: &PdfStream,
        iw: usize,
        ih: usize,
        ncomp: usize,
        is_png_pred: bool,
        is_tiff_pred: bool,
        pred_bpp: usize,
        resources: &PdfObj,
    ) {
        let max_target = self.surface.width.max(self.surface.height).clamp(512, 1536);
        let scale_f = (max_target as f64 / iw.max(ih) as f64).min(1.0);
        let tw = ((iw as f64 * scale_f).round() as usize).clamp(1, iw);
        let th = ((ih as f64 * scale_f).round() as usize).clamp(1, ih);

        // Precompute exact source column interval `[x0, x1)` for each target column `tx`
        let mut x_bounds = Vec::with_capacity(tw + 1);
        for tx in 0..=tw {
            x_bounds.push((tx as u64 * iw as u64 / tw as u64) as usize);
        }

        let row_bytes = iw * ncomp;
        let in_row_bytes = if is_png_pred { row_bytes + 1 } else { row_bytes };
        let mut row_buf = Vec::with_capacity(in_row_bytes);
        let mut prev_decoded = if is_png_pred { vec![0u8; row_bytes] } else { Vec::new() };
        let mut cur_decoded = if is_png_pred || is_tiff_pred { vec![0u8; row_bytes] } else { Vec::new() };

        let mut out = vec![0u8; tw * th * ncomp];
        let mut row_acc = vec![[0u64; 4]; tw];
        let mut cur_ty = 0usize;
        let mut cur_ty_rows = 0u64;
        let mut next_ty_row = ((cur_ty + 1) as u64 * ih as u64 / th as u64) as usize;
        let mut cur_row = 0usize;

        #[inline]
        fn unpredict_png(src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) {
            let filter = src[0];
            let payload = &src[1..];
            let n = dst.len();
            match filter {
                0 => dst.copy_from_slice(payload),
                1 => {
                    for i in 0..bpp.min(n) {
                        dst[i] = payload[i];
                    }
                    for i in bpp..n {
                        dst[i] = payload[i].wrapping_add(dst[i - bpp]);
                    }
                }
                2 => {
                    for i in 0..n {
                        dst[i] = payload[i].wrapping_add(prev[i]);
                    }
                }
                3 => {
                    for i in 0..n {
                        let a = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                        let b = prev[i] as u16;
                        dst[i] = payload[i].wrapping_add(((a + b) >> 1) as u8);
                    }
                }
                4 => {
                    for i in 0..n {
                        let a = if i >= bpp { dst[i - bpp] as i32 } else { 0 };
                        let b = prev[i] as i32;
                        let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        let pr = if pa <= pb && pa <= pc {
                            a as u8
                        } else if pb <= pc {
                            b as u8
                        } else {
                            c as u8
                        };
                        dst[i] = payload[i].wrapping_add(pr);
                    }
                }
                _ => dst.copy_from_slice(payload),
            }
        }

        #[inline]
        fn unpredict_tiff(src: &[u8], dst: &mut [u8], bpp: usize) {
            let n = dst.len();
            for i in 0..bpp.min(n) {
                dst[i] = src[i];
            }
            for i in bpp..n {
                dst[i] = src[i].wrapping_add(dst[i - bpp]);
            }
        }

        let flush_ty = |ty: usize,
                        rows_in_bin: u64,
                        row_acc: &mut [[u64; 4]],
                        out: &mut [u8]| {
            if ty >= th || rows_in_bin == 0 {
                return;
            }
            let base = ty * tw * ncomp;
            for tx in 0..tw {
                let cols_in_bin = (x_bounds[tx + 1] - x_bounds[tx]).max(1) as u64;
                let denom = rows_in_bin * cols_in_bin;
                let half = denom >> 1;
                let a = &mut row_acc[tx];
                for c in 0..ncomp {
                    out[base + tx * ncomp + c] = ((a[c] + half) / denom).min(255) as u8;
                    a[c] = 0;
                }
            }
        };

        let process_row = |src_row: &[u8],
                               cur_row: &mut usize,
                               cur_ty: &mut usize,
                               cur_ty_rows: &mut u64,
                               next_ty_row: &mut usize,
                               row_acc: &mut [[u64; 4]],
                               out: &mut [u8]| {
            while *cur_ty < th && *cur_row >= *next_ty_row {
                flush_ty(*cur_ty, *cur_ty_rows, row_acc, out);
                *cur_ty += 1;
                *cur_ty_rows = 0;
                *next_ty_row = ((*cur_ty + 1) as u64 * ih as u64 / th as u64) as usize;
            }
            if *cur_ty < th {
                if ncomp == 3 {
                    for tx in 0..tw {
                        let x0 = x_bounds[tx];
                        let x1 = x_bounds[tx + 1];
                        let mut sr = 0u64;
                        let mut sg = 0u64;
                        let mut sb = 0u64;
                        let mut p = x0 * 3;
                        let end = x1 * 3;
                        while p < end {
                            sr += src_row[p] as u64;
                            sg += src_row[p + 1] as u64;
                            sb += src_row[p + 2] as u64;
                            p += 3;
                        }
                        row_acc[tx][0] += sr;
                        row_acc[tx][1] += sg;
                        row_acc[tx][2] += sb;
                    }
                } else if ncomp == 1 {
                    for tx in 0..tw {
                        let x0 = x_bounds[tx];
                        let x1 = x_bounds[tx + 1];
                        let mut s0 = 0u64;
                        for &b in &src_row[x0..x1] {
                            s0 += b as u64;
                        }
                        row_acc[tx][0] += s0;
                    }
                } else {
                    for tx in 0..tw {
                        let x0 = x_bounds[tx];
                        let x1 = x_bounds[tx + 1];
                        let mut p = x0 * ncomp;
                        let end = x1 * ncomp;
                        while p < end {
                            for c in 0..ncomp {
                                row_acc[tx][c] += src_row[p + c] as u64;
                            }
                            p += ncomp;
                        }
                    }
                }
                *cur_ty_rows += 1;
            }
            *cur_row += 1;
        };

        let Some(raw) = self.doc.stream_flate_payload(st) else {
            return;
        };
        let max_stream_bytes = (ih as u64)
            .saturating_mul(in_row_bytes as u64)
            .min(16u64 * 1024 * 1024 * 1024);
        let _ = crate::filter::flate::inflate_zlib_streaming(&raw, max_stream_bytes, |chunk| {
            let mut off = 0usize;
            if !row_buf.is_empty() && cur_row < ih {
                let need = in_row_bytes - row_buf.len();
                let take = need.min(chunk.len());
                row_buf.extend_from_slice(&chunk[..take]);
                off += take;
                if row_buf.len() == in_row_bytes {
                    let src_row: &[u8] = if is_png_pred {
                        unpredict_png(&row_buf, &prev_decoded, &mut cur_decoded, pred_bpp);
                        std::mem::swap(&mut prev_decoded, &mut cur_decoded);
                        &prev_decoded
                    } else if is_tiff_pred {
                        unpredict_tiff(&row_buf, &mut cur_decoded, pred_bpp);
                        &cur_decoded
                    } else {
                        &row_buf
                    };
                    process_row(
                        src_row,
                        &mut cur_row,
                        &mut cur_ty,
                        &mut cur_ty_rows,
                        &mut next_ty_row,
                        &mut row_acc,
                        &mut out,
                    );
                    row_buf.clear();
                }
            }
            while off + in_row_bytes <= chunk.len() && cur_row < ih {
                let raw_r = &chunk[off..off + in_row_bytes];
                let src_row: &[u8] = if is_png_pred {
                    unpredict_png(raw_r, &prev_decoded, &mut cur_decoded, pred_bpp);
                    std::mem::swap(&mut prev_decoded, &mut cur_decoded);
                    &prev_decoded
                } else if is_tiff_pred {
                    unpredict_tiff(raw_r, &mut cur_decoded, pred_bpp);
                    &cur_decoded
                } else {
                    raw_r
                };
                process_row(
                    src_row,
                    &mut cur_row,
                    &mut cur_ty,
                    &mut cur_ty_rows,
                    &mut next_ty_row,
                    &mut row_acc,
                    &mut out,
                );
                off += in_row_bytes;
            }
            if off < chunk.len() && cur_row < ih {
                row_buf.extend_from_slice(&chunk[off..]);
            }
            Ok(())
        });

        flush_ty(cur_ty, cur_ty_rows, &mut row_acc, &mut out);
        self.blit_image(&st.dict, &out, tw, th, resources);
    }

    /// Streaming hardware-`POPCNT` box-filter downsampler for giant (> 64 MP) 1-bit Flate images
    /// (`/DeviceGray` bi-level scans and `/ImageMask true` stencils, axis-aligned or rotated).
    /// Peak RAM <= 2.5 MB; reduces 80 MP to <= 1536 px in a few milliseconds!
    fn draw_giant_flate_1bit(
        &mut self,
        st: &PdfStream,
        iw: usize,
        ih: usize,
        is_mask: bool,
        resources: &PdfObj,
    ) {
        let Some(raw) = self.doc.stream_flate_payload(st) else {
            return;
        };

        let decode_parms = flate_decode_parms(self.doc, &st.dict);
        let predictor = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"Predictor"))
            .and_then(|o| self.doc.resolve_i64(o))
            .unwrap_or(1);
        let is_png_pred = (10..=15).contains(&predictor);
        if predictor > 1 && !is_png_pred {
            return;
        }

        let (d0, d1) = dict_get(&st.dict, b"Decode")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .filter(|a| a.len() >= 2)
            .map(|a| {
                (
                    self.doc.resolve_f64(&a[0]).unwrap_or(0.0),
                    self.doc.resolve_f64(&a[1]).unwrap_or(1.0),
                )
            })
            .unwrap_or((0.0, 1.0));

        let max_target = self.surface.width.max(self.surface.height).clamp(512, 1536);
        let scale_f = (max_target as f64 / iw.max(ih) as f64).min(1.0);
        let tw = ((iw as f64 * scale_f).round() as usize).clamp(1, iw);
        let th = ((ih as f64 * scale_f).round() as usize).clamp(1, ih);

        let mut x_bounds = Vec::with_capacity(tw + 1);
        for tx in 0..=tw {
            x_bounds.push((tx as u64 * iw as u64 / tw as u64) as usize);
        }

        let row_bytes = (iw + 7) / 8;
        let in_row_bytes = if is_png_pred { row_bytes + 1 } else { row_bytes };
        let mut row_buf = Vec::with_capacity(in_row_bytes);
        let mut prev_decoded = if is_png_pred { vec![0u8; row_bytes] } else { Vec::new() };
        let mut cur_decoded = if is_png_pred { vec![0u8; row_bytes] } else { Vec::new() };

        let mut out = vec![0u8; tw * th];
        let mut ones_acc = vec![0u64; tw];
        let mut cur_ty = 0usize;
        let mut cur_ty_rows = 0u64;
        let mut next_ty_row = ((cur_ty + 1) as u64 * ih as u64 / th as u64) as usize;
        let mut cur_row = 0usize;

        #[inline]
        fn count_ones_bitrange(row: &[u8], b0: usize, b1: usize) -> u64 {
            if b0 >= b1 {
                return 0;
            }
            let byte0 = b0 >> 3;
            let bit0 = b0 & 7;
            let byte1 = (b1 - 1) >> 3;
            let bit1 = (b1 - 1) & 7;
            if byte0 == byte1 {
                // MSB-first mask for bits `[bit0..=bit1]`
                let hi_mask = 0xFFu8 >> bit0;
                let lo_mask = 0xFFu8 << (7 - bit1);
                return (row[byte0] & hi_mask & lo_mask).count_ones() as u64;
            }
            let mut sum = 0u64;
            let mut cur = byte0;
            if bit0 != 0 {
                sum += (row[cur] & (0xFFu8 >> bit0)).count_ones() as u64;
                cur += 1;
            }
            let end_full = if bit1 == 7 { byte1 + 1 } else { byte1 };
            while cur + 8 <= end_full {
                let w = u64::from_ne_bytes([
                    row[cur],
                    row[cur + 1],
                    row[cur + 2],
                    row[cur + 3],
                    row[cur + 4],
                    row[cur + 5],
                    row[cur + 6],
                    row[cur + 7],
                ]);
                sum += w.count_ones() as u64;
                cur += 8;
            }
            while cur < end_full {
                sum += row[cur].count_ones() as u64;
                cur += 1;
            }
            if bit1 != 7 {
                sum += (row[byte1] & (0xFFu8 << (7 - bit1))).count_ones() as u64;
            }
            sum
        }

        #[inline]
        fn unpredict_png_1(src: &[u8], prev: &[u8], dst: &mut [u8]) {
            let filter = src[0];
            let payload = &src[1..];
            let n = dst.len();
            match filter {
                0 => dst.copy_from_slice(payload),
                1 => {
                    let mut a = 0u8;
                    for i in 0..n {
                        a = a.wrapping_add(payload[i]);
                        dst[i] = a;
                    }
                }
                2 => {
                    for i in 0..n {
                        dst[i] = payload[i].wrapping_add(prev[i]);
                    }
                }
                3 => {
                    let mut a = 0u16;
                    for i in 0..n {
                        a = (payload[i] as u16 + ((a + prev[i] as u16) >> 1)) & 0xFF;
                        dst[i] = a as u8;
                    }
                }
                4 => {
                    let mut a = 0i32;
                    let mut c = 0i32;
                    for i in 0..n {
                        let b = prev[i] as i32;
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        let pr = if pa <= pb && pa <= pc {
                            a as u8
                        } else if pb <= pc {
                            b as u8
                        } else {
                            c as u8
                        };
                        let v = payload[i].wrapping_add(pr);
                        dst[i] = v;
                        a = v as i32;
                        c = b;
                    }
                }
                _ => dst.copy_from_slice(payload),
            }
        }

        let flush_ty = |ty: usize, rows_in_bin: u64, ones_acc: &mut [u64], out: &mut [u8]| {
            if ty >= th || rows_in_bin == 0 {
                return;
            }
            let base = ty * tw;
            for tx in 0..tw {
                let cols_in_bin = (x_bounds[tx + 1] - x_bounds[tx]).max(1) as u64;
                let denom = (rows_in_bin * cols_in_bin) as f64;
                let p_one = ones_acc[tx] as f64 / denom;
                let decoded = d0 + p_one * (d1 - d0);
                let val = if is_mask {
                    // ISO 32000-1 §8.9.6.2: decoded 0 paints, decoded 1 is transparent
                    (1.0 - decoded).clamp(0.0, 1.0)
                } else {
                    decoded.clamp(0.0, 1.0)
                };
                out[base + tx] = (val * 255.0 + 0.5) as u8;
                ones_acc[tx] = 0;
            }
        };

        let process_row = |src_row: &[u8],
                           cur_row: &mut usize,
                           cur_ty: &mut usize,
                           cur_ty_rows: &mut u64,
                           next_ty_row: &mut usize,
                           ones_acc: &mut [u64],
                           out: &mut [u8]| {
            while *cur_ty < th && *cur_row >= *next_ty_row {
                flush_ty(*cur_ty, *cur_ty_rows, ones_acc, out);
                *cur_ty += 1;
                *cur_ty_rows = 0;
                *next_ty_row = ((*cur_ty + 1) as u64 * ih as u64 / th as u64) as usize;
            }
            if *cur_ty < th {
                for tx in 0..tw {
                    ones_acc[tx] += count_ones_bitrange(src_row, x_bounds[tx], x_bounds[tx + 1]);
                }
                *cur_ty_rows += 1;
            }
            *cur_row += 1;
        };

        let max_stream_bytes = (ih as u64)
            .saturating_mul(in_row_bytes as u64)
            .min(16u64 * 1024 * 1024 * 1024);
        let _ = crate::filter::flate::inflate_zlib_streaming(&raw, max_stream_bytes, |chunk| {
            let mut off = 0usize;
            if !row_buf.is_empty() && cur_row < ih {
                let need = in_row_bytes - row_buf.len();
                let take = need.min(chunk.len());
                row_buf.extend_from_slice(&chunk[..take]);
                off += take;
                if row_buf.len() == in_row_bytes {
                    let src_row: &[u8] = if is_png_pred {
                        unpredict_png_1(&row_buf, &prev_decoded, &mut cur_decoded);
                        std::mem::swap(&mut prev_decoded, &mut cur_decoded);
                        &prev_decoded
                    } else {
                        &row_buf
                    };
                    process_row(
                        src_row,
                        &mut cur_row,
                        &mut cur_ty,
                        &mut cur_ty_rows,
                        &mut next_ty_row,
                        &mut ones_acc,
                        &mut out,
                    );
                    row_buf.clear();
                }
            }
            while off + in_row_bytes <= chunk.len() && cur_row < ih {
                let raw_r = &chunk[off..off + in_row_bytes];
                let src_row: &[u8] = if is_png_pred {
                    unpredict_png_1(raw_r, &prev_decoded, &mut cur_decoded);
                    std::mem::swap(&mut prev_decoded, &mut cur_decoded);
                    &prev_decoded
                } else {
                    raw_r
                };
                process_row(
                    src_row,
                    &mut cur_row,
                    &mut cur_ty,
                    &mut cur_ty_rows,
                    &mut next_ty_row,
                    &mut ones_acc,
                    &mut out,
                );
                off += in_row_bytes;
            }
            if off < chunk.len() && cur_row < ih {
                row_buf.extend_from_slice(&chunk[off..]);
            }
            Ok(())
        });

        flush_ty(cur_ty, cur_ty_rows, &mut ones_acc, &mut out);

        if is_mask {
            self.blit_coverage_mask_8bit(&out, tw, th, resources);
        } else {
            let synth_dict = vec![
                (b"BitsPerComponent".to_vec(), PdfObj::Int(8)),
                (b"ColorSpace".to_vec(), PdfObj::Name(b"DeviceGray".to_vec())),
                (
                    b"Decode".to_vec(),
                    PdfObj::Array(vec![PdfObj::Real(0.0), PdfObj::Real(1.0)]),
                ),
            ];
            self.blit_image(&synth_dict, &out, tw, th, resources);
        }
    }

    /// Blit a continuous 8-bit coverage mask (`0..255` = transparent..opaque) under `self.state.ctm`
    /// using the current fill color (or pattern), supporting arbitrary affine transforms and box downscaling.
    fn blit_coverage_mask_8bit(&mut self, alpha: &[u8], tw: usize, th: usize, resources: &PdfObj) {
        let Some(inv) = self.state.ctm.invert() else {
            return;
        };
        let corners = [
            self.state.ctm.transform(0.0, 0.0),
            self.state.ctm.transform(1.0, 0.0),
            self.state.ctm.transform(1.0, 1.0),
            self.state.ctm.transform(0.0, 1.0),
        ];
        let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

        let cb = self.clip_bbox();
        let x0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
        let x1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
        let y0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
        let y1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        self.flush_pending_clip_fill();
        let Ok(clip_ref) = self.resolve_clip_window([x0, y0, x1, y1]) else {
            return;
        };
        let w_surf = self.surface.width;
        let fill_rgb = self.state.fill_rgb();
        let fill_alpha = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let smask_ref = self.state.soft_mask.clone();
        let mask_pat_name = self.state.fill_pattern.clone();
        let dst_w = x1 - x0;
        let dst_h = y1 - y0;
        let mut pat_cov = if mask_pat_name.is_some() {
            vec![0.0f32; dst_w * dst_h]
        } else {
            Vec::new()
        };

        // 2×2 supersampled bilinear lookup per device pixel for smooth anti-aliased edges under any CTM
        let sample_alpha = |u: f64, v: f64| -> f32 {
            let fx = (u * tw as f64 - 0.5).clamp(0.0, (tw - 1) as f64);
            let fy = ((1.0 - v) * th as f64 - 0.5).clamp(0.0, (th - 1) as f64);
            let ix0 = fx.floor() as usize;
            let iy0 = fy.floor() as usize;
            let ix1 = (ix0 + 1).min(tw - 1);
            let iy1 = (iy0 + 1).min(th - 1);
            let tx = (fx - ix0 as f64) as f32;
            let ty = (fy - iy0 as f64) as f32;
            let a00 = alpha[iy0 * tw + ix0] as f32;
            let a10 = alpha[iy0 * tw + ix1] as f32;
            let a01 = alpha[iy1 * tw + ix0] as f32;
            let a11 = alpha[iy1 * tw + ix1] as f32;
            let top = a00 + (a10 - a00) * tx;
            let bot = a01 + (a11 - a01) * tx;
            (top + (bot - top) * ty) * (1.0 / 255.0)
        };

        const OFFSETS: [(f64, f64); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
        for py in y0..y1 {
            let srow = py * w_surf;
            for px in x0..x1 {
                let clip_a = match &clip_ref {
                    Some(cl) => cl.alpha_at(px, py),
                    None => 1.0,
                };
                if clip_a <= 0.0 {
                    continue;
                }
                let mut sum_a = 0.0f32;
                for &(ox, oy) in &OFFSETS {
                    let (u, v) = inv.transform(px as f64 + ox, py as f64 + oy);
                    if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
                        sum_a += sample_alpha(u, v);
                    }
                }
                let cov = (sum_a * 0.25).clamp(0.0, 1.0);
                if cov <= 1e-6 {
                    continue;
                }
                if mask_pat_name.is_some() {
                    pat_cov[(py - y0) * dst_w + (px - x0)] = cov;
                } else {
                    self.surface.composite_pixel(
                        srow + px,
                        fill_rgb,
                        clip_a * cov,
                        fill_alpha,
                        mode,
                        smask_ref.as_deref(),
                    );
                }
            }
        }
        if let Some(pat_name) = mask_pat_name {
            let cmask = crate::render::raster::CoverageMask {
                x0,
                y0,
                x1,
                y1,
                cov: pat_cov,
            };
            let _ = crate::render::pattern::paint_pattern(
                self, &pat_name, resources, &cmask, fill_alpha, false,
            );
        }
    }

    fn draw_inline_image(&mut self, dict: &[(Vec<u8>, PdfObj)], raw: &[u8], resources: &PdfObj) {
        self.surface.ensure_bg();
        let w = dict_get(dict, b"W")
            .or_else(|| dict_get(dict, b"Width"))
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        let h = dict_get(dict, b"H")
            .or_else(|| dict_get(dict, b"Height"))
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        if w <= 0 || h <= 0 || (w as u64).saturating_mul(h as u64) > MAX_IMAGE_PIXELS {
            return;
        }
        let filter_obj = dict_get(dict, b"F").or_else(|| dict_get(dict, b"Filter"));
        let parms_obj = dict_get(dict, b"DP").or_else(|| dict_get(dict, b"DecodeParms"));
        let Ok(decoded) =
            crate::filter::decode_filters(raw, filter_obj, parms_obj, 64 * 1024 * 1024)
        else {
            return;
        };
        self.blit_image(dict, &decoded, w as usize, h as usize, resources);
    }

    #[cfg(feature = "trace")]
    fn blit_image(&mut self, dict: &[(Vec<u8>, PdfObj)], data: &[u8], iw: usize, ih: usize, resources: &PdfObj) {
        let t0 = std::time::Instant::now();
        self.blit_image_impl(dict, data, iw, ih, resources);
        crate::trace::add_blit_ms(t0.elapsed().as_secs_f64() * 1000.0);
    }

    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    fn blit_image(&mut self, dict: &[(Vec<u8>, PdfObj)], data: &[u8], iw: usize, ih: usize, resources: &PdfObj) {
        self.blit_image_impl(dict, data, iw, ih, resources)
    }

    fn blit_image_impl(
        &mut self,
        dict: &[(Vec<u8>, PdfObj)],
        data: &[u8],
        iw: usize,
        ih: usize,
        resources: &PdfObj,
    ) {
        let is_mask = dict_get(dict, b"ImageMask")
            .or_else(|| dict_get(dict, b"IM"))
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let bpc = dict_get(dict, b"BitsPerComponent")
            .or_else(|| dict_get(dict, b"BPC"))
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or(if is_mask { 1 } else { 8 })
            .clamp(1, 16) as usize;

        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else if let Some(cs_obj) = dict_get(dict, b"ColorSpace").or_else(|| dict_get(dict, b"CS")) {
            self.resolve_colorspace_cached(cs_obj, resources)
                .unwrap_or(ColorSpace::DeviceRGB)
        } else {
            ColorSpace::DeviceRGB
        };
        let ncomp = if is_mask { 1 } else { cs.num_components().max(1) };

        let default_dec = || -> Vec<(f64, f64)> {
            match &cs {
                // ISO 32000-1 §8.9.5.2 Table 90: default Decode for Indexed images is [0, 2^bpc - 1]
                ColorSpace::Indexed { .. } => vec![(0.0, ((1u32 << bpc) - 1) as f64)],
                _ => cs.default_decode(),
            }
        };

        let decode: Vec<(f64, f64)> = match dict_get(dict, b"Decode").or_else(|| dict_get(dict, b"D"))
        {
            Some(dobj) => {
                let res = self.doc.resolve(dobj).unwrap_or(PdfObj::Null);
                if let Some(arr) = res.as_array() {
                    let mut pairs = Vec::new();
                    let mut i = 0;
                    while i + 1 < arr.len() {
                        pairs.push((
                            self.doc.resolve_f64(&arr[i]).unwrap_or(0.0),
                            self.doc.resolve_f64(&arr[i + 1]).unwrap_or(1.0),
                        ));
                        i += 2;
                    }
                    if pairs.is_empty() {
                        default_dec()
                    } else {
                        pairs
                    }
                } else {
                    default_dec()
                }
            }
            None => default_dec(),
        };

        // Compute inverse CTM & clipped destination bbox BEFORE decoding /SMask or /Mask
        // so clipped-out images return immediately AND /SMask JPEGs can use scaled IDCT!
        let Some(inv) = self.state.ctm.invert() else {
            return;
        };

        // Bounding box of the unit square [0,1]×[0,1] in device space
        let corners = [
            self.state.ctm.transform(0.0, 0.0),
            self.state.ctm.transform(1.0, 0.0),
            self.state.ctm.transform(1.0, 1.0),
            self.state.ctm.transform(0.0, 1.0),
        ];
        let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

        let cb = self.clip_bbox();
        let mut x0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
        let mut x1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
        let mut y0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
        let mut y1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        // Resolve deferred `lazy_clips` over `[x0, y0, x1, y1]` before decoding `/SMask` or `/Mask`
        // (50 ns Jordan culling when outside, and tightens `[x0, y0, x1, y1]` to exact visible mask rows).
        let Ok(clip_ref) = self.resolve_clip_window([x0, y0, x1, y1]) else {
            return;
        };
        if let Some(ref cl) = clip_ref {
            x0 = x0.max(cl.bbox[0]).min(cl.bbox[2]);
            x1 = x1.min(cl.bbox[2]);
            y0 = y0.max(cl.bbox[1]).min(cl.bbox[3]);
            y1 = y1.min(cl.bbox[3]);
            if x0 >= x1 || y0 >= y1 {
                return;
            }
        }
        let dst_w = x1 - x0;
        let dst_h = y1 - y0;

        // Optional /SMask image (soft mask on image, stored compactly as u8 0..=255) + optional /Matte
        let mut img_matte: Option<[f32; 3]> = None;
        let mut img_smask: Option<(usize, usize, Arc<Vec<u8>>)> = dict_get(dict, b"SMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_stream().cloned())
            .and_then(|sm_st| {
                let sw_i = dict_get(&sm_st.dict, b"Width")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())?;
                let sh_i = dict_get(&sm_st.dict, b"Height")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())?;
                if sw_i <= 0 || sh_i <= 0 {
                    return None;
                }
                let mut sw = sw_i as usize;
                let mut sh = sh_i as usize;
                let sbpc = dict_get(&sm_st.dict, b"BitsPerComponent")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())
                    .unwrap_or(8)
                    .clamp(1, 16) as usize;
                let srow_bytes_orig = (sw.saturating_mul(sbpc).saturating_add(7)) / 8;
                let sbytes = (srow_bytes_orig as u64).checked_mul(sh as u64)?;
                if sbytes > 64 * 1024 * 1024 {
                    return None;
                }
                let (sd0, sd1) = dict_get(&sm_st.dict, b"Decode")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_array().map(|a| a.to_vec()))
                    .filter(|a| a.len() >= 2)
                    .map(|a| (a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(1.0)))
                    .unwrap_or((0.0, 1.0));
                if let Some(m_arr) = dict_get(&sm_st.dict, b"Matte")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_array().map(|a| a.to_vec()))
                {
                    let vals: Vec<f64> = m_arr
                        .iter()
                        .map(|o| self.doc.resolve_f64(o).unwrap_or(0.0))
                        .collect();
                    if vals.len() >= ncomp {
                        img_matte = Some(cs.to_rgb(&vals[..ncomp]));
                    }
                }
                // Check if /SMask is pure DCTDecode so huge soft masks (e.g. 4× 2480×2630 in Plans)
                // can use scaled 1/2×..1/8× IDCT + decode cache!
                let is_pure_dct = dict_get(&sm_st.dict, b"Filter")
                    .or_else(|| dict_get(&sm_st.dict, b"F"))
                    .and_then(|o| self.doc.resolve(o).ok())
                    .map(|f| match f {
                        PdfObj::Name(n) => n == b"DCTDecode" || n == b"DCT",
                        PdfObj::Array(a) => a.len() == 1 && matches!(&a[0], PdfObj::Name(n) if n == b"DCTDecode" || n == b"DCT"),
                        _ => false,
                    })
                    .unwrap_or(false);
                let sdata = if is_pure_dct && sbpc == 8 {
                    let dst_max = dst_w.max(dst_h).max(1);
                    let src_max = sw.max(sh);
                    let s_shift: usize = if src_max >= dst_max.saturating_mul(4) {
                        2
                    } else if src_max >= dst_max.saturating_mul(2) {
                        1
                    } else {
                        0
                    };
                    let cache_hit = if sm_st.obj_num != 0 {
                        self.cache.decoded_images.get(&(sm_st.obj_num, s_shift as u8)).cloned()
                    } else {
                        None
                    };
                    if let Some(hit) = cache_hit {
                        sw = hit.width;
                        sh = hit.height;
                        hit.data
                    } else {
                        let raw = self.doc.stream_decrypted_bytes(&sm_st);
                        if let Ok((dw, dh, nf, dec)) = crate::filter::jpeg::decode_jpeg_scaled_with_ct(
                            &raw,
                            s_shift,
                            None,
                            64 * 1024 * 1024,
                        ) {
                            if nf == 1 && dec.len() >= dw * dh {
                                sw = dw;
                                sh = dh;
                                let arc = Arc::new(dec);
                                if sm_st.obj_num != 0 && arc.len() <= 8 * 1024 * 1024 && self.cache.decoded_images.len() < 64 {
                                    self.cache.charge_bytes(arc.len() + 64);
                                    self.cache.decoded_images.insert(
                                        (sm_st.obj_num, s_shift as u8),
                                        crate::render::CachedDecodedImage {
                                            data: Arc::clone(&arc),
                                            width: dw,
                                            height: dh,
                                            bpc: Some(8),
                                            cs_name: None,
                                        },
                                    );
                                }
                                arc
                            } else {
                                Arc::new(self.doc.decode_stream(&sm_st, 64 * 1024 * 1024).ok()?)
                            }
                        } else {
                            Arc::new(self.doc.decode_stream(&sm_st, 64 * 1024 * 1024).ok()?)
                        }
                    }
                } else if sm_st.obj_num != 0 {
                    if let Some(hit) = self.cache.decoded_images.get(&(sm_st.obj_num, 0)).cloned() {
                        sw = hit.width;
                        sh = hit.height;
                        hit.data
                    } else {
                        let dec = self.doc.decode_stream(&sm_st, 64 * 1024 * 1024).ok()?;
                        let arc = Arc::new(dec);
                        if arc.len() <= 8 * 1024 * 1024 && self.cache.decoded_images.len() < 64 {
                            self.cache.charge_bytes(arc.len() + 64);
                            self.cache.decoded_images.insert(
                                (sm_st.obj_num, 0),
                                crate::render::CachedDecodedImage {
                                    data: Arc::clone(&arc),
                                    width: sw,
                                    height: sh,
                                    bpc: Some(sbpc),
                                    cs_name: None,
                                },
                            );
                        }
                        arc
                    }
                } else {
                    Arc::new(self.doc.decode_stream(&sm_st, 64 * 1024 * 1024).ok()?)
                };
                let srow_bytes = (sw.saturating_mul(sbpc).saturating_add(7)) / 8;
                let std_dec = (sd0 - 0.0).abs() < 1e-6 && (sd1 - 1.0).abs() < 1e-6;
                // Zero-copy fast path for standard 8-bit /SMask!
                if sbpc == 8 && std_dec && (sw as u64) * (sh as u64) <= 16_000_000 && sdata.len() >= sw * sh {
                    return Some((sw, sh, sdata));
                }
                let maxv = ((1u32 << sbpc) - 1) as f64;
                if sw <= 2048 && sh <= 2048 && (sw as u64) * (sh as u64) <= 4_194_304 {
                    let mut alphas = Vec::with_capacity(sw * sh);
                    if sbpc == 8 && sdata.len() >= sw * sh {
                        let mut lut = [0u8; 256];
                        for i in 0..256 {
                            let v = sd0 + (i as f64 / 255.0) * (sd1 - sd0);
                            lut[i] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                        for &b in &sdata[..sw * sh] {
                            alphas.push(lut[b as usize]);
                        }
                    } else {
                        for y in 0..sh {
                            for x in 0..sw {
                                let s = read_pixel_component(&sdata, y * srow_bytes, x, sbpc) as f64;
                                let v = sd0 + (s / maxv) * (sd1 - sd0);
                                alphas.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                            }
                        }
                    }
                    Some((sw, sh, Arc::new(alphas)))
                } else {
                    // Box-downsample huge /SMask streams (e.g. 34862×4332 1-bit) smoothly into <= 2048px!
                    let scale = (2048.0 / sw.max(sh) as f64).min(1.0);
                    let tw = ((sw as f64 * scale).round() as usize).clamp(1, 2048);
                    let th = ((sh as f64 * scale).round() as usize).clamp(1, 2048);
                    let mut alphas = vec![0u8; tw * th];
                    for ty in 0..th {
                        let sy0 = (ty * sh) / th;
                        let sy1 = (((ty + 1) * sh) / th).max(sy0 + 1).min(sh);
                        let step_y = ((sy1 - sy0) / 8).max(1);
                        for tx in 0..tw {
                            let sx0 = (tx * sw) / tw;
                            let sx1 = (((tx + 1) * sw) / tw).max(sx0 + 1).min(sw);
                            let step_x = ((sx1 - sx0) / 8).max(1);
                            let mut sum = 0.0f64;
                            let mut cnt = 0u32;
                            let mut sy = sy0;
                            while sy < sy1 {
                                let mut sx = sx0;
                                while sx < sx1 {
                                    let s = read_pixel_component(&sdata, sy * srow_bytes, sx, sbpc) as f64;
                                    let v = (sd0 + (s / maxv) * (sd1 - sd0)).clamp(0.0, 1.0);
                                    sum += v;
                                    cnt += 1;
                                    sx += step_x;
                                }
                                sy += step_y;
                            }
                            alphas[ty * tw + tx] = if cnt > 0 {
                                ((sum / cnt as f64).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                            } else {
                                0
                            };
                        }
                    }
                    Some((tw, th, Arc::new(alphas)))
                }
            });

        // Optional /Mask: either color-key array `[min0 max0 ...]` OR explicit stencil mask Image stream (ISO 32000 §8.9.6.3).
        // ISO 32000-1 §11.6.5.3: if `/SMask` is present on the image, any `/Mask` entry MUST be ignored!
        let mask_resolved = if img_smask.is_none() {
            dict_get(dict, b"Mask").and_then(|o| self.doc.resolve(o).ok())
        } else {
            None
        };
        let color_key_mask: Option<Vec<(u32, u32)>> = mask_resolved
            .as_ref()
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .filter(|a| a.len() >= ncomp * 2)
            .map(|a| {
                (0..ncomp)
                    .map(|c| {
                        let lo = a[c * 2].as_i64().unwrap_or(0).max(0) as u32;
                        let hi = a[c * 2 + 1].as_i64().unwrap_or(0).max(0) as u32;
                        (lo, hi)
                    })
                    .collect()
            });
        let explicit_mask: Option<(usize, usize, Arc<Vec<u8>>)> = mask_resolved
            .as_ref()
            .and_then(|o| o.as_stream().cloned())
            .and_then(|m_st| {
                let mw_i = dict_get(&m_st.dict, b"Width")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())?;
                let mh_i = dict_get(&m_st.dict, b"Height")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())?;
                if mw_i <= 0 || mh_i <= 0 {
                    return None;
                }
                let mw = mw_i as usize;
                let mh = mh_i as usize;
                if (mw as u64).checked_mul(mh as u64).map_or(true, |p| p > MAX_IMAGE_PIXELS) {
                    return None;
                }
                let mbpc = dict_get(&m_st.dict, b"BitsPerComponent")
                    .and_then(|o| o.as_i64())
                    .unwrap_or(1)
                    .clamp(1, 8) as usize;
                let (md0, md1) = dict_get(&m_st.dict, b"Decode")
                    .and_then(|o| self.doc.resolve(o).ok())
                    .and_then(|o| o.as_array().map(|a| a.to_vec()))
                    .filter(|a| a.len() >= 2)
                    .map(|a| (a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(1.0)))
                    .unwrap_or((0.0, 1.0));
                let mdata = self.doc.decode_stream(&m_st, 64 * 1024 * 1024).ok()?;
                let mrow_bytes = (mw.saturating_mul(mbpc).saturating_add(7)) / 8;
                let maxv = ((1u32 << mbpc) - 1) as f64;
                let is_img_mask = dict_get(&m_st.dict, b"ImageMask")
                    .and_then(|o| o.as_bool())
                    .unwrap_or(false);
                // Precompute 0/255 visibility LUT for all `2^mbpc` sample values (`mbpc in 1..=8`):
                // ISO 32000-1 §8.9.6.4 `/ImageMask true` paints where decoded < 0.5; otherwise >= 0.5.
                let mut vis_lut = [0u8; 256];
                for s in 0..(1usize << mbpc) {
                    let v = md0 + (s as f64 / maxv) * (md1 - md0);
                    let visible = if is_img_mask { v < 0.5 } else { v >= 0.5 };
                    vis_lut[s] = if visible { 255 } else { 0 };
                }
                let mut vis = vec![0u8; mw * mh];
                if mbpc == 1 {
                    let v0 = vis_lut[0];
                    let v1 = vis_lut[1];
                    let full_bytes = mw >> 3;
                    let rem_bits = mw & 7;
                    for y in 0..mh {
                        let roff = y * mrow_bytes;
                        let doff = y * mw;
                        for bx in 0..full_bytes {
                            let b = mdata.get(roff + bx).copied().unwrap_or(0);
                            let dst = &mut vis[doff + (bx << 3)..doff + (bx << 3) + 8];
                            dst[0] = if (b & 0x80) != 0 { v1 } else { v0 };
                            dst[1] = if (b & 0x40) != 0 { v1 } else { v0 };
                            dst[2] = if (b & 0x20) != 0 { v1 } else { v0 };
                            dst[3] = if (b & 0x10) != 0 { v1 } else { v0 };
                            dst[4] = if (b & 0x08) != 0 { v1 } else { v0 };
                            dst[5] = if (b & 0x04) != 0 { v1 } else { v0 };
                            dst[6] = if (b & 0x02) != 0 { v1 } else { v0 };
                            dst[7] = if (b & 0x01) != 0 { v1 } else { v0 };
                        }
                        if rem_bits > 0 {
                            let b = mdata.get(roff + full_bytes).copied().unwrap_or(0);
                            for k in 0..rem_bits {
                                vis[doff + (full_bytes << 3) + k] =
                                    if ((b >> (7 - k)) & 1) != 0 { v1 } else { v0 };
                            }
                        }
                    }
                } else {
                    for y in 0..mh {
                        let roff = y * mrow_bytes;
                        let doff = y * mw;
                        for x in 0..mw {
                            let s = read_pixel_component(&mdata, roff, x, mbpc) as usize;
                            vis[doff + x] = vis_lut[s & 255];
                        }
                    }
                }
                Some((mw, mh, Arc::new(vis)))
            });
        // On non-knockout surfaces, an explicit `/Mask` with `{0, 255}` samples composes identically
        // to `img_smask`, unlocking our 10-core integer box-filter and RGB8 `/SMask` fast paths!
        let mut explicit_mask = explicit_mask;
        let mut smask_from_explicit = false;
        if !self.surface.knockout && img_smask.is_none() && explicit_mask.is_some() {
            img_smask = explicit_mask.take();
            smask_from_explicit = true;
        }

        let row_bytes = (iw * ncomp * bpc + 7) / 8;
        let max_sample = ((1u32 << bpc) - 1) as f64;
        let fill_rgb = self.state.fill_rgb();
        let fill_alpha = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let w_surf = self.surface.width;
        // ISO 32000-1 §8.9.5.1 Table 89 & §11.6.5.3: an Image XObject's own `/SMask` entry
        // overrides the current soft mask in the graphics state (blend mode & `ca` remain active).
        let smask_ref = if img_smask.is_some() && !smask_from_explicit {
            None
        } else {
            self.state.soft_mask.clone()
        };

        let mut raw_comp = [0u32; 8];
        let mut comp_vals = [0.0f64; 8];

        // Fast exact area/box-filter downsampler for axis-aligned downscaled images & 1-bit masks!
        // Eliminates aliasing on high-res indexed/mask/photo images (`perf_images_indexed`, `issue4246`, etc.).
        let is_axis_aligned = self.state.ctm.0[1].abs() < 1e-6 && self.state.ctm.0[2].abs() < 1e-6;
        let is_rot90 = !is_axis_aligned
            && self.state.ctm.0[0].abs() < 1e-6
            && self.state.ctm.0[3].abs() < 1e-6;
        let (eff_w, eff_h) = {
            let mut ew = iw;
            let mut eh = ih;
            if let Some((mw, mh, _)) = explicit_mask {
                ew = ew.max(mw);
                eh = eh.max(mh);
            }
            if let Some((sw, sh, _)) = img_smask {
                ew = ew.max(sw);
                eh = eh.max(sh);
            }
            (ew, eh)
        };
        // `A3-ALTO-17`: enable exact area/box-filter downsampling for 0°/90°/180°/270° rotations,
        // gentle downscales (`> 1.0×`), and up to `MAX_IMAGE_PIXELS` (64 MP)!
        let (eff_dst_w, eff_dst_h) = if is_rot90 { (dst_h, dst_w) } else { (dst_w, dst_h) };
        let is_subpixel_strip = (is_axis_aligned || is_rot90)
            && ((max_x - min_x) < 0.999 || (max_y - min_y) < 0.999)
            && !is_mask
            && fill_alpha >= 0.9999
            && mode == BlendMode::Normal
            && smask_ref.is_none()
            && img_smask.is_none()
            && color_key_mask.is_none()
            && explicit_mask.is_none()
            && img_matte.is_none()
            && !self.surface.knockout
            && iw.saturating_mul(ih) <= 4_000_000;
        if !is_subpixel_strip && self.substrip_layer.active {
            self.substrip_layer.flush(&mut self.surface);
        }
        if is_subpixel_strip && data.len() >= ih * row_bytes {
            if !cs.is_none_colorant() {
                let mut r_sum = 0.0f64;
                let mut g_sum = 0.0f64;
                let mut b_sum = 0.0f64;
                let step_y = (ih / 16).max(1);
                let step_x = (iw / 16).max(1);
                let mut cnt = 0usize;
                let mut vals = [0.0f64; 8];
                let mut sy = 0usize;
                while sy < ih {
                    let roff = sy * row_bytes;
                    let mut sx = 0usize;
                    while sx < iw {
                        for c in 0..ncomp.min(8) {
                            let s = read_pixel_component(data, roff, sx * ncomp + c, bpc);
                            let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                            vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                        }
                        let rgb = cs.to_rgb(&vals[..ncomp.min(8)]);
                        r_sum += rgb[0] as f64;
                        g_sum += rgb[1] as f64;
                        b_sum += rgb[2] as f64;
                        cnt += 1;
                        sx += step_x;
                    }
                    sy += step_y;
                }
                if cnt > 0 {
                    let inv_c = 1.0 / cnt as f64;
                    let avg_rgb = [
                        (r_sum * inv_c) as f32,
                        (g_sum * inv_c) as f32,
                        (b_sum * inv_c) as f32,
                    ];
                    let sw = self.surface.width;
                    let sh = self.surface.height;
                    self.substrip_layer.ensure(sw, sh);
                    self.substrip_layer.active = true;
                    if y0 < self.substrip_layer.y0 {
                        self.substrip_layer.y0 = y0;
                    }
                    if y1 > self.substrip_layer.y1 {
                        self.substrip_layer.y1 = y1;
                    }
                    let clip_opt = clip_ref.as_deref();
                    for py in y0..y1 {
                        let fy = (max_y.min((py + 1) as f64) - min_y.max(py as f64)).clamp(0.0, 1.0) as f32;
                        if fy <= 0.0 {
                            continue;
                        }
                        let row = py * sw;
                        for px in x0..x1 {
                            let fx = (max_x.min((px + 1) as f64) - min_x.max(px as f64)).clamp(0.0, 1.0) as f32;
                            if fx <= 0.0 {
                                continue;
                            }
                            let ca = clip_opt.map_or(1.0, |c| c.alpha_at(px, py));
                            let cov = fx * fy * ca;
                            if cov <= 1e-6 {
                                continue;
                            }
                            let slot = &mut self.substrip_layer.buf[row + px];
                            let add = cov.min((1.0 - slot[3]).max(0.0));
                            if add > 0.0 {
                                slot[0] += avg_rgb[0] * add;
                                slot[1] += avg_rgb[1] * add;
                                slot[2] += avg_rgb[2] * add;
                                slot[3] += add;
                            }
                        }
                    }
                }
            }
            return;
        }

        let use_box_filter = (is_axis_aligned || is_rot90)
            && (eff_w > eff_dst_w.saturating_mul(3) / 2 || eff_h > eff_dst_h.saturating_mul(3) / 2)
            && (eff_w as u64) * (eff_h as u64) <= MAX_IMAGE_PIXELS;

        // Precompute 256-entry RGB LUT once for ANY 1-channel color space (Indexed, DeviceGray,
        // CalGray, Separation, 1-ch DeviceN, 1-ch ICCBased) at bpc <= 8: eliminates millions of
        // per-pixel `cs.to_rgb()` / tint-function / SWOP calls (`3309453` 80× speedup!).
        let lut_1ch: Option<[[f32; 3]; 256]> = if !is_mask && ncomp == 1 && bpc <= 8 {
            let mut tbl = [[0.0f32; 3]; 256];
            let (d0, d1) = decode.first().copied().unwrap_or((0.0, 1.0));
            let n_entries = (1usize << bpc).min(256);
            for s in 0..n_entries {
                let v = d0 + (s as f64 / max_sample) * (d1 - d0);
                tbl[s] = cs.to_rgb(&[v]);
            }
            Some(tbl)
        } else {
            None
        };
        let fast_rgb8_src = !is_mask
            && ncomp == 3
            && bpc == 8
            && cs.is_srgb_identity()
            && decode.len() >= 3
            && (decode[0].0 - 0.0).abs() < 1e-6
            && (decode[0].1 - 1.0).abs() < 1e-6
            && (decode[1].0 - 0.0).abs() < 1e-6
            && (decode[1].1 - 1.0).abs() < 1e-6
            && (decode[2].0 - 0.0).abs() < 1e-6
            && (decode[2].1 - 1.0).abs() < 1e-6;
        let cmyk_is_std = decode.len() >= 4
            && (decode[0].0 - 0.0).abs() < 1e-6
            && (decode[0].1 - 1.0).abs() < 1e-6
            && (decode[1].0 - 0.0).abs() < 1e-6
            && (decode[1].1 - 1.0).abs() < 1e-6
            && (decode[2].0 - 0.0).abs() < 1e-6
            && (decode[2].1 - 1.0).abs() < 1e-6
            && (decode[3].0 - 0.0).abs() < 1e-6
            && (decode[3].1 - 1.0).abs() < 1e-6;
        let cmyk_is_inv = decode.len() >= 4
            && (decode[0].0 - 1.0).abs() < 1e-6
            && decode[0].1.abs() < 1e-6
            && (decode[1].0 - 1.0).abs() < 1e-6
            && decode[1].1.abs() < 1e-6
            && (decode[2].0 - 1.0).abs() < 1e-6
            && decode[2].1.abs() < 1e-6
            && (decode[3].0 - 1.0).abs() < 1e-6
            && decode[3].1.abs() < 1e-6;
        let fast_cmyk8_src = !is_mask
            && ncomp == 4
            && bpc == 8
            && matches!(cs, ColorSpace::DeviceCMYK)
            && (cmyk_is_std || cmyk_is_inv);
        let cmyk_inv_mask: u8 = if cmyk_is_inv { 0xFF } else { 0x00 };

        // Pre-convert non-RGB8 source pixels (DeviceCMYK, ICCBased, CalRGB, Lab, DeviceN, 16-bit,
        // or non-identity DeviceRGB /Decode) to RGB8 ONCE in parallel when upscaling (`!use_box_filter`,
        // e.g. 4000px zoom on CMYK JPEGs `3078910|1` or ICC/CalRGB/Lab/DeviceN images), avoiding
        // 4×–40× redundant LUT / gamma / tint-function evaluations per destination pixel!
        let cmyk_rgb_buf: Vec<u8>;
        let (data_eff, row_bytes_eff, fast_rgb8_eff, bpc_eff, ncomp_eff) = if fast_cmyk8_src
            && !use_box_filter
            && color_key_mask.is_none()
            && dst_w.saturating_mul(dst_h) >= (iw.saturating_mul(ih) / 2).max(16_384)
            && iw.saturating_mul(ih) <= 24_000_000
            && data.len() >= ih * row_bytes
        {
            let mut buf = Vec::with_capacity(iw * ih * 3);
            unsafe {
                buf.set_len(iw * ih * 3);
            }
            let src_rb = row_bytes;
            let dst_rb = iw * 3;
            let n_threads = crate::pool::available_threads().min(ih.max(1));
            if n_threads >= 2 && ih >= 16 && iw * ih >= 32_768 {
                let rpb = (ih + n_threads - 1) / n_threads;
                crate::pool::parallel_chunks_mut(&mut buf, rpb * dst_rb, |tid, chunk| {
                    let sy0 = tid * rpb;
                    let nrows = chunk.len() / dst_rb;
                    for dy in 0..nrows {
                        let srow = (sy0 + dy) * src_rb;
                        let drow = dy * dst_rb;
                        for ix in 0..iw {
                            let o = srow + ix * 4;
                            let rgb = crate::color::cmyk_swop_to_srgb_u8(
                                data[o] ^ cmyk_inv_mask,
                                data[o + 1] ^ cmyk_inv_mask,
                                data[o + 2] ^ cmyk_inv_mask,
                                data[o + 3] ^ cmyk_inv_mask,
                            );
                            let doff = drow + ix * 3;
                            chunk[doff] = rgb[0];
                            chunk[doff + 1] = rgb[1];
                            chunk[doff + 2] = rgb[2];
                        }
                    }
                });
            } else {
                for iy in 0..ih {
                    let srow = iy * src_rb;
                    let drow = iy * dst_rb;
                    for ix in 0..iw {
                        let o = srow + ix * 4;
                        let rgb = crate::color::cmyk_swop_to_srgb_u8(
                            data[o] ^ cmyk_inv_mask,
                            data[o + 1] ^ cmyk_inv_mask,
                            data[o + 2] ^ cmyk_inv_mask,
                            data[o + 3] ^ cmyk_inv_mask,
                        );
                        let doff = drow + ix * 3;
                        buf[doff] = rgb[0];
                        buf[doff + 1] = rgb[1];
                        buf[doff + 2] = rgb[2];
                    }
                }
            }
            cmyk_rgb_buf = buf;
            (cmyk_rgb_buf.as_slice(), dst_rb, true, 8usize, 3usize)
        } else if !is_mask
            && !fast_rgb8_src
            && lut_1ch.is_none()
            && !use_box_filter
            && color_key_mask.is_none()
            && img_matte.is_none()
            && (bpc == 8 || bpc == 16)
            && ncomp >= 1
            && ncomp <= 8
            && iw.saturating_mul(ih) >= 64
            && dst_w.saturating_mul(dst_h) >= (iw.saturating_mul(ih) / 3).max(iw.saturating_mul(ih).min(8_192))
            && iw.saturating_mul(ih) <= 16_000_000
            && data.len() >= ih * row_bytes
        {
            let mut buf = Vec::with_capacity(iw * ih * 3);
            unsafe {
                buf.set_len(iw * ih * 3);
            }
            let src_rb = row_bytes;
            let dst_rb = iw * 3;
            let cs_ref = &cs;
            let dec_ref = &decode;
            let n_threads = crate::pool::available_threads().min(ih.max(1));
            let inv_max = 1.0 / max_sample;
            let convert_rows = |sy0: usize, nrows: usize, chunk: &mut [u8]| {
                let mut vals = [0.0f64; 8];
                for dy in 0..nrows {
                    let srow = (sy0 + dy) * src_rb;
                    let drow = dy * dst_rb;
                    for ix in 0..iw {
                        if bpc == 8 {
                            let o = srow + ix * ncomp;
                            for c in 0..ncomp {
                                let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                vals[c] = d0 + (data[o + c] as f64 * inv_max) * (d1 - d0);
                            }
                        } else {
                            let o = srow + ix * ncomp * 2;
                            for c in 0..ncomp {
                                let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                let raw = ((data[o + c * 2] as u16) << 8) | (data[o + c * 2 + 1] as u16);
                                vals[c] = d0 + (raw as f64 * inv_max) * (d1 - d0);
                            }
                        }
                        let rgb = cs_ref.to_rgb(&vals[..ncomp]);
                        let doff = drow + ix * 3;
                        chunk[doff] = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        chunk[doff + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        chunk[doff + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            };
            if n_threads >= 2 && ih >= 16 && iw * ih >= 16_384 {
                let rpb = (ih + n_threads - 1) / n_threads;
                crate::pool::parallel_chunks_mut(&mut buf, rpb * dst_rb, |tid, chunk| {
                    convert_rows(tid * rpb, chunk.len() / dst_rb, chunk);
                });
            } else {
                convert_rows(0, ih, &mut buf);
            }
            cmyk_rgb_buf = buf;
            (cmyk_rgb_buf.as_slice(), dst_rb, true, 8usize, 3usize)
        } else {
            (data, row_bytes, fast_rgb8_src, bpc, ncomp)
        };
        let data = data_eff;
        let row_bytes = row_bytes_eff;
        let fast_rgb8_src = fast_rgb8_eff;
        let bpc = bpc_eff;
        let ncomp = ncomp_eff;

        // If an ImageMask is painted with a Pattern fill (`issue13372`, `issue13561_reduced`),
        // collect the exact mask coverage into a `CoverageMask` and paint with `paint_pattern`!
        let mask_pat_name = if is_mask {
            self.state.fill_pattern.clone()
        } else {
            None
        };
        if !is_mask && cs.is_none_colorant() {
            return;
        }
        // Rotated / sheared images: a textured parallelogram with exact edge coverage and smooth
        // reconstruction (bilinear when magnified, footprint-averaged when minified).
        if !is_mask
            && !is_axis_aligned
            && !is_rot90
            && color_key_mask.is_none()
            && explicit_mask.is_none()
            && !smask_from_explicit
            && img_matte.is_none()
            && iw.saturating_mul(ih) <= 16_000_000
            && data.len() >= ih * row_bytes
            && (fast_rgb8_src || (lut_1ch.is_some() && bpc == 8))
            && img_smask.as_ref().map_or(true, |(sw, sh, sa)| sa.len() >= sw * sh)
        {
            let interpolate = dict_get(dict, b"Interpolate")
                .or_else(|| dict_get(dict, b"I"))
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|o| o.as_bool())
                .unwrap_or(false);
            let texels = match (&lut_1ch, fast_rgb8_src) {
                (_, true) => crate::render::resample::TexelSource::Rgb8 { data, row_bytes },
                (Some(lut), false) => crate::render::resample::TexelSource::Lut8 { data, row_bytes, lut },
                (None, false) => unreachable!(),
            };
            let img = crate::render::resample::SmoothImage {
                texels,
                width: iw,
                height: ih,
                alpha: img_smask.as_ref().map(|(sw, sh, sa)| (*sw, *sh, sa.as_slice())),
                interpolate,
            };
            // Opaque RGB8 canvas, Normal blending: sample and composite in one parallel pass.
            if self.surface.rgb8.is_some()
                && self.surface.isolated
                && !self.surface.knockout
                && mode == BlendMode::Normal
                && smask_ref.is_none()
            {
                self.surface.ensure_bg();
                let (sw_px, sh_px) = (self.surface.width, self.surface.height);
                if let Some(ref mut rgb8) = self.surface.rgb8 {
                    if crate::render::resample::blit_affine_rgb8(
                        &img,
                        self.state.ctm,
                        [x0, y0, x1, y1],
                        sw_px,
                        sh_px,
                        rgb8,
                        clip_ref.as_deref(),
                        fill_alpha,
                    ) {
                        return;
                    }
                }
            }
            if let Some(grid) = crate::render::resample::resample_affine(
                &img,
                self.state.ctm,
                [x0, y0, x1, y1],
                self.surface.width,
                self.surface.height,
            ) {
                self.surface.ensure_bg();
                let clip_opt = clip_ref.as_deref();
                let sm_opt = smask_ref.as_deref();
                for dy in 0..dst_h {
                    let py = y0 + dy;
                    let srow = py * w_surf;
                    let grow = dy * dst_w;
                    for dx in 0..dst_w {
                        let g = grid[grow + dx];
                        if g[3] <= 0.0 {
                            continue;
                        }
                        let px = x0 + dx;
                        let mut shape = g[3];
                        if let Some(cl) = clip_opt {
                            shape *= cl.alpha_at(px, py);
                            if shape <= 0.0 {
                                continue;
                            }
                        }
                        self.surface.composite_pixel(
                            srow + px,
                            [g[0], g[1], g[2]],
                            shape,
                            fill_alpha * g[4],
                            mode,
                            sm_opt,
                        );
                    }
                }
                return;
            }
        }
        // `A2-MEDIO-09`: exact 2×2 integer bilinear resampling for gentle axis-aligned downscales
        // (`1.0 < scale <= 1.5`) so scanned text & photos don't suffer nearest-neighbor aliasing!
        if is_axis_aligned
            && !use_box_filter
            && (iw > dst_w || ih > dst_h)
            && iw >= 2
            && ih >= 2
            && self.surface.rgb8.is_some()
            && self.surface.isolated
            && !self.surface.knockout
            && mode == BlendMode::Normal
            && !is_mask
            && color_key_mask.is_none()
            && explicit_mask.is_none()
            && img_smask.is_none()
            && smask_ref.is_none()
            && img_matte.is_none()
            && fill_alpha >= 0.9999
            && ((fast_rgb8_src && data.len() >= ih * row_bytes)
                || (lut_1ch.is_some() && bpc == 8 && data.len() >= ih * row_bytes))
        {
            self.surface.ensure_bg();
            let lut_u8: Option<[[u8; 3]; 256]> = lut_1ch.map(|lut| {
                let mut tbl = [[0u8; 3]; 256];
                for i in 0..256 {
                    tbl[i] = [
                        (lut[i][0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (lut[i][1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (lut[i][2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                }
                tbl
            });
            let py_mid = y0 as f64 + 0.5;
            let mut bx_lut: Vec<(usize, usize, u32, bool)> = Vec::with_capacity(dst_w);
            for px in x0..x1 {
                let (u, _) = inv.transform(px as f64 + 0.5, py_mid);
                if u < 0.0 || u > 1.0 {
                    bx_lut.push((0, 0, 0, false));
                } else {
                    let fx = (u * iw as f64 - 0.5).clamp(0.0, (iw - 1) as f64);
                    let ix0 = fx.floor() as usize;
                    let ix1 = (ix0 + 1).min(iw - 1);
                    let wx = ((fx - ix0 as f64) * 256.0).round() as u32;
                    bx_lut.push((ix0, ix1, wx, true));
                }
            }
            let px_mid = x0 as f64 + 0.5;
            let rgb8 = self.surface.rgb8.as_mut().unwrap();
            let clip_opt = clip_ref.as_deref();
            let lut_ref = lut_u8.as_ref();
            let bx_ref = &bx_lut;
            let render_row_range = |rgb8_ptr: usize, ry0: usize, ry1: usize| {
                for py in ry0..ry1 {
                    let (_, v) = inv.transform(px_mid, py as f64 + 0.5);
                    if v < 0.0 || v > 1.0 {
                        continue;
                    }
                    let fy = ((1.0 - v) * ih as f64 - 0.5).clamp(0.0, (ih - 1) as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(ih - 1);
                    let wy = ((fy - iy0 as f64) * 256.0).round() as u32;
                    let iwy = 256 - wy;
                    let r0 = &data[iy0 * row_bytes..iy0 * row_bytes + row_bytes];
                    let r1 = &data[iy1 * row_bytes..iy1 * row_bytes + row_bytes];
                    let drow = (py * w_surf + x0) * 3;
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((rgb8_ptr as *mut u8).add(drow), dst_w * 3)
                    };
                    for dx in 0..dst_w {
                        let (ix0, ix1, wx, ok) = bx_ref[dx];
                        if !ok {
                            continue;
                        }
                        let ca = match clip_opt {
                            Some(cl) => cl.alpha_at(x0 + dx, py),
                            None => 1.0,
                        };
                        if ca <= 0.0 {
                            continue;
                        }
                        let iwx = 256 - wx;
                        let (c00, c10, c01, c11) = if let Some(tbl) = lut_ref {
                            (
                                tbl[r0[ix0] as usize],
                                tbl[r0[ix1] as usize],
                                tbl[r1[ix0] as usize],
                                tbl[r1[ix1] as usize],
                            )
                        } else {
                            let o0 = ix0 * 3;
                            let o1 = ix1 * 3;
                            (
                                [r0[o0], r0[o0 + 1], r0[o0 + 2]],
                                [r0[o1], r0[o1 + 1], r0[o1 + 2]],
                                [r1[o0], r1[o0 + 1], r1[o0 + 2]],
                                [r1[o1], r1[o1 + 1], r1[o1 + 2]],
                            )
                        };
                        let mut out_c = [0u8; 3];
                        for ch in 0..3 {
                            let top = c00[ch] as u32 * iwx + c10[ch] as u32 * wx;
                            let bot = c01[ch] as u32 * iwx + c11[ch] as u32 * wx;
                            out_c[ch] = ((top * iwy + bot * wy + 32768) >> 16) as u8;
                        }
                        let o = dx * 3;
                        if ca >= 0.9999 {
                            dst[o] = out_c[0];
                            dst[o + 1] = out_c[1];
                            dst[o + 2] = out_c[2];
                        } else {
                            const INV255: f32 = 1.0 / 255.0;
                            blend_rgb8_pixel(
                                &mut dst[o..o + 3],
                                out_c[0] as f32 * INV255,
                                out_c[1] as f32 * INV255,
                                out_c[2] as f32 * INV255,
                                ca,
                            );
                        }
                    }
                }
            };
            let rgb8_ptr = rgb8.as_mut_ptr() as usize;
            if dst_w.saturating_mul(dst_h) >= 48_000 && dst_h >= 16 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(dst_h);
                let rows_per = (dst_h + n_threads - 1) / n_threads;
                let n_bands = (dst_h + rows_per - 1) / rows_per;
                crate::pool::parallel_for(n_bands, |tid| {
                    let ry0 = y0 + tid * rows_per;
                    let ry1 = (ry0 + rows_per).min(y1);
                    render_row_range(rgb8_ptr, ry0, ry1);
                });
            } else {
                render_row_range(rgb8_ptr, y0, y1);
            }
            return;
        }
        let mut pat_cov = if mask_pat_name.is_some() {
            vec![0.0f32; dst_w * dst_h]
        } else {
            Vec::new()
        };

        // Unified fast banded path for ALL image sizes (non-knockout, non-pattern-mask):
        // Uses 10-core parallelism when `dst_w * dst_h >= 16_384 && dst_h >= 16`, or runs
        // a single zero-overhead band directly for smaller images — giving EVERY small image
        // (`3309453`, `0760840`, `3949072`) the full integer RGB8/LUT/CMYK/1-bit/8-bit box filters!
        let use_fast_banded = mask_pat_name.is_none() && !self.surface.knockout;

        if use_fast_banded {
            self.surface.ensure_bg();
            if !self.surface.isolated || mode != BlendMode::Normal {
                self.surface.promote_to_f32();
            }
            let do_parallel = dst_w.saturating_mul(dst_h) >= 16_384
                && dst_h >= 16
                && crate::pool::available_threads() >= 2;
            let n_threads = if do_parallel {
                crate::pool::available_threads().min(dst_h)
            } else {
                1
            };
            let rows_per = (dst_h + n_threads - 1) / n_threads;
            let n_bands = (dst_h + rows_per - 1) / rows_per;
            let clip_opt = clip_ref.as_deref();
            let sm_opt = smask_ref.as_deref();
            let ck_opt = color_key_mask.as_deref();
            let em_opt = explicit_mask.as_ref();
            let ism_opt = img_smask.as_ref();
            let cs_ref = &cs;
            let dec_ref = &decode;
            let lut_ref = lut_1ch.as_ref();
            let is_rgb8_surf = self.surface.rgb8.is_some();
            let premul = self.surface.premul;
            let surf_ptr: usize = if let Some(ref mut rgb8) = self.surface.rgb8 {
                rgb8.as_mut_ptr() as usize
            } else {
                self.surface.mark_dirty_rows(y0, y1);
                self.surface.pixels.as_mut_ptr() as usize
            };
            let gs_ptr: usize = self
                .surface
                .group_shape
                .as_mut()
                .map_or(0, |v| v.as_mut_ptr() as usize);
            let ga_ptr: usize = self
                .surface
                .group_alpha
                .as_mut()
                .map_or(0, |v| v.as_mut_ptr() as usize);

            // Precompute 1D horizontal source-span LUT ONCE for axis-aligned box-filter (`use_box_filter`)
            // and 1D `ix_lut` ONCE for axis-aligned direct upscale (`!use_box_filter`) — eliminates
            // millions of redundant `inv.transform` calls and `u8 -> f32 -> u8` round-trips at `@4000`!
            let box_x_lut: Vec<(usize, usize, usize, f32)> = if use_box_filter {
                let mut v = Vec::with_capacity(dst_w);
                let py_mid = y0 as f64 + 0.5;
                for px in x0..x1 {
                    let (a0, b0) = inv.transform(px as f64, py_mid);
                    let (a1, b1) = inv.transform((px + 1) as f64, py_mid);
                    let (r0, r1, dim, flip) = if is_rot90 {
                        (b0, b1, eff_h, true)
                    } else {
                        (a0, a1, eff_w, false)
                    };
                    let span = (r1 - r0).abs();
                    let lo = r0.min(r1).clamp(0.0, 1.0);
                    let hi = r0.max(r1).clamp(0.0, 1.0);
                    if hi <= lo || span <= 1e-12 {
                        v.push((0, 0, 1, 0.0));
                    } else {
                        let frac = ((hi - lo) / span).clamp(0.0, 1.0) as f32;
                        let (i0, i1) = if flip {
                            (
                                (((1.0 - hi) * dim as f64).floor() as usize).min(dim - 1),
                                (((1.0 - lo) * dim as f64).ceil() as usize).clamp(1, dim),
                            )
                        } else {
                            (
                                ((lo * dim as f64).floor() as usize).min(dim - 1),
                                ((hi * dim as f64).ceil() as usize).clamp(1, dim),
                            )
                        };
                        let i1 = i1.max(i0 + 1).min(dim);
                        let step = ((i1 - i0) / 8).max(1);
                        v.push((i0, i1, step, frac));
                    }
                }
                v
            } else {
                Vec::new()
            };

            let direct_rgb8_fast = !use_box_filter
                && is_rgb8_surf
                && is_axis_aligned
                && !is_mask
                && ck_opt.is_none()
                && em_opt.is_none()
                && ism_opt.is_none()
                && sm_opt.is_none()
                && img_matte.is_none()
                && fill_alpha >= 0.9999
                && ((fast_rgb8_src && data.len() >= ih * row_bytes)
                    || (lut_ref.is_some()
                        && (bpc == 8 || bpc == 1)
                        && data.len() >= ih * row_bytes));

            let direct_rgb8_smask_fast = !use_box_filter
                && is_rgb8_surf
                && is_axis_aligned
                && !is_mask
                && ck_opt.is_none()
                && em_opt.is_none()
                && ism_opt.is_some()
                && sm_opt.is_none()
                && img_matte.is_none()
                && fill_alpha >= 0.9999
                && fast_rgb8_src
                && data.len() >= ih * row_bytes;

            // Nearest-neighbour axis-aligned blit that keeps the float composite of the
            // general path: isolated groups (`rgb8: None`), image `/SMask` together with a
            // graphics soft mask, partial opacity, and 8-bit 1-channel LUT sources.
            // The integer RGB8 shortcuts above stay in charge of the opaque page canvas.
            let nearest_axis_general = !use_box_filter
                && is_axis_aligned
                && !is_mask
                && ck_opt.is_none()
                && em_opt.is_none()
                && img_matte.is_none()
                && mode == BlendMode::Normal
                && data.len() >= ih.saturating_mul(row_bytes)
                && (fast_rgb8_src || (lut_ref.is_some() && bpc == 8))
                && ism_opt.map_or(true, |(sw, sh, sa)| sa.len() >= (*sw).saturating_mul(*sh));

            let ix_lut: Vec<i32> = if direct_rgb8_fast || direct_rgb8_smask_fast || nearest_axis_general {
                let mut v = Vec::with_capacity(dst_w);
                let py_mid = y0 as f64 + 0.5;
                for px in x0..x1 {
                    let (u, _) = inv.transform(px as f64 + 0.5, py_mid);
                    if u < 0.0 || u > 1.0 {
                        v.push(-1);
                    } else {
                        let ix = ((u * iw as f64).floor() as usize).min(iw - 1);
                        v.push(ix as i32);
                    }
                }
                v
            } else {
                Vec::new()
            };

            let sm_ix_lut: Vec<i32> = if ism_opt.is_some() && (direct_rgb8_smask_fast || nearest_axis_general) {
                let (sw, _, _) = ism_opt.unwrap();
                let mut v = Vec::with_capacity(dst_w);
                let py_mid = y0 as f64 + 0.5;
                for px in x0..x1 {
                    let (u, _) = inv.transform(px as f64 + 0.5, py_mid);
                    if u < 0.0 || u > 1.0 {
                        v.push(-1);
                    } else {
                        let sx = ((u * *sw as f64).floor() as usize).min(sw - 1);
                        v.push(sx as i32);
                    }
                }
                v
            } else {
                Vec::new()
            };

            let lut_u8: Option<[[u8; 3]; 256]> = if direct_rgb8_fast {
                lut_ref.map(|lut| {
                    let mut tbl = [[0u8; 3]; 256];
                    for i in 0..256 {
                        tbl[i] = [
                            (lut[i][0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (lut[i][1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (lut[i][2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ];
                    }
                    tbl
                })
            } else {
                None
            };

            // Source column and row of every position of the box-filter grid (`eff_w` x `eff_h`),
            // for the image and for its soft mask: worked out once, not once per sample.
            let (ix_of, iy_of, sx_of, sy_of): (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) = if use_box_filter {
                let (sw, sh) = ism_opt.map_or((1, 1), |m| (m.0.max(1), m.1.max(1)));
                (
                    (0..eff_w).map(|ex| ((ex * iw) / eff_w).min(iw - 1) as u32).collect(),
                    (0..eff_h).map(|ey| ((ey * ih) / eff_h).min(ih - 1) as u32).collect(),
                    (0..eff_w).map(|ex| ((ex * sw) / eff_w).min(sw - 1) as u32).collect(),
                    (0..eff_h).map(|ey| ((ey * sh) / eff_h).min(sh - 1) as u32).collect(),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            let (ix_of, iy_of, sx_of, sy_of) = (&ix_of[..], &iy_of[..], &sx_of[..], &sy_of[..]);
            let box_x_ref = &box_x_lut;
            let ix_lut_ref = &ix_lut;
            let sm_ix_lut_ref = &sm_ix_lut;
            let lut_u8_ref = lut_u8.as_ref();

            let run_band = |tid: usize| {
                let ry0 = y0 + tid * rows_per;
                let ry1 = (ry0 + rows_per).min(y1);

                // Ultra-fast zero-float integer SrcOver path for axis-aligned RGB8 + /SMask (`freeculture`, `Plans`!)
                if direct_rgb8_smask_fast {
                    let (sw, sh, ref sa) = ism_opt.unwrap();
                    let x0_f = x0 as f64 + 0.5;
                    for py in ry0..ry1 {
                        let (_, v) = inv.transform(x0_f, py as f64 + 0.5);
                        if v < 0.0 || v > 1.0 {
                            continue;
                        }
                        let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                        let sy = (((1.0 - v) * *sh as f64).floor() as usize).min(sh - 1);
                        let src_row = &data[iy * row_bytes..iy * row_bytes + row_bytes];
                        let sm_row = &sa[sy * *sw..(sy + 1) * *sw];
                        let dst_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (surf_ptr as *mut u8).add((py * w_surf + x0) * 3),
                                dst_w * 3,
                            )
                        };
                        if let Some(cl) = clip_opt {
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 { continue; }
                                let a8 = sm_row[sm_ix_lut_ref[dx] as usize];
                                if a8 == 0 { continue; }
                                let ca = cl.alpha_at(x0 + dx, py);
                                if ca <= 0.0 { continue; }
                                let a_eff = ((a8 as f32 * ca) + 0.5) as u32;
                                if a_eff == 0 { continue; }
                                let so = (ix as usize) * 3;
                                let o = dx * 3;
                                if a_eff >= 255 {
                                    dst_row[o] = src_row[so];
                                    dst_row[o + 1] = src_row[so + 1];
                                    dst_row[o + 2] = src_row[so + 2];
                                } else {
                                    let ia = 255 - a_eff;
                                    dst_row[o] = ((src_row[so] as u32 * a_eff + dst_row[o] as u32 * ia + 127) / 255) as u8;
                                    dst_row[o + 1] = ((src_row[so + 1] as u32 * a_eff + dst_row[o + 1] as u32 * ia + 127) / 255) as u8;
                                    dst_row[o + 2] = ((src_row[so + 2] as u32 * a_eff + dst_row[o + 2] as u32 * ia + 127) / 255) as u8;
                                }
                            }
                        } else {
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 { continue; }
                                let a8 = sm_row[sm_ix_lut_ref[dx] as usize] as u32;
                                if a8 == 0 { continue; }
                                let so = (ix as usize) * 3;
                                let o = dx * 3;
                                if a8 == 255 {
                                    dst_row[o] = src_row[so];
                                    dst_row[o + 1] = src_row[so + 1];
                                    dst_row[o + 2] = src_row[so + 2];
                                } else {
                                    let ia = 255 - a8;
                                    dst_row[o] = ((src_row[so] as u32 * a8 + dst_row[o] as u32 * ia + 127) / 255) as u8;
                                    dst_row[o + 1] = ((src_row[so + 1] as u32 * a8 + dst_row[o + 1] as u32 * ia + 127) / 255) as u8;
                                    dst_row[o + 2] = ((src_row[so + 2] as u32 * a8 + dst_row[o + 2] as u32 * ia + 127) / 255) as u8;
                                }
                            }
                        }
                    }
                    return;
                }

                // Ultra-fast zero-float direct 3-byte RGB8 / 1ch-LUT copy for axis-aligned opaque images!
                // Eliminates `inv.transform` + `u8 -> f32 -> clamp -> u8` on 12M pixels at `@4000`!
                if direct_rgb8_fast {
                    let x0_f = x0 as f64 + 0.5;
                    for py in ry0..ry1 {
                        let (_, v) = inv.transform(x0_f, py as f64 + 0.5);
                        if v < 0.0 || v > 1.0 {
                            continue;
                        }
                        let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                        let src_row = &data[iy * row_bytes..iy * row_bytes + row_bytes];
                        let dst_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (surf_ptr as *mut u8).add((py * w_surf + x0) * 3),
                                dst_w * 3,
                            )
                        };
                        if let Some(tbl) = lut_u8_ref {
                            if bpc == 1 {
                                if let Some(cl) = clip_opt {
                                    for dx in 0..dst_w {
                                        let ix = ix_lut_ref[dx];
                                        if ix < 0 { continue; }
                                        let ca = cl.alpha_at(x0 + dx, py);
                                        if ca <= 0.0 { continue; }
                                        let ixu = ix as usize;
                                        let bit = (src_row[ixu >> 3] >> (7 - (ixu & 7))) & 1;
                                        let c = tbl[bit as usize];
                                        let o = dx * 3;
                                        if ca >= 0.9999 {
                                            dst_row[o] = c[0];
                                            dst_row[o + 1] = c[1];
                                            dst_row[o + 2] = c[2];
                                        } else {
                                            const INV255: f32 = 1.0 / 255.0;
                                            blend_rgb8_pixel(
                                                &mut dst_row[o..o + 3],
                                                c[0] as f32 * INV255,
                                                c[1] as f32 * INV255,
                                                c[2] as f32 * INV255,
                                                ca,
                                            );
                                        }
                                    }
                                } else {
                                    for dx in 0..dst_w {
                                        let ix = ix_lut_ref[dx];
                                        if ix < 0 { continue; }
                                        let ixu = ix as usize;
                                        let bit = (src_row[ixu >> 3] >> (7 - (ixu & 7))) & 1;
                                        let c = tbl[bit as usize];
                                        let o = dx * 3;
                                        dst_row[o] = c[0];
                                        dst_row[o + 1] = c[1];
                                        dst_row[o + 2] = c[2];
                                    }
                                }
                            } else if let Some(cl) = clip_opt {
                                for dx in 0..dst_w {
                                    let ix = ix_lut_ref[dx];
                                    if ix < 0 { continue; }
                                    let ca = cl.alpha_at(x0 + dx, py);
                                    if ca <= 0.0 { continue; }
                                    let c = tbl[src_row[ix as usize] as usize];
                                    let o = dx * 3;
                                    if ca >= 0.9999 {
                                        dst_row[o] = c[0];
                                        dst_row[o + 1] = c[1];
                                        dst_row[o + 2] = c[2];
                                    } else {
                                        const INV255: f32 = 1.0 / 255.0;
                                        blend_rgb8_pixel(
                                            &mut dst_row[o..o + 3],
                                            c[0] as f32 * INV255,
                                            c[1] as f32 * INV255,
                                            c[2] as f32 * INV255,
                                            ca,
                                        );
                                    }
                                }
                            } else {
                                for dx in 0..dst_w {
                                    let ix = ix_lut_ref[dx];
                                    if ix < 0 { continue; }
                                    let c = tbl[src_row[ix as usize] as usize];
                                    let o = dx * 3;
                                    dst_row[o] = c[0];
                                    dst_row[o + 1] = c[1];
                                    dst_row[o + 2] = c[2];
                                }
                            }
                        } else if let Some(cl) = clip_opt {
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 { continue; }
                                let ca = cl.alpha_at(x0 + dx, py);
                                if ca <= 0.0 { continue; }
                                let so = (ix as usize) * 3;
                                let o = dx * 3;
                                if ca >= 0.9999 {
                                    dst_row[o] = src_row[so];
                                    dst_row[o + 1] = src_row[so + 1];
                                    dst_row[o + 2] = src_row[so + 2];
                                } else {
                                    const INV255: f32 = 1.0 / 255.0;
                                    blend_rgb8_pixel(
                                        &mut dst_row[o..o + 3],
                                        src_row[so] as f32 * INV255,
                                        src_row[so + 1] as f32 * INV255,
                                        src_row[so + 2] as f32 * INV255,
                                        ca,
                                    );
                                }
                            }
                        } else {
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 { continue; }
                                let so = (ix as usize) * 3;
                                let o = dx * 3;
                                dst_row[o] = src_row[so];
                                dst_row[o + 1] = src_row[so + 1];
                                dst_row[o + 2] = src_row[so + 2];
                            }
                        }
                    }
                    return;
                }

                let mut l_raw = [0u32; 8];
                let mut l_vals = [0.0f64; 8];
                let write_px = |idx: usize, rgb: [f32; 3], cov_a: f32, alpha_in: f32| {
                    let f_s = cov_a.clamp(0.0, 1.0);
                    let sm_a = match sm_opt {
                        Some(sm) => sm.sample_idx(idx),
                        None => 1.0,
                    };
                    let q_s = (alpha_in * sm_a).clamp(0.0, 1.0);
                    let a_s = (f_s * q_s).clamp(0.0, 1.0);
                    if a_s <= 1e-6 {
                        return;
                    }
                    if is_rgb8_surf {
                        unsafe {
                            let p = (surf_ptr as *mut u8).add(idx * 3);
                            let sl = std::slice::from_raw_parts_mut(p, 3);
                            blend_rgb8_pixel(sl, rgb[0], rgb[1], rgb[2], a_s);
                        }
                    } else {
                        unsafe {
                            let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                            if mode == BlendMode::Normal {
                                blend_f32_pixel(d, rgb, a_s, premul);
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
                            if gs_ptr != 0 {
                                let gs = &mut *(gs_ptr as *mut f32).add(idx);
                                *gs = *gs + f_s - *gs * f_s;
                            }
                            if ga_ptr != 0 {
                                let ga = &mut *(ga_ptr as *mut f32).add(idx);
                                *ga = *ga + a_s - *ga * a_s;
                            }
                        }
                    }
                };
                // Isolated Normal unpremultiplied f32 writes have no group buffers.
                // The nearest axis-aligned blit of those surfaces still pays a call
                // into `write_px` for every destination pixel.
                let iso_f32_write = !is_rgb8_surf
                    && mode == BlendMode::Normal
                    && !premul
                    && gs_ptr == 0
                    && ga_ptr == 0;

                if use_box_filter {
                    let fast_box_rgb8 = fast_rgb8_src
                        && ck_opt.is_none()
                        && em_opt.is_none()
                        && img_matte.is_none()
                        && data.len() >= ih * row_bytes;
                    let fast_box_lut8 = !is_mask
                        && bpc == 8
                        && lut_ref.is_some()
                        && ck_opt.is_none()
                        && em_opt.is_none()
                        && img_matte.is_none()
                        && data.len() >= ih * row_bytes;
                    let fast_box_1bit = !is_mask
                        && bpc == 1
                        && lut_ref.is_some()
                        && ck_opt.is_none()
                        && em_opt.is_none()
                        && ism_opt.is_none()
                        && img_matte.is_none()
                        && eff_w == iw
                        && eff_h == ih
                        && data.len() >= ih * row_bytes;
                    let box_lut_u8: Option<[[u8; 3]; 256]> = if fast_box_lut8 || fast_box_1bit {
                        lut_ref.map(|lut| {
                            let mut tbl = [[0u8; 3]; 256];
                            let n = if fast_box_1bit { 2 } else { 256 };
                            for i in 0..n {
                                tbl[i] = [
                                    (lut[i][0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                                    (lut[i][1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                                    (lut[i][2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                                ];
                            }
                            tbl
                        })
                    } else {
                        None
                    };
                    for py in ry0..ry1 {
                        let srow = py * w_surf;
                        let (ra0, rb0) = inv.transform(x0 as f64 + 0.5, py as f64);
                        let (ra1, rb1) = inv.transform(x0 as f64 + 0.5, (py + 1) as f64);
                        let (r0_raw, r1_raw, r_dim, r_flip) = if is_rot90 {
                            (ra0, ra1, eff_w, false)
                        } else {
                            (rb0, rb1, eff_h, true)
                        };
                        let r_span = (r1_raw - r0_raw).abs();
                        let r_lo = r0_raw.min(r1_raw).clamp(0.0, 1.0);
                        let r_hi = r0_raw.max(r1_raw).clamp(0.0, 1.0);
                        if r_hi <= r_lo || r_span <= 1e-12 {
                            continue;
                        }
                        let frac_y = ((r_hi - r_lo) / r_span).clamp(0.0, 1.0) as f32;
                        let (ry_i0, ry_i1) = if r_flip {
                            (
                                (((1.0 - r_hi) * r_dim as f64).floor() as usize).min(r_dim - 1),
                                (((1.0 - r_lo) * r_dim as f64).ceil() as usize).clamp(1, r_dim),
                            )
                        } else {
                            (
                                ((r_lo * r_dim as f64).floor() as usize).min(r_dim - 1),
                                ((r_hi * r_dim as f64).ceil() as usize).clamp(1, r_dim),
                            )
                        };
                        let ry_i1 = ry_i1.max(ry_i0 + 1).min(r_dim);
                        let step_ry = ((ry_i1 - ry_i0) / 8).max(1);

                        // Pure integer `u32` 1-bit Gray/Indexed box-filter (`5163958` CCITT scans: 15× faster!)
                        if fast_box_1bit {
                            let tbl = box_lut_u8.as_ref().unwrap();
                            let c0 = tbl[0];
                            let c1 = tbl[1];
                            for dx in 0..dst_w {
                                let px = x0 + dx;
                                let (bx_i0, bx_i1, step_bx, frac_x) = box_x_ref[dx];
                                if bx_i0 >= bx_i1 {
                                    continue;
                                }
                                let (ix0, ix1, step_x, iy0, iy1, step_y) = if is_rot90 {
                                    (ry_i0, ry_i1, step_ry, bx_i0, bx_i1, step_bx)
                                } else {
                                    (bx_i0, bx_i1, step_bx, ry_i0, ry_i1, step_ry)
                                };
                                let clip_a = match clip_opt {
                                    Some(cl) => cl.alpha_at(px, py),
                                    None => 1.0,
                                };
                                if clip_a <= 0.0 {
                                    continue;
                                }
                                let mut ones = 0u32;
                                let mut cnt_u = 0u32;
                                if step_x == 1 && ix1 - ix0 >= 8 {
                                    let sb = ix0 >> 3;
                                    let eb = (ix1 - 1) >> 3;
                                    let smask = 0xFFu8 >> (ix0 & 7);
                                    let emask = 0xFFu8 << (7 - ((ix1 - 1) & 7));
                                    let row_cnt = (ix1 - ix0) as u32;
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let row = &data[ey * row_bytes..];
                                        if sb == eb {
                                            ones += (row[sb] & smask & emask).count_ones();
                                        } else {
                                            ones += (row[sb] & smask).count_ones();
                                            for b in (sb + 1)..eb {
                                                ones += row[b].count_ones();
                                            }
                                            ones += (row[eb] & emask).count_ones();
                                        }
                                        cnt_u += row_cnt;
                                        ey += step_y;
                                    }
                                } else {
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let roff = ey * row_bytes;
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            ones += ((data[roff + (ex >> 3)] >> (7 - (ex & 7))) & 1) as u32;
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                }
                                if cnt_u > 0 {
                                    let zeros = cnt_u - ones;
                                    let half = cnt_u >> 1;
                                    let r8 = ((zeros * c0[0] as u32 + ones * c1[0] as u32 + half) / cnt_u) as u8;
                                    let g8 = ((zeros * c0[1] as u32 + ones * c1[1] as u32 + half) / cnt_u) as u8;
                                    let b8 = ((zeros * c0[2] as u32 + ones * c1[2] as u32 + half) / cnt_u) as u8;
                                    let cov = (frac_x * frac_y * clip_a).clamp(0.0, 1.0);
                                    if is_rgb8_surf && sm_opt.is_none() && cov >= 0.9999 && fill_alpha >= 0.9999 {
                                        unsafe {
                                            let p = (surf_ptr as *mut u8).add((srow + px) * 3);
                                            *p = r8;
                                            *p.add(1) = g8;
                                            *p.add(2) = b8;
                                        }
                                    } else {
                                        const INV255: f32 = 1.0 / 255.0;
                                        write_px(
                                            srow + px,
                                            [r8 as f32 * INV255, g8 as f32 * INV255, b8 as f32 * INV255],
                                            cov,
                                            fill_alpha,
                                        );
                                    }
                                }
                            }
                            continue;
                        }

                        // Pure integer `u32` 8-bit Indexed/Gray/Separation LUT box-filter (BOTH with and without `/SMask`!):
                        // Always maps index -> RGB via `tbl` BEFORE averaging so discrete `/Indexed` palettes
                        // (`0205580|1`) never blend palette indices into wrong colors!
                        if fast_box_lut8 {
                            let tbl = box_lut_u8.as_ref().unwrap();
                            for dx in 0..dst_w {
                                let px = x0 + dx;
                                let (bx_i0, bx_i1, step_bx, frac_x) = box_x_ref[dx];
                                if bx_i0 >= bx_i1 {
                                    continue;
                                }
                                let (ix0, ix1, step_x, iy0, iy1, step_y) = if is_rot90 {
                                    (ry_i0, ry_i1, step_ry, bx_i0, bx_i1, step_bx)
                                } else {
                                    (bx_i0, bx_i1, step_bx, ry_i0, ry_i1, step_ry)
                                };
                                let clip_a = match clip_opt {
                                    Some(cl) => cl.alpha_at(px, py),
                                    None => 1.0,
                                };
                                if clip_a <= 0.0 {
                                    continue;
                                }
                                if let Some((sw, _, ref sa)) = ism_opt {
                                    let (mut r_u, mut g_u, mut b_u, mut a_u, mut cnt_u) =
                                        (0u32, 0u32, 0u32, 0u32, 0u32);
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let iy = iy_of[ey] as usize;
                                        let roff = iy * row_bytes;
                                        let sy = sy_of[ey] as usize;
                                        let sm_row = &sa[sy * *sw..(sy + 1) * *sw];
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let sx = sx_of[ex] as usize;
                                            let a8 = sm_row[sx] as u32;
                                            if a8 > 0 {
                                                let ix = ix_of[ex] as usize;
                                                let c = tbl[data[roff + ix] as usize];
                                                r_u += c[0] as u32 * a8;
                                                g_u += c[1] as u32 * a8;
                                                b_u += c[2] as u32 * a8;
                                                a_u += a8;
                                            }
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 && a_u > 0 {
                                        let inv_a = 1.0 / (a_u as f32 * 255.0);
                                        let rgb = [
                                            (r_u as f32 * inv_a).clamp(0.0, 1.0),
                                            (g_u as f32 * inv_a).clamp(0.0, 1.0),
                                            (b_u as f32 * inv_a).clamp(0.0, 1.0),
                                        ];
                                        let sm_f = (a_u as f32 / (cnt_u as f32 * 255.0)).clamp(0.0, 1.0);
                                        let cov = (frac_x * frac_y * sm_f * clip_a).clamp(0.0, 1.0);
                                        if cov > 1e-6 {
                                            write_px(srow + px, rgb, cov, fill_alpha);
                                        }
                                    }
                                } else {
                                    let (mut r_u, mut g_u, mut b_u, mut cnt_u) = (0u32, 0u32, 0u32, 0u32);
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let roff = ey * row_bytes;
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let c = tbl[data[roff + ex] as usize];
                                            r_u += c[0] as u32;
                                            g_u += c[1] as u32;
                                            b_u += c[2] as u32;
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 {
                                        let half = cnt_u >> 1;
                                        let r8 = ((r_u + half) / cnt_u) as u8;
                                        let g8 = ((g_u + half) / cnt_u) as u8;
                                        let b8 = ((b_u + half) / cnt_u) as u8;
                                        let cov = (frac_x * frac_y * clip_a).clamp(0.0, 1.0);
                                        if is_rgb8_surf && sm_opt.is_none() && cov >= 0.9999 && fill_alpha >= 0.9999 {
                                            unsafe {
                                                let p = (surf_ptr as *mut u8).add((srow + px) * 3);
                                                *p = r8;
                                                *p.add(1) = g8;
                                                *p.add(2) = b8;
                                            }
                                        } else {
                                            const INV255: f32 = 1.0 / 255.0;
                                            write_px(
                                                srow + px,
                                                [r8 as f32 * INV255, g8 as f32 * INV255, b8 as f32 * INV255],
                                                cov,
                                                fill_alpha,
                                            );
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        // Pure integer `u32` RGB8 box-filter fast path (BOTH with and without `/SMask`!):
                        if fast_box_rgb8 {
                            for dx in 0..dst_w {
                                let px = x0 + dx;
                                let (bx_i0, bx_i1, step_bx, frac_x) = box_x_ref[dx];
                                if bx_i0 >= bx_i1 {
                                    continue;
                                }
                                let (ix0, ix1, step_x, iy0, iy1, step_y) = if is_rot90 {
                                    (ry_i0, ry_i1, step_ry, bx_i0, bx_i1, step_bx)
                                } else {
                                    (bx_i0, bx_i1, step_bx, ry_i0, ry_i1, step_ry)
                                };
                                let clip_a = match clip_opt {
                                    Some(cl) => cl.alpha_at(px, py),
                                    None => 1.0,
                                };
                                if clip_a <= 0.0 {
                                    continue;
                                }
                                if let Some((sw, _, ref sa)) = ism_opt {
                                    let (mut r_u, mut g_u, mut b_u, mut a_u, mut cnt_u) =
                                        (0u32, 0u32, 0u32, 0u32, 0u32);
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let iy = iy_of[ey] as usize;
                                        let roff = iy * row_bytes;
                                        let sy = sy_of[ey] as usize;
                                        let sm_row = &sa[sy * *sw..(sy + 1) * *sw];
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let sx = sx_of[ex] as usize;
                                            let a8 = sm_row[sx] as u32;
                                            if a8 > 0 {
                                                let ix = ix_of[ex] as usize;
                                                let off = roff + ix * 3;
                                                r_u += data[off] as u32 * a8;
                                                g_u += data[off + 1] as u32 * a8;
                                                b_u += data[off + 2] as u32 * a8;
                                                a_u += a8;
                                            }
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 && a_u > 0 {
                                        let inv_a = 1.0 / (a_u as f32 * 255.0);
                                        let rgb = [
                                            (r_u as f32 * inv_a).clamp(0.0, 1.0),
                                            (g_u as f32 * inv_a).clamp(0.0, 1.0),
                                            (b_u as f32 * inv_a).clamp(0.0, 1.0),
                                        ];
                                        let sm_f = (a_u as f32 / (cnt_u as f32 * 255.0)).clamp(0.0, 1.0);
                                        let cov = (frac_x * frac_y * sm_f * clip_a).clamp(0.0, 1.0);
                                        if cov > 1e-6 {
                                            write_px(srow + px, rgb, cov, fill_alpha);
                                        }
                                    }
                                } else {
                                    let (mut r_u, mut g_u, mut b_u, mut cnt_u) = (0u32, 0u32, 0u32, 0u32);
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let roff = ey * row_bytes;
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let off = roff + ex * 3;
                                            r_u += data[off] as u32;
                                            g_u += data[off + 1] as u32;
                                            b_u += data[off + 2] as u32;
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 {
                                        let half = cnt_u >> 1;
                                        let r8 = ((r_u + half) / cnt_u) as u8;
                                        let g8 = ((g_u + half) / cnt_u) as u8;
                                        let b8 = ((b_u + half) / cnt_u) as u8;
                                        let cov = (frac_x * frac_y * clip_a).clamp(0.0, 1.0);
                                        if is_rgb8_surf && sm_opt.is_none() && cov >= 0.9999 && fill_alpha >= 0.9999 {
                                            unsafe {
                                                let p = (surf_ptr as *mut u8).add((srow + px) * 3);
                                                *p = r8;
                                                *p.add(1) = g8;
                                                *p.add(2) = b8;
                                            }
                                        } else {
                                            const INV255: f32 = 1.0 / 255.0;
                                            write_px(
                                                srow + px,
                                                [r8 as f32 * INV255, g8 as f32 * INV255, b8 as f32 * INV255],
                                                cov,
                                                fill_alpha,
                                            );
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        for dx in 0..dst_w {
                            let px = x0 + dx;
                            let (bx_i0, bx_i1, step_bx, frac_x) = box_x_ref[dx];
                            if bx_i0 >= bx_i1 {
                                continue;
                            }
                            let (ix0, ix1, step_x, iy0, iy1, step_y) = if is_rot90 {
                                (ry_i0, ry_i1, step_ry, bx_i0, bx_i1, step_bx)
                            } else {
                                (bx_i0, bx_i1, step_bx, ry_i0, ry_i1, step_ry)
                            };
                            let clip_a = match clip_opt {
                                Some(cl) => cl.alpha_at(px, py),
                                None => 1.0,
                            };
                            if clip_a <= 0.0 {
                                continue;
                            }

                            // Ultra-fast DeviceCMYK 8-bit box filter: average C,M,Y,K in integer
                            // first and run the tetralineal SWOP LUT ONCE per output pixel!
                            if fast_cmyk8_src
                                && ck_opt.is_none()
                                && em_opt.is_none()
                                && ism_opt.is_none()
                                && img_matte.is_none()
                            {
                                let (mut cs_u, mut ms_u, mut ys_u, mut ks_u, mut cnt_u) =
                                    (0u32, 0u32, 0u32, 0u32, 0u32);
                                let mut ey = iy0;
                                while ey < iy1 {
                                    let iy = iy_of[ey] as usize;
                                    let roff = iy * row_bytes;
                                    let mut ex = ix0;
                                    while ex < ix1 {
                                        let ix = ix_of[ex] as usize;
                                        let off = roff + ix * 4;
                                        if off + 4 <= data.len() {
                                            cs_u += (data[off] ^ cmyk_inv_mask) as u32;
                                            ms_u += (data[off + 1] ^ cmyk_inv_mask) as u32;
                                            ys_u += (data[off + 2] ^ cmyk_inv_mask) as u32;
                                            ks_u += (data[off + 3] ^ cmyk_inv_mask) as u32;
                                            cnt_u += 1;
                                        }
                                        ex += step_x;
                                    }
                                    ey += step_y;
                                }
                                if cnt_u > 0 {
                                    let half = cnt_u >> 1;
                                    let rgb8 = crate::color::cmyk_swop_to_srgb_u8(
                                        ((cs_u + half) / cnt_u) as u8,
                                        ((ms_u + half) / cnt_u) as u8,
                                        ((ys_u + half) / cnt_u) as u8,
                                        ((ks_u + half) / cnt_u) as u8,
                                    );
                                    const INV255: f32 = 1.0 / 255.0;
                                    let rgb = [
                                        rgb8[0] as f32 * INV255,
                                        rgb8[1] as f32 * INV255,
                                        rgb8[2] as f32 * INV255,
                                    ];
                                    let cov = (frac_x * frac_y).clamp(0.0, 1.0);
                                    write_px(srow + px, rgb, cov * clip_a, fill_alpha);
                                }
                                continue;
                            }

                            // General 8-bit multi-channel box filter (IccRgb, IccRgbLut, IccCmyk, CalRGB, Lab, DeviceN,
                            // BOTH with and without `/SMask`!):
                            // - Without `/SMask`: averages raw 8-bit channels in integer and calls `cs.to_rgb()` ONCE per output pixel.
                            // - With `/SMask`: exact alpha-weighted premultiplied integer sum (`ch * a` / `sum(a)`) so transparent
                            //   pixels never bleed color, while STILL calling `cs.to_rgb()` ONLY ONCE per output pixel!
                            if !is_mask
                                && bpc == 8
                                && lut_ref.is_none()
                                && ncomp >= 1
                                && ncomp <= 4
                                && ck_opt.is_none()
                                && em_opt.is_none()
                                && img_matte.is_none()
                                && data.len() >= ih * row_bytes
                            {
                                let mut ch_sum = [0u32; 4];
                                let mut cnt_u = 0u32;
                                if let Some((sw, _, ref sa)) = ism_opt {
                                    let mut a_sum = 0u32;
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let iy = iy_of[ey] as usize;
                                        let roff = iy * row_bytes;
                                        let sy = sy_of[ey] as usize;
                                        let sm_row = &sa[sy * *sw..(sy + 1) * *sw];
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let sx = sx_of[ex] as usize;
                                            let a8 = sm_row[sx] as u32;
                                            if a8 > 0 {
                                                let ix = ix_of[ex] as usize;
                                                let off = roff + ix * ncomp;
                                                for c in 0..ncomp {
                                                    ch_sum[c] += data[off + c] as u32 * a8;
                                                }
                                                a_sum += a8;
                                            }
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 && a_sum > 0 {
                                        let inv_a = 1.0 / (a_sum as f64 * 255.0);
                                        for c in 0..ncomp {
                                            let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                            l_vals[c] = d0 + (ch_sum[c] as f64 * inv_a) * (d1 - d0);
                                        }
                                        let rgb = if fast_rgb8_src {
                                            [l_vals[0] as f32, l_vals[1] as f32, l_vals[2] as f32]
                                        } else {
                                            cs_ref.to_rgb(&l_vals[..ncomp])
                                        };
                                        let sm_f = (a_sum as f32 / (cnt_u as f32 * 255.0)).clamp(0.0, 1.0);
                                        let cov = (frac_x * frac_y * sm_f).clamp(0.0, 1.0);
                                        if cov > 1e-6 {
                                            write_px(srow + px, rgb, cov * clip_a, fill_alpha);
                                        }
                                    }
                                } else {
                                    let mut ey = iy0;
                                    while ey < iy1 {
                                        let iy = iy_of[ey] as usize;
                                        let roff = iy * row_bytes;
                                        let mut ex = ix0;
                                        while ex < ix1 {
                                            let ix = ix_of[ex] as usize;
                                            let off = roff + ix * ncomp;
                                            for c in 0..ncomp {
                                                ch_sum[c] += data[off + c] as u32;
                                            }
                                            cnt_u += 1;
                                            ex += step_x;
                                        }
                                        ey += step_y;
                                    }
                                    if cnt_u > 0 {
                                        let inv_c = 1.0 / (cnt_u as f64 * 255.0);
                                        for c in 0..ncomp {
                                            let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                            l_vals[c] = d0 + (ch_sum[c] as f64 * inv_c) * (d1 - d0);
                                        }
                                        let rgb = if fast_rgb8_src {
                                            [l_vals[0] as f32, l_vals[1] as f32, l_vals[2] as f32]
                                        } else {
                                            cs_ref.to_rgb(&l_vals[..ncomp])
                                        };
                                        let cov = (frac_x * frac_y).clamp(0.0, 1.0);
                                        if cov > 1e-6 {
                                            write_px(srow + px, rgb, cov * clip_a, fill_alpha);
                                        }
                                    }
                                }
                                continue;
                            }

                            let mut r_sum = 0.0f32;
                            let mut g_sum = 0.0f32;
                            let mut b_sum = 0.0f32;
                            let mut a_sum = 0.0f32;
                            let mut total = 0u32;

                            let mut ey = iy0;
                            while ey < iy1 {
                                let iy = iy_of[ey] as usize;
                                let roff = iy * row_bytes;
                                let mut ex = ix0;
                                while ex < ix1 {
                                    let ix = ix_of[ex] as usize;
                                    total += 1;
                                    if is_mask {
                                        let s = read_pixel_component(data, roff, ix, bpc);
                                        let (d0, d1) = dec_ref.first().copied().unwrap_or((0.0, 1.0));
                                        if d0 + (s as f64 / max_sample) * (d1 - d0) < 0.5 {
                                            a_sum += 1.0;
                                        }
                                    } else {
                                        let mut masked = false;
                                        if let Some((mw, mh, ref mvis)) = em_opt {
                                            let mx = ((ex * mw) / eff_w).min(mw - 1);
                                            let my = ((ey * mh) / eff_h).min(mh - 1);
                                            if mvis[my * mw + mx] == 0 {
                                                masked = true;
                                            }
                                        }
                                        if !masked {
                                            let mut rgb = if let Some(lut) = lut_ref {
                                                let s = read_pixel_component(data, roff, ix, bpc);
                                                if let Some(ck) = ck_opt {
                                                    if s >= ck[0].0 && s <= ck[0].1 {
                                                        masked = true;
                                                    }
                                                }
                                                lut[(s as usize).min(255)]
                                            } else if fast_rgb8_src && ck_opt.is_none() {
                                                let off = roff + ix * 3;
                                                [
                                                    data.get(off).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                                    data.get(off + 1).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                                    data.get(off + 2).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                                ]
                                            } else {
                                                for c in 0..ncomp.min(8) {
                                                    let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                                                    l_raw[c] = s;
                                                    let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                                    l_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                                                }
                                                if let Some(ck) = ck_opt {
                                                    if (0..ncomp.min(8)).all(|c| l_raw[c] >= ck[c].0 && l_raw[c] <= ck[c].1) {
                                                        masked = true;
                                                    }
                                                }
                                                if masked { [0.0; 3] } else { cs_ref.to_rgb(&l_vals[..ncomp.min(8)]) }
                                            };
                                            if !masked {
                                                let mut sa_val = 1.0f32;
                                                if let Some((sw, _, ref sa)) = ism_opt {
                                                    let sx = sx_of[ex] as usize;
                                                    let sy = sy_of[ey] as usize;
                                                    sa_val = sa[sy * sw + sx] as f32 * (1.0 / 255.0);
                                                }
                                                if let Some(m) = img_matte {
                                                    if sa_val > 1e-4 {
                                                        rgb[0] = ((rgb[0] - m[0]) / sa_val + m[0]).clamp(0.0, 1.0);
                                                        rgb[1] = ((rgb[1] - m[1]) / sa_val + m[1]).clamp(0.0, 1.0);
                                                        rgb[2] = ((rgb[2] - m[2]) / sa_val + m[2]).clamp(0.0, 1.0);
                                                    }
                                                }
                                                r_sum += rgb[0] * sa_val;
                                                g_sum += rgb[1] * sa_val;
                                                b_sum += rgb[2] * sa_val;
                                                a_sum += sa_val;
                                            }
                                        }
                                    }
                                    ex += step_x;
                                }
                                ey += step_y;
                            }
                            if total > 0 && a_sum > 1e-6 {
                                let cov = ((a_sum / total as f32) * frac_x * frac_y).clamp(0.0, 1.0);
                                let rgb = if is_mask {
                                    fill_rgb
                                } else {
                                    let inv_a = 1.0 / a_sum;
                                    [
                                        (r_sum * inv_a).clamp(0.0, 1.0),
                                        (g_sum * inv_a).clamp(0.0, 1.0),
                                        (b_sum * inv_a).clamp(0.0, 1.0),
                                    ]
                                };
                                write_px(srow + px, rgb, clip_a * cov, fill_alpha);
                            }
                        }
                    }
                } else if nearest_axis_general {
                    const INV255: f32 = 1.0 / 255.0;
                    let x0_f = x0 as f64 + 0.5;
                    let lut = lut_ref;
                    // Keep the original `write_px` loop for every other surface. The
                    // isolated f32 case is a separate loop so those blits do not pay a
                    // per-pixel branch.
                    if iso_f32_write {
                        for py in ry0..ry1 {
                            let (_, v) = inv.transform(x0_f, py as f64 + 0.5);
                            if v < 0.0 || v > 1.0 {
                                continue;
                            }
                            let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                            let roff = iy * row_bytes;
                            let sy = ism_opt.map(|(_, sh, _)| {
                                let sh = (*sh).max(1);
                                (((1.0 - v) * sh as f64).floor() as usize).min(sh - 1)
                            });
                            let srow = py * w_surf;
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 {
                                    continue;
                                }
                                let px = x0 + dx;
                                let clip_a = match clip_opt {
                                    Some(cl) => cl.alpha_at(px, py),
                                    None => 1.0,
                                };
                                if clip_a <= 0.0 {
                                    continue;
                                }
                                let ixu = ix as usize;
                                let rgb = if fast_rgb8_src {
                                    let off = roff + ixu * 3;
                                    [
                                        data.get(off).copied().unwrap_or(0) as f32 * INV255,
                                        data.get(off + 1).copied().unwrap_or(0) as f32 * INV255,
                                        data.get(off + 2).copied().unwrap_or(0) as f32 * INV255,
                                    ]
                                } else {
                                    let s = data.get(roff + ixu).copied().unwrap_or(0);
                                    lut.unwrap()[(s as usize).min(255)]
                                };
                                let mut pix_alpha = fill_alpha;
                                if let (Some((sw, _, ref sa)), Some(sy)) = (ism_opt, sy) {
                                    let sx = sm_ix_lut_ref[dx];
                                    if sx < 0 {
                                        continue;
                                    }
                                    pix_alpha *= sa[sy * *sw + sx as usize] as f32 * INV255;
                                }
                                let idx = srow + px;
                                let f_s = clip_a.clamp(0.0, 1.0);
                                let sm_a = match sm_opt {
                                    Some(sm) => sm.sample_idx(idx),
                                    None => 1.0,
                                };
                                let q_s = (pix_alpha * sm_a).clamp(0.0, 1.0);
                                let a_s = (f_s * q_s).clamp(0.0, 1.0);
                                if a_s <= 1e-6 {
                                    continue;
                                }
                                unsafe {
                                    let d = &mut *(surf_ptr as *mut [f32; 4]).add(idx);
                                    blend_f32_pixel(d, rgb, a_s, false);
                                }
                            }
                        }
                    } else {
                        for py in ry0..ry1 {
                            let (_, v) = inv.transform(x0_f, py as f64 + 0.5);
                            if v < 0.0 || v > 1.0 {
                                continue;
                            }
                            let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                            let roff = iy * row_bytes;
                            let sy = ism_opt.map(|(_, sh, _)| {
                                let sh = (*sh).max(1);
                                (((1.0 - v) * sh as f64).floor() as usize).min(sh - 1)
                            });
                            let srow = py * w_surf;
                            for dx in 0..dst_w {
                                let ix = ix_lut_ref[dx];
                                if ix < 0 {
                                    continue;
                                }
                                let px = x0 + dx;
                                let clip_a = match clip_opt {
                                    Some(cl) => cl.alpha_at(px, py),
                                    None => 1.0,
                                };
                                if clip_a <= 0.0 {
                                    continue;
                                }
                                let ixu = ix as usize;
                                let rgb = if fast_rgb8_src {
                                    let off = roff + ixu * 3;
                                    [
                                        data.get(off).copied().unwrap_or(0) as f32 * INV255,
                                        data.get(off + 1).copied().unwrap_or(0) as f32 * INV255,
                                        data.get(off + 2).copied().unwrap_or(0) as f32 * INV255,
                                    ]
                                } else {
                                    let s = data.get(roff + ixu).copied().unwrap_or(0);
                                    lut.unwrap()[(s as usize).min(255)]
                                };
                                let mut pix_alpha = fill_alpha;
                                if let (Some((sw, _, ref sa)), Some(sy)) = (ism_opt, sy) {
                                    let sx = sm_ix_lut_ref[dx];
                                    if sx < 0 {
                                        continue;
                                    }
                                    pix_alpha *= sa[sy * *sw + sx as usize] as f32 * INV255;
                                }
                                write_px(srow + px, rgb, clip_a, pix_alpha);
                            }
                        }
                    }
                } else {
                    for py in ry0..ry1 {
                        let srow = py * w_surf;
                        for px in x0..x1 {
                            let (u, v) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                            if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
                                continue;
                            }
                            let clip_a = match clip_opt {
                                Some(cl) => cl.alpha_at(px, py),
                                None => 1.0,
                            };
                            if clip_a <= 0.0 {
                                continue;
                            }
                            let ix = ((u * iw as f64).floor() as usize).min(iw - 1);
                            let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                            let roff = iy * row_bytes;
                            if is_mask {
                                let s = read_pixel_component(data, roff, ix, bpc);
                                let (d0, d1) = dec_ref.first().copied().unwrap_or((0.0, 1.0));
                                if d0 + (s as f64 / max_sample) * (d1 - d0) < 0.5 {
                                    write_px(srow + px, fill_rgb, clip_a, fill_alpha);
                                }
                                continue;
                            }
                            if let Some((mw, mh, ref mvis)) = em_opt {
                                let mx = ((u * *mw as f64).floor() as usize).min(mw - 1);
                                let my = (((1.0 - v) * *mh as f64).floor() as usize).min(mh - 1);
                                if mvis[my * mw + mx] == 0 {
                                    continue;
                                }
                            }
                            let mut rgb = if let Some(lut) = lut_ref {
                                let s = read_pixel_component(data, roff, ix, bpc);
                                if let Some(ck) = ck_opt {
                                    if s >= ck[0].0 && s <= ck[0].1 {
                                        continue;
                                    }
                                }
                                lut[(s as usize).min(255)]
                            } else if fast_rgb8_src && ck_opt.is_none() {
                                let off = roff + ix * 3;
                                [
                                    data.get(off).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                    data.get(off + 1).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                    data.get(off + 2).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                ]
                            } else {
                                for c in 0..ncomp.min(8) {
                                    let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                                    l_raw[c] = s;
                                    let (d0, d1) = dec_ref.get(c).copied().unwrap_or((0.0, 1.0));
                                    l_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                                }
                                if let Some(ck) = ck_opt {
                                    if (0..ncomp.min(8)).all(|c| l_raw[c] >= ck[c].0 && l_raw[c] <= ck[c].1) {
                                        continue;
                                    }
                                }
                                cs_ref.to_rgb(&l_vals[..ncomp.min(8)])
                            };
                            let mut pix_alpha = fill_alpha;
                            let mut sm_a = 1.0f32;
                            if let Some((sw, sh, ref sa)) = ism_opt {
                                let sx = ((u * *sw as f64).floor() as usize).min(sw - 1);
                                let sy = (((1.0 - v) * *sh as f64).floor() as usize).min(sh - 1);
                                sm_a = sa[sy * sw + sx] as f32 * (1.0 / 255.0);
                                pix_alpha *= sm_a;
                            }
                            if let Some(m) = img_matte {
                                if sm_a > 1e-4 {
                                    rgb[0] = ((rgb[0] - m[0]) / sm_a + m[0]).clamp(0.0, 1.0);
                                    rgb[1] = ((rgb[1] - m[1]) / sm_a + m[1]).clamp(0.0, 1.0);
                                    rgb[2] = ((rgb[2] - m[2]) / sm_a + m[2]).clamp(0.0, 1.0);
                                }
                            }
                            write_px(srow + px, rgb, clip_a, pix_alpha);
                        }
                    }
                }
            };
            if n_bands >= 2 {
                crate::pool::parallel_for(n_bands, run_band);
            } else {
                run_band(0);
            }
            return;
        }

        if use_box_filter {
            for py in y0..y1 {
                let srow = py * w_surf;
                let (ra0, rb0) = inv.transform(x0 as f64 + 0.5, py as f64);
                let (ra1, rb1) = inv.transform(x0 as f64 + 0.5, (py + 1) as f64);
                let (r0_raw, r1_raw, r_dim, r_flip) = if is_rot90 {
                    (ra0, ra1, eff_w, false)
                } else {
                    (rb0, rb1, eff_h, true)
                };
                let r_span = (r1_raw - r0_raw).abs();
                let r_lo = r0_raw.min(r1_raw).clamp(0.0, 1.0);
                let r_hi = r0_raw.max(r1_raw).clamp(0.0, 1.0);
                if r_hi <= r_lo || r_span <= 1e-12 {
                    continue;
                }
                let frac_y = ((r_hi - r_lo) / r_span).clamp(0.0, 1.0) as f32;
                let (ry_i0, ry_i1) = if r_flip {
                    (
                        (((1.0 - r_hi) * r_dim as f64).floor() as usize).min(r_dim - 1),
                        (((1.0 - r_lo) * r_dim as f64).ceil() as usize).clamp(1, r_dim),
                    )
                } else {
                    (
                        ((r_lo * r_dim as f64).floor() as usize).min(r_dim - 1),
                        ((r_hi * r_dim as f64).ceil() as usize).clamp(1, r_dim),
                    )
                };
                let ry_i1 = ry_i1.max(ry_i0 + 1).min(r_dim);

                for px in x0..x1 {
                    let clip_a = match &clip_ref {
                        Some(cl) => cl.alpha_at(px, py),
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let (ca0, cb0) = inv.transform(px as f64, py as f64 + 0.5);
                    let (ca1, cb1) = inv.transform((px + 1) as f64, py as f64 + 0.5);
                    let (c0_raw, c1_raw, c_dim, c_flip) = if is_rot90 {
                        (cb0, cb1, eff_h, true)
                    } else {
                        (ca0, ca1, eff_w, false)
                    };
                    let c_span = (c1_raw - c0_raw).abs();
                    let c_lo = c0_raw.min(c1_raw).clamp(0.0, 1.0);
                    let c_hi = c0_raw.max(c1_raw).clamp(0.0, 1.0);
                    if c_hi <= c_lo || c_span <= 1e-12 {
                        continue;
                    }
                    let frac_x = ((c_hi - c_lo) / c_span).clamp(0.0, 1.0) as f32;
                    let (cx_i0, cx_i1) = if c_flip {
                        (
                            (((1.0 - c_hi) * c_dim as f64).floor() as usize).min(c_dim - 1),
                            (((1.0 - c_lo) * c_dim as f64).ceil() as usize).clamp(1, c_dim),
                        )
                    } else {
                        (
                            ((c_lo * c_dim as f64).floor() as usize).min(c_dim - 1),
                            ((c_hi * c_dim as f64).ceil() as usize).clamp(1, c_dim),
                        )
                    };
                    let cx_i1 = cx_i1.max(cx_i0 + 1).min(c_dim);
                    let (ix0, ix1, iy0, iy1) = if is_rot90 {
                        (ry_i0, ry_i1, cx_i0, cx_i1)
                    } else {
                        (cx_i0, cx_i1, ry_i0, ry_i1)
                    };

                    // Bound inner tap count to at most 8×8 strided grid for very huge ratios
                    let step_x = ((ix1 - ix0) / 8).max(1);
                    let step_y = ((iy1 - iy0) / 8).max(1);

                    // Fast DeviceCMYK 8-bit serial box filter: average C,M,Y,K first, 1 SWOP lookup/px!
                    // `A3-CRIT-03`: honor inverted `/Decode [1 0 1 0 1 0 1 0]` via `^ cmyk_inv_mask`!
                    if fast_cmyk8_src
                        && color_key_mask.is_none()
                        && explicit_mask.is_none()
                        && img_smask.is_none()
                        && img_matte.is_none()
                    {
                        let (mut cs_u, mut ms_u, mut ys_u, mut ks_u, mut cnt_u) =
                            (0u32, 0u32, 0u32, 0u32, 0u32);
                        let mut ey = iy0;
                        while ey < iy1 {
                            let iy = ((ey * ih) / eff_h).min(ih - 1);
                            let roff = iy * row_bytes;
                            let mut ex = ix0;
                            while ex < ix1 {
                                let ix = ((ex * iw) / eff_w).min(iw - 1);
                                let off = roff + ix * 4;
                                if off + 4 <= data.len() {
                                    cs_u += (data[off] ^ cmyk_inv_mask) as u32;
                                    ms_u += (data[off + 1] ^ cmyk_inv_mask) as u32;
                                    ys_u += (data[off + 2] ^ cmyk_inv_mask) as u32;
                                    ks_u += (data[off + 3] ^ cmyk_inv_mask) as u32;
                                    cnt_u += 1;
                                }
                                ex += step_x;
                            }
                            ey += step_y;
                        }
                        if cnt_u > 0 {
                            let inv_n = 1.0 / (cnt_u as f64 * 255.0);
                            let rgb = crate::color::cmyk_swop_to_srgb(
                                cs_u as f64 * inv_n,
                                ms_u as f64 * inv_n,
                                ys_u as f64 * inv_n,
                                ks_u as f64 * inv_n,
                            );
                            let cov = (frac_x * frac_y).clamp(0.0, 1.0);
                            self.surface.composite_pixel(
                                srow + px,
                                rgb,
                                clip_a * cov,
                                fill_alpha,
                                mode,
                                smask_ref.as_deref(),
                            );
                        }
                        continue;
                    }

                    let mut r_sum = 0.0f32;
                    let mut g_sum = 0.0f32;
                    let mut b_sum = 0.0f32;
                    let mut a_sum = 0.0f32;
                    let mut total = 0u32;

                    let mut ey = iy0;
                    while ey < iy1 {
                        let iy = ((ey * ih) / eff_h).min(ih - 1);
                        let roff = iy * row_bytes;
                        let mut ex = ix0;
                        while ex < ix1 {
                            let ix = ((ex * iw) / eff_w).min(iw - 1);
                            total += 1;
                            if is_mask {
                                let s = read_pixel_component(data, roff, ix, bpc);
                                let (d0, d1) = decode.first().copied().unwrap_or((0.0, 1.0));
                                if d0 + (s as f64 / max_sample) * (d1 - d0) < 0.5 {
                                    a_sum += 1.0;
                                }
                            } else {
                                let mut masked = false;
                                if let Some((mw, mh, ref mvis)) = explicit_mask {
                                    let mx = ((ex * mw) / eff_w).min(mw - 1);
                                    let my = ((ey * mh) / eff_h).min(mh - 1);
                                    if mvis[my * mw + mx] == 0 {
                                        masked = true;
                                    }
                                }
                                if !masked {
                                    let mut rgb = if let Some(ref lut) = lut_1ch {
                                        let s = read_pixel_component(data, roff, ix, bpc);
                                        if let Some(ck) = &color_key_mask {
                                            if s >= ck[0].0 && s <= ck[0].1 {
                                                masked = true;
                                            }
                                        }
                                        lut[(s as usize).min(255)]
                                    } else if fast_rgb8_src && color_key_mask.is_none() {
                                        let off = roff + ix * 3;
                                        [
                                            data.get(off).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                            data.get(off + 1).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                            data.get(off + 2).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                                        ]
                                    } else {
                                        for c in 0..ncomp.min(8) {
                                            let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                                            raw_comp[c] = s;
                                            let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                                            comp_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                                        }
                                        if let Some(ck) = &color_key_mask {
                                            if (0..ncomp.min(8)).all(|c| raw_comp[c] >= ck[c].0 && raw_comp[c] <= ck[c].1) {
                                                masked = true;
                                            }
                                        }
                                        if masked { [0.0; 3] } else { cs.to_rgb(&comp_vals[..ncomp.min(8)]) }
                                    };
                                    if !masked {
                                        let mut sa_val = 1.0f32;
                                        if let Some((sw, sh, ref sa)) = img_smask {
                                            let sx = ((ex * sw) / eff_w).min(sw - 1);
                                            let sy = ((ey * sh) / eff_h).min(sh - 1);
                                            sa_val = sa[sy * sw + sx] as f32 * (1.0 / 255.0);
                                        }
                                        if let Some(m) = img_matte {
                                            if sa_val > 1e-4 {
                                                rgb[0] = ((rgb[0] - m[0]) / sa_val + m[0]).clamp(0.0, 1.0);
                                                rgb[1] = ((rgb[1] - m[1]) / sa_val + m[1]).clamp(0.0, 1.0);
                                                rgb[2] = ((rgb[2] - m[2]) / sa_val + m[2]).clamp(0.0, 1.0);
                                            }
                                        }
                                        r_sum += rgb[0] * sa_val;
                                        g_sum += rgb[1] * sa_val;
                                        b_sum += rgb[2] * sa_val;
                                        a_sum += sa_val;
                                    }
                                }
                            }
                            ex += step_x;
                        }
                        ey += step_y;
                    }

                    if total > 0 && a_sum > 1e-6 {
                        let cov = ((a_sum / total as f32) * frac_x * frac_y).clamp(0.0, 1.0);
                        if is_mask && mask_pat_name.is_some() {
                            pat_cov[(py - y0) * dst_w + (px - x0)] = cov;
                            continue;
                        }
                        let rgb = if is_mask {
                            fill_rgb
                        } else {
                            let inv_a = 1.0 / a_sum;
                            [
                                (r_sum * inv_a).clamp(0.0, 1.0),
                                (g_sum * inv_a).clamp(0.0, 1.0),
                                (b_sum * inv_a).clamp(0.0, 1.0),
                            ]
                        };
                        self.surface.composite_pixel(
                            srow + px,
                            rgb,
                            clip_a * cov,
                            fill_alpha,
                            mode,
                            smask_ref.as_deref(),
                        );
                    }
                }
            }
            if let Some(pat_name) = mask_pat_name {
                let cmask = crate::render::raster::CoverageMask {
                    x0,
                    y0,
                    x1,
                    y1,
                    cov: pat_cov,
                };
                let _ = crate::render::pattern::paint_pattern(
                    self, &pat_name, resources, &cmask, fill_alpha, false,
                );
            }
            return;
        }

        for py in y0..y1 {
            let srow = py * w_surf;
            for px in x0..x1 {
                let (u, v) = inv.transform(px as f64 + 0.5, py as f64 + 0.5);
                if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
                    continue;
                }
                let clip_a = match &clip_ref {
                    Some(cl) => cl.alpha_at(px, py),
                    None => 1.0,
                };
                if clip_a <= 0.0 {
                    continue;
                }

                // Image coordinates: (u, 1-v) because PDF image row 0 is at top (v = 1)
                let ix = ((u * iw as f64).floor() as usize).min(iw - 1);
                let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                let roff = iy * row_bytes;

                if is_mask {
                    let s = read_pixel_component(data, roff, ix, bpc);
                    let (d0, d1) = decode.first().copied().unwrap_or((0.0, 1.0));
                    if d0 + (s as f64 / max_sample) * (d1 - d0) < 0.5 {
                        if mask_pat_name.is_some() {
                            pat_cov[(py - y0) * dst_w + (px - x0)] = 1.0;
                        } else {
                            self.surface.composite_pixel(
                                srow + px,
                                fill_rgb,
                                clip_a,
                                fill_alpha,
                                mode,
                                smask_ref.as_deref(),
                            );
                        }
                    }
                    continue;
                }

                // Explicit stencil /Mask stream
                if let Some((mw, mh, ref mvis)) = explicit_mask {
                    let mx = ((u * mw as f64).floor() as usize).min(mw - 1);
                    let my = (((1.0 - v) * mh as f64).floor() as usize).min(mh - 1);
                    if mvis[my * mw + mx] == 0 {
                        continue;
                    }
                }

                let mut rgb = if let Some(ref lut) = lut_1ch {
                    let s = read_pixel_component(data, roff, ix, bpc);
                    if let Some(ck) = &color_key_mask {
                        if s >= ck[0].0 && s <= ck[0].1 {
                            continue;
                        }
                    }
                    lut[(s as usize).min(255)]
                } else if fast_rgb8_src && color_key_mask.is_none() {
                    let off = roff + ix * 3;
                    [
                        data.get(off).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                        data.get(off + 1).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                        data.get(off + 2).copied().unwrap_or(0) as f32 * (1.0 / 255.0),
                    ]
                } else {
                    for c in 0..ncomp.min(8) {
                        let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                        raw_comp[c] = s;
                        let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                        comp_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                    }
                    if let Some(ck) = &color_key_mask {
                        if (0..ncomp.min(8)).all(|c| raw_comp[c] >= ck[c].0 && raw_comp[c] <= ck[c].1) {
                            continue;
                        }
                    }
                    cs.to_rgb(&comp_vals[..ncomp.min(8)])
                };

                let mut pix_alpha = fill_alpha;
                let mut sm_a = 1.0f32;
                if let Some((sw, sh, ref sa)) = img_smask {
                    let sx = ((u * sw as f64).floor() as usize).min(sw - 1);
                    let sy = (((1.0 - v) * sh as f64).floor() as usize).min(sh - 1);
                    sm_a = sa[sy * sw + sx] as f32 * (1.0 / 255.0);
                    pix_alpha *= sm_a;
                }
                if let Some(m) = img_matte {
                    if sm_a > 1e-4 {
                        rgb[0] = ((rgb[0] - m[0]) / sm_a + m[0]).clamp(0.0, 1.0);
                        rgb[1] = ((rgb[1] - m[1]) / sm_a + m[1]).clamp(0.0, 1.0);
                        rgb[2] = ((rgb[2] - m[2]) / sm_a + m[2]).clamp(0.0, 1.0);
                    }
                }
                self.surface.composite_pixel(
                    srow + px,
                    rgb,
                    clip_a,
                    pix_alpha,
                    mode,
                    smask_ref.as_deref(),
                );
            }
        }
        if let Some(pat_name) = mask_pat_name {
            let cmask = crate::render::raster::CoverageMask {
                x0,
                y0,
                x1,
                y1,
                cov: pat_cov,
            };
            let _ = crate::render::pattern::paint_pattern(
                self, &pat_name, resources, &cmask, fill_alpha, false,
            );
        }
    }
}

#[inline]
fn read_pixel_component(data: &[u8], row_off: usize, comp_idx: usize, bpc: usize) -> u32 {
    match bpc {
        8 => data.get(row_off + comp_idx).copied().unwrap_or(0) as u32,
        1 => {
            let byte = data.get(row_off + (comp_idx >> 3)).copied().unwrap_or(0);
            ((byte >> (7 - (comp_idx & 7))) & 1) as u32
        }
        2 => {
            let byte = data.get(row_off + (comp_idx >> 2)).copied().unwrap_or(0);
            ((byte >> (6 - 2 * (comp_idx & 3))) & 3) as u32
        }
        4 => {
            let byte = data.get(row_off + (comp_idx >> 1)).copied().unwrap_or(0);
            if (comp_idx & 1) == 0 {
                (byte >> 4) as u32
            } else {
                (byte & 0x0f) as u32
            }
        }
        16 => {
            let off = row_off + comp_idx * 2;
            let hi = data.get(off).copied().unwrap_or(0) as u32;
            let lo = data.get(off + 1).copied().unwrap_or(0) as u32;
            (hi << 8) | lo
        }
        _ => 0,
    }
}

#[inline]
fn num(args: &[PdfObj], idx: usize, def: f64) -> f64 {
    args.get(idx).and_then(|o| o.as_f64()).unwrap_or(def)
}

fn next_content_token<'a>(lex: &mut Lexer<'a>) -> Option<ContentToken<'a>> {
    lex.skip_ws_and_comments();
    let b = lex.peek()?;
    match b {
        b'/' => lex.read_name().ok().map(|n| ContentToken::Obj(PdfObj::Name(n))),
        b'(' => lex
            .read_literal_string()
            .ok()
            .map(|s| ContentToken::Obj(PdfObj::Str(s))),
        b'<' => {
            if lex.pos + 1 < lex.data.len() && lex.data[lex.pos + 1] == b'<' {
                lex.parse_obj().ok().map(ContentToken::Obj)
            } else {
                lex.read_hex_string()
                    .ok()
                    .map(|s| ContentToken::Obj(PdfObj::Str(s)))
            }
        }
        b'[' => lex.parse_obj().ok().map(ContentToken::Obj),
        b']' | b'>' | b')' | b'{' | b'}' => {
            lex.pos += 1;
            next_content_token(lex)
        }
        _ => {
            let word = lex.read_word();
            if word.is_empty() {
                lex.pos += 1;
                return next_content_token(lex);
            }
            if word == b"BI" {
                return Some(read_inline_image(lex));
            }
            match word {
                b"true" => return Some(ContentToken::Obj(PdfObj::Bool(true))),
                b"false" => return Some(ContentToken::Obj(PdfObj::Bool(false))),
                b"null" => return Some(ContentToken::Obj(PdfObj::Null)),
                _ => {}
            }
            if let Some(i) = parse_i64_strict(word) {
                return Some(ContentToken::Obj(PdfObj::Int(i)));
            }
            if let Some(f) = parse_f64_pdf(word) {
                return Some(ContentToken::Obj(PdfObj::Real(f)));
            }
            Some(ContentToken::Op(word))
        }
    }
}

fn read_inline_image<'a>(lex: &mut Lexer<'a>) -> ContentToken<'a> {
    let mut dict = Vec::new();
    loop {
        lex.skip_ws_and_comments();
        if lex.is_eof() {
            break;
        }
        let saved = lex.pos;
        if lex.peek() == Some(b'/') {
            let Ok(k) = lex.read_name() else { break };
            lex.skip_ws_and_comments();
            let Ok(v) = lex.parse_obj() else { break };
            dict.push((k, v));
        } else {
            let w = lex.read_word();
            if w == b"ID" {
                // Exactly one whitespace byte separates ID from image data
                if lex.pos < lex.data.len() {
                    if lex.data[lex.pos] == b'\r' && lex.pos + 1 < lex.data.len() && lex.data[lex.pos + 1] == b'\n' {
                        lex.pos += 2;
                    } else if is_whitespace(lex.data[lex.pos]) {
                        lex.pos += 1;
                    }
                }
                break;
            }
            if lex.pos == saved {
                lex.pos += 1;
            }
        }
    }

    let start = lex.pos;
    let data = lex.data;
    let len = data.len();

    // Structural length / EOD-aware inline image scanner (`A2-ALTO-12` & `A2-ALTO-13`):
    // 1) Respect explicit `/L` or `/Length`, or exact raw byte size when unfiltered!
    // 2) For `/ASCII85Decode` (`A85`) and `/ASCIIHexDecode` (`AHx`), jump past EOD (`~>` / `>`) first
    //    and allow `~>EI` / `>EI` without mandatory whitespace before `EI`!
    let filter_obj = dict_get(&dict, b"F").or_else(|| dict_get(&dict, b"Filter"));
    let first_filter = filter_obj.and_then(|f| match f {
        PdfObj::Name(n) => Some(n.as_slice()),
        PdfObj::Array(a) => a.first().and_then(|x| x.as_name()),
        _ => None,
    });
    let is_a85 = matches!(first_filter, Some(b"A85" | b"ASCII85Decode"));
    let is_ahx = matches!(first_filter, Some(b"AHx" | b"ASCIIHexDecode"));
    let is_flate = matches!(first_filter, Some(b"Fl" | b"FlateDecode"));

    let mut min_scan_pos = start;
    if let Some(expl_len) = dict_get(&dict, b"L")
        .or_else(|| dict_get(&dict, b"Length"))
        .and_then(|o| o.as_i64())
        .filter(|&v| v > 0)
    {
        min_scan_pos = start.saturating_add(expl_len as usize).min(len);
    } else if filter_obj.is_none() {
        // Unfiltered inline image: compute exact byte length `h * ((w * ncomp * bpc + 7) / 8)`!
        let iw = dict_get(&dict, b"W")
            .or_else(|| dict_get(&dict, b"Width"))
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        let ih = dict_get(&dict, b"H")
            .or_else(|| dict_get(&dict, b"Height"))
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        let is_im = dict_get(&dict, b"IM")
            .or_else(|| dict_get(&dict, b"ImageMask"))
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let bpc = dict_get(&dict, b"BPC")
            .or_else(|| dict_get(&dict, b"BitsPerComponent"))
            .and_then(|o| o.as_i64())
            .unwrap_or(if is_im { 1 } else { 8 });
        let ncomp_opt: Option<usize> = if is_im {
            Some(1)
        } else {
            dict_get(&dict, b"CS")
                .or_else(|| dict_get(&dict, b"ColorSpace"))
                .and_then(|cs| match cs {
                    PdfObj::Name(n) => match n.as_slice() {
                        b"G" | b"DeviceGray" => Some(1),
                        b"RGB" | b"DeviceRGB" => Some(3),
                        b"CMYK" | b"DeviceCMYK" => Some(4),
                        _ => None,
                    },
                    PdfObj::Array(a) => match a.first().and_then(|x| x.as_name()) {
                        Some(b"I" | b"Indexed" | b"CalGray" | b"Separation") => Some(1),
                        Some(b"CalRGB" | b"Lab") => Some(3),
                        _ => None,
                    },
                    _ => None,
                })
        };
        if iw > 0 && ih > 0 && bpc > 0 {
            if let Some(nc) = ncomp_opt {
                let row_bytes = ((iw as usize).saturating_mul(nc).saturating_mul(bpc as usize) + 7) / 8;
                let exact = (ih as usize).saturating_mul(row_bytes);
                if start.saturating_add(exact) <= len {
                    min_scan_pos = start + exact;
                }
            }
        }
    } else if is_a85 {
        let mut q = start;
        while q + 2 <= len {
            if data[q] == b'~' && data[q + 1] == b'>' {
                min_scan_pos = q + 2;
                break;
            }
            q += 1;
        }
    } else if is_ahx {
        let mut q = start;
        while q < len {
            if data[q] == b'>' {
                min_scan_pos = q + 1;
                break;
            }
            q += 1;
        }
    } else if is_flate {
        if let Some(zlen) = crate::filter::flate::zlib_compressed_stream_len(&data[start..]) {
            min_scan_pos = start.saturating_add(zlen).min(len);
        }
    }

    let mut end = len;
    let mut p = min_scan_pos;
    while p + 2 <= len {
        let prev_ok = p == start
            || (min_scan_pos > start && p == min_scan_pos)
            || is_whitespace(data[p - 1])
            || (is_ahx && data[p - 1] == b'>')
            || (is_a85 && p >= start + 2 && data[p - 2] == b'~' && data[p - 1] == b'>');
        let next_ok = p + 2 == len || is_whitespace(data[p + 2]) || is_delimiter(data[p + 2]);
        if data[p] == b'E' && data[p + 1] == b'I' && prev_ok && next_ok {
            // Heuristic lookahead for filtered binary streams: reject false-positive `EI` followed by
            // non-ASCII binary garbage (control bytes < 0x09 or > 0x7E) unless immediately at EOF!
            let after = p + 2;
            let looks_valid_after = if after >= len || min_scan_pos > start {
                true
            } else {
                let check_end = (after + 16).min(len);
                data[after..check_end]
                    .iter()
                    .all(|&b| b >= 0x20 && b <= 0x7E || matches!(b, b'\t' | b'\n' | b'\r' | 0x0C))
            };
            if looks_valid_after {
                end = if p > start && is_whitespace(data[p - 1]) {
                    p - 1
                } else {
                    p
                };
                lex.pos = p + 2;
                break;
            }
        }
        p += 1;
    }
    if end == len && p >= len {
        // Fallback: if strict lookahead skipped a genuine `EI`, take first syntactic `EI` from `start`
        let mut q = start;
        while q + 2 <= len {
            let prev_ok = q == start || is_whitespace(data[q - 1]) || data[q - 1] == b'>';
            let next_ok = q + 2 == len || is_whitespace(data[q + 2]) || is_delimiter(data[q + 2]);
            if data[q] == b'E' && data[q + 1] == b'I' && prev_ok && next_ok {
                end = if q > start && is_whitespace(data[q - 1]) { q - 1 } else { q };
                lex.pos = q + 2;
                break;
            }
            q += 1;
        }
    }
    if end == len {
        lex.pos = len;
    }
    ContentToken::InlineImage {
        dict,
        data: data[start..end].to_vec(),
    }
}

/// Zero-clone `/BBox` reader (uses `get_object` `Arc` for indirect arrays -> O(1) on `bbox_repetida`!).
fn read_form_bbox(doc: &Document, st: &PdfStream) -> Option<[f64; 4]> {
    let bb_raw = dict_get(&st.dict, b"BBox")?;
    let arc_holder;
    let bb_ref: &PdfObj = if let Some((n, _)) = bb_raw.as_ref() {
        arc_holder = doc.get_object(n).ok()?;
        &arc_holder
    } else {
        bb_raw
    };
    let arr = bb_ref.as_array()?;
    if arr.len() < 4 {
        return None;
    }
    let x0 = doc.resolve_f64(&arr[0])?;
    let y0 = doc.resolve_f64(&arr[1])?;
    let x1 = doc.resolve_f64(&arr[2])?;
    let y1 = doc.resolve_f64(&arr[3])?;
    Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
}

/// A decoding to prepare ahead of the drawing of an image (see `predecode_invoked_images`).
enum ImageJobKind {
    /// The whole stream through its filters, as `Document::decode_stream` gives it.
    Full { cmyk_inv_mask: Option<u8>, max_out: usize },
    /// A JPEG reduced by `1 << shift` while it is decoded.
    Dct { shift: usize, flate_wrapped: bool, color_transform: Option<i64> },
    /// A JPEG 2000 image at the resolution `hint` asks for (`decode_jpx_image`).
    Jpx { hint: Option<usize>, ncomp: Option<usize>, bpc: Option<usize>, name_colour_space: bool },
    /// A soft mask through its filters.
    MaskFull { bpc: usize },
    /// A soft mask that is a plain JPEG, reduced by `1 << shift`.
    MaskDct { shift: usize },
}

struct ImageJob {
    st: PdfStream,
    /// Second half of the key in `RenderCache::decoded_images`.
    key: u8,
    kind: ImageJobKind,
    w: usize,
    h: usize,
    /// Planned while following a `/gs` soft-mask Form, which earlier passes did not enter.
    from_soft_mask: bool,
    /// Convert DeviceCMYK samples to sRGB while decoding, matching the older multi-image passes.
    convert_cmyk: bool,
}

struct ImagePlan {
    jobs: Vec<ImageJob>,
    seen: std::collections::HashSet<(u32, u8)>,
    forms_seen: std::collections::HashSet<u32>,
    forms_left: usize,
    compressed_bytes: usize,
    pixels: u64,
    soft_mask_depth: usize,
}

impl Default for ImagePlan {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            seen: std::collections::HashSet::new(),
            forms_seen: std::collections::HashSet::new(),
            forms_left: 48,
            compressed_bytes: 0,
            pixels: 0,
            soft_mask_depth: 0,
        }
    }
}

impl ImagePlan {
    /// Adds a job unless it would take the plan over its budget of compressed bytes or pixels.
    fn push(&mut self, mut job: ImageJob, pixels: u64) {
        if self.jobs.len() >= 48
            || self.compressed_bytes.saturating_add(job.st.data_len) > 24 * 1024 * 1024
            || self.pixels.saturating_add(pixels) > 48_000_000
        {
            return;
        }
        job.from_soft_mask = self.soft_mask_depth > 0;
        self.compressed_bytes += job.st.data_len;
        self.pixels += pixels;
        self.seen.insert((job.st.obj_num, job.key));
        self.jobs.push(job);
    }

    /// A later direct `Do` of an image first seen inside a soft mask is an ordinary image again.
    fn mark_direct(&mut self, obj_num: u32, key: u8) {
        if self.soft_mask_depth > 0 {
            return;
        }
        if let Some(job) = self.jobs.iter_mut().find(|j| j.st.obj_num == obj_num && j.key == key) {
            job.from_soft_mask = false;
        }
    }
}

fn read_form_matrix_opt(doc: &Document, st: &PdfStream) -> Option<Matrix> {
    let m_raw = dict_get(&st.dict, b"Matrix")?;
    let arc_holder;
    let m_ref: &PdfObj = if let Some((n, _)) = m_raw.as_ref() {
        arc_holder = doc.get_object(n).ok()?;
        &arc_holder
    } else {
        m_raw
    };
    let arr = m_ref.as_array()?;
    if arr.len() < 6 {
        return None;
    }
    Some(Matrix([
        doc.resolve_f64(&arr[0]).unwrap_or(1.0),
        doc.resolve_f64(&arr[1]).unwrap_or(0.0),
        doc.resolve_f64(&arr[2]).unwrap_or(0.0),
        doc.resolve_f64(&arr[3]).unwrap_or(1.0),
        doc.resolve_f64(&arr[4]).unwrap_or(0.0),
        doc.resolve_f64(&arr[5]).unwrap_or(0.0),
    ]))
}

fn read_form_matrix(doc: &Document, st: &PdfStream) -> Matrix {
    read_form_matrix_opt(doc, st).unwrap_or(Matrix::IDENTITY)
}

/// Cycle-safe bounded check whether a page (its `/Resources`, deep non-isolated `/XObject` Forms,
/// `/Pattern`s, Type 3 `/Font`s, `/Annots`, or `/Page /Group /K true`) may use any non-Normal/non-Multiply
/// `/BM` blend mode (`A3-ALTO-04`). When true, the page group starts transparent (`alpha=0`) per ISO §11.4.7.
fn page_may_use_non_normal_blend(doc: &Document, res: &PdfObj, page_dict: &PdfObj) -> bool {
    if let Some(grp) = page_dict
        .dict_get(b"Group")
        .and_then(|o| doc.resolve_arc(o).ok())
    {
        if grp
            .dict_get(b"K")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_bool())
            .unwrap_or(false)
        {
            return true;
        }
    }
    let mut visited = std::collections::HashSet::new();
    let mut budget = 512usize;
    if res_may_use_non_normal_blend(doc, res, 0, &mut visited, &mut budget) {
        return true;
    }
    if let Some(annots_raw) = page_dict.dict_get(b"Annots") {
        if let Ok(annots_obj) = doc.resolve_arc(annots_raw) {
            if let Some(arr) = annots_obj.as_array() {
                for item in arr.iter().take(64) {
                    if budget == 0 {
                        break;
                    }
                    let Ok(annot) = doc.resolve_arc(item) else { continue };
                    if let Some(ap_raw) = annot.dict_get(b"AP") {
                        if let Ok(ap) = doc.resolve_arc(ap_raw) {
                            if let Some(n_raw) = ap.dict_get(b"N") {
                                if let Ok(n_obj) = doc.resolve_arc(n_raw) {
                                    if let Some(st) = n_obj.as_stream() {
                                        if let Some(fres) = dict_get(&st.dict, b"Resources") {
                                            if res_may_use_non_normal_blend(doc, fres, 1, &mut visited, &mut budget) {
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
    }
    false
}

fn res_may_use_non_normal_blend(
    doc: &Document,
    res: &PdfObj,
    depth: usize,
    visited: &mut std::collections::HashSet<u32>,
    budget: &mut usize,
) -> bool {
    if depth > 16 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let res_arc;
    let res_ref: &PdfObj = if let Some((n, _)) = res.as_ref() {
        if !visited.insert(n) {
            return false;
        }
        match doc.get_object(n) {
            Ok(a) => {
                res_arc = a;
                &res_arc
            }
            Err(_) => return false,
        }
    } else {
        res
    };
    if let Some(eg_raw) = res_ref.dict_get(b"ExtGState") {
        let eg_arc;
        let eg_ref: Option<&PdfObj> = if let Some((n, _)) = eg_raw.as_ref() {
            match doc.get_object(n) {
                Ok(a) => {
                    eg_arc = a;
                    Some(&eg_arc)
                }
                Err(_) => None,
            }
        } else {
            Some(eg_raw)
        };
        if let Some(entries) = eg_ref.and_then(|o| o.as_dict()) {
            for (_, v) in entries.iter().take(256) {
                let gs_arc;
                let gs_ref: Option<&PdfObj> = if let Some((n, _)) = v.as_ref() {
                    match doc.get_object(n) {
                        Ok(a) => {
                            gs_arc = a;
                            Some(&gs_arc)
                        }
                        Err(_) => None,
                    }
                } else {
                    Some(v)
                };
                if let Some(bm_raw) = gs_ref.and_then(|g| g.dict_get(b"BM")) {
                    if let Ok(bm_obj) = doc.resolve(bm_raw) {
                        let mode = match &bm_obj {
                            PdfObj::Name(n) => BlendMode::from_name(n),
                            PdfObj::Array(a) => a
                                .iter()
                                .filter_map(|it| doc.resolve(it).ok())
                                .filter_map(|it| it.as_name().and_then(BlendMode::from_name_opt))
                                .next()
                                .unwrap_or(BlendMode::Normal),
                            _ => BlendMode::Normal,
                        };
                        if mode != BlendMode::Normal && mode != BlendMode::Multiply {
                            return true;
                        }
                    }
                }
            }
        }
    }
    if let Some(xo_raw) = res_ref.dict_get(b"XObject") {
        if let Ok(xo_obj) = doc.resolve_arc(xo_raw) {
            if let Some(entries) = xo_obj.as_dict() {
                for (_, v) in entries.iter().take(128) {
                    if *budget == 0 {
                        break;
                    }
                    if let Some((n, _)) = v.as_ref() {
                        if !visited.insert(n) {
                            continue;
                        }
                    }
                    let Ok(f_obj) = doc.resolve_arc(v) else { continue };
                    if let Some(st) = f_obj.as_stream() {
                        if dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) != Some(b"Form")
                        {
                            continue;
                        }
                        let is_isolated = dict_get(&st.dict, b"Group")
                            .and_then(|o| doc.resolve_arc(o).ok())
                            .and_then(|g| g.dict_get(b"I").and_then(|b| b.as_bool()))
                            .unwrap_or(false);
                        if is_isolated {
                            continue;
                        }
                        if let Some(fres) = dict_get(&st.dict, b"Resources") {
                            if res_may_use_non_normal_blend(doc, fres, depth + 1, visited, budget) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(pat_raw) = res_ref.dict_get(b"Pattern") {
        if let Ok(pat_obj) = doc.resolve_arc(pat_raw) {
            if let Some(entries) = pat_obj.as_dict() {
                for (_, v) in entries.iter().take(64) {
                    if *budget == 0 {
                        break;
                    }
                    if let Some((n, _)) = v.as_ref() {
                        if !visited.insert(n) {
                            continue;
                        }
                    }
                    let Ok(p_obj) = doc.resolve_arc(v) else { continue };
                    if let Some(st) = p_obj.as_stream() {
                        if let Some(pres) = dict_get(&st.dict, b"Resources") {
                            if res_may_use_non_normal_blend(doc, pres, depth + 1, visited, budget) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(fnt_raw) = res_ref.dict_get(b"Font") {
        if let Ok(fnt_obj) = doc.resolve_arc(fnt_raw) {
            if let Some(entries) = fnt_obj.as_dict() {
                for (_, v) in entries.iter().take(64) {
                    if *budget == 0 {
                        break;
                    }
                    if let Some((n, _)) = v.as_ref() {
                        if !visited.insert(n) {
                            continue;
                        }
                    }
                    let Ok(fo) = doc.resolve_arc(v) else { continue };
                    if fo.dict_get(b"Subtype").and_then(|o| o.as_name()) == Some(b"Type3") {
                        if let Some(fres) = fo.dict_get(b"Resources") {
                            if res_may_use_non_normal_blend(doc, fres, depth + 1, visited, budget) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Conservative check that a leaf non-isolated knockout Transparency Group (`K=true, I=false`)
/// contains ONLY 100% opaque Normal-blend primitives (no XObjects, no Patterns, no Shadings, and
/// every `/ExtGState` has `ca=CA=1`, `BM=Normal`, `SMask=None`), making direct painting onto the
/// parent canvas algebraically exact with zero 445 MB group-surface allocation (ISO 32000-1 §11.4.6).
fn form_resources_opaque_normal_leaf(doc: &Document, st: &PdfStream, parent_res: &PdfObj) -> bool {
    let res_owned;
    let res: &PdfObj = match dict_get(&st.dict, b"Resources") {
        Some(r) => match doc.resolve_arc(r) {
            Ok(o) => {
                res_owned = o;
                &res_owned
            }
            Err(_) => return false,
        },
        None => parent_res,
    };
    for key in [b"XObject".as_slice(), b"Pattern".as_slice(), b"Shading".as_slice()] {
        if let Some(raw) = res.dict_get(key) {
            if let Ok(obj) = doc.resolve_arc(raw) {
                if obj.as_dict().map_or(true, |d| !d.is_empty()) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    if let Some(gs_raw) = res.dict_get(b"ExtGState") {
        let Ok(gs_dict) = doc.resolve_arc(gs_raw) else {
            return false;
        };
        if let Some(entries) = gs_dict.as_dict() {
            for (_, v) in entries {
                let Ok(g) = doc.resolve_arc(v) else {
                    return false;
                };
                if let Some(ca) = g.dict_get(b"ca").and_then(|o| doc.resolve_f64(o)) {
                    if ca < 0.9999 {
                        return false;
                    }
                }
                if let Some(ca) = g.dict_get(b"CA").and_then(|o| doc.resolve_f64(o)) {
                    if ca < 0.9999 {
                        return false;
                    }
                }
                if let Some(bm_raw) = g.dict_get(b"BM") {
                    let Ok(bm_obj) = doc.resolve_arc(bm_raw) else {
                        return false;
                    };
                    let is_normal = match &*bm_obj {
                        PdfObj::Name(n) => n == b"Normal" || n == b"Compatible",
                        PdfObj::Array(arr) => arr
                            .iter()
                            .filter_map(|it| doc.resolve_arc(it).ok())
                            .filter_map(|it| it.as_name().and_then(BlendMode::from_name_opt))
                            .next()
                            .map_or(true, |m| m == BlendMode::Normal),
                        _ => true,
                    };
                    if !is_normal {
                        return false;
                    }
                }
                if let Some(sm_raw) = g.dict_get(b"SMask") {
                    let Ok(sm_obj) = doc.resolve_arc(sm_raw) else {
                        return false;
                    };
                    if !sm_obj.is_null() && sm_obj.as_name() != Some(b"None") {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Conservative check that an isolated Transparency Group Form XObject only uses `BlendMode::Normal`
/// (and no nested non-isolated/knockout groups), making Porter-Duff `SrcOver` associativity exact
/// so the group surface can be elided with zero allocation (ISO 32000-1 §11.4.4–§11.4.5).
/// Strictly bounded by `budget` and `visited` so deep/wide Form DAGs fail conservatively in O(1).
fn form_resources_normal_blend_only(
    doc: &Document,
    st: &PdfStream,
    parent_res: &PdfObj,
    depth: usize,
    visited: &mut std::collections::HashSet<u32>,
    budget: &mut usize,
) -> bool {
    if depth >= 4 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    if st.obj_num != 0 && !visited.insert(st.obj_num) {
        return true;
    }
    let res_owned;
    let res: &PdfObj = match dict_get(&st.dict, b"Resources") {
        Some(r) => match doc.resolve_arc(r) {
            Ok(o) => {
                res_owned = o;
                &res_owned
            }
            Err(_) => return false,
        },
        None => parent_res,
    };
    if let Some(gs_raw) = res.dict_get(b"ExtGState") {
        let Ok(gs_dict) = doc.resolve_arc(gs_raw) else {
            return false;
        };
        if let Some(entries) = gs_dict.as_dict() {
            for (_, v) in entries {
                if *budget == 0 {
                    return false;
                }
                *budget -= 1;
                let Ok(g) = doc.resolve_arc(v) else {
                    return false;
                };
                if let Some(bm_raw) = g.dict_get(b"BM") {
                    let Ok(bm_obj) = doc.resolve_arc(bm_raw) else {
                        return false;
                    };
                    let is_normal = match &*bm_obj {
                        PdfObj::Name(n) => n == b"Normal" || n == b"Compatible",
                        PdfObj::Array(arr) => arr
                            .first()
                            .and_then(|o| o.as_name())
                            .map_or(false, |n| n == b"Normal" || n == b"Compatible"),
                        _ => false,
                    };
                    if !is_normal {
                        return false;
                    }
                }
                if let Some(sm_raw) = g.dict_get(b"SMask") {
                    if let Ok(sm) = doc.resolve_arc(sm_raw) {
                        if sm.as_name() != Some(b"None") && !matches!(&*sm, PdfObj::Null) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    if let Some(xo_raw) = res.dict_get(b"XObject") {
        let Ok(xo_dict) = doc.resolve_arc(xo_raw) else {
            return false;
        };
        if let Some(entries) = xo_dict.as_dict() {
            for (_, v) in entries {
                if *budget == 0 {
                    return false;
                }
                *budget -= 1;
                let Ok(xobj) = doc.resolve_arc(v) else {
                    return false;
                };
                if let Some(sub_st) = xobj.as_stream() {
                    if dict_get(&sub_st.dict, b"Subtype").and_then(|o| o.as_name()) == Some(b"Form")
                    {
                        if let Some(g_raw) = dict_get(&sub_st.dict, b"Group") {
                            if let Ok(g) = doc.resolve_arc(g_raw) {
                                if g.dict_get(b"S").and_then(|o| o.as_name())
                                    == Some(b"Transparency")
                                {
                                    let sub_iso =
                                        g.dict_get(b"I").and_then(|o| o.as_bool()).unwrap_or(false);
                                    let sub_ko =
                                        g.dict_get(b"K").and_then(|o| o.as_bool()).unwrap_or(false);
                                    if !sub_iso || sub_ko {
                                        return false;
                                    }
                                }
                            }
                        }
                        if !form_resources_normal_blend_only(
                            doc,
                            sub_st,
                            res,
                            depth + 1,
                            visited,
                            budget,
                        ) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Structural check for true multi-level recursive Form XObject DAGs (`Form -> Form -> Form`,
/// e.g. `fractal`, `infinito`, or self-referencing/multi-child Form hierarchies).
/// Flat or 1-level isolated transparency groups return `false` so they render at exact 1× device
/// resolution instead of paying 3.7× (2048–4096px) mipmap pyramid overhead!
/// Split points of a plain Form's content into single-object layers: `(end offset, is stroke)` after
/// each painting operator. `None` unless the content is only path construction, clipping, colour,
/// line-style and `q`/`Q`/`cm` state, a few fills, strokes and shadings, and graphics state
/// dictionaries that leave the transparency parameters alone (so every object is composited with
/// the alpha constants, blend mode and soft mask in force when the Form is invoked).
fn plain_form_layer_cuts(doc: &Document, body: &[u8], resources: &PdfObj) -> Option<Vec<(usize, bool)>> {
    const MAX_LAYERS: usize = 8;
    let mut cuts = Vec::new();
    let mut lex = Lexer::new(body, 0);
    let mut last_name: Option<Vec<u8>> = None;
    while let Some(tok) = next_content_token(&mut lex) {
        match tok {
            ContentToken::Obj(PdfObj::Name(n)) => last_name = Some(n),
            ContentToken::Obj(_) => {}
            ContentToken::InlineImage { .. } => return None,
            ContentToken::Op(op) => {
                match op {
                    b"q" | b"Q" | b"cm" | b"w" | b"J" | b"j" | b"M" | b"d" | b"ri" | b"i" | b"g" | b"G"
                    | b"rg" | b"RG" | b"k" | b"K" | b"cs" | b"CS" | b"sc" | b"SC" | b"m" | b"l" | b"c"
                    | b"v" | b"y" | b"h" | b"re" | b"W" | b"W*" | b"n" | b"BMC" | b"BDC" | b"EMC" | b"MP"
                    | b"DP" | b"BX" | b"EX" => {}
                    // Pattern colours would need the Form's own pattern space: not handled here.
                    b"scn" | b"SCN" => {
                        if last_name.is_some() {
                            return None;
                        }
                    }
                    b"gs" => {
                        let name = last_name.as_deref()?;
                        let gs = resources
                            .dict_get(b"ExtGState")
                            .and_then(|d| doc.resolve(d).ok())
                            .and_then(|d| d.dict_get(name).and_then(|o| doc.resolve(o).ok()))?;
                        let neutral = |key: &[u8]| match gs.dict_get(key).and_then(|o| doc.resolve(o).ok()) {
                            None => true,
                            Some(v) => match key {
                                b"ca" | b"CA" => v.as_f64().map_or(false, |a| a >= 1.0),
                                b"BM" => v.as_name() == Some(b"Normal") || v.as_name() == Some(b"Compatible"),
                                b"SMask" => v.as_name() == Some(b"None"),
                                b"AIS" => v.as_bool() == Some(false),
                                _ => false,
                            },
                        };
                        if ![&b"ca"[..], b"CA", b"BM", b"SMask", b"Font", b"TR", b"TR2", b"AIS"]
                            .iter()
                            .all(|k| neutral(k))
                        {
                            return None;
                        }
                    }
                    b"f" | b"F" | b"f*" | b"sh" => cuts.push((lex.pos, false)),
                    b"S" | b"s" => cuts.push((lex.pos, true)),
                    _ => return None,
                }
                last_name = None;
                if cuts.len() > MAX_LAYERS {
                    return None;
                }
            }
        }
    }
    if cuts.is_empty() {
        None
    } else {
        Some(cuts)
    }
}

fn count_form_do_ops(doc: &Document, st: &crate::pdf::object::PdfStream) -> usize {
    if st.data_len > 256 * 1024 {
        return 2;
    }
    let Ok(body) = doc.decode_stream(st, 512 * 1024) else {
        return 0;
    };
    let mut lex = Lexer::new(&body, 0);
    let mut count = 0usize;
    while let Some(tok) = next_content_token(&mut lex) {
        if matches!(tok, ContentToken::Op(b"Do")) {
            count += 1;
            if count >= 2 {
                return count;
            }
        }
    }
    count
}

fn is_form_multilevel_dag(doc: &Document, st: &crate::pdf::object::PdfStream) -> bool {
    let Some(xo_dict) = dict_get(&st.dict, b"Resources")
        .and_then(|r| doc.resolve(r).ok())
        .and_then(|r| r.dict_get(b"XObject").and_then(|x| doc.resolve(x).ok()))
    else {
        return false;
    };
    let Some(entries) = xo_dict.as_dict() else {
        return false;
    };
    let parent_branches = count_form_do_ops(doc, st) >= 2;
    for (_, v) in entries.iter().take(16) {
        let Ok(obj) = doc.resolve(v) else { continue };
        let Some(child) = obj.as_stream() else { continue };
        if dict_get(&child.dict, b"Subtype").and_then(|o| o.as_name()) != Some(b"Form") {
            continue;
        }
        if child.obj_num != 0 && child.obj_num == st.obj_num {
            return true;
        }
        // Does `child` ITSELF declare nested `/Subtype /Form` XObjects (depth >= 2)
        // AND is at least one level a true branching DAG (>= 2 `Do` ops, not a 1-child chain)?
        if let Some(sub_xo) = dict_get(&child.dict, b"Resources")
            .and_then(|r| doc.resolve(r).ok())
            .and_then(|r| r.dict_get(b"XObject").and_then(|x| doc.resolve(x).ok()))
        {
            if let Some(sub_entries) = sub_xo.as_dict() {
                let has_grandchild_form = sub_entries.iter().take(16).any(|(_, sv)| {
                    doc.resolve(sv)
                        .ok()
                        .and_then(|o| o.as_stream().cloned())
                        .and_then(|gs| {
                            dict_get(&gs.dict, b"Subtype")
                                .and_then(|n| n.as_name())
                                .map(|n| n == b"Form")
                        })
                        .unwrap_or(false)
                });
                if has_grandchild_form && (parent_branches || count_form_do_ops(doc, child) >= 2) {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolve the `/DecodeParms` dictionary belonging specifically to the `/FlateDecode` filter
/// (handles multi-filter pipelines like `/Filter [/ASCII85Decode /FlateDecode]` with
/// `/DecodeParms [null << /Predictor 12 ... >>]`).
fn flate_decode_parms(doc: &Document, dict: &[(Vec<u8>, PdfObj)]) -> Option<PdfObj> {
    let dp_raw = dict_get(dict, b"DecodeParms")?;
    let dp = doc.resolve(dp_raw).ok()?;
    match dp {
        PdfObj::Dict(_) => Some(dp),
        PdfObj::Array(arr) => {
            if let Some(f_raw) = dict_get(dict, b"Filter") {
                if let Ok(PdfObj::Array(filters)) = doc.resolve(f_raw) {
                    for (idx, f) in filters.iter().enumerate() {
                        if let Ok(fo) = doc.resolve(f) {
                            if matches!(fo.as_name(), Some(b"FlateDecode" | b"Fl")) {
                                if let Some(entry) = arr.get(idx) {
                                    if let Ok(d @ PdfObj::Dict(_)) = doc.resolve(entry) {
                                        return Some(d);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Fallback: return first non-null dictionary entry
            for entry in &arr {
                if let Ok(d @ PdfObj::Dict(_)) = doc.resolve(entry) {
                    return Some(d);
                }
            }
            None
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_cached_form(
    dst: &mut Surface,
    src: &CachedFormSurface,
    total_ctm: Matrix,
    opacity: f32,
    mode: BlendMode,
    clip: Option<&ClipMask>,
    smask: Option<&SoftMask>,
    is_top_level: bool,
) {
    let bb = src.bbox;
    let bw_pt = (bb[2] - bb[0]).max(1e-6);
    let bh_pt = (bb[3] - bb[1]).max(1e-6);
    let corners = [
        total_ctm.transform(bb[0], bb[1]),
        total_ctm.transform(bb[2], bb[1]),
        total_ctm.transform(bb[2], bb[3]),
        total_ctm.transform(bb[0], bb[3]),
    ];
    let min_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

    let cb = match clip {
        Some(c) => c.bbox,
        None => [0, 0, dst.width, dst.height],
    };
    let x0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
    let x1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
    let y0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
    let y1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let Some(inv) = total_ctm.invert() else {
        return;
    };
    let dw = dst.width;
    let sw = src.width;
    let sh = src.height;
    let base_du_dx = inv.0[0] * (sw as f64 / bw_pt);
    let base_dv_dx = -inv.0[1] * (sh as f64 / bh_pt);
    let base_du_dy = inv.0[2] * (sw as f64 / bw_pt);
    let base_dv_dy = -inv.0[3] * (sh as f64 / bh_pt);
    let base_tpp = base_du_dx.hypot(base_dv_dx).max(base_du_dy.hypot(base_dv_dy));
    // Nested Form-to-Form blits sample unaveraged point texels (`ns == 1`);
    // top-level blits onto the 1x output page average `ns x ns` point samples only at the end!
    let ns: usize = if is_top_level {
        if base_tpp >= 14.0 {
            24
        } else if base_tpp >= 6.0 {
            8
        } else if base_tpp > 1.15 {
            4
        } else {
            1
        }
    } else {
        1
    };
    let inv_bw = sw as f64 / bw_pt;
    let inv_bh = sh as f64 / bh_pt;
    let inv_ns = 1.0 / ns as f64;
    let inv_n2 = 1.0f32 / (ns * ns) as f32;
    let src_px = &src.pixels;
    const INV65535: f32 = 1.0 / 65535.0;

    dst.ensure_bg();
    if mode != BlendMode::Normal || !dst.isolated || dst.knockout || opacity < 0.04 {
        dst.promote_to_f32();
    }

    let sample_point = |fx_px: f64, fy_px: f64| -> Option<([f32; 3], f32)> {
        let (fx, fy) = inv.transform(fx_px, fy_px);
        if fx < bb[0] || fx >= bb[2] || fy < bb[1] || fy >= bb[3] {
            return None;
        }
        let ix = (((fx - bb[0]) * inv_bw) as usize).min(sw - 1);
        let iy = (((bb[3] - fy) * inv_bh) as usize).min(sh - 1);
        let p = src_px[iy * sw + ix];
        if p[3] == 0 {
            return None;
        }
        Some((
            [
                p[0] as f32 * INV65535,
                p[1] as f32 * INV65535,
                p[2] as f32 * INV65535,
            ],
            p[3] as f32 * INV65535,
        ))
    };

    let sample_pixel = |px: usize, py: usize| -> Option<([f32; 3], f32)> {
        if ns == 1 {
            return sample_point(px as f64 + 0.5, py as f64 + 0.5);
        }
        let mut sum_a = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut sum_g = 0.0f32;
        let mut sum_b = 0.0f32;
        for sy in 0..ns {
            let fy_px = py as f64 + (sy as f64 + 0.5) * inv_ns;
            for sx in 0..ns {
                let fx_px = px as f64 + (sx as f64 + 0.5) * inv_ns;
                if let Some((rgb, a)) = sample_point(fx_px, fy_px) {
                    sum_r += rgb[0] * a;
                    sum_g += rgb[1] * a;
                    sum_b += rgb[2] * a;
                    sum_a += a;
                }
            }
        }
        let a = sum_a * inv_n2;
        if a <= 1e-6 {
            return None;
        }
        let inv_sa = 1.0 / sum_a;
        Some((
            [
                (sum_r * inv_sa).clamp(0.0, 1.0),
                (sum_g * inv_sa).clamp(0.0, 1.0),
                (sum_b * inv_sa).clamp(0.0, 1.0),
            ],
            a.clamp(0.0, 1.0),
        ))
    };

    let area_px = (x1 - x0) * (y1 - y0);
    if area_px >= 16_384 && dst.rgb8.is_some() && dst.isolated && !dst.knockout && mode == BlendMode::Normal {
        // 10-core parallel row-band compositing directly onto RGB8 for cached Form blits!
        if let Some(ref mut rgb8) = dst.rgb8 {
            let bh = y1 - y0;
            let n_threads = crate::pool::num_threads().min(bh.max(1));
            let rows_per = (bh + n_threads - 1) / n_threads;
            let n_bands = (bh + rows_per - 1) / rows_per;
            let dst_ptr = rgb8.as_mut_ptr() as usize;
            crate::pool::parallel_for(n_bands, |tid| {
                let r0 = y0 + tid * rows_per;
                let r1 = (r0 + rows_per).min(y1);
                for py in r0..r1 {
                    let srow = py * dw;
                    for px in x0..x1 {
                        let clip_a = match clip {
                            Some(cl) => cl.alpha_at(px, py),
                            None => 1.0,
                        };
                        if clip_a <= 0.0 {
                            continue;
                        }
                        let sm_a = match smask {
                            Some(sm) => sm.sample(px, py),
                            None => 1.0,
                        };
                        if sm_a <= 0.0 {
                            continue;
                        }
                        let Some((rgb, a)) = sample_pixel(px, py) else {
                            continue;
                        };
                        let a_s = (a * clip_a * opacity * sm_a).clamp(0.0, 1.0);
                        if a_s <= 0.0 {
                            continue;
                        }
                        let off = (srow + px) * 3;
                        let sl = unsafe {
                            std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(off), 3)
                        };
                        blend_rgb8_pixel(sl, rgb[0], rgb[1], rgb[2], a_s);
                    }
                }
            });
            return;
        }
    }
    if area_px >= 16_384
        && dst.rgb8.is_none()
        && dst.isolated
        && !dst.knockout
        && (!dst.premul || mode == BlendMode::Normal)
    {
        // 10-core parallel row-band compositing for large supersampled Form blits (`fractal` & `infinito`!)
        let premul = dst.premul;
        let bh = y1 - y0;
        let n_threads = crate::pool::num_threads();
        let rows_per = (bh + n_threads - 1) / n_threads;
        let n_bands = (bh + rows_per - 1) / rows_per;
        let dst_ptr = dst.pixels.as_mut_ptr() as usize;
        crate::pool::parallel_for(n_bands, |tid| {
            let r0 = y0 + tid * rows_per;
            let r1 = (r0 + rows_per).min(y1);
            let base = dst_ptr as *mut [f32; 4];
            for py in r0..r1 {
                let srow = py * dw;
                for px in x0..x1 {
                    let clip_a = match clip {
                        Some(cl) => cl.alpha_at(px, py),
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let sm_a = match smask {
                        Some(sm) => sm.sample(px, py),
                        None => 1.0,
                    };
                    if sm_a <= 0.0 {
                        continue;
                    }
                    let Some((rgb, a)) = sample_pixel(px, py) else {
                        continue;
                    };
                    let a_s = (a * clip_a * opacity * sm_a).clamp(0.0, 1.0);
                    if a_s <= 0.0 {
                        continue;
                    }
                    unsafe {
                        let d = &mut *base.add(srow + px);
                        if mode == BlendMode::Normal {
                            blend_f32_pixel(d, rgb, a_s, premul);
                        } else {
                            let a_b = d[3];
                            let a_r = a_b + a_s - a_b * a_s;
                            if a_r <= 1e-7 {
                                continue;
                            }
                            let blended = crate::render::blend::blend_rgb(mode, [d[0], d[1], d[2]], rgb);
                            let inv_ar = 1.0 / a_r;
                            let k_b = (1.0 - a_s) * a_b;
                            let k_s = (1.0 - a_b) * a_s;
                            let k_both = a_b * a_s;
                            d[0] = (k_b * d[0] + k_s * rgb[0] + k_both * blended[0]) * inv_ar;
                            d[1] = (k_b * d[1] + k_s * rgb[1] + k_both * blended[1]) * inv_ar;
                            d[2] = (k_b * d[2] + k_s * rgb[2] + k_both * blended[2]) * inv_ar;
                            d[3] = a_r;
                        }
                    }
                }
            }
        });
        return;
    }

    for py in y0..y1 {
        let srow = py * dw;
        for px in x0..x1 {
            let clip_a = match clip {
                Some(cl) => cl.alpha_at(px, py),
                None => 1.0,
            };
            if clip_a <= 0.0 {
                continue;
            }
            let Some((rgb, a)) = sample_pixel(px, py) else {
                continue;
            };
            dst.composite_pixel(srow + px, rgb, a * clip_a, opacity, mode, smask);
        }
    }
}

/// If `path` is a single true topological axis-aligned rectangle (or 4-vertex closed rect) under `ctm`,
/// returns its device-space bounding box `[min_x, min_y, max_x, max_y]`.
/// (`A3-CRIT-02`: rejects bowties, triangles with repeated vertex, open L-shapes, multi-subpath paths, and zero-area paths!)
fn path_as_axis_aligned_rect(path: &Path, ctm: Matrix) -> Option<[f64; 4]> {
    let ops = &path.ops;
    if ops.len() < 4 || ops.len() > 6 {
        return None;
    }
    if ctm.0[1].abs() > 1e-6 || ctm.0[2].abs() > 1e-6 {
        return None;
    }
    let mut pts = [(0.0f64, 0.0f64); 5];
    let mut n_pts = 0usize;
    let mut saw_close = false;
    for (idx, &op) in ops.iter().enumerate() {
        match op {
            PathOp::MoveTo(x, y) => {
                if idx != 0 || saw_close {
                    return None;
                }
                pts[0] = ctm.transform(x, y);
                n_pts = 1;
            }
            PathOp::LineTo(x, y) => {
                if idx == 0 || saw_close || n_pts >= 5 {
                    return None;
                }
                pts[n_pts] = ctm.transform(x, y);
                n_pts += 1;
            }
            PathOp::Close => {
                if idx + 1 != ops.len() {
                    return None;
                }
                saw_close = true;
            }
            _ => return None,
        }
    }
    let quad = if n_pts == 5 {
        if (pts[0].0 - pts[4].0).abs() > 1e-4 || (pts[0].1 - pts[4].1).abs() > 1e-4 {
            return None;
        }
        &pts[..4]
    } else if n_pts == 4 {
        &pts[..4]
    } else {
        return None;
    };
    let (mut min_x, mut min_y, mut max_x, mut max_y) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &(tx, ty) in quad {
        min_x = min_x.min(tx);
        max_x = max_x.max(tx);
        min_y = min_y.min(ty);
        max_y = max_y.max(ty);
    }
    if max_x - min_x <= 1e-5 || max_y - min_y <= 1e-5 {
        return None;
    }
    let mut corner_mask = 0u8;
    let mut prev_horiz: Option<bool> = None;
    for i in 0..4 {
        let (x, y) = quad[i];
        let bx = if (x - min_x).abs() <= 1e-4 {
            0u8
        } else if (x - max_x).abs() <= 1e-4 {
            1u8
        } else {
            return None;
        };
        let by = if (y - min_y).abs() <= 1e-4 {
            0u8
        } else if (y - max_y).abs() <= 1e-4 {
            2u8
        } else {
            return None;
        };
        corner_mask |= 1u8 << (bx | by);
        let (nx, ny) = quad[(i + 1) & 3];
        let horiz = (ny - y).abs() <= 1e-4 && (nx - x).abs() > 1e-5;
        let vert = (nx - x).abs() <= 1e-4 && (ny - y).abs() > 1e-5;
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

/// Fast check: does `path` consist of a single axis-aligned rectangle (or 4-vertex closed rect)
/// whose transformed device bounding box completely contains `bbox`?
fn path_covers_bbox(path: &Path, ctm: Matrix, bbox: [usize; 4]) -> bool {
    let Some([min_x, min_y, max_x, max_y]) = path_as_axis_aligned_rect(path, ctm) else {
        return false;
    };
    min_x <= bbox[0] as f64 + 1e-3
        && min_y <= bbox[1] as f64 + 1e-3
        && max_x >= bbox[2] as f64 - 1e-3
        && max_y >= bbox[3] as f64 - 1e-3
}

/// Direct high-accuracy 4×4 supersampled disk stamper for zero-length round-cap strokes (`helipuerto`!).
#[allow(clippy::too_many_arguments)]
fn stamp_disk_direct(
    surface: &mut Surface,
    cx: f64,
    cy: f64,
    r: f64,
    rgb: [f32; 3],
    opacity: f32,
    mode: BlendMode,
    bbox: [usize; 4],
    clip: Option<&ClipMask>,
    smask: Option<&SoftMask>,
) {
    let x0 = ((cx - r).floor().max(0.0) as usize).max(bbox[0]).min(bbox[2]);
    let x1 = ((cx + r).ceil().max(0.0) as usize).min(bbox[2]);
    let y0 = ((cy - r).floor().max(0.0) as usize).max(bbox[1]).min(bbox[3]);
    let y1 = ((cy + r).ceil().max(0.0) as usize).min(bbox[3]);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let r2 = r * r;
    surface.ensure_bg();
    let premul = surface.premul;
    surface.mark_dirty_rows(y0, y1);
    let w = surface.width;
    let fast_normal = mode == BlendMode::Normal
        && smask.is_none()
        && clip.is_none()
        && surface.isolated
        && !surface.knockout
        && surface.group_shape.is_none()
        && surface.group_alpha.is_none();

    for py in y0..y1 {
        let srow = py * w;
        for px in x0..x1 {
            // Fast inside/outside test using pixel center distance
            let dx_c = (px as f64 + 0.5) - cx;
            let dy_c = (py as f64 + 0.5) - cy;
            let d_c = (dx_c * dx_c + dy_c * dy_c).sqrt();
            let cov = if d_c + 0.7072 <= r {
                1.0f32
            } else if d_c - 0.7072 >= r {
                0.0f32
            } else {
                let fx0 = px as f64;
                let fx1 = fx0 + 1.0;
                let fy0 = py as f64;
                let fy1 = fy0 + 1.0;
                if cx - r >= fx0 && cx + r <= fx1 && cy - r >= fy0 && cy + r <= fy1 {
                    (std::f64::consts::PI * r2) as f32
                } else {
                    let y_lo = fy0.max(cy - r);
                    let y_hi = fy1.min(cy + r);
                    if y_hi <= y_lo {
                        0.0f32
                    } else {
                        // 4-point Gauss-Legendre analytical horizontal chord quadrature over `[y_lo, y_hi]`
                        const X0: f64 = 0.3399810435848563;
                        const W0: f64 = 0.6521451548625461;
                        const X1: f64 = 0.8611363115940526;
                        const W1: f64 = 0.3478548451374538;
                        let y_mid = 0.5 * (y_lo + y_hi);
                        let half = 0.5 * (y_hi - y_lo);
                        let chord = |y: f64| -> f64 {
                            let dy = y - cy;
                            let rem = r2 - dy * dy;
                            if rem <= 0.0 {
                                0.0
                            } else {
                                let dx = rem.sqrt();
                                ((cx + dx).min(fx1) - (cx - dx).max(fx0)).max(0.0)
                            }
                        };
                        let area = half
                            * (W0 * (chord(y_mid - half * X0) + chord(y_mid + half * X0))
                                + W1 * (chord(y_mid - half * X1) + chord(y_mid + half * X1)));
                        (area as f32).clamp(0.0, 1.0)
                    }
                }
            };
            if cov <= 0.0 {
                continue;
            }
            if fast_normal {
                let a_s = (cov * opacity).clamp(0.0, 1.0);
                if let Some(ref mut rgb8) = surface.rgb8 {
                    let off = (srow + px) * 3;
                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                } else {
                    blend_f32_pixel(&mut surface.pixels[srow + px], rgb, a_s, premul);
                }
            } else {
                let mut c = cov;
                if let Some(cl) = clip {
                    c *= cl.alpha_at(px, py);
                    if c <= 0.0 {
                        continue;
                    }
                }
                surface.composite_pixel(srow + px, rgb, c, opacity, mode, smask);
            }
        }
    }
}

/// Find a provably safe top-level cut point right after a path-painting (`f`/`S`) or `ET` operator
/// followed by whitespace or `/` (`A3-CRIT-07`: tracks `BT..ET`, skips `(...)`, `<...>`, `%...`,
/// and verifies we aren't inside an unbalanced multiline string before cutting!).
fn find_safe_paint_cut(data: &[u8], start: usize, limit: usize) -> Option<usize> {
    let mut i = start;
    // Advance to next newline to avoid starting mid-token/comment
    while i < limit && data[i] != b'\n' {
        i += 1;
    }
    if i >= limit {
        return None;
    }
    i += 1;
    let mut saw_paint = false;
    let mut in_bt = false;
    while i < limit {
        let b = data[i];
        match b {
            b'%' => {
                while i < limit && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            }
            b'(' => {
                i += 1;
                let mut depth = 1u32;
                while i < limit && depth > 0 {
                    match data[i] {
                        b'\\' => i += 2,
                        b'(' => { depth += 1; i += 1; }
                        b')' => { depth -= 1; i += 1; }
                        _ => i += 1,
                    }
                }
            }
            b')' => {
                // Saw an unmatched `)` — we started inside a multiline literal string! Reset!
                saw_paint = false;
                in_bt = false;
                i += 1;
            }
            b'<' => {
                i += 1;
                while i < limit && data[i] != b'>' {
                    i += 1;
                }
                if i < limit { i += 1; }
            }
            b'B' if i > start && is_whitespace(data[i - 1]) && i + 2 < limit && data[i + 1] == b'T'
                && (is_whitespace(data[i + 2]) || data[i + 2] == b'/') =>
            {
                in_bt = true;
                i += 2;
            }
            b'E' if i > start && is_whitespace(data[i - 1]) && i + 2 < limit && data[i + 1] == b'T' => {
                let nxt = i + 2;
                if is_whitespace(data[nxt]) || data[nxt] == b'/' {
                    in_bt = false;
                    if saw_paint {
                        return Some(nxt);
                    }
                    saw_paint = true;
                }
                i += 2;
            }
            b'f' | b'S' if !in_bt && i > start && is_whitespace(data[i - 1]) => {
                let nxt = i + 1;
                if nxt < limit && (is_whitespace(data[nxt]) || data[nxt] == b'/') {
                    if saw_paint {
                        return Some(nxt);
                    }
                    saw_paint = true;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

struct SegInfo {
    pure: bool,
    end_fill_cs: Option<ColorSpace>,
    end_fill_color: Option<Vec<f64>>,
    end_stroke_cs: Option<ColorSpace>,
    end_stroke_color: Option<Vec<f64>>,
    end_font: Option<(Vec<u8>, f64)>,
    end_leading: Option<f64>,
}

impl SegInfo {
    fn apply_exit_state(&self, st: &mut GraphicsState) {
        if let Some(ref cs) = self.end_fill_cs {
            st.fill_color = cs.initial_color();
            st.fill_cs = cs.clone();
            st.fill_pattern = None;
        }
        if let Some(ref c) = self.end_fill_color {
            st.fill_color = c.clone();
            st.fill_pattern = None;
        }
        if let Some(ref cs) = self.end_stroke_cs {
            st.stroke_color = cs.initial_color();
            st.stroke_cs = cs.clone();
            st.stroke_pattern = None;
        }
        if let Some(ref c) = self.end_stroke_color {
            st.stroke_color = c.clone();
            st.stroke_pattern = None;
        }
        if let Some((ref name, sz)) = self.end_font {
            if st.text.font_name.as_slice() != name.as_slice() {
                st.text.font_name = name.clone();
                st.text.resolved_font = None;
            }
            st.text.font_size = sz;
        }
        if let Some(tl) = self.end_leading {
            st.text.leading = tl;
        }
    }
}

/// Fast single-pass purity & exit-state scanner for a content stream segment (LUT-accelerated).
fn scan_segment_info(data: &[u8]) -> SegInfo {
    // 0 = regular op char, 1 = whitespace, 2 = delimiter, 3 = numeric start (0-9, ., +, -)
    const LUT: [u8; 256] = {
        let mut t = [0u8; 256];
        t[0] = 1; t[9] = 1; t[10] = 1; t[12] = 1; t[13] = 1; t[32] = 1;
        t[b'(' as usize] = 2; t[b')' as usize] = 2;
        t[b'<' as usize] = 2; t[b'>' as usize] = 2;
        t[b'[' as usize] = 2; t[b']' as usize] = 2;
        t[b'{' as usize] = 2; t[b'}' as usize] = 2;
        t[b'/' as usize] = 2; t[b'%' as usize] = 2;
        let mut d = b'0';
        while d <= b'9' {
            t[d as usize] = 3;
            d += 1;
        }
        t[b'.' as usize] = 3; t[b'+' as usize] = 3; t[b'-' as usize] = 3;
        t
    };

    let impure = || SegInfo {
        pure: false,
        end_fill_cs: None,
        end_fill_color: None,
        end_stroke_cs: None,
        end_stroke_color: None,
        end_font: None,
        end_leading: None,
    };

    let len = data.len();
    let ptr = data.as_ptr();
    let mut pos = 0usize;
    let mut num_spans = [(0usize, 0usize); 8];
    let mut n_nums = 0usize;
    let mut last_name: Option<&[u8]> = None;
    let mut bt_depth = 0i32;
    let mut q_depth = 0i32;
    let mut path_open = false;

    let mut end_fill_cs = None;
    let mut end_fill_color_spans: Option<([(usize, usize); 4], usize)> = None;
    let mut end_stroke_cs = None;
    let mut end_stroke_color_spans: Option<([(usize, usize); 4], usize)> = None;
    let mut end_font_spans: Option<(&[u8], (usize, usize))> = None;
    let mut end_leading_span: Option<(usize, usize, bool)> = None;

    let parse_span = |sp: (usize, usize)| -> Option<f64> {
        let (v, _, ok) = fast_parse_number(&data[sp.0..sp.1], 0);
        if ok { Some(v) } else { None }
    };

    while pos < len {
        // Fast inline whitespace + comment skip via LUT
        let mut b = unsafe { *ptr.add(pos) };
        while LUT[b as usize] == 1 {
            pos += 1;
            if pos >= len {
                break;
            }
            b = unsafe { *ptr.add(pos) };
        }
        if pos >= len {
            break;
        }
        if b == b'%' {
            pos += 1;
            while pos < len {
                let c = unsafe { *ptr.add(pos) };
                pos += 1;
                if c == b'\n' || c == b'\r' {
                    break;
                }
            }
            continue;
        }
        let cls = LUT[b as usize];
        if cls == 3 {
            let s = pos;
            pos += 1;
            while pos < len {
                let c = unsafe { *ptr.add(pos) };
                if LUT[c as usize] == 1 || LUT[c as usize] == 2 {
                    break;
                }
                pos += 1;
            }
            if n_nums < 8 {
                num_spans[n_nums] = (s, pos);
                n_nums += 1;
            }
            continue;
        }
        if cls == 0 {
            let s = pos;
            pos += 1;
            while pos < len {
                let c = unsafe { *ptr.add(pos) };
                if LUT[c as usize] == 1 || LUT[c as usize] == 2 {
                    break;
                }
                pos += 1;
            }
            let op_len = pos - s;
            // Ultra-fast 1-byte hot path (`m`, `l`, `c`, `v`, `y`, `h`, `f`, `S`, `q`, `Q`, `g`, `G`, `k`, `K`, `n`)!
            if op_len == 1 {
                match b {
                    b'm' | b'l' | b'c' | b'v' | b'y' | b'h' => {
                        path_open = true;
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'f' | b'F' | b'S' | b's' | b'B' | b'b' | b'n' => {
                        path_open = false;
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'q' => {
                        q_depth += 1;
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'Q' => {
                        q_depth -= 1;
                        if q_depth < 0 { return impure(); }
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'g' if n_nums >= 1 && q_depth == 0 => {
                        end_fill_cs = Some(ColorSpace::DeviceGray);
                        end_fill_color_spans = Some(([num_spans[0], (0, 0), (0, 0), (0, 0)], 1));
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'G' if n_nums >= 1 && q_depth == 0 => {
                        end_stroke_cs = Some(ColorSpace::DeviceGray);
                        end_stroke_color_spans = Some(([num_spans[0], (0, 0), (0, 0), (0, 0)], 1));
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'k' if n_nums >= 4 && q_depth == 0 => {
                        end_fill_cs = Some(ColorSpace::DeviceCMYK);
                        end_fill_color_spans = Some(([num_spans[0], num_spans[1], num_spans[2], num_spans[3]], 4));
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    b'K' if n_nums >= 4 && q_depth == 0 => {
                        end_stroke_cs = Some(ColorSpace::DeviceCMYK);
                        end_stroke_color_spans = Some(([num_spans[0], num_spans[1], num_spans[2], num_spans[3]], 4));
                        n_nums = 0;
                        last_name = None;
                        continue;
                    }
                    _ => return impure(),
                }
            }
            let op = &data[s..pos];
            match op {
                b"re" => {
                    path_open = true;
                }
                b"f*" | b"B*" | b"b*" => {
                    path_open = false;
                }
                b"rg" if n_nums >= 3 && q_depth == 0 => {
                    end_fill_cs = Some(ColorSpace::DeviceRGB);
                    end_fill_color_spans =
                        Some(([num_spans[0], num_spans[1], num_spans[2], (0, 0)], 3));
                }
                b"RG" if n_nums >= 3 && q_depth == 0 => {
                    end_stroke_cs = Some(ColorSpace::DeviceRGB);
                    end_stroke_color_spans =
                        Some(([num_spans[0], num_spans[1], num_spans[2], (0, 0)], 3));
                }
                b"cm" if n_nums >= 6 => {
                    let (Some(a), Some(b_), Some(c), Some(d), Some(e), Some(f)) = (
                        parse_span(num_spans[0]),
                        parse_span(num_spans[1]),
                        parse_span(num_spans[2]),
                        parse_span(num_spans[3]),
                        parse_span(num_spans[4]),
                        parse_span(num_spans[5]),
                    ) else {
                        return impure();
                    };
                    if (a - 1.0).abs() > 1e-9
                        || b_.abs() > 1e-9
                        || c.abs() > 1e-9
                        || (d - 1.0).abs() > 1e-9
                        || e.abs() > 1e-9
                        || f.abs() > 1e-9
                    {
                        return impure();
                    }
                }
                b"cs" if q_depth == 0 => match last_name {
                    Some(b"DeviceRGB") => {
                        end_fill_cs = Some(ColorSpace::DeviceRGB);
                        end_fill_color_spans = None;
                    }
                    Some(b"DeviceGray") => {
                        end_fill_cs = Some(ColorSpace::DeviceGray);
                        end_fill_color_spans = None;
                    }
                    Some(b"DeviceCMYK") => {
                        end_fill_cs = Some(ColorSpace::DeviceCMYK);
                        end_fill_color_spans = None;
                    }
                    _ => return impure(),
                },
                b"CS" if q_depth == 0 => match last_name {
                    Some(b"DeviceRGB") => {
                        end_stroke_cs = Some(ColorSpace::DeviceRGB);
                        end_stroke_color_spans = None;
                    }
                    Some(b"DeviceGray") => {
                        end_stroke_cs = Some(ColorSpace::DeviceGray);
                        end_stroke_color_spans = None;
                    }
                    Some(b"DeviceCMYK") => {
                        end_stroke_cs = Some(ColorSpace::DeviceCMYK);
                        end_stroke_color_spans = None;
                    }
                    _ => return impure(),
                },
                b"sc" | b"scn" if (1..=4).contains(&n_nums) && q_depth == 0 => {
                    if last_name.is_some() {
                        return impure();
                    }
                    end_fill_color_spans = Some((
                        [num_spans[0], num_spans[1], num_spans[2], num_spans[3]],
                        n_nums,
                    ));
                }
                b"SC" | b"SCN" if (1..=4).contains(&n_nums) && q_depth == 0 => {
                    if last_name.is_some() {
                        return impure();
                    }
                    end_stroke_color_spans = Some((
                        [num_spans[0], num_spans[1], num_spans[2], num_spans[3]],
                        n_nums,
                    ));
                }
                b"BT" => {
                    bt_depth += 1;
                }
                b"ET" => {
                    bt_depth -= 1;
                    if bt_depth < 0 {
                        return impure();
                    }
                }
                b"Tf" if n_nums >= 1 && q_depth == 0 => {
                    if let Some(fnm) = last_name {
                        end_font_spans = Some((fnm, num_spans[0]));
                    } else {
                        return impure();
                    }
                }
                b"TL" if n_nums >= 1 && q_depth == 0 => {
                    end_leading_span = Some((num_spans[0].0, num_spans[0].1, false));
                }
                b"TD" if n_nums >= 2 && q_depth == 0 => {
                    // `A3-MEDIO-01`: `tx ty TD` sets text leading `TL = -ty`!
                    end_leading_span = Some((num_spans[1].0, num_spans[1].1, true));
                }
                b"Td" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"ri" => {}
                b"Tr" => {
                    if n_nums < 1 || parse_span(num_spans[0]).map_or(true, |v| v.abs() > 1e-6) {
                        return impure();
                    }
                }
                _ => return impure(),
            }
            n_nums = 0;
            last_name = None;
            continue;
        }
        // Delimiter (`cls == 2`)
        match b {
            b'/' => {
                let s = pos + 1;
                pos += 1;
                while pos < len {
                    let c = unsafe { *ptr.add(pos) };
                    if LUT[c as usize] == 1 || LUT[c as usize] == 2 {
                        break;
                    }
                    pos += 1;
                }
                last_name = Some(&data[s..pos]);
            }
            b'(' => {
                pos += 1;
                let mut depth = 1u32;
                while pos < len && depth > 0 {
                    match unsafe { *ptr.add(pos) } {
                        b'\\' => pos += 2,
                        b'(' => { depth += 1; pos += 1; }
                        b')' => { depth -= 1; pos += 1; }
                        _ => pos += 1,
                    }
                }
            }
            b'<' => {
                if pos + 1 < len && unsafe { *ptr.add(pos + 1) } == b'<' {
                    return impure();
                }
                pos += 1;
                while pos < len && unsafe { *ptr.add(pos) } != b'>' {
                    pos += 1;
                }
                if pos < len { pos += 1; }
            }
            b'[' => {
                pos += 1;
                let mut adepth = 1u32;
                while pos < len && adepth > 0 {
                    match unsafe { *ptr.add(pos) } {
                        b'[' => { adepth += 1; pos += 1; }
                        b']' => { adepth -= 1; pos += 1; }
                        b'(' => {
                            pos += 1;
                            let mut pd = 1u32;
                            while pos < len && pd > 0 {
                                match unsafe { *ptr.add(pos) } {
                                    b'\\' => pos += 2,
                                    b'(' => { pd += 1; pos += 1; }
                                    b')' => { pd -= 1; pos += 1; }
                                    _ => pos += 1,
                                }
                            }
                        }
                        b'<' => {
                            pos += 1;
                            while pos < len && unsafe { *ptr.add(pos) } != b'>' { pos += 1; }
                            if pos < len { pos += 1; }
                        }
                        b'%' => {
                            while pos < len && unsafe { *ptr.add(pos) } != b'\n' && unsafe { *ptr.add(pos) } != b'\r' { pos += 1; }
                        }
                        _ => pos += 1,
                    }
                }
            }
            _ => return impure(),
        }
    }

    if bt_depth != 0 || q_depth != 0 || path_open {
        return impure();
    }
    let end_fill_color = if let Some((sps, n)) = end_fill_color_spans {
        let mut v = Vec::with_capacity(n);
        for k in 0..n {
            let Some(x) = parse_span(sps[k]) else { return impure(); };
            v.push(x);
        }
        Some(v)
    } else {
        None
    };
    let end_stroke_color = if let Some((sps, n)) = end_stroke_color_spans {
        let mut v = Vec::with_capacity(n);
        for k in 0..n {
            let Some(x) = parse_span(sps[k]) else { return impure(); };
            v.push(x);
        }
        Some(v)
    } else {
        None
    };
    let end_font = if let Some((fnm, sp)) = end_font_spans {
        let Some(sz) = parse_span(sp) else { return impure(); };
        Some((fnm.to_vec(), sz))
    } else {
        None
    };
    let end_leading = if let Some((s0, s1, negate)) = end_leading_span {
        let Some(v) = parse_span((s0, s1)) else { return impure(); };
        Some(if negate { -v } else { v })
    } else {
        None
    };
    SegInfo {
        pure: true,
        end_fill_cs,
        end_fill_color,
        end_stroke_cs,
        end_stroke_color,
        end_font,
        end_leading,
    }
}

/// Skip PDF whitespace and `%comment\n` starting at `pos`.
#[inline(always)]
fn skip_ws_comments(data: &[u8], mut pos: usize) -> usize {
    let len = data.len();
    loop {
        while pos < len && is_whitespace(data[pos]) {
            pos += 1;
        }
        if pos < len && data[pos] == b'%' {
            while pos < len && data[pos] != b'\n' && data[pos] != b'\r' {
                pos += 1;
            }
        } else {
            return pos;
        }
    }
}

/// Zero-allocation parser for PDF literal `(...)` or hex `<...>` string into `out`.
/// Returns `Some(next_pos)` on success, `None` to fall back to general `Lexer`.
#[inline]
fn fast_read_string_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<usize> {
    out.clear();
    let len = data.len();
    if start >= len {
        return None;
    }
    if data[start] == b'(' {
        let mut i = start + 1;
        let mut depth = 1u32;
        while i < len {
            let b = data[i];
            if b == b'\\' {
                // Fall back to full Lexer for escaped strings (rare)
                return None;
            } else if b == b'(' {
                depth += 1;
                out.push(b);
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
                out.push(b);
            } else if b == b'\r' {
                out.push(b'\n');
                if i + 1 < len && data[i + 1] == b'\n' {
                    i += 1;
                }
            } else {
                out.push(b);
            }
            i += 1;
        }
        None
    } else if data[start] == b'<' {
        let mut i = start + 1;
        let mut hi: Option<u8> = None;
        while i < len {
            let b = data[i];
            if b == b'>' {
                if let Some(h) = hi {
                    out.push(h << 4);
                }
                return Some(i + 1);
            }
            let nib = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ if is_whitespace(b) => {
                    i += 1;
                    continue;
                }
                _ => return None,
            };
            if let Some(h) = hi.take() {
                out.push((h << 4) | nib);
            } else {
                hi = Some(nib);
            }
            i += 1;
        }
        None
    } else {
        None
    }
}

/// Find the end `pos_after_]` of a simple `[ (str) <hex> num ... ]` array suitable for zero-alloc `TJ`.
#[inline]
fn fast_find_simple_tj_end(data: &[u8], start: usize) -> Option<usize> {
    let len = data.len();
    let mut i = start + 1;
    while i < len {
        let b = data[i];
        match b {
            b']' => return Some(i + 1),
            b'(' => {
                i += 1;
                let mut depth = 1u32;
                while i < len && depth > 0 {
                    match data[i] {
                        b'\\' => return None,
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                if depth != 0 {
                    return None;
                }
            }
            b'<' => {
                if i + 1 < len && data[i + 1] == b'<' {
                    return None;
                }
                i += 1;
                while i < len && data[i] != b'>' {
                    i += 1;
                }
                if i >= len {
                    return None;
                }
                i += 1;
            }
            b'[' | b'/' => return None,
            b'%' => {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// Fast zero-allocation ASCII PDF number parser (handles `+`/`-`, `.5`, `100.`, integers & floats).
/// Fast ASCII PDF number parser (runs 50M+ times on `abismo`!).
/// Eliminates per-digit `i < len` bounds checks on the 99.999% interior fast path (`start + 20 <= len`).
/// Returns `(value, new_pos, ok)`.
#[inline(always)]
fn fast_parse_number(data: &[u8], start: usize) -> (f64, usize, bool) {
    const POW10: [f64; 16] = [
        1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13,
        1e-14, 1e-15,
    ];
    let len = data.len();
    let ptr = data.as_ptr();
    let mut i = start;
    if start + 20 <= len {
        unsafe {
            let mut neg = false;
            let b0 = *ptr.add(i);
            if b0 == b'-' {
                neg = true;
                i += 1;
            } else if b0 == b'+' {
                i += 1;
            }
            let mut acc: u64 = 0;
            let int_start = i;
            let lim = start + 18;
            // SWAR 4-digit fast path for integer part (parses 4 digits in 6 cycles, 0 branches!)
            let raw_int = (ptr.add(i) as *const u32).read_unaligned().to_le();
            let sub_int = raw_int.wrapping_sub(0x3030_3030);
            if ((sub_int | raw_int.wrapping_add(0x4646_4646) | raw_int) & 0x8080_8080) == 0 {
                let p2 = (sub_int & 0x00FF_00FF).wrapping_mul(10) + ((sub_int >> 8) & 0x00FF_00FF);
                acc = ((p2 & 0xFFFF) * 100 + (p2 >> 16)) as u64;
                i += 4;
            }
            loop {
                let d = (*ptr.add(i)).wrapping_sub(b'0');
                if d < 10 {
                    acc = acc * 10 + d as u64;
                    i += 1;
                    if i >= lim {
                        break;
                    }
                } else {
                    break;
                }
            }
            let mut digits = i - int_start;
            let mut frac_digits = 0usize;
            if *ptr.add(i) == b'.' && i < lim {
                i += 1;
                let f_start = i;
                // SWAR 4-digit fast path for fractional part (`.dddd` is 95%+ of PDF coords!)
                if i + 4 <= lim {
                    let raw_f = (ptr.add(i) as *const u32).read_unaligned().to_le();
                    let sub_f = raw_f.wrapping_sub(0x3030_3030);
                    if ((sub_f | raw_f.wrapping_add(0x4646_4646) | raw_f) & 0x8080_8080) == 0 {
                        let p2 = (sub_f & 0x00FF_00FF).wrapping_mul(10) + ((sub_f >> 8) & 0x00FF_00FF);
                        let v4 = ((p2 & 0xFFFF) * 100 + (p2 >> 16)) as u64;
                        acc = acc * 10_000 + v4;
                        i += 4;
                    }
                }
                if i < lim {
                    loop {
                        let d = (*ptr.add(i)).wrapping_sub(b'0');
                        if d < 10 {
                            acc = acc * 10 + d as u64;
                            i += 1;
                            if i >= lim {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                frac_digits = i - f_start;
                digits += frac_digits;
            }
            if is_ws_or_delim(*ptr.add(i)) && digits > 0 && digits <= 16 && frac_digits < POW10.len() {
                let mut val = (acc as f64) * *POW10.get_unchecked(frac_digits);
                if neg {
                    val = -val;
                }
                return (val, i, true);
            }
        }
        // Fallback for >16-digit numbers, exponents, or malformed tokens
        i = start;
    }
    let mut neg = false;
    if i < len {
        let b0 = unsafe { *ptr.add(i) };
        if b0 == b'-' {
            neg = true;
            i += 1;
        } else if b0 == b'+' {
            i += 1;
        }
    }
    let mut acc: u64 = 0;
    let int_start = i;
    while i < len {
        let d = unsafe { *ptr.add(i) }.wrapping_sub(b'0');
        if d < 10 {
            acc = acc * 10 + d as u64;
            i += 1;
        } else {
            break;
        }
    }
    let mut digits = i - int_start;
    let mut frac_digits = 0usize;
    if i < len && unsafe { *ptr.add(i) } == b'.' {
        i += 1;
        let f_start = i;
        while i < len {
            let d = unsafe { *ptr.add(i) }.wrapping_sub(b'0');
            if d < 10 {
                acc = acc * 10 + d as u64;
                i += 1;
            } else {
                break;
            }
        }
        frac_digits = i - f_start;
        digits += frac_digits;
    }
    if i < len {
        let b = unsafe { *ptr.add(i) };
        if !is_ws_or_delim(b) {
            while i < len && !is_ws_or_delim(data[i]) {
                i += 1;
            }
            if let Some(v) = parse_f64_pdf(&data[start..i]) {
                return (v, i, true);
            }
            return (0.0, start, false);
        }
    }
    if digits == 0 {
        return (0.0, start, false);
    }
    if digits > 16 || frac_digits >= POW10.len() {
        if let Some(v) = parse_f64_pdf(&data[start..i]) {
            return (v, i, true);
        }
        return (0.0, start, false);
    }
    let mut val = (acc as f64) * POW10[frac_digits];
    if neg {
        val = -val;
    }
    (val, i, true)
}

#[inline(always)]
fn flush_nums_to_objs(nums: &[f64; 8], n_nums: &mut usize, operands: &mut Vec<PdfObj>) {
    if *n_nums > 0 {
        for &v in &nums[..*n_nums] {
            if operands.len() < 64 {
                operands.push(PdfObj::Real(v));
            }
        }
        *n_nums = 0;
    }
}

/// Detect whether `path` transformed by `ctm` is a single axis-aligned device-space rectangle `[x0, y0, x1, y1]`.
#[inline]
fn extract_axis_aligned_rect(path: &Path, ctm: Matrix) -> Option<[f64; 4]> {
    let ops = &path.ops;
    if ops.len() < 4 || ops.len() > 6 {
        return None;
    }
    // Extract 4 corners from `M L L L [L] [Close]`
    let mut pts = [(0.0f64, 0.0f64); 4];
    let mut n = 0usize;
    for &op in ops {
        match op {
            PathOp::MoveTo(x, y) if n == 0 => {
                pts[0] = ctm.transform(x, y);
                n = 1;
            }
            PathOp::LineTo(x, y) => {
                let p = ctm.transform(x, y);
                if n < 4 {
                    pts[n] = p;
                    n += 1;
                } else if n == 4 && (p.0 - pts[0].0).abs() < 1e-4 && (p.1 - pts[0].1).abs() < 1e-4 {
                    // Explicit closing LineTo back to start
                } else {
                    return None;
                }
            }
            PathOp::Close => {}
            _ => return None,
        }
    }
    if n != 4 {
        return None;
    }
    // Verify edges alternate horizontal and vertical in device space
    let eps = 1e-5;
    let e0_h = (pts[1].1 - pts[0].1).abs() < eps;
    let e0_v = (pts[1].0 - pts[0].0).abs() < eps;
    if e0_h
        && (pts[2].0 - pts[1].0).abs() < eps
        && (pts[3].1 - pts[2].1).abs() < eps
        && (pts[0].0 - pts[3].0).abs() < eps
    {
        let x0 = pts[0].0.min(pts[1].0);
        let x1 = pts[0].0.max(pts[1].0);
        let y0 = pts[0].1.min(pts[2].1);
        let y1 = pts[0].1.max(pts[2].1);
        return Some([x0, y0, x1, y1]);
    }
    if e0_v
        && (pts[2].1 - pts[1].1).abs() < eps
        && (pts[3].0 - pts[2].0).abs() < eps
        && (pts[0].1 - pts[3].1).abs() < eps
    {
        let x0 = pts[0].0.min(pts[2].0);
        let x1 = pts[0].0.max(pts[2].0);
        let y0 = pts[0].1.min(pts[1].1);
        let y1 = pts[0].1.max(pts[1].1);
        return Some([x0, y0, x1, y1]);
    }
    None
}

/// Ultra-fast sparse RGBA8 stamp blit (native integer RGB8 fast path for `pergamino` `scroll`!).
#[inline]
fn blit_compact_stamp(surface: &mut Surface, stamp: &CompactStamp) {
    surface.ensure_bg();
    if let Some(ref mut rgb8) = surface.rgb8 {
        let max_px = rgb8.len() / 3;
        if stamp.spans.len() >= 120_000 && crate::pool::num_threads() >= 2 {
            // `stamp.spans` has strictly increasing unique pixel indices -> 100% disjoint parallel writes!
            let n_threads = crate::pool::num_threads();
            let chunk = (stamp.spans.len() + n_threads - 1) / n_threads;
            let n_tasks = (stamp.spans.len() + chunk - 1) / chunk;
            let dst_ptr = rgb8.as_mut_ptr() as usize;
            let spans = &stamp.spans;
            crate::pool::parallel_for(n_tasks, |tid| {
                let s0 = tid * chunk;
                let s1 = (s0 + chunk).min(spans.len());
                let base = dst_ptr as *mut u8;
                for &(idx_u32, rgba) in &spans[s0..s1] {
                    let idx = idx_u32 as usize;
                    if idx >= max_px {
                        continue;
                    }
                    let off = idx * 3;
                    let a = rgba[3] as u32;
                    unsafe {
                        let p = base.add(off);
                        if a == 255 {
                            *p = rgba[0];
                            *p.add(1) = rgba[1];
                            *p.add(2) = rgba[2];
                        } else {
                            let inv = 255 - a;
                            *p = ((*p as u32 * inv + rgba[0] as u32 * a + 127) / 255) as u8;
                            *p.add(1) =
                                ((*p.add(1) as u32 * inv + rgba[1] as u32 * a + 127) / 255) as u8;
                            *p.add(2) =
                                ((*p.add(2) as u32 * inv + rgba[2] as u32 * a + 127) / 255) as u8;
                        }
                    }
                }
            });
            return;
        }
        for &(idx_u32, rgba) in &stamp.spans {
            let idx = idx_u32 as usize;
            if idx >= max_px {
                continue;
            }
            let off = idx * 3;
            let a = rgba[3] as u32;
            if a == 255 {
                rgb8[off] = rgba[0];
                rgb8[off + 1] = rgba[1];
                rgb8[off + 2] = rgba[2];
            } else {
                let inv = 255 - a;
                rgb8[off] = ((rgb8[off] as u32 * inv + rgba[0] as u32 * a + 127) / 255) as u8;
                rgb8[off + 1] = ((rgb8[off + 1] as u32 * inv + rgba[1] as u32 * a + 127) / 255) as u8;
                rgb8[off + 2] = ((rgb8[off + 2] as u32 * inv + rgba[2] as u32 * a + 127) / 255) as u8;
            }
        }
        return;
    }
    const INV255: f32 = 1.0 / 255.0;
    let premul = surface.premul;
    let pixels = &mut surface.pixels;
    let len = pixels.len();
    for &(idx_u32, rgba) in &stamp.spans {
        let idx = idx_u32 as usize;
        if idx >= len {
            continue;
        }
        let sr = rgba[0] as f32 * INV255;
        let sg = rgba[1] as f32 * INV255;
        let sb = rgba[2] as f32 * INV255;
        let a = rgba[3] as f32 * INV255;
        blend_f32_pixel(&mut pixels[idx], [sr, sg, sb], a, premul);
    }
}

/// Deterministic structural FNV-1a hash of a `PdfObj` (depth-bounded) for caching inline ColorSpaces.
fn hash_pdf_obj_for_cache(obj: &PdfObj, depth: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    #[inline]
    fn mix(h: &mut u64, b: u64) {
        *h ^= b;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if depth >= 6 {
        mix(&mut h, 0xFF);
        return h;
    }
    match obj {
        PdfObj::Null => mix(&mut h, 1),
        PdfObj::Bool(b) => {
            mix(&mut h, 2);
            mix(&mut h, *b as u64);
        }
        PdfObj::Int(v) => {
            mix(&mut h, 3);
            mix(&mut h, *v as u64);
        }
        PdfObj::Real(v) => {
            mix(&mut h, 4);
            mix(&mut h, v.to_bits());
        }
        PdfObj::Name(s) => {
            mix(&mut h, 5);
            mix(&mut h, s.len() as u64);
            for &b in s.iter().take(64) {
                mix(&mut h, b as u64);
            }
        }
        PdfObj::Str(s) => {
            // `A3-ALTO-07`: hash ALL bytes of inline strings (e.g. 768B Indexed palettes!)
            mix(&mut h, 6);
            mix(&mut h, s.len() as u64);
            for &b in s.iter().take(65536) {
                mix(&mut h, b as u64);
            }
        }
        PdfObj::Ref(n, g) => {
            mix(&mut h, 7);
            mix(&mut h, *n as u64);
            mix(&mut h, *g as u64);
        }
        PdfObj::Array(arr) => {
            mix(&mut h, 8);
            mix(&mut h, arr.len() as u64);
            for item in arr.iter().take(32) {
                mix(&mut h, hash_pdf_obj_for_cache(item, depth + 1));
            }
        }
        PdfObj::Dict(entries) => {
            mix(&mut h, 9);
            mix(&mut h, entries.len() as u64);
            for (k, v) in entries.iter().take(32) {
                for &b in k.iter().take(32) {
                    mix(&mut h, b as u64);
                }
                mix(&mut h, hash_pdf_obj_for_cache(v, depth + 1));
            }
        }
        PdfObj::Stream(st) => {
            mix(&mut h, 10);
            mix(&mut h, st.obj_num as u64);
            mix(&mut h, st.data_offset as u64);
            mix(&mut h, st.data_len as u64);
        }
    }
    h
}

/// Recursively check whether a Form XObject's `/Resources` (or nested `/XObject` / `/Pattern`
/// resources, strictly bounded by `depth`, `visited`, and `budget`) declare any `/ExtGState`,
/// which prevents isolating the Form into a standalone `CompactStamp` (`ALTO-08`).
fn resources_may_blend_or_smask(
    doc: &Document,
    res: &PdfObj,
    depth: usize,
    visited: &mut std::collections::HashSet<u32>,
    budget: &mut usize,
) -> bool {
    if depth > 4 || *budget == 0 {
        return true;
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
            Err(_) => return true,
        }
    } else {
        res
    };
    if res_ref.dict_get(b"ExtGState").is_some() {
        return true;
    }
    if let Some(xo_raw) = res_ref.dict_get(b"XObject") {
        if let Ok(xo_obj) = doc.resolve_arc(xo_raw) {
            if let Some(entries) = xo_obj.as_dict() {
                for (_, v) in entries {
                    if *budget == 0 {
                        return true;
                    }
                    *budget -= 1;
                    if let Ok(f_obj) = doc.resolve_arc(v) {
                        if let Some(st) = f_obj.as_stream() {
                            if dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name()) == Some(b"Form") {
                                if st.obj_num != 0 && !visited.insert(st.obj_num) {
                                    continue;
                                }
                                if let Some(sub_res) = dict_get(&st.dict, b"Resources") {
                                    if resources_may_blend_or_smask(
                                        doc,
                                        sub_res,
                                        depth + 1,
                                        visited,
                                        budget,
                                    ) {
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
        if let Ok(pat_obj) = doc.resolve_arc(pat_raw) {
            if let Some(entries) = pat_obj.as_dict() {
                for (_, v) in entries {
                    if *budget == 0 {
                        return true;
                    }
                    *budget -= 1;
                    if let Ok(p_obj) = doc.resolve_arc(v) {
                        if let Some(st) = p_obj.as_stream() {
                            if st.obj_num != 0 && !visited.insert(st.obj_num) {
                                continue;
                            }
                            if let Some(sub_res) = dict_get(&st.dict, b"Resources") {
                                if resources_may_blend_or_smask(
                                    doc,
                                    sub_res,
                                    depth + 1,
                                    visited,
                                    budget,
                                ) {
                                    return true;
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

const PURE_PATH_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = b'0';
    while i <= b'9' {
        t[i as usize] = 1;
        i += 1;
    }
    t[b'.' as usize] = 1;
    t[b'+' as usize] = 1;
    t[b'-' as usize] = 1;
    t[b' ' as usize] = 1;
    t[b'\t' as usize] = 1;
    t[b'\r' as usize] = 1;
    t[b'\n' as usize] = 1;
    t[0x0c] = 1;
    t[b'm' as usize] = 1;
    t[b'l' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'v' as usize] = 1;
    t[b'y' as usize] = 1;
    t[b'h' as usize] = 1;
    t[b'r' as usize] = 1;
    t[b'e' as usize] = 1;
    t
};

#[inline(always)]
fn is_pure_path_byte(b: u8) -> bool {
    PURE_PATH_LUT[b as usize] != 0
}

/// Find the end offset of a complete `h` or `re` operator at or after `start` (bounded by `limit`).
/// (`A3-CRIT-07`: strictly requires pure-path bytes so it NEVER cuts inside `(...)` strings or `%` comments!)
fn find_subpath_end_cut(data: &[u8], start: usize, limit: usize) -> Option<usize> {
    if limit <= start {
        return None;
    }
    let check_end = limit.min(data.len());
    // Fast lexical check: a subpath-end cut is ONLY valid inside pure path-construction byte runs!
    if !data[start..check_end.min(start + 256)]
        .iter()
        .all(|&b| is_pure_path_byte(b))
    {
        return None;
    }
    let mut i = start.max(1);
    while i < check_end {
        let b = data[i];
        if !is_pure_path_byte(b) {
            return None;
        }
        if b == b'h' && is_whitespace(data[i - 1]) {
            let nxt = i + 1;
            if nxt >= check_end || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        } else if b == b'r' && i + 1 < check_end && data[i + 1] == b'e' && is_whitespace(data[i - 1]) {
            let nxt = i + 2;
            if nxt >= check_end || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        }
        i += 1;
    }
    None
}

/// Find the LAST safe top-level paint cut inside `data` using string/comment-aware `find_safe_paint_cut`.
/// Checks the final 16 KB first (~10 µs) and falls back to the full slice if needed.
fn rfind_safe_paint_cut(data: &[u8]) -> Option<usize> {
    let n = data.len();
    for &window in &[16 * 1024usize, n] {
        let base = n.saturating_sub(window);
        let mut cur = base;
        let mut last = None;
        while cur < n {
            if let Some(c) = find_safe_paint_cut(data, cur, n) {
                last = Some(c);
                cur = c;
            } else {
                break;
            }
        }
        if last.is_some() {
            return last;
        }
        if window == n {
            break;
        }
    }
    None
}

/// Search backwards from `raw_end` for the end of the last complete `h` or `re` operator
/// (`A3-CRIT-07`: strictly requires pure-path bytes so it NEVER cuts inside `(...)` strings or `%` comments!).
fn rfind_subpath_end_cut(data: &[u8], raw_end: usize) -> Option<usize> {
    let mut i = raw_end.min(data.len());
    while i >= 2 {
        i -= 1;
        let b = data[i];
        if !is_pure_path_byte(b) {
            return None;
        }
        if b == b'h' && is_whitespace(data[i - 1]) {
            let nxt = i + 1;
            if nxt >= raw_end || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        } else if b == b'e' && i >= 2 && data[i - 1] == b'r' && is_whitespace(data[i - 2]) {
            let nxt = i + 1;
            if nxt >= raw_end || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        }
    }
    None
}

/// Parse a chunk containing strictly path-construction operators (`m`, `l`, `c`, `v`, `y`, `h`, `re`).
/// Returns `None` on any unexpected token/operator or if `require_first_moveto` is violated.
fn parse_path_ops_chunk(
    data: &[u8],
    require_first_moveto: bool,
    init_state: Option<(f64, f64, f64, f64)>,
) -> Option<Path> {
    let mut path = Path {
        ops: Vec::with_capacity(data.len() / 16),
        cur_x: 0.0,
        cur_y: 0.0,
        start_x: 0.0,
        start_y: 0.0,
        has_cur: false,
    };
    if let Some((cx, cy, sx, sy)) = init_state {
        path.cur_x = cx;
        path.cur_y = cy;
        path.start_x = sx;
        path.start_y = sy;
        path.has_cur = true;
    }

    let len = data.len();
    let mut pos = 0usize;
    let mut nums = [0.0f64; 8];
    let mut n_nums = 0usize;
    let mut saw_first_op = false;

    while pos < len {
        while pos < len && is_whitespace(data[pos]) {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = data[pos];
        if b.is_ascii_digit() || b == b'.' || b == b'+' || b == b'-' {
            let (val, end_pos, ok) = fast_parse_number(data, pos);
            if !ok || n_nums >= 8 {
                return None;
            }
            nums[n_nums] = val;
            n_nums += 1;
            pos = end_pos;
            continue;
        }
        let s = pos;
        while pos < len && !is_whitespace(data[pos]) && !is_delimiter(data[pos]) {
            pos += 1;
        }
        let op = &data[s..pos];
        if !saw_first_op {
            saw_first_op = true;
            if require_first_moveto && op != b"m" && op != b"re" {
                return None;
            }
        }
        match op {
            b"m" if n_nums == 2 => path.move_to(nums[0], nums[1]),
            b"l" if n_nums == 2 => path.line_to(nums[0], nums[1]),
            b"c" if n_nums == 6 => {
                path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
            }
            b"v" if n_nums == 4 => {
                let (cx, cy) = (path.cur_x, path.cur_y);
                path.cubic_to(cx, cy, nums[0], nums[1], nums[2], nums[3]);
            }
            b"y" if n_nums == 4 => {
                path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[2], nums[3]);
            }
            b"h" if n_nums == 0 => path.close(),
            b"re" if n_nums == 4 => path.rect(nums[0], nums[1], nums[2], nums[3]),
            _ => return None,
        }
        n_nums = 0;
    }
    if n_nums != 0 {
        return None;
    }
    Some(path)
}

/// Quick structural equality for simple Device color spaces (used by SpecGuard validation).
#[inline]
fn cs_eq(a: &ColorSpace, b: &ColorSpace) -> bool {
    matches!(
        (a, b),
        (ColorSpace::DeviceRGB, ColorSpace::DeviceRGB)
            | (ColorSpace::DeviceGray, ColorSpace::DeviceGray)
            | (ColorSpace::DeviceCMYK, ColorSpace::DeviceCMYK)
    )
}

/// Fused `BT /Font sz Tf x y Td (plain_str) Tj ET` interpreter fast path!
/// Executes the most common 1-line label pattern in one pass with zero loop overhead or scratch copies.
impl<'a> Interpreter<'a> {
    #[inline]
    fn try_fused_bt_tf_td_tj_et(
        &mut self,
        data: &[u8],
        after_bt: usize,
        resources: &PdfObj,
    ) -> Option<usize> {
        let len = data.len();
        let p0 = skip_ws_comments(data, after_bt);
        if p0 >= len || data[p0] != b'/' {
            return None;
        }
        // 1) `/FontName`
        let mut p = p0 + 1;
        while p < len {
            let c = unsafe { *data.as_ptr().add(p) };
            if c == b'#' {
                return None;
            }
            if is_whitespace(c) || is_delimiter(c) {
                break;
            }
            p += 1;
        }
        if p <= p0 + 1 {
            return None;
        }
        let font_name = &data[p0 + 1..p];
        // 2) `sz Tf`
        let p_sz = skip_ws_comments(data, p);
        let (sz, p_after_sz, ok_sz) = fast_parse_number(data, p_sz);
        if !ok_sz {
            return None;
        }
        let p_tf = skip_ws_comments(data, p_after_sz);
        if p_tf + 2 > len || data[p_tf] != b'T' || data[p_tf + 1] != b'f' {
            return None;
        }
        let p_after_tf = p_tf + 2;
        if p_after_tf < len && !is_whitespace(data[p_after_tf]) && !is_delimiter(data[p_after_tf]) {
            return None;
        }
        // 3) `tx ty Td` | `tx ty TD` | `a b c d e f Tm`
        let p_n0 = skip_ws_comments(data, p_after_tf);
        let (v0, p_a0, ok0) = fast_parse_number(data, p_n0);
        if !ok0 {
            return None;
        }
        let p_n1 = skip_ws_comments(data, p_a0);
        let (v1, p_a1, ok1) = fast_parse_number(data, p_n1);
        if !ok1 {
            return None;
        }
        let p_op2 = skip_ws_comments(data, p_a1);
        let (tm, set_leading, p_after_tm) = if p_op2 + 2 <= len
            && data[p_op2] == b'T'
            && (data[p_op2 + 1] == b'd' || data[p_op2 + 1] == b'D')
            && (p_op2 + 2 == len
                || is_whitespace(data[p_op2 + 2])
                || is_delimiter(data[p_op2 + 2]))
        {
            let lead = if data[p_op2 + 1] == b'D' { Some(-v1) } else { None };
            (Matrix([1.0, 0.0, 0.0, 1.0, v0, v1]), lead, p_op2 + 2)
        } else {
            // Try 6-number `a b c d e f Tm`
            let (v2, p_a2, ok2) = fast_parse_number(data, p_op2);
            if !ok2 { return None; }
            let p_n3 = skip_ws_comments(data, p_a2);
            let (v3, p_a3, ok3) = fast_parse_number(data, p_n3);
            if !ok3 { return None; }
            let p_n4 = skip_ws_comments(data, p_a3);
            let (v4, p_a4, ok4) = fast_parse_number(data, p_n4);
            if !ok4 { return None; }
            let p_n5 = skip_ws_comments(data, p_a4);
            let (v5, p_a5, ok5) = fast_parse_number(data, p_n5);
            if !ok5 { return None; }
            let p_tm = skip_ws_comments(data, p_a5);
            if p_tm + 2 > len || data[p_tm] != b'T' || data[p_tm + 1] != b'm' {
                return None;
            }
            let p_end_tm = p_tm + 2;
            if p_end_tm < len && !is_whitespace(data[p_end_tm]) && !is_delimiter(data[p_end_tm]) {
                return None;
            }
            (Matrix([v0, v1, v2, v3, v4, v5]), None, p_end_tm)
        };

        // 4) `(plain_str) Tj` | `<hex> Tj` | `[...] TJ`
        let p_str = skip_ws_comments(data, p_after_tm);
        if p_str >= len {
            return None;
        }
        enum FusedShow {
            Plain(usize, usize),
            Hex(usize, usize),
            Array(usize, usize),
        }
        let (show_kind, p_after_show) = match data[p_str] {
            b'(' => {
                let mut pe = p_str + 1;
                while pe < len {
                    let c = unsafe { *data.as_ptr().add(pe) };
                    if c == b')' {
                        break;
                    }
                    if c == b'\\' || c == b'(' || c == b'\r' {
                        return None;
                    }
                    pe += 1;
                }
                if pe >= len {
                    return None;
                }
                let p_tj = skip_ws_comments(data, pe + 1);
                if p_tj + 2 > len || data[p_tj] != b'T' || data[p_tj + 1] != b'j' {
                    return None;
                }
                let pa = p_tj + 2;
                if pa < len && !is_whitespace(data[pa]) && !is_delimiter(data[pa]) {
                    return None;
                }
                (FusedShow::Plain(p_str + 1, pe), pa)
            }
            b'<' if p_str + 1 < len && data[p_str + 1] != b'<' => {
                let mut pe = p_str + 1;
                while pe < len && unsafe { *data.as_ptr().add(pe) } != b'>' {
                    pe += 1;
                }
                if pe >= len {
                    return None;
                }
                let p_tj = skip_ws_comments(data, pe + 1);
                if p_tj + 2 > len || data[p_tj] != b'T' || data[p_tj + 1] != b'j' {
                    return None;
                }
                let pa = p_tj + 2;
                if pa < len && !is_whitespace(data[pa]) && !is_delimiter(data[pa]) {
                    return None;
                }
                (FusedShow::Hex(p_str, pe + 1), pa)
            }
            b'[' => {
                let p_end_arr = fast_find_simple_tj_end(data, p_str)?;
                let p_tj = skip_ws_comments(data, p_end_arr);
                if p_tj + 2 > len || data[p_tj] != b'T' || data[p_tj + 1] != b'J' {
                    return None;
                }
                let pa = p_tj + 2;
                if pa < len && !is_whitespace(data[pa]) && !is_delimiter(data[pa]) {
                    return None;
                }
                (FusedShow::Array(p_str + 1, p_end_arr - 1), pa)
            }
            _ => return None,
        };

        // 5) `ET`
        let p_et = skip_ws_comments(data, p_after_show);
        if p_et + 2 > len || data[p_et] != b'E' || data[p_et + 1] != b'T' {
            return None;
        }
        let p_end = p_et + 2;
        if p_end < len && !is_whitespace(data[p_end]) && !is_delimiter(data[p_end]) {
            return None;
        }

        // All 5 ops matched! Execute with ZERO intermediate matrix/string overhead!
        if self.state.text.font_name.as_slice() != font_name {
            self.state.text.font_name.clear();
            self.state.text.font_name.extend_from_slice(font_name);
        }
        self.state.text.font_size = sz;
        if let Some(lead) = set_leading {
            self.state.text.leading = lead;
            if let Some(ref mut sp) = self.spec {
                if self.stack.is_empty() {
                    sp.written |= 32;
                }
            }
        }
        self.state.text.line_matrix = tm;
        self.state.text.text_matrix = tm;
        if !self.text_clip_path.is_empty() {
            self.text_clip_path.clear();
        }
        if let Some(ref mut sp) = self.spec {
            if self.stack.is_empty() {
                sp.written |= 4;
            }
            sp.read_before_write |= (1 | 8) & !sp.written;
        }
        // As for a plain `Tj`: glyph runs queue behind whatever is already batched, so only the
        // layers resolved against the live clip are flushed here (a page written as one
        // `BT ... Tj ET` per word would otherwise empty the batch at every word).
        if self.dash_layer.active
            || self.deferred_clip.is_active()
            || (cfg!(feature = "legacy-flush") && !self.fill_batch.is_empty())
        {
            self.flush_pending_clip_fill();
        }
        if self.ensure_active_font(resources) {
            let Some(cached) = self.active_font.take() else {
                return None;
            };
            let font = &cached.2;
            // Ultra-fast fused subpixel text loop for simple 1-byte fonts (handles `Plain`, `Hex`,
            // AND `[...] TJ` in ONE single same-pixel-batched pass with ZERO `sqrt()` and ZERO dead `text_matrix` writes!)
            let can_fast_sub = !font.is_type0
                && !font.is_type3()
                && !font.is_vertical()
                && self.state.text.render_mode == 0
                && self.state.text.char_space == 0.0
                && self.state.text.word_space == 0.0
                && self.state.text.rise == 0.0
                && self.state.fill_pattern.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.state.clip.is_none()
                && self.state.lazy_clips.is_none()
                && self.surface.isolated
                && !self.surface.knockout
                && (self.state.fill_alpha >= 0.999 || !self.state.text_knockout)
                && self.hidden_depth == 0;
            let mut handled_sub = false;
            if can_fast_sub {
                let hs = self.state.text.h_scale / 100.0;
                let ctm_tm = self.state.ctm.concat(tm);
                let a = ctm_tm.0[0] * sz * hs;
                let b_m = ctm_tm.0[1] * sz * hs;
                let c_m = ctm_tm.0[2] * sz;
                let d_m = ctm_tm.0[3] * sz;
                // Exact `sqrt`-free check: `avg_scale < 0.7` iff both column lengths < 0.7 -> sq < 0.49
                if a * a + b_m * b_m < 0.49 && c_m * c_m + d_m * d_m < 0.49 {
                    // This loop paints straight onto the surface: everything queued goes first.
                    if !self.fill_batch.is_empty() {
                        self.flush_fill_batch();
                    }
                    let det_f32 = ((a * d_m - b_m * c_m).abs() * 1e-6) as f32;
                    let g00 = a * 0.001;
                    let g01 = b_m * 0.001;
                    let g10 = c_m * 0.001;
                    let g11 = d_m * 0.001;
                    let mut tx = ctm_tm.0[4];
                    let mut ty = ctm_tm.0[5];
                    let fs_hs_001 = 0.001 * sz * hs;
                    let step_tx_unit = ctm_tm.0[0] * fs_hs_001;
                    let step_ty_unit = ctm_tm.0[1] * fs_hs_001;
                    let sw = self.surface.width;
                    let sh = self.surface.height;
                    let bx1 = sw as f64;
                    let by1 = sh as f64;
                    let rgb = self.state.fill_rgb();
                    let opacity = self.state.fill_alpha;
                    let metrics = font.simple_subpixel_metrics();
                    self.surface.ensure_bg();
                    let premul = self.surface.premul;
                    let mut min_py = self.surface.dirty_y0;
                    let mut max_py = self.surface.dirty_y1;
                    let mut last_idx = usize::MAX;
                    let mut last_py = 0usize;
                    let mut acc_cov = 0.0f32;

                    macro_rules! flush_acc {
                        () => {
                            if last_idx != usize::MAX && acc_cov > 1e-6 {
                                let a_s = (acc_cov * opacity).clamp(0.0, 1.0);
                                if a_s > 1e-6 {
                                    if let Some(ref mut rgb8) = self.surface.rgb8 {
                                        let off = last_idx * 3;
                                        blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    } else {
                                        if last_py < min_py { min_py = last_py; }
                                        if last_py + 1 > max_py { max_py = last_py + 1; }
                                        blend_f32_pixel(&mut self.surface.pixels[last_idx], rgb, a_s, premul);
                                    }
                                }
                            }
                        };
                    }
                    macro_rules! emit_bytes {
                        ($slice:expr) => {
                            for &code in $slice {
                                let (area_1000, adv_x, cx_g, cy_g) = metrics[code as usize];
                                if area_1000 > 0.0 {
                                    let px_f = g00 * cx_g as f64 + g10 * cy_g as f64 + tx;
                                    let py_f = g01 * cx_g as f64 + g11 * cy_g as f64 + ty;
                                    if px_f >= 0.0 && px_f < bx1 && py_f >= 0.0 && py_f < by1 {
                                        let py = py_f as usize;
                                        let idx = py * sw + (px_f as usize);
                                        let cov = (area_1000 * det_f32).min(1.0);
                                        if idx == last_idx {
                                            acc_cov = (acc_cov + cov).min(1.0);
                                        } else {
                                            flush_acc!();
                                            last_idx = idx;
                                            last_py = py;
                                            acc_cov = cov;
                                        }
                                    }
                                }
                                let adv_f = adv_x as f64;
                                tx += step_tx_unit * adv_f;
                                ty += step_ty_unit * adv_f;
                            }
                        };
                    }

                    match show_kind {
                        FusedShow::Plain(s0, s1) => {
                            emit_bytes!(&data[s0..s1]);
                        }
                        FusedShow::Hex(h0, _) => {
                            if fast_read_string_into(data, h0, &mut self.str_scratch).is_some() {
                                let tmp = std::mem::take(&mut self.str_scratch);
                                emit_bytes!(&tmp);
                                self.str_scratch = tmp;
                            }
                        }
                        FusedShow::Array(a0, a1) => {
                            let mut ap = a0;
                            while ap < a1 {
                                ap = skip_ws_comments(data, ap);
                                if ap >= a1 {
                                    break;
                                }
                                let ab = unsafe { *data.as_ptr().add(ap) };
                                if ab == b'(' {
                                    let mut pe = ap + 1;
                                    let mut plain = true;
                                    while pe < a1 {
                                        let c = unsafe { *data.as_ptr().add(pe) };
                                        if c == b')' { break; }
                                        if c == b'\\' || c == b'(' || c == b'\r' {
                                            plain = false;
                                            break;
                                        }
                                        pe += 1;
                                    }
                                    if plain && pe < a1 {
                                        emit_bytes!(&data[ap + 1..pe]);
                                        ap = pe + 1;
                                        continue;
                                    }
                                    if let Some(next_p) = fast_read_string_into(data, ap, &mut self.str_scratch) {
                                        let tmp = std::mem::take(&mut self.str_scratch);
                                        emit_bytes!(&tmp);
                                        self.str_scratch = tmp;
                                        ap = next_p;
                                        continue;
                                    }
                                } else if ab == b'<' {
                                    if let Some(next_p) = fast_read_string_into(data, ap, &mut self.str_scratch) {
                                        let tmp = std::mem::take(&mut self.str_scratch);
                                        emit_bytes!(&tmp);
                                        self.str_scratch = tmp;
                                        ap = next_p;
                                        continue;
                                    }
                                } else if ab.is_ascii_digit() || ab == b'.' || ab == b'+' || ab == b'-' {
                                    let (adj, next_p, ok) = fast_parse_number(data, ap);
                                    if ok {
                                        tx -= step_tx_unit * adj;
                                        ty -= step_ty_unit * adj;
                                        ap = next_p;
                                        continue;
                                    }
                                }
                                ap += 1;
                            }
                        }
                    }
                    flush_acc!();
                    self.surface.dirty_y0 = min_py;
                    self.surface.dirty_y1 = max_py;
                    handled_sub = true;
                }
            }
            if !handled_sub {
                match show_kind {
                    FusedShow::Plain(s0, s1) => {
                        self.render_glyph_run(&cached.2, &data[s0..s1], resources);
                    }
                    FusedShow::Hex(h0, _h1) => {
                        if fast_read_string_into(data, h0, &mut self.str_scratch).is_some() {
                            let tmp = std::mem::take(&mut self.str_scratch);
                            self.render_glyph_run(&cached.2, &tmp, resources);
                            self.str_scratch = tmp;
                        }
                    }
                    FusedShow::Array(a0, a1) => {
                        let vertical = cached.2.is_vertical();
                        let hs = self.state.text.h_scale / 100.0;
                        let mut ap = a0;
                        while ap < a1 {
                            ap = skip_ws_comments(data, ap);
                            if ap >= a1 {
                                break;
                            }
                            let ab = unsafe { *data.as_ptr().add(ap) };
                            if ab == b'(' {
                                let mut pe = ap + 1;
                                let mut plain = true;
                                while pe < a1 {
                                    let c = unsafe { *data.as_ptr().add(pe) };
                                    if c == b')' {
                                        break;
                                    }
                                    if c == b'\\' || c == b'(' || c == b'\r' {
                                        plain = false;
                                        break;
                                    }
                                    pe += 1;
                                }
                                if plain && pe < a1 {
                                    self.render_glyph_run(&cached.2, &data[ap + 1..pe], resources);
                                    ap = pe + 1;
                                    continue;
                                }
                                if let Some(next_p) =
                                    fast_read_string_into(data, ap, &mut self.str_scratch)
                                {
                                    let tmp = std::mem::take(&mut self.str_scratch);
                                    self.render_glyph_run(&cached.2, &tmp, resources);
                                    self.str_scratch = tmp;
                                    ap = next_p;
                                    continue;
                                }
                            } else if ab == b'<' {
                                if let Some(next_p) =
                                    fast_read_string_into(data, ap, &mut self.str_scratch)
                                {
                                    let tmp = std::mem::take(&mut self.str_scratch);
                                    self.render_glyph_run(&cached.2, &tmp, resources);
                                    self.str_scratch = tmp;
                                    ap = next_p;
                                    continue;
                                }
                            } else if ab.is_ascii_digit() || ab == b'.' || ab == b'+' || ab == b'-' {
                                let (adj, next_p, ok) = fast_parse_number(data, ap);
                                if ok {
                                    let delta = -adj / 1000.0 * sz;
                                    if vertical {
                                        self.state.text.text_matrix.0[4] +=
                                            self.state.text.text_matrix.0[2] * delta;
                                        self.state.text.text_matrix.0[5] +=
                                            self.state.text.text_matrix.0[3] * delta;
                                    } else {
                                        let dx = delta * hs;
                                        self.state.text.text_matrix.0[4] +=
                                            self.state.text.text_matrix.0[0] * dx;
                                        self.state.text.text_matrix.0[5] +=
                                            self.state.text.text_matrix.0[1] * dx;
                                    }
                                    ap = next_p;
                                    continue;
                                }
                            }
                            ap += 1;
                        }
                    }
                }
            }
            self.active_font = Some(cached);
        }
        if !self.text_clip_path.is_empty() || !self.text_ko_items.is_empty() {
            self.dispatch_fast_numeric(b"ET", &[], resources);
        }
        Some(p_end)
    }
}

/// 50-ns head-purity probe: checks ONLY the first 256 bytes of `seg` for obvious top-level
/// graphics-state / clip / XObject mutations (`w`, `d`, `J`, `j`, `M`, `cm`, `gs`, `W`, `Do`, `sh`)
/// so we never waste an entire 18-worker speculative batch on an impure leading segment!
#[inline]
fn is_spec_head_impure(seg: &[u8]) -> bool {
    let head = &seg[..seg.len().min(256)];
    let n = head.len();
    let mut i = 0usize;
    while i < n {
        let b = head[i];
        if b == b'(' {
            i += 1;
            let mut depth = 1u32;
            while i < n && depth > 0 {
                if head[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if head[i] == b'(' { depth += 1; }
                else if head[i] == b')' { depth -= 1; }
                i += 1;
            }
            continue;
        }
        if b == b'<' {
            i += 1;
            while i < n && head[i] != b'>' { i += 1; }
            i += 1;
            continue;
        }
        if b == b'/' {
            i += 1;
            while i < n && !is_whitespace(head[i]) && !is_delimiter(head[i]) { i += 1; }
            continue;
        }
        if b.is_ascii_alphabetic() {
            let s = i;
            while i < n && !is_whitespace(head[i]) && !is_delimiter(head[i]) { i += 1; }
            let prev_ok = s == 0 || is_whitespace(head[s - 1]) || is_delimiter(head[s - 1]);
            if prev_ok {
                match &head[s..i] {
                    b"w" | b"d" | b"J" | b"j" | b"M" | b"cm" | b"gs" | b"W" | b"W*" | b"Do"
                    | b"sh" | b"BI" => return true,
                    _ => {}
                }
            }
            continue;
        }
        i += 1;
    }
    false
}

/// 1-µs tail state predictor: scans ONLY the last 2048 bytes of `seg` to predict its exit
/// fill/stroke color & font for Speculative Parallel Execution. If no fill color op appears in the
/// last 2 KB (e.g. a color-set followed by 100 KB of text labels), performs a fast reverse lookup
/// for the last `rg`/`g`/`k`/`sc`/`scn` so batch boundaries have 0% misprediction!
fn predict_tail_state(seg: &[u8], st: &mut GraphicsState) {
    let tail = if seg.len() > 2048 {
        let slice = &seg[seg.len() - 2048..];
        if let Some(c) = find_safe_paint_cut(slice, 0, slice.len()) {
            &slice[c..]
        } else if let Some(nl) = slice.iter().position(|&b| b == b'\n') {
            &slice[nl + 1..]
        } else {
            return;
        }
    } else {
        seg
    };
    let info = scan_segment_info(tail);
    if info.pure {
        let had_fill = info.end_fill_color.is_some();
        info.apply_exit_state(st);
        // ONLY search backwards if `seg` transitioned from colored shapes at its head (`rg`/`sc`/`k`/`g`)
        // to uncolored text/shapes at its tail (avoids 60 ms backward scans on pure-text chunks!).
        if !had_fill && seg.len() > 2048 {
            let head = &seg[..seg.len().min(1024)];
            let head_had_fill = head.windows(3).any(|w| {
                is_whitespace(w[0])
                    && ((w[1] == b'r' && w[2] == b'g')
                        || (w[1] == b's' && w[2] == b'c')
                        || (w[1] == b'g' && (is_whitespace(w[2]) || is_delimiter(w[2])))
                        || (w[1] == b'k' && (is_whitespace(w[2]) || is_delimiter(w[2]))))
            });
            if head_had_fill {
                if let Some((start, end)) = rfind_last_fill_color_line(seg) {
                    let line = &seg[start..end];
                    let li = scan_segment_info(line);
                    if li.end_fill_cs.is_some() || li.end_fill_color.is_some() {
                        if let Some(cs) = li.end_fill_cs {
                            st.fill_cs = cs;
                        }
                        if let Some(col) = li.end_fill_color {
                            st.fill_color = col;
                            st.fill_pattern = None;
                        }
                    }
                }
            }
        }
    }
}

/// Fast reverse byte scan finding `(start, end)` of the last fill color statement (`rg`/`sc`/`scn`/`g`/`k`)!
fn rfind_last_fill_color_line(data: &[u8]) -> Option<(usize, usize)> {
    let n = data.len();
    let mut i = n.saturating_sub(1);
    while i >= 3 {
        let b = data[i];
        let op_end = if b == b'g' && data[i - 1] == b'r' && is_whitespace(data[i - 2]) {
            if i + 1 >= n || is_whitespace(data[i + 1]) || is_delimiter(data[i + 1]) {
                Some(i + 1)
            } else {
                None
            }
        } else if b == b'c' && data[i - 1] == b's' && is_whitespace(data[i - 2]) {
            if i + 1 >= n || is_whitespace(data[i + 1]) || is_delimiter(data[i + 1]) {
                Some(i + 1)
            } else {
                None
            }
        } else if b == b'n' && i >= 4 && data[i - 1] == b'c' && data[i - 2] == b's' && is_whitespace(data[i - 3]) {
            if i + 1 >= n || is_whitespace(data[i + 1]) || is_delimiter(data[i + 1]) {
                Some(i + 1)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(end) = op_end {
            // Walk back up to 256 bytes to the end of the previous paint (`f`/`S`/`ET`) statement
            // so multi-line `/DeviceRGB\ncs\n.05 .05 .1 sc` blocks are captured completely!
            let base = i.saturating_sub(256);
            let start = find_safe_paint_cut(data, base, i).unwrap_or(base);
            return Some((start, end));
        }
        i -= 1;
    }
    None
}

/// Subdivide a large non-path slice (`> piece_bytes`) at safe top-level paint cuts for parallel execution.
fn subdivide_slice_for_parallel<'b>(s: &'b [u8], piece_bytes: usize) -> Vec<&'b [u8]> {
    if s.len() <= piece_bytes * 3 / 2 {
        return vec![s];
    }
    let pieces = (s.len() / piece_bytes).clamp(2, 16);
    let step = s.len() / pieces;
    let mut out = Vec::with_capacity(pieces + 1);
    let mut prev = 0usize;
    for p in 1..pieces {
        let approx = p * step;
        if approx <= prev + 256 * 1024 {
            continue;
        }
        let lim = (approx + 64 * 1024).min(s.len());
        if let Some(c) = find_safe_paint_cut(s, approx, lim) {
            if c > prev + 256 * 1024 && c + 64 * 1024 < s.len() {
                out.push(&s[prev..c]);
                prev = c;
            }
        }
    }
    if prev < s.len() {
        out.push(&s[prev..]);
    }
    out
}

/// Parallel reverse scan (~0.3 ms for 27 MB!) finding the exact start offset of a trailing pure-path run
/// (`m`/`l`/`c`/`v`/`y`/`h`/`re`) inside a mixed segment (e.g. text labels + `0.056 w ... RG` + 27 MB path).
fn rfind_pure_path_tail_start(data: &[u8]) -> Option<usize> {
    let n = data.len();
    if n < 512 * 1024 {
        return None;
    }
    let n_threads = crate::pool::num_threads().max(1);
    let chunk_sz = (n + n_threads - 1) / n_threads;
    let n_tasks = (n + chunk_sz - 1) / chunk_sz;
    let last_bads: Vec<std::sync::atomic::AtomicUsize> = (0..n_tasks)
        .map(|_| std::sync::atomic::AtomicUsize::new(usize::MAX))
        .collect();
    crate::pool::parallel_for(n_tasks, |tid| {
        let s0 = tid * chunk_sz;
        let s1 = (s0 + chunk_sz).min(n);
        let mut i = s1;
        while i > s0 {
            i -= 1;
            let b = data[i];
            if !is_pure_path_byte(b) || (i > 0 && data[i - 1] == b'c' && b == b'm') {
                last_bads[tid].store(i, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    });
    let mut bad_pos = None;
    for lb in last_bads.iter().rev() {
        let v = lb.load(std::sync::atomic::Ordering::Relaxed);
        if v != usize::MAX {
            bad_pos = Some(v);
            break;
        }
    }
    let bad = bad_pos?;
    let mut p = bad + 1;
    while p < n && !is_whitespace(data[p]) && !is_delimiter(data[p]) {
        p += 1;
    }
    while p < n && is_whitespace(data[p]) {
        p += 1;
    }
    if p + 256 <= n
        && data[p..p + 256].iter().all(|&b| is_pure_path_byte(b))
        && (data[p].is_ascii_digit() || data[p] == b'.' || data[p] == b'-' || data[p] == b'+')
    {
        Some(p)
    } else {
        None
    }
}

/// Zero-intermediate direct `&[u8]` -> `dda_hairline_segment` hairline stroke parser!
/// Eliminates BOTH `Vec<PathOp>` AND `Vec<Subpath>` allocations for pure hairline polylines/rects
/// (`m`, `l`, `h`, `re`), falling back cleanly to `accumulate_stroke_ops_batch` only on curves
/// (`c`/`v`/`y`) or ultra-short segments (`< 2 * lw_px`).
#[allow(clippy::too_many_arguments)]
fn stream_parse_hairline_dda(
    data: &[u8],
    require_first_moveto: bool,
    init_state: Option<(f64, f64, f64, f64)>,
    ctm: Matrix,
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
) -> bool {
    let fx0 = bx0 as f64;
    let fx1 = bx1 as f64;
    let fy0 = by0 as f64;
    let fy1 = by1 as f64;
    let min_seg_len_sq = (lw_px * 2.0) * (lw_px * 2.0);
    let [m0, m1, m2, m3, m4, m5] = ctm.0;
    let axis_aligned = m1 == 0.0 && m2 == 0.0;

    let (mut cur_ux, mut cur_uy, mut start_ux, mut start_uy, mut has_cur) = match init_state {
        Some((cx, cy, sx, sy)) => (cx, cy, sx, sy, true),
        None => (0.0, 0.0, 0.0, 0.0, false),
    };
    let (mut cur_dx, mut cur_dy) = if has_cur {
        (m0 * cur_ux + m2 * cur_uy + m4, m1 * cur_ux + m3 * cur_uy + m5)
    } else {
        (0.0, 0.0)
    };
    let (mut start_dx, mut start_dy) = if has_cur {
        (m0 * start_ux + m2 * start_uy + m4, m1 * start_ux + m3 * start_uy + m5)
    } else {
        (0.0, 0.0)
    };

    let len = data.len();
    let ptr = data.as_ptr();
    let mut pos = 0usize;
    let mut nums = [0.0f64; 8];
    let mut n_nums = 0usize;
    let mut saw_first_op = false;

    while pos < len {
        while pos < len && is_whitespace(unsafe { *ptr.add(pos) }) {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = unsafe { *ptr.add(pos) };
        if b.is_ascii_digit() || b == b'.' || b == b'+' || b == b'-' {
            let (val, end_pos, ok) = fast_parse_number(data, pos);
            if !ok || n_nums >= 8 {
                return false;
            }
            nums[n_nums] = val;
            n_nums += 1;
            pos = end_pos;
            continue;
        }
        let s = pos;
        let op_len = if pos + 1 == len || is_ws_or_delim(unsafe { *ptr.add(pos + 1) }) {
            pos += 1;
            1usize
        } else {
            pos += 1;
            while pos < len && !is_ws_or_delim(unsafe { *ptr.add(pos) }) {
                pos += 1;
            }
            pos - s
        };
        if !saw_first_op {
            saw_first_op = true;
            if require_first_moveto
                && !((op_len == 1 && b == b'm') || (op_len == 2 && b == b'r' && unsafe { *ptr.add(s + 1) } == b'e'))
            {
                return false;
            }
        }
        if op_len == 1 {
            match b {
                b'm' if n_nums == 2 => {
                    cur_ux = nums[0];
                    cur_uy = nums[1];
                    start_ux = cur_ux;
                    start_uy = cur_uy;
                    if axis_aligned {
                        cur_dx = m0 * cur_ux + m4;
                        cur_dy = m3 * cur_uy + m5;
                    } else {
                        cur_dx = m0 * cur_ux + m2 * cur_uy + m4;
                        cur_dy = m1 * cur_ux + m3 * cur_uy + m5;
                    }
                    start_dx = cur_dx;
                    start_dy = cur_dy;
                    has_cur = true;
                }
                b'l' if n_nums == 2 => {
                    let nx = nums[0];
                    let ny = nums[1];
                    let (ndx, ndy) = if axis_aligned {
                        (m0 * nx + m4, m3 * ny + m5)
                    } else {
                        (m0 * nx + m2 * ny + m4, m1 * nx + m3 * ny + m5)
                    };
                    if has_cur {
                        if !dda_hairline_segment(
                            cur_dx, cur_dy, ndx, ndy, lw_px, min_seg_len_sq,
                            fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area,
                        ) {
                            let fb = [PathOp::MoveTo(cur_ux, cur_uy), PathOp::LineTo(nx, ny)];
                            accumulate_stroke_ops_batch(
                                &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                                area, delta, delta_used,
                            );
                        }
                    }
                    cur_ux = nx;
                    cur_uy = ny;
                    cur_dx = ndx;
                    cur_dy = ndy;
                    has_cur = true;
                }
                b'h' if n_nums == 0 => {
                    if has_cur {
                        if !dda_hairline_segment(
                            cur_dx, cur_dy, start_dx, start_dy, lw_px, min_seg_len_sq,
                            fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area,
                        ) {
                            let fb = [PathOp::MoveTo(cur_ux, cur_uy), PathOp::LineTo(start_ux, start_uy)];
                            accumulate_stroke_ops_batch(
                                &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                                area, delta, delta_used,
                            );
                        }
                        cur_ux = start_ux;
                        cur_uy = start_uy;
                        cur_dx = start_dx;
                        cur_dy = start_dy;
                    }
                }
                b'c' if n_nums == 6 => {
                    let (nx, ny) = (nums[4], nums[5]);
                    let (ndx, ndy) = if axis_aligned {
                        (m0 * nx + m4, m3 * ny + m5)
                    } else {
                        (m0 * nx + m2 * ny + m4, m1 * nx + m3 * ny + m5)
                    };
                    if has_cur {
                        let (c1x, c1y, c2x, c2y) = if axis_aligned {
                            (m0 * nums[0] + m4, m3 * nums[1] + m5, m0 * nums[2] + m4, m3 * nums[3] + m5)
                        } else {
                            (
                                m0 * nums[0] + m2 * nums[1] + m4,
                                m1 * nums[0] + m3 * nums[1] + m5,
                                m0 * nums[2] + m2 * nums[3] + m4,
                                m1 * nums[2] + m3 * nums[3] + m5,
                            )
                        };
                        let vx = ndx - cur_dx;
                        let vy = ndy - cur_dy;
                        let len2 = vx * vx + vy * vy;
                        let d1x = c1x - cur_dx;
                        let d1y = c1y - cur_dy;
                        let d2x = c2x - cur_dx;
                        let d2y = c2y - cur_dy;
                        let cr1 = d1x * vy - d1y * vx;
                        let cr2 = d2x * vy - d2y * vx;
                        let dot1 = d1x * vx + d1y * vy;
                        let dot2 = d2x * vx + d2y * vy;
                        let is_flat = len2 > 1e-12
                            && dot1 >= -1e-6 * len2
                            && dot1 <= 1.000001 * len2
                            && dot2 >= -1e-6 * len2
                            && dot2 <= 1.000001 * len2
                            && cr1 * cr1 <= 0.01 * len2
                            && cr2 * cr2 <= 0.01 * len2;
                        if !(is_flat
                            && dda_hairline_segment(
                                cur_dx, cur_dy, ndx, ndy, lw_px, min_seg_len_sq,
                                fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area,
                            ))
                        {
                            let fb = [
                                PathOp::MoveTo(cur_ux, cur_uy),
                                PathOp::CubicTo(nums[0], nums[1], nums[2], nums[3], nx, ny),
                            ];
                            accumulate_stroke_ops_batch(
                                &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                                area, delta, delta_used,
                            );
                        }
                    }
                    cur_ux = nx;
                    cur_uy = ny;
                    cur_dx = ndx;
                    cur_dy = ndy;
                    has_cur = true;
                }
                b'v' if n_nums == 4 => {
                    let (nx, ny) = (nums[2], nums[3]);
                    let (ndx, ndy) = if axis_aligned {
                        (m0 * nx + m4, m3 * ny + m5)
                    } else {
                        (m0 * nx + m2 * ny + m4, m1 * nx + m3 * ny + m5)
                    };
                    if has_cur {
                        let (c2x, c2y) = if axis_aligned {
                            (m0 * nums[0] + m4, m3 * nums[1] + m5)
                        } else {
                            (m0 * nums[0] + m2 * nums[1] + m4, m1 * nums[0] + m3 * nums[1] + m5)
                        };
                        let vx = ndx - cur_dx;
                        let vy = ndy - cur_dy;
                        let len2 = vx * vx + vy * vy;
                        let d2x = c2x - cur_dx;
                        let d2y = c2y - cur_dy;
                        let cr2 = d2x * vy - d2y * vx;
                        let dot2 = d2x * vx + d2y * vy;
                        let is_flat = len2 > 1e-12
                            && dot2 >= -1e-6 * len2
                            && dot2 <= 1.000001 * len2
                            && cr2 * cr2 <= 0.01 * len2;
                        if !(is_flat
                            && dda_hairline_segment(
                                cur_dx, cur_dy, ndx, ndy, lw_px, min_seg_len_sq,
                                fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area,
                            ))
                        {
                            let fb = [
                                PathOp::MoveTo(cur_ux, cur_uy),
                                PathOp::CubicTo(cur_ux, cur_uy, nums[0], nums[1], nx, ny),
                            ];
                            accumulate_stroke_ops_batch(
                                &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                                area, delta, delta_used,
                            );
                        }
                    }
                    cur_ux = nx;
                    cur_uy = ny;
                    cur_dx = ndx;
                    cur_dy = ndy;
                    has_cur = true;
                }
                b'y' if n_nums == 4 => {
                    let (nx, ny) = (nums[2], nums[3]);
                    let (ndx, ndy) = if axis_aligned {
                        (m0 * nx + m4, m3 * ny + m5)
                    } else {
                        (m0 * nx + m2 * ny + m4, m1 * nx + m3 * ny + m5)
                    };
                    if has_cur {
                        let (c1x, c1y) = if axis_aligned {
                            (m0 * nums[0] + m4, m3 * nums[1] + m5)
                        } else {
                            (m0 * nums[0] + m2 * nums[1] + m4, m1 * nums[0] + m3 * nums[1] + m5)
                        };
                        let vx = ndx - cur_dx;
                        let vy = ndy - cur_dy;
                        let len2 = vx * vx + vy * vy;
                        let d1x = c1x - cur_dx;
                        let d1y = c1y - cur_dy;
                        let cr1 = d1x * vy - d1y * vx;
                        let dot1 = d1x * vx + d1y * vy;
                        let is_flat = len2 > 1e-12
                            && dot1 >= -1e-6 * len2
                            && dot1 <= 1.000001 * len2
                            && cr1 * cr1 <= 0.01 * len2;
                        if !(is_flat
                            && dda_hairline_segment(
                                cur_dx, cur_dy, ndx, ndy, lw_px, min_seg_len_sq,
                                fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area,
                            ))
                        {
                            let fb = [
                                PathOp::MoveTo(cur_ux, cur_uy),
                                PathOp::CubicTo(nums[0], nums[1], nx, ny, nx, ny),
                            ];
                            accumulate_stroke_ops_batch(
                                &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                                area, delta, delta_used,
                            );
                        }
                    }
                    cur_ux = nx;
                    cur_uy = ny;
                    cur_dx = ndx;
                    cur_dy = ndy;
                    has_cur = true;
                }
                _ => return false,
            }
        } else if op_len == 2 && b == b'r' && unsafe { *ptr.add(s + 1) } == b'e' && n_nums == 4 {
            let (rx, ry, rw, rh) = (nums[0], nums[1], nums[2], nums[3]);
            if axis_aligned {
                let p0x = m0 * rx + m4;
                let p0y = m3 * ry + m5;
                let p2x = p0x + m0 * rw;
                let p2y = p0y + m3 * rh;
                let w_px = (p2x - p0x).abs();
                let h_px = (p2y - p0y).abs();
                let min_len = lw_px * 2.0;
                if w_px >= min_len
                    && h_px >= min_len
                    && p0x >= fx0 && p0x < fx1 && p2x >= fx0 && p2x < fx1
                    && p0y >= fy0 && p0y < fy1 && p2y >= fy0 && p2y < fy1
                {
                    let ix0 = p0x as usize;
                    let ix1 = p2x as usize;
                    let iy0 = p0y as usize;
                    let iy1 = p2y as usize;
                    if ix0 == ix1 && iy0 == iy1 {
                        unsafe {
                            *area.get_unchecked_mut((iy0 - by0) * stride + (ix0 - bx0)) +=
                                (2.0 * (w_px + h_px) * lw_px) as f32;
                        }
                    } else {
                        let _ = dda_hairline_segment(p0x, p0y, p2x, p0y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                        let _ = dda_hairline_segment(p2x, p0y, p2x, p2y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                        let _ = dda_hairline_segment(p2x, p2y, p0x, p2y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                        let _ = dda_hairline_segment(p0x, p2y, p0x, p0y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                    }
                } else {
                    let ok0 = dda_hairline_segment(p0x, p0y, p2x, p0y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                    let ok1 = dda_hairline_segment(p2x, p0y, p2x, p2y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                    let ok2 = dda_hairline_segment(p2x, p2y, p0x, p2y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                    let ok3 = dda_hairline_segment(p0x, p2y, p0x, p0y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                    if !(ok0 && ok1 && ok2 && ok3) {
                        let fb = [
                            PathOp::MoveTo(rx, ry),
                            PathOp::LineTo(rx + rw, ry),
                            PathOp::LineTo(rx + rw, ry + rh),
                            PathOp::LineTo(rx, ry + rh),
                            PathOp::Close,
                        ];
                        accumulate_stroke_ops_batch(
                            &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                            bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                            area, delta, delta_used,
                        );
                    }
                }
                cur_ux = rx;
                cur_uy = ry;
                start_ux = rx;
                start_uy = ry;
                cur_dx = p0x;
                cur_dy = p0y;
                start_dx = p0x;
                start_dy = p0y;
                has_cur = true;
            } else {
                let p0x = m0 * rx + m2 * ry + m4;
                let p0y = m1 * rx + m3 * ry + m5;
                let dwx = m0 * rw;
                let dwy = m1 * rw;
                let dhx = m2 * rh;
                let dhy = m3 * rh;
                let p1x = p0x + dwx;
                let p1y = p0y + dwy;
                let p2x = p1x + dhx;
                let p2y = p1y + dhy;
                let p3x = p0x + dhx;
                let p3y = p0y + dhy;
                let ok0 = dda_hairline_segment(p0x, p0y, p1x, p1y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                let ok1 = dda_hairline_segment(p1x, p1y, p2x, p2y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                let ok2 = dda_hairline_segment(p2x, p2y, p3x, p3y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                let ok3 = dda_hairline_segment(p3x, p3y, p0x, p0y, lw_px, min_seg_len_sq, fx0, fx1, fy0, fy1, bx0, by0, bx1, by1, stride, area);
                if !(ok0 && ok1 && ok2 && ok3) {
                    let fb = [
                        PathOp::MoveTo(rx, ry),
                        PathOp::LineTo(rx + rw, ry),
                        PathOp::LineTo(rx + rw, ry + rh),
                        PathOp::LineTo(rx, ry + rh),
                        PathOp::Close,
                    ];
                    accumulate_stroke_ops_batch(
                        &fb, ctm, &[], 0.0, 1.0, lw_px, line_cap, line_join, miter_limit,
                        bx0, by0, bw, bx1, by1, stride, sub_scratch, dash_scratch,
                        area, delta, delta_used,
                    );
                }
                cur_ux = rx;
                cur_uy = ry;
                start_ux = rx;
                start_uy = ry;
                cur_dx = p0x;
                cur_dy = p0y;
                start_dx = p0x;
                start_dy = p0y;
                has_cur = true;
            }
        } else {
            return false;
        }
        n_nums = 0;
    }
    n_nums == 0
}

/// Stream-parse a pure path-construction chunk in L2-resident ~2048-op batches, invoking `on_batch`
/// on each batch of complete subpaths (ZERO giant 180 MB `Vec<PathOp>` allocation!).
fn parse_path_ops_chunk_batched<F>(
    data: &[u8],
    require_first_moveto: bool,
    init_state: Option<(f64, f64, f64, f64)>,
    mut on_batch: F,
) -> bool
where
    F: FnMut(&[PathOp]),
{
    let mut path = Path {
        ops: Vec::with_capacity(2560),
        cur_x: 0.0,
        cur_y: 0.0,
        start_x: 0.0,
        start_y: 0.0,
        has_cur: false,
    };
    if let Some((cx, cy, sx, sy)) = init_state {
        path.cur_x = cx;
        path.cur_y = cy;
        path.start_x = sx;
        path.start_y = sy;
        path.has_cur = true;
    }

    let len = data.len();
    let mut pos = 0usize;
    let mut nums = [0.0f64; 8];
    let mut n_nums = 0usize;
    let mut saw_first_op = false;

    while pos < len {
        while pos < len && is_whitespace(data[pos]) {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = data[pos];
        if b.is_ascii_digit() || b == b'.' || b == b'+' || b == b'-' {
            let (val, end_pos, ok) = fast_parse_number(data, pos);
            if !ok || n_nums >= 8 {
                return false;
            }
            nums[n_nums] = val;
            n_nums += 1;
            pos = end_pos;
            continue;
        }
        let s = pos;
        while pos < len && !is_whitespace(data[pos]) && !is_delimiter(data[pos]) {
            pos += 1;
        }
        let op = &data[s..pos];
        if !saw_first_op {
            saw_first_op = true;
            if require_first_moveto && op != b"m" && op != b"re" {
                return false;
            }
        }
        // Flush completed subpaths when batch crosses ~2048 ops (only right before a new `m` or `re`!)
        if path.ops.len() >= 2048 && (op == b"m" || op == b"re") {
            on_batch(&path.ops);
            path.ops.clear();
        }
        match op {
            b"m" if n_nums == 2 => path.move_to(nums[0], nums[1]),
            b"l" if n_nums == 2 => path.line_to(nums[0], nums[1]),
            b"c" if n_nums == 6 => {
                path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
            }
            b"v" if n_nums == 4 => {
                let (cx, cy) = (path.cur_x, path.cur_y);
                path.cubic_to(cx, cy, nums[0], nums[1], nums[2], nums[3]);
            }
            b"y" if n_nums == 4 => {
                path.cubic_to(nums[0], nums[1], nums[2], nums[3], nums[2], nums[3]);
            }
            b"h" if n_nums == 0 => path.close(),
            b"re" if n_nums == 4 => path.rect(nums[0], nums[1], nums[2], nums[3]),
            _ => return false,
        }
        n_nums = 0;
    }
    if n_nums != 0 {
        return false;
    }
    if !path.ops.is_empty() {
        on_batch(&path.ops);
    }
    true
}

impl<'a> Interpreter<'a> {
    /// 10-core parallel parser for giant pure path-construction runs (`>= 2 MB` of `m/l/c/v/y/h/re`).
    /// When the run is immediately followed by `S` (stroke) with no pattern/pending-clip, parses and
    /// strokes in L2-resident batches directly into thread-local `area`/`delta` buffers (ZERO 360 MB
    /// intermediate `PathOp` allocation or copy!).
    fn try_parallel_path_run_or_stroke(&mut self, slice: &[u8]) -> std::result::Result<usize, usize> {
        if slice.len() < 1024 * 1024 {
            return Err(slice.len());
        }
        let n_threads = crate::pool::num_threads();
        if n_threads < 2 {
            return Err(slice.len());
        }

        // Fast 128-byte probe to reject non-path content in <100 ns!
        let probe = &slice[..128];
        let mut prev = 0u8;
        for &b in probe {
            if !is_pure_path_byte(b) || (prev == b'c' && b == b'm') {
                return Err(256 * 1024);
            }
            prev = b;
        }

        // Parallel scan to find the earliest non-path byte or `cm` across `slice` (~1.5 ms for 120 MB!)
        let chunk_sz = (slice.len() + n_threads - 1) / n_threads;
        let n_scan = (slice.len() + chunk_sz - 1) / chunk_sz;
        let stops: Vec<std::sync::atomic::AtomicUsize> = (0..n_scan)
            .map(|_| std::sync::atomic::AtomicUsize::new(usize::MAX))
            .collect();
        crate::pool::parallel_for(n_scan, |tid| {
            let s0 = tid * chunk_sz;
            let s1 = (s0 + chunk_sz).min(slice.len());
            let mut p = if s0 > 0 { slice[s0 - 1] } else { 0u8 };
            for i in s0..s1 {
                let b = slice[i];
                if !is_pure_path_byte(b) || (p == b'c' && b == b'm') {
                    stops[tid].store(i, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                p = b;
            }
        });
        let mut raw_end = slice.len();
        for st in &stops {
            let v = st.load(std::sync::atomic::Ordering::Relaxed);
            if v < raw_end {
                raw_end = v;
            }
        }
        if raw_end < 1024 * 1024 {
            return Err(raw_end.max(256 * 1024));
        }

        // Backtrack to the end of the last complete `h` or `re` operator before `raw_end`
        let Some(end) = rfind_subpath_end_cut(slice, raw_end) else {
            return Err(raw_end);
        };
        if end < 1024 * 1024 {
            return Err(raw_end);
        }

        // Partition `[0..end]` into ~4× oversubscribed chunks cleanly at `h`/`re` boundaries
        // (bounding each search window to `[approx .. approx + step]` so an `l`-only giant subpath
        // without intermediate `h`/`re` is scanned at most ONCE instead of O(target_chunks * end)!).
        let target_chunks = (n_threads * 4).min(end / (1024 * 1024)).max(n_threads);
        let step = end / target_chunks;
        let mut cuts = Vec::with_capacity(target_chunks + 1);
        cuts.push(0usize);
        for t in 1..target_chunks {
            let approx = t * step;
            if approx <= cuts.last().copied().unwrap_or(0) + 65536 {
                continue;
            }
            let win_end = (approx + step).min(end);
            if let Some(c) = find_subpath_end_cut(slice, approx, win_end) {
                if c > cuts.last().copied().unwrap_or(0) + 65536 && c + 1024 < end {
                    cuts.push(c);
                }
            }
        }
        cuts.push(end);
        let k = cuts.len() - 1;
        if k < 2 {
            return Err(raw_end);
        }

        // Check if `[0..end]` is immediately followed by `S` (stroke) -> ZERO-ALLOC Direct Parse-and-Stroke!
        let mut after = end;
        while after < slice.len() && is_whitespace(slice[after]) {
            after += 1;
        }
        let is_direct_stroke = after < slice.len()
            && slice[after] == b'S'
            && (after + 1 == slice.len()
                || is_whitespace(slice[after + 1])
                || is_delimiter(slice[after + 1]))
            && self.pending_clip.is_none()
            && self.state.stroke_pattern.is_none()
            && self.hidden_depth == 0;

        if is_direct_stroke {
            let bbox = self.clip_bbox();
            let bx0 = bbox[0].min(self.surface.width);
            let by0 = bbox[1].min(self.surface.height);
            let bx1 = bbox[2].min(self.surface.width);
            let by1 = bbox[3].min(self.surface.height);
            if bx0 < bx1 && by0 < by1 {
                let bw = bx1 - bx0;
                let bh = by1 - by0;
                let stride = bw + 1;
                let buf_len = bh * stride;
                let scale = self.state.ctm.avg_scale();
                let lw_px = if self.state.line_width == 0.0 { 1.0 } else { (self.state.line_width * scale).max(1e-6) };
                let (_, duty) = dash_subpaths(
                    &[],
                    &self.state.dash_array,
                    self.state.dash_phase,
                    scale,
                    self.state.line_cap,
                    lw_px,
                    None,
                );

                let ctm = self.state.ctm;
                let dash_array = &self.state.dash_array;
                let dash_phase = self.state.dash_phase;
                let line_cap = self.state.line_cap;
                let line_join = self.state.line_join;
                let miter_limit = self.state.miter_limit;
                let init0 = if self.path.has_cur {
                    Some((
                        self.path.cur_x,
                        self.path.cur_y,
                        self.path.start_x,
                        self.path.start_y,
                    ))
                } else {
                    None
                };
                let prior_ops = &self.path.ops;
                // Pre-slice `prior_ops` into subpath-aligned batches so ALL workers share prior ops in parallel!
                let mut prior_cuts: Vec<usize> = Vec::new();
                if !prior_ops.is_empty() {
                    prior_cuts.push(0);
                    let mut cur = 0usize;
                    while cur < prior_ops.len() {
                        let mut be = (cur + 4096).min(prior_ops.len());
                        while be < prior_ops.len() && !matches!(prior_ops[be], PathOp::MoveTo(_, _)) {
                            be += 1;
                        }
                        prior_cuts.push(be);
                        cur = be;
                    }
                }
                let n_prior_batches = prior_cuts.len().saturating_sub(1);
                let next_prior = std::sync::atomic::AtomicUsize::new(0);
                let prior_cuts_ref = &prior_cuts;
                let cuts_ref = &cuts;
                let work_bytes = end + prior_ops.len() * 24;
                let ideal_workers = (work_bytes / (1_500_000)).clamp(1, n_threads);
                let n_workers = ideal_workers.min(k.max(n_prior_batches).max(1));
                let next_chunk = std::sync::atomic::AtomicUsize::new(0);
                let failed = std::sync::atomic::AtomicBool::new(false);
                let hairline_fast = dash_array.is_empty() && lw_px <= 0.35;

                while self.stroke_pool.len() < n_workers {
                    self.stroke_pool.push((Vec::new(), Vec::new()));
                }
                let partials: Vec<std::sync::Mutex<(Vec<f32>, Vec<f32>, bool)>> = (0..n_workers)
                    .map(|wid| {
                        let (a, d) = std::mem::take(&mut self.stroke_pool[wid]);
                        std::sync::Mutex::new((a, d, false))
                    })
                    .collect();

                crate::pool::parallel_for(n_workers, |wid| {
                    let (mut area, mut delta, _) = std::mem::take(&mut *partials[wid].lock().unwrap());
                    if area.len() != buf_len {
                        area = vec![0.0f32; buf_len];
                    } else {
                        area.fill(0.0);
                    }
                    let mut delta_used = false;
                    let mut sub_scratch: Vec<Subpath> = Vec::with_capacity(64);
                    let mut dash_scratch: Vec<Subpath> = Vec::with_capacity(64);

                    // All workers steal batches from any ops already accumulated in `self.path` (prior streams!)
                    loop {
                        let pid = next_prior.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if pid >= n_prior_batches {
                            break;
                        }
                        let b0 = prior_cuts_ref[pid];
                        let b1 = prior_cuts_ref[pid + 1];
                        accumulate_stroke_ops_batch(
                            &prior_ops[b0..b1],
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
                    }

                    // Dynamic work-stealing loop over all `k` chunks using this worker's pooled buffer!
                    loop {
                        if failed.load(std::sync::atomic::Ordering::Relaxed) {
                            *partials[wid].lock().unwrap() = (area, delta, delta_used);
                            return;
                        }
                        let cid = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if cid >= k {
                            break;
                        }
                        let chunk = &slice[cuts_ref[cid]..cuts_ref[cid + 1]];
                        let ok = if hairline_fast {
                            stream_parse_hairline_dda(
                                chunk,
                                cid > 0,
                                if cid == 0 { init0 } else { None },
                                ctm, lw_px, line_cap, line_join, miter_limit,
                                bx0, by0, bw, bx1, by1, stride,
                                &mut sub_scratch, &mut dash_scratch,
                                &mut area, &mut delta, &mut delta_used,
                            )
                        } else {
                            parse_path_ops_chunk_batched(
                                chunk,
                                cid > 0,
                                if cid == 0 { init0 } else { None },
                                |batch| {
                                    accumulate_stroke_ops_batch(
                                        batch,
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
                                },
                            )
                        };
                        if !ok {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            *partials[wid].lock().unwrap() = (area, delta, delta_used);
                            return;
                        }
                    }
                    *partials[wid].lock().unwrap() = (area, delta, delta_used);
                });

                let mut buffers = Vec::with_capacity(n_workers);
                let all_ok = !failed.load(std::sync::atomic::Ordering::Relaxed);
                for m in partials {
                    buffers.push(m.into_inner().unwrap());
                }
                if all_ok {
                    self.path.clear();
                    if duty > 0.0 {
                        if self.dash_layer.active {
                            self.ensure_clip_materialized();
                            self.dash_layer
                                .flush(&mut self.surface, self.state.clip.as_deref());
                        }
                        self.flush_pending_clip_fill();
                        self.ensure_clip_materialized();
                        let mask = reduce_stroke_buffers_to_mask(&buffers, bx0, by0, bx1, by1);
                        let rgb = self.state.stroke_rgb();
                        fill_surface_solid(
                            &mut self.surface,
                            &mask,
                            rgb,
                            self.state.stroke_alpha * duty,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                    }
                    for (wid, (a, d, _)) in buffers.into_iter().enumerate() {
                        self.stroke_pool[wid] = (a, d);
                    }
                    return Ok(after + 1);
                }
                for (wid, (a, d, _)) in buffers.into_iter().enumerate() {
                    self.stroke_pool[wid] = (a, d);
                }
            }
        }

        // Fallback: parallel parse into `self.path.ops` (e.g. multi-stream open path or followed by `f`/`f*`)
        let init0 = if self.path.has_cur {
            Some((
                self.path.cur_x,
                self.path.cur_y,
                self.path.start_x,
                self.path.start_y,
            ))
        } else {
            None
        };
        let results: Vec<std::sync::Mutex<Option<Path>>> =
            (0..k).map(|_| std::sync::Mutex::new(None)).collect();
        crate::pool::parallel_for(k, |i| {
            let chunk = &slice[cuts[i]..cuts[i + 1]];
            let parsed = parse_path_ops_chunk(chunk, i > 0, if i == 0 { init0 } else { None });
            *results[i].lock().unwrap() = parsed;
        });

        let mut parts: Vec<Path> = Vec::with_capacity(k);
        let mut add_ops = 0usize;
        for m in results {
            let Some(p) = m.into_inner().unwrap() else {
                return Err(raw_end);
            };
            add_ops += p.ops.len();
            parts.push(p);
        }

        let base_len = self.path.ops.len();
        self.path.ops.reserve(add_ops);
        unsafe {
            self.path.ops.set_len(base_len + add_ops);
        }
        let mut offs = Vec::with_capacity(k);
        let mut cur = base_len;
        for p in &parts {
            offs.push(cur);
            cur += p.ops.len();
        }
        let dst_ptr = self.path.ops.as_mut_ptr() as usize;
        let parts_ref = &parts;
        let offs_ref = &offs;
        crate::pool::parallel_for(k, |i| {
            let src = &parts_ref[i].ops;
            let off = offs_ref[i];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (dst_ptr as *mut PathOp).add(off),
                    src.len(),
                );
            }
        });

        if let Some(last) = parts.iter().rev().find(|p| p.has_cur) {
            self.path.cur_x = last.cur_x;
            self.path.cur_y = last.cur_y;
            self.path.start_x = last.start_x;
            self.path.start_y = last.start_y;
            self.path.has_cur = true;
        }

        Ok(end)
    }
}

/// Deterministic FNV-1a hash of the graphics state properties inherited by a Form XObject
/// (fill/stroke RGB, line width/cap/join/miter, dash array/phase) so Form caches never alias
/// calls that differ in inherited color or stroke styling (ISO 32000 §8.10).
fn inherited_form_state_hash(st: &GraphicsState) -> u64 {
    inherited_form_state_hash_with(st, true)
}

/// `with_alpha = false` for rasters drawn with the alpha constants reset (isolated groups, object
/// layers): the caller's `ca`/`CA` only apply when the finished raster is composited.
fn inherited_form_state_hash_with(st: &GraphicsState, with_alpha: bool) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    #[inline(always)]
    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    }
    let frgb = st.fill_rgb();
    let srgb = st.stroke_rgb();
    for &c in &frgb {
        mix(&mut h, (c.clamp(0.0, 1.0) * 65535.0).round() as u64);
    }
    for &c in &srgb {
        mix(&mut h, (c.clamp(0.0, 1.0) * 65535.0).round() as u64);
    }
    // `A3-ALTO-15`: include fill/stroke alpha, text leading, transfer fn, and CS discriminants!
    if with_alpha {
        mix(&mut h, st.fill_alpha.to_bits() as u64);
        mix(&mut h, st.stroke_alpha.to_bits() as u64);
    }
    mix(&mut h, st.text.leading.to_bits());
    mix(&mut h, st.fill_cs.is_none_colorant() as u64);
    mix(&mut h, st.stroke_cs.is_none_colorant() as u64);
    if let Some(ref tr) = st.transfer {
        mix(&mut h, Arc::as_ptr(tr) as usize as u64);
    }
    mix(&mut h, st.line_width.to_bits());
    mix(
        &mut h,
        ((st.line_cap as u64) << 8) | (st.line_join as u64),
    );
    mix(&mut h, st.miter_limit.to_bits());
    mix(&mut h, st.dash_phase.to_bits());
    mix(&mut h, st.dash_array.len() as u64);
    for &d in st.dash_array.iter().take(16) {
        mix(&mut h, d.to_bits());
    }
    mix(&mut h, st.text.font_size.to_bits());
    mix(&mut h, st.text.char_space.to_bits());
    mix(&mut h, st.text.word_space.to_bits());
    mix(&mut h, st.text.h_scale.to_bits());
    mix(&mut h, st.text.rise.to_bits());
    mix(&mut h, st.text.render_mode as u64);
    for &b in st.text.font_name.iter().take(32) {
        mix(&mut h, b as u64);
    }
    if let Some(ref rf) = st.text.resolved_font {
        mix(&mut h, Arc::as_ptr(rf) as usize as u64);
    }
    h
}

/// Inspect a Type 3 CharProc stream header for `wx wy llx lly urx ury d1` (`A3-ALTO-08`).
/// Returns `Some([llx, lly, urx, ury])` if the glyph uses `d1` (uncolored), or `None` for `d0`/other.
fn parse_type3_d1_bbox(body: &[u8]) -> Option<[f64; 4]> {
    let mut lex = Lexer::new(body, 0);
    let mut nums: Vec<f64> = Vec::with_capacity(8);
    for _ in 0..32 {
        lex.skip_ws_and_comments();
        if lex.pos >= body.len() {
            break;
        }
        let b = body[lex.pos];
        if b == b'(' || b == b'<' || b == b'[' || b == b'/' {
            break;
        }
        let w = lex.read_word();
        if w.is_empty() {
            break;
        }
        if w == b"d1" {
            if nums.len() >= 6 {
                let n = nums.len();
                return Some([nums[n - 4], nums[n - 3], nums[n - 2], nums[n - 1]]);
            }
            return Some([0.0, 0.0, 0.0, 0.0]);
        }
        if w == b"d0" {
            return None;
        }
        if let Some(v) = crate::pdf::lexer::parse_f64_pdf(w) {
            nums.push(v);
        } else {
            break;
        }
    }
    None
}

#[inline]
fn subpaths_clamped_bbox(subs: &[Subpath], clip_bbox: [usize; 4]) -> Option<[usize; 4]> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for sp in subs {
        if sp.pts.len() < 2 {
            continue;
        }
        for &(x, y) in &sp.pts {
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return None;
    }
    let x0 = (min_x.floor().max(0.0) as usize).max(clip_bbox[0]).min(clip_bbox[2]);
    let y0 = (min_y.floor().max(0.0) as usize).max(clip_bbox[1]).min(clip_bbox[3]);
    let x1 = (max_x.ceil().max(0.0) as usize).max(x0).min(clip_bbox[2]);
    let y1 = (max_y.ceil().max(0.0) as usize).max(y0).min(clip_bbox[3]);
    if x0 < x1 && y0 < y1 {
        Some([x0, y0, x1, y1])
    } else {
        None
    }
}

fn rasterize_glyph_mask(
    cg: &crate::font::CachedGlyph,
    sx: f64,
    sy: f64,
    off_x: f64,
    off_y: f64,
    flat_tol: f64,
    faux_bold: Option<(f64, u8, u8, f64)>,
    subs: &mut Vec<Subpath>,
) -> Arc<CachedGlyphMask> {
    let x_a = cg.bbox[0] * sx + off_x;
    let x_b = cg.bbox[2] * sx + off_x;
    let y_a = cg.bbox[1] * sy + off_y;
    let y_b = cg.bbox[3] * sy + off_y;
    let pad = if let Some((lw_px, _, _, _)) = faux_bold {
        (lw_px * 2.0).ceil().clamp(2.0, 24.0) as i64
    } else {
        2i64
    };
    let min_gx = (x_a.min(x_b).floor().clamp(-1e9, 1e9) as i64) - pad;
    let max_gx = (x_a.max(x_b).ceil().clamp(-1e9, 1e9) as i64) + pad;
    let min_gy = (y_a.min(y_b).floor().clamp(-1e9, 1e9) as i64) - pad;
    let max_gy = (y_a.max(y_b).ceil().clamp(-1e9, 1e9) as i64) + pad;
    let rw = max_gx.saturating_sub(min_gx).clamp(1, 512) as usize;
    let rh = max_gy.saturating_sub(min_gy).clamp(1, 512) as usize;
    let local_mat = Matrix([
        sx,
        0.0,
        0.0,
        sy,
        off_x - min_gx as f64,
        off_y - min_gy as f64,
    ]);
    flatten_path_into(&cg.path, local_mat, flat_tol, subs);
    if let Some((lw_px, cap, join, miter)) = faux_bold {
        let m_fill = rasterize_subpaths(subs, rw, rh, [0, 0, rw, rh], FillRule::NonZero);
        let sp_polys = stroke_to_polygons(subs, lw_px, cap, join, miter);
        let m_stroke =
            rasterize_subpaths_analytical(&sp_polys, rw, rh, [0, 0, rw, rh], FillRule::NonZero);
        match (m_fill, m_stroke) {
            (Some(mf), Some(ms)) => {
                let ux0 = mf.x0.min(ms.x0);
                let uy0 = mf.y0.min(ms.y0);
                let ux1 = mf.x1.max(ms.x1);
                let uy1 = mf.y1.max(ms.y1);
                let uw = ux1 - ux0;
                let uh = uy1 - uy0;
                let mut cov_f = vec![0.0f32; uw * uh];
                for r in mf.y0..mf.y1 {
                    let dst_r = (r - uy0) * uw;
                    let src_r = (r - mf.y0) * (mf.x1 - mf.x0);
                    for c in mf.x0..mf.x1 {
                        cov_f[dst_r + (c - ux0)] = mf.cov[src_r + (c - mf.x0)].clamp(0.0, 1.0);
                    }
                }
                for r in ms.y0..ms.y1 {
                    let dst_r = (r - uy0) * uw;
                    let src_r = (r - ms.y0) * (ms.x1 - ms.x0);
                    for c in ms.x0..ms.x1 {
                        let sa = ms.cov[src_r + (c - ms.x0)].clamp(0.0, 1.0);
                        let d = &mut cov_f[dst_r + (c - ux0)];
                        *d = (*d + sa - *d * sa).clamp(0.0, 1.0);
                    }
                }
                let cov_u8: Vec<u8> = cov_f.iter().map(|&c| (c * 255.0 + 0.5) as u8).collect();
                Arc::new(CachedGlyphMask {
                    dx: (ux0 as i64 + min_gx).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                    dy: (uy0 as i64 + min_gy).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                    w: uw,
                    h: uh,
                    cov: cov_u8,
                })
            }
            (Some(cm), None) | (None, Some(cm)) => {
                let cov_u8: Vec<u8> = cm
                    .cov
                    .iter()
                    .map(|&c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
                    .collect();
                Arc::new(CachedGlyphMask {
                    dx: (cm.x0 as i64 + min_gx).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                    dy: (cm.y0 as i64 + min_gy).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                    w: cm.x1 - cm.x0,
                    h: cm.y1 - cm.y0,
                    cov: cov_u8,
                })
            }
            (None, None) => Arc::new(CachedGlyphMask {
                dx: 0,
                dy: 0,
                w: 0,
                h: 0,
                cov: Vec::new(),
            }),
        }
    } else if let Some(cm) = rasterize_subpaths(subs, rw, rh, [0, 0, rw, rh], FillRule::NonZero) {
        let cov_u8: Vec<u8> = cm
            .cov
            .iter()
            .map(|&c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
            .collect();
        Arc::new(CachedGlyphMask {
            dx: (cm.x0 as i64 + min_gx).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            dy: (cm.y0 as i64 + min_gy).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            w: cm.x1 - cm.x0,
            h: cm.y1 - cm.y0,
            cov: cov_u8,
        })
    } else {
        Arc::new(CachedGlyphMask {
            dx: 0,
            dy: 0,
            w: 0,
            h: 0,
            cov: Vec::new(),
        })
    }
}

fn rasterize_pending_glyph(
    job: &PendingGlyphJob,
    subs: &mut Vec<Subpath>,
) -> Arc<CachedGlyphMask> {
    if job.is_type0 {
        if let Some(cg) = job.font.get_cid_fast(job.key_id) {
            rasterize_glyph_mask(
                cg,
                job.sx,
                job.sy,
                job.off_x,
                job.off_y,
                job.flat_tol,
                job.faux_bold,
                subs,
            )
        } else {
            let cg = job.font.get_cid_cached(job.key_id);
            rasterize_glyph_mask(
                &cg,
                job.sx,
                job.sy,
                job.off_x,
                job.off_y,
                job.flat_tol,
                job.faux_bold,
                subs,
            )
        }
    } else {
        let cg = job.font.get_simple_cached(job.key_id as u8);
        rasterize_glyph_mask(
            cg,
            job.sx,
            job.sy,
            job.off_x,
            job.off_y,
            job.flat_tol,
            job.faux_bold,
            subs,
        )
    }
}

fn blit_glyph_mask_serial(
    surface: &mut Surface,
    mask: &CachedGlyphMask,
    gx0: i64,
    gy0: i64,
    dx_lo: usize,
    dx_hi: usize,
    dy_lo: usize,
    dy_hi: usize,
    rgb: [f32; 3],
    opacity: f32,
    clip: Option<&ClipMask>,
) {
    let w = surface.width;
    let mr_start = (dy_lo as i64 - gy0) as usize;
    let mc_start = (dx_lo as i64 - gx0) as usize;
    let vis_w = dx_hi - dx_lo;
    let vis_h = dy_hi - dy_lo;
    let sr_u8 = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let sg_u8 = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let sb_u8 = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    const INV255: f32 = 1.0 / 255.0;
    if let Some(ref mut rgb8) = surface.rgb8 {
        if clip.is_none() && opacity >= 0.999 {
            let sr32 = sr_u8 as u32;
            let sg32 = sg_u8 as u32;
            let sb32 = sb_u8 as u32;
            for dr in 0..vis_h {
                let py = dy_lo + dr;
                let srow = py * w + dx_lo;
                let mrow = (mr_start + dr) * mask.w + mc_start;
                let cov_row = &mask.cov[mrow..mrow + vis_w];
                for (dc, &c8) in cov_row.iter().enumerate() {
                    if c8 == 0 {
                        continue;
                    }
                    let off = (srow + dc) * 3;
                    if c8 == 255 {
                        rgb8[off] = sr_u8;
                        rgb8[off + 1] = sg_u8;
                        rgb8[off + 2] = sb_u8;
                    } else {
                        let a = c8 as u32;
                        let inv = 255u32 - a;
                        rgb8[off] = ((sr32 * a + rgb8[off] as u32 * inv + 127) / 255) as u8;
                        rgb8[off + 1] = ((sg32 * a + rgb8[off + 1] as u32 * inv + 127) / 255) as u8;
                        rgb8[off + 2] = ((sb32 * a + rgb8[off + 2] as u32 * inv + 127) / 255) as u8;
                    }
                }
            }
        } else {
            for dr in 0..vis_h {
                let py = dy_lo + dr;
                let srow = py * w;
                let mrow = (mr_start + dr) * mask.w + mc_start;
                for dc in 0..vis_w {
                    let c8 = mask.cov[mrow + dc];
                    if c8 == 0 {
                        continue;
                    }
                    let px = dx_lo + dc;
                    let mut a_s = (c8 as f32 * INV255 * opacity).clamp(0.0, 1.0);
                    if let Some(cl) = clip {
                        a_s *= cl.alpha_at(px, py);
                        if a_s <= 1e-6 {
                            continue;
                        }
                    }
                    let off = (srow + px) * 3;
                    if a_s >= 0.99999 {
                        rgb8[off] = sr_u8;
                        rgb8[off + 1] = sg_u8;
                        rgb8[off + 2] = sb_u8;
                    } else {
                        blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                    }
                }
            }
        }
    } else {
        let premul = surface.premul;
        surface.mark_dirty_rows(dy_lo, dy_hi);
        for dr in 0..vis_h {
            let py = dy_lo + dr;
            let srow = py * w;
            let mrow = (mr_start + dr) * mask.w + mc_start;
            for dc in 0..vis_w {
                let c8 = mask.cov[mrow + dc];
                if c8 == 0 {
                    continue;
                }
                let px = dx_lo + dc;
                let mut a_s = (c8 as f32 * INV255 * opacity).clamp(0.0, 1.0);
                if let Some(cl) = clip {
                    a_s *= cl.alpha_at(px, py);
                    if a_s <= 1e-6 {
                        continue;
                    }
                }
                blend_f32_pixel(&mut surface.pixels[srow + px], rgb, a_s, premul);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolyWinRel {
    /// Zero edges of the polygon enter `win`, and `win` has winding coverage `0.0` everywhere.
    Outside,
    /// Zero edges of the polygon enter `win`, and `win` has winding coverage `1.0` everywhere.
    Inside,
    /// At least one edge of the polygon enters `win` (partial/boundary coverage inside `win`).
    Crossing,
}

/// O(V) Liang-Barsky segment-vs-AABB test + 1-point Jordan ray-cast winding classification.
fn classify_poly_vs_window(subpaths: &[Subpath], rule: FillRule, win: [usize; 4]) -> PolyWinRel {
    if win[0] >= win[2] || win[1] >= win[3] {
        return PolyWinRel::Outside;
    }
    let rx0 = win[0] as f64 - 1e-6;
    let ry0 = win[1] as f64 - 1e-6;
    let rx1 = win[2] as f64 + 1e-6;
    let ry1 = win[3] as f64 + 1e-6;
    let cx = 0.5 * (win[0] + win[2]) as f64;
    let cy = 0.5 * (win[1] + win[3]) as f64;
    let mut wind: i32 = 0;

    for sp in subpaths {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let (x0, y0) = sp.pts[i];
            let (x1, y1) = sp.pts[(i + 1) % n];

            // Fast AABB reject for segment vs `[rx0, rx1] x [ry0, ry1]`
            if !(x0.max(x1) < rx0 || x0.min(x1) > rx1 || y0.max(y1) < ry0 || y0.min(y1) > ry1) {
                let dx = x1 - x0;
                let dy = y1 - y0;
                let mut t0 = 0.0f64;
                let mut t1 = 1.0f64;
                let mut clip_1d = |p: f64, q: f64| -> bool {
                    if p.abs() < 1e-15 {
                        q >= 0.0
                    } else {
                        let r = q / p;
                        if p < 0.0 {
                            if r > t1 { return false; }
                            if r > t0 { t0 = r; }
                        } else {
                            if r < t0 { return false; }
                            if r < t1 { t1 = r; }
                        }
                        true
                    }
                };
                if clip_1d(-dx, x0 - rx0)
                    && clip_1d(dx, rx1 - x0)
                    && clip_1d(-dy, y0 - ry0)
                    && clip_1d(dy, ry1 - y0)
                    && t0 <= t1
                {
                    return PolyWinRel::Crossing;
                }
            }

            // Accumulate exact horizontal ray-cast winding from `(cx, cy)` to `(+inf, cy)`
            if y0 <= cy {
                if y1 > cy {
                    let x_int = x0 + (cy - y0) * (x1 - x0) / (y1 - y0);
                    if x_int > cx {
                        wind += 1;
                    }
                }
            } else if y1 <= cy {
                let x_int = x0 + (cy - y0) * (x1 - x0) / (y1 - y0);
                if x_int > cx {
                    wind -= 1;
                }
            }
        }
    }

    let inside = match rule {
        FillRule::NonZero => wind != 0,
        FillRule::EvenOdd => (wind & 1) != 0,
    };
    if inside {
        PolyWinRel::Inside
    } else {
        PolyWinRel::Outside
    }
}

/// Materialize `lc` (on top of optional `base_clip`) cropped strictly to `win`.
/// Returns `None` when the resulting clip covers `win` with 100% solid coverage `1.0` (unclipped!).
fn materialize_lazy_clip_window(
    w: usize,
    h: usize,
    base_clip: Option<&ClipMask>,
    lc: &crate::render::state::LazyClipChain,
    win: [usize; 4],
    scratch: &mut ClipScratch,
) -> Option<Arc<ClipMask>> {
    let base_bb = base_clip.map_or([0, 0, w, h], |c| c.bbox);
    let wx0 = win[0].max(lc.bbox[0]).max(base_bb[0]).min(w);
    let wy0 = win[1].max(lc.bbox[1]).max(base_bb[1]).min(h);
    let wx1 = win[2].min(lc.bbox[2]).min(base_bb[2]).min(w);
    let wy1 = win[3].min(lc.bbox[3]).min(base_bb[3]).min(h);
    if wx0 >= wx1 || wy0 >= wy1 {
        return Some(Arc::new(ClipMask::from_rect(w, h, [0.0, 0.0, 0.0, 0.0])));
    }
    let eff_win = [wx0, wy0, wx1, wy1];

    let mut crossing: Vec<(&[Subpath], FillRule)> = Vec::new();
    for (poly, rule) in &lc.polys {
        match classify_poly_vs_window(poly, *rule, eff_win) {
            PolyWinRel::Outside => {
                return Some(Arc::new(ClipMask::from_rect(w, h, [0.0, 0.0, 0.0, 0.0])));
            }
            PolyWinRel::Inside => {}
            PolyWinRel::Crossing => {
                crossing.push((poly.as_slice(), *rule));
            }
        }
    }

    if crossing.is_empty() {
        return match base_clip {
            None => None,
            Some(bc) => {
                if bc.is_rect() {
                    if let Some(r) = bc.rect {
                        if r[0] <= wx0 as f64 && r[1] <= wy0 as f64 && r[2] >= wx1 as f64 && r[3] >= wy1 as f64 {
                            return None;
                        }
                    }
                }
                Some(Arc::new(bc.clone()))
            }
        };
    }

    let mut mask = match base_clip {
        None => ClipMask::from_rect(w, h, [wx0 as f64, wy0 as f64, wx1 as f64, wy1 as f64]),
        Some(bc) => {
            if bc.is_rect() {
                let mut m = bc.clone();
                m.intersect_rect([wx0 as f64, wy0 as f64, wx1 as f64, wy1 as f64]);
                m
            } else {
                let mut m = bc.clone();
                if m.mask_w.saturating_mul(m.mask_h) > (wx1 - wx0).saturating_mul(wy1 - wy0).saturating_mul(2) {
                    let mut dummy = DeferredClipFill::new();
                    let rect_sp = Subpath {
                        pts: vec![
                            (wx0 as f64, wy0 as f64),
                            (wx1 as f64, wy0 as f64),
                            (wx1 as f64, wy1 as f64),
                            (wx0 as f64, wy1 as f64),
                        ],
                        closed: true,
                    };
                    intersect_clip_mask(&mut m, &[rect_sp], FillRule::NonZero, &mut dummy, scratch, None);
                }
                m
            }
        }
    };

    let mut dummy_def = DeferredClipFill::new();
    for (poly, rule) in crossing {
        intersect_clip_mask(&mut mask, poly, rule, &mut dummy_def, scratch, None);
        if mask.is_empty() {
            break;
        }
    }
    Some(Arc::new(mask))
}
