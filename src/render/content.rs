// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::color::ColorSpace;
use crate::error::Result;
use crate::font::PdfFont;
use crate::function::PdfFunction;
use crate::pdf::doc::{Document, PageInfo};
use crate::pdf::lexer::{is_delimiter, is_whitespace, parse_f64_pdf, parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj, PdfStream};
use crate::render::blend::{blend_rgb8_pixel, BlendMode, SoftMask, Surface};
use crate::render::path::{
    dash_subpaths, flatten_path, flatten_path_into, stroke_to_polygons, Path, PathOp, Subpath,
};
use crate::render::raster::{
    accumulate_stroke_ops_batch, fill_rect_fast, fill_subpaths_micro_direct, fill_surface_solid,
    flush_clip_pending_fill, intersect_clip_mask, rasterize_subpaths,
    rasterize_subpaths_analytical, reduce_stroke_buffers_to_mask, stroke_oriented_segment_fast,
    stroke_path_ops_parallel_analytical, stroke_subpaths_parallel_analytical, ClipScratch,
    DeferredClipFill, DeferredDashLayer, FillRule,
};
use crate::render::state::{ClipMask, GraphicsState, Matrix, MAX_GSTATE_DEPTH};
use crate::render::{CachedFormSurface, CachedGlyphMask, CompactStamp, RenderCache};

const MAX_FORM_DEPTH: usize = 32;
const MAX_IMAGE_PIXELS: u64 = 64_000_000; // cap for materialized images (gigapixel uses streaming!)

#[derive(Debug, Clone)]
enum ContentToken<'a> {
    Obj(PdfObj),
    Op(&'a [u8]),
    InlineImage {
        dict: Vec<(Vec<u8>, PdfObj)>,
        data: Vec<u8>,
    },
}

pub struct Interpreter<'a> {
    pub doc: &'a Document,
    pub cache: &'a mut RenderCache,
    pub surface: Surface,
    pub base_ctm: Matrix,
    pub state: GraphicsState,
    pub stack: Vec<GraphicsState>,
    pub path: Path,
    pub pending_clip: Option<FillRule>,
    pub text_clip_path: Path,
    pub form_depth: usize,
    /// Stack of visibility flags for BMC/BDC...EMC (false = hidden OCG/OCMD).
    pub oc_stack: Vec<bool>,
    pub hidden_depth: usize,
    pub bx_depth: usize,
    pub deferred_clip: DeferredClipFill,
    pub clip_scratch: ClipScratch,
    pub dash_layer: DeferredDashLayer,
    /// True inside a Type 3 CharProc after `d1` (ISO 32000 §9.6.5: color operators must be ignored).
    pub in_type3_d1: bool,
    /// Cached active `(resources_ptr, font_name, Arc<PdfFont>)` so 1M+ `Tf`/`Tj` calls do zero dict lookups!
    pub active_font: Option<(usize, Vec<u8>, Arc<PdfFont>)>,
    /// Reusable flattening scratch buffer (eliminates 1M+ `Vec<Subpath>` heap allocs in `abismo`/`cebolla`!).
    pub flat_scratch: Vec<Subpath>,
    /// Reusable text byte buffer for zero-alloc `(str) Tj` / `[ (str) ] TJ` fast paths!
    pub str_scratch: Vec<u8>,
}

impl<'a> Interpreter<'a> {
    pub fn render_page(
        doc: &'a Document,
        page: &PageInfo,
        max_side: usize,
        cache: &'a mut RenderCache,
    ) -> Result<crate::Pixmap> {
        let cb = page.crop_box;
        let wpt_raw = (cb[2] - cb[0]).abs().max(1e-3);
        let hpt_raw = (cb[3] - cb[1]).abs().max(1e-3);
        let (wpt, hpt) = if page.rotate == 90 || page.rotate == 270 {
            (hpt_raw, wpt_raw)
        } else {
            (wpt_raw, hpt_raw)
        };
        let (wpx, hpx) = crate::fit_pixels(wpt, hpt, max_side);
        let scale_x = wpx as f64 / wpt;
        let scale_y = hpx as f64 / hpt;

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

        let reused_rgb8 = std::mem::take(&mut cache.rgb8_buf);
        let mut interp = Self {
            doc,
            cache,
            surface: Surface::new_opaque_white_rgb8_reused(wpx, hpx, reused_rgb8),
            base_ctm,
            state: GraphicsState::new(base_ctm),
            stack: Vec::with_capacity(32),
            path: Path::new(),
            pending_clip: None,
            text_clip_path: Path::new(),
            form_depth: 0,
            oc_stack: Vec::new(),
            hidden_depth: 0,
            bx_depth: 0,
            deferred_clip: DeferredClipFill::new(),
            clip_scratch: ClipScratch::new(),
            dash_layer: DeferredDashLayer::new(),
            in_type3_d1: false,
            active_font: None,
            flat_scratch: Vec::with_capacity(8),
            str_scratch: Vec::with_capacity(128),
        };
        let parts = doc.read_page_content_parts(page, 1536 * 1024 * 1024)?;
        for part in &parts {
            interp.execute_stream(part, &page.resources)?;
        }
        interp.flush_pending_clip_fill();
        interp.render_annotations(page);
        let pm = interp.surface.to_pixmap();
        if !interp.surface.pixels.is_empty() {
            interp.cache.surface_buf = interp.surface.pixels;
        }
        Ok(pm)
    }

    #[inline]
    pub fn flush_pending_clip_fill(&mut self) {
        if self.dash_layer.active {
            self.surface.ensure_bg();
            self.dash_layer
                .flush(&mut self.surface, self.state.clip.as_deref());
        }
        if self.deferred_clip.is_active() {
            self.surface.ensure_bg();
            flush_clip_pending_fill(
                &mut self.deferred_clip,
                self.state.clip.as_deref(),
                &mut self.surface,
            );
        }
    }

    /// Zero-allocation fast content stream interpreter!
    /// Numeric operands & hot path/color/state/text operators (`m, l, c, v, y, h, re, f, f*, S, rg, RG,
    /// sc, SC, scn, SCN, g, G, k, K, w, J, j, M, q, Q, cm, W, W*, n, BT, ET, Td, TD, Tm, T*`) run on a
    /// stack `[f64; 8]` array with ZERO `PdfObj` allocations, falling back seamlessly to `Lexer` for
    /// names, strings, arrays, dicts, and inline images.
    pub fn execute_stream(&mut self, data: &[u8], resources: &PdfObj) -> Result<()> {
        // Invalidate raw-pointer font cache across stream boundaries: nested forms, soft masks,
        // Type 3 glyphs, and patterns pass stack-allocated `PdfObj` resources that can reuse the
        // exact same stack address across sequential invocations.
        self.active_font = None;
        // For huge top-level streams (>= 16 MB, e.g. `abismo` 515 MB / `helipuerto` 685 MB),
        // run our Blelloch parallel pure-segment executor across all CPU cores!
        let res = if data.len() >= 16 * 1024 * 1024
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

            // 10-core parallel parser (and direct parse+stroke!) for giant pure path-construction runs (>= 2 MB)!
            if self.form_depth == 0
                && operands.is_empty()
                && n_nums == 0
                && pos >= next_par_path_probe
                && len - pos >= 2 * 1024 * 1024
            {
                if let Some(consumed) = self.try_parallel_path_run_or_stroke(&data[pos..]) {
                    pos += consumed;
                    next_par_path_probe = pos;
                    continue;
                } else {
                    next_par_path_probe = pos + 256 * 1024;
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

            // Fast operator word (starts with non-delimiter, non-number)
            if !is_delimiter(b) {
                let start = pos;
                while pos < len && !is_whitespace(data[pos]) && !is_delimiter(data[pos]) {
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
                        n_nums = 0;
                        operands.clear();
                        let mut lex = Lexer::new(data, pos);
                        if let ContentToken::InlineImage { dict, data: img_data } =
                            read_inline_image(&mut lex)
                        {
                            pos = lex.pos;
                            if self.hidden_depth == 0 {
                                self.flush_pending_clip_fill();
                                self.draw_inline_image(&dict, &img_data, resources);
                            }
                        } else {
                            pos = lex.pos;
                        }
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
                                    if self.state.text.font_name.as_slice() != name_slice {
                                        self.state.text.font_name.clear();
                                        self.state.text.font_name.extend_from_slice(name_slice);
                                    }
                                    self.state.text.font_size = sz;
                                    pos = p_op + 2;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 2) `(literal) Tj` or `<hex> Tj` (zero `PdfObj::Str` allocation!)
            if (b == b'(' || (b == b'<' && pos + 1 < len && data[pos + 1] != b'<'))
                && operands.is_empty()
                && n_nums == 0
            {
                if let Some(p_after_str) = fast_read_string_into(data, pos, &mut self.str_scratch) {
                    let p_op = skip_ws_comments(data, p_after_str);
                    if p_op + 2 <= len
                        && data[p_op] == b'T'
                        && data[p_op + 1] == b'j'
                        && (p_op + 2 == len
                            || is_whitespace(data[p_op + 2])
                            || is_delimiter(data[p_op + 2]))
                    {
                        self.flush_pending_clip_fill();
                        if let Some(font) = self.resolve_current_font(resources) {
                            let tmp = std::mem::take(&mut self.str_scratch);
                            self.render_glyph_run(&font, &tmp, resources);
                            self.str_scratch = tmp;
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
                        self.flush_pending_clip_fill();
                        let font = self.resolve_current_font(resources);
                        let vertical = font.as_ref().map(|f| f.is_vertical()).unwrap_or(false);
                        let fs = self.state.text.font_size;
                        let hs = self.state.text.h_scale / 100.0;
                        let mut ap = pos + 1;
                        while ap < p_end_arr - 1 {
                            ap = skip_ws_comments(data, ap);
                            if ap >= p_end_arr - 1 {
                                break;
                            }
                            let ab = data[ap];
                            if ab == b'(' || ab == b'<' {
                                if let Some(next_p) =
                                    fast_read_string_into(data, ap, &mut self.str_scratch)
                                {
                                    if let Some(ref f) = font {
                                        let tmp = std::mem::take(&mut self.str_scratch);
                                        self.render_glyph_run(f, &tmp, resources);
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
        self.flush_pending_clip_fill();
        Ok(())
    }

    /// Blelloch-style parallel pure-segment content stream executor for giant streams (>= 16 MB).
    /// Partitions the stream at provably safe paint boundaries, verifies per-segment purity in parallel,
    /// renders contiguous pure runs onto local transparent surfaces across all 10 cores, and composites
    /// them in exact painter's order (associativity of Porter-Duff SrcOver!).
    fn execute_stream_parallel(&mut self, data: &[u8], resources: &PdfObj) -> Result<()> {
        let n_threads = crate::pool::num_threads();
        let target_segs = (n_threads * 4).min(data.len() / (2 * 1024 * 1024)).max(2);
        let seg_size = data.len() / target_segs;

        // 1) Find provably safe top-level paint boundaries (`f`, `S`, `ET` with empty path & bt_depth==0)
        let mut cuts = Vec::with_capacity(target_segs + 1);
        cuts.push(0usize);
        for i in 1..target_segs {
            let approx = i * seg_size;
            if approx <= *cuts.last().unwrap() + 512 * 1024 {
                continue;
            }
            if let Some(c) = find_safe_paint_cut(data, approx, (approx + 4 * 1024 * 1024).min(data.len())) {
                if c > *cuts.last().unwrap() + 512 * 1024 && c + 64 * 1024 < data.len() {
                    cuts.push(c);
                }
            }
        }
        // Add an extra near-tail cut so a tiny trailing witness block (e.g. final 80 KB with `q W Q`)
        // doesn't force the entire final 15 MB segment into serial execution!
        if data.len() > 2 * 1024 * 1024 {
            let near_tail = data.len() - 512 * 1024;
            if near_tail > *cuts.last().unwrap() + 512 * 1024 {
                if let Some(c) = find_safe_paint_cut(data, near_tail, data.len() - 64 * 1024) {
                    if c > *cuts.last().unwrap() + 512 * 1024 {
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
                    for (_, v) in entries {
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
        let mut layer_pool: Vec<Vec<[f32; 4]>> = Vec::with_capacity(n_threads);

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
                    },
                    base_ctm,
                    state: states_ref[k].clone(),
                    stack: Vec::with_capacity(8),
                    path: Path::new(),
                    pending_clip: None,
                    text_clip_path: Path::new(),
                    form_depth: 1,
                    oc_stack: Vec::new(),
                    hidden_depth: 0,
                    bx_depth: 0,
                    deferred_clip: DeferredClipFill::new(),
                    clip_scratch: ClipScratch::new(),
                    dash_layer: DeferredDashLayer::new(),
                    in_type3_d1: false,
                    active_font: None,
                    flat_scratch: Vec::with_capacity(8),
                    str_scratch: Vec::with_capacity(128),
                };
                let seg = &data[cuts_ref[idx + k]..cuts_ref[idx + k + 1]];
                let _ = sub.execute_stream_serial(seg, resources);
                sub.flush_pending_clip_fill();
                *active_layers[k].lock().unwrap() = sub.surface.pixels;
            });

            // Composite finished layers in EXACT painter's order `0..run_len` in parallel across pixel bands!
            for k in 0..run_len {
                layer_pool[k] = std::mem::take(&mut *active_layers[k].get_mut().unwrap());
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

            self.state = states.pop().unwrap();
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
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::NonZero, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"f*" => {
                if self.hidden_depth == 0 {
                    self.paint_fill(FillRule::EvenOdd, resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"S" => {
                if self.hidden_depth == 0 {
                    self.paint_stroke(resources);
                }
                self.apply_pending_clip();
                self.path.clear();
                return true;
            }
            b"s" => {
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
                self.pending_clip = Some(FillRule::NonZero);
                return true;
            }
            b"W*" => {
                self.pending_clip = Some(FillRule::EvenOdd);
                return true;
            }
            b"d1" => {
                self.in_type3_d1 = true;
                return true;
            }
            b"d0" => {
                return true;
            }
            b"rg" if n >= 3 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs = ColorSpace::DeviceRGB;
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.extend_from_slice(&a[..3]);
                }
                return true;
            }
            b"RG" if n >= 3 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceRGB;
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.extend_from_slice(&a[..3]);
                }
                return true;
            }
            b"g" if n >= 1 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs = ColorSpace::DeviceGray;
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.push(a[0]);
                }
                return true;
            }
            b"G" if n >= 1 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceGray;
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.push(a[0]);
                }
                return true;
            }
            b"k" if n >= 4 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs = ColorSpace::DeviceCMYK;
                    self.state.fill_pattern = None;
                    self.state.fill_color.clear();
                    self.state.fill_color.extend_from_slice(&a[..4]);
                }
                return true;
            }
            b"K" if n >= 4 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceCMYK;
                    self.state.stroke_pattern = None;
                    self.state.stroke_color.clear();
                    self.state.stroke_color.extend_from_slice(&a[..4]);
                }
                return true;
            }
            b"sc" | b"scn" if n >= 1 => {
                self.state.fill_pattern = None;
                self.state.fill_color.clear();
                self.state.fill_color.extend_from_slice(&a[..n]);
                return true;
            }
            b"SC" | b"SCN" if n >= 1 => {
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
                if let Some(prev) = self.stack.pop() {
                    let same_clip = match (&self.state.clip, &prev.clip) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    };
                    if !same_clip {
                        self.flush_pending_clip_fill();
                    }
                    self.state = prev;
                }
                return true;
            }
            b"cm" if n >= 6 => {
                let m = Matrix([a[0], a[1], a[2], a[3], a[4], a[5]]);
                self.state.ctm = self.state.ctm.concat(m);
                return true;
            }
            b"w" if n >= 1 => {
                self.state.line_width = a[0].max(0.0);
                return true;
            }
            b"J" if n >= 1 => {
                self.state.line_cap = a[0].clamp(0.0, 2.0) as u8;
                return true;
            }
            b"j" if n >= 1 => {
                self.state.line_join = a[0].clamp(0.0, 2.0) as u8;
                return true;
            }
            b"M" if n >= 1 => {
                self.state.miter_limit = a[0].max(1.0);
                return true;
            }
            b"BT" => {
                self.state.text.text_matrix = Matrix::IDENTITY;
                self.state.text.line_matrix = Matrix::IDENTITY;
                self.text_clip_path.clear();
                return true;
            }
            b"ET" => {
                if !self.text_clip_path.is_empty() {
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
                let m = Matrix([1.0, 0.0, 0.0, 1.0, a[0], a[1]]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                return true;
            }
            b"TD" if n >= 2 => {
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
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                return true;
            }
            b"Tc" if n >= 1 => {
                self.state.text.char_space = a[0];
                return true;
            }
            b"Tw" if n >= 1 => {
                self.state.text.word_space = a[0];
                return true;
            }
            b"Tz" if n >= 1 => {
                self.state.text.h_scale = a[0];
                return true;
            }
            b"TL" if n >= 1 => {
                self.state.text.leading = a[0];
                return true;
            }
            b"Tr" if n >= 1 => {
                self.state.text.render_mode = a[0].clamp(0.0, 7.0) as i32;
                return true;
            }
            b"Ts" if n >= 1 => {
                self.state.text.rise = a[0];
                return true;
            }
            b"B" | b"B*" | b"b" | b"b*" => {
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
                            if let Ok(props) = self.doc.resolve(props_raw) {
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
                    };
                    if !same_clip {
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
            // Color spaces & colors
            b"CS" if !args.is_empty() => {
                if let Ok(cs) = ColorSpace::from_obj(self.doc, &args[0], Some(resources)) {
                    let n = cs.num_components();
                    self.state.stroke_cs = cs;
                    self.state.stroke_color = vec![0.0; n];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"cs" if !args.is_empty() => {
                if let Ok(cs) = ColorSpace::from_obj(self.doc, &args[0], Some(resources)) {
                    let n = cs.num_components();
                    self.state.fill_cs = cs;
                    self.state.fill_color = vec![0.0; n];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"d1" => {
                self.in_type3_d1 = true;
                return;
            }
            b"d0" => {
                return;
            }
            b"G" if !args.is_empty() => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceGray;
                    self.state.stroke_color = vec![num(args, 0, 0.0)];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"g" if !args.is_empty() => {
                if !self.in_type3_d1 {
                    self.state.fill_cs = ColorSpace::DeviceGray;
                    self.state.fill_color = vec![num(args, 0, 0.0)];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"RG" if args.len() >= 3 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceRGB;
                    self.state.stroke_color = vec![num(args, 0, 0.0), num(args, 1, 0.0), num(args, 2, 0.0)];
                    self.state.stroke_pattern = None;
                }
                return;
            }
            b"rg" if args.len() >= 3 => {
                if !self.in_type3_d1 {
                    self.state.fill_cs = ColorSpace::DeviceRGB;
                    self.state.fill_color = vec![num(args, 0, 0.0), num(args, 1, 0.0), num(args, 2, 0.0)];
                    self.state.fill_pattern = None;
                }
                return;
            }
            b"K" if args.len() >= 4 => {
                if !self.in_type3_d1 {
                    self.state.stroke_cs = ColorSpace::DeviceCMYK;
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
                    self.state.fill_cs = ColorSpace::DeviceCMYK;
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
                        self.state.stroke_pattern = Some(pat.to_vec());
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
                        self.state.fill_pattern = Some(pat.to_vec());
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
                if self.hidden_depth == 0 {
                    self.flush_pending_clip_fill();
                    if let Some(name) = args[0].as_name() {
                        self.exec_shading(name, resources);
                    }
                }
            }
            b"Do" if !args.is_empty() => {
                if self.hidden_depth == 0 {
                    self.flush_pending_clip_fill();
                    if let Some(name) = args[0].as_name() {
                        self.exec_xobject(name, resources);
                    }
                }
            }
            // Text object & state operators (ISO 32000 §9.3–§9.4)
            b"BT" => {
                self.state.text.text_matrix = Matrix::IDENTITY;
                self.state.text.line_matrix = Matrix::IDENTITY;
                self.text_clip_path.clear();
            }
            b"ET" => {
                if !self.text_clip_path.is_empty() {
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
                self.flush_pending_clip_fill();
                if let Some(s) = args[0].as_str() {
                    self.show_text_bytes(s, resources);
                }
            }
            b"'" if !args.is_empty() => {
                self.flush_pending_clip_fill();
                let m = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, -self.state.text.leading]);
                self.state.text.line_matrix = self.state.text.line_matrix.concat(m);
                self.state.text.text_matrix = self.state.text.line_matrix;
                if let Some(s) = args[0].as_str() {
                    self.show_text_bytes(s, resources);
                }
            }
            b"\"" if args.len() >= 3 => {
                self.flush_pending_clip_fill();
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
                self.flush_pending_clip_fill();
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
        match &self.state.clip {
            Some(c) => c.bbox,
            None => [0, 0, self.surface.width, self.surface.height],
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
        let fdict_raw = resources.dict_get(b"Font")?;
        let fdict = self.doc.resolve(fdict_raw).ok()?;
        let entry = fdict.dict_get(fname)?;
        let font = if let Some((obj_num, _)) = entry.as_ref() {
            if let Some(cached) = self.cache.fonts.get(&obj_num) {
                Arc::clone(cached)
            } else {
                let f = Arc::new(PdfFont::from_obj(self.doc, entry).ok()?);
                self.cache.fonts.insert(obj_num, Arc::clone(&f));
                f
            }
        } else {
            Arc::new(PdfFont::from_obj(self.doc, entry).ok()?)
        };
        self.active_font = Some((res_ptr, fname.clone(), Arc::clone(&font)));
        Some(font)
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

    fn show_text_bytes(&mut self, bytes: &[u8], resources: &PdfObj) {
        if let Some(font) = self.resolve_current_font(resources) {
            self.render_glyph_run(&font, bytes, resources);
        }
    }

    fn render_glyph_run(&mut self, font: &PdfFont, bytes: &[u8], resources: &PdfObj) {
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
            self.surface.ensure_bg();
        }
        if !font.is_type3() {
            let fast_solid_fill = self.hidden_depth == 0
                && do_fill
                && !do_stroke
                && !do_clip
                && self.state.fill_pattern.is_none()
                && self.state.blend_mode == BlendMode::Normal
                && self.state.soft_mask.is_none()
                && self.surface.isolated
                && !self.surface.knockout;

            let bbox = self.clip_bbox();
            let rgb = self.state.fill_rgb();
            let opacity = self.state.fill_alpha;
            let font_ptr = font as *const PdfFont as usize;
            let mut combined_dev_path = Path::new();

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
                                cov *= cl.alpha[idx];
                            }
                            let a_s = (cov * opacity).clamp(0.0, 1.0);
                            if a_s > 1e-6 {
                                if let Some(ref mut rgb8) = interp.surface.rgb8 {
                                    let off = idx * 3;
                                    blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                } else {
                                    let p = &mut interp.surface.pixels[idx];
                                    let a_b = p[3];
                                    let a_r = a_b + a_s - a_b * a_s;
                                    let inv = 1.0 / a_r;
                                    let kb = a_b * (1.0 - a_s);
                                    p[0] = (kb * p[0] + a_s * rgb[0]) * inv;
                                    p[1] = (kb * p[1] + a_s * rgb[1]) * inv;
                                    p[2] = (kb * p[2] + a_s * rgb[2]) * inv;
                                    p[3] = a_r;
                                }
                            }
                        }
                    } else if fast_solid_fill
                        && scale_px >= 0.7
                        && scale_px <= 48.0
                        && gmat.0[1].abs() < 1e-6
                        && gmat.0[2].abs() < 1e-6
                    {
                        // 8×8 subpixel-quantized analytical glyph alpha mask cache (max pos error <= 0.0625 px)!
                        let sx_q = (gmat.0[0] * 10000.0).round() as i32;
                        let sy_q = (gmat.0[3] * 10000.0).round() as i32;
                        let ix = gmat.0[4].floor() as i32;
                        let iy = gmat.0[5].floor() as i32;
                        let sub_x = (((gmat.0[4] - ix as f64) * 8.0).floor() as i32).clamp(0, 7) as u8;
                        let sub_y = (((gmat.0[5] - iy as f64) * 8.0).floor() as i32).clamp(0, 7) as u8;
                        let mkey = (font_ptr, key_id, sx_q, sy_q, sub_x, sub_y);

                        let gmask = if let Some(cached) = interp.cache.glyph_masks.get(&mkey) {
                            Arc::clone(cached)
                        } else {
                            // Rasterize exact glyph outline at subpixel offset `(sub_x+0.5)/8, (sub_y+0.5)/8`
                            let off_x = (sub_x as f64 + 0.5) * 0.125;
                            let off_y = (sub_y as f64 + 0.5) * 0.125;
                            let pad = 64i32;
                            let local_mat = Matrix([
                                gmat.0[0],
                                0.0,
                                0.0,
                                gmat.0[3],
                                pad as f64 + off_x,
                                pad as f64 + off_y,
                            ]);
                            let subs = flatten_path(&cg.path, local_mat, 0.06);
                            let entry = if let Some(cm) =
                                rasterize_subpaths(&subs, 192, 192, [0, 0, 192, 192], FillRule::NonZero)
                            {
                                Arc::new(CachedGlyphMask {
                                    dx: cm.x0 as i32 - pad,
                                    dy: cm.y0 as i32 - pad,
                                    w: cm.x1 - cm.x0,
                                    h: cm.y1 - cm.y0,
                                    cov: cm.cov,
                                })
                            } else {
                                Arc::new(CachedGlyphMask {
                                    dx: 0,
                                    dy: 0,
                                    w: 0,
                                    h: 0,
                                    cov: Vec::new(),
                                })
                            };
                            if interp.cache.glyph_masks.len() < 8192 {
                                interp.cache.glyph_masks.insert(mkey, Arc::clone(&entry));
                            }
                            entry
                        };

                        if gmask.w > 0 && gmask.h > 0 {
                            let gx0 = ix + gmask.dx;
                            let gy0 = iy + gmask.dy;
                            let sw = interp.surface.width;
                            let clip_ref = interp.state.clip.as_deref();
                            for mr in 0..gmask.h {
                                let py = gy0 + mr as i32;
                                if py < bbox[1] as i32 || py >= bbox[3] as i32 {
                                    continue;
                                }
                                let srow = (py as usize) * sw;
                                let mrow = mr * gmask.w;
                                for mc in 0..gmask.w {
                                    let px = gx0 + mc as i32;
                                    if px < bbox[0] as i32 || px >= bbox[2] as i32 {
                                        continue;
                                    }
                                    let mut c = gmask.cov[mrow + mc];
                                    if c <= 1e-6 {
                                        continue;
                                    }
                                    let idx = srow + px as usize;
                                    if let Some(cl) = clip_ref {
                                        c *= cl.alpha[idx];
                                        if c <= 1e-6 {
                                            continue;
                                        }
                                    }
                                    let a_s = (c * opacity).clamp(0.0, 1.0);
                                    if a_s <= 0.0 {
                                        continue;
                                    }
                                    if let Some(ref mut rgb8) = interp.surface.rgb8 {
                                        let off = idx * 3;
                                        blend_rgb8_pixel(&mut rgb8[off..off + 3], rgb[0], rgb[1], rgb[2], a_s);
                                    } else {
                                        let p = &mut interp.surface.pixels[idx];
                                        if a_s >= 0.99999 {
                                            *p = [rgb[0], rgb[1], rgb[2], 1.0];
                                        } else {
                                            let a_b = p[3];
                                            let a_r = a_b + a_s - a_b * a_s;
                                            let inv = 1.0 / a_r;
                                            let kb = a_b * (1.0 - a_s);
                                            p[0] = (kb * p[0] + a_s * rgb[0]) * inv;
                                            p[1] = (kb * p[1] + a_s * rgb[1]) * inv;
                                            p[2] = (kb * p[2] + a_s * rgb[2]) * inv;
                                            p[3] = a_r;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if do_clip {
                            interp.text_clip_path.extend_transformed(&cg.path, gmat);
                        }
                        if interp.hidden_depth == 0 && (do_fill || do_stroke) {
                            combined_dev_path.extend_transformed(&cg.path, gmat);
                        }
                    }
                }
                advance_tm(&mut interp.state.text.text_matrix, cg.advance, is_space);
            };

            if font.is_type0 {
                if let Some(ref cm) = font.cmap {
                    // ISO 32000-1 §9.3.3: Tw word spacing ONLY applies to single-byte code 0x20, NOT multi-byte codes!
                    let is_1byte_cmap = cm.codespaces.iter().any(|cs| cs.len == 1 && 0x20 >= cs.lo && 0x20 <= cs.hi);
                    for (code, cid) in cm.decode_cids(bytes) {
                        let cg = font.get_cid_cached(cid);
                        render_one(self, cid, &cg, is_1byte_cmap && code == 0x20);
                    }
                } else {
                    for &b in bytes {
                        let cid = b as u32;
                        let cg = font.get_cid_cached(cid);
                        render_one(self, cid, &cg, b == 0x20);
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
                        let srgb = self.state.stroke_rgb();
                        fill_surface_solid(
                            &mut self.surface,
                            &mask,
                            srgb,
                            self.state.stroke_alpha,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                    }
                }
            }
            return;
        }

        // Type 3 font fallback
        let glyphs = font.decode_glyphs(bytes);
        let mut combined_dev_path = Path::new();

        for g in glyphs {
            let trm = self
                .state
                .ctm
                .concat(self.state.text.text_matrix)
                .concat(Matrix([fs * hs, 0.0, 0.0, fs, 0.0, rise]));

            if let Some((ref t3_st, t3_mat, ref t3_res)) = g.type3_stream {
                if self.hidden_depth == 0
                    && (do_fill || do_stroke)
                    && self.form_depth < MAX_FORM_DEPTH
                {
                    let saved_state = self.state.clone();
                    let saved_path = std::mem::take(&mut self.path);
                    let saved_clip = self.pending_clip.take();
                    let saved_d1 = self.in_type3_d1;
                    self.in_type3_d1 = false;
                    self.state.ctm = trm.concat(t3_mat);
                    self.form_depth += 1;
                    if let Ok(body) = self.doc.decode_stream(t3_st, 4 * 1024 * 1024) {
                        let res_use = if t3_res.as_dict().map(|d| !d.is_empty()).unwrap_or(false) {
                            t3_res
                        } else {
                            resources
                        };
                        let _ = self.execute_stream(&body, res_use);
                    }
                    self.form_depth -= 1;
                    self.in_type3_d1 = saved_d1;
                    self.state = saved_state;
                    self.path = saved_path;
                    self.pending_clip = saved_clip;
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

            let (tx, ty) = if vertical {
                (0.0, (g.advance.1 / 1000.0) * fs + cs)
            } else {
                (((g.advance.0 / 1000.0) * fs + cs) * hs, 0.0)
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
        let _ = crate::render::shading::paint_shading(
            self.doc,
            entry_raw,
            resources,
            ctm,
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
            self.paint_fill(rule, resources);
            self.paint_stroke(resources);
            return;
        }

        self.flush_pending_clip_fill();
        self.surface.promote_to_f32();
        let saved_smask = self.state.soft_mask.take();
        let child_surf = Surface::new_group(&self.surface, false, true);
        let parent_surf = std::mem::replace(&mut self.surface, child_surf);

        self.paint_fill(rule, resources);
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

    fn paint_fill(&mut self, rule: FillRule, resources: &PdfObj) {
        if self.path.is_empty() {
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
            && self.state.clip.is_some()
            && path_covers_bbox(&self.path, self.state.ctm, bbox)
        {
            self.deferred_clip.pending_fill = Some(self.state.fill_rgb());
            return;
        }

        self.flush_pending_clip_fill();

        let fast_solid = self.state.fill_pattern.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.soft_mask.is_none()
            && self.surface.isolated
            && !self.surface.knockout;

        // Fast-path axis-aligned single rectangle fill (zero mask allocation + deferred full-page bg!)
        if fast_solid {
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
        let bbox = self.clip_bbox();
        if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
            return;
        }
        self.surface.ensure_bg();
        // Flush deferred clip fill (keep `dash_layer` alive if we're continuing a dashed stripe family!)
        if self.deferred_clip.is_active() {
            flush_clip_pending_fill(
                &mut self.deferred_clip,
                self.state.clip.as_deref(),
                &mut self.surface,
            );
        }
        let scale = self.state.ctm.avg_scale();

        // Direct zero-length round-cap disk stamper (ISO 32000 §8.5.3.2; crushes `helipuerto` 22.5M points!):
        if self.state.line_cap == 1
            && self.state.dash_array.is_empty()
            && self.state.stroke_pattern.is_none()
            && self.path.ops.len() == 2
        {
            let zero_pt = match (self.path.ops[0], self.path.ops[1]) {
                (PathOp::MoveTo(x0, y0), PathOp::LineTo(x1, y1))
                    if (x1 - x0).abs() <= 1e-9 && (y1 - y0).abs() <= 1e-9 =>
                {
                    Some((x0, y0))
                }
                (PathOp::MoveTo(x0, y0), PathOp::Close) => Some((x0, y0)),
                _ => None,
            };
            if let Some((x0, y0)) = zero_pt {
                if self.dash_layer.active {
                    self.dash_layer
                        .flush(&mut self.surface, self.state.clip.as_deref());
                }
                let (cx, cy) = self.state.ctm.transform(x0, y0);
                let r = (0.5 * self.state.line_width * scale).max(1e-6);
                stamp_disk_direct(
                    &mut self.surface,
                    cx,
                    cy,
                    r,
                    self.state.stroke_rgb(),
                    self.state.stroke_alpha,
                    self.state.blend_mode,
                    bbox,
                    self.state.clip.as_deref(),
                    self.state.soft_mask.as_deref(),
                );
                return;
            }
        }

        // Massive stroked path (>= 4096 PathOps, e.g. `abismo`'s 1M-box grids):
        // End-to-end 10-core parallel flatten + dash + stroke directly into thread-local area/delta buffers!
        if self.path.ops.len() >= 4096 {
            if self.dash_layer.active {
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            let lw_px = if self.state.line_width == 0.0 { 1.0 } else { (self.state.line_width * scale).max(1e-6) };
            let Some((mask, duty)) = stroke_path_ops_parallel_analytical(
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
            ) else {
                return;
            };
            if let Some(pat_name) = self.state.stroke_pattern.clone() {
                let alpha = self.state.stroke_alpha * duty;
                let _ = crate::render::pattern::paint_pattern(
                    self, &pat_name, resources, &mask, alpha, true,
                );
            } else {
                let rgb = self.state.stroke_rgb();
                let alpha = self.state.stroke_alpha * duty;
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

        // Non-uniform / sheared CTM stroking (ISO 32000 §8.4.3.2): stroke in user space then transform by CTM!
        let [ca, cb_m, cc, cd, _, _] = self.state.ctm.0;
        let sx = (ca * ca + cb_m * cb_m).sqrt();
        let sy = (cc * cc + cd * cd).sqrt();
        let max_s = sx.max(sy);
        let is_non_uniform = self.state.line_width > 0.0
            && max_s > 1e-6
            && ((sx - sy).abs() > 0.02 * max_s || (ca * cc + cb_m * cd).abs() > 0.02 * sx * sy);

        if is_non_uniform {
            if self.dash_layer.active {
                self.dash_layer
                    .flush(&mut self.surface, self.state.clip.as_deref());
            }
            let tol_u = (0.15 / max_s).clamp(1e-4, 2.0);
            let subs_u = flatten_path(&self.path, Matrix::IDENTITY, tol_u);
            let (dashed_u, duty) = dash_subpaths(
                &subs_u,
                &self.state.dash_array,
                self.state.dash_phase,
                1.0,
                None,
            );
            if duty <= 0.0 || dashed_u.is_empty() {
                return;
            }
            let mut polys = stroke_to_polygons(
                &dashed_u,
                self.state.line_width,
                self.state.line_cap,
                self.state.line_join,
                self.state.miter_limit,
            );
            let ctm = self.state.ctm;
            for sp in &mut polys {
                for pt in &mut sp.pts {
                    *pt = ctm.transform(pt.0, pt.1);
                }
            }
            if let Some(mask) = rasterize_subpaths_analytical(
                &polys,
                self.surface.width,
                self.surface.height,
                bbox,
                FillRule::NonZero,
            ) {
                if let Some(pat_name) = self.state.stroke_pattern.clone() {
                    let alpha = self.state.stroke_alpha * duty;
                    let _ = crate::render::pattern::paint_pattern(
                        self, &pat_name, resources, &mask, alpha, true,
                    );
                } else {
                    let rgb = self.state.stroke_rgb();
                    let alpha = self.state.stroke_alpha * duty;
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
        let lw_px = if self.state.line_width == 0.0 { 1.0 } else { (self.state.line_width * scale).max(1e-6) };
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

        if self.dash_layer.active {
            self.dash_layer
                .flush(&mut self.surface, self.state.clip.as_deref());
        }
        let mask_opt = if dashed.len() >= 1024 {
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
            )
        } else {
            let polys = stroke_to_polygons(
                &dashed,
                lw_px,
                self.state.line_cap,
                self.state.line_join,
                self.state.miter_limit,
            );
            rasterize_subpaths_analytical(
                &polys,
                self.surface.width,
                self.surface.height,
                bbox,
                FillRule::NonZero,
            )
        };
        let Some(mask) = mask_opt else {
            return;
        };
        if let Some(pat_name) = self.state.stroke_pattern.clone() {
            let alpha = self.state.stroke_alpha * duty;
            let _ = crate::render::pattern::paint_pattern(self, &pat_name, resources, &mask, alpha, true);
            return;
        }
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

    fn apply_pending_clip(&mut self) {
        let Some(rule) = self.pending_clip.take() else {
            return;
        };
        if self.path.is_empty() {
            return;
        }
        let mut subs = std::mem::take(&mut self.flat_scratch);
        flatten_path_into(&self.path, self.state.ctm, 0.15, &mut subs);
        if self.state.clip.as_ref().map_or(false, |c| Arc::strong_count(c) > 1) {
            self.flush_pending_clip_fill();
        }
        let clip_arc = self
            .state
            .clip
            .get_or_insert_with(|| Arc::new(ClipMask::full(self.surface.width, self.surface.height)));
        let clip_mut = Arc::make_mut(clip_arc);
        intersect_clip_mask(
            clip_mut,
            &subs,
            rule,
            &mut self.deferred_clip,
            &mut self.clip_scratch,
            Some(&mut self.surface),
        );
        self.flat_scratch = subs;
    }

    fn apply_extgstate(&mut self, name: &[u8], resources: &PdfObj) {
        let Some(gs_dict_raw) = resources.dict_get(b"ExtGState") else {
            return;
        };
        let Ok(gs_dict) = self.doc.resolve(gs_dict_raw) else {
            return;
        };
        let Some(entry_raw) = gs_dict.dict_get(name) else {
            return;
        };
        let Ok(gs) = self.doc.resolve(entry_raw) else {
            return;
        };

        if let Some(ca) = gs.dict_get(b"ca").and_then(|o| o.as_f64()) {
            self.state.fill_alpha = ca.clamp(0.0, 1.0) as f32;
        }
        if let Some(ca) = gs.dict_get(b"CA").and_then(|o| o.as_f64()) {
            self.state.stroke_alpha = ca.clamp(0.0, 1.0) as f32;
        }
        if let Some(lw) = gs.dict_get(b"LW").and_then(|o| o.as_f64()) {
            self.state.line_width = lw.max(0.0);
        }
        if let Some(lc) = gs.dict_get(b"LC").and_then(|o| o.as_i64()) {
            self.state.line_cap = lc.clamp(0, 2) as u8;
        }
        if let Some(lj) = gs.dict_get(b"LJ").and_then(|o| o.as_i64()) {
            self.state.line_join = lj.clamp(0, 2) as u8;
        }
        if let Some(ml) = gs.dict_get(b"ML").and_then(|o| o.as_f64()) {
            self.state.miter_limit = ml.max(1.0);
        }
        if let Some(bm_obj) = gs.dict_get(b"BM") {
            let bm_res = self.doc.resolve(bm_obj).ok();
            let bm_name = match bm_res.as_ref() {
                Some(PdfObj::Name(n)) => Some(n.as_slice()),
                Some(PdfObj::Array(a)) => a.first().and_then(|o| o.as_name()),
                _ => None,
            };
            if let Some(n) = bm_name {
                self.state.blend_mode = BlendMode::from_name(n);
            }
        }
        if let Some(sm_raw) = gs.dict_get(b"SMask") {
            if let Ok(sm_obj) = self.doc.resolve(sm_raw) {
                if sm_obj.as_name() == Some(b"None") || sm_obj.is_null() {
                    self.state.soft_mask = None;
                } else if sm_obj.as_dict().is_some() {
                    if let Some(sm) = self.build_soft_mask(&sm_obj, resources) {
                        self.state.soft_mask = Some(Arc::new(sm));
                    }
                }
            }
        }
    }

    fn build_soft_mask(&mut self, sm_dict: &PdfObj, parent_res: &PdfObj) -> Option<SoftMask> {
        if self.form_depth >= MAX_FORM_DEPTH {
            return None;
        }
        let subtype = sm_dict.dict_get(b"S").and_then(|o| o.as_name()).unwrap_or(b"Alpha");
        let g_raw = sm_dict.dict_get(b"G")?;
        let g_obj = self.doc.resolve(g_raw).ok()?;
        let g_stream = g_obj.as_stream()?;

        // Optional backdrop color /BC: ISO 32000 §11.6.5.2 defaults to all-zeros in /G's Group /CS
        // (for DeviceCMYK, [0,0,0,0] is WHITE [1,1,1]; for RGB/Gray it is BLACK [0,0,0]).
        let g_is_cmyk = dict_get(&g_stream.dict, b"Group")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|g| g.dict_get(b"CS").and_then(|c| self.doc.resolve(c).ok()))
            .map(|cs_obj| match cs_obj {
                PdfObj::Name(ref n) => n == b"DeviceCMYK",
                PdfObj::Array(ref a) if a.len() >= 2 && a[0].as_name() == Some(b"ICCBased") => {
                    self.doc
                        .resolve(&a[1])
                        .ok()
                        .and_then(|s| s.dict_get(b"N").and_then(|n| n.as_i64()))
                        == Some(4)
                }
                _ => false,
            })
            .unwrap_or(false);
        let bc = match sm_dict.dict_get(b"BC").and_then(|o| self.doc.resolve(o).ok()) {
            Some(PdfObj::Array(arr)) if arr.len() >= 4 => crate::color::cmyk_swop_to_srgb(
                self.doc.resolve_f64(&arr[0]).unwrap_or(0.0).clamp(0.0, 1.0),
                self.doc.resolve_f64(&arr[1]).unwrap_or(0.0).clamp(0.0, 1.0),
                self.doc.resolve_f64(&arr[2]).unwrap_or(0.0).clamp(0.0, 1.0),
                self.doc.resolve_f64(&arr[3]).unwrap_or(0.0).clamp(0.0, 1.0),
            ),
            Some(PdfObj::Array(arr)) if arr.len() >= 3 => [
                self.doc.resolve_f64(&arr[0]).unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                self.doc.resolve_f64(&arr[1]).unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                self.doc.resolve_f64(&arr[2]).unwrap_or(0.0).clamp(0.0, 1.0) as f32,
            ],
            Some(PdfObj::Array(arr)) if arr.len() == 1 => {
                let g = self.doc.resolve_f64(&arr[0]).unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                [g, g, g]
            }
            _ => {
                if g_is_cmyk {
                    [1.0, 1.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0]
                }
            }
        };

        // Optional transfer function /TR
        let tr_func = sm_dict
            .dict_get(b"TR")
            .and_then(|o| PdfFunction::from_obj(self.doc, o).ok());

        let w = self.surface.width;
        let h = self.surface.height;
        let mut child_surf = Surface {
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

        // Render the /G Form XObject onto `child_surf`
        self.flush_pending_clip_fill();
        let saved_surf = std::mem::replace(&mut self.surface, child_surf);
        let saved_state = self.state.clone();
        self.state.soft_mask = None;
        self.state.fill_alpha = 1.0;
        self.state.stroke_alpha = 1.0;
        self.state.blend_mode = BlendMode::Normal;
        self.state.clip = None;
        self.form_depth += 1;
        let _ = self.render_form_body(g_stream, parent_res);
        self.form_depth -= 1;
        self.state = saved_state;
        child_surf = std::mem::replace(&mut self.surface, saved_surf);

        let mut alpha = Vec::with_capacity(w * h);
        let mut tr_out = [0.0f64; 4];
        for p in &child_surf.pixels {
            let a = p[3].clamp(0.0, 1.0);
            let mut val = if subtype == b"Luminosity" {
                // Composite group over /BC backdrop first! (ISO 32000 §11.6.5.2)
                let r = p[0] * a + bc[0] * (1.0 - a);
                let g = p[1] * a + bc[1] * (1.0 - a);
                let b = p[2] * a + bc[2] * (1.0 - a);
                (0.3 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0)
            } else {
                a
            };
            if let Some(tr) = &tr_func {
                let n = tr.eval(&[val as f64], &mut tr_out);
                if n >= 1 {
                    val = tr_out[0].clamp(0.0, 1.0) as f32;
                }
            }
            alpha.push(val);
        }

        Some(SoftMask {
            width: w,
            height: h,
            alpha,
        })
    }

    fn exec_xobject(&mut self, name: &[u8], resources: &PdfObj) {
        self.surface.ensure_bg();
        let Some(xo_dict_raw) = resources.dict_get(b"XObject") else {
            return;
        };
        let Ok(xo_dict) = self.doc.resolve(xo_dict_raw) else {
            return;
        };
        let Some(entry_raw) = xo_dict.dict_get(name) else {
            return;
        };
        let Ok(xo_obj) = self.doc.resolve(entry_raw) else {
            return;
        };
        let Some(st) = xo_obj.as_stream() else {
            return;
        };
        let subtype = dict_get(&st.dict, b"Subtype").and_then(|o| o.as_name());
        match subtype {
            Some(b"Form") => self.draw_form_xobject(st, resources),
            Some(b"Image") => self.draw_image_xobject(st, resources),
            _ => {}
        }
    }

    /// Render page `/Annots` appearance streams (`/AP /N`) per ISO 32000 §12.5.5 (Algorithm 8.1).
    /// Respects annotation flags (`/F`: Hidden=2, NoView=32), `/OC` visibility, and `/AS` sub-states.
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
        for item in annots.iter().take(4096) {
            let Ok(annot) = self.doc.resolve(item) else {
                continue;
            };
            // ISO 32000 Table 165: bit 2 (Hidden = 2) and bit 6 (NoView = 32) suppress rendering
            let flags = annot
                .dict_get(b"F")
                .and_then(|o| self.doc.resolve(o).ok())
                .and_then(|o| o.as_i64())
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
            let x0 = rect_arr[0].as_f64().unwrap_or(0.0);
            let y0 = rect_arr[1].as_f64().unwrap_or(0.0);
            let x1 = rect_arr[2].as_f64().unwrap_or(0.0);
            let y1 = rect_arr[3].as_f64().unwrap_or(0.0);
            let (rx0, rx1) = (x0.min(x1), x0.max(x1));
            let (ry0, ry1) = (y0.min(y1), y0.max(y1));
            if rx1 <= rx0 || ry1 <= ry0 {
                continue;
            }
            let Some(ap_dict) = annot.dict_get(b"AP").and_then(|o| self.doc.resolve(o).ok()) else {
                continue;
            };
            let Some(n_raw) = ap_dict.dict_get(b"N") else {
                continue;
            };
            let Ok(n_obj) = self.doc.resolve(n_raw) else {
                continue;
            };
            let ap_stream = match n_obj {
                PdfObj::Stream(st) => st,
                PdfObj::Dict(_) => {
                    let Some(as_name) = annot
                        .dict_get(b"AS")
                        .and_then(|o| self.doc.resolve(o).ok())
                        .and_then(|o| o.as_name().map(|s| s.to_vec()))
                    else {
                        continue;
                    };
                    match n_obj
                        .dict_get(&as_name)
                        .and_then(|o| self.doc.resolve(o).ok())
                    {
                        Some(PdfObj::Stream(st)) => st,
                        _ => continue,
                    }
                }
                _ => continue,
            };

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
            let sx = (rx1 - rx0) / tw;
            let sy = (ry1 - ry0) / th;
            let a_mat = Matrix([sx, 0.0, 0.0, sy, rx0 - tx0 * sx, ry0 - ty0 * sy]);

            self.flush_pending_clip_fill();
            self.state = GraphicsState::new(self.base_ctm.concat(a_mat));
            self.path.clear();
            self.pending_clip = None;
            self.draw_form_xobject(&ap_stream, &page.resources);
            self.flush_pending_clip_fill();
        }
    }

    fn draw_form_xobject(&mut self, st: &PdfStream, parent_res: &PdfObj) {
        if self.form_depth >= MAX_FORM_DEPTH {
            return;
        }
        if let Some(oc) = dict_get(&st.dict, b"OC") {
            if !self.doc.is_oc_visible(oc) {
                return;
            }
        }

        let group_info = dict_get(&st.dict, b"Group")
            .and_then(|o| self.doc.resolve(o).ok())
            .filter(|g| g.dict_get(b"S").and_then(|o| o.as_name()) == Some(b"Transparency"));

        // Resolution-aware Isolated Form XObject cache (`fractal` 48.8M rosettes, `infinito` 3125 rosettes!).
        // Only caches Forms with `/Group << /S /Transparency /I true >>` AND always renders at resolution
        // >= screen size (never upscales!), so sharpness is 100% preserved!
        if let Some(ref gdict) = group_info {
            let isolated = gdict.dict_get(b"I").and_then(|o| o.as_bool()).unwrap_or(false);
            let knockout = gdict.dict_get(b"K").and_then(|o| o.as_bool()).unwrap_or(false);
            if isolated && !knockout && st.obj_num != 0 {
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
                    let sw = (max_x - min_x).max(0.0);
                    let sh = (max_y - min_y).max(0.0);
                    // Cull completely off-screen forms
                    if max_x <= 0.0
                        || min_x >= self.surface.width as f64
                        || max_y <= 0.0
                        || min_y >= self.surface.height as f64
                    {
                        return;
                    }
                    // Use geometrically bucketed cache when smaller than full page (nested fractal levels!)
                    // Geometric buckets preserve 100% sibling cache hits while shrinking smoothly down the DAG.
                    if sw <= 600.0 && sh <= 600.0 {
                        const BUCKETS: [usize; 14] = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768];
                        let pick_bucket = |s: f64| -> usize {
                            let target = (s * 1.35).ceil().max(8.0) as usize;
                            BUCKETS.iter().copied().find(|&b| b >= target).unwrap_or(768)
                        };
                        let rw = pick_bucket(sw);
                        let rh = pick_bucket(sh);
                        let key = (st.obj_num, rw, rh);
                        let cached = if let Some(hit) = self.cache.isolated_forms.get(&key) {
                            Arc::clone(hit)
                        } else {
                            let bw_pt = (bb[2] - bb[0]).max(1e-6);
                            let bh_pt = (bb[3] - bb[1]).max(1e-6);
                            let local_ctm = Matrix([
                                rw as f64 / bw_pt,
                                0.0,
                                0.0,
                                -(rh as f64) / bh_pt,
                                -bb[0] * (rw as f64 / bw_pt),
                                bb[3] * (rh as f64 / bh_pt),
                            ]);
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
                            };
                            self.flush_pending_clip_fill();
                            let saved_surf = std::mem::replace(&mut self.surface, child_surf);
                            let saved_state = self.state.clone();
                            let saved_path = std::mem::take(&mut self.path);
                            let saved_clip = self.pending_clip.take();
                            let saved_base = self.base_ctm;

                            self.state = GraphicsState::new(local_ctm);
                            self.base_ctm = local_ctm;
                            self.form_depth += 1;
                            let form_res = match dict_get(&st.dict, b"Resources") {
                                Some(r) => self.doc.resolve(r).unwrap_or_else(|_| parent_res.clone()),
                                None => parent_res.clone(),
                            };
                            if let Ok(body) = self.doc.decode_stream(st, 64 * 1024 * 1024) {
                                let _ = self.execute_stream(&body, &form_res);
                            }
                            self.flush_pending_clip_fill();
                            self.form_depth -= 1;

                            let done = std::mem::replace(&mut self.surface, saved_surf);
                            self.state = saved_state;
                            self.path = saved_path;
                            self.pending_clip = saved_clip;
                            self.base_ctm = saved_base;

                            let entry = Arc::new(CachedFormSurface {
                                width: rw,
                                height: rh,
                                bbox: bb,
                                pixels: done.pixels,
                            });
                            if self.cache.isolated_forms.len() < 256 {
                                self.cache.isolated_forms.insert(key, Arc::clone(&entry));
                            }
                            entry
                        };

                        blit_cached_form(
                            &mut self.surface,
                            &cached,
                            total_ctm,
                            self.state.fill_alpha,
                            self.state.blend_mode,
                            self.state.clip.as_deref(),
                            self.state.soft_mask.as_deref(),
                        );
                        return;
                    }
                }
            }
        }

        // Cross-page Form XObject compact sparse RGBA8 stamp cache (`pergamino` cenefa!):
        // Skips 85%+ transparent interior for < 0.3ms blits on `scroll`, and renders directly
        // without allocating a 181 MB temporary surface on huge `> 4M px` single-page zooms!
        if group_info.is_none()
            && self.form_depth == 0
            && st.obj_num != 0
            && st.data_len >= 1024
            && self.surface.width * self.surface.height <= 4_000_000
            && self.state.clip.is_none()
            && self.state.soft_mask.is_none()
            && self.state.blend_mode == BlendMode::Normal
            && self.state.fill_alpha >= 0.999
        {
            let ctm_q = self.state.ctm.0.map(|v| (v * 1e5).round() as i64);
            let key = (st.obj_num, self.surface.width, self.surface.height, ctm_q);
            if let Some(stamp) = self.cache.page_forms.get(&key).cloned() {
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
                };
                self.flush_pending_clip_fill();
                let saved_surf = std::mem::replace(&mut self.surface, stamp_surf);
                let saved_state = self.state.clone();
                let saved_path = std::mem::take(&mut self.path);
                let saved_clip = self.pending_clip.take();
                self.form_depth += 1;
                let _ = self.render_form_body(st, parent_res);
                self.form_depth -= 1;
                let done = std::mem::replace(&mut self.surface, saved_surf);
                self.state = saved_state;
                self.path = saved_path;
                self.pending_clip = saved_clip;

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
                blit_compact_stamp(&mut self.surface, &stamp);
                self.cache.page_forms.insert(key, stamp);
                return;
            }
        }

        let saved_state = self.state.clone();
        let saved_path = std::mem::take(&mut self.path);
        let saved_clip = self.pending_clip.take();
        self.form_depth += 1;

        if let Some(gdict) = group_info {
            self.flush_pending_clip_fill();
            let isolated = gdict.dict_get(b"I").and_then(|o| o.as_bool()).unwrap_or(false);
            let knockout = gdict.dict_get(b"K").and_then(|o| o.as_bool()).unwrap_or(false);
            let group_opacity = saved_state.fill_alpha;
            let group_mode = saved_state.blend_mode;
            let group_smask = saved_state.soft_mask.clone();

            if !isolated {
                self.surface.promote_to_f32();
            }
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
        } else {
            let _ = self.render_form_body(st, parent_res);
        }

        self.form_depth -= 1;
        self.state = saved_state;
        self.path = saved_path;
        self.pending_clip = saved_clip;
    }

    fn render_form_body(&mut self, st: &PdfStream, parent_res: &PdfObj) -> Result<()> {
        if let Some(m_raw) = dict_get(&st.dict, b"Matrix") {
            if let Ok(m_obj) = self.doc.resolve(m_raw) {
                if let Some(arr) = m_obj.as_array() {
                    if arr.len() >= 6 {
                        let m = Matrix([
                            self.doc.resolve_f64(&arr[0]).unwrap_or(1.0),
                            self.doc.resolve_f64(&arr[1]).unwrap_or(0.0),
                            self.doc.resolve_f64(&arr[2]).unwrap_or(0.0),
                            self.doc.resolve_f64(&arr[3]).unwrap_or(1.0),
                            self.doc.resolve_f64(&arr[4]).unwrap_or(0.0),
                            self.doc.resolve_f64(&arr[5]).unwrap_or(0.0),
                        ]);
                        self.state.ctm = self.state.ctm.concat(m);
                    }
                }
            }
        }
        // Clip to /BBox
        if let Some(bb_raw) = dict_get(&st.dict, b"BBox") {
            if let Ok(bb_obj) = self.doc.resolve(bb_raw) {
                if let Some(arr) = bb_obj.as_array() {
                    if arr.len() >= 4 {
                        let x0 = self.doc.resolve_f64(&arr[0]).unwrap_or(0.0);
                        let y0 = self.doc.resolve_f64(&arr[1]).unwrap_or(0.0);
                        let x1 = self.doc.resolve_f64(&arr[2]).unwrap_or(0.0);
                        let y1 = self.doc.resolve_f64(&arr[3]).unwrap_or(0.0);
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
        }

        let form_res = match dict_get(&st.dict, b"Resources") {
            Some(r) => self.doc.resolve(r).unwrap_or_else(|_| parent_res.clone()),
            None => parent_res.clone(),
        };
        let body = self.doc.decode_stream(st, 64 * 1024 * 1024)?;
        let saved_base = self.base_ctm;
        self.base_ctm = self.state.ctm;
        let res = self.execute_stream(&body, &form_res);
        self.base_ctm = saved_base;
        res
    }

    fn draw_image_xobject(&mut self, st: &PdfStream, resources: &PdfObj) {
        let w = dict_get(&st.dict, b"Width")
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        let h = dict_get(&st.dict, b"Height")
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        if w <= 0 || h <= 0 {
            return;
        }
        // Guard against hostile `ancho_gigante` (e.g. 2^31 × 2^31 where stream has only a few bytes)
        if w > 500_000 || h > 500_000 {
            return;
        }
        // Direct `/JPXDecode` fast path: supports omitted `/ColorSpace`/`/BitsPerComponent` (ISO 32000 §7.4.9)
        // and native JPEG 2000 multi-resolution DWT downscaling for giant images (e.g. 12608×16806)!
        let is_direct_jpx = dict_get(&st.dict, b"Filter")
            .and_then(|o| self.doc.resolve(o).ok())
            .map(|o| match o {
                PdfObj::Name(n) => n == b"JPXDecode",
                PdfObj::Array(a) if a.len() == 1 => a[0].as_name() == Some(b"JPXDecode"),
                _ => false,
            })
            .unwrap_or(false);
        if is_direct_jpx {
            let payload = self.doc.stream_decrypted_bytes(st);
            let pdf_cs = dict_get(&st.dict, b"ColorSpace")
                .and_then(|cso| ColorSpace::from_obj(self.doc, cso, Some(resources)).ok());
            let pdf_ncomp = pdf_cs.as_ref().map(|c| c.num_components());
            let pdf_bpc = dict_get(&st.dict, b"BitsPerComponent")
                .and_then(|o| o.as_i64())
                .map(|v| v.clamp(1, 16) as usize);
            let hint = self.surface.width.max(self.surface.height).max(1024);
            let Ok(jpx_img) = crate::filter::jpx::decode_jpx_image(
                &payload,
                Some(hint),
                pdf_ncomp,
                pdf_bpc,
                256 * 1024 * 1024,
            ) else {
                return;
            };
            let mut synth_dict = st.dict.clone();
            if pdf_cs.is_none() {
                let cs_name: &[u8] = match jpx_img.ncomp {
                    1 => b"DeviceGray",
                    4 => b"DeviceCMYK",
                    _ => b"DeviceRGB",
                };
                synth_dict.push((b"ColorSpace".to_vec(), PdfObj::Name(cs_name.to_vec())));
            }
            if pdf_bpc.is_none() {
                synth_dict.push((b"BitsPerComponent".to_vec(), PdfObj::Int(jpx_img.bpc as i64)));
            }
            self.blit_image(&synth_dict, &jpx_img.data, jpx_img.width, jpx_img.height, resources);
            return;
        }

        let pixels = (w as u64).saturating_mul(h as u64);
        if pixels > MAX_IMAGE_PIXELS {
            // Giant image (e.g. `gigapixel` 46,341 × 46,341 = 6 GB): streaming Inflate + exact box-filter downsampling!
            self.draw_giant_flate_image(st, w as usize, h as usize, resources);
            return;
        }
        let Ok(decoded) = self.doc.decode_stream(st, 256 * 1024 * 1024) else {
            return;
        };
        self.blit_image(&st.dict, &decoded, w as usize, h as usize, resources);
    }

    /// Streaming exact box-filter downsampler for multi-gigabyte Flate images (`gigapixel`).
    /// Never materializes the uncompressed image in RAM (~20 MB peak) and computes the exact
    /// area-averaged pixel color (matches `referencia.ref_gigapixel` to ~0.00!).
    fn draw_giant_flate_image(&mut self, st: &PdfStream, iw: usize, ih: usize, resources: &PdfObj) {
        let bpc = dict_get(&st.dict, b"BitsPerComponent")
            .and_then(|o| o.as_i64())
            .unwrap_or(8);
        if bpc != 8 {
            return;
        }
        let filter_name = dict_get(&st.dict, b"Filter")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| match o {
                PdfObj::Name(n) => Some(n),
                PdfObj::Array(a) if a.len() == 1 => a[0].as_name().map(|s| s.to_vec()),
                _ => None,
            });
        if !matches!(filter_name.as_deref(), Some(b"FlateDecode" | b"Fl")) {
            return;
        }
        let cs = match dict_get(&st.dict, b"ColorSpace") {
            Some(cso) => ColorSpace::from_obj(self.doc, cso, Some(resources))
                .unwrap_or(ColorSpace::DeviceRGB),
            None => ColorSpace::DeviceRGB,
        };
        let ncomp = cs.num_components();
        if ncomp != 3 && ncomp != 1 {
            return;
        }

        // Parse optional `/DecodeParms` (supports TIFF Predictor 2 and PNG Predictors 10..=15)
        let decode_parms = dict_get(&st.dict, b"DecodeParms")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| match o {
                PdfObj::Dict(_) => Some(o),
                PdfObj::Array(a) if !a.is_empty() => self.doc.resolve(&a[0]).ok(),
                _ => None,
            });
        let predictor = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"Predictor"))
            .and_then(|o| o.as_i64())
            .unwrap_or(1);
        let is_png_pred = (10..=15).contains(&predictor);
        let is_tiff_pred = predictor == 2;
        if predictor > 1 && !is_png_pred && !is_tiff_pred {
            return;
        }
        let pred_colors = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"Colors"))
            .and_then(|o| o.as_i64())
            .map(|v| v.max(1) as usize)
            .unwrap_or(ncomp);
        let pred_bpc = decode_parms
            .as_ref()
            .and_then(|p| p.dict_get(b"BitsPerComponent"))
            .and_then(|o| o.as_i64())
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
            return;
        }

        // Only handle axis-aligned image placement via exact separable box filter
        if self.state.ctm.0[1].abs() > 1e-6 || self.state.ctm.0[2].abs() > 1e-6 {
            return;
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
        let raw = self.doc.stream_raw_bytes(st);
        let _ = crate::filter::flate::inflate_zlib_streaming(raw, |chunk| {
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
                                    let entry = if let Some(last) = local_py.last_mut().filter(|e| e.0 == py) {
                                        last
                                    } else if let Some(found) = local_py.iter_mut().find(|e| e.0 == py) {
                                        found
                                    } else {
                                        local_py.push((py, vec![[0.0f64; 4]; dst_w], 0.0));
                                        local_py.last_mut().unwrap()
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
                            let entry = if let Some(last) = local_py.last_mut().filter(|e| e.0 == py) {
                                last
                            } else if let Some(found) = local_py.iter_mut().find(|e| e.0 == py) {
                                found
                            } else {
                                local_py.push((py, vec![[0.0f64; 4]; dst_w], 0.0));
                                local_py.last_mut().unwrap()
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
        let w_surf = self.surface.width;
        let opacity = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let clip_ref = self.state.clip.clone();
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
                    cov *= cl.alpha[srow + px];
                }
                if cov <= 0.0 {
                    continue;
                }
                let inv = 1.0 / (a[3] * 255.0);
                let rgb = [
                    (a[0] * inv).clamp(0.0, 1.0) as f32,
                    (a[1] * inv).clamp(0.0, 1.0) as f32,
                    (a[2] * inv).clamp(0.0, 1.0) as f32,
                ];
                self.surface
                    .composite_pixel(srow + px, rgb, cov, opacity, mode, smask_ref.as_deref());
            }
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

    fn blit_image(
        &mut self,
        dict: &[(Vec<u8>, PdfObj)],
        data: &[u8],
        iw: usize,
        ih: usize,
        resources: &PdfObj,
    ) {
        let is_mask = dict_get(dict, b"ImageMask")
            .or_else(|| dict_get(dict, b"IM"))
            .and_then(|o| o.as_bool())
            .unwrap_or(false);
        let bpc = dict_get(dict, b"BitsPerComponent")
            .or_else(|| dict_get(dict, b"BPC"))
            .and_then(|o| o.as_i64())
            .unwrap_or(if is_mask { 1 } else { 8 })
            .clamp(1, 16) as usize;

        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else if let Some(cs_obj) = dict_get(dict, b"ColorSpace").or_else(|| dict_get(dict, b"CS")) {
            ColorSpace::from_obj(self.doc, cs_obj, Some(resources)).unwrap_or(ColorSpace::DeviceRGB)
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

        // Optional /SMask image (soft mask on image) + optional /Matte un-premultiplication
        let mut img_matte: Option<[f32; 3]> = None;
        let img_smask: Option<(usize, usize, Vec<f32>)> = dict_get(dict, b"SMask")
            .and_then(|o| self.doc.resolve(o).ok())
            .and_then(|o| o.as_stream().cloned())
            .and_then(|sm_st| {
                let sw = dict_get(&sm_st.dict, b"Width")?.as_i64()? as usize;
                let sh = dict_get(&sm_st.dict, b"Height")?.as_i64()? as usize;
                let sbpc = dict_get(&sm_st.dict, b"BitsPerComponent")
                    .and_then(|o| o.as_i64())
                    .unwrap_or(8)
                    .clamp(1, 16) as usize;
                let srow_bytes = (sw.saturating_mul(sbpc) + 7) / 8;
                let sbytes = (srow_bytes as u64).saturating_mul(sh as u64);
                if sw == 0 || sh == 0 || sbytes > 64 * 1024 * 1024 {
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
                let sdata = self.doc.decode_stream(&sm_st, 64 * 1024 * 1024).ok()?;
                let maxv = ((1u32 << sbpc) - 1) as f64;
                if sw <= 2048 && sh <= 2048 && (sw as u64) * (sh as u64) <= 4_194_304 {
                    let mut alphas = Vec::with_capacity(sw * sh);
                    for y in 0..sh {
                        for x in 0..sw {
                            let s = read_pixel_component(&sdata, y * srow_bytes, x, sbpc) as f64;
                            let v = sd0 + (s / maxv) * (sd1 - sd0);
                            alphas.push(v.clamp(0.0, 1.0) as f32);
                        }
                    }
                    Some((sw, sh, alphas))
                } else {
                    // Box-downsample huge /SMask streams (e.g. 34862×4332 1-bit) smoothly into <= 2048px!
                    let scale = (2048.0 / sw.max(sh) as f64).min(1.0);
                    let tw = ((sw as f64 * scale).round() as usize).clamp(1, 2048);
                    let th = ((sh as f64 * scale).round() as usize).clamp(1, 2048);
                    let mut alphas = vec![0.0f32; tw * th];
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
                            alphas[ty * tw + tx] = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
                        }
                    }
                    Some((tw, th, alphas))
                }
            });

        // Optional /Mask: either color-key array `[min0 max0 ...]` OR explicit stencil mask Image stream (ISO 32000 §8.9.6.3)
        let mask_resolved = dict_get(dict, b"Mask").and_then(|o| self.doc.resolve(o).ok());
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
        let explicit_mask: Option<(usize, usize, Vec<u8>)> = mask_resolved
            .as_ref()
            .and_then(|o| o.as_stream().cloned())
            .and_then(|m_st| {
                let mw = dict_get(&m_st.dict, b"Width")?.as_i64()? as usize;
                let mh = dict_get(&m_st.dict, b"Height")?.as_i64()? as usize;
                if mw == 0 || mh == 0 || (mw as u64) * (mh as u64) > MAX_IMAGE_PIXELS {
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
                let mrow_bytes = (mw * mbpc + 7) / 8;
                let maxv = ((1u32 << mbpc) - 1) as f64;
                let is_img_mask = dict_get(&m_st.dict, b"ImageMask")
                    .and_then(|o| o.as_bool())
                    .unwrap_or(false);
                let mut vis = Vec::with_capacity(mw * mh);
                for y in 0..mh {
                    for x in 0..mw {
                        let s = read_pixel_component(&mdata, y * mrow_bytes, x, mbpc) as f64;
                        let v = md0 + (s / maxv) * (md1 - md0);
                        // ISO 32000-1 §8.9.6.4: when /ImageMask true, decoded 0 paints (visible) and 1 masks out;
                        // non-conformant /Mask streams without /ImageMask true (e.g. DeviceGray mask) use 1 = visible.
                        let visible = if is_img_mask { v < 0.5 } else { v >= 0.5 };
                        vis.push(if visible { 1 } else { 0 });
                    }
                }
                Some((mw, mh, vis))
            });

        // Compute inverse CTM mapping device pixels back to unit square [0,1]×[0,1]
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
        let x0 = (min_x.floor().max(0.0) as usize).max(cb[0]).min(cb[2]);
        let x1 = (max_x.ceil().max(0.0) as usize).min(cb[2]);
        let y0 = (min_y.floor().max(0.0) as usize).max(cb[1]).min(cb[3]);
        let y1 = (max_y.ceil().max(0.0) as usize).min(cb[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        let row_bytes = (iw * ncomp * bpc + 7) / 8;
        let max_sample = ((1u32 << bpc) - 1) as f64;
        let fill_rgb = self.state.fill_rgb();
        let fill_alpha = self.state.fill_alpha;
        let mode = self.state.blend_mode;
        let w_surf = self.surface.width;
        let clip_ref = self.state.clip.clone();
        let smask_ref = self.state.soft_mask.clone();

        let mut raw_comp = [0u32; 8];
        let mut comp_vals = [0.0f64; 8];

        // Fast exact area/box-filter downsampler for axis-aligned downscaled images & 1-bit masks!
        // Eliminates aliasing on high-res indexed/mask/photo images (`perf_images_indexed`, `issue4246`, etc.).
        let dst_w = x1 - x0;
        let dst_h = y1 - y0;
        let is_axis_aligned = self.state.ctm.0[1].abs() < 1e-6 && self.state.ctm.0[2].abs() < 1e-6;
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
        let use_box_filter = is_axis_aligned
            && (eff_w > dst_w.saturating_mul(3) / 2 || eff_h > dst_h.saturating_mul(3) / 2)
            && (eff_w as u64) * (eff_h as u64) <= 16_000_000;

        // If an ImageMask is painted with a Pattern fill (`issue13372`, `issue13561_reduced`),
        // collect the exact mask coverage into a `CoverageMask` and paint with `paint_pattern`!
        let mask_pat_name = if is_mask {
            self.state.fill_pattern.clone()
        } else {
            None
        };
        let mut pat_cov = if mask_pat_name.is_some() {
            vec![0.0f32; dst_w * dst_h]
        } else {
            Vec::new()
        };

        if use_box_filter {
            for py in y0..y1 {
                let srow = py * w_surf;
                let (_, v0_raw) = inv.transform(x0 as f64 + 0.5, py as f64);
                let (_, v1_raw) = inv.transform(x0 as f64 + 0.5, (py + 1) as f64);
                let v_span = (v1_raw - v0_raw).abs();
                let v_lo = v0_raw.min(v1_raw).clamp(0.0, 1.0);
                let v_hi = v0_raw.max(v1_raw).clamp(0.0, 1.0);
                if v_hi <= v_lo || v_span <= 1e-12 {
                    continue;
                }
                let frac_y = ((v_hi - v_lo) / v_span).clamp(0.0, 1.0) as f32;
                let iy0 = (((1.0 - v_hi) * eff_h as f64).floor() as usize).min(eff_h - 1);
                let iy1 = (((1.0 - v_lo) * eff_h as f64).ceil() as usize).clamp(iy0 + 1, eff_h);

                for px in x0..x1 {
                    let clip_a = match &clip_ref {
                        Some(cl) => cl.alpha[srow + px],
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let (u0_raw, _) = inv.transform(px as f64, py as f64 + 0.5);
                    let (u1_raw, _) = inv.transform((px + 1) as f64, py as f64 + 0.5);
                    let u_span = (u1_raw - u0_raw).abs();
                    let u_lo = u0_raw.min(u1_raw).clamp(0.0, 1.0);
                    let u_hi = u0_raw.max(u1_raw).clamp(0.0, 1.0);
                    if u_hi <= u_lo || u_span <= 1e-12 {
                        continue;
                    }
                    let frac_x = ((u_hi - u_lo) / u_span).clamp(0.0, 1.0) as f32;
                    let ix0 = ((u_lo * eff_w as f64).floor() as usize).min(eff_w - 1);
                    let ix1 = ((u_hi * eff_w as f64).ceil() as usize).clamp(ix0 + 1, eff_w);

                    // Bound inner tap count to at most 8×8 strided grid for very huge ratios
                    let step_x = ((ix1 - ix0) / 8).max(1);
                    let step_y = ((iy1 - iy0) / 8).max(1);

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
                            for c in 0..ncomp.min(8) {
                                let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                                raw_comp[c] = s;
                                let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                                comp_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                            }
                            if is_mask {
                                if comp_vals[0] < 0.5 {
                                    a_sum += 1.0;
                                }
                            } else {
                                let mut masked = false;
                                if let Some(ck) = &color_key_mask {
                                    if (0..ncomp.min(8)).all(|c| raw_comp[c] >= ck[c].0 && raw_comp[c] <= ck[c].1) {
                                        masked = true;
                                    }
                                }
                                if !masked {
                                    if let Some((mw, mh, ref mvis)) = explicit_mask {
                                        let mx = ((ex * mw) / eff_w).min(mw - 1);
                                        let my = ((ey * mh) / eff_h).min(mh - 1);
                                        if mvis[my * mw + mx] == 0 {
                                            masked = true;
                                        }
                                    }
                                }
                                if !masked {
                                    let mut sa_val = 1.0f32;
                                    if let Some((sw, sh, ref sa)) = img_smask {
                                        let sx = ((ex * sw) / eff_w).min(sw - 1);
                                        let sy = ((ey * sh) / eff_h).min(sh - 1);
                                        sa_val = sa[sy * sw + sx];
                                    }
                                    let mut rgb = cs.to_rgb(&comp_vals[..ncomp.min(8)]);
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
                    Some(cl) => cl.alpha[srow + px],
                    None => 1.0,
                };
                if clip_a <= 0.0 {
                    continue;
                }

                // Image coordinates: (u, 1-v) because PDF image row 0 is at top (v = 1)
                let ix = ((u * iw as f64).floor() as usize).min(iw - 1);
                let iy = (((1.0 - v) * ih as f64).floor() as usize).min(ih - 1);
                let roff = iy * row_bytes;

                for c in 0..ncomp.min(8) {
                    let s = read_pixel_component(data, roff, ix * ncomp + c, bpc);
                    raw_comp[c] = s;
                    let (d0, d1) = decode.get(c).copied().unwrap_or((0.0, 1.0));
                    comp_vals[c] = d0 + (s as f64 / max_sample) * (d1 - d0);
                }

                if is_mask {
                    // Paint fill color (or record coverage for fill pattern) where decoded sample == 0 (or < 0.5)
                    if comp_vals[0] < 0.5 {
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

                // Color-key masking: skip pixel if ALL components fall inside [lo, hi]
                if let Some(ck) = &color_key_mask {
                    if (0..ncomp.min(8)).all(|c| raw_comp[c] >= ck[c].0 && raw_comp[c] <= ck[c].1) {
                        continue;
                    }
                }
                // Explicit stencil /Mask stream
                if let Some((mw, mh, ref mvis)) = explicit_mask {
                    let mx = ((u * mw as f64).floor() as usize).min(mw - 1);
                    let my = (((1.0 - v) * mh as f64).floor() as usize).min(mh - 1);
                    if mvis[my * mw + mx] == 0 {
                        continue;
                    }
                }

                let mut pix_alpha = fill_alpha;
                let mut sm_a = 1.0f32;
                if let Some((sw, sh, ref sa)) = img_smask {
                    let sx = ((u * sw as f64).floor() as usize).min(sw - 1);
                    let sy = (((1.0 - v) * sh as f64).floor() as usize).min(sh - 1);
                    sm_a = sa[sy * sw + sx];
                    pix_alpha *= sm_a;
                }

                let mut rgb = cs.to_rgb(&comp_vals[..ncomp.min(8)]);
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
    let mut end = len;
    let mut p = start;
    while p + 2 <= len {
        if data[p] == b'E'
            && data[p + 1] == b'I'
            && (p == start || is_whitespace(data[p - 1]))
            && (p + 2 == len || is_whitespace(data[p + 2]) || is_delimiter(data[p + 2]))
        {
            end = if p > start && is_whitespace(data[p - 1]) {
                p - 1
            } else {
                p
            };
            lex.pos = p + 2;
            break;
        }
        p += 1;
    }
    if end == len {
        lex.pos = len;
    }
    ContentToken::InlineImage {
        dict,
        data: data[start..end].to_vec(),
    }
}

fn read_form_bbox(doc: &Document, st: &PdfStream) -> Option<[f64; 4]> {
    let bb_raw = dict_get(&st.dict, b"BBox")?;
    let bb_obj = doc.resolve(bb_raw).ok()?;
    let arr = bb_obj.as_array()?;
    if arr.len() < 4 {
        return None;
    }
    let x0 = arr[0].as_f64()?;
    let y0 = arr[1].as_f64()?;
    let x1 = arr[2].as_f64()?;
    let y1 = arr[3].as_f64()?;
    Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
}

fn read_form_matrix(doc: &Document, st: &PdfStream) -> Matrix {
    dict_get(&st.dict, b"Matrix")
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

#[allow(clippy::too_many_arguments)]
fn blit_cached_form(
    dst: &mut Surface,
    src: &CachedFormSurface,
    total_ctm: Matrix,
    opacity: f32,
    mode: BlendMode,
    clip: Option<&ClipMask>,
    smask: Option<&SoftMask>,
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
    let sw = src.width;
    let sh = src.height;
    let dw = dst.width;
    let inv_bw = sw as f64 / bw_pt;
    let inv_bh = sh as f64 / bh_pt;

    // Anisotropic supersampling factor `ns × ns` based on source texels per destination pixel!
    // Eliminates subsampling aliasing & rotated-edge jaggedness on nested isolated Forms (`fractal`, `infinito`).
    let du_dx = inv.0[0] * inv_bw;
    let dv_dx = -inv.0[1] * inv_bh;
    let du_dy = inv.0[2] * inv_bw;
    let dv_dy = -inv.0[3] * inv_bh;
    let texels_per_px = du_dx.hypot(dv_dx).max(du_dy.hypot(dv_dy));
    let ns = (texels_per_px.ceil() as usize).clamp(2, 8);
    let inv_ns = 1.0 / ns as f64;
    let inv_n2 = 1.0f32 / (ns * ns) as f32;
    let sw_max = (sw - 1) as f64;
    let sh_max = (sh - 1) as f64;

    dst.ensure_bg();
    if mode != BlendMode::Normal || smask.is_some() || !dst.isolated || dst.knockout {
        dst.promote_to_f32();
    }

    let sample_pixel = |px: usize, py: usize| -> Option<([f32; 3], f32)> {
        let mut sum_a = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut sum_g = 0.0f32;
        let mut sum_b = 0.0f32;
        for sy in 0..ns {
            let fy_px = py as f64 + (sy as f64 + 0.5) * inv_ns;
            for sx in 0..ns {
                let fx_px = px as f64 + (sx as f64 + 0.5) * inv_ns;
                let (fx, fy) = inv.transform(fx_px, fy_px);
                if fx < bb[0] || fx > bb[2] || fy < bb[1] || fy > bb[3] {
                    continue;
                }
                let su = ((fx - bb[0]) * inv_bw - 0.5).clamp(0.0, sw_max);
                let sv = ((bb[3] - fy) * inv_bh - 0.5).clamp(0.0, sh_max);
                let ix0 = su.floor() as usize;
                let iy0 = sv.floor() as usize;
                let ix1 = (ix0 + 1).min(sw - 1);
                let iy1 = (iy0 + 1).min(sh - 1);
                let tx = (su - ix0 as f64) as f32;
                let ty = (sv - iy0 as f64) as f32;

                let p00 = src.pixels[iy0 * sw + ix0];
                let p10 = src.pixels[iy0 * sw + ix1];
                let p01 = src.pixels[iy1 * sw + ix0];
                let p11 = src.pixels[iy1 * sw + ix1];

                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;

                let a00 = w00 * p00[3];
                let a10 = w10 * p10[3];
                let a01 = w01 * p01[3];
                let a11 = w11 * p11[3];
                sum_a += a00 + a10 + a01 + a11;
                sum_r += a00 * p00[0] + a10 * p10[0] + a01 * p01[0] + a11 * p11[0];
                sum_g += a00 * p00[1] + a10 * p10[1] + a01 * p01[1] + a11 * p11[1];
                sum_b += a00 * p00[2] + a10 * p10[2] + a01 * p01[2] + a11 * p11[2];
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
            a,
        ))
    };

    let area_px = (x1 - x0) * (y1 - y0);
    if area_px >= 16_384 && dst.rgb8.is_none() && dst.isolated && !dst.knockout {
        // 10-core parallel row-band compositing for large supersampled Form blits (`fractal` & `infinito`!)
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
                        Some(cl) => cl.alpha[srow + px],
                        None => 1.0,
                    };
                    if clip_a <= 0.0 {
                        continue;
                    }
                    let sm_a = match smask {
                        Some(sm) => sm.alpha[srow + px],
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
                        let a_b = d[3];
                        let a_r = a_b + a_s - a_b * a_s;
                        if a_r <= 1e-7 {
                            continue;
                        }
                        if mode == BlendMode::Normal {
                            if a_s >= 0.99999 {
                                *d = [rgb[0], rgb[1], rgb[2], 1.0];
                            } else {
                                let kb = a_b * (1.0 - a_s);
                                let inv_ar = 1.0 / a_r;
                                d[0] = (kb * d[0] + a_s * rgb[0]) * inv_ar;
                                d[1] = (kb * d[1] + a_s * rgb[1]) * inv_ar;
                                d[2] = (kb * d[2] + a_s * rgb[2]) * inv_ar;
                                d[3] = a_r;
                            }
                        } else {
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
                Some(cl) => cl.alpha[srow + px],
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

/// Fast check: does `path` consist of a single axis-aligned rectangle (or 4-vertex closed rect)
/// whose transformed device bounding box completely contains `bbox`?
fn path_covers_bbox(path: &Path, ctm: Matrix, bbox: [usize; 4]) -> bool {
    let ops = &path.ops;
    let (mut min_x, mut min_y, mut max_x, mut max_y) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    // Reject non-axis-aligned CTM (rotation/shear)
    if ctm.0[1].abs() > 1e-6 || ctm.0[2].abs() > 1e-6 {
        return false;
    }
    let mut n_pts = 0usize;
    for &op in ops {
        match op {
            PathOp::MoveTo(x, y) | PathOp::LineTo(x, y) => {
                let (tx, ty) = ctm.transform(x, y);
                min_x = min_x.min(tx);
                max_x = max_x.max(tx);
                min_y = min_y.min(ty);
                max_y = max_y.max(ty);
                n_pts += 1;
            }
            PathOp::Close => {}
            _ => return false,
        }
    }
    if !(4..=5).contains(&n_pts) {
        return false;
    }
    // Verify all vertices sit on the corners of the bounding box (true rectangle)
    for &op in ops {
        if let PathOp::MoveTo(x, y) | PathOp::LineTo(x, y) = op {
            let (tx, ty) = ctm.transform(x, y);
            let on_x = (tx - min_x).abs() < 1e-4 || (tx - max_x).abs() < 1e-4;
            let on_y = (ty - min_y).abs() < 1e-4 || (ty - max_y).abs() < 1e-4;
            if !on_x || !on_y {
                return false;
            }
        }
    }
    min_x <= bbox[0] as f64 + 1e-5
        && min_y <= bbox[1] as f64 + 1e-5
        && max_x >= bbox[2] as f64 - 1e-5
        && max_y >= bbox[3] as f64 - 1e-5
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
                // 4×4 subpixel circle coverage
                let mut hits = 0u32;
                for sy in 0..4 {
                    let fy = py as f64 + (sy as f64 + 0.5) * 0.25 - cy;
                    let fy2 = fy * fy;
                    for sx in 0..4 {
                        let fx = px as f64 + (sx as f64 + 0.5) * 0.25 - cx;
                        if fx * fx + fy2 <= r2 {
                            hits += 1;
                        }
                    }
                }
                hits as f32 * 0.0625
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
                    let p = &mut surface.pixels[srow + px];
                    if a_s >= 0.99999 {
                        *p = [rgb[0], rgb[1], rgb[2], 1.0];
                    } else {
                        let a_b = p[3];
                        let a_r = a_b + a_s - a_b * a_s;
                        let inv = 1.0 / a_r;
                        let kb = a_b * (1.0 - a_s);
                        p[0] = (kb * p[0] + a_s * rgb[0]) * inv;
                        p[1] = (kb * p[1] + a_s * rgb[1]) * inv;
                        p[2] = (kb * p[2] + a_s * rgb[2]) * inv;
                        p[3] = a_r;
                    }
                }
            } else {
                let mut c = cov;
                if let Some(cl) = clip {
                    c *= cl.alpha[srow + px];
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
/// followed by whitespace or `/` (handles Pluma random whitespace without requiring `\n`!).
fn find_safe_paint_cut(data: &[u8], start: usize, limit: usize) -> Option<usize> {
    let mut i = start;
    // Advance past any potential string/comment on current line first
    while i < limit && data[i] != b'\n' {
        i += 1;
    }
    if i >= limit {
        return None;
    }
    i += 1;
    let mut saw_paint = false;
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
            b'<' => {
                i += 1;
                while i < limit && data[i] != b'>' {
                    i += 1;
                }
                if i < limit { i += 1; }
            }
            b'f' | b'S' if i > start && is_whitespace(data[i - 1]) => {
                let nxt = i + 1;
                if nxt < limit && (is_whitespace(data[nxt]) || data[nxt] == b'/') {
                    if saw_paint {
                        return Some(nxt);
                    }
                    saw_paint = true;
                }
                i += 1;
            }
            b'E' if i > start && is_whitespace(data[i - 1]) && i + 2 < limit && data[i + 1] == b'T' => {
                let nxt = i + 2;
                if is_whitespace(data[nxt]) || data[nxt] == b'/' {
                    if saw_paint {
                        return Some(nxt);
                    }
                    saw_paint = true;
                }
                i += 2;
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
}

impl SegInfo {
    fn apply_exit_state(&self, st: &mut GraphicsState) {
        if let Some(ref cs) = self.end_fill_cs {
            st.fill_cs = cs.clone();
            st.fill_pattern = None;
        }
        if let Some(ref c) = self.end_fill_color {
            st.fill_color = c.clone();
            st.fill_pattern = None;
        }
        if let Some(ref cs) = self.end_stroke_cs {
            st.stroke_cs = cs.clone();
            st.stroke_pattern = None;
        }
        if let Some(ref c) = self.end_stroke_color {
            st.stroke_color = c.clone();
            st.stroke_pattern = None;
        }
        if let Some((ref name, sz)) = self.end_font {
            st.text.font_name = name.clone();
            st.text.font_size = sz;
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
                    Some(b"DeviceRGB") => end_fill_cs = Some(ColorSpace::DeviceRGB),
                    Some(b"DeviceGray") => end_fill_cs = Some(ColorSpace::DeviceGray),
                    Some(b"DeviceCMYK") => end_fill_cs = Some(ColorSpace::DeviceCMYK),
                    _ => return impure(),
                },
                b"CS" if q_depth == 0 => match last_name {
                    Some(b"DeviceRGB") => end_stroke_cs = Some(ColorSpace::DeviceRGB),
                    Some(b"DeviceGray") => end_stroke_cs = Some(ColorSpace::DeviceGray),
                    Some(b"DeviceCMYK") => end_stroke_cs = Some(ColorSpace::DeviceCMYK),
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
                b"Td" | b"TD" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"ri" => {}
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
    SegInfo {
        pure: true,
        end_fill_cs,
        end_fill_color,
        end_stroke_cs,
        end_stroke_color,
        end_font,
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
        if !is_whitespace(b) && !is_delimiter(b) {
            while i < len && !is_whitespace(data[i]) && !is_delimiter(data[i]) {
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
    let pixels = &mut surface.pixels;
    let len = pixels.len();
    for &(idx_u32, rgba) in &stamp.spans {
        let idx = idx_u32 as usize;
        if idx >= len {
            continue;
        }
        let a_u = rgba[3];
        if a_u == 255 {
            pixels[idx] = [
                rgba[0] as f32 * INV255,
                rgba[1] as f32 * INV255,
                rgba[2] as f32 * INV255,
                1.0,
            ];
        } else {
            let a = a_u as f32 * INV255;
            let dst = &mut pixels[idx];
            let a_b = dst[3];
            let a_r = a_b + a - a_b * a;
            let inv = 1.0 / a_r;
            let kb = a_b * (1.0 - a);
            let sr = rgba[0] as f32 * INV255;
            let sg = rgba[1] as f32 * INV255;
            let sb = rgba[2] as f32 * INV255;
            dst[0] = (kb * dst[0] + a * sr) * inv;
            dst[1] = (kb * dst[1] + a * sg) * inv;
            dst[2] = (kb * dst[2] + a * sb) * inv;
            dst[3] = a_r;
        }
    }
}

#[inline(always)]
fn is_pure_path_byte(b: u8) -> bool {
    b.is_ascii_digit()
        || matches!(
            b,
            b'.' | b'+'
                | b'-'
                | b' '
                | b'\t'
                | b'\r'
                | b'\n'
                | b'\x0c'
                | b'm'
                | b'l'
                | b'c'
                | b'v'
                | b'y'
                | b'h'
                | b'r'
                | b'e'
        )
}

/// Find the end offset of a complete `h` or `re` operator at or after `start` (bounded by `limit`).
fn find_subpath_end_cut(data: &[u8], start: usize, limit: usize) -> Option<usize> {
    let mut i = start.max(1);
    while i < limit {
        let b = data[i];
        if b == b'h' && is_whitespace(data[i - 1]) {
            let nxt = i + 1;
            if nxt >= limit || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        } else if b == b'r' && i + 1 < limit && data[i + 1] == b'e' && is_whitespace(data[i - 1]) {
            let nxt = i + 2;
            if nxt >= limit || is_whitespace(data[nxt]) {
                return Some(nxt);
            }
        }
        i += 1;
    }
    None
}

/// Search backwards from `raw_end` for the end of the last complete `h` or `re` operator.
fn rfind_subpath_end_cut(data: &[u8], raw_end: usize) -> Option<usize> {
    let mut i = raw_end.min(data.len());
    while i >= 2 {
        i -= 1;
        let b = data[i];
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
    fn try_parallel_path_run_or_stroke(&mut self, slice: &[u8]) -> Option<usize> {
        if slice.len() < 2 * 1024 * 1024 {
            return None;
        }
        let n_threads = crate::pool::num_threads();
        if n_threads < 2 {
            return None;
        }

        // Fast 128-byte probe to reject non-path content in <100 ns!
        let probe = &slice[..128];
        let mut prev = 0u8;
        for &b in probe {
            if !is_pure_path_byte(b) || (prev == b'c' && b == b'm') {
                return None;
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
        if raw_end < 2 * 1024 * 1024 {
            return None;
        }

        // Backtrack to the end of the last complete `h` or `re` operator before `raw_end`
        let end = rfind_subpath_end_cut(slice, raw_end)?;
        if end < 2 * 1024 * 1024 {
            return None;
        }

        // Partition `[0..end]` into ~4× oversubscribed chunks cleanly at `h`/`re` boundaries
        // so heterogeneous P-cores dynamically steal more work than E-cores with ZERO extra memory!
        let target_chunks = (n_threads * 4).min(end / (1024 * 1024)).max(n_threads);
        let step = end / target_chunks;
        let mut cuts = Vec::with_capacity(target_chunks + 1);
        cuts.push(0usize);
        for t in 1..target_chunks {
            let approx = t * step;
            if approx <= *cuts.last().unwrap() + 65536 {
                continue;
            }
            if let Some(c) = find_subpath_end_cut(slice, approx, end) {
                if c > *cuts.last().unwrap() + 65536 && c + 1024 < end {
                    cuts.push(c);
                }
            }
        }
        cuts.push(end);
        let k = cuts.len() - 1;
        if k < 2 {
            return None;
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
                let (_, duty) =
                    dash_subpaths(&[], &self.state.dash_array, self.state.dash_phase, scale, None);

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
                let cuts_ref = &cuts;
                let n_workers = n_threads.min(k);
                let next_chunk = std::sync::atomic::AtomicUsize::new(0);
                let failed = std::sync::atomic::AtomicBool::new(false);

                let partials: Vec<std::sync::Mutex<Option<(Vec<f32>, Vec<f32>)>>> = (0..n_workers)
                    .map(|_| std::sync::Mutex::new(None))
                    .collect();

                crate::pool::parallel_for(n_workers, |wid| {
                    let mut area = vec![0.0f32; buf_len];
                    let mut delta = vec![0.0f32; buf_len];
                    let mut sub_scratch: Vec<Subpath> = Vec::with_capacity(512);
                    let mut dash_scratch: Vec<Subpath> = Vec::with_capacity(512);

                    // Worker 0 also strokes any ops already accumulated in `self.path` (e.g. from prior streams!)
                    if wid == 0 && !prior_ops.is_empty() {
                        let mut cur = 0usize;
                        while cur < prior_ops.len() {
                            let mut be = (cur + 2048).min(prior_ops.len());
                            while be < prior_ops.len()
                                && !matches!(prior_ops[be], PathOp::MoveTo(_, _))
                            {
                                be += 1;
                            }
                            accumulate_stroke_ops_batch(
                                &prior_ops[cur..be],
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
                            );
                            cur = be;
                        }
                    }

                    // Dynamic work-stealing loop over all `k` (~40) chunks using this worker's single buffer!
                    loop {
                        if failed.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let cid = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if cid >= k {
                            break;
                        }
                        let chunk = &slice[cuts_ref[cid]..cuts_ref[cid + 1]];
                        let ok = parse_path_ops_chunk_batched(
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
                                );
                            },
                        );
                        if !ok {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                    *partials[wid].lock().unwrap() = Some((area, delta));
                });

                let mut buffers = Vec::with_capacity(n_workers);
                let mut all_ok = !failed.load(std::sync::atomic::Ordering::Relaxed);
                if all_ok {
                    for m in partials {
                        if let Some(b) = m.into_inner().unwrap() {
                            buffers.push(b);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if all_ok {
                    self.path.clear();
                    if duty > 0.0 {
                        if self.dash_layer.active {
                            self.dash_layer
                                .flush(&mut self.surface, self.state.clip.as_deref());
                        }
                        self.flush_pending_clip_fill();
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
                    return Some(after + 1);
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
            let p = m.into_inner().unwrap()?;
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

        Some(end)
    }
}
