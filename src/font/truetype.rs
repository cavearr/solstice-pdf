// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{PdfError, Result};
use crate::font::FontBytes;
use crate::render::path::Path;
use crate::render::state::Matrix;

/// Pure-Rust TrueType / OpenType (`sfnt` & `ttcf` collection) parser.
/// Extracts exact quadratic Bézier glyph outlines and horizontal advance widths (in 1/1000 em).

#[derive(Clone)]
pub struct TrueTypeFont {
    data: FontBytes,
    pub units_per_em: f64,
    pub num_glyphs: usize,
    index_to_loc_format: i16,
    num_hmetrics: usize,
    loca_off: usize,
    glyf_off: usize,
    glyf_len: usize,
    hmtx_off: usize,
    /// Unicode codepoint -> GID (from cmap 3,1 / 3,10 / 0,3 / 0,4 / 3,0).
    unicode_cmap: HashMap<u32, u16>,
    /// Sorted Format 12 `(start_cp, end_cp, start_gid)` ranges beyond the direct HashMap budget.
    unicode_ranges: Vec<(u32, u32, u32)>,
    /// True only when a genuine Unicode cmap (platform 3,1 / 3,10 / 0,*) exists (not symbol 3,0).
    has_real_unicode_cmap: bool,
    /// Single-byte MacRoman / platform 1,0 cmap if present.
    mac_cmap: HashMap<u8, u16>,
    /// Dedicated Microsoft Symbol (platform 3, encoding 0) cmap if present (`A2-ALTO-11`).
    sym_cmap: HashMap<u8, u16>,
    /// Byte range `(offset, len)` of `post` table, parsed lazily on first `gid_for_name()` call.
    post_range: Option<(usize, usize)>,
    /// Lazily populated glyph name -> GID map from `post` Format 2.0 table.
    post_names: Arc<std::sync::OnceLock<HashMap<String, u16>>>,
    /// Optional CFF table offset if OpenType-CFF (`OTTO`).
    pub cff_range: Option<(usize, usize)>,
    /// Pre-compiled TrueType bytecode VM state for "tricky" CJK fonts (`DFKaiShu`, `PMingLiU`, etc.).
    tricky_hint: Option<Arc<crate::font::tt_hint::TrickyHintProgram>>,
}

impl TrueTypeFont {
    pub fn parse(data: &[u8]) -> Result<Self> {
        Self::parse_bytes(FontBytes::Owned(Arc::from(data)))
    }

    pub fn parse_bytes(bytes: FontBytes) -> Result<Self> {
        let data = bytes.as_slice();
        if data.len() >= 16 && &data[0..4] == b"ttcf" {
            let num_fonts = read_u32(data, 8) as usize;
            if num_fonts > 0 {
                let off0 = read_u32(data, 12) as usize;
                return Self::parse_face_bytes(bytes, off0);
            }
        }
        Self::parse_face_bytes(bytes, 0)
    }

    /// Parse a face inside a `.ttc` TrueType Collection matching `ps_name_substr` (or face 0).
    pub fn parse_ttc_matching(data: &[u8], want_bold: bool, want_italic: bool) -> Result<Self> {
        Self::parse_ttc_matching_bytes(FontBytes::Owned(Arc::from(data)), want_bold, want_italic)
    }

    pub fn parse_ttc_matching_bytes(
        bytes: FontBytes,
        want_bold: bool,
        want_italic: bool,
    ) -> Result<Self> {
        let data = bytes.as_slice();
        if data.len() < 12 || &data[0..4] != b"ttcf" {
            return Self::parse_face_bytes(bytes, 0);
        }
        let num_fonts = read_u32(data, 8) as usize;
        let header_end = num_fonts
            .checked_mul(4)
            .and_then(|b| b.checked_add(12))
            .ok_or_else(|| PdfError::Syntax("ttc: header overflow".into()))?;
        if num_fonts == 0 || header_end > data.len() {
            return Err(PdfError::Syntax("ttc: invalid header".into()));
        }
        let mut best_off = read_u32(data, 12) as usize;
        let mut best_score = -1i32;

        for i in 0..num_fonts.min(64) {
            let off = read_u32(data, 12 + i * 4) as usize;
            if let Some((ps_name, is_bold, is_italic)) = read_face_style(data, off) {
                let mut score = 0i32;
                if is_bold == want_bold {
                    score += 4;
                }
                if is_italic == want_italic {
                    score += 4;
                }
                // Prefer non-light/non-condensed standard faces
                let low = ps_name.to_ascii_lowercase();
                if !low.contains("light") && !low.contains("oblique") && !low.contains("narrow") && !low.contains("condensed") {
                    score += 1;
                }
                if want_italic && (low.contains("oblique") || low.contains("italic")) {
                    score += 2;
                }
                if score > best_score {
                    best_score = score;
                    best_off = off;
                }
            }
        }
        Self::parse_face_bytes(bytes, best_off)
    }

    pub fn parse_face(data: &[u8], sfnt_offset: usize) -> Result<Self> {
        Self::parse_face_bytes(FontBytes::Owned(Arc::from(data)), sfnt_offset)
    }

    pub fn parse_face_bytes(bytes: FontBytes, sfnt_offset: usize) -> Result<Self> {
        let data = bytes.as_slice();
        if sfnt_offset.checked_add(12).map_or(true, |e| e > data.len()) {
            return Err(PdfError::Syntax("ttf: truncated header".into()));
        }
        let num_tables = read_u16(data, sfnt_offset + 4) as usize;
        let mut tables: HashMap<[u8; 4], (usize, usize)> = HashMap::new();
        for i in 0..num_tables.min(128) {
            let Some(off) = sfnt_offset.checked_add(12 + i * 16) else {
                break;
            };
            if off.checked_add(16).map_or(true, |e| e > data.len()) {
                break;
            }
            let tag = [data[off], data[off + 1], data[off + 2], data[off + 3]];
            let toff = read_u32(data, off + 8) as usize;
            let tlen = read_u32(data, off + 12) as usize;
            if toff < data.len() {
                tables.insert(tag, (toff, tlen.min(data.len() - toff)));
            }
        }

        let (head_off, head_len) = tables
            .get(b"head")
            .copied()
            .ok_or_else(|| PdfError::Syntax("ttf: missing head".into()))?;
        if head_len < 54 || head_off + 54 > data.len() {
            return Err(PdfError::Syntax("ttf: short head".into()));
        }
        // Validate OpenType `head.magicNumber` (0x5F0F3CF5): reject byte-corrupted embedded TTFs
        // so `PdfFont` cleanly falls back to the matching system font (like FreeType/MuPDF/PDFium).
        let magic = read_u32(data, head_off + 12);
        if magic != 0x5F0F_3CF5 && magic != 0 {
            return Err(PdfError::Syntax("ttf: invalid head magic".into()));
        }
        let units_per_em = (read_u16(data, head_off + 18) as f64).max(16.0);
        let index_to_loc_format = read_i16(data, head_off + 50);

        let num_glyphs = tables
            .get(b"maxp")
            .filter(|&&(_, l)| l >= 6)
            .map(|&(o, _)| {
                if o + 6 <= data.len() { read_u16(data, o + 4) as usize } else { 0 }
            })
            .unwrap_or(0);

        let num_hmetrics = tables
            .get(b"hhea")
            .filter(|&&(_, l)| l >= 36)
            .map(|&(o, _)| read_u16(data, o + 34) as usize)
            .unwrap_or(0);

        let loca_off = tables.get(b"loca").map(|&(o, _)| o).unwrap_or(usize::MAX);
        let (glyf_off, glyf_len) = tables
            .get(b"glyf")
            .copied()
            .unwrap_or((usize::MAX, 0));
        let hmtx_off = tables.get(b"hmtx").map(|&(o, _)| o).unwrap_or(usize::MAX);
        let cff_range = tables.get(b"CFF ").copied();

        let mut unicode_cmap = HashMap::new();
        let mut unicode_ranges = Vec::new();
        let mut mac_cmap = HashMap::new();
        let mut sym_cmap = HashMap::new();
        let mut has_real_unicode_cmap = false;
        if let Some(&(cmap_off, cmap_len)) = tables.get(b"cmap") {
            let end = cmap_off.saturating_add(cmap_len).min(data.len());
            if cmap_off < end {
                has_real_unicode_cmap = parse_cmap(
                    &data[cmap_off..end],
                    &mut unicode_cmap,
                    &mut unicode_ranges,
                    &mut mac_cmap,
                    &mut sym_cmap,
                );
            }
        }

        let post_range = tables.get(b"post").copied();
        let post_names = Arc::new(std::sync::OnceLock::new());

        let tricky_hint = if crate::font::tt_hint::TrickyHintProgram::is_tricky_font(data, &tables) {
            crate::font::tt_hint::TrickyHintProgram::compile(data, &tables, units_per_em as i32)
                .map(Arc::new)
        } else {
            None
        };

        Ok(Self {
            data: bytes,
            units_per_em,
            num_glyphs,
            index_to_loc_format,
            num_hmetrics,
            loca_off,
            glyf_off,
            glyf_len,
            hmtx_off,
            unicode_cmap,
            unicode_ranges,
            has_real_unicode_cmap,
            mac_cmap,
            sym_cmap,
            post_range,
            post_names,
            cff_range,
            tricky_hint,
        })
    }

    pub fn gid_for_name(&self, name: &str) -> Option<u16> {
        let map = self.post_names.get_or_init(|| {
            let mut m = HashMap::new();
            if let Some((post_off, post_len)) = self.post_range {
                let data = self.data.as_slice();
                let end = post_off.saturating_add(post_len).min(data.len());
                if post_off < end {
                    parse_post_names(&data[post_off..end], &mut m);
                }
            }
            m
        });
        map.get(name).copied()
    }

    pub fn gid_for_unicode(&self, cp: u32) -> Option<u16> {
        if let Some(&g) = self.unicode_cmap.get(&cp) {
            return Some(g);
        }
        if !self.unicode_ranges.is_empty() {
            let idx = self.unicode_ranges.partition_point(|&(sc, _, _)| sc <= cp);
            if idx > 0 {
                let (sc, ec, sg) = self.unicode_ranges[idx - 1];
                if cp >= sc && cp <= ec {
                    return Some((sg.wrapping_add(cp - sc)) as u16);
                }
            }
        }
        None
    }

    pub fn has_unicode_cmap(&self) -> bool {
        self.has_real_unicode_cmap && (!self.unicode_cmap.is_empty() || !self.unicode_ranges.is_empty())
    }

    pub fn gid_for_mac(&self, code: u8) -> Option<u16> {
        self.mac_cmap.get(&code).copied()
    }

    pub fn gid_for_symbol(&self, code: u8) -> Option<u16> {
        self.sym_cmap.get(&code).copied()
    }

    pub fn has_mac_cmap(&self) -> bool {
        !self.mac_cmap.is_empty()
    }

    pub fn has_symbol_cmap(&self) -> bool {
        !self.sym_cmap.is_empty()
    }

    /// Horizontal advance width scaled to 1000-unit PDF glyph space.
    pub fn advance_width_1000(&self, gid: u16) -> Option<f64> {
        if self.hmtx_off == usize::MAX || self.num_hmetrics == 0 {
            return None;
        }
        let idx = (gid as usize).min(self.num_hmetrics - 1);
        let off = self.hmtx_off + idx * 4;
        let data = self.data.as_slice();
        if off + 2 > data.len() {
            return None;
        }
        let adv = read_u16(data, off) as f64;
        Some(adv * 1000.0 / self.units_per_em)
    }

    /// Extract glyph outline scaled to 1000-unit PDF glyph space (divide by 1000 to get em-space).
    pub fn glyph_outline_1000(&self, gid: u16) -> Path {
        let mut path = Path::new();
        if self.loca_off == usize::MAX || self.glyf_off == usize::MAX {
            return path;
        }
        let scale = 1000.0 / self.units_per_em;
        let m = Matrix([scale, 0.0, 0.0, scale, 0.0, 0.0]);
        if let Some(ref tricky) = self.tricky_hint {
            let mut zone = crate::font::tt_hint::HintZone::default();
            let mut visiting = Vec::with_capacity(8);
            let mut budget = 512usize;
            if self.build_tricky_glyph(tricky, gid, Matrix([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 0, &mut visiting, &mut budget, &mut zone) {
                emit_hint_zone(&zone, m, &mut path);
                return path;
            }
        }
        let mut visiting = Vec::with_capacity(8);
        let mut budget = 512usize;
        self.build_glyph(gid, m, 0, &mut visiting, &mut budget, &mut path);
        path
    }

    fn glyph_hmetrics_raw(&self, gid: u16) -> (i32, i32) {
        if self.hmtx_off == usize::MAX || self.num_hmetrics == 0 {
            return (self.units_per_em as i32, 0);
        }
        let data = self.data.as_slice();
        let gi = gid as usize;
        if gi < self.num_hmetrics {
            let off = self.hmtx_off + gi * 4;
            if off + 4 <= data.len() {
                return (read_u16(data, off) as i32, read_i16(data, off + 2) as i32);
            }
        } else {
            let last_off = self.hmtx_off + (self.num_hmetrics - 1) * 4;
            let adv = if last_off + 2 <= data.len() {
                read_u16(data, last_off) as i32
            } else {
                self.units_per_em as i32
            };
            let lsb_off = self.hmtx_off + self.num_hmetrics * 4 + (gi - self.num_hmetrics) * 2;
            let lsb = if lsb_off + 2 <= data.len() {
                read_i16(data, lsb_off) as i32
            } else {
                0
            };
            return (adv, lsb);
        }
        (self.units_per_em as i32, 0)
    }

    fn build_tricky_glyph(
        &self,
        tricky: &crate::font::tt_hint::TrickyHintProgram,
        gid: u16,
        mat: Matrix,
        depth: usize,
        visiting: &mut Vec<u16>,
        budget: &mut usize,
        out_zone: &mut crate::font::tt_hint::HintZone,
    ) -> bool {
        if depth > 16 || *budget == 0 || visiting.contains(&gid) {
            return false;
        }
        *budget -= 1;
        let Some((start, end)) = self.glyph_data_range(gid) else {
            return false;
        };
        let g = &self.data.as_slice()[start..end];
        if g.len() < 10 {
            return false;
        }
        visiting.push(gid);
        let xmin = read_i16(g, 2) as i32;
        let num_contours = read_i16(g, 0);
        let mut local = crate::font::tt_hint::HintZone::default();
        let mut instr: &[u8] = &[];

        if num_contours > 0 {
            let nc = num_contours as usize;
            if 10 + nc * 2 + 2 <= g.len() {
                let mut end_pts = Vec::with_capacity(nc);
                for i in 0..nc {
                    end_pts.push(read_u16(g, 10 + i * 2) as usize);
                }
                let npts = end_pts.last().copied().unwrap_or(0) + 1;
                let ins_off = 10 + nc * 2;
                let ins_len = read_u16(g, ins_off) as usize;
                let mut pos = ins_off + 2 + ins_len;
                if npts <= 4096 && pos <= g.len() {
                    instr = &g[ins_off + 2..ins_off + 2 + ins_len];
                    let mut flags = Vec::with_capacity(npts);
                    while flags.len() < npts && pos < g.len() {
                        let f = g[pos];
                        pos += 1;
                        flags.push(f);
                        if (f & 0x08) != 0 && pos < g.len() {
                            let rep = g[pos] as usize;
                            pos += 1;
                            let take = rep.min(npts - flags.len());
                            flags.resize(flags.len() + take, f);
                        }
                    }
                    if flags.len() == npts {
                        let mut xs = Vec::with_capacity(npts);
                        let mut cur_x = 0i32;
                        let mut ok = true;
                        for &f in &flags {
                            let dx = if (f & 0x02) != 0 {
                                if pos >= g.len() { ok = false; break; }
                                let v = g[pos] as i32;
                                pos += 1;
                                if (f & 0x10) != 0 { v } else { -v }
                            } else if (f & 0x10) != 0 {
                                0
                            } else {
                                if pos + 2 > g.len() { ok = false; break; }
                                let v = read_i16(g, pos) as i32;
                                pos += 2;
                                v
                            };
                            cur_x += dx;
                            xs.push(cur_x);
                        }
                        if ok {
                            let mut ys = Vec::with_capacity(npts);
                            let mut cur_y = 0i32;
                            for &f in &flags {
                                let dy = if (f & 0x04) != 0 {
                                    if pos >= g.len() { 0 } else {
                                        let v = g[pos] as i32;
                                        pos += 1;
                                        if (f & 0x20) != 0 { v } else { -v }
                                    }
                                } else if (f & 0x20) != 0 {
                                    0
                                } else if pos + 2 > g.len() {
                                    0
                                } else {
                                    let v = read_i16(g, pos) as i32;
                                    pos += 2;
                                    v
                                };
                                cur_y += dy;
                                ys.push(cur_y);
                            }
                            local.orig_x.reserve(npts + 4);
                            local.orig_y.reserve(npts + 4);
                            local.cur_x.reserve(npts + 4);
                            local.cur_y.reserve(npts + 4);
                            local.tags.reserve(npts + 4);
                            for i in 0..npts {
                                let fx = xs[i].saturating_mul(64);
                                let fy = ys[i].saturating_mul(64);
                                local.orig_x.push(fx);
                                local.orig_y.push(fy);
                                local.cur_x.push(fx);
                                local.cur_y.push(fy);
                                local.tags.push(flags[i] & 1);
                            }
                            local.end_pts = end_pts;
                        }
                    }
                }
            }
        } else if num_contours < 0 {
            let mut pos = 10usize;
            let mut has_ins = false;
            loop {
                if pos + 4 > g.len() {
                    break;
                }
                let flags = read_u16(g, pos);
                let sub_gid = read_u16(g, pos + 2);
                pos += 4;
                let (arg1, arg2) = if (flags & 0x0001) != 0 {
                    if pos + 4 > g.len() { break; }
                    let a1 = read_i16(g, pos) as f64;
                    let a2 = read_i16(g, pos + 2) as f64;
                    pos += 4;
                    (a1, a2)
                } else {
                    if pos + 2 > g.len() { break; }
                    let a1 = (g[pos] as i8) as f64;
                    let a2 = (g[pos + 1] as i8) as f64;
                    pos += 2;
                    (a1, a2)
                };
                let (mut a, mut b, mut c, mut d) = (1.0, 0.0, 0.0, 1.0);
                if (flags & 0x0008) != 0 {
                    if pos + 2 > g.len() { break; }
                    let s = (read_i16(g, pos) as f64) / 16384.0;
                    pos += 2;
                    a = s;
                    d = s;
                } else if (flags & 0x0040) != 0 {
                    if pos + 4 > g.len() { break; }
                    a = (read_i16(g, pos) as f64) / 16384.0;
                    d = (read_i16(g, pos + 2) as f64) / 16384.0;
                    pos += 4;
                } else if (flags & 0x0080) != 0 {
                    if pos + 8 > g.len() { break; }
                    a = (read_i16(g, pos) as f64) / 16384.0;
                    b = (read_i16(g, pos + 2) as f64) / 16384.0;
                    c = (read_i16(g, pos + 4) as f64) / 16384.0;
                    d = (read_i16(g, pos + 6) as f64) / 16384.0;
                    pos += 8;
                }
                if (flags & 0x0100) != 0 {
                    has_ins = true;
                }
                let (e, f) = if (flags & 0x0002) != 0 {
                    (arg1, arg2)
                } else {
                    (0.0, 0.0)
                };
                let base_pts = local.cur_x.len();
                let sub_mat = Matrix([a, b, c, d, e, f]);
                self.build_tricky_glyph(tricky, sub_gid, sub_mat, depth + 1, visiting, budget, &mut local);
                // Anchor-point matching if ARGS_ARE_XY_VALUES == 0
                if (flags & 0x0002) == 0 {
                    let p_base = arg1 as usize;
                    let p_sub = base_pts + (arg2 as usize);
                    if p_base < base_pts && p_sub < local.cur_x.len() {
                        let dx = local.cur_x[p_base] - local.cur_x[p_sub];
                        let dy = local.cur_y[p_base] - local.cur_y[p_sub];
                        for idx in base_pts..local.cur_x.len() {
                            local.orig_x[idx] = local.orig_x[idx].saturating_add(dx);
                            local.orig_y[idx] = local.orig_y[idx].saturating_add(dy);
                            local.cur_x[idx] = local.cur_x[idx].saturating_add(dx);
                            local.cur_y[idx] = local.cur_y[idx].saturating_add(dy);
                        }
                    }
                }
                if (flags & 0x0020) == 0 {
                    break;
                }
            }
            if has_ins && pos + 2 <= g.len() {
                let ins_len = read_u16(g, pos) as usize;
                let end_ins = (pos + 2 + ins_len).min(g.len());
                instr = &g[pos + 2..end_ins];
            }
        }

        visiting.pop();

        // Execute glyph instructions with 4 TrueType phantom points
        if !instr.is_empty() && !local.cur_x.is_empty() {
            let (adv, lsb) = self.glyph_hmetrics_raw(gid);
            let pp0_x = (xmin - lsb).saturating_mul(64);
            let pp1_x = (xmin - lsb + adv).saturating_mul(64);
            for &(px, py) in &[(pp0_x, 0), (pp1_x, 0), (0, 0), (0, 0)] {
                local.orig_x.push(px);
                local.orig_y.push(py);
                local.cur_x.push(px);
                local.cur_y.push(py);
                local.tags.push(0);
            }
            tricky.run_glyph(&mut local, instr);
            // Strip the 4 phantom points before appending to parent zone
            let keep = local.cur_x.len().saturating_sub(4);
            local.orig_x.truncate(keep);
            local.orig_y.truncate(keep);
            local.cur_x.truncate(keep);
            local.cur_y.truncate(keep);
            local.tags.truncate(keep);
        }

        // Transform local points by `mat` and append into `out_zone`
        let pt_off = out_zone.cur_x.len();
        let is_id = (mat.0[0] - 1.0).abs() < 1e-9
            && mat.0[1].abs() < 1e-9
            && mat.0[2].abs() < 1e-9
            && (mat.0[3] - 1.0).abs() < 1e-9
            && mat.0[4].abs() < 1e-9
            && mat.0[5].abs() < 1e-9;
        for i in 0..local.cur_x.len() {
            let (nx, ny) = if is_id {
                (local.cur_x[i], local.cur_y[i])
            } else {
                let (tx, ty) = mat.transform(local.cur_x[i] as f64 / 64.0, local.cur_y[i] as f64 / 64.0);
                ((tx * 64.0).round() as i32, (ty * 64.0).round() as i32)
            };
            out_zone.orig_x.push(nx);
            out_zone.orig_y.push(ny);
            out_zone.cur_x.push(nx);
            out_zone.cur_y.push(ny);
            out_zone.tags.push(local.tags[i] & 1);
        }
        for &ep in &local.end_pts {
            out_zone.end_pts.push(pt_off + ep);
        }
        !out_zone.cur_x.is_empty()
    }

    fn glyph_data_range(&self, gid: u16) -> Option<(usize, usize)> {
        let gi = gid as usize;
        if gi >= self.num_glyphs {
            return None;
        }
        let data = self.data.as_slice();
        let (off0, off1) = if self.index_to_loc_format == 0 {
            let p = self.loca_off + gi * 2;
            if p + 4 > data.len() {
                return None;
            }
            (
                (read_u16(data, p) as usize) * 2,
                (read_u16(data, p + 2) as usize) * 2,
            )
        } else {
            let p = self.loca_off + gi * 4;
            if p + 8 > data.len() {
                return None;
            }
            (
                read_u32(data, p) as usize,
                read_u32(data, p + 4) as usize,
            )
        };
        if off1 == off0 {
            return None;
        }
        // Tolerate non-monotonic/unsorted `loca` tables (e.g. Apache FOP subsets) where
        // `loca[gid + 1] < loca[gid]`: extend slice to end of `glyf` since simple/compound
        // glyph parsers stop cleanly at `npts` / end-of-components.
        let eff_off1 = if off1 < off0 { self.glyf_len } else { off1 };
        if eff_off1 <= off0 {
            return None;
        }
        let start = self.glyf_off.checked_add(off0)?;
        let end = self.glyf_off.checked_add(eff_off1)?.min(data.len());
        if start >= end {
            return None;
        }
        Some((start, end))
    }

    fn build_glyph(
        &self,
        gid: u16,
        mat: Matrix,
        depth: usize,
        visiting: &mut Vec<u16>,
        budget: &mut usize,
        out: &mut Path,
    ) {
        const MAX_GLYPH_PATH_OPS: usize = 16_384;
        if depth > 16 || *budget == 0 || out.ops.len() >= MAX_GLYPH_PATH_OPS || visiting.contains(&gid) {
            return;
        }
        *budget -= 1;
        let Some((start, end)) = self.glyph_data_range(gid) else {
            return;
        };
        let g = &self.data.as_slice()[start..end];
        if g.len() < 10 {
            return;
        }
        visiting.push(gid);
        let num_contours = read_i16(g, 0);
        if num_contours >= 0 {
            self.parse_simple_glyph(g, num_contours as usize, mat, out);
        } else {
            self.parse_compound_glyph(g, mat, depth, visiting, budget, out);
        }
        visiting.pop();
    }

    fn parse_simple_glyph(&self, g: &[u8], num_contours: usize, mat: Matrix, out: &mut Path) {
        if num_contours == 0 || 10 + num_contours * 2 + 2 > g.len() {
            return;
        }
        let mut end_pts = Vec::with_capacity(num_contours);
        for i in 0..num_contours {
            end_pts.push(read_u16(g, 10 + i * 2) as usize);
        }
        let npts = end_pts.last().copied().unwrap_or(0) + 1;
        if npts > 16_384 || out.ops.len().saturating_add(npts) > 16_384 {
            return;
        }
        let ins_len_off = 10 + num_contours * 2;
        let ins_len = read_u16(g, ins_len_off) as usize;
        let mut pos = ins_len_off + 2 + ins_len;
        if pos > g.len() {
            return;
        }

        // Read flags
        let mut flags = Vec::with_capacity(npts);
        while flags.len() < npts && pos < g.len() {
            let f = g[pos];
            pos += 1;
            flags.push(f);
            if (f & 0x08) != 0 && pos < g.len() {
                let rep = g[pos] as usize;
                pos += 1;
                let take = rep.min(npts - flags.len());
                flags.resize(flags.len() + take, f);
            }
        }
        if flags.len() < npts {
            return;
        }

        // Read X coordinates
        let mut xs = Vec::with_capacity(npts);
        let mut cur_x = 0i32;
        for &f in &flags {
            let dx = if (f & 0x02) != 0 {
                if pos >= g.len() {
                    return;
                }
                let v = g[pos] as i32;
                pos += 1;
                if (f & 0x10) != 0 { v } else { -v }
            } else if (f & 0x10) != 0 {
                0
            } else {
                if pos + 2 > g.len() {
                    return;
                }
                let v = read_i16(g, pos) as i32;
                pos += 2;
                v
            };
            cur_x += dx;
            xs.push(cur_x as f64);
        }

        // Read Y coordinates (tolerate 1-2 missing trailing bytes in damaged real-world subsets)
        let mut ys = Vec::with_capacity(npts);
        let mut cur_y = 0i32;
        for &f in &flags {
            let dy = if (f & 0x04) != 0 {
                if pos >= g.len() {
                    0
                } else {
                    let v = g[pos] as i32;
                    pos += 1;
                    if (f & 0x20) != 0 { v } else { -v }
                }
            } else if (f & 0x20) != 0 {
                0
            } else if pos + 2 > g.len() {
                0
            } else {
                let v = read_i16(g, pos) as i32;
                pos += 2;
                v
            };
            cur_y += dy;
            ys.push(cur_y as f64);
        }

        // Emit contours with TrueType implicit on-curve midpoints between consecutive off-curve points
        let mut start_idx = 0usize;
        for &end_idx in &end_pts {
            if end_idx >= npts || end_idx < start_idx {
                break;
            }
            let cnt = end_idx - start_idx + 1;
            if cnt < 2 {
                start_idx = end_idx + 1;
                continue;
            }
            let pt = |k: usize| {
                let idx = start_idx + (k % cnt);
                let (tx, ty) = mat.transform(xs[idx], ys[idx]);
                (tx, ty, (flags[idx] & 1) != 0)
            };

            let p0 = pt(0);
            let p_last = pt(cnt - 1);
            let (first_x, first_y, start_k) = if p0.2 {
                (p0.0, p0.1, 1usize)
            } else if p_last.2 {
                (p_last.0, p_last.1, 0usize)
            } else {
                (0.5 * (p_last.0 + p0.0), 0.5 * (p_last.1 + p0.1), 0usize)
            };

            out.move_to(first_x, first_y);
            let mut k = start_k;
            let limit = start_k + cnt;
            while k < limit {
                let p = pt(k);
                if p.2 {
                    out.line_to(p.0, p.1);
                    k += 1;
                } else {
                    let next = pt(k + 1);
                    if next.2 {
                        out.quad_to(p.0, p.1, next.0, next.1);
                        k += 2;
                    } else {
                        let mx = 0.5 * (p.0 + next.0);
                        let my = 0.5 * (p.1 + next.1);
                        out.quad_to(p.0, p.1, mx, my);
                        k += 1;
                    }
                }
            }
            out.close();
            start_idx = end_idx + 1;
        }
    }

    fn parse_compound_glyph(
        &self,
        g: &[u8],
        mat: Matrix,
        depth: usize,
        visiting: &mut Vec<u16>,
        budget: &mut usize,
        out: &mut Path,
    ) {
        let mut pos = 10usize;
        loop {
            if pos + 4 > g.len() {
                break;
            }
            let flags = read_u16(g, pos);
            let sub_gid = read_u16(g, pos + 2);
            pos += 4;

            let (arg1, arg2) = if (flags & 0x0001) != 0 {
                if pos + 4 > g.len() {
                    break;
                }
                let a1 = read_i16(g, pos) as f64;
                let a2 = read_i16(g, pos + 2) as f64;
                pos += 4;
                (a1, a2)
            } else {
                if pos + 2 > g.len() {
                    break;
                }
                let a1 = (g[pos] as i8) as f64;
                let a2 = (g[pos + 1] as i8) as f64;
                pos += 2;
                (a1, a2)
            };

            let (mut a, mut b, mut c, mut d) = (1.0, 0.0, 0.0, 1.0);
            if (flags & 0x0008) != 0 {
                if pos + 2 > g.len() {
                    break;
                }
                let s = (read_i16(g, pos) as f64) / 16384.0;
                pos += 2;
                a = s;
                d = s;
            } else if (flags & 0x0040) != 0 {
                if pos + 4 > g.len() {
                    break;
                }
                a = (read_i16(g, pos) as f64) / 16384.0;
                d = (read_i16(g, pos + 2) as f64) / 16384.0;
                pos += 4;
            } else if (flags & 0x0080) != 0 {
                if pos + 8 > g.len() {
                    break;
                }
                a = (read_i16(g, pos) as f64) / 16384.0;
                b = (read_i16(g, pos + 2) as f64) / 16384.0;
                c = (read_i16(g, pos + 4) as f64) / 16384.0;
                d = (read_i16(g, pos + 6) as f64) / 16384.0;
                pos += 8;
            }

            let (e, f) = if (flags & 0x0002) != 0 {
                (arg1, arg2)
            } else {
                (0.0, 0.0)
            };
            let sub_mat = mat.concat(Matrix([a, b, c, d, e, f]));
            self.build_glyph(sub_gid, sub_mat, depth + 1, visiting, budget, out);
            if *budget == 0 {
                break;
            }

            if (flags & 0x0020) == 0 {
                break;
            }
        }
    }
}

fn emit_hint_zone(zone: &crate::font::tt_hint::HintZone, mat: Matrix, out: &mut Path) {
    let npts = zone.cur_x.len();
    let mut start_idx = 0usize;
    for &end_idx in &zone.end_pts {
        if end_idx >= npts || end_idx < start_idx {
            break;
        }
        let cnt = end_idx - start_idx + 1;
        if cnt < 2 {
            start_idx = end_idx + 1;
            continue;
        }
        let pt = |k: usize| {
            let idx = start_idx + (k % cnt);
            let (tx, ty) = mat.transform(
                zone.cur_x[idx] as f64 / 64.0,
                zone.cur_y[idx] as f64 / 64.0,
            );
            (tx, ty, (zone.tags[idx] & 1) != 0)
        };
        let p0 = pt(0);
        let p_last = pt(cnt - 1);
        let (first_x, first_y, start_k) = if p0.2 {
            (p0.0, p0.1, 1usize)
        } else if p_last.2 {
            (p_last.0, p_last.1, 0usize)
        } else {
            (0.5 * (p_last.0 + p0.0), 0.5 * (p_last.1 + p0.1), 0usize)
        };
        out.move_to(first_x, first_y);
        let mut k = start_k;
        let limit = start_k + cnt;
        while k < limit {
            let p = pt(k);
            if p.2 {
                out.line_to(p.0, p.1);
                k += 1;
            } else {
                let next = pt(k + 1);
                if next.2 {
                    out.quad_to(p.0, p.1, next.0, next.1);
                    k += 2;
                } else {
                    let mx = 0.5 * (p.0 + next.0);
                    let my = 0.5 * (p.1 + next.1);
                    out.quad_to(p.0, p.1, mx, my);
                    k += 1;
                }
            }
        }
        out.close();
        start_idx = end_idx + 1;
    }
}

fn read_face_style(data: &[u8], sfnt_off: usize) -> Option<(String, bool, bool)> {
    if sfnt_off.checked_add(12).map_or(true, |e| e > data.len()) {
        return None;
    }
    let ntables = read_u16(data, sfnt_off + 4) as usize;
    let mut name_off = None;
    let mut head_off = None;
    for i in 0..ntables.min(128) {
        let p = sfnt_off.checked_add(12 + i * 16)?;
        if p.checked_add(16).map_or(true, |e| e > data.len()) {
            break;
        }
        let tag = &data[p..p + 4];
        let off = read_u32(data, p + 8) as usize;
        if tag == b"name" {
            name_off = Some(off);
        } else if tag == b"head" {
            head_off = Some(off);
        }
    }
    let mac_style = head_off
        .filter(|&o| o.checked_add(46).map_or(false, |e| e <= data.len()))
        .map(|o| read_u16(data, o + 44))
        .unwrap_or(0);
    let is_bold = (mac_style & 1) != 0;
    let is_italic = (mac_style & 2) != 0;

    let mut ps_name = String::new();
    if let Some(noff) = name_off {
        if noff.checked_add(6).map_or(false, |e| e <= data.len()) {
            let count = read_u16(data, noff + 2) as usize;
            let str_off = noff.saturating_add(read_u16(data, noff + 4) as usize);
            for i in 0..count.min(256) {
                let Some(rec) = noff.checked_add(6 + i * 12) else {
                    break;
                };
                if rec.checked_add(12).map_or(true, |e| e > data.len()) {
                    break;
                }
                let pid = read_u16(data, rec);
                let nid = read_u16(data, rec + 6);
                let slen = read_u16(data, rec + 8) as usize;
                let Some(soff) = str_off.checked_add(read_u16(data, rec + 10) as usize) else {
                    continue;
                };
                if nid == 6 && soff.checked_add(slen).map_or(false, |e| e <= data.len()) {
                    if pid == 1 {
                        ps_name = String::from_utf8_lossy(&data[soff..soff + slen]).into_owned();
                        break;
                    } else if pid == 3 && slen >= 2 {
                        let chars: Vec<u16> = (0..slen / 2)
                            .map(|k| read_u16(data, soff + k * 2))
                            .collect();
                        ps_name = String::from_utf16_lossy(&chars);
                        break;
                    }
                }
            }
        }
    }
    Some((ps_name, is_bold, is_italic))
}

fn parse_cmap(
    cmap: &[u8],
    unicode: &mut HashMap<u32, u16>,
    unicode_ranges: &mut Vec<(u32, u32, u32)>,
    mac: &mut HashMap<u8, u16>,
    sym: &mut HashMap<u8, u16>,
) -> bool {
    if cmap.len() < 4 {
        return false;
    }
    let nsub = read_u16(cmap, 2) as usize;
    let mut best_uni: Option<(u8, usize)> = None;
    let mut mac_sub: Option<usize> = None;
    let mut sym_sub: Option<usize> = None;

    for i in 0..nsub.min(64) {
        let rec = 4 + i * 8;
        if rec + 8 > cmap.len() {
            break;
        }
        let pid = read_u16(cmap, rec);
        let eid = read_u16(cmap, rec + 2);
        let off = read_u32(cmap, rec + 4) as usize;
        if off.checked_add(4).map_or(true, |e| e > cmap.len()) {
            continue;
        }
        let prio = match (pid, eid) {
            (3, 10) => 5,
            (0, 4) => 4,
            (3, 1) => 3,
            (0, 3) => 2,
            (0, 0) | (0, 1) | (0, 2) => 1,
            (1, 0) => {
                mac_sub = Some(off);
                0
            }
            (3, 0) => {
                sym_sub = Some(off);
                0
            }
            _ => 0,
        };
        if prio > 0 && best_uni.map(|(p, _)| prio > p).unwrap_or(true) {
            best_uni = Some((prio, off));
        }
    }

    if let Some((_, off)) = best_uni {
        parse_cmap_subtable(&cmap[off..], unicode, Some(unicode_ranges));
        if !unicode_ranges.is_empty() {
            normalize_disjoint_unicode_ranges(unicode_ranges);
        }
    }
    if let Some(off) = mac_sub {
        let mut tmp = HashMap::new();
        parse_cmap_subtable(&cmap[off..], &mut tmp, None);
        for (cp, gid) in tmp {
            if cp <= 255 && gid != 0 {
                mac.insert(cp as u8, gid);
            }
        }
    }
    if let Some(off) = sym_sub {
        let mut tmp = HashMap::new();
        parse_cmap_subtable(&cmap[off..], &mut tmp, None);
        for (cp, gid) in tmp {
            if gid != 0 {
                // Microsoft Symbol cmap (3,0) maps codes at 0xF000..0xF0FF or 0x00..0xFF (`A2-ALTO-11`)
                if (0xF000..=0xF0FF).contains(&cp) {
                    sym.entry((cp & 0xFF) as u8).or_insert(gid);
                    mac.entry((cp & 0xFF) as u8).or_insert(gid);
                } else if cp <= 255 {
                    sym.entry(cp as u8).or_insert(gid);
                    mac.entry(cp as u8).or_insert(gid);
                }
                if best_uni.is_none() {
                    unicode.entry(cp).or_insert(gid);
                }
            }
        }
    }
    best_uni.is_some()
}

/// Normalize `(sc, ec, sg)` ranges into strictly disjoint ascending intervals so `partition_point`
/// (`idx - 1`) is 100% exact even when a malformed/subsetted TTF `cmap` contains overlapping segments
/// (earlier segments in subtable order take precedence, matching standard TTF linear segment scan).
fn normalize_disjoint_unicode_ranges(ranges: &mut Vec<(u32, u32, u32)>) {
    if ranges.len() <= 1 {
        return;
    }
    // Fast O(N) check: 99.99% of valid TTF fonts already emit strictly ascending disjoint segments!
    let mut already_sorted_disjoint = true;
    for i in 1..ranges.len() {
        if ranges[i - 1].1 >= ranges[i].0 {
            already_sorted_disjoint = false;
            break;
        }
    }
    if already_sorted_disjoint {
        return;
    }
    // Check if merely unsorted without overlaps:
    let mut tagged: Vec<(u32, u32, u32, usize)> = ranges
        .iter()
        .copied()
        .enumerate()
        .map(|(ord, (sc, ec, sg))| (sc, ec, sg, ord))
        .collect();
    tagged.sort_unstable_by_key(|&(sc, _, _, ord)| (sc, ord));
    let mut has_overlap = false;
    for i in 1..tagged.len() {
        if tagged[i - 1].1 >= tagged[i].0 {
            has_overlap = true;
            break;
        }
    }
    if !has_overlap {
        ranges.clear();
        ranges.extend(tagged.into_iter().map(|(sc, ec, sg, _)| (sc, ec, sg)));
        return;
    }
    // General overlap splitter via boundary event sweep (`O(K log K)`):
    // Event: `(pos_u64, is_start, ord, sc, sg)`
    let mut events: Vec<(u64, bool, usize, u32, u32)> = Vec::with_capacity(tagged.len() * 2);
    for &(sc, ec, sg, ord) in &tagged {
        events.push((sc as u64, true, ord, sc, sg));
        events.push((ec as u64 + 1, false, ord, sc, sg));
    }
    events.sort_unstable_by_key(|&(pos, is_start, ord, _, _)| (pos, !is_start, ord));

    let mut active: std::collections::BTreeMap<usize, (u32, u32)> =
        std::collections::BTreeMap::new();
    let mut out: Vec<(u32, u32, u32)> = Vec::with_capacity(tagged.len());
    let mut ei = 0usize;
    while ei < events.len() {
        let pos = events[ei].0;
        while ei < events.len() && events[ei].0 == pos {
            let (_, is_start, ord, sc, sg) = events[ei];
            if is_start {
                active.insert(ord, (sc, sg));
            } else {
                active.remove(&ord);
            }
            ei += 1;
        }
        if ei < events.len() {
            let next_pos = events[ei].0;
            if next_pos > pos {
                if let Some((&_, &(asc, asg))) = active.iter().next() {
                    let seg_lo = pos as u32;
                    let seg_hi = (next_pos - 1) as u32;
                    let seg_sg = asg.wrapping_add(seg_lo - asc);
                    if let Some(last) = out.last_mut() {
                        if last.1 + 1 == seg_lo && last.2.wrapping_add(seg_lo - last.0) == seg_sg {
                            last.1 = seg_hi;
                            continue;
                        }
                    }
                    out.push((seg_lo, seg_hi, seg_sg));
                }
            }
        }
    }
    *ranges = out;
}

fn parse_cmap_subtable(
    sub: &[u8],
    out: &mut HashMap<u32, u16>,
    mut ranges_out: Option<&mut Vec<(u32, u32, u32)>>,
) {
    const MAX_CMAP_DIRECT_INSERTIONS: usize = 1_048_576;
    if sub.len() < 4 {
        return;
    }
    let fmt = read_u16(sub, 0);
    match fmt {
        0 => {
            if sub.len() >= 262 {
                for c in 0..256usize {
                    out.insert(c as u32, sub[6 + c] as u16);
                }
            }
        }
        4 => {
            if sub.len() < 14 {
                return;
            }
            let seg_count = (read_u16(sub, 6) / 2) as usize;
            let end_off = 14usize;
            let Some(start_off) = end_off.checked_add(seg_count.saturating_mul(2) + 2) else {
                return;
            };
            let Some(delta_off) = start_off.checked_add(seg_count.saturating_mul(2)) else {
                return;
            };
            let Some(range_off) = delta_off.checked_add(seg_count.saturating_mul(2)) else {
                return;
            };
            if range_off
                .checked_add(seg_count.saturating_mul(2))
                .map_or(true, |e| e > sub.len())
            {
                return;
            }
            let mut inserted = 0usize;
            for s in 0..seg_count {
                let end_c = read_u16(sub, end_off + s * 2) as u32;
                let start_c = read_u16(sub, start_off + s * 2) as u32;
                if start_c == 0xffff && end_c == 0xffff {
                    break;
                }
                if start_c > end_c {
                    continue;
                }
                let delta = read_i16(sub, delta_off + s * 2) as i32;
                let ro_pos = range_off + s * 2;
                let ro = read_u16(sub, ro_pos) as usize;
                if ro == 0 {
                    if let Some(ref mut ranges) = ranges_out {
                        let sg0 = ((start_c as i32 + delta) & 0xffff) as u32;
                        let span = end_c - start_c;
                        // Single O(1) range push when GIDs don't wrap u16 and none is 0!
                        if sg0 > 0 && sg0 + span <= 0xffff {
                            ranges.push((start_c, end_c, sg0));
                            continue;
                        }
                    }
                }
                for cp in start_c..=end_c {
                    if inserted >= MAX_CMAP_DIRECT_INSERTIONS {
                        return;
                    }
                    let gid = if ro == 0 {
                        ((cp as i32 + delta) & 0xffff) as u16
                    } else {
                        let gpos = ro_pos
                            .saturating_add(ro)
                            .saturating_add(((cp - start_c) as usize).saturating_mul(2));
                        if gpos.checked_add(2).map_or(false, |e| e <= sub.len()) {
                            let raw = read_u16(sub, gpos);
                            if raw != 0 {
                                ((raw as i32 + delta) & 0xffff) as u16
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    };
                    if gid != 0 {
                        if let Some(ref mut ranges) = ranges_out {
                            if let Some(last) = ranges.last_mut() {
                                if last.1 + 1 == cp && (last.2 + (cp - last.0)) as u16 == gid {
                                    last.1 = cp;
                                    inserted += 1;
                                    continue;
                                }
                            }
                            ranges.push((cp, cp, gid as u32));
                        } else {
                            out.insert(cp, gid);
                        }
                        inserted += 1;
                    }
                }
            }
        }
        6 => {
            if sub.len() < 10 {
                return;
            }
            let first = read_u16(sub, 6) as u32;
            let count = read_u16(sub, 8) as usize;
            for i in 0..count {
                let p = 10 + i * 2;
                if p + 2 > sub.len() {
                    break;
                }
                out.insert(first + i as u32, read_u16(sub, p));
            }
        }
        12 => {
            if sub.len() < 16 {
                return;
            }
            let ngroups = (read_u32(sub, 12) as usize).min(262_144);
            if let Some(ref mut ranges) = ranges_out {
                ranges.reserve(ngroups.min(65_536));
                for g in 0..ngroups {
                    let Some(p) = 16usize.checked_add(g.saturating_mul(12)) else {
                        break;
                    };
                    if p.checked_add(12).map_or(true, |e| e > sub.len()) {
                        break;
                    }
                    let sc = read_u32(sub, p);
                    let ec = read_u32(sub, p + 4).min(0x10FFFF);
                    let sg = read_u32(sub, p + 8);
                    if sc <= ec {
                        ranges.push((sc, ec, sg));
                    }
                }
            } else {
                let mut inserted = 0usize;
                for g in 0..ngroups {
                    let Some(p) = 16usize.checked_add(g.saturating_mul(12)) else {
                        break;
                    };
                    if p.checked_add(12).map_or(true, |e| e > sub.len()) {
                        break;
                    }
                    let sc = read_u32(sub, p);
                    let ec = read_u32(sub, p + 4).min(0x10FFFF);
                    let sg = read_u32(sub, p + 8);
                    if sc > ec {
                        continue;
                    }
                    let span = (ec - sc) as usize + 1;
                    if inserted + span <= MAX_CMAP_DIRECT_INSERTIONS {
                        for d in 0..=(ec - sc) {
                            out.insert(sc + d, (sg.wrapping_add(d)) as u16);
                        }
                        inserted += span;
                    }
                }
            }
        }
        _ => {}
    }
}

/// Parse TrueType `post` Format 2.0 table (glyph name -> GID) for cmap-less TrueType subsets.
fn parse_post_names(post: &[u8], out: &mut HashMap<String, u16>) {
    if post.len() < 34 || read_u32(post, 0) != 0x0002_0000 {
        return;
    }
    const MAC_STD_NAMES: &[&str] = &[
        ".notdef", ".null", "nonmarkingreturn", "space", "exclam", "quotedbl", "numbersign",
        "dollar", "percent", "ampersand", "quotesingle", "parenleft", "parenright", "asterisk",
        "plus", "comma", "hyphen", "period", "slash", "zero", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine", "colon", "semicolon", "less", "equal", "greater",
        "question", "at", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
        "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "bracketleft", "backslash",
        "bracketright", "asciicircum", "underscore", "grave", "a", "b", "c", "d", "e", "f", "g",
        "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y",
        "z", "braceleft", "bar", "braceright", "asciitilde", "Adieresis", "Aring", "Ccedilla",
        "Eacute", "Ntilde", "Odieresis", "Udieresis", "aacute", "agrave", "acircumflex",
        "adieresis", "atilde", "aring", "ccedilla", "eacute", "egrave", "ecircumflex", "edieresis",
        "iacute", "igrave", "icircumflex", "idieresis", "ntilde", "oacute", "ograve", "ocircumflex",
        "odieresis", "otilde", "uacute", "ugrave", "ucircumflex", "udieresis", "dagger", "degree",
        "cent", "sterling", "section", "bullet", "paragraph", "germandbls", "registered",
        "copyright", "trademark", "acute", "dieresis", "notequal", "AE", "Oslash", "infinity",
        "plusminus", "lessequal", "greaterequal", "yen", "mu", "partialdiff", "summation",
        "product", "pi", "integral", "ordfeminine", "ordmasculine", "Omega", "ae", "oslash",
        "questiondown", "exclamdown", "logicalnot", "radical", "florin", "approxequal", "Delta",
        "guillemotleft", "guillemotright", "ellipsis", "nonbreakingspace", "Agrave", "Atilde",
        "Otilde", "OE", "oe", "endash", "emdash", "quotedblleft", "quotedblright", "quoteleft",
        "quoteright", "divide", "lozenge", "ydieresis", "Ydieresis", "fraction", "currency",
        "guilsinglleft", "guilsinglright", "fi", "fl", "daggerdbl", "periodcentered",
        "quotesinglbase", "quotedblbase", "perthousand", "Acircumflex", "Ecircumflex", "Aacute",
        "Edieresis", "Egrave", "Iacute", "Icircumflex", "Idieresis", "Igrave", "Oacute",
        "Ocircumflex", "apple", "Ograve", "Uacute", "Ucircumflex", "Ugrave", "dotlessi",
        "circumflex", "tilde", "macron", "breve", "dotaccent", "ring", "cedilla", "hungarumlaut",
        "ogonek", "caron", "Lslash", "lslash", "Scaron", "scaron", "Zcaron", "zcaron",
        "brokenbar", "Eth", "eth", "Yacute", "yacute", "Thorn", "thorn", "minus", "multiply",
        "onesuperior", "twosuperior", "threesuperior", "onehalf", "onequarter", "threequarters",
        "franc", "Gbreve", "gbreve", "Idotaccent", "Scedilla", "scedilla", "Cacute", "cacute",
        "Ccaron", "ccaron", "dcroat",
    ];
    let num_glyphs = read_u16(post, 32) as usize;
    let idx_end = 34 + num_glyphs * 2;
    if idx_end > post.len() {
        return;
    }
    // Parse Pascal strings after glyphNameIndex array
    let mut extra: Vec<String> = Vec::new();
    let mut p = idx_end;
    while p < post.len() {
        let slen = post[p] as usize;
        p += 1;
        if p + slen > post.len() {
            break;
        }
        extra.push(String::from_utf8_lossy(&post[p..p + slen]).into_owned());
        p += slen;
    }
    for gid in 0..num_glyphs {
        let name_idx = read_u16(post, 34 + gid * 2) as usize;
        let name = if name_idx < MAC_STD_NAMES.len() {
            Some(MAC_STD_NAMES[name_idx].to_string())
        } else if name_idx >= 258 {
            extra.get(name_idx - 258).cloned()
        } else {
            None
        };
        if let Some(n) = name {
            out.entry(n).or_insert(gid as u16);
        }
    }
}

#[inline]
fn read_u16(d: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([d[off], d[off + 1]])
}

#[inline]
fn read_i16(d: &[u8], off: usize) -> i16 {
    i16::from_be_bytes([d[off], d[off + 1]])
}

#[inline]
fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
