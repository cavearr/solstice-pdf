// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod cff;
pub mod cmap;
pub mod truetype;
pub mod type1;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use crate::error::Result;
use crate::font::cff::CffFont;
use crate::font::cmap::CMap;
use crate::font::truetype::TrueTypeFont;
use crate::font::type1::Type1Font;
use crate::pdf::doc::Document;
use crate::pdf::object::{dict_get, PdfObj, PdfStream};
use crate::render::path::Path;
use crate::render::state::Matrix;

/// Unified PDF Font representation covering all 6 PDF font types:
/// TrueType, CFF/Type1C, Type1, Type0/CIDFont (H & V + embedded CMap), Type3, and Standard 14.

#[derive(Clone)]
pub enum FontProgram {
    TrueType(Arc<TrueTypeFont>),
    Cff(Arc<CffFont>),
    Type1(Arc<Type1Font>),
    Type3 {
        font_matrix: Matrix,
        char_procs: HashMap<String, PdfStream>,
        resources: PdfObj,
    },
    Empty,
}

/// Pre-parsed glyph outline + metrics + exact analytical area in 1000-unit glyph space.
/// Parsed ONCE per unique glyph per font (eliminates millions of redundant TrueType/CFF parses!).
#[derive(Clone)]
pub struct CachedGlyph {
    pub path: Path,
    /// Bounding box `[x0, y0, x1, y1]` in 1000-unit glyph space.
    pub bbox: [f64; 4],
    /// Exact polygon ink area in `1000×1000` glyph units (for exact O(1) subpixel ink density!).
    pub area_1000: f64,
    pub advance: (f64, f64),
    pub origin_offset: (f64, f64),
}

pub struct PdfFont {
    pub program: FontProgram,
    pub is_type0: bool,
    pub cmap: Option<CMap>,
    /// Optional `/ToUnicode` CMap (used for non-embedded Type0/CID system-font fallback).
    pub to_unicode: Option<CMap>,
    /// True when Type0 fell back to a non-embedded system font (CID/code maps via ToUnicode -> Unicode cmap).
    pub is_system_fallback: bool,
    /// CID -> GID table (None = Identity).
    pub cid_to_gid: Option<Vec<u16>>,
    /// Encoding map for simple fonts: byte code -> glyph name.
    pub code_to_name: [Option<String>; 256],
    /// PDF /Widths (simple font): `first_char`, `widths` in 1/1000 em.
    pub first_char: usize,
    pub widths: Vec<f64>,
    /// CIDFont horizontal widths (`/DW` and `/W`).
    pub default_w: f64,
    pub cid_widths: HashMap<u32, f64>,
    /// CIDFont vertical metrics (`/DW2 = [vy, w1y]`, default `[880, -1000]` and `/W2`).
    pub dw2: (f64, f64),
    pub cid_w2: HashMap<u32, (f64, f64, f64)>, // (w1y, vx, vy)
    /// Lock-free O(1) glyph cache for 1-byte non-Type3 fonts.
    simple_cache: Box<[OnceLock<CachedGlyph>; 256]>,
    /// Cached glyphs for Type0/CID fonts keyed by CID.
    cid_cache: RwLock<HashMap<u32, Arc<CachedGlyph>>>,
}

#[derive(Clone)]
pub struct GlyphRender {
    pub path: Option<Path>,
    pub type3_stream: Option<(PdfStream, Matrix, PdfObj)>,
    /// Displacement `(dx, dy)` in 1/1000 em after rendering this glyph.
    pub advance: (f64, f64),
    /// Origin offset `(ox, oy)` in 1/1000 em (used for vertical writing mode!).
    pub origin_offset: (f64, f64),
}

impl PdfFont {
    pub fn from_obj(doc: &Document, font_obj: &PdfObj) -> Result<Self> {
        let fd = doc.resolve(font_obj)?;
        let subtype = fd.dict_get(b"Subtype").and_then(|o| o.as_name()).unwrap_or(b"Type1");

        if subtype == b"Type0" {
            return Self::parse_type0(doc, &fd);
        }
        if subtype == b"Type3" {
            return Self::parse_type3(doc, &fd);
        }

        // Simple font: Type1, MMType1, TrueType
        let base_font = fd
            .dict_get(b"BaseFont")
            .and_then(|o| o.as_name())
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();

        let mut code_to_name = default_winansi_encoding();
        if let Some(enc_raw) = fd.dict_get(b"Encoding") {
            apply_pdf_encoding(doc, enc_raw, &mut code_to_name);
        }

        let first_char = fd
            .dict_get(b"FirstChar")
            .and_then(|o| o.as_i64())
            .unwrap_or(0)
            .clamp(0, 255) as usize;
        let widths = fd
            .dict_get(b"Widths")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|a| a.iter().map(|o| o.as_f64().unwrap_or(0.0)).collect())
            .unwrap_or_default();

        // Try loading embedded font program from /FontDescriptor
        let mut program = FontProgram::Empty;
        if let Some(desc_raw) = fd.dict_get(b"FontDescriptor") {
            if let Ok(desc) = doc.resolve(desc_raw) {
                program = load_descriptor_program(doc, &desc);
            }
        }

        // If Type1 embedded font has internal /Encoding and PDF didn't override it, merge
        if let FontProgram::Type1(ref t1) = program {
            if fd.dict_get(b"Encoding").is_none() {
                for i in 0..256 {
                    if let Some(ref n) = t1.encoding[i] {
                        code_to_name[i] = Some(n.clone());
                    }
                }
            }
        }

        // Fallback to Standard 14 system font if not embedded
        if matches!(program, FontProgram::Empty) {
            if let Some(tt) = load_standard14_font(&base_font) {
                program = FontProgram::TrueType(tt);
            }
        }

        Ok(Self {
            program,
            is_type0: false,
            cmap: None,
            to_unicode: None,
            is_system_fallback: false,
            cid_to_gid: None,
            code_to_name,
            first_char,
            widths,
            default_w: 1000.0,
            cid_widths: HashMap::new(),
            dw2: (880.0, -1000.0),
            cid_w2: HashMap::new(),
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
        })
    }

    fn parse_type0(doc: &Document, fd: &PdfObj) -> Result<Self> {
        let cmap = match fd.dict_get(b"Encoding") {
            Some(enc_raw) => {
                let enc = doc.resolve(enc_raw)?;
                match enc {
                    PdfObj::Name(ref n) if n == b"Identity-V" => CMap::identity_v(),
                    PdfObj::Name(_) => CMap::identity_h(),
                    PdfObj::Stream(ref st) => {
                        let raw = doc.decode_stream(st, 8 * 1024 * 1024).unwrap_or_default();
                        let mut cm = CMap::parse(&raw);
                        if let Some(wm) = dict_get(&st.dict, b"WMode").and_then(|o| o.as_i64()) {
                            cm.wmode = wm.clamp(0, 1) as u8;
                        }
                        cm
                    }
                    _ => CMap::identity_h(),
                }
            }
            None => CMap::identity_h(),
        };

        let mut program = FontProgram::Empty;
        let mut cid_to_gid = None;
        let mut default_w = 1000.0;
        let mut cid_widths = HashMap::new();
        let mut dw2 = (880.0, -1000.0);
        let mut cid_w2 = HashMap::new();

        if let Some(desc_arr_raw) = fd.dict_get(b"DescendantFonts") {
            if let Ok(desc_arr) = doc.resolve(desc_arr_raw) {
                if let Some(cid_raw) = desc_arr.as_array().and_then(|a| a.first()) {
                    if let Ok(cid_font) = doc.resolve(cid_raw) {
                        if let Some(dw) = cid_font.dict_get(b"DW").and_then(|o| o.as_f64()) {
                            default_w = dw;
                        }
                        if let Some(w_raw) = cid_font.dict_get(b"W") {
                            if let Ok(w_obj) = doc.resolve(w_raw) {
                                parse_cid_widths(&w_obj, &mut cid_widths);
                            }
                        }
                        if let Some(dw2_raw) = cid_font.dict_get(b"DW2") {
                            if let Ok(dw2_obj) = doc.resolve(dw2_raw) {
                                if let Some(arr) = dw2_obj.as_array() {
                                    if arr.len() >= 2 {
                                        dw2 = (
                                            arr[0].as_f64().unwrap_or(880.0),
                                            arr[1].as_f64().unwrap_or(-1000.0),
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(w2_raw) = cid_font.dict_get(b"W2") {
                            if let Ok(w2_obj) = doc.resolve(w2_raw) {
                                parse_cid_w2(&w2_obj, &mut cid_w2);
                            }
                        }
                        if let Some(c2g_raw) = cid_font.dict_get(b"CIDToGIDMap") {
                            if let Ok(c2g_obj) = doc.resolve(c2g_raw) {
                                if let Some(st) = c2g_obj.as_stream() {
                                    if let Ok(raw) = doc.decode_stream(st, 2 * 1024 * 1024) {
                                        let mut map = Vec::with_capacity(raw.len() / 2);
                                        for chunk in raw.chunks_exact(2) {
                                            map.push(u16::from_be_bytes([chunk[0], chunk[1]]));
                                        }
                                        cid_to_gid = Some(map);
                                    }
                                }
                            }
                        }
                        if let Some(fdesc_raw) = cid_font.dict_get(b"FontDescriptor") {
                            if let Ok(fdesc) = doc.resolve(fdesc_raw) {
                                program = load_descriptor_program(doc, &fdesc);
                            }
                        }
                    }
                }
            }
        }

        let mut to_unicode: Option<CMap> = None;
        if let Some(tu_raw) = fd.dict_get(b"ToUnicode") {
            if let Ok(tu_obj) = doc.resolve(tu_raw) {
                if let Some(st) = tu_obj.as_stream() {
                    if let Ok(data) = doc.decode_stream(st, 2 * 1024 * 1024) {
                        to_unicode = Some(CMap::parse(&data));
                    }
                }
            }
        }

        let base_font_name = fd
            .dict_get(b"BaseFont")
            .and_then(|o| o.as_name())
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();

        let mut is_system_fallback = false;
        if matches!(program, FontProgram::Empty) {
            if let Some(tt) = load_standard14_font(&base_font_name) {
                program = FontProgram::TrueType(tt);
                is_system_fallback = true;
            }
        }

        Ok(Self {
            program,
            is_type0: true,
            cmap: Some(cmap),
            to_unicode,
            is_system_fallback,
            cid_to_gid,
            code_to_name: std::array::from_fn(|_| None),
            first_char: 0,
            widths: Vec::new(),
            default_w,
            cid_widths,
            dw2,
            cid_w2,
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
        })
    }

    fn parse_type3(doc: &Document, fd: &PdfObj) -> Result<Self> {
        let mut code_to_name = default_winansi_encoding();
        if let Some(enc_raw) = fd.dict_get(b"Encoding") {
            apply_pdf_encoding(doc, enc_raw, &mut code_to_name);
        }
        let font_matrix = fd
            .dict_get(b"FontMatrix")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .filter(|a| a.len() >= 6)
            .map(|a| {
                Matrix([
                    a[0].as_f64().unwrap_or(0.001),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                    a[3].as_f64().unwrap_or(0.001),
                    a[4].as_f64().unwrap_or(0.0),
                    a[5].as_f64().unwrap_or(0.0),
                ])
            })
            .unwrap_or(Matrix([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]));

        let mut char_procs = HashMap::new();
        if let Some(cp_raw) = fd.dict_get(b"CharProcs") {
            if let Ok(cp_dict) = doc.resolve(cp_raw) {
                if let Some(entries) = cp_dict.as_dict() {
                    for (k, v) in entries {
                        if let Ok(res) = doc.resolve(v) {
                            if let Some(st) = res.as_stream() {
                                char_procs
                                    .insert(String::from_utf8_lossy(k).into_owned(), st.clone());
                            }
                        }
                    }
                }
            }
        }
        let resources = fd
            .dict_get(b"Resources")
            .and_then(|o| doc.resolve(o).ok())
            .unwrap_or_else(|| PdfObj::Dict(Vec::new()));

        let first_char = fd
            .dict_get(b"FirstChar")
            .and_then(|o| o.as_i64())
            .unwrap_or(0)
            .clamp(0, 255) as usize;
        let widths = fd
            .dict_get(b"Widths")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|a| a.iter().map(|o| o.as_f64().unwrap_or(0.0)).collect())
            .unwrap_or_default();

        Ok(Self {
            program: FontProgram::Type3 {
                font_matrix,
                char_procs,
                resources,
            },
            is_type0: false,
            cmap: None,
            to_unicode: None,
            is_system_fallback: false,
            cid_to_gid: None,
            code_to_name,
            first_char,
            widths,
            default_w: 1000.0,
            cid_widths: HashMap::new(),
            dw2: (880.0, -1000.0),
            cid_w2: HashMap::new(),
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
        })
    }

    #[inline]
    pub fn is_type3(&self) -> bool {
        matches!(self.program, FontProgram::Type3 { .. })
    }

    /// Lock-free O(1) cached glyph lookup for simple 1-byte non-Type3 fonts!
    #[inline]
    pub fn get_simple_cached(&self, code: u8) -> &CachedGlyph {
        self.simple_cache[code as usize].get_or_init(|| {
            let gname = self.code_to_name[code as usize].as_deref();
            let pdf_w = if (code as usize) >= self.first_char
                && (code as usize) - self.first_char < self.widths.len()
            {
                Some(self.widths[(code as usize) - self.first_char])
            } else {
                None
            };
            let (path, adv) = match &self.program {
                FontProgram::TrueType(tt) => {
                    let cp = gname.and_then(glyph_name_to_unicode).unwrap_or(code as u32);
                    let gid = tt
                        .gid_for_unicode(cp)
                        .or_else(|| tt.gid_for_mac(code))
                        .or_else(|| {
                            if (code as usize) < tt.num_glyphs {
                                Some(code as u16)
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    let path = tt.glyph_outline_1000(gid);
                    let adv = pdf_w.or_else(|| tt.advance_width_1000(gid)).unwrap_or(500.0);
                    (path, adv)
                }
                FontProgram::Cff(cff) => {
                    let gid = gname
                        .and_then(|n| cff.name_to_gid.get(n).copied())
                        .unwrap_or(0);
                    let (path, w) = cff.glyph_outline_1000(gid);
                    (path, pdf_w.unwrap_or(w))
                }
                FontProgram::Type1(t1) => {
                    let name = gname.unwrap_or(".notdef");
                    let (path, w) = t1.glyph_outline_1000(name);
                    (path, pdf_w.unwrap_or(w))
                }
                _ => (Path::new(), pdf_w.unwrap_or(500.0)),
            };
            build_cached_glyph(path, (adv, 0.0), (0.0, 0.0))
        })
    }

    /// Cached glyph lookup for Type0/CID fonts keyed by CID!
    pub fn get_cid_cached(&self, cid: u32) -> Arc<CachedGlyph> {
        if let Ok(guard) = self.cid_cache.read() {
            if let Some(g) = guard.get(&cid) {
                return Arc::clone(g);
            }
        }
        let gid = self.resolve_cid_to_gid(cid);
        let (path, prog_w) = self.outline_by_gid(gid);
        let w0 = self
            .cid_widths
            .get(&cid)
            .copied()
            .or(prog_w)
            .unwrap_or(self.default_w);
        let (advance, origin_offset) = if self.is_vertical() {
            let (w1y, vx, vy) = self
                .cid_w2
                .get(&cid)
                .copied()
                .unwrap_or((self.dw2.1, w0 * 0.5, self.dw2.0));
            ((0.0, w1y), (-vx, -vy))
        } else {
            ((w0, 0.0), (0.0, 0.0))
        };
        let entry = Arc::new(build_cached_glyph(path, advance, origin_offset));
        if let Ok(mut guard) = self.cid_cache.write() {
            guard.insert(cid, Arc::clone(&entry));
        }
        entry
    }

    pub fn is_vertical(&self) -> bool {
        self.cmap.as_ref().map(|c| c.wmode == 1).unwrap_or(false)
    }

    /// Decode a PDF text string into a sequence of renderable glyphs (path or Type3 stream + metrics).
    pub fn decode_glyphs(&self, bytes: &[u8]) -> Vec<GlyphRender> {
        let mut out = Vec::new();
        if self.is_type0 {
            let pairs = match &self.cmap {
                Some(cm) => cm.decode_cids(bytes),
                None => bytes.iter().map(|&b| (b as u32, b as u32)).collect(),
            };
            let vertical = self.is_vertical();
            for (_code, cid) in pairs {
                let gid = self.resolve_cid_to_gid(cid);
                let (path, prog_w) = self.outline_by_gid(gid);
                let w0 = self
                    .cid_widths
                    .get(&cid)
                    .copied()
                    .or(prog_w)
                    .unwrap_or(self.default_w);
                if vertical {
                    let (w1y, vx, vy) = self
                        .cid_w2
                        .get(&cid)
                        .copied()
                        .unwrap_or((self.dw2.1, w0 * 0.5, self.dw2.0));
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (0.0, w1y),
                        origin_offset: (-vx, -vy),
                    });
                } else {
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (w0, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
            }
            return out;
        }

        // Simple 1-byte font
        for &code in bytes {
            let gname = self.code_to_name[code as usize].as_deref();
            let pdf_w = if (code as usize) >= self.first_char
                && (code as usize) - self.first_char < self.widths.len()
            {
                Some(self.widths[(code as usize) - self.first_char])
            } else {
                None
            };

            match &self.program {
                FontProgram::Type3 {
                    font_matrix,
                    char_procs,
                    resources,
                } => {
                    let st = gname.and_then(|n| char_procs.get(n)).cloned();
                    // Type 3 widths are in glyph space (scaled by font_matrix.0[0] * 1000)
                    let adv = pdf_w.unwrap_or(1000.0) * font_matrix.0[0] * 1000.0;
                    out.push(GlyphRender {
                        path: None,
                        type3_stream: st.map(|s| (s, *font_matrix, resources.clone())),
                        advance: (adv, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
                FontProgram::TrueType(tt) => {
                    let cp = gname.and_then(glyph_name_to_unicode).unwrap_or(code as u32);
                    let gid = tt
                        .gid_for_unicode(cp)
                        .or_else(|| tt.gid_for_mac(code))
                        .or_else(|| {
                            if (code as usize) < tt.num_glyphs {
                                Some(code as u16)
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    let path = tt.glyph_outline_1000(gid);
                    let adv = pdf_w
                        .or_else(|| tt.advance_width_1000(gid))
                        .unwrap_or(500.0);
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (adv, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
                FontProgram::Cff(cff) => {
                    let gid = gname
                        .and_then(|n| cff.name_to_gid.get(n).copied())
                        .unwrap_or(0);
                    let (path, w) = cff.glyph_outline_1000(gid);
                    let adv = pdf_w.unwrap_or(w);
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (adv, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
                FontProgram::Type1(t1) => {
                    let name = gname.unwrap_or(".notdef");
                    let (path, w) = t1.glyph_outline_1000(name);
                    let adv = pdf_w.unwrap_or(w);
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (adv, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
                FontProgram::Empty => {
                    out.push(GlyphRender {
                        path: None,
                        type3_stream: None,
                        advance: (pdf_w.unwrap_or(500.0), 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
            }
        }
        out
    }

    fn resolve_cid_to_gid(&self, cid: u32) -> u16 {
        if self.is_system_fallback {
            if let FontProgram::TrueType(tt) = &self.program {
                let uni = self
                    .to_unicode
                    .as_ref()
                    .and_then(|tu| tu.map_code(cid))
                    .unwrap_or(cid);
                if let Some(g) = tt.gid_for_unicode(uni) {
                    return g;
                }
            }
        }
        if let Some(map) = &self.cid_to_gid {
            return map.get(cid as usize).copied().unwrap_or(0);
        }
        if let FontProgram::Cff(cff) = &self.program {
            if cff.is_cid {
                return cff.gid_for_cid(cid) as u16;
            }
        }
        cid as u16
    }

    fn outline_by_gid(&self, gid: u16) -> (Path, Option<f64>) {
        match &self.program {
            FontProgram::TrueType(tt) => (tt.glyph_outline_1000(gid), tt.advance_width_1000(gid)),
            FontProgram::Cff(cff) => {
                let (p, w) = cff.glyph_outline_1000(gid as usize);
                (p, Some(w))
            }
            _ => (Path::new(), None),
        }
    }
}

fn load_descriptor_program(doc: &Document, desc: &PdfObj) -> FontProgram {
    // 1. FontFile2 (TrueType)
    if let Some(ff2_raw) = desc.dict_get(b"FontFile2") {
        if let Ok(ff2) = doc.resolve(ff2_raw) {
            if let Some(st) = ff2.as_stream() {
                if let Ok(data) = doc.decode_stream(st, 32 * 1024 * 1024) {
                    if let Ok(tt) = TrueTypeFont::parse(&data) {
                        return FontProgram::TrueType(Arc::new(tt));
                    }
                }
            }
        }
    }
    // 2. FontFile3 (CFF / Type1C / OpenType)
    if let Some(ff3_raw) = desc.dict_get(b"FontFile3") {
        if let Ok(ff3) = doc.resolve(ff3_raw) {
            if let Some(st) = ff3.as_stream() {
                if let Ok(data) = doc.decode_stream(st, 32 * 1024 * 1024) {
                    if let Ok(cff) = CffFont::parse(&data) {
                        return FontProgram::Cff(Arc::new(cff));
                    }
                    if let Ok(tt) = TrueTypeFont::parse(&data) {
                        if let Some((off, len)) = tt.cff_range {
                            if let Ok(cff) = CffFont::parse(&data[off..off + len]) {
                                return FontProgram::Cff(Arc::new(cff));
                            }
                        }
                        return FontProgram::TrueType(Arc::new(tt));
                    }
                }
            }
        }
    }
    // 3. FontFile (Type 1)
    if let Some(ff1_raw) = desc.dict_get(b"FontFile") {
        if let Ok(ff1) = doc.resolve(ff1_raw) {
            if let Some(st) = ff1.as_stream() {
                let len1 = dict_get(&st.dict, b"Length1")
                    .and_then(|o| o.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                let len2 = dict_get(&st.dict, b"Length2")
                    .and_then(|o| o.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                if let Ok(data) = doc.decode_stream(st, 32 * 1024 * 1024) {
                    if let Ok(t1) = Type1Font::parse(&data, len1, len2) {
                        return FontProgram::Type1(Arc::new(t1));
                    }
                }
            }
        }
    }
    FontProgram::Empty
}

fn load_standard14_font(base_font: &str) -> Option<Arc<TrueTypeFont>> {
    static CACHE: OnceLock<std::sync::Mutex<HashMap<String, Option<Arc<TrueTypeFont>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let key = base_font.to_ascii_lowercase();
    if let Ok(guard) = cache.lock() {
        if let Some(v) = guard.get(&key) {
            return v.clone();
        }
    }

    let bold = key.contains("bold");
    let italic = key.contains("oblique") || key.contains("italic");
    let paths: &[&str] = if key.contains("courier") {
        if bold {
            &[
                "/System/Library/Fonts/Courier.ttc",
                "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
                "/System/Library/Fonts/Supplemental/Courier New.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
                "C:\\Windows\\Fonts\\courbd.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Courier.ttc",
                "/System/Library/Fonts/Supplemental/Courier New.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
                "C:\\Windows\\Fonts\\cour.ttf",
            ]
        }
    } else if key.contains("times") {
        if bold {
            &[
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/liberation-serif/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSerif-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
                "C:\\Windows\\Fonts\\timesbd.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/liberation-serif/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
                "C:\\Windows\\Fonts\\times.ttf",
            ]
        }
    } else if bold {
        // Helvetica-Bold / Arial-Bold / sans-serif bold
        &[
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ]
    } else {
        // Helvetica / Arial / sans-serif default
        &[
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
    };

    let mut loaded = None;
    for p in paths {
        if let Ok(bytes) = std::fs::read(p) {
            if let Ok(tt) = TrueTypeFont::parse_ttc_matching(&bytes, bold, italic) {
                loaded = Some(Arc::new(tt));
                break;
            }
        }
    }

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, loaded.clone());
    }
    loaded
}

fn apply_pdf_encoding(doc: &Document, enc_raw: &PdfObj, map: &mut [Option<String>; 256]) {
    let Ok(enc) = doc.resolve(enc_raw) else {
        return;
    };
    if let Some(name) = enc.as_name() {
        if name == b"MacRomanEncoding" {
            *map = default_winansi_encoding();
        }
        return;
    }
    if let Some(diffs) = enc
        .dict_get(b"Differences")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_array().map(|a| a.to_vec()))
    {
        let mut code = 0usize;
        for item in diffs {
            if let Some(n) = item.as_i64() {
                code = n.clamp(0, 255) as usize;
            } else if let Some(gn) = item.as_name() {
                if code < 256 {
                    map[code] = Some(String::from_utf8_lossy(gn).into_owned());
                    code += 1;
                }
            }
        }
    }
}

fn parse_cid_widths(obj: &PdfObj, out: &mut HashMap<u32, f64>) {
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    while i + 1 < arr.len() {
        let Some(c_first) = arr[i].as_i64() else {
            i += 1;
            continue;
        };
        if let Some(sub) = arr[i + 1].as_array() {
            for (k, w) in sub.iter().enumerate() {
                if let Some(wv) = w.as_f64() {
                    out.insert((c_first as u32).saturating_add(k as u32), wv);
                }
            }
            i += 2;
        } else if i + 2 < arr.len() {
            let c_last = arr[i + 1].as_i64().unwrap_or(c_first);
            let wv = arr[i + 2].as_f64().unwrap_or(1000.0);
            let count = (c_last - c_first).clamp(0, 65536) as u32;
            for k in 0..=count {
                out.insert((c_first as u32).saturating_add(k), wv);
            }
            i += 3;
        } else {
            break;
        }
    }
}

fn parse_cid_w2(obj: &PdfObj, out: &mut HashMap<u32, (f64, f64, f64)>) {
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    while i + 1 < arr.len() {
        let Some(c_first) = arr[i].as_i64() else {
            i += 1;
            continue;
        };
        if let Some(sub) = arr[i + 1].as_array() {
            let mut k = 0;
            while k + 2 < sub.len() {
                let w1y = sub[k].as_f64().unwrap_or(-1000.0);
                let vx = sub[k + 1].as_f64().unwrap_or(500.0);
                let vy = sub[k + 2].as_f64().unwrap_or(880.0);
                out.insert((c_first as u32).saturating_add((k / 3) as u32), (w1y, vx, vy));
                k += 3;
            }
            i += 2;
        } else if i + 4 < arr.len() {
            let c_last = arr[i + 1].as_i64().unwrap_or(c_first);
            let w1y = arr[i + 2].as_f64().unwrap_or(-1000.0);
            let vx = arr[i + 3].as_f64().unwrap_or(500.0);
            let vy = arr[i + 4].as_f64().unwrap_or(880.0);
            let count = (c_last - c_first).clamp(0, 65536) as u32;
            for k in 0..=count {
                out.insert((c_first as u32).saturating_add(k), (w1y, vx, vy));
            }
            i += 5;
        } else {
            break;
        }
    }
}

fn default_winansi_encoding() -> [Option<String>; 256] {
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    let ascii: &[(u8, &str)] = &[
        (32, "space"), (33, "exclam"), (34, "quotedbl"), (35, "numbersign"), (36, "dollar"),
        (37, "percent"), (38, "ampersand"), (39, "quotesingle"), (40, "parenleft"),
        (41, "parenright"), (42, "asterisk"), (43, "plus"), (44, "comma"), (45, "hyphen"),
        (46, "period"), (47, "slash"), (48, "zero"), (49, "one"), (50, "two"), (51, "three"),
        (52, "four"), (53, "five"), (54, "six"), (55, "seven"), (56, "eight"), (57, "nine"),
        (58, "colon"), (59, "semicolon"), (60, "less"), (61, "equal"), (62, "greater"),
        (63, "question"), (64, "at"), (91, "bracketleft"), (92, "backslash"), (93, "bracketright"),
        (94, "asciicircum"), (95, "underscore"), (96, "grave"), (123, "braceleft"), (124, "bar"),
        (125, "braceright"), (126, "asciitilde"),
    ];
    for &(c, n) in ascii {
        enc[c as usize] = Some(n.to_string());
    }
    for c in b'A'..=b'Z' {
        enc[c as usize] = Some((c as char).to_string());
    }
    for c in b'a'..=b'z' {
        enc[c as usize] = Some((c as char).to_string());
    }
    enc
}

fn glyph_name_to_unicode(name: &str) -> Option<u32> {
    if name.len() == 1 {
        return name.chars().next().map(|c| c as u32);
    }
    if let Some(hex) = name.strip_prefix("uni") {
        if hex.len() == 4 {
            return u32::from_str_radix(hex, 16).ok();
        }
    }
    match name {
        "space" => Some(0x20),
        "exclam" => Some(0x21),
        "quotedbl" => Some(0x22),
        "numbersign" => Some(0x23),
        "dollar" => Some(0x24),
        "percent" => Some(0x25),
        "ampersand" => Some(0x26),
        "quotesingle" | "quoteright" => Some(0x27),
        "parenleft" => Some(0x28),
        "parenright" => Some(0x29),
        "asterisk" => Some(0x2a),
        "plus" => Some(0x2b),
        "comma" => Some(0x2c),
        "hyphen" | "minus" => Some(0x2d),
        "period" => Some(0x2e),
        "slash" => Some(0x2f),
        "zero" => Some(0x30),
        "one" => Some(0x31),
        "two" => Some(0x32),
        "three" => Some(0x33),
        "four" => Some(0x34),
        "five" => Some(0x35),
        "six" => Some(0x36),
        "seven" => Some(0x37),
        "eight" => Some(0x38),
        "nine" => Some(0x39),
        "colon" => Some(0x3a),
        "semicolon" => Some(0x3b),
        "less" => Some(0x3c),
        "equal" => Some(0x3d),
        "greater" => Some(0x3e),
        "question" => Some(0x3f),
        "at" => Some(0x40),
        "bracketleft" => Some(0x5b),
        "backslash" => Some(0x5c),
        "bracketright" => Some(0x5d),
        "asciicircum" => Some(0x5e),
        "underscore" => Some(0x5f),
        "grave" | "quoteleft" => Some(0x60),
        "braceleft" => Some(0x7b),
        "bar" => Some(0x7c),
        "braceright" => Some(0x7d),
        "asciitilde" => Some(0x7e),
        _ => None,
    }
}

/// Build a `CachedGlyph` with exact bounding box and exact signed shoelace ink area in 1000-unit space.
fn build_cached_glyph(path: Path, advance: (f64, f64), origin_offset: (f64, f64)) -> CachedGlyph {
    if path.is_empty() {
        return CachedGlyph {
            path,
            bbox: [0.0; 4],
            area_1000: 0.0,
            advance,
            origin_offset,
        };
    }
    let subs = crate::render::path::flatten_path(&path, Matrix::IDENTITY, 2.0);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut signed_area2 = 0.0f64;
    for sp in &subs {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let (x0, y0) = sp.pts[i];
            let (x1, y1) = sp.pts[(i + 1) % n];
            if x0 < min_x { min_x = x0; }
            if x0 > max_x { max_x = x0; }
            if y0 < min_y { min_y = y0; }
            if y0 > max_y { max_y = y0; }
            signed_area2 += x0 * y1 - x1 * y0;
        }
    }
    let bbox = if min_x.is_finite() {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0; 4]
    };
    CachedGlyph {
        path,
        bbox,
        area_1000: 0.5 * signed_area2.abs(),
        advance,
        origin_offset,
    }
}
