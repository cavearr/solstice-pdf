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

/// Zero-copy font byte backing: heap-owned slice for embedded PDF streams,
/// or POSIX `mmap` (`FileBacking`) for large system CJK/Standard-14 `.ttc`/`.ttf` collections.
#[derive(Clone)]
pub enum FontBytes {
    Owned(Arc<[u8]>),
    Mapped(Arc<crate::mmap::FileBacking>),
}

impl FontBytes {
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            FontBytes::Owned(b) => b,
            FontBytes::Mapped(m) => m.as_slice(),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

#[derive(Clone)]
pub enum FontProgram {
    TrueType(Arc<TrueTypeFont>),
    Cff(Arc<CffFont>),
    /// OpenType CFF font container (TrueType `cmap`/`hmtx` + `CFF ` outlines, e.g. Hiragino / Noto CJK).
    OpenTypeCff(Arc<TrueTypeFont>, Arc<CffFont>),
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
    /// True when Type0 uses a predefined Unicode CJK CMap (`UniJIS-*`, `UniKS-*`, `UniGB-*`, `UniCNS-*`):
    /// input 2-byte codes are Unicode codepoints, while `/W` ASCII widths are indexed by Adobe CID `code - 0x1F`.
    pub is_unicode_cjk_cmap: bool,
    /// CID -> GID table (None = Identity).
    pub cid_to_gid: Option<Vec<u16>>,
    /// Encoding map for simple fonts: byte code -> glyph name.
    pub code_to_name: [Option<String>; 256],
    /// True when the PDF font dictionary explicitly specified a named `/Encoding` or `/BaseEncoding`.
    pub has_pdf_encoding: bool,
    /// Per-code bitmask of codes explicitly overridden by `/Encoding /Differences`.
    pub diff_codes: [bool; 256],
    /// PDF /Widths (simple font): `first_char`, `widths` in 1/1000 em.
    pub first_char: usize,
    pub widths: Vec<f64>,
    /// True if `/MissingWidth` was explicitly specified in `/FontDescriptor` (ISO 32000 Table 122).
    pub has_explicit_missing_w: bool,
    /// CIDFont horizontal widths (`/DW` and `/W`), or simple font `/MissingWidth` (default 0.0).
    pub default_w: f64,
    pub cid_widths: HashMap<u32, f64>,
    /// CIDFont vertical metrics (`/DW2 = [vy, w1y]`, default `[880, -1000]` and `/W2`).
    pub dw2: (f64, f64),
    pub cid_w2: HashMap<u32, (f64, f64, f64)>, // (w1y, vx, vy)
    /// Lock-free O(1) glyph cache for 1-byte non-Type3 fonts.
    simple_cache: Box<[OnceLock<CachedGlyph>; 256]>,
    /// Lock-free O(1) glyph cache for Type0/CID fonts with CID < 512 (zero RwLock/Arc contention across threads!).
    cid_fast_cache: Box<[OnceLock<CachedGlyph>; 512]>,
    /// Overflow cache for Type0/CID fonts with CID >= 512.
    cid_cache: RwLock<HashMap<u32, Arc<CachedGlyph>>>,
    /// Flat 4 KB L1D-resident subpixel metrics `(area_1000, adv_x, cx_g, cy_g)` for 1-byte simple fonts!
    subpixel_metrics: OnceLock<Box<[(f32, f32, f32, f32); 256]>>,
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

        let mut code_to_name = if base_font.eq_ignore_ascii_case("ZapfDingbats") {
            default_zapf_encoding()
        } else if base_font.eq_ignore_ascii_case("Symbol") {
            default_symbol_encoding()
        } else if fd.dict_get(b"Encoding").is_none() && (subtype == b"Type1" || subtype == b"MMType1") {
            default_standard_encoding()
        } else {
            default_winansi_encoding()
        };
        let mut has_base_encoding = false;
        let mut diff_codes = [false; 256];
        if let Some(enc_raw) = fd.dict_get(b"Encoding") {
            has_base_encoding = apply_pdf_encoding(doc, enc_raw, &mut code_to_name, &mut diff_codes);
        }

        let first_char = fd
            .dict_get(b"FirstChar")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or(0)
            .clamp(0, 255) as usize;
        let widths = fd
            .dict_get(b"Widths")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|a| a.iter().map(|o| doc.resolve_f64(o).unwrap_or(0.0)).collect())
            .unwrap_or_default();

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

        // Try loading embedded font program from /FontDescriptor
        let mut program = FontProgram::Empty;
        // ISO 32000-1 Table 122: /MissingWidth defaults to 0 when /Widths is provided
        let mut missing_w = 0.0;
        let mut has_explicit_missing_w = false;
        if let Some(desc_raw) = fd.dict_get(b"FontDescriptor") {
            if let Ok(desc) = doc.resolve(desc_raw) {
                if let Some(mw) = desc.dict_get(b"MissingWidth").and_then(|o| doc.resolve_f64(o)) {
                    missing_w = mw;
                    has_explicit_missing_w = true;
                }
                program = load_descriptor_program(doc, &desc);
            }
        }

        // ISO 32000-1 §9.6.6.1: if Type1 embedded font has internal /Encoding and PDF didn't specify
        // an explicit BaseEncoding, use the font's built-in encoding for codes not overridden by /Differences.
        if let FontProgram::Type1(ref t1) = program {
            if !has_base_encoding {
                for i in 0..256 {
                    if !diff_codes[i] {
                        if let Some(ref n) = t1.encoding[i] {
                            code_to_name[i] = Some(n.clone());
                        }
                    }
                }
            }
        }

        // Fallback to Standard 14 system font if not embedded
        let mut is_system_fallback = false;
        if matches!(program, FontProgram::Empty) {
            if let Some(tt) = load_standard14_font(&base_font) {
                program = FontProgram::TrueType(tt);
                is_system_fallback = true;
            }
        }

        Ok(Self {
            program,
            is_type0: false,
            cmap: None,
            to_unicode,
            is_system_fallback,
            is_unicode_cjk_cmap: false,
            cid_to_gid: None,
            code_to_name,
            has_pdf_encoding: has_base_encoding,
            diff_codes,
            first_char,
            widths,
            has_explicit_missing_w,
            default_w: missing_w,
            cid_widths: HashMap::new(),
            dw2: (880.0, -1000.0),
            cid_w2: HashMap::new(),
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_fast_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
            subpixel_metrics: OnceLock::new(),
        })
    }

    fn parse_type0(doc: &Document, fd: &PdfObj) -> Result<Self> {
        let mut is_unicode_cjk_cmap = false;
        let cmap = match fd.dict_get(b"Encoding") {
            Some(enc_raw) => {
                let enc = doc.resolve(enc_raw)?;
                match enc {
                    PdfObj::Name(ref n) if n == b"Identity-V" => CMap::identity_v(),
                    PdfObj::Name(ref n) => {
                        let s = String::from_utf8_lossy(n);
                        if s.starts_with("UniJIS-")
                            || s.starts_with("UniKS-")
                            || s.starts_with("UniGB-")
                            || s.starts_with("UniCNS-")
                        {
                            is_unicode_cjk_cmap = true;
                        }
                        if s.contains("RKSJ") {
                            CMap::rksj(s.ends_with("-V"))
                        } else if s.ends_with("-V") {
                            CMap::identity_v()
                        } else {
                            CMap::identity_h()
                        }
                    }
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
        let mut cid_ordering = String::new();

        if let Some(desc_arr_raw) = fd.dict_get(b"DescendantFonts") {
            if let Ok(desc_arr) = doc.resolve(desc_arr_raw) {
                if let Some(cid_raw) = desc_arr.as_array().and_then(|a| a.first()) {
                    if let Ok(cid_font) = doc.resolve(cid_raw) {
                        if let Some(csi_raw) = cid_font.dict_get(b"CIDSystemInfo") {
                            if let Ok(csi) = doc.resolve(csi_raw) {
                                if let Some(ord) = csi.dict_get(b"Ordering").and_then(|o| o.as_str()) {
                                    cid_ordering = String::from_utf8_lossy(ord).into_owned();
                                }
                            }
                        }
                        if let Some(dw) = cid_font.dict_get(b"DW").and_then(|o| doc.resolve_f64(o)) {
                            default_w = dw;
                        }
                        if let Some(w_raw) = cid_font.dict_get(b"W") {
                            if let Ok(w_obj) = doc.resolve(w_raw) {
                                parse_cid_widths(doc, &w_obj, &mut cid_widths);
                            }
                        }
                        if let Some(dw2_raw) = cid_font.dict_get(b"DW2") {
                            if let Ok(dw2_obj) = doc.resolve(dw2_raw) {
                                if let Some(arr) = dw2_obj.as_array() {
                                    if arr.len() >= 2 {
                                        dw2 = (
                                            doc.resolve_f64(&arr[0]).unwrap_or(880.0),
                                            doc.resolve_f64(&arr[1]).unwrap_or(-1000.0),
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(w2_raw) = cid_font.dict_get(b"W2") {
                            if let Ok(w2_obj) = doc.resolve(w2_raw) {
                                parse_cid_w2(doc, &w2_obj, &mut cid_w2);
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
            if let Some((fp, sys_fb)) =
                load_cjk_or_standard_fallback(&base_font_name, &cid_ordering, is_unicode_cjk_cmap)
            {
                program = fp;
                is_system_fallback = sys_fb;
            }
        }

        Ok(Self {
            program,
            is_type0: true,
            cmap: Some(cmap),
            to_unicode,
            is_system_fallback,
            is_unicode_cjk_cmap,
            cid_to_gid,
            code_to_name: std::array::from_fn(|_| None),
            has_pdf_encoding: false,
            diff_codes: [false; 256],
            first_char: 0,
            widths: Vec::new(),
            has_explicit_missing_w: false,
            default_w,
            cid_widths,
            dw2,
            cid_w2,
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_fast_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
            subpixel_metrics: OnceLock::new(),
        })
    }

    fn parse_type3(doc: &Document, fd: &PdfObj) -> Result<Self> {
        let mut code_to_name = default_winansi_encoding();
        let mut t3_diff_codes = [false; 256];
        let mut t3_has_base = false;
        if let Some(enc_raw) = fd.dict_get(b"Encoding") {
            t3_has_base = apply_pdf_encoding(doc, enc_raw, &mut code_to_name, &mut t3_diff_codes);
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
            is_unicode_cjk_cmap: false,
            cid_to_gid: None,
            code_to_name,
            has_pdf_encoding: t3_has_base,
            diff_codes: t3_diff_codes,
            first_char,
            widths,
            has_explicit_missing_w: false,
            default_w: 1000.0,
            cid_widths: HashMap::new(),
            dw2: (880.0, -1000.0),
            cid_w2: HashMap::new(),
            simple_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_fast_cache: Box::new(std::array::from_fn(|_| OnceLock::new())),
            cid_cache: RwLock::new(HashMap::new()),
            subpixel_metrics: OnceLock::new(),
        })
    }

    #[inline]
    pub fn is_type3(&self) -> bool {
        matches!(self.program, FontProgram::Type3 { .. })
    }

    /// Flat 4 KB L1D-resident `(area_1000, adv_x, cx_g, cy_g)` table for subpixel 1-byte text runs!
    /// Eliminates per-character `OnceLock` loads and struct dereferences on 10M+ subpixel glyphs.
    #[inline]
    pub fn simple_subpixel_metrics(&self) -> &[(f32, f32, f32, f32); 256] {
        self.subpixel_metrics.get_or_init(|| {
            let mut arr = Box::new([(0.0f32, 0.0f32, 0.0f32, 0.0f32); 256]);
            let ptr = arr.as_mut_ptr() as usize;
            crate::pool::parallel_for(8, |band| {
                let start = band * 32;
                let end = start + 32;
                let base = ptr as *mut (f32, f32, f32, f32);
                for code in start..end {
                    let cg = self.get_simple_cached(code as u8);
                    let cx = (0.5 * (cg.bbox[0] + cg.bbox[2]) + cg.origin_offset.0) as f32;
                    let cy = (0.5 * (cg.bbox[1] + cg.bbox[3]) + cg.origin_offset.1) as f32;
                    unsafe {
                        *base.add(code) = (cg.area_1000 as f32, cg.advance.0 as f32, cx, cy);
                    }
                }
            });
            arr
        })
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
            } else if !self.widths.is_empty() || self.has_explicit_missing_w {
                // ISO 32000-1 §9.6.2.1 & Table 122: codes outside [FirstChar..LastChar] use /MissingWidth (default 0)
                Some(self.default_w)
            } else {
                None
            };
            let (path, adv) = match &self.program {
                FontProgram::TrueType(tt) => {
                    if self.is_system_fallback && gname == Some(".notdef") {
                        // Standard-14 / non-embedded Type1 fallback: `.notdef` has an empty outline
                        // (no TrueType tofu box), preserving space advance for code 32 (ISO 32000 §9.6.6).
                        let adv = pdf_w
                            .or_else(|| {
                                if code == 32 {
                                    tt.gid_for_unicode(0x20)
                                        .and_then(|g| tt.advance_width_1000(g))
                                } else {
                                    tt.advance_width_1000(0)
                                }
                            })
                            .unwrap_or(250.0);
                        (Path::new(), adv)
                    } else {
                        let agl_cp = gname.and_then(glyph_name_to_unicode);
                        let gid = if !tt.has_unicode_cmap() {
                            gname
                                .and_then(|n| tt.gid_for_name(n))
                                .or_else(|| tt.gid_for_mac(code))
                                .or_else(|| gname.and_then(|n| parse_gid_glyph_name(n, tt.num_glyphs)))
                                .or_else(|| {
                                    if (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else {
                            // ISO 32000-1 §9.6.6.4: for non-symbolic TrueType fonts with a (3,1) Unicode cmap,
                            // AGL glyph name -> Unicode cmap takes strict priority over the `post` table!
                            agl_cp
                                .and_then(|u| tt.gid_for_unicode(u))
                                .or_else(|| gname.and_then(|n| tt.gid_for_name(n)))
                                .or_else(|| {
                                    gname.and_then(|n| {
                                        if agl_cp.is_none() {
                                            parse_gid_glyph_name(n, tt.num_glyphs)
                                        } else {
                                            None
                                        }
                                    })
                                })
                                .or_else(|| {
                                    if agl_cp.is_none() && (gname.is_some() || self.is_system_fallback) {
                                        self.to_unicode
                                            .as_ref()
                                            .and_then(|tu| tu.map_code(code as u32))
                                            .and_then(|u| tt.gid_for_unicode(u))
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| tt.gid_for_unicode(code as u32))
                                .or_else(|| tt.gid_for_mac(code))
                                .or_else(|| {
                                    if (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        };
                        let path = tt.glyph_outline_1000(gid);
                        let adv = pdf_w.or_else(|| tt.advance_width_1000(gid)).unwrap_or(500.0);
                        (path, adv)
                    }
                }
                FontProgram::OpenTypeCff(tt, cff) => {
                    let agl_cp = gname.and_then(glyph_name_to_unicode);
                    let gid = agl_cp
                        .and_then(|u| tt.gid_for_unicode(u))
                        .or_else(|| tt.gid_for_unicode(code as u32))
                        .unwrap_or(0);
                    let (path, w) = cff.glyph_outline_1000(gid as usize);
                    let adv = pdf_w.or_else(|| tt.advance_width_1000(gid)).unwrap_or(w);
                    (path, adv)
                }
                FontProgram::Cff(cff) => {
                    let use_builtin = !self.has_pdf_encoding && !self.diff_codes[code as usize];
                    let gid = if use_builtin {
                        cff.encoding
                            .as_ref()
                            .and_then(|enc| enc[code as usize])
                            .or_else(|| {
                                gname.and_then(|n| {
                                    cff.name_to_gid.get(n).copied().or_else(|| {
                                        glyph_name_to_unicode(n)
                                            .and_then(unicode_to_std_glyph_name)
                                            .and_then(|sn| cff.name_to_gid.get(sn).copied())
                                    })
                                })
                            })
                            .unwrap_or(0)
                    } else {
                        gname
                            .and_then(|n| {
                                cff.name_to_gid.get(n).copied().or_else(|| {
                                    // Map `uni0020` -> `space`, etc. when CFF uses standard glyph names
                                    glyph_name_to_unicode(n)
                                        .and_then(unicode_to_std_glyph_name)
                                        .and_then(|sn| cff.name_to_gid.get(sn).copied())
                                })
                            })
                            .unwrap_or(0)
                    };
                    let (path, w) = cff.glyph_outline_1000(gid);
                    (path, pdf_w.unwrap_or(if gid == 0 { 500.0 } else { w }))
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

    fn build_cid_glyph(&self, cid: u32) -> CachedGlyph {
        let gid = self.resolve_cid_to_gid(cid);
        let (path, _prog_w) = self.outline_by_gid(gid);
        // ISO 32000-1 §9.7.4.3: CIDFont horizontal widths come strictly from /W and /DW (never hmtx)
        let w0 = self.cid_width(cid);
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
        build_cached_glyph(path, advance, origin_offset)
    }

    /// Lock-free O(1) cached glyph lookup for Type0/CID fonts when `cid < 512` (zero atomic contention!).
    #[inline]
    pub fn get_cid_fast(&self, cid: u32) -> Option<&CachedGlyph> {
        if (cid as usize) < 512 {
            Some(self.cid_fast_cache[cid as usize].get_or_init(|| self.build_cid_glyph(cid)))
        } else {
            None
        }
    }

    /// Cached glyph lookup for Type0/CID fonts keyed by CID!
    pub fn get_cid_cached(&self, cid: u32) -> Arc<CachedGlyph> {
        if let Ok(guard) = self.cid_cache.read() {
            if let Some(g) = guard.get(&cid) {
                return Arc::clone(g);
            }
        }
        let entry = Arc::new(self.build_cid_glyph(cid));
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
                let (path, _prog_w) = self.outline_by_gid(gid);
                let w0 = self.cid_width(cid);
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
                    if self.is_system_fallback && gname == Some(".notdef") {
                        let adv = pdf_w
                            .or_else(|| {
                                if code == 32 {
                                    tt.gid_for_unicode(0x20)
                                        .and_then(|g| tt.advance_width_1000(g))
                                } else {
                                    tt.advance_width_1000(0)
                                }
                            })
                            .unwrap_or(250.0);
                        out.push(GlyphRender {
                            path: Some(Path::new()),
                            type3_stream: None,
                            advance: (adv, 0.0),
                            origin_offset: (0.0, 0.0),
                        });
                    } else {
                        let agl_cp = gname.and_then(glyph_name_to_unicode);
                        let gid = if !tt.has_unicode_cmap() {
                            gname
                                .and_then(|n| tt.gid_for_name(n))
                                .or_else(|| tt.gid_for_mac(code))
                                .or_else(|| gname.and_then(|n| parse_gid_glyph_name(n, tt.num_glyphs)))
                                .or_else(|| {
                                    if (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else {
                            agl_cp
                                .and_then(|u| tt.gid_for_unicode(u))
                                .or_else(|| gname.and_then(|n| tt.gid_for_name(n)))
                                .or_else(|| {
                                    gname.and_then(|n| {
                                        if agl_cp.is_none() {
                                            parse_gid_glyph_name(n, tt.num_glyphs)
                                        } else {
                                            None
                                        }
                                    })
                                })
                                .or_else(|| {
                                    if agl_cp.is_none() && (gname.is_some() || self.is_system_fallback) {
                                        self.to_unicode
                                            .as_ref()
                                            .and_then(|tu| tu.map_code(code as u32))
                                            .and_then(|u| tt.gid_for_unicode(u))
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| tt.gid_for_unicode(code as u32))
                                .or_else(|| tt.gid_for_mac(code))
                                .or_else(|| {
                                    if (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        };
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
                }
                FontProgram::OpenTypeCff(tt, cff) => {
                    let agl_cp = gname.and_then(glyph_name_to_unicode);
                    let gid = agl_cp
                        .and_then(|u| tt.gid_for_unicode(u))
                        .or_else(|| tt.gid_for_unicode(code as u32))
                        .unwrap_or(0);
                    let (path, w) = cff.glyph_outline_1000(gid as usize);
                    let adv = pdf_w.or_else(|| tt.advance_width_1000(gid)).unwrap_or(w);
                    out.push(GlyphRender {
                        path: Some(path),
                        type3_stream: None,
                        advance: (adv, 0.0),
                        origin_offset: (0.0, 0.0),
                    });
                }
                FontProgram::Cff(cff) => {
                    let use_builtin = !self.has_pdf_encoding && !self.diff_codes[code as usize];
                    let gid = if use_builtin {
                        cff.encoding
                            .as_ref()
                            .and_then(|enc| enc[code as usize])
                            .or_else(|| gname.and_then(|n| cff.name_to_gid.get(n).copied()))
                            .unwrap_or(0)
                    } else {
                        gname
                            .and_then(|n| cff.name_to_gid.get(n).copied())
                            .unwrap_or(0)
                    };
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

    #[inline]
    fn cid_width(&self, cid: u32) -> f64 {
        if self.is_unicode_cjk_cmap {
            if (0x20..=0x7e).contains(&cid) {
                return self
                    .cid_widths
                    .get(&(cid - 0x1f))
                    .copied()
                    .unwrap_or(self.default_w);
            }
            if (0xff61..=0xff9f).contains(&cid) {
                return 500.0;
            }
        }
        self.cid_widths.get(&cid).copied().unwrap_or(self.default_w)
    }

    fn resolve_cid_to_gid(&self, cid: u32) -> u16 {
        if self.is_system_fallback {
            let tt_opt = match &self.program {
                FontProgram::TrueType(tt) => Some(tt),
                FontProgram::OpenTypeCff(tt, _) => Some(tt),
                _ => None,
            };
            if let Some(tt) = tt_opt {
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
            FontProgram::OpenTypeCff(tt, cff) => {
                let (p, w) = cff.glyph_outline_1000(gid as usize);
                (p, tt.advance_width_1000(gid).or(Some(w)))
            }
            FontProgram::Cff(cff) => {
                let (p, w) = cff.glyph_outline_1000(gid as usize);
                (p, Some(w))
            }
            FontProgram::Type1(t1) => {
                let name = t1
                    .encoding
                    .get(gid as usize)
                    .and_then(|o| o.as_deref())
                    .unwrap_or(".notdef");
                let (p, w) = t1.glyph_outline_1000(name);
                (p, Some(w))
            }
            _ => (Path::new(), None),
        }
    }
}

fn load_descriptor_program(doc: &Document, desc: &PdfObj) -> FontProgram {
    // 1. FontFile2 (TrueType, or occasionally OpenType-CFF `OTTO` embedded in FontFile2)
    if let Some(ff2_raw) = desc.dict_get(b"FontFile2") {
        if let Ok(ff2) = doc.resolve(ff2_raw) {
            if let Some(st) = ff2.as_stream() {
                if let Ok(data) = doc.decode_stream(st, 32 * 1024 * 1024) {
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
                    .and_then(|o| doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                let len2 = dict_get(&st.dict, b"Length2")
                    .and_then(|o| doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                if let Ok(data) = doc.decode_stream(st, 32 * 1024 * 1024) {
                    if let Ok(t1) = Type1Font::parse(&data, len1, len2) {
                        return FontProgram::Type1(Arc::new(t1));
                    }
                    // Some non-conformant PDFs embed CFF/OpenType inside `/FontFile` (e.g. `issue5751`)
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
    FontProgram::Empty
}

fn load_cjk_or_standard_fallback(
    base_font: &str,
    ordering: &str,
    is_unicode_cjk_cmap: bool,
) -> Option<(FontProgram, bool)> {
    let key = base_font.to_ascii_lowercase();
    let ord = ordering.to_ascii_lowercase();
    let is_jp = ord.contains("japan")
        || key.contains("ryumin")
        || key.contains("heisei")
        || key.contains("kozmin")
        || key.contains("kozgo")
        || key.contains("ms-pgothic")
        || key.contains("ms-gothic")
        || key.contains("ms-mincho")
        || key.contains("ms-pmincho")
        || key.contains("hiragino")
        || key.contains("yu-");
    let is_kr = ord.contains("korea")
        || key.contains("myeong")
        || key.contains("myung")
        || key.contains("batang")
        || key.contains("gulim")
        || key.contains("dotum")
        || key.contains("hygo");
    let is_cn = ord.contains("gb1")
        || ord.contains("cns1")
        || key.contains("simsun")
        || key.contains("simhei")
        || key.contains("stsong")
        || key.contains("stheiti")
        || key.contains("mingliu")
        || key.contains("pmingliu");

    // 1. Japanese CIDFont / UniJIS fallback: macOS Hiragino Kaku Gothic / Mincho `.ttc` (and Linux Noto CJK)
    // are native Adobe-Japan1 OpenType CFF containers (both CID-keyed CFF AND full Unicode `cmap`!).
    if is_jp {
        static JP_OTF_CACHE: OnceLock<
            std::sync::Mutex<HashMap<bool, Option<(Arc<TrueTypeFont>, Arc<CffFont>)>>>,
        > = OnceLock::new();
        let serif = key.contains("ryumin") || key.contains("min") || key.contains("serif");
        let cache = JP_OTF_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        let cached = if let Ok(g) = cache.lock() {
            g.get(&serif).cloned()
        } else {
            None
        };
        let pair = if let Some(hit) = cached {
            hit
        } else {
            let paths: &[&str] = if serif {
                &[
                    "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
                    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
                    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                    "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
                ]
            } else {
                &[
                    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
                    "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                ]
            };
            let mut found: Option<(Arc<TrueTypeFont>, Arc<CffFont>)> = None;
            for &p in paths {
                if let Ok(backing) = crate::mmap::FileBacking::open(std::path::Path::new(p)) {
                    let fb = FontBytes::Mapped(Arc::new(backing));
                    if let Ok(tt) = TrueTypeFont::parse_bytes(fb.clone()) {
                        if let Some((off, len)) = tt.cff_range {
                            if let Ok(cff) = CffFont::parse_slice(fb, off, len) {
                                found = Some((Arc::new(tt), Arc::new(cff)));
                                break;
                            }
                        }
                    }
                }
            }
            if let Ok(mut g) = cache.lock() {
                g.insert(serif, found.clone());
            }
            found
        };
        if let Some((tt, cff)) = pair {
            if is_unicode_cjk_cmap {
                return Some((FontProgram::OpenTypeCff(tt, cff), true));
            } else if cff.is_cid {
                return Some((FontProgram::Cff(cff), false));
            }
        }
    }

    // 2. Unicode CJK (`UniKS-*`, `UniJIS-*`, `UniGB-*`, `UniCNS-*`) or general CJK fallback:
    // Supports BOTH TrueType (`glyf`) and OpenType CFF (`cmap` + `CFF`, e.g. Linux Noto CJK & macOS TTCs)!
    if is_jp || is_kr || is_cn || is_unicode_cjk_cmap {
        static CJK_FALLBACK_CACHE: OnceLock<std::sync::Mutex<HashMap<u8, Option<FontProgram>>>> =
            OnceLock::new();
        let is_serif = key.contains("myeong")
            || key.contains("myung")
            || key.contains("batang")
            || key.contains("song")
            || key.contains("ming")
            || key.contains("mincho")
            || key.contains("serif");
        let kind: u8 = if is_kr && is_serif {
            1 // Korean serif
        } else if is_kr {
            2 // Korean sans
        } else if is_cn && is_serif {
            3 // Chinese serif
        } else if is_cn {
            4 // Chinese sans
        } else {
            5 // Pan-CJK fallback
        };
        let cache = CJK_FALLBACK_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        if let Ok(g) = cache.lock() {
            if let Some(hit) = g.get(&kind) {
                if let Some(prog) = hit {
                    return Some((prog.clone(), true));
                }
            }
        }
        let paths: &[&str] = match kind {
            1 => &[
                "/System/Library/Fonts/Supplemental/AppleMyungjo.ttf",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ],
            2 => &[
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ],
            3 => &[
                "/System/Library/Fonts/Supplemental/Songti.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ],
            4 => &[
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "/System/Library/Fonts/Supplemental/Songti.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ],
            _ => &[
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            ],
        };
        let mut found: Option<FontProgram> = None;
        for &p in paths {
            if let Ok(backing) = crate::mmap::FileBacking::open(std::path::Path::new(p)) {
                let fb = FontBytes::Mapped(Arc::new(backing));
                if let Ok(tt) = TrueTypeFont::parse_bytes(fb.clone()) {
                    if let Some((off, len)) = tt.cff_range {
                        if let Ok(cff) = CffFont::parse_slice(fb, off, len) {
                            found = Some(FontProgram::OpenTypeCff(Arc::new(tt), Arc::new(cff)));
                            break;
                        }
                    } else {
                        found = Some(FontProgram::TrueType(Arc::new(tt)));
                        break;
                    }
                }
            }
        }
        if let Ok(mut g) = cache.lock() {
            g.insert(kind, found.clone());
        }
        if let Some(prog) = found {
            return Some((prog, true));
        }
    }

    load_standard14_font(base_font).map(|tt| (FontProgram::TrueType(tt), true))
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
    let narrow = key.contains("narrow") || key.contains("condensed");
    let paths: &[&str] = if key.contains("zapfdingbats") || key.contains("dingbats") {
        &[
            "/System/Library/Fonts/ZapfDingbats.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
            "C:\\Windows\\Fonts\\wingding.ttf",
        ]
    } else if key.contains("symbol") {
        &[
            "/System/Library/Fonts/Symbol.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
            "C:\\Windows\\Fonts\\symbol.ttf",
        ]
    } else if key.contains("impact") {
        &[
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
            "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:\\Windows\\Fonts\\impact.ttf",
        ]
    } else if narrow && !key.contains("courier") && !key.contains("times") {
        if bold {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        }
    } else if key.contains("courier") {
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
    } else if key.contains("timesnewroman") || key.contains("times new roman") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                "C:\\Windows\\Fonts\\timesbi.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "C:\\Windows\\Fonts\\timesbd.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                "C:\\Windows\\Fonts\\timesi.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "C:\\Windows\\Fonts\\times.ttf",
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
    } else if key.contains("arial") {
        if bold {
            &[
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:\\Windows\\Fonts\\arialbd.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:\\Windows\\Fonts\\arial.ttf",
            ]
        }
    } else if bold {
        // Helvetica-Bold / sans-serif bold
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
        if let Ok(backing) = crate::mmap::FileBacking::open(std::path::Path::new(p)) {
            let fb = FontBytes::Mapped(Arc::new(backing));
            if let Ok(tt) = TrueTypeFont::parse_ttc_matching_bytes(fb, bold, italic) {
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

/// Returns `true` if `/Encoding` was a predefined name or dictionary with explicit `/BaseEncoding`.
fn apply_pdf_encoding(
    doc: &Document,
    enc_raw: &PdfObj,
    map: &mut [Option<String>; 256],
    diff_codes: &mut [bool; 256],
) -> bool {
    let Ok(enc) = doc.resolve(enc_raw) else {
        return false;
    };
    if let Some(name) = enc.as_name() {
        if name == b"MacRomanEncoding" {
            *map = default_macroman_encoding();
        } else if name == b"WinAnsiEncoding" {
            *map = default_winansi_encoding();
        }
        return true;
    }
    let mut has_base = false;
    if let Some(base_name) = enc
        .dict_get(b"BaseEncoding")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_name().map(|s| s.to_vec()))
    {
        has_base = true;
        if base_name == b"MacRomanEncoding" {
            *map = default_macroman_encoding();
        } else if base_name == b"WinAnsiEncoding" {
            *map = default_winansi_encoding();
        }
    }
    if let Some(diffs) = enc
        .dict_get(b"Differences")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_array().map(|a| a.to_vec()))
    {
        let mut code = 0usize;
        for item in diffs {
            let item = doc.resolve(&item).unwrap_or(item);
            if let Some(n) = item.as_i64() {
                code = n.clamp(0, 255) as usize;
            } else if let Some(gn) = item.as_name() {
                if code < 256 {
                    map[code] = Some(String::from_utf8_lossy(gn).into_owned());
                    diff_codes[code] = true;
                    code += 1;
                }
            }
        }
    }
    has_base
}

fn parse_cid_widths(doc: &Document, obj: &PdfObj, out: &mut HashMap<u32, f64>) {
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    while i + 1 < arr.len() {
        let Some(c_first) = doc.resolve(&arr[i]).ok().and_then(|o| o.as_i64()) else {
            i += 1;
            continue;
        };
        let next = doc.resolve(&arr[i + 1]).unwrap_or(PdfObj::Null);
        if let Some(sub) = next.as_array() {
            for (k, w) in sub.iter().enumerate() {
                if let Some(wv) = doc.resolve_f64(w) {
                    out.insert((c_first as u32).saturating_add(k as u32), wv);
                }
            }
            i += 2;
        } else if i + 2 < arr.len() {
            let c_last = next.as_i64().unwrap_or(c_first);
            let wv = doc.resolve_f64(&arr[i + 2]).unwrap_or(1000.0);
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

fn parse_cid_w2(doc: &Document, obj: &PdfObj, out: &mut HashMap<u32, (f64, f64, f64)>) {
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    while i + 1 < arr.len() {
        let Some(c_first) = doc.resolve(&arr[i]).ok().and_then(|o| o.as_i64()) else {
            i += 1;
            continue;
        };
        let next = doc.resolve(&arr[i + 1]).unwrap_or(PdfObj::Null);
        if let Some(sub) = next.as_array() {
            let mut k = 0;
            while k + 2 < sub.len() {
                let w1y = doc.resolve_f64(&sub[k]).unwrap_or(-1000.0);
                let vx = doc.resolve_f64(&sub[k + 1]).unwrap_or(500.0);
                let vy = doc.resolve_f64(&sub[k + 2]).unwrap_or(880.0);
                out.insert((c_first as u32).saturating_add((k / 3) as u32), (w1y, vx, vy));
                k += 3;
            }
            i += 2;
        } else if i + 4 < arr.len() {
            let c_last = next.as_i64().unwrap_or(c_first);
            let w1y = doc.resolve_f64(&arr[i + 2]).unwrap_or(-1000.0);
            let vx = doc.resolve_f64(&arr[i + 3]).unwrap_or(500.0);
            let vy = doc.resolve_f64(&arr[i + 4]).unwrap_or(880.0);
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

fn default_standard_encoding() -> [Option<String>; 256] {
    // ISO 32000-1 Annex D.2 StandardEncoding (used for Type 1 fonts without /Encoding)
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    let entries: &[(u8, &str)] = &[
        (32, "space"), (33, "exclam"), (34, "quotedbl"), (35, "numbersign"), (36, "dollar"),
        (37, "percent"), (38, "ampersand"), (39, "quoteright"), (40, "parenleft"),
        (41, "parenright"), (42, "asterisk"), (43, "plus"), (44, "comma"), (45, "hyphen"),
        (46, "period"), (47, "slash"), (48, "zero"), (49, "one"), (50, "two"), (51, "three"),
        (52, "four"), (53, "five"), (54, "six"), (55, "seven"), (56, "eight"), (57, "nine"),
        (58, "colon"), (59, "semicolon"), (60, "less"), (61, "equal"), (62, "greater"),
        (63, "question"), (64, "at"), (91, "bracketleft"), (92, "backslash"), (93, "bracketright"),
        (94, "asciicircum"), (95, "underscore"), (96, "quoteleft"), (123, "braceleft"),
        (124, "bar"), (125, "braceright"), (126, "asciitilde"),
        (161, "exclamdown"), (162, "cent"), (163, "sterling"), (164, "fraction"), (165, "yen"),
        (166, "florin"), (167, "section"), (168, "currency"), (169, "quotesingle"),
        (170, "quotedblleft"), (171, "guillemotleft"), (172, "guilsinglleft"),
        (173, "guilsinglright"), (174, "fi"), (175, "fl"), (177, "endash"), (178, "dagger"),
        (179, "daggerdbl"), (180, "periodcentered"), (182, "paragraph"), (183, "bullet"),
        (184, "quotesinglbase"), (185, "quotedblbase"), (186, "quotedblright"),
        (187, "guillemotright"), (188, "ellipsis"), (189, "perthousand"), (191, "questiondown"),
        (193, "grave"), (194, "acute"), (195, "circumflex"), (196, "tilde"), (197, "macron"),
        (198, "breve"), (199, "dotaccent"), (200, "dieresis"), (202, "ring"), (203, "cedilla"),
        (205, "hungarumlaut"), (206, "ogonek"), (207, "caron"), (208, "emdash"),
        (225, "AE"), (227, "ordfeminine"), (232, "Lslash"), (233, "Oslash"), (234, "OE"),
        (235, "ordmasculine"), (241, "ae"), (245, "dotlessi"), (248, "lslash"), (249, "oslash"),
        (250, "oe"), (251, "germandbls"),
    ];
    for &(c, n) in entries {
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
        // WinAnsi 128..=255 (ISO 32000-1 Annex D.2)
        (128, "Euro"), (130, "quotesinglbase"), (131, "florin"), (132, "quotedblbase"),
        (133, "ellipsis"), (134, "dagger"), (135, "daggerdbl"), (136, "circumflex"),
        (137, "perthousand"), (138, "Scaron"), (139, "guilsinglleft"), (140, "OE"),
        (142, "Zcaron"), (145, "quoteleft"), (146, "quoteright"), (147, "quotedblleft"),
        (148, "quotedblright"), (149, "bullet"), (150, "endash"), (151, "emdash"),
        (152, "tilde"), (153, "trademark"), (154, "scaron"), (155, "guilsinglright"),
        (156, "oe"), (158, "zcaron"), (159, "Ydieresis"), (160, "space"),
        (161, "exclamdown"), (162, "cent"), (163, "sterling"), (164, "currency"),
        (165, "yen"), (166, "brokenbar"), (167, "section"), (168, "dieresis"),
        (169, "copyright"), (170, "ordfeminine"), (171, "guillemotleft"), (172, "logicalnot"),
        (173, "hyphen"), (174, "registered"), (175, "macron"), (176, "degree"),
        (177, "plusminus"), (178, "twosuperior"), (179, "threesuperior"), (180, "acute"),
        (181, "mu"), (182, "paragraph"), (183, "periodcentered"), (184, "cedilla"),
        (185, "onesuperior"), (186, "ordmasculine"), (187, "guillemotright"),
        (188, "onequarter"), (189, "onehalf"), (190, "threequarters"), (191, "questiondown"),
        (192, "Agrave"), (193, "Aacute"), (194, "Acircumflex"), (195, "Atilde"),
        (196, "Adieresis"), (197, "Aring"), (198, "AE"), (199, "Ccedilla"),
        (200, "Egrave"), (201, "Eacute"), (202, "Ecircumflex"), (203, "Edieresis"),
        (204, "Igrave"), (205, "Iacute"), (206, "Icircumflex"), (207, "Idieresis"),
        (208, "Eth"), (209, "Ntilde"), (210, "Ograve"), (211, "Oacute"),
        (212, "Ocircumflex"), (213, "Otilde"), (214, "Odieresis"), (215, "multiply"),
        (216, "Oslash"), (217, "Ugrave"), (218, "Uacute"), (219, "Ucircumflex"),
        (220, "Udieresis"), (221, "Yacute"), (222, "Thorn"), (223, "germandbls"),
        (224, "agrave"), (225, "aacute"), (226, "acircumflex"), (227, "atilde"),
        (228, "adieresis"), (229, "aring"), (230, "ae"), (231, "ccedilla"),
        (232, "egrave"), (233, "eacute"), (234, "ecircumflex"), (235, "edieresis"),
        (236, "igrave"), (237, "iacute"), (238, "icircumflex"), (239, "idieresis"),
        (240, "eth"), (241, "ntilde"), (242, "ograve"), (243, "oacute"),
        (244, "ocircumflex"), (245, "otilde"), (246, "odieresis"), (247, "divide"),
        (248, "oslash"), (249, "ugrave"), (250, "uacute"), (251, "ucircumflex"),
        (252, "udieresis"), (253, "yacute"), (254, "thorn"), (255, "ydieresis"),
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

fn default_macroman_encoding() -> [Option<String>; 256] {
    let mut enc = default_winansi_encoding();
    for i in 128..256 {
        enc[i] = None;
    }
    // MacRoman 128..=255 (ISO 32000-1 Annex D.2)
    const MAC_HI: &[&str] = &[
        "Adieresis", "Aring", "Ccedilla", "Eacute", "Ntilde", "Odieresis", "Udieresis", "aacute",
        "agrave", "acircumflex", "adieresis", "atilde", "aring", "ccedilla", "eacute", "egrave",
        "ecircumflex", "edieresis", "iacute", "igrave", "icircumflex", "idieresis", "ntilde",
        "oacute", "ograve", "ocircumflex", "odieresis", "otilde", "uacute", "ugrave", "ucircumflex",
        "udieresis", "dagger", "degree", "cent", "sterling", "section", "bullet", "paragraph",
        "germandbls", "registered", "copyright", "trademark", "acute", "dieresis", "notequal", "AE",
        "Oslash", "infinity", "plusminus", "lessequal", "greaterequal", "yen", "mu", "partialdiff",
        "summation", "product", "pi", "integral", "ordfeminine", "ordmasculine", "Omega", "ae",
        "oslash", "questiondown", "exclamdown", "logicalnot", "radical", "florin", "approxequal",
        "Delta", "guillemotleft", "guillemotright", "ellipsis", "space", "Agrave", "Atilde",
        "Otilde", "OE", "oe", "endash", "emdash", "quotedblleft", "quotedblright", "quoteleft",
        "quoteright", "divide", "lozenge", "ydieresis", "Ydieresis", "fraction", "currency",
        "guilsinglleft", "guilsinglright", "fi", "fl", "daggerdbl", "periodcentered",
        "quotesinglbase", "quotedblbase", "perthousand", "Acircumflex", "Ecircumflex", "Aacute",
        "Edieresis", "Egrave", "Iacute", "Icircumflex", "Idieresis", "Igrave", "Oacute",
        "Ocircumflex", "apple", "Ograve", "Uacute", "Ucircumflex", "Ugrave", "dotlessi",
        "circumflex", "tilde", "macron", "breve", "dotaccent", "ring", "cedilla", "hungarumlaut",
        "ogonek", "caron",
    ];
    for (idx, &name) in MAC_HI.iter().enumerate() {
        enc[128 + idx] = Some(name.to_string());
    }
    enc
}

fn default_zapf_encoding() -> [Option<String>; 256] {
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    enc[0x20] = Some("space".to_string());
    // Standard ZapfDingbats PDF encoding (ISO 32000-1 Annex D.6): codes 0x21..0x7E -> U+2701..U+275E, 0xA1..0xFE -> U+2761..U+27BE
    for c in 0x21u32..=0x7Eu32 {
        enc[c as usize] = Some(format!("uni{:04X}", 0x2700 + (c - 0x20)));
    }
    for c in 0xA1u32..=0xFEu32 {
        enc[c as usize] = Some(format!("uni{:04X}", 0x2760 + (c - 0xA0)));
    }
    enc
}

fn default_symbol_encoding() -> [Option<String>; 256] {
    let mut enc = default_winansi_encoding();
    let sym: &[(u8, &str)] = &[
        (0x41, "Alpha"), (0x42, "Beta"), (0x43, "Chi"), (0x44, "Delta"), (0x45, "Epsilon"),
        (0x46, "Phi"), (0x47, "Gamma"), (0x48, "Eta"), (0x49, "Iota"), (0x4B, "Kappa"),
        (0x4C, "Lambda"), (0x4D, "Mu"), (0x4E, "Nu"), (0x4F, "Omicron"), (0x50, "Pi"),
        (0x51, "Theta"), (0x52, "Rho"), (0x53, "Sigma"), (0x54, "Tau"), (0x55, "Upsilon"),
        (0x57, "Omega"), (0x58, "Xi"), (0x59, "Psi"), (0x5A, "Zeta"),
        (0x61, "alpha"), (0x62, "beta"), (0x63, "chi"), (0x64, "delta"), (0x65, "epsilon"),
        (0x66, "phi"), (0x67, "gamma"), (0x68, "eta"), (0x69, "iota"), (0x6B, "kappa"),
        (0x6C, "lambda"), (0x6D, "mu"), (0x6E, "nu"), (0x6F, "omicron"), (0x70, "pi"),
        (0x71, "theta"), (0x72, "rho"), (0x73, "sigma"), (0x74, "tau"), (0x75, "upsilon"),
        (0x77, "omega"), (0x78, "xi"), (0x79, "psi"), (0x7A, "zeta"),
        (0xA3, "lessequal"), (0xA5, "infinity"), (0xB0, "degree"), (0xB1, "plusminus"),
        (0xB3, "greaterequal"), (0xB4, "multiply"), (0xB7, "bullet"), (0xB8, "divide"),
        (0xB9, "notequal"), (0xBB, "approxequal"), (0xD6, "radical"),
    ];
    for &(c, n) in sym {
        enc[c as usize] = Some(n.to_string());
    }
    enc
}

fn unicode_to_std_glyph_name(cp: u32) -> Option<&'static str> {
    match cp {
        0x20 | 0xA0 => Some("space"),
        0x21 => Some("exclam"),
        0x22 => Some("quotedbl"),
        0x23 => Some("numbersign"),
        0x24 => Some("dollar"),
        0x25 => Some("percent"),
        0x26 => Some("ampersand"),
        0x27 => Some("quotesingle"),
        0x28 => Some("parenleft"),
        0x29 => Some("parenright"),
        0x2A => Some("asterisk"),
        0x2B => Some("plus"),
        0x2C => Some("comma"),
        0x2D => Some("hyphen"),
        0x2E => Some("period"),
        0x2F => Some("slash"),
        _ => None,
    }
}

fn parse_gid_glyph_name(name: &str, num_glyphs: usize) -> Option<u16> {
    let digits = name
        .strip_prefix("gid")
        .or_else(|| name.strip_prefix("GID"))
        .or_else(|| name.strip_prefix('g'))
        .or_else(|| name.strip_prefix('G'))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let gid = digits.parse::<usize>().ok()?;
    if gid < num_glyphs && gid <= u16::MAX as usize {
        Some(gid as u16)
    } else {
        None
    }
}

fn glyph_name_to_unicode(name: &str) -> Option<u32> {
    if name.len() == 1 {
        return name.chars().next().map(|c| c as u32);
    }
    if let Some(hex) = name.strip_prefix("uni") {
        if hex.len() >= 4 && hex.as_bytes()[..4].iter().all(|b| b.is_ascii_hexdigit()) {
            if let Ok(v) = u32::from_str_radix(&hex[..4], 16) {
                return Some(v);
            }
        }
    }
    if let Some(hex) = name.strip_prefix("u") {
        if (4..=6).contains(&hex.len()) && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            if let Ok(v) = u32::from_str_radix(hex, 16) {
                return Some(v);
            }
        }
    }
    match name {
        "space" | "nbspace" | "nonbreakingspace" => Some(0x20),
        "exclam" => Some(0x21), "quotedbl" => Some(0x22), "numbersign" => Some(0x23),
        "dollar" => Some(0x24), "percent" => Some(0x25), "ampersand" => Some(0x26),
        "quotesingle" => Some(0x27), "parenleft" => Some(0x28), "parenright" => Some(0x29),
        "asterisk" => Some(0x2a), "plus" => Some(0x2b), "comma" => Some(0x2c),
        "hyphen" | "sfthyphen" => Some(0x2d), "period" => Some(0x2e), "slash" => Some(0x2f),
        "zero" => Some(0x30), "one" => Some(0x31), "two" => Some(0x32), "three" => Some(0x33),
        "four" => Some(0x34), "five" => Some(0x35), "six" => Some(0x36), "seven" => Some(0x37),
        "eight" => Some(0x38), "nine" => Some(0x39), "colon" => Some(0x3a),
        "semicolon" => Some(0x3b), "less" => Some(0x3c), "equal" => Some(0x3d),
        "greater" => Some(0x3e), "question" => Some(0x3f), "at" => Some(0x40),
        "bracketleft" => Some(0x5b), "backslash" => Some(0x5c), "bracketright" => Some(0x5d),
        "asciicircum" => Some(0x5e), "underscore" => Some(0x5f), "grave" => Some(0x60),
        "braceleft" => Some(0x7b), "bar" => Some(0x7c), "braceright" => Some(0x7d),
        "asciitilde" => Some(0x7e),
        // Latin-1 & WinAnsi / MacRoman / AGL
        "exclamdown" => Some(0x00A1), "cent" => Some(0x00A2), "sterling" => Some(0x00A3),
        "currency" => Some(0x00A4), "yen" => Some(0x00A5), "brokenbar" => Some(0x00A6),
        "section" => Some(0x00A7), "dieresis" => Some(0x00A8), "copyright" => Some(0x00A9),
        "ordfeminine" => Some(0x00AA), "guillemotleft" => Some(0x00AB), "logicalnot" => Some(0x00AC),
        "registered" => Some(0x00AE), "macron" => Some(0x00AF), "degree" => Some(0x00B0),
        "plusminus" => Some(0x00B1), "twosuperior" => Some(0x00B2), "threesuperior" => Some(0x00B3),
        "acute" => Some(0x00B4), "mu" => Some(0x00B5), "paragraph" => Some(0x00B6),
        "periodcentered" => Some(0x00B7), "cedilla" => Some(0x00B8), "onesuperior" => Some(0x00B9),
        "ordmasculine" => Some(0x00BA), "guillemotright" => Some(0x00BB),
        "onequarter" => Some(0x00BC), "onehalf" => Some(0x00BD), "threequarters" => Some(0x00BE),
        "questiondown" => Some(0x00BF),
        "Agrave" => Some(0x00C0), "Aacute" => Some(0x00C1), "Acircumflex" => Some(0x00C2),
        "Atilde" => Some(0x00C3), "Adieresis" => Some(0x00C4), "Aring" => Some(0x00C5),
        "AE" => Some(0x00C6), "Ccedilla" => Some(0x00C7), "Egrave" => Some(0x00C8),
        "Eacute" => Some(0x00C9), "Ecircumflex" => Some(0x00CA), "Edieresis" => Some(0x00CB),
        "Igrave" => Some(0x00CC), "Iacute" => Some(0x00CD), "Icircumflex" => Some(0x00CE),
        "Idieresis" => Some(0x00CF), "Eth" => Some(0x00D0), "Ntilde" => Some(0x00D1),
        "Ograve" => Some(0x00D2), "Oacute" => Some(0x00D3), "Ocircumflex" => Some(0x00D4),
        "Otilde" => Some(0x00D5), "Odieresis" => Some(0x00D6), "multiply" => Some(0x00D7),
        "Oslash" => Some(0x00D8), "Ugrave" => Some(0x00D9), "Uacute" => Some(0x00DA),
        "Ucircumflex" => Some(0x00DB), "Udieresis" => Some(0x00DC), "Yacute" => Some(0x00DD),
        "Thorn" => Some(0x00DE), "germandbls" => Some(0x00DF),
        "agrave" => Some(0x00E0), "aacute" => Some(0x00E1), "acircumflex" => Some(0x00E2),
        "atilde" => Some(0x00E3), "adieresis" => Some(0x00E4), "aring" => Some(0x00E5),
        "ae" => Some(0x00E6), "ccedilla" => Some(0x00E7), "egrave" => Some(0x00E8),
        "eacute" => Some(0x00E9), "ecircumflex" => Some(0x00EA), "edieresis" => Some(0x00EB),
        "igrave" => Some(0x00EC), "iacute" => Some(0x00ED), "icircumflex" => Some(0x00EE),
        "idieresis" => Some(0x00EF), "eth" => Some(0x00F0), "ntilde" => Some(0x00F1),
        "ograve" => Some(0x00F2), "oacute" => Some(0x00F3), "ocircumflex" => Some(0x00F4),
        "otilde" => Some(0x00F5), "odieresis" => Some(0x00F6), "divide" => Some(0x00F7),
        "oslash" => Some(0x00F8), "ugrave" => Some(0x00F9), "uacute" => Some(0x00FA),
        "ucircumflex" => Some(0x00FB), "udieresis" => Some(0x00FC), "yacute" => Some(0x00FD),
        "thorn" => Some(0x00FE), "ydieresis" => Some(0x00FF),
        "dotlessi" => Some(0x0131), "Lslash" => Some(0x0141), "lslash" => Some(0x0142),
        "OE" => Some(0x0152), "oe" => Some(0x0153), "Scaron" => Some(0x0160),
        "scaron" => Some(0x0161), "Ydieresis" => Some(0x0178), "Zcaron" => Some(0x017D),
        "zcaron" => Some(0x017E), "florin" => Some(0x0192), "circumflex" => Some(0x02C6),
        "caron" => Some(0x02C7), "breve" => Some(0x02D8), "dotaccent" => Some(0x02D9),
        "ring" => Some(0x02DA), "ogonek" => Some(0x02DB), "tilde" => Some(0x02DC),
        "hungarumlaut" => Some(0x02DD),
        "endash" => Some(0x2013), "emdash" => Some(0x2014), "quoteleft" => Some(0x2018),
        "quoteright" => Some(0x2019), "quotesinglbase" => Some(0x201A),
        "quotedblleft" => Some(0x201C), "quotedblright" => Some(0x201D),
        "quotedblbase" => Some(0x201E), "dagger" => Some(0x2020), "daggerdbl" => Some(0x2021),
        "bullet" => Some(0x2022), "ellipsis" => Some(0x2026), "perthousand" => Some(0x2030),
        "guilsinglleft" => Some(0x2039), "guilsinglright" => Some(0x203A),
        "fraction" => Some(0x2044), "Euro" => Some(0x20AC), "trademark" => Some(0x2122),
        "minus" => Some(0x2212), "radical" => Some(0x221A), "infinity" => Some(0x221E),
        "approxequal" => Some(0x2248), "notequal" => Some(0x2260), "lessequal" => Some(0x2264),
        "greaterequal" => Some(0x2265), "lozenge" => Some(0x25CA),
        "fi" => Some(0xFB01), "fl" => Some(0xFB02),
        "Alpha" => Some(0x0391), "Beta" => Some(0x0392), "Gamma" => Some(0x0393),
        "Delta" => Some(0x0394), "Epsilon" => Some(0x0395), "Zeta" => Some(0x0396),
        "Eta" => Some(0x0397), "Theta" => Some(0x0398), "Iota" => Some(0x0399),
        "Kappa" => Some(0x039A), "Lambda" => Some(0x039B), "Mu" => Some(0x039C),
        "Nu" => Some(0x039D), "Xi" => Some(0x039E), "Omicron" => Some(0x039F),
        "Pi" => Some(0x03A0), "Rho" => Some(0x03A1), "Sigma" => Some(0x03A3),
        "Tau" => Some(0x03A4), "Upsilon" => Some(0x03A5), "Phi" => Some(0x03A6),
        "Chi" => Some(0x03A7), "Psi" => Some(0x03A8), "Omega" => Some(0x03A9),
        "alpha" => Some(0x03B1), "beta" => Some(0x03B2), "gamma" => Some(0x03B3),
        "delta" => Some(0x03B4), "epsilon" => Some(0x03B5), "zeta" => Some(0x03B6),
        "eta" => Some(0x03B7), "theta" => Some(0x03B8), "iota" => Some(0x03B9),
        "kappa" => Some(0x03BA), "lambda" => Some(0x03BB), "nu" => Some(0x03BD),
        "xi" => Some(0x03BE), "omicron" => Some(0x03BF), "pi" => Some(0x03C0),
        "rho" => Some(0x03C1), "sigma" => Some(0x03C3), "tau" => Some(0x03C4),
        "upsilon" => Some(0x03C5), "phi" => Some(0x03C6), "chi" => Some(0x03C7),
        "psi" => Some(0x03C8), "omega" => Some(0x03C9),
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
