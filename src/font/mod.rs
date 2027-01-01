// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod cff;
pub mod cjk_predefined;
pub mod cjk_uni_predefined;
pub mod cmap;
pub mod gbk;
pub mod truetype;
pub mod tt_hint;
pub mod type1;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

static NEXT_FONT_UID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_font_uid() -> u64 {
    NEXT_FONT_UID.fetch_add(1, Ordering::Relaxed)
}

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
        char_proc_widths: HashMap<String, f64>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CjkCollection {
    None,
    Japan1,
    Gb1,
    Cns1,
    Korea1,
}

#[inline]
fn ordering_to_collection(ord: &str) -> CjkCollection {
    let key = ord.to_ascii_lowercase();
    if key.contains("japan") {
        CjkCollection::Japan1
    } else if key.contains("gb1") {
        CjkCollection::Gb1
    } else if key.contains("cns1") {
        CjkCollection::Cns1
    } else if key.contains("korea") {
        CjkCollection::Korea1
    } else {
        CjkCollection::None
    }
}

pub struct PdfFont {
    /// Monotonically increasing unique ID for cache keys (immune to pointer-address ABA!).
    pub uid: u64,
    pub program: FontProgram,
    pub is_type0: bool,
    pub cmap: Option<CMap>,
    /// Optional `/ToUnicode` CMap (used for non-embedded Type0/CID system-font fallback).
    pub to_unicode: Option<CMap>,
    /// True when Type0 fell back to a non-embedded system font (CID/code maps via Adobe CID / ToUnicode -> Unicode cmap).
    pub is_system_fallback: bool,
    /// Predefined Adobe CJK collection implied by `/Encoding` (or `CjkCollection::None` for `Identity-H/V` / custom).
    pub cmap_collection: CjkCollection,
    /// Adobe CJK collection declared in `/CIDSystemInfo /Ordering`.
    pub ordering_collection: CjkCollection,
    /// CID -> GID table (None = Identity).
    pub cid_to_gid: Option<Vec<u16>>,
    /// Encoding map for simple fonts: byte code -> glyph name.
    pub code_to_name: [Option<String>; 256],
    /// True when the PDF font dictionary explicitly specified a named `/Encoding` or `/BaseEncoding`.
    pub has_pdf_encoding: bool,
    /// True when `/FontDescriptor /Flags` has bit 3 (`Symbolic`, `0x04`) set (`A2-ALTO-11`).
    pub is_symbolic: bool,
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
    cid_cache_bytes: AtomicUsize,
    /// Flat 4 KB L1D-resident subpixel metrics `(table, max_w_1000, max_h_1000)` for 1-byte simple fonts!
    subpixel_metrics: OnceLock<(Box<[(f32, f32, f32, f32); 256]>, f32, f32)>,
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
        } else if subtype == b"Type1" || subtype == b"MMType1" {
            // ISO 32000-1 §9.6.6.1 (`A2-ALTO-09`): Type 1 / CFF fonts without `/BaseEncoding`
            // start from their built-in encoding or `StandardEncoding` (NOT WinAnsi)!
            default_standard_encoding()
        } else {
            default_winansi_encoding()
        };
        let has_explicit_encoding = fd.dict_get(b"Encoding").is_some();
        let mut has_base_encoding = false;
        let mut diff_codes = [false; 256];
        if let Some(enc_raw) = fd.dict_get(b"Encoding") {
            has_base_encoding = apply_pdf_encoding(doc, enc_raw, &mut code_to_name, &mut diff_codes);
        }

        let last_char_opt = fd
            .dict_get(b"LastChar")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64());
        let widths: Vec<f64> = fd
            .dict_get(b"Widths")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|a| a.iter().map(|o| doc.resolve_f64(o).unwrap_or(0.0)).collect())
            .unwrap_or_default();
        let first_char = fd
            .dict_get(b"FirstChar")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or_else(|| {
                if let Some(lc) = last_char_opt {
                    if !widths.is_empty() {
                        return (lc + 1).saturating_sub(widths.len() as i64);
                    }
                }
                0
            })
            .clamp(0, 255) as usize;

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
        let mut is_symbolic = false;
        let mut desc_bold = false;
        let mut desc_italic = false;
        if let Some(desc_raw) = fd.dict_get(b"FontDescriptor") {
            if let Ok(desc) = doc.resolve(desc_raw) {
                if let Some(mw) = desc.dict_get(b"MissingWidth").and_then(|o| doc.resolve_f64(o)) {
                    missing_w = mw;
                    has_explicit_missing_w = true;
                }
                if let Some(flags) = desc.dict_get(b"Flags").and_then(|o| doc.resolve_i64(o)) {
                    is_symbolic = (flags & 4) != 0;
                    desc_italic |= (flags & 64) != 0;
                    desc_bold |= (flags & (1 << 18)) != 0;
                }
                if let Some(ia) = desc.dict_get(b"ItalicAngle").and_then(|o| doc.resolve_f64(o)) {
                    if ia.abs() >= 1.0 {
                        desc_italic = true;
                    }
                }
                if let Some(fw) = desc.dict_get(b"FontWeight").and_then(|o| doc.resolve_f64(o)) {
                    if fw >= 600.0 {
                        desc_bold = true;
                    }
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

        // Fallback to Standard 14 / core system font if not embedded
        let mut is_system_fallback = false;
        if matches!(program, FontProgram::Empty) {
            if let Some(tt) = load_standard14_font_styled(&base_font, desc_bold, desc_italic) {
                program = FontProgram::TrueType(tt);
                is_system_fallback = true;
            }
            // Per ISO 32000-1 §9.6.6.1 & Poppler/CoreGraphics (`issue7580`): an unembedded
            // non-symbolic simple font without `/Encoding` uses `StandardEncoding`.
            if !has_explicit_encoding
                && !is_symbolic
                && !base_font.eq_ignore_ascii_case("ZapfDingbats")
                && !base_font.eq_ignore_ascii_case("Symbol")
            {
                code_to_name = default_standard_encoding();
            }
        }

        Ok(Self {
            uid: next_font_uid(),
            program,
            is_type0: false,
            cmap: None,
            to_unicode,
            is_system_fallback,
            cmap_collection: CjkCollection::None,
            ordering_collection: CjkCollection::None,
            cid_to_gid: None,
            code_to_name,
            has_pdf_encoding: has_base_encoding,
            is_symbolic,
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
            cid_cache_bytes: AtomicUsize::new(0),
            subpixel_metrics: OnceLock::new(),
        })
    }

    fn parse_type0(doc: &Document, fd: &PdfObj) -> Result<Self> {
        let mut cmap_collection = CjkCollection::None;
        let cmap = match fd.dict_get(b"Encoding") {
            Some(enc_raw) => parse_cmap_obj(doc, enc_raw, &mut cmap_collection, 0),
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

        let ordering_collection = ordering_to_collection(&cid_ordering);
        let mut is_system_fallback = false;
        if matches!(program, FontProgram::Empty) {
            if let Some((fp, sys_fb)) = load_cjk_or_standard_fallback(
                &base_font_name,
                &cid_ordering,
                cmap_collection != CjkCollection::None,
            ) {
                program = fp;
                is_system_fallback = sys_fb;
            }
        }

        Ok(Self {
            uid: next_font_uid(),
            program,
            is_type0: true,
            cmap: Some(cmap),
            to_unicode,
            is_system_fallback,
            cmap_collection,
            ordering_collection,
            cid_to_gid,
            code_to_name: std::array::from_fn(|_| None),
            has_pdf_encoding: false,
            is_symbolic: false,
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
            cid_cache_bytes: AtomicUsize::new(0),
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
                    doc.resolve_f64(&a[0]).unwrap_or(0.001),
                    doc.resolve_f64(&a[1]).unwrap_or(0.0),
                    doc.resolve_f64(&a[2]).unwrap_or(0.0),
                    doc.resolve_f64(&a[3]).unwrap_or(0.001),
                    doc.resolve_f64(&a[4]).unwrap_or(0.0),
                    doc.resolve_f64(&a[5]).unwrap_or(0.0),
                ])
            })
            .unwrap_or(Matrix([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]));

        let mut char_procs = HashMap::new();
        let mut char_proc_widths = HashMap::new();
        if let Some(cp_raw) = fd.dict_get(b"CharProcs") {
            if let Ok(cp_dict) = doc.resolve(cp_raw) {
                if let Some(entries) = cp_dict.as_dict() {
                    for (k, v) in entries {
                        if let Ok(res) = doc.resolve(v) {
                            if let Some(st) = res.as_stream() {
                                let name = String::from_utf8_lossy(k).into_owned();
                                if let Ok(raw_cp) = doc.decode_stream(st, 256 * 1024) {
                                    if let Some(wx) = parse_type3_d0_d1_wx(&raw_cp) {
                                        char_proc_widths.insert(name.clone(), wx);
                                    }
                                }
                                char_procs.insert(name, st.clone());
                            }
                        }
                    }
                }
            }
        }
        let resources = fd
            .dict_get(b"Resources")
            .and_then(|o| doc.resolve(o).ok())
            .unwrap_or_else(|| PdfObj::Dict(crate::pdf::object::PdfDict::empty()));

        let last_char_opt = fd
            .dict_get(b"LastChar")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64());
        let widths: Vec<f64> = fd
            .dict_get(b"Widths")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
            .map(|a| a.iter().map(|o| doc.resolve_f64(o).unwrap_or(0.0)).collect())
            .unwrap_or_default();
        let first_char = fd
            .dict_get(b"FirstChar")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .unwrap_or_else(|| {
                if let Some(lc) = last_char_opt {
                    if !widths.is_empty() {
                        return (lc + 1).saturating_sub(widths.len() as i64);
                    }
                }
                0
            })
            .clamp(0, 255) as usize;

        Ok(Self {
            uid: next_font_uid(),
            program: FontProgram::Type3 {
                font_matrix,
                char_procs,
                char_proc_widths,
                resources,
            },
            is_type0: false,
            cmap: None,
            to_unicode: None,
            is_system_fallback: false,
            cmap_collection: CjkCollection::None,
            ordering_collection: CjkCollection::None,
            cid_to_gid: None,
            code_to_name,
            has_pdf_encoding: t3_has_base,
            is_symbolic: false,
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
            cid_cache_bytes: AtomicUsize::new(0),
            subpixel_metrics: OnceLock::new(),
        })
    }

    #[inline]
    pub fn is_type3(&self) -> bool {
        matches!(self.program, FontProgram::Type3 { .. })
    }

    /// Flat 4 KB L1D-resident `(area_1000, adv_x, cx_g, cy_g)` table + `(max_w_1000, max_h_1000)` for subpixel 1-byte text runs!
    /// Eliminates per-character `OnceLock` loads and struct dereferences on 10M+ subpixel glyphs.
    #[inline]
    pub fn simple_subpixel_metrics_with_max(&self) -> (&[(f32, f32, f32, f32); 256], f32, f32) {
        let (ref arr, mw, mh) = *self.subpixel_metrics.get_or_init(|| {
            let mut arr = Box::new([(0.0f32, 0.0f32, 0.0f32, 0.0f32); 256]);
            let ptr = arr.as_mut_ptr() as usize;
            let band_max: [std::sync::Mutex<(f32, f32)>; 8] =
                std::array::from_fn(|_| std::sync::Mutex::new((0.0, 0.0)));
            crate::pool::parallel_for(8, |band| {
                let start = band * 32;
                let end = start + 32;
                let base = ptr as *mut (f32, f32, f32, f32);
                let mut l_mw = 0.0f32;
                let mut l_mh = 0.0f32;
                for code in start..end {
                    let cg = self.get_simple_cached(code as u8);
                    let cx = (0.5 * (cg.bbox[0] + cg.bbox[2]) + cg.origin_offset.0) as f32;
                    let cy = (0.5 * (cg.bbox[1] + cg.bbox[3]) + cg.origin_offset.1) as f32;
                    if !cg.path.is_empty() {
                        let gw = (cg.bbox[2] - cg.bbox[0]).abs() as f32;
                        let gh = (cg.bbox[3] - cg.bbox[1]).abs() as f32;
                        if gw > l_mw {
                            l_mw = gw;
                        }
                        if gh > l_mh {
                            l_mh = gh;
                        }
                    }
                    unsafe {
                        *base.add(code) = (cg.area_1000 as f32, cg.advance.0 as f32, cx, cy);
                    }
                }
                *band_max[band].lock().unwrap() = (l_mw, l_mh);
            });
            let mut mw = 0.0f32;
            let mut mh = 0.0f32;
            for m in &band_max {
                let (bw, bh) = *m.lock().unwrap();
                mw = mw.max(bw);
                mh = mh.max(bh);
            }
            (arr, mw, mh)
        });
        (arr, mw, mh)
    }

    #[inline]
    pub fn simple_subpixel_metrics(&self) -> &[(f32, f32, f32, f32); 256] {
        self.simple_subpixel_metrics_with_max().0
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
                    if self.is_system_fallback
                        && (gname == Some(".notdef")
                            || (gname.is_none() && self.to_unicode.is_none()))
                    {
                        // Standard-14 / non-embedded fallback: `.notdef` and unencoded control/unused
                        // codes have an empty outline (no TrueType tofu box or raw GID fallback).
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
                        let is_diff = self.diff_codes[code as usize];
                        let gid = if self.is_symbolic && !self.is_system_fallback {
                            // ISO 32000-1 §9.6.6.4: for symbolic TrueType fonts, `(3,0)` Symbol cmap and `(1,0)` Mac cmap
                            // map character codes directly even when a generator also wrote `/Encoding` or `/Differences`
                            // (e.g. Ghostscript/Cairo/Word subsets with `Flags 4`, `post` v3.0, and `(1,0)`/`(3,0)` cmaps).
                            // If `/Differences` names a glyph present in `post` (v2.0) or `(3,1)` Unicode, honor it when
                            // there is no `(3,0)`/`(1,0)` direct mapping, and fall back to `(3,1)` PUA/direct/AGL.
                            tt.gid_for_symbol(code)
                                .or_else(|| tt.gid_for_mac(code))
                                .or_else(|| gname.and_then(|n| tt.gid_for_name(n)))
                                .or_else(|| gname.and_then(|n| parse_gid_glyph_name(n, tt.num_glyphs)))
                                .or_else(|| tt.gid_for_unicode(0xF000 + code as u32))
                                .or_else(|| tt.gid_for_unicode(code as u32))
                                .or_else(|| agl_cp.and_then(|cp| tt.gid_for_unicode(cp)))
                                .or_else(|| {
                                    if (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else if !tt.has_unicode_cmap() {
                            // ISO 32000-1 §9.6.6.4 (`A2-MEDIO-13`): non-symbolic TrueType with (1,0) Mac cmap
                            // maps glyph name -> Mac OS Roman code -> (1,0) cmap; falls back to `post`, `gid` names,
                            // and direct `(3,0)`/`(1,0)` code when `post` is v3.0 (subsetted fonts).
                            let mac_code_opt = if tt.has_mac_cmap() {
                                gname.and_then(macroman_code_for_name)
                            } else {
                                None
                            };
                            mac_code_opt
                                .and_then(|mc| tt.gid_for_mac(mc))
                                .or_else(|| gname.and_then(|n| tt.gid_for_name(n)))
                                .or_else(|| gname.and_then(|n| parse_gid_glyph_name(n, tt.num_glyphs)))
                                .or_else(|| tt.gid_for_symbol(code).or_else(|| tt.gid_for_mac(code)))
                                .or_else(|| {
                                    if !self.is_system_fallback && (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else {
                            // ISO 32000-1 §9.6.6.4 (`A2-ALTO-10`): for non-symbolic TrueType fonts with a (3,1) Unicode cmap,
                            // AGL glyph name -> Unicode cmap takes strict priority over the `post` table!
                            // Also support canonical AGL alternates (`Delta` U+2206/U+0394, `Omega` U+2126/U+03A9, `mu` U+00B5/U+03BC).
                            let alt_uni = |u: u32| -> Option<u16> {
                                tt.gid_for_unicode(u).or_else(|| match u {
                                    0x2206 => tt.gid_for_unicode(0x0394),
                                    0x0394 => tt.gid_for_unicode(0x2206),
                                    0x2126 => tt.gid_for_unicode(0x03A9),
                                    0x03A9 => tt.gid_for_unicode(0x2126),
                                    0x00B5 => tt.gid_for_unicode(0x03BC),
                                    0x03BC => tt.gid_for_unicode(0x00B5),
                                    0x2329 => tt.gid_for_unicode(0x3008),
                                    0x3008 => tt.gid_for_unicode(0x2329),
                                    0x232A => tt.gid_for_unicode(0x3009),
                                    0x3009 => tt.gid_for_unicode(0x232A),
                                    0x2032 => tt.gid_for_unicode(0x02B9),
                                    0x2033 => tt.gid_for_unicode(0x02BA),
                                    _ => None,
                                })
                            };
                            agl_cp
                                .and_then(alt_uni)
                                .or_else(|| gname.and_then(|n| tt.gid_for_name(n)))
                                .or_else(|| {
                                    gname.and_then(|n| {
                                        if agl_cp.is_none() && !self.is_system_fallback {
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
                                            .and_then(alt_uni)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    if is_diff || self.is_system_fallback {
                                        None
                                    } else {
                                        tt.gid_for_unicode(code as u32)
                                    }
                                })
                                .or_else(|| {
                                    if is_diff || self.is_system_fallback {
                                        None
                                    } else {
                                        tt.gid_for_mac(code)
                                    }
                                })
                                .or_else(|| {
                                    if !is_diff && !self.is_system_fallback && (code as usize) < tt.num_glyphs {
                                        Some(code as u16)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        };
                        if self.is_system_fallback && gid == 0 {
                            let adv = pdf_w.or_else(|| tt.advance_width_1000(0)).unwrap_or(250.0);
                            (Path::new(), adv)
                        } else {
                            let path = tt.glyph_outline_1000(gid);
                            let adv = pdf_w.or_else(|| tt.advance_width_1000(gid)).unwrap_or(500.0);
                            (path, adv)
                        }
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

    /// Cached glyph lookup for Type0/CID fonts keyed by CID (memory-bounded at 32 MB per font!).
    pub fn get_cid_cached(&self, cid: u32) -> Arc<CachedGlyph> {
        if let Ok(guard) = self.cid_cache.read() {
            if let Some(g) = guard.get(&cid) {
                return Arc::clone(g);
            }
        }
        let entry = Arc::new(self.build_cid_glyph(cid));
        let est_bytes = entry.path.ops.len().saturating_mul(32).saturating_add(128);
        const MAX_CID_CACHE_BYTES: usize = 32 * 1024 * 1024;
        if est_bytes <= MAX_CID_CACHE_BYTES / 4 {
            if let Ok(mut guard) = self.cid_cache.write() {
                let cur = self.cid_cache_bytes.load(Ordering::Relaxed);
                if guard.len() >= 16_384 || cur.saturating_add(est_bytes) > MAX_CID_CACHE_BYTES {
                    guard.clear();
                    self.cid_cache_bytes.store(0, Ordering::Relaxed);
                }
                if guard.insert(cid, Arc::clone(&entry)).is_none() {
                    self.cid_cache_bytes.fetch_add(est_bytes, Ordering::Relaxed);
                }
            }
        }
        entry
    }

    pub fn is_vertical(&self) -> bool {
        self.cmap.as_ref().map(|c| c.wmode == 1).unwrap_or(false)
    }

    /// Decode a PDF text string into a sequence of renderable glyphs (path or Type3 stream + metrics).
    /// Delegates to `get_cid_fast`/`get_cid_cached` and `get_simple_cached` so all caches and width
    /// fallbacks stay 100% consistent!
    pub fn decode_glyphs(&self, bytes: &[u8]) -> Vec<GlyphRender> {
        let mut out = Vec::new();
        if self.is_type0 {
            let pairs = match &self.cmap {
                Some(cm) => cm.decode_cids(bytes),
                None => bytes.iter().map(|&b| (b as u32, b as u32)).collect(),
            };
            for (_code, cid) in pairs {
                if let Some(cg) = self.get_cid_fast(cid) {
                    out.push(GlyphRender {
                        path: Some(cg.path.clone()),
                        type3_stream: None,
                        advance: cg.advance,
                        origin_offset: cg.origin_offset,
                    });
                } else {
                    let cg = self.get_cid_cached(cid);
                    out.push(GlyphRender {
                        path: Some(cg.path.clone()),
                        type3_stream: None,
                        advance: cg.advance,
                        origin_offset: cg.origin_offset,
                    });
                }
            }
            return out;
        }

        // Simple 1-byte font
        if let FontProgram::Type3 {
            font_matrix,
            char_procs,
            char_proc_widths,
            resources,
        } = &self.program
        {
            for &code in bytes {
                let gname = self.code_to_name[code as usize].as_deref();
                let pdf_w = if (code as usize) >= self.first_char
                    && (code as usize) - self.first_char < self.widths.len()
                {
                    Some(self.widths[(code as usize) - self.first_char])
                } else {
                    None
                };
                let st = gname.and_then(|n| char_procs.get(n)).cloned();
                // Type 3 widths are in glyph space (scaled by font_matrix.0[0] * 1000).
                // `R2-MEDIO-02` (ISO 32000-1 §9.6.5): when `/Widths` omits a code, use `wx` from
                // the CharProc's leading `d0`/`d1` operator (or `0.0`), NEVER `1000.0`!
                let glyph_w = pdf_w
                    .or_else(|| gname.and_then(|n| char_proc_widths.get(n).copied()))
                    .unwrap_or(0.0);
                let adv = glyph_w * font_matrix.0[0] * 1000.0;
                out.push(GlyphRender {
                    path: None,
                    type3_stream: st.map(|s| (s, *font_matrix, resources.clone())),
                    advance: (adv, 0.0),
                    origin_offset: (0.0, 0.0),
                });
            }
            return out;
        }

        for &code in bytes {
            let cg = self.get_simple_cached(code);
            let path = if matches!(self.program, FontProgram::Empty) {
                None
            } else {
                Some(cg.path.clone())
            };
            out.push(GlyphRender {
                path,
                type3_stream: None,
                advance: cg.advance,
                origin_offset: cg.origin_offset,
            });
        }
        out
    }

    #[inline]
    fn cid_width(&self, cid: u32) -> f64 {
        self.cid_widths.get(&cid).copied().unwrap_or(self.default_w)
    }

    fn resolve_cid_to_gid(&self, cid: u32) -> u16 {
        if self.is_system_fallback {
            // If the system fallback is a native Adobe-Japan1 CID-keyed OpenType-CFF font (e.g. macOS
            // Hiragino, `ROS = Adobe-Japan1`) and `cid` is an Adobe-Japan1 CID (`UniJIS-*`, `90ms-RKSJ-*`,
            // `EUC-*`, or `/Identity-H` with `/Ordering (Japan1)` and no `/ToUnicode`), resolve directly
            // via `cff.gid_for_cid(cid)` to preserve halfwidth/proportional/variant Japan1 CIDs (`noembed-identity-2`),
            // while pan-CJK `Adobe-Identity` fallback fonts (Linux Noto CJK) resolve via `adobe_cid_to_unicode`!
            let is_native_jp_cid = self.cmap_collection == CjkCollection::Japan1
                || (self.cmap_collection == CjkCollection::None
                    && self.to_unicode.is_none()
                    && self.ordering_collection == CjkCollection::Japan1);
            if is_native_jp_cid {
                if let FontProgram::OpenTypeCff(_, cff) = &self.program {
                    if cff.is_cid && cff.is_adobe_japan1 {
                        let g = cff.gid_for_cid(cid);
                        if g != 0 || cid == 0 {
                            return g as u16;
                        }
                    }
                }
            }
            let tt_opt = match &self.program {
                FontProgram::TrueType(tt) => Some(tt),
                FontProgram::OpenTypeCff(tt, _) => Some(tt),
                _ => None,
            };
            if let Some(tt) = tt_opt {
                let uni = if self.cmap_collection != CjkCollection::None {
                    cjk_uni_predefined::adobe_cid_to_unicode(self.cmap_collection, cid)
                        .or_else(|| {
                            if self.cmap_collection == CjkCollection::Gb1 {
                                cjk_predefined::adobe_gb1_cid_to_gbk(cid)
                                    .and_then(|g| g.pipe_gbk())
                            } else {
                                None
                            }
                        })
                        .or_else(|| self.to_unicode.as_ref().and_then(|tu| tu.map_code(cid)))
                        .unwrap_or(cid)
                } else {
                    self.to_unicode
                        .as_ref()
                        .and_then(|tu| tu.map_code(cid))
                        .or_else(|| {
                            cjk_uni_predefined::adobe_cid_to_unicode(self.ordering_collection, cid)
                        })
                        .unwrap_or(cid)
                };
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
            return Some((FontProgram::OpenTypeCff(tt, cff), true));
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
    load_standard14_font_styled(base_font, false, false)
}

fn load_standard14_font_styled(
    base_font: &str,
    bold_hint: bool,
    italic_hint: bool,
) -> Option<Arc<TrueTypeFont>> {
    static CACHE: OnceLock<std::sync::Mutex<HashMap<(String, bool, bool), Option<Arc<TrueTypeFont>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let key = base_font.to_ascii_lowercase();
    let bold = bold_hint || key.contains("bold") || key.contains("black") || key.contains("heavy");
    let italic = italic_hint || key.contains("oblique") || key.contains("italic");
    let cache_key = (key.clone(), bold, italic);
    if let Ok(guard) = cache.lock() {
        if let Some(v) = guard.get(&cache_key) {
            return v.clone();
        }
    }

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
    } else if key.contains("impact") || (key.contains("arial") && key.contains("black")) {
        if key.contains("impact") {
            &[
                "/System/Library/Fonts/Supplemental/Impact.ttf",
                "/System/Library/Fonts/Supplemental/Arial Black.ttf",
                "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "C:\\Windows\\Fonts\\impact.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Arial Black.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "C:\\Windows\\Fonts\\ariblk.ttf",
            ]
        }
    } else if narrow && !key.contains("courier") && !key.contains("times") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-BoldItalic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow Italic.ttf",
                "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        }
    } else if key.contains("couriernew") || key.contains("courier new") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf",
                "/System/Library/Fonts/Courier.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
                "C:\\Windows\\Fonts\\courbi.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
                "/System/Library/Fonts/Courier.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "C:\\Windows\\Fonts\\courbd.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
                "/System/Library/Fonts/Courier.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
                "C:\\Windows\\Fonts\\couri.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Courier New.ttf",
                "/System/Library/Fonts/Courier.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "C:\\Windows\\Fonts\\cour.ttf",
            ]
        }
    } else if key.contains("courier") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Courier.ttc",
                "/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
                "/usr/share/fonts/liberation-mono/LiberationMono-BoldItalic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
                "/usr/share/fonts/truetype/freefont/FreeMonoBoldOblique.ttf",
                "C:\\Windows\\Fonts\\courbi.ttf",
            ]
        } else if bold {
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
        } else if italic {
            &[
                "/System/Library/Fonts/Courier.ttc",
                "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
                "/usr/share/fonts/liberation-mono/LiberationMono-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
                "/usr/share/fonts/truetype/freefont/FreeMonoOblique.ttf",
                "C:\\Windows\\Fonts\\couri.ttf",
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
    } else if key.contains("georgia") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                "C:\\Windows\\Fonts\\georgiab.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "C:\\Windows\\Fonts\\georgiab.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                "C:\\Windows\\Fonts\\georgiai.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/System/Library/Fonts/Times.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "C:\\Windows\\Fonts\\georgia.ttf",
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
        if bold && italic {
            &[
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                "/usr/share/fonts/liberation-serif/LiberationSerif-BoldItalic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
                "C:\\Windows\\Fonts\\timesbi.ttf",
            ]
        } else if bold {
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
        } else if italic {
            &[
                "/System/Library/Fonts/Times.ttc",
                "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/liberation-serif/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
                "C:\\Windows\\Fonts\\timesi.ttf",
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
    } else if key.contains("verdana") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Verdana Bold Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
                "C:\\Windows\\Fonts\\verdanaz.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:\\Windows\\Fonts\\verdanab.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Verdana Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                "C:\\Windows\\Fonts\\verdanai.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Verdana.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:\\Windows\\Fonts\\verdana.ttf",
            ]
        }
    } else if key.contains("trebuchet") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Trebuchet MS Bold Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Trebuchet MS Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            ]
        } else {
            &[
                "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        }
    } else if key.contains("arial") {
        if bold && italic {
            &[
                "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
                "C:\\Windows\\Fonts\\arialbi.ttf",
            ]
        } else if bold {
            &[
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:\\Windows\\Fonts\\arialbd.ttf",
            ]
        } else if italic {
            &[
                "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                "C:\\Windows\\Fonts\\ariali.ttf",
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
    } else if bold && italic {
        // Helvetica-BoldOblique / sans-serif bold italic
        &[
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf",
            "C:\\Windows\\Fonts\\arialbi.ttf",
        ]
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
    } else if italic {
        // Helvetica-Oblique / sans-serif italic
        &[
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansOblique.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf",
            "C:\\Windows\\Fonts\\ariali.ttf",
        ]
    } else {
        // Helvetica / sans-serif default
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
        guard.insert(cache_key, loaded.clone());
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
            return true;
        } else if name == b"WinAnsiEncoding" {
            *map = default_winansi_encoding();
            return true;
        } else if name == b"StandardEncoding" {
            *map = default_standard_encoding();
            return true;
        } else if name == b"MacExpertEncoding" {
            *map = default_macexpert_encoding();
            return true;
        }
        // Unrecognized encoding name (e.g. `/Encoding /NULL` in `bug859204.pdf`):
        // preserve the font's built-in encoding instead of clobbering it!
        return false;
    }
    let mut has_base = false;
    if let Some(base_name) = enc
        .dict_get(b"BaseEncoding")
        .and_then(|o| doc.resolve(o).ok())
        .and_then(|o| o.as_name().map(|s| s.to_vec()))
    {
        if base_name == b"MacRomanEncoding" {
            *map = default_macroman_encoding();
            has_base = true;
        } else if base_name == b"WinAnsiEncoding" {
            *map = default_winansi_encoding();
            has_base = true;
        } else if base_name == b"StandardEncoding" {
            *map = default_standard_encoding();
            has_base = true;
        } else if base_name == b"MacExpertEncoding" {
            *map = default_macexpert_encoding();
            has_base = true;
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

trait PipeGbk {
    fn pipe_gbk(self) -> Option<u32>;
}
impl PipeGbk for u32 {
    #[inline]
    fn pipe_gbk(self) -> Option<u32> {
        gbk::gbk_to_unicode(self)
    }
}

#[inline]
fn is_gbk_predefined_cmap(name: &str) -> bool {
    name.starts_with("GBK")
        || name.starts_with("GB-")
        || name.starts_with("GBpc-")
        || name.starts_with("GBT")
}

fn parse_predefined_cmap_name(name: &str, cmap_collection: &mut CjkCollection) -> CMap {
    let vertical = name.ends_with("-V") || name == "V";
    let is_ucs2 = name.contains("UCS2");
    let is_utf32 = name.contains("UTF32");
    let is_utf8 = name.contains("UTF8");
    if name.starts_with("UniJIS-UCS2-HW-") {
        *cmap_collection = CjkCollection::Japan1;
        return CMap::from_adobe_uni(
            vertical,
            true,
            false,
            false,
            cjk_uni_predefined::UNIJIS_UTF16_H_2B,
            &[],
            cjk_predefined::UNIJIS_UCS2_HW_DIFF_2B,
            cjk_predefined::UNIJIS_UCS2_HW_V_2B,
        );
    }
    if name.starts_with("UniJIS2004-") || name.starts_with("UniJISX02132004-") {
        *cmap_collection = CjkCollection::Japan1;
        return CMap::from_adobe_uni(
            vertical,
            is_ucs2,
            is_utf32,
            is_utf8,
            cjk_uni_predefined::UNIJIS_UTF16_H_2B,
            cjk_uni_predefined::UNIJIS_UTF16_H_4B,
            cjk_uni_predefined::UNIJIS2004_DIFF_2B,
            cjk_uni_predefined::UNIJIS2004_V_2B,
        );
    }
    if name.starts_with("UniJIS-") || name.starts_with("UniJISX0213-") {
        *cmap_collection = CjkCollection::Japan1;
        return CMap::from_adobe_uni(
            vertical,
            is_ucs2,
            is_utf32,
            is_utf8,
            cjk_uni_predefined::UNIJIS_UTF16_H_2B,
            cjk_uni_predefined::UNIJIS_UTF16_H_4B,
            &[],
            cjk_uni_predefined::UNIJIS_UTF16_V_2B,
        );
    }
    if name.starts_with("UniGB-") {
        *cmap_collection = CjkCollection::Gb1;
        return CMap::from_adobe_uni(
            vertical,
            is_ucs2,
            is_utf32,
            is_utf8,
            cjk_uni_predefined::UNIGB_UTF16_H_2B,
            cjk_uni_predefined::UNIGB_UTF16_H_4B,
            &[],
            cjk_uni_predefined::UNIGB_UTF16_V_2B,
        );
    }
    if name.starts_with("UniCNS-") {
        *cmap_collection = CjkCollection::Cns1;
        return CMap::from_adobe_uni(
            vertical,
            is_ucs2,
            is_utf32,
            is_utf8,
            cjk_uni_predefined::UNICNS_UTF16_H_2B,
            cjk_uni_predefined::UNICNS_UTF16_H_4B,
            &[],
            cjk_uni_predefined::UNICNS_UTF16_V_2B,
        );
    }
    if name.starts_with("UniKS-") {
        *cmap_collection = CjkCollection::Korea1;
        return CMap::from_adobe_uni(
            vertical,
            is_ucs2,
            is_utf32,
            is_utf8,
            cjk_uni_predefined::UNIKS_UTF16_H_2B,
            &[],
            &[],
            cjk_uni_predefined::UNIKS_UTF16_V_2B,
        );
    }

    // Complete ISO 32000-1 §9.7.5.2 Table 118 non-Unicode predefined Adobe CJK CMaps
    if name.starts_with("83pv-RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_83PV, false)
    } else if name.starts_with("90msp-RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_90MSP, vertical)
    } else if name.starts_with("90pv-RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_90PV, vertical)
    } else if name.starts_with("Add-RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_ADD, vertical)
    } else if name.starts_with("Ext-RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_EXT, vertical)
    } else if name.contains("RKSJ") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::RKSJ_90MS, vertical)
    } else if name.starts_with("EUC-") {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::EUC_JP, vertical)
    } else if name == "H" || name == "V" {
        *cmap_collection = CjkCollection::Japan1;
        cjk_predefined::build_from_spec(&cjk_predefined::JIS_7, vertical)
    } else if name.starts_with("GB-EUC") || name == "GB-H" || name == "GB-V" {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GB_EUC, vertical)
    } else if name.starts_with("GBpc-EUC") {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GBPC_EUC, vertical)
    } else if name.starts_with("GBKp-EUC") {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GBKP_EUC, vertical)
    } else if name.starts_with("GBK2K") {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GBK2K, vertical)
    } else if name.starts_with("GBT") {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GBT_EUC, vertical)
    } else if is_gbk_predefined_cmap(name) {
        *cmap_collection = CjkCollection::Gb1;
        cjk_predefined::build_from_spec(&cjk_predefined::GBK_EUC, vertical)
    } else if name.starts_with("B5pc") {
        *cmap_collection = CjkCollection::Cns1;
        cjk_predefined::build_from_spec(&cjk_predefined::B5PC, vertical)
    } else if name.starts_with("B5-") {
        *cmap_collection = CjkCollection::Cns1;
        cjk_predefined::build_from_spec(&cjk_predefined::B5_STD, vertical)
    } else if name.starts_with("HKscs") {
        *cmap_collection = CjkCollection::Cns1;
        cjk_predefined::build_from_spec(&cjk_predefined::HKSCS_B5, vertical)
    } else if name.starts_with("ETenms") {
        *cmap_collection = CjkCollection::Cns1;
        cjk_predefined::build_from_spec(&cjk_predefined::ETENMS_B5, vertical)
    } else if name.starts_with("CNS-EUC") || name.starts_with("CNS1-") || name.starts_with("CNS2-") {
        *cmap_collection = CjkCollection::Cns1;
        if vertical {
            cjk_predefined::build_from_spec(&cjk_predefined::CNS_EUC_V_TAB, true)
        } else {
            cjk_predefined::build_from_spec(&cjk_predefined::CNS_EUC_H_TAB, false)
        }
    } else if name.starts_with("ETen") || name.starts_with("CNS-") {
        *cmap_collection = CjkCollection::Cns1;
        cjk_predefined::build_from_spec(&cjk_predefined::ETEN_B5, vertical)
    } else if name.starts_with("KSCms-UHC-HW") {
        *cmap_collection = CjkCollection::Korea1;
        cjk_predefined::build_from_spec(&cjk_predefined::KSCMS_UHC_HW, vertical)
    } else if name.starts_with("KSCms-UHC") {
        *cmap_collection = CjkCollection::Korea1;
        cjk_predefined::build_from_spec(&cjk_predefined::KSCMS_UHC, vertical)
    } else if name.starts_with("KSCpc-EUC") {
        *cmap_collection = CjkCollection::Korea1;
        cjk_predefined::build_from_spec(&cjk_predefined::KSCPC_EUC, vertical)
    } else if name.starts_with("KSC") {
        *cmap_collection = CjkCollection::Korea1;
        cjk_predefined::build_from_spec(&cjk_predefined::KSC_EUC, vertical)
    } else if vertical {
        CMap::identity_v()
    } else {
        CMap::identity_h()
    }
}

fn parse_cmap_obj(
    doc: &Document,
    enc_raw: &PdfObj,
    cmap_collection: &mut CjkCollection,
    depth: usize,
) -> CMap {
    let mut visited = std::collections::HashSet::new();
    let mut cm = parse_cmap_obj_inner(doc, enc_raw, cmap_collection, depth, &mut visited);
    if cm.codespaces.is_empty() {
        cm.codespaces.push(crate::font::cmap::CodeSpaceRange {
            len: 2,
            lo: 0,
            hi: 0xffff,
        });
        cm.finalize_ranges();
    }
    cm
}

fn parse_cmap_obj_inner(
    doc: &Document,
    enc_raw: &PdfObj,
    cmap_collection: &mut CjkCollection,
    depth: usize,
    visited: &mut std::collections::HashSet<u32>,
) -> CMap {
    if depth >= 256 {
        return CMap::default();
    }
    if let Some((obj_num, _)) = enc_raw.as_ref() {
        if !visited.insert(obj_num) {
            return CMap::default();
        }
    }
    let enc_obj = doc.resolve(enc_raw).unwrap_or(PdfObj::Null);
    let res = match enc_obj {
        PdfObj::Name(ref n) if n == b"Identity-V" => CMap::identity_v(),
        PdfObj::Name(ref n) => {
            let s = String::from_utf8_lossy(n);
            parse_predefined_cmap_name(&s, cmap_collection)
        }
        PdfObj::Stream(ref st) => {
            let raw = doc.decode_stream(st, 16 * 1024 * 1024).unwrap_or_default();
            let mut cm = CMap::parse(&raw);
            if let Some(wm) = dict_get(&st.dict, b"WMode").and_then(|o| doc.resolve_i64(o)) {
                cm.wmode = wm.clamp(0, 1) as u8;
                cm.has_explicit_wmode = true;
            }
            if let Some(use_obj) = dict_get(&st.dict, b"UseCMap") {
                let base = parse_cmap_obj_inner(doc, use_obj, cmap_collection, depth + 1, visited);
                cm.merge_base(base);
            } else if let Some(ref base_name) = cm.use_cmap.clone() {
                let base = parse_predefined_cmap_name(base_name, cmap_collection);
                cm.merge_base(base);
            }
            cm
        }
        _ => {
            if depth == 0 {
                CMap::identity_h()
            } else {
                CMap::default()
            }
        }
    };
    if let Some((obj_num, _)) = enc_raw.as_ref() {
        visited.remove(&obj_num);
    }
    res
}

fn parse_cid_widths(doc: &Document, obj: &PdfObj, out: &mut HashMap<u32, f64>) {
    const MAX_CID_ENTRIES: usize = 1_048_576;
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    let mut budget = MAX_CID_ENTRIES;
    while i + 1 < arr.len() && budget > 0 {
        let Some(c_first_i) = doc.resolve(&arr[i]).ok().and_then(|o| o.as_i64()) else {
            i += 1;
            continue;
        };
        let next = doc.resolve(&arr[i + 1]).unwrap_or(PdfObj::Null);
        if let Some(sub) = next.as_array() {
            if (0..=65535).contains(&c_first_i) {
                let c_first = c_first_i as u32;
                for (k, w) in sub.iter().enumerate() {
                    if budget == 0 {
                        break;
                    }
                    let cid = c_first.saturating_add(k as u32);
                    if cid > 65535 {
                        break;
                    }
                    if let Some(wv) = doc.resolve_f64(w) {
                        out.insert(cid, wv);
                        budget -= 1;
                    }
                }
            }
            i += 2;
        } else if i + 2 < arr.len() {
            let c_last_i = next.as_i64().unwrap_or(c_first_i);
            let wv = doc.resolve_f64(&arr[i + 2]).unwrap_or(1000.0);
            if c_first_i <= 65535 && c_last_i >= 0 && c_last_i >= c_first_i {
                let lo = c_first_i.clamp(0, 65535) as u32;
                let hi = c_last_i.clamp(0, 65535) as u32;
                let count = hi.saturating_sub(lo).min(budget.saturating_sub(1) as u32);
                for k in 0..=count {
                    out.insert(lo + k, wv);
                }
                budget = budget.saturating_sub(count as usize + 1);
            }
            i += 3;
        } else {
            break;
        }
    }
}

fn parse_cid_w2(doc: &Document, obj: &PdfObj, out: &mut HashMap<u32, (f64, f64, f64)>) {
    const MAX_CID_ENTRIES: usize = 131_072;
    let Some(arr) = obj.as_array() else { return };
    let mut i = 0;
    let mut budget = MAX_CID_ENTRIES;
    while i + 1 < arr.len() && budget > 0 {
        let Some(c_first_i) = doc.resolve(&arr[i]).ok().and_then(|o| o.as_i64()) else {
            i += 1;
            continue;
        };
        let next = doc.resolve(&arr[i + 1]).unwrap_or(PdfObj::Null);
        if let Some(sub) = next.as_array() {
            if (0..=65535).contains(&c_first_i) {
                let c_first = c_first_i as u32;
                let mut k = 0;
                while k + 2 < sub.len() && budget > 0 {
                    let cid = c_first.saturating_add((k / 3) as u32);
                    if cid > 65535 {
                        break;
                    }
                    let w1y = doc.resolve_f64(&sub[k]).unwrap_or(-1000.0);
                    let vx = doc.resolve_f64(&sub[k + 1]).unwrap_or(500.0);
                    let vy = doc.resolve_f64(&sub[k + 2]).unwrap_or(880.0);
                    out.insert(cid, (w1y, vx, vy));
                    budget -= 1;
                    k += 3;
                }
            }
            i += 2;
        } else if i + 4 < arr.len() {
            let c_last_i = next.as_i64().unwrap_or(c_first_i);
            let w1y = doc.resolve_f64(&arr[i + 2]).unwrap_or(-1000.0);
            let vx = doc.resolve_f64(&arr[i + 3]).unwrap_or(500.0);
            let vy = doc.resolve_f64(&arr[i + 4]).unwrap_or(880.0);
            if c_first_i <= 65535 && c_last_i >= 0 && c_last_i >= c_first_i {
                let lo = c_first_i.clamp(0, 65535) as u32;
                let hi = c_last_i.clamp(0, 65535) as u32;
                let count = hi.saturating_sub(lo).min(budget.saturating_sub(1) as u32);
                for k in 0..=count {
                    out.insert(lo + k, (w1y, vx, vy));
                }
                budget = budget.saturating_sub(count as usize + 1);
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

fn macroman_code_for_name(name: &str) -> Option<u8> {
    let enc = default_macroman_encoding();
    for (i, slot) in enc.iter().enumerate() {
        if slot.as_deref() == Some(name) {
            return Some(i as u8);
        }
    }
    None
}

/// ISO 32000-1 Annex D.4 `MacExpertEncoding` (`A2-MEDIO-14`).
fn default_macexpert_encoding() -> [Option<String>; 256] {
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    let entries: &[(u8, &str)] = &[
        (32, "space"), (33, "exclamsmall"), (34, "Hungarumlautsmall"), (35, "centoldstyle"),
        (36, "dollaroldstyle"), (37, "dollarsuperior"), (38, "ampersandsmall"), (39, "Acutesmall"),
        (40, "parenleftsuperior"), (41, "parenrightsuperior"), (42, "twodotenleader"),
        (43, "onedotenleader"), (44, "comma"), (45, "hyphen"), (46, "period"), (47, "fraction"),
        (48, "zerooldstyle"), (49, "oneoldstyle"), (50, "twooldstyle"), (51, "threeoldstyle"),
        (52, "fouroldstyle"), (53, "fiveoldstyle"), (54, "sixoldstyle"), (55, "sevenoldstyle"),
        (56, "eightoldstyle"), (57, "nineoldstyle"), (58, "colon"), (59, "semicolon"),
        (61, "threequartersemdash"), (63, "questionsmall"), (68, "Ethsmall"), (71, "onequarter"),
        (72, "onehalf"), (73, "threequarters"), (74, "oneeighth"), (75, "threeeighths"),
        (76, "fiveeighths"), (77, "seveneighths"), (78, "onethird"), (79, "twothirds"),
        (86, "ff"), (87, "fi"), (88, "fl"), (89, "ffi"), (90, "ffl"), (91, "parenleftinferior"),
        (93, "parenrightinferior"), (94, "Circumflexsmall"), (95, "hypheninferior"),
        (96, "Gravesmall"), (97, "Asmall"), (98, "Bsmall"), (99, "Csmall"), (100, "Dsmall"),
        (101, "Esmall"), (102, "Fsmall"), (103, "Gsmall"), (104, "Hsmall"), (105, "Ismall"),
        (106, "Jsmall"), (107, "Ksmall"), (108, "Lsmall"), (109, "Msmall"), (110, "Nsmall"),
        (111, "Osmall"), (112, "Psmall"), (113, "Qsmall"), (114, "Rsmall"), (115, "Ssmall"),
        (116, "Tsmall"), (117, "Usmall"), (118, "Vsmall"), (119, "Wsmall"), (120, "Xsmall"),
        (121, "Ysmall"), (122, "Zsmall"), (123, "colonmonetary"), (124, "onefitted"),
        (125, "rupiah"), (126, "Tildesmall"),
    ];
    for &(c, n) in entries {
        enc[c as usize] = Some(n.to_string());
    }
    enc
}

/// Parse leading `wx wy d0` or `wx wy llx lly urx ury d1` horizontal advance `wx` from a Type 3 CharProc (`R2-MEDIO-02`).
fn parse_type3_d0_d1_wx(bytes: &[u8]) -> Option<f64> {
    let mut lex = crate::pdf::lexer::Lexer::new(bytes, 0);
    let mut nums = [0.0f64; 8];
    let mut n = 0usize;
    for _ in 0..32 {
        lex.skip_ws_and_comments();
        let b = lex.peek()?;
        if matches!(b, b'/' | b'(' | b'<' | b'[') {
            return None;
        }
        let w = lex.read_word();
        if w.is_empty() {
            break;
        }
        if w == b"d0" && n >= 2 {
            return Some(nums[n - 2]);
        }
        if w == b"d1" && n >= 6 {
            return Some(nums[n - 6]);
        }
        if let Some(v) = crate::pdf::lexer::parse_f64_pdf(w) {
            if n < nums.len() {
                nums[n] = v;
                n += 1;
            }
        } else {
            return None;
        }
    }
    None
}

fn default_zapf_encoding() -> [Option<String>; 256] {
    // Complete ISO 32000-1 Annex D.6 ZapfDingbats encoding (exact Unicode codepoints).
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    enc[0x20] = Some("space".to_string());
    const ZAPF_MAP: &[(u8, u16)] = &[
        (33, 0x2701), (34, 0x2702), (35, 0x2703), (36, 0x2704), (37, 0x260E), (38, 0x2706),
        (39, 0x2707), (40, 0x2708), (41, 0x2709), (42, 0x261B), (43, 0x261E), (44, 0x270C),
        (45, 0x270D), (46, 0x270E), (47, 0x270F), (48, 0x2710), (49, 0x2711), (50, 0x2712),
        (51, 0x2713), (52, 0x2714), (53, 0x2715), (54, 0x2716), (55, 0x2717), (56, 0x2718),
        (57, 0x2719), (58, 0x271A), (59, 0x271B), (60, 0x271C), (61, 0x271D), (62, 0x271E),
        (63, 0x271F), (64, 0x2720), (65, 0x2721), (66, 0x2722), (67, 0x2723), (68, 0x2724),
        (69, 0x2725), (70, 0x2726), (71, 0x2727), (72, 0x2605), (73, 0x2729), (74, 0x272A),
        (75, 0x272B), (76, 0x272C), (77, 0x272D), (78, 0x272E), (79, 0x272F), (80, 0x2730),
        (81, 0x2731), (82, 0x2732), (83, 0x2733), (84, 0x2734), (85, 0x2735), (86, 0x2736),
        (87, 0x2737), (88, 0x2738), (89, 0x2739), (90, 0x273A), (91, 0x273B), (92, 0x273C),
        (93, 0x273D), (94, 0x273E), (95, 0x273F), (96, 0x2740), (97, 0x2741), (98, 0x2742),
        (99, 0x2743), (100, 0x2744), (101, 0x2745), (102, 0x2746), (103, 0x2747), (104, 0x2748),
        (105, 0x2749), (106, 0x274A), (107, 0x274B), (108, 0x25CF), (109, 0x274D), (110, 0x25A0),
        (111, 0x274F), (112, 0x2750), (113, 0x2751), (114, 0x2752), (115, 0x25B2), (116, 0x25BC),
        (117, 0x25C6), (118, 0x2756), (119, 0x25D7), (120, 0x2758), (121, 0x2759), (122, 0x275A),
        (123, 0x275B), (124, 0x275C), (125, 0x275D), (126, 0x275E),
        (128, 0x2768), (129, 0x2769), (130, 0x276A), (131, 0x276B), (132, 0x276C), (133, 0x276D),
        (134, 0x276E), (135, 0x276F), (136, 0x2770), (137, 0x2771), (138, 0x2772), (139, 0x2773),
        (140, 0x2774), (141, 0x2775),
        (161, 0x2761), (162, 0x2762), (163, 0x2763), (164, 0x2764), (165, 0x2765), (166, 0x2766),
        (167, 0x2767), (168, 0x2663), (169, 0x2666), (170, 0x2665), (171, 0x2660), (172, 0x2460),
        (173, 0x2461), (174, 0x2462), (175, 0x2463), (176, 0x2464), (177, 0x2465), (178, 0x2466),
        (179, 0x2467), (180, 0x2468), (181, 0x2469), (182, 0x2776), (183, 0x2777), (184, 0x2778),
        (185, 0x2779), (186, 0x277A), (187, 0x277B), (188, 0x277C), (189, 0x277D), (190, 0x277E),
        (191, 0x277F), (192, 0x2780), (193, 0x2781), (194, 0x2782), (195, 0x2783), (196, 0x2784),
        (197, 0x2785), (198, 0x2786), (199, 0x2787), (200, 0x2788), (201, 0x2789), (202, 0x278A),
        (203, 0x278B), (204, 0x278C), (205, 0x278D), (206, 0x278E), (207, 0x278F), (208, 0x2790),
        (209, 0x2791), (210, 0x2792), (211, 0x2793), (212, 0x2794), (213, 0x2192), (214, 0x2194),
        (215, 0x2195), (216, 0x2798), (217, 0x2799), (218, 0x279A), (219, 0x279B), (220, 0x279C),
        (221, 0x279D), (222, 0x279E), (223, 0x279F), (224, 0x27A0), (225, 0x27A1), (226, 0x27A2),
        (227, 0x27A3), (228, 0x27A4), (229, 0x27A5), (230, 0x27A6), (231, 0x27A7), (232, 0x27A8),
        (233, 0x27A9), (234, 0x27AA), (235, 0x27AB), (236, 0x27AC), (237, 0x27AD), (238, 0x27AE),
        (239, 0x27AF), (241, 0x27B1), (242, 0x27B2), (243, 0x27B3), (244, 0x27B4), (245, 0x27B5),
        (246, 0x27B6), (247, 0x27B7), (248, 0x27B8), (249, 0x27B9), (250, 0x27BA), (251, 0x27BB),
        (252, 0x27BC), (253, 0x27BD), (254, 0x27BE),
    ];
    for &(c, u) in ZAPF_MAP {
        enc[c as usize] = Some(format!("uni{:04X}", u));
    }
    enc
}

fn default_symbol_encoding() -> [Option<String>; 256] {
    // Complete ISO 32000-1 Annex D.5 SymbolSetEncoding (undefined slots stay `None`, never WinAnsi!).
    let mut enc: [Option<String>; 256] = std::array::from_fn(|_| None);
    enc[0x20] = Some("space".to_string());
    const SYM_MAP: &[(u8, u16)] = &[
        (33, 0x0021), (34, 0x2200), (35, 0x0023), (36, 0x2203), (37, 0x0025), (38, 0x0026),
        (39, 0x220D), (40, 0x0028), (41, 0x0029), (42, 0x2217), (43, 0x002B), (44, 0x002C),
        (45, 0x2212), (46, 0x002E), (47, 0x002F), (48, 0x0030), (49, 0x0031), (50, 0x0032),
        (51, 0x0033), (52, 0x0034), (53, 0x0035), (54, 0x0036), (55, 0x0037), (56, 0x0038),
        (57, 0x0039), (58, 0x003A), (59, 0x003B), (60, 0x003C), (61, 0x003D), (62, 0x003E),
        (63, 0x003F), (64, 0x2245), (65, 0x0391), (66, 0x0392), (67, 0x03A7), (68, 0x0394),
        (69, 0x0395), (70, 0x03A6), (71, 0x0393), (72, 0x0397), (73, 0x0399), (74, 0x03D1),
        (75, 0x039A), (76, 0x039B), (77, 0x039C), (78, 0x039D), (79, 0x039F), (80, 0x03A0),
        (81, 0x0398), (82, 0x03A1), (83, 0x03A3), (84, 0x03A4), (85, 0x03A5), (86, 0x03C2),
        (87, 0x03A9), (88, 0x039E), (89, 0x03A8), (90, 0x0396), (91, 0x005B), (92, 0x2234),
        (93, 0x005D), (94, 0x22A5), (95, 0x005F), (96, 0xF8E5), (97, 0x03B1), (98, 0x03B2),
        (99, 0x03C7), (100, 0x03B4), (101, 0x03B5), (102, 0x03C6), (103, 0x03B3), (104, 0x03B7),
        (105, 0x03B9), (106, 0x03D5), (107, 0x03BA), (108, 0x03BB), (109, 0x03BC), (110, 0x03BD),
        (111, 0x03BF), (112, 0x03C0), (113, 0x03B8), (114, 0x03C1), (115, 0x03C3), (116, 0x03C4),
        (117, 0x03C5), (118, 0x03D6), (119, 0x03C9), (120, 0x03BE), (121, 0x03C8), (122, 0x03B6),
        (123, 0x007B), (124, 0x007C), (125, 0x007D), (126, 0x223C),
        (160, 0x20AC), (161, 0x03D2), (162, 0x2032), (163, 0x2264), (164, 0x2044), (165, 0x221E),
        (166, 0x0192), (167, 0x2663), (168, 0x2666), (169, 0x2665), (170, 0x2660), (171, 0x2194),
        (172, 0x2190), (173, 0x2191), (174, 0x2192), (175, 0x2193), (176, 0x00B0), (177, 0x00B1),
        (178, 0x2033), (179, 0x2265), (180, 0x00D7), (181, 0x221D), (182, 0x2202), (183, 0x2022),
        (184, 0x00F7), (185, 0x2260), (186, 0x2261), (187, 0x2248), (188, 0x2026), (189, 0x23D0),
        (190, 0x23AF), (191, 0x21B5), (192, 0x2135), (193, 0x2111), (194, 0x211C), (195, 0x2118),
        (196, 0x2297), (197, 0x2295), (198, 0x2205), (199, 0x2229), (200, 0x222A), (201, 0x2283),
        (202, 0x2287), (203, 0x2284), (204, 0x2282), (205, 0x2286), (206, 0x2208), (207, 0x2209),
        (208, 0x2220), (209, 0x2207), (210, 0xF8E8), (211, 0xF8E9), (212, 0xF8EA), (213, 0x220F),
        (214, 0x221A), (215, 0x22C5), (216, 0x00AC), (217, 0x2227), (218, 0x2228), (219, 0x21D4),
        (220, 0x21D0), (221, 0x21D1), (222, 0x21D2), (223, 0x21D3), (224, 0x25CA), (225, 0x2329),
        (226, 0x00AE), (227, 0x00A9), (228, 0x2122), (229, 0x2211), (230, 0x239B), (231, 0x239C),
        (232, 0x239D), (233, 0x23A1), (234, 0x23A2), (235, 0x23A3), (236, 0x23A7), (237, 0x23A8),
        (238, 0x23A9), (239, 0x23AA), (241, 0x232A), (242, 0x222B), (243, 0x2320), (244, 0x23AE),
        (245, 0x2321), (246, 0x239E), (247, 0x239F), (248, 0x23A0), (249, 0x23A4), (250, 0x23A5),
        (251, 0x23A6), (252, 0x23AB), (253, 0x23AC), (254, 0x23AD),
    ];
    for &(c, u) in SYM_MAP {
        enc[c as usize] = Some(format!("uni{:04X}", u));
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
    if digits.is_empty() {
        return None;
    }
    let gid = if digits.bytes().all(|b| b.is_ascii_digit()) {
        digits.parse::<usize>().ok()?
    } else if digits.len() == 4 && digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        usize::from_str_radix(digits, 16).ok()?
    } else {
        return None;
    };
    if gid < num_glyphs && gid <= u16::MAX as usize {
        Some(gid as u16)
    } else {
        None
    }
}

fn glyph_name_to_unicode(name: &str) -> Option<u32> {
    if name.is_empty() || name == ".notdef" {
        return None;
    }
    // AGL Specification §2 (`A2-ALTO-10`): strip `.suffix` (e.g. `A.sc`, `one.oldstyle`)
    // and split compound `_` names (take first component if base lookup misses).
    let base = name.split('.').next().unwrap_or(name);
    if let Some(u) = glyph_name_to_unicode_exact(base) {
        return Some(u);
    }
    if let Some((first, _)) = base.split_once('_') {
        if !first.is_empty() {
            return glyph_name_to_unicode_exact(first);
        }
    }
    // MacExpert / Small-cap / Oldstyle suffixes (`Asmall` -> `A`, `zerooldstyle` -> `zero`)
    if let Some(stem) = base
        .strip_suffix("small")
        .or_else(|| base.strip_suffix("oldstyle"))
        .or_else(|| base.strip_suffix("superior"))
        .or_else(|| base.strip_suffix("inferior"))
        .or_else(|| base.strip_suffix("fitted"))
    {
        if !stem.is_empty() {
            return glyph_name_to_unicode_exact(stem);
        }
    }
    None
}

fn glyph_name_to_unicode_exact(name: &str) -> Option<u32> {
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
    // Cyrillic AGL `afii10017..afii10110` (`A2-ALTO-10`)
    if let Some(rest) = name.strip_prefix("afii") {
        if let Ok(n) = rest.parse::<u32>() {
            return match n {
                10017..=10022 => Some(0x0410 + (n - 10017)), // А..Е
                10023 => Some(0x0401),                       // Ё
                10024..=10049 => Some(0x0416 + (n - 10024)), // Ж..Я
                10065..=10070 => Some(0x0430 + (n - 10065)), // а..е
                10071 => Some(0x0451),                       // ё
                10072..=10097 => Some(0x0436 + (n - 10072)), // ж..я
                10050..=10062 => Some(0x0402 + (n - 10050)),
                10098..=10110 => Some(0x0452 + (n - 10098)),
                _ => None,
            };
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
        // Latin Extended-A (`A2-ALTO-10`)
        "Amacron" => Some(0x0100), "amacron" => Some(0x0101), "Abreve" => Some(0x0102), "abreve" => Some(0x0103),
        "Aogonek" => Some(0x0104), "aogonek" => Some(0x0105), "Cacute" => Some(0x0106), "cacute" => Some(0x0107),
        "Ccircumflex" => Some(0x0108), "ccircumflex" => Some(0x0109), "Cdotaccent" => Some(0x010A), "cdotaccent" => Some(0x010B),
        "Ccaron" => Some(0x010C), "ccaron" => Some(0x010D), "Dcaron" => Some(0x010E), "dcaron" => Some(0x010F),
        "Dcroat" => Some(0x0110), "dcroat" => Some(0x0111), "Emacron" => Some(0x0112), "emacron" => Some(0x0113),
        "Ebreve" => Some(0x0114), "ebreve" => Some(0x0115), "Edotaccent" => Some(0x0116), "edotaccent" => Some(0x0117),
        "Eogonek" => Some(0x0118), "eogonek" => Some(0x0119), "Ecaron" => Some(0x011A), "ecaron" => Some(0x011B),
        "Gcircumflex" => Some(0x011C), "gcircumflex" => Some(0x011D), "Gbreve" => Some(0x011E), "gbreve" => Some(0x011F),
        "Gdotaccent" => Some(0x0120), "gdotaccent" => Some(0x0121), "Gcommaaccent" => Some(0x0122), "gcommaaccent" => Some(0x0123),
        "Hcircumflex" => Some(0x0124), "hcircumflex" => Some(0x0125), "Hbar" => Some(0x0126), "hbar" => Some(0x0127),
        "Itilde" => Some(0x0128), "itilde" => Some(0x0129), "Imacron" => Some(0x012A), "imacron" => Some(0x012B),
        "Ibreve" => Some(0x012C), "ibreve" => Some(0x012D), "Iogonek" => Some(0x012E), "iogonek" => Some(0x012F),
        "Idotaccent" => Some(0x0130), "IJ" => Some(0x0132), "ij" => Some(0x0133),
        "Jcircumflex" => Some(0x0134), "jcircumflex" => Some(0x0135), "Kcommaaccent" => Some(0x0136), "kcommaaccent" => Some(0x0137),
        "Lacute" => Some(0x0139), "lacute" => Some(0x013A), "Lcommaaccent" => Some(0x013B), "lcommaaccent" => Some(0x013C),
        "Lcaron" => Some(0x013D), "lcaron" => Some(0x013E), "Ldot" => Some(0x013F), "ldot" => Some(0x0140),
        "Nacute" => Some(0x0143), "nacute" => Some(0x0144), "Ncommaaccent" => Some(0x0145), "ncommaaccent" => Some(0x0146),
        "Ncaron" => Some(0x0147), "ncaron" => Some(0x0148), "Eng" => Some(0x014A), "eng" => Some(0x014B),
        "Omacron" => Some(0x014C), "omacron" => Some(0x014D), "Obreve" => Some(0x014E), "obreve" => Some(0x014F),
        "Ohungarumlaut" => Some(0x0150), "ohungarumlaut" => Some(0x0151),
        "Racute" => Some(0x0154), "racute" => Some(0x0155), "Rcommaaccent" => Some(0x0156), "rcommaaccent" => Some(0x0157),
        "Rcaron" => Some(0x0158), "rcaron" => Some(0x0159), "Sacute" => Some(0x015A), "sacute" => Some(0x015B),
        "Scircumflex" => Some(0x015C), "scircumflex" => Some(0x015D), "Scedilla" => Some(0x015E), "scedilla" => Some(0x015F),
        "Tcommaaccent" => Some(0x0162), "tcommaaccent" => Some(0x0163), "Tcaron" => Some(0x0164), "tcaron" => Some(0x0165),
        "Tbar" => Some(0x0166), "tbar" => Some(0x0167), "Utilde" => Some(0x0168), "utilde" => Some(0x0169),
        "Umacron" => Some(0x016A), "umacron" => Some(0x016B), "Ubreve" => Some(0x016C), "ubreve" => Some(0x016D),
        "Uring" => Some(0x016E), "uring" => Some(0x016F), "Uhungarumlaut" => Some(0x0170), "uhungarumlaut" => Some(0x0171),
        "Uogonek" => Some(0x0172), "uogonek" => Some(0x0173), "Wcircumflex" => Some(0x0174), "wcircumflex" => Some(0x0175),
        "Ycircumflex" => Some(0x0176), "ycircumflex" => Some(0x0177), "Zacute" => Some(0x0179), "zacute" => Some(0x017A),
        "Zdotaccent" => Some(0x017B), "zdotaccent" => Some(0x017C), "Scommaaccent" => Some(0x0218), "scommaaccent" => Some(0x0219),
        // Greek tonos & math/ligatures
        "Alphatonos" => Some(0x0386), "Epsilontonos" => Some(0x0388), "Etatonos" => Some(0x0389),
        "Iotatonos" => Some(0x038A), "Omicrontonos" => Some(0x038C), "Upsilontonos" => Some(0x038E),
        "Omegatonos" => Some(0x038F), "alphatonos" => Some(0x03AC), "epsilontonos" => Some(0x03AD),
        "etatonos" => Some(0x03AE), "iotatonos" => Some(0x03AF), "omicrontonos" => Some(0x03CC),
        "upsilontonos" => Some(0x03CD), "omegatonos" => Some(0x03CE), "sigma1" => Some(0x03C2),
        "partialdiff" => Some(0x2202), "product" => Some(0x220F), "summation" => Some(0x2211),
        "integral" => Some(0x222B), "equivalence" => Some(0x2261), "emptyset" => Some(0x2205),
        "element" => Some(0x2208), "notelement" => Some(0x2209), "intersection" => Some(0x2229),
        "union" => Some(0x222A), "arrowleft" => Some(0x2190), "arrowup" => Some(0x2191),
        "arrowright" => Some(0x2192), "arrowdown" => Some(0x2193), "arrowboth" => Some(0x2194),
        "ff" | "f_f" => Some(0xFB00),
        "ffi" | "f_f_i" => Some(0xFB03),
        "ffl" | "f_f_l" => Some(0xFB04),
        "longs_t" => Some(0xFB05),
        "st" | "s_t" => Some(0xFB06),
        "oneeighth" => Some(0x215B), "threeeighths" => Some(0x215C),
        "fiveeighths" => Some(0x215D), "seveneighths" => Some(0x215E),
        "onethird" => Some(0x2153), "twothirds" => Some(0x2154),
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
        "fi" | "f_i" => Some(0xFB01), "fl" | "f_l" => Some(0xFB02),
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
    let mut contours: Vec<(f64, [f64; 4], (f64, f64))> = Vec::with_capacity(subs.len());
    for sp in &subs {
        let n = sp.pts.len();
        if n < 2 {
            continue;
        }
        let mut s_min_x = f64::INFINITY;
        let mut s_min_y = f64::INFINITY;
        let mut s_max_x = f64::NEG_INFINITY;
        let mut s_max_y = f64::NEG_INFINITY;
        let mut sa2 = 0.0f64;
        for i in 0..n {
            let (x0, y0) = sp.pts[i];
            let (x1, y1) = sp.pts[(i + 1) % n];
            if x0 < s_min_x { s_min_x = x0; }
            if x0 > s_max_x { s_max_x = x0; }
            if y0 < s_min_y { s_min_y = y0; }
            if y0 > s_max_y { s_max_y = y0; }
            sa2 += x0 * y1 - x1 * y0;
        }
        if s_min_x < min_x { min_x = s_min_x; }
        if s_max_x > max_x { max_x = s_max_x; }
        if s_min_y < min_y { min_y = s_min_y; }
        if s_max_y > max_y { max_y = s_max_y; }
        if sa2.abs() > 1e-6 {
            contours.push((0.5 * sa2, [s_min_x, s_min_y, s_max_x, s_max_y], sp.pts[0]));
        }
    }
    let mut total_area = 0.0f64;
    for (idx, &(area_i, bb_i, pt_i)) in contours.iter().enumerate() {
        let abs_i = area_i.abs();
        // A contour subtracts as a hole iff it sits inside a strictly larger contour of opposite winding;
        // disjoint contours of opposite winding add their positive ink areas!
        let is_hole = contours.iter().enumerate().any(|(j, &(area_j, bb_j, _))| {
            j != idx
                && area_j.abs() > abs_i
                && (area_i > 0.0) != (area_j > 0.0)
                && pt_i.0 >= bb_j[0] - 1e-3
                && pt_i.0 <= bb_j[2] + 1e-3
                && pt_i.1 >= bb_j[1] - 1e-3
                && pt_i.1 <= bb_j[3] + 1e-3
                && bb_i[0] >= bb_j[0] - 1.0
                && bb_i[2] <= bb_j[2] + 1.0
                && bb_i[1] >= bb_j[1] - 1.0
                && bb_i[3] <= bb_j[3] + 1.0
        });
        if is_hole {
            total_area -= abs_i;
        } else {
            total_area += abs_i;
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
        area_1000: total_area.max(0.0),
        advance,
        origin_offset,
    }
}
