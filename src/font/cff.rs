// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{PdfError, Result};
use crate::font::FontBytes;
use crate::render::path::Path;

/// Pure-Rust CFF / Type 1C (`FontFile3`) parser and Type 2 CharString interpreter.
/// Strictly bounds-checked against malformed INDEX offsets (no OOB reads!).
/// Stores `(offset, end)` ranges into zero-copy `FontBytes` instead of 20k+ `Vec<u8>` heap allocations!

#[derive(Clone)]
pub struct CffPrivate {
    pub local_subrs: Arc<[(u32, u32)]>,
    pub default_width_x: f64,
    pub nominal_width_x: f64,
    pub font_matrix: Option<[f64; 6]>,
}

#[derive(Clone)]
pub struct CffFont {
    data: FontBytes,
    cff_off: usize,
    cff_len: usize,
    pub charstrings: Vec<(u32, u32)>,
    pub global_subrs: Vec<(u32, u32)>,
    pub local_subrs: Arc<[(u32, u32)]>,
    pub default_width_x: f64,
    pub nominal_width_x: f64,
    /// Per-FD Private DICTs for CID-keyed CFF fonts (`CIDFontType0C`).
    pub fd_privates: Vec<CffPrivate>,
    /// GID -> FD index for CID-keyed CFF fonts.
    pub fd_select: Vec<u8>,
    pub is_cid: bool,
    /// True when CFF Top DICT `ROS` (`12 30`) declares `Ordering == "Japan1"` (e.g. macOS Hiragino,
    /// whose CFF CIDs are native Adobe-Japan1 CIDs, unlike pan-CJK `Adobe-Identity` Noto CJK).
    pub is_adobe_japan1: bool,
    /// Glyph name -> GID (for name-keyed CFF).
    pub name_to_gid: HashMap<String, usize>,
    /// Custom built-in CFF Encoding (Top DICT op 16): 1-byte char code -> GID (Adobe CFF #5176 §12).
    pub encoding: Option<[Option<usize>; 256]>,
    /// CID -> GID (for CID-keyed CFF from Charset).
    pub cid_to_gid: HashMap<u32, usize>,
    /// FontMatrix scale (default 0.001 -> units in 1000-em space).
    pub font_matrix: [f64; 6],
    /// Whether the Top DICT explicitly specified a `FontMatrix` (Adobe CFF #5176 §18).
    pub top_has_explicit_fm: bool,
}

impl CffFont {
    pub fn parse(data: &[u8]) -> Result<Self> {
        Self::parse_slice(FontBytes::Owned(Arc::from(data)), 0, data.len())
    }

    pub fn parse_slice(bytes: FontBytes, cff_off: usize, cff_len: usize) -> Result<Self> {
        let all = bytes.as_slice();
        let end = cff_off.saturating_add(cff_len).min(all.len());
        if cff_off >= end {
            return Err(PdfError::Syntax("cff: too short".into()));
        }
        let data = &all[cff_off..end];
        if data.len() < 4 {
            return Err(PdfError::Syntax("cff: too short".into()));
        }
        let hdr_size = data[2] as usize;
        if hdr_size > data.len() {
            return Err(PdfError::Syntax("cff: bad header size".into()));
        }
        let mut pos = hdr_size;

        // 1. Name INDEX
        let (_, next) = parse_index_ranges(data, pos)?;
        pos = next;
        // 2. Top DICT INDEX
        let (top_dicts, next) = parse_index(data, pos)?;
        pos = next;
        // 3. String INDEX
        let (strings, next) = parse_index(data, pos)?;
        pos = next;
        // 4. Global Subr INDEX (zero-alloc range table!)
        let (global_subrs, _) = parse_index_ranges(data, pos)?;

        let top_bytes = top_dicts
            .first()
            .ok_or_else(|| PdfError::Syntax("cff: empty Top DICT".into()))?;
        let top = parse_dict(top_bytes);

        let is_cid = top.get_floats(0x0c1e).is_some();
        let is_adobe_japan1 = top
            .get_floats(0x0c1e)
            .and_then(|v| v.get(1).copied())
            .and_then(|sid| cff_string(sid.max(0.0) as usize, &strings))
            .map_or(false, |ord| ord.eq_ignore_ascii_case("Japan1"));
        let cs_off = top.get_int(17).unwrap_or(0) as usize;
        let charset_off = top.get_int(15).unwrap_or(0) as usize;
        let enc_off = top.get_int(16).unwrap_or(0) as usize;
        let top_fm_opt = top.get_floats(0x0c07).filter(|v| v.len() >= 6);
        let top_has_explicit_fm = top_fm_opt.is_some();
        let font_matrix = top_fm_opt
            .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]])
            .unwrap_or([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]);

        let (charstrings, _) = if cs_off > 0 && cs_off < data.len() {
            parse_index_ranges(data, cs_off)?
        } else {
            return Err(PdfError::Syntax("cff: missing CharStrings".into()));
        };

        let empty_subrs: Arc<[(u32, u32)]> = Arc::from([]);
        let mut priv_cache: HashMap<(usize, usize), CffPrivate> = HashMap::new();
        let mut parse_private = |psize: usize, poff: usize| -> CffPrivate {
            if let Some(hit) = priv_cache.get(&(psize, poff)) {
                return hit.clone();
            }
            let mut p = CffPrivate {
                local_subrs: Arc::clone(&empty_subrs),
                default_width_x: 0.0,
                nominal_width_x: 0.0,
                font_matrix: None,
            };
            if poff < data.len() && poff.saturating_add(psize) <= data.len() {
                let pdict = parse_dict(&data[poff..poff + psize]);
                p.default_width_x = pdict.get_float(20).unwrap_or(0.0);
                p.nominal_width_x = pdict.get_float(21).unwrap_or(0.0);
                if let Some(sub_rel) = pdict.get_int(19) {
                    let sub_off = poff.saturating_add(sub_rel.max(0) as usize);
                    if sub_off < data.len() {
                        if let Ok((subs, _)) = parse_index_ranges(data, sub_off) {
                            p.local_subrs = Arc::from(subs);
                        }
                    }
                }
            }
            priv_cache.insert((psize, poff), p.clone());
            p
        };

        // Top-level Private DICT (op 18: [size, offset])
        let top_priv = if let Some(priv_vals) = top.get_floats(18) {
            if priv_vals.len() >= 2 {
                parse_private(
                    priv_vals[0].max(0.0) as usize,
                    priv_vals[1].max(0.0) as usize,
                )
            } else {
                CffPrivate { local_subrs: Arc::clone(&empty_subrs), default_width_x: 0.0, nominal_width_x: 0.0, font_matrix: None }
            }
        } else {
            CffPrivate { local_subrs: Arc::clone(&empty_subrs), default_width_x: 0.0, nominal_width_x: 0.0, font_matrix: None }
        };
        let local_subrs = top_priv.local_subrs;
        let default_width_x = top_priv.default_width_x;
        let nominal_width_x = top_priv.nominal_width_x;

        // CID-keyed CFF: FDArray (op 12 36 = 0x0c24) + FDSelect (op 12 37 = 0x0c25)
        let mut fd_privates = Vec::new();
        let mut fd_select = Vec::new();
        if is_cid {
            if let Some(fdarr_off) = top.get_int(0x0c24).map(|v| v.max(0) as usize) {
                if fdarr_off > 0 && fdarr_off < data.len() {
                    if let Ok((fd_dicts, _)) = parse_index(data, fdarr_off) {
                        for fdb in &fd_dicts {
                            let fd = parse_dict(fdb);
                            let mut priv_info = if let Some(pv) = fd.get_floats(18) {
                                if pv.len() >= 2 {
                                    parse_private(pv[0].max(0.0) as usize, pv[1].max(0.0) as usize)
                                } else {
                                    CffPrivate { local_subrs: Arc::clone(&empty_subrs), default_width_x: 0.0, nominal_width_x: 0.0, font_matrix: None }
                                }
                            } else {
                                CffPrivate { local_subrs: Arc::clone(&empty_subrs), default_width_x: 0.0, nominal_width_x: 0.0, font_matrix: None }
                            };
                            priv_info.font_matrix = fd
                                .get_floats(0x0c07)
                                .filter(|v| v.len() >= 6)
                                .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]);
                            fd_privates.push(priv_info);
                        }
                    }
                }
            }
            if let Some(fdsel_off) = top.get_int(0x0c25).map(|v| v.max(0) as usize) {
                let ng = charstrings.len();
                if fdsel_off > 0 && fdsel_off < data.len() && ng > 0 {
                    let fmt = data[fdsel_off];
                    match fmt {
                        0 => {
                            let start = fdsel_off + 1;
                            let end = start.saturating_add(ng).min(data.len());
                            fd_select = data[start..end].to_vec();
                        }
                        3 => {
                            if fdsel_off + 3 <= data.len() {
                                let nranges = u16::from_be_bytes([data[fdsel_off + 1], data[fdsel_off + 2]]) as usize;
                                fd_select = vec![0u8; ng];
                                let mut p = fdsel_off + 3;
                                let mut prev_end = 0usize;
                                for _ in 0..nranges {
                                    if p + 5 > data.len() {
                                        break;
                                    }
                                    let first = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                                    let fd = data[p + 2];
                                    let next_first = u16::from_be_bytes([data[p + 3], data[p + 4]]) as usize;
                                    let start = first.max(prev_end).min(ng);
                                    let end = next_first.min(ng);
                                    if end > start {
                                        fd_select[start..end].fill(fd);
                                        prev_end = end;
                                    }
                                    p += 3;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Parse charset (GID -> SID/CID), including predefined ISOAdobe (0), Expert (1), ExpertSubset (2)
        let mut name_to_gid = HashMap::new();
        name_to_gid.insert(".notdef".to_string(), 0);
        let mut cid_to_gid = HashMap::new();
        cid_to_gid.insert(0u32, 0usize);
        let ng = charstrings.len();
        if charset_off == 0 && ng > 1 {
            // ISOAdobe predefined charset: GID i -> SID i (1..=228)
            for gid in 1..ng.min(229) {
                if is_cid {
                    cid_to_gid.insert(gid as u32, gid);
                } else if let Some(name) = cff_string(gid, &strings) {
                    name_to_gid.insert(name, gid);
                }
            }
        } else if charset_off == 1 && ng > 1 {
            const EXPERT_SIDS: &[u16] = &[
                1, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 13, 14, 15, 99, 239, 240, 241,
                242, 243, 244, 245, 246, 247, 248, 27, 28, 249, 250, 251, 252, 253, 254, 255, 256,
                257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 109, 110, 267, 268, 269, 270,
                271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286,
                287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302,
                303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318,
                158, 155, 163, 319, 320, 321, 322, 323, 324, 325, 326, 150, 164, 169, 327, 328,
                329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344,
                345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360,
                361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376,
                377, 378,
            ];
            for (idx, &sid) in EXPERT_SIDS.iter().enumerate() {
                let gid = idx + 1;
                if gid >= ng { break; }
                if let Some(name) = cff_string(sid as usize, &strings) {
                    name_to_gid.insert(name, gid);
                }
            }
        } else if charset_off == 2 && ng > 1 {
            const EXPERT_SUBSET_SIDS: &[u16] = &[
                1, 231, 232, 235, 236, 237, 238, 13, 14, 15, 99, 239, 240, 241, 242, 243, 244, 245,
                246, 247, 248, 27, 28, 249, 250, 251, 253, 254, 255, 256, 257, 258, 259, 260, 261,
                262, 263, 264, 265, 266, 109, 110, 267, 268, 269, 270, 272, 300, 301, 302, 305,
                314, 315, 158, 155, 163, 320, 321, 322, 323, 324, 325, 326, 150, 164, 169, 327,
                328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343,
                344, 345, 346,
            ];
            for (idx, &sid) in EXPERT_SUBSET_SIDS.iter().enumerate() {
                let gid = idx + 1;
                if gid >= ng { break; }
                if let Some(name) = cff_string(sid as usize, &strings) {
                    name_to_gid.insert(name, gid);
                }
            }
        } else if charset_off > 2 && charset_off < data.len() && ng > 1 {
            let fmt = data[charset_off];
            let mut p = charset_off + 1;
            let mut gid = 1usize;
            match fmt {
                0 => {
                    while gid < ng && p + 2 <= data.len() {
                        let sid = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                        p += 2;
                        if is_cid {
                            cid_to_gid.insert(sid as u32, gid);
                        } else if let Some(name) = cff_string(sid, &strings) {
                            name_to_gid.insert(name, gid);
                        }
                        gid += 1;
                    }
                }
                1 => {
                    while gid < ng && p + 3 <= data.len() {
                        let first = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                        let nleft = data[p + 2] as usize;
                        p += 3;
                        for k in 0..=nleft {
                            if gid >= ng {
                                break;
                            }
                            if is_cid {
                                cid_to_gid.insert((first + k) as u32, gid);
                            } else if let Some(name) = cff_string(first + k, &strings) {
                                name_to_gid.insert(name, gid);
                            }
                            gid += 1;
                        }
                    }
                }
                2 => {
                    while gid < ng && p + 4 <= data.len() {
                        let first = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                        let nleft = u16::from_be_bytes([data[p + 2], data[p + 3]]) as usize;
                        p += 4;
                        for k in 0..=nleft {
                            if gid >= ng {
                                break;
                            }
                            if is_cid {
                                cid_to_gid.insert((first + k) as u32, gid);
                            } else if let Some(name) = cff_string(first + k, &strings) {
                                name_to_gid.insert(name, gid);
                            }
                            gid += 1;
                        }
                    }
                }
                _ => {}
            }
        }

        // Parse CFF built-in Encoding (Top DICT op 16, Adobe CFF #5176 §12 & Appendix C) for non-CID fonts.
        let mut encoding: Option<[Option<usize>; 256]> = None;
        if !is_cid && enc_off == 1 {
            // Predefined ExpertEncoding (Adobe CFF #5176 Appendix C)
            const EXPERT_ENC: &[(u8, &str)] = &[
                (32, "space"), (33, "exclamsmall"), (34, "Hungarumlautsmall"),
                (36, "dollaroldstyle"), (37, "dollarsuperior"), (38, "ampersandsmall"),
                (39, "Acutesmall"), (40, "parenleftsuperior"), (41, "parenrightsuperior"),
                (42, "twodotenleader"), (43, "onedotenleader"), (44, "comma"), (45, "hyphen"),
                (46, "period"), (47, "fraction"), (48, "zerooldstyle"), (49, "oneoldstyle"),
                (50, "twooldstyle"), (51, "threeoldstyle"), (52, "fouroldstyle"),
                (53, "fiveoldstyle"), (54, "sixoldstyle"), (55, "sevenoldstyle"),
                (56, "eightoldstyle"), (57, "nineoldstyle"), (58, "colon"), (59, "semicolon"),
                (60, "commasuperior"), (61, "threequartersemdash"), (62, "periodsuperior"),
                (63, "questionsmall"), (65, "asuperior"), (66, "bsuperior"), (67, "centsuperior"),
                (68, "dsuperior"), (69, "esuperior"), (73, "isuperior"), (76, "lsuperior"),
                (77, "msuperior"), (78, "nsuperior"), (79, "osuperior"), (82, "rsuperior"),
                (83, "ssuperior"), (84, "tsuperior"), (86, "ff"), (87, "fi"), (88, "fl"),
                (89, "ffi"), (90, "ffl"), (91, "parenleftinferior"), (93, "parenrightinferior"),
                (94, "Circumflexsmall"), (95, "hyphensuperior"), (96, "Gravesmall"),
                (97, "Asmall"), (98, "Bsmall"), (99, "Csmall"), (100, "Dsmall"), (101, "Esmall"),
                (102, "Fsmall"), (103, "Gsmall"), (104, "Hsmall"), (105, "Ismall"),
                (106, "Jsmall"), (107, "Ksmall"), (108, "Lsmall"), (109, "Msmall"),
                (110, "Nsmall"), (111, "Osmall"), (112, "Psmall"), (113, "Qsmall"),
                (114, "Rsmall"), (115, "Ssmall"), (116, "Tsmall"), (117, "Usmall"),
                (118, "Vsmall"), (119, "Wsmall"), (120, "Xsmall"), (121, "Ysmall"),
                (122, "Zsmall"), (123, "colonmonetary"), (124, "onefitted"), (125, "rupiah"),
                (126, "Tildesmall"), (161, "exclamdownsmall"), (162, "centoldstyle"),
                (163, "Lslashsmall"), (166, "Scaronsmall"), (167, "Zcaronsmall"),
                (168, "Dieresissmall"), (169, "Brevesmall"), (170, "Caronsmall"),
                (172, "Dotaccentsmall"), (175, "Macronsmall"), (178, "figuredash"),
                (179, "hypheninferior"), (182, "Ogoneksmall"), (183, "Ringsmall"),
                (184, "Cedillasmall"), (188, "onequarter"), (189, "onehalf"),
                (190, "threequarters"), (191, "questiondownsmall"), (192, "oneeighth"),
                (193, "threeeighths"), (194, "fiveeighths"), (195, "seveneighths"),
                (196, "onethird"), (197, "twothirds"), (200, "zerosuperior"),
                (201, "onesuperior"), (202, "twosuperior"), (203, "threesuperior"),
                (204, "foursuperior"), (205, "fivesuperior"), (206, "sixsuperior"),
                (207, "sevensuperior"), (208, "eightsuperior"), (209, "ninesuperior"),
                (210, "zeroinferior"), (211, "oneinferior"), (212, "twoinferior"),
                (213, "threeinferior"), (214, "fourinferior"), (215, "fiveinferior"),
                (216, "sixinferior"), (217, "seveninferior"), (218, "eightinferior"),
                (219, "nineinferior"), (220, "centinferior"), (221, "dollarinferior"),
                (222, "periodinferior"), (223, "commainferior"), (224, "Agravesmall"),
                (225, "Aacutesmall"), (226, "Acircumflexsmall"), (227, "Atildesmall"),
                (228, "Adieresissmall"), (229, "Aringsmall"), (230, "AEsmall"),
                (231, "Ccedillasmall"), (232, "Egravesmall"), (233, "Eacutesmall"),
                (234, "Ecircumflexsmall"), (235, "Edieresissmall"), (236, "Igravesmall"),
                (237, "Iacutesmall"), (238, "Icircumflexsmall"), (239, "Idieresissmall"),
                (240, "Ethsmall"), (241, "Ntildesmall"), (242, "Ogravesmall"),
                (243, "Oacutesmall"), (244, "Ocircumflexsmall"), (245, "Otildesmall"),
                (246, "Odieresissmall"), (247, "OEsmall"), (248, "Oslashsmall"),
                (249, "Ugravesmall"), (250, "Uacutesmall"), (251, "Ucircumflexsmall"),
                (252, "Udieresissmall"), (253, "Yacutesmall"), (254, "Thornsmall"),
                (255, "Ydieresissmall"),
            ];
            let mut enc = [None; 256];
            for &(code, name) in EXPERT_ENC {
                if let Some(&gid) = name_to_gid.get(name) {
                    enc[code as usize] = Some(gid);
                }
            }
            encoding = Some(enc);
        } else if !is_cid && enc_off > 1 && enc_off < data.len() {
            let mut enc = [None; 256];
            let fmt_raw = data[enc_off];
            let fmt = fmt_raw & 0x7F;
            let has_supp = (fmt_raw & 0x80) != 0;
            let mut p = enc_off + 1;
            if fmt == 0 && p < data.len() {
                let n_codes = data[p] as usize;
                p += 1;
                for i in 0..n_codes {
                    if p >= data.len() || i + 1 >= ng {
                        break;
                    }
                    enc[data[p] as usize] = Some(i + 1);
                    p += 1;
                }
            } else if fmt == 1 && p < data.len() {
                let n_ranges = data[p] as usize;
                p += 1;
                let mut gid = 1usize;
                for _ in 0..n_ranges {
                    if p + 2 > data.len() {
                        break;
                    }
                    let first = data[p] as usize;
                    let n_left = data[p + 1] as usize;
                    p += 2;
                    for k in 0..=n_left {
                        if first + k < 256 && gid < ng {
                            enc[first + k] = Some(gid);
                        }
                        gid += 1;
                    }
                }
            }
            if has_supp && p < data.len() {
                let n_sups = data[p] as usize;
                p += 1;
                for _ in 0..n_sups {
                    if p + 3 > data.len() {
                        break;
                    }
                    let code = data[p] as usize;
                    let sid = u16::from_be_bytes([data[p + 1], data[p + 2]]) as usize;
                    p += 3;
                    if let Some(name) = cff_string(sid, &strings) {
                        if let Some(&gid) = name_to_gid.get(&name) {
                            enc[code] = Some(gid);
                        }
                    }
                }
            }
            encoding = Some(enc);
        }

        Ok(Self {
            data: bytes,
            cff_off,
            cff_len: end - cff_off,
            charstrings,
            global_subrs,
            local_subrs,
            default_width_x,
            nominal_width_x,
            fd_privates,
            fd_select,
            is_cid,
            is_adobe_japan1,
            name_to_gid,
            encoding,
            cid_to_gid,
            font_matrix,
            top_has_explicit_fm,
        })
    }

    #[inline(always)]
    fn cff_bytes(&self) -> &[u8] {
        &self.data.as_slice()[self.cff_off..self.cff_off + self.cff_len]
    }

    #[inline(always)]
    fn slice_range(&self, r: (u32, u32)) -> &[u8] {
        &self.cff_bytes()[r.0 as usize..r.1 as usize]
    }

    pub fn gid_for_cid(&self, cid: u32) -> usize {
        if self.is_cid {
            self.cid_to_gid.get(&cid).copied().unwrap_or(0)
        } else {
            cid as usize
        }
    }

    fn private_for_gid(&self, gid: usize) -> (&[(u32, u32)], f64, f64, [f64; 6]) {
        if !self.fd_privates.is_empty() {
            let fd = self.fd_select.get(gid).copied().unwrap_or(0) as usize;
            if let Some(p) = self.fd_privates.get(fd) {
                // Adobe CFF Tech Note #5176 §18: when an FD DICT specifies FontMatrix, it is
                // concatenated with the Top DICT FontMatrix ONLY if Top DICT explicitly provided one;
                // otherwise the omitted Top DICT FontMatrix defaults to identity for that FD.
                let fm = if let Some(fdm) = p.font_matrix {
                    if self.top_has_explicit_fm {
                        let tm = self.font_matrix;
                        [
                            fdm[0] * tm[0] + fdm[1] * tm[2],
                            fdm[0] * tm[1] + fdm[1] * tm[3],
                            fdm[2] * tm[0] + fdm[3] * tm[2],
                            fdm[2] * tm[1] + fdm[3] * tm[3],
                            fdm[4] * tm[0] + fdm[5] * tm[2] + tm[4],
                            fdm[4] * tm[1] + fdm[5] * tm[3] + tm[5],
                        ]
                    } else {
                        fdm
                    }
                } else {
                    self.font_matrix
                };
                return (&p.local_subrs, p.default_width_x, p.nominal_width_x, fm);
            }
        }
        (&self.local_subrs, self.default_width_x, self.nominal_width_x, self.font_matrix)
    }

    pub fn glyph_outline_1000(&self, gid: usize) -> (Path, f64) {
        let (raw_path, raw_w, fm) = self.glyph_outline_unscaled_inner(gid, 0);
        // Apply CFF FontMatrix ONCE -> 1000-unit PDF glyph space (handles 2048-UPM & oblique CFF fonts!)
        let is_std_1000 = (fm[0] - 0.001).abs() < 1e-9
            && fm[1].abs() < 1e-9
            && fm[2].abs() < 1e-9
            && (fm[3] - 0.001).abs() < 1e-9
            && fm[4].abs() < 1e-9
            && fm[5].abs() < 1e-9;
        if is_std_1000 {
            (raw_path, raw_w)
        } else {
            let m = crate::render::state::Matrix([
                fm[0] * 1000.0,
                fm[1] * 1000.0,
                fm[2] * 1000.0,
                fm[3] * 1000.0,
                fm[4] * 1000.0,
                fm[5] * 1000.0,
            ]);
            let mut scaled = Path::new();
            scaled.extend_transformed(&raw_path, m);
            (scaled, raw_w * fm[0] * 1000.0)
        }
    }

    fn glyph_outline_unscaled_inner(&self, gid: usize, seac_depth: usize) -> (Path, f64, [f64; 6]) {
        let (lsubrs, def_w, nom_w, fm) = self.private_for_gid(gid);
        let Some(&cs_range) = self.charstrings.get(gid) else {
            return (Path::new(), def_w, fm);
        };
        let cs = self.slice_range(cs_range);
        let mut runner = Type2Runner {
            font: self,
            local_subrs: lsubrs,
            nominal_width_x: nom_w,
            stack: Vec::with_capacity(64),
            path: Path::new(),
            x: 0.0,
            y: 0.0,
            has_width: false,
            width: def_w,
            num_stems: 0,
            open: false,
            transient: [0.0; 32],
            seac_depth,
            steps: 0,
        };
        runner.exec(cs, 0);
        if runner.open {
            runner.path.close();
        }
        (runner.path, runner.width, fm)
    }
}

fn parse_index_ranges(data: &[u8], pos: usize) -> Result<(Vec<(u32, u32)>, usize)> {
    if pos + 2 > data.len() {
        return Err(PdfError::Syntax("cff: truncated INDEX".into()));
    }
    let count = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
    if count == 0 {
        return Ok((Vec::new(), pos + 2));
    }
    if pos + 3 > data.len() {
        return Err(PdfError::Syntax("cff: missing offSize".into()));
    }
    let off_size = data[pos + 2] as usize;
    if !(1..=4).contains(&off_size) {
        return Err(PdfError::Syntax("cff: bad offSize".into()));
    }
    let offsets_start = pos + 3;
    let offsets_bytes = (count + 1)
        .checked_mul(off_size)
        .ok_or_else(|| PdfError::Limit("cff: INDEX overflow".into()))?;
    let data_base = offsets_start
        .checked_add(offsets_bytes)
        .ok_or_else(|| PdfError::Limit("cff: INDEX base overflow".into()))?;
    if data_base > data.len() {
        return Err(PdfError::Syntax("cff: INDEX offsets truncated".into()));
    }

    let read_off = |i: usize| -> usize {
        let p = offsets_start + i * off_size;
        let mut v = 0usize;
        for b in 0..off_size {
            v = (v << 8) | (data[p + b] as usize);
        }
        v
    };

    let mut items = Vec::with_capacity(count.min(65536));
    let mut max_end = data_base;
    for i in 0..count {
        let o0 = read_off(i);
        let o1 = read_off(i + 1);
        if o0 < 1 || o1 < o0 {
            return Err(PdfError::Syntax("cff: non-monotonic INDEX offsets".into()));
        }
        let s = data_base
            .checked_add(o0 - 1)
            .ok_or_else(|| PdfError::Limit("cff: item start overflow".into()))?;
        let e = data_base
            .checked_add(o1 - 1)
            .ok_or_else(|| PdfError::Limit("cff: item end overflow".into()))?;
        if e > data.len() || e > u32::MAX as usize {
            return Err(PdfError::Syntax("cff: INDEX item OOB".into()));
        }
        items.push((s as u32, e as u32));
        if e > max_end {
            max_end = e;
        }
    }
    Ok((items, max_end))
}

fn parse_index(data: &[u8], pos: usize) -> Result<(Vec<Vec<u8>>, usize)> {
    if pos + 2 > data.len() {
        return Err(PdfError::Syntax("cff: truncated INDEX".into()));
    }
    let count = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
    if count == 0 {
        return Ok((Vec::new(), pos + 2));
    }
    if pos + 3 > data.len() {
        return Err(PdfError::Syntax("cff: missing offSize".into()));
    }
    let off_size = data[pos + 2] as usize;
    if !(1..=4).contains(&off_size) {
        return Err(PdfError::Syntax("cff: bad offSize".into()));
    }
    let offsets_start = pos + 3;
    let offsets_bytes = (count + 1)
        .checked_mul(off_size)
        .ok_or_else(|| PdfError::Limit("cff: INDEX overflow".into()))?;
    let data_base = offsets_start
        .checked_add(offsets_bytes)
        .ok_or_else(|| PdfError::Limit("cff: INDEX base overflow".into()))?;
    if data_base > data.len() {
        return Err(PdfError::Syntax("cff: INDEX offsets truncated".into()));
    }

    let read_off = |i: usize| -> usize {
        let p = offsets_start + i * off_size;
        let mut v = 0usize;
        for b in 0..off_size {
            v = (v << 8) | (data[p + b] as usize);
        }
        v
    };

    let mut items = Vec::with_capacity(count.min(65536));
    let mut max_end = data_base;
    for i in 0..count {
        let o0 = read_off(i);
        let o1 = read_off(i + 1);
        // Strictly validate monotonic offsets >= 1 (protects against BoquitaPDF's CFF OOB bug!)
        if o0 < 1 || o1 < o0 {
            return Err(PdfError::Syntax("cff: non-monotonic INDEX offsets".into()));
        }
        let s = data_base
            .checked_add(o0 - 1)
            .ok_or_else(|| PdfError::Limit("cff: item start overflow".into()))?;
        let e = data_base
            .checked_add(o1 - 1)
            .ok_or_else(|| PdfError::Limit("cff: item end overflow".into()))?;
        if e > data.len() {
            return Err(PdfError::Syntax("cff: INDEX item out of bounds".into()));
        }
        items.push(data[s..e].to_vec());
        if e > max_end {
            max_end = e;
        }
    }
    Ok((items, max_end))
}

struct CffDict {
    entries: HashMap<u16, Vec<f64>>,
}

impl CffDict {
    fn get_int(&self, op: u16) -> Option<i64> {
        self.entries.get(&op)?.first().map(|&v| v as i64)
    }
    fn get_float(&self, op: u16) -> Option<f64> {
        self.entries.get(&op)?.first().copied()
    }
    fn get_floats(&self, op: u16) -> Option<&[f64]> {
        self.entries.get(&op).map(|v| v.as_slice())
    }
}

fn parse_dict(data: &[u8]) -> CffDict {
    let mut entries = HashMap::new();
    let mut args = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let b0 = data[i];
        if b0 <= 21 {
            i += 1;
            let op = if b0 == 12 && i < data.len() {
                let b1 = data[i];
                i += 1;
                0x0c00 | (b1 as u16)
            } else {
                b0 as u16
            };
            entries.insert(op, std::mem::take(&mut args));
        } else if b0 == 28 && i + 2 < data.len() {
            let v = i16::from_be_bytes([data[i + 1], data[i + 2]]) as f64;
            if args.len() < 64 {
                args.push(v);
            }
            i += 3;
        } else if b0 == 29 && i + 4 < data.len() {
            let v = i32::from_be_bytes([data[i + 1], data[i + 2], data[i + 3], data[i + 4]]) as f64;
            if args.len() < 64 {
                args.push(v);
            }
            i += 5;
        } else if b0 == 30 {
            i += 1;
            let (v, next) = parse_cff_real(data, i);
            if args.len() < 64 {
                args.push(v);
            }
            i = next;
        } else if (32..=246).contains(&b0) {
            if args.len() < 64 {
                args.push((b0 as i32 - 139) as f64);
            }
            i += 1;
        } else if (247..=250).contains(&b0) && i + 1 < data.len() {
            let b1 = data[i + 1] as i32;
            if args.len() < 64 {
                args.push(((b0 as i32 - 247) * 256 + b1 + 108) as f64);
            }
            i += 2;
        } else if (251..=254).contains(&b0) && i + 1 < data.len() {
            let b1 = data[i + 1] as i32;
            if args.len() < 64 {
                args.push((-(b0 as i32 - 251) * 256 - b1 - 108) as f64);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    CffDict { entries }
}

fn parse_cff_real(data: &[u8], mut i: usize) -> (f64, usize) {
    let mut s = String::new();
    while i < data.len() && s.len() < 64 {
        let byte = data[i];
        i += 1;
        for nib in [byte >> 4, byte & 0x0f] {
            match nib {
                0..=9 => s.push((b'0' + nib) as char),
                0xa => s.push('.'),
                0xb => s.push('E'),
                0xc => s.push_str("E-"),
                0xe => s.push('-'),
                0xf => return (s.parse::<f64>().unwrap_or(0.0), i),
                _ => {}
            }
        }
    }
    (s.parse::<f64>().unwrap_or(0.0), i)
}

fn cff_string(sid: usize, custom: &[Vec<u8>]) -> Option<String> {
    // Complete 391 CFF Standard Strings (Adobe Technical Note #5176 Appendix A)
    const STD_STRINGS: &[&str] = &[
        ".notdef", "space", "exclam", "quotedbl", "numbersign", "dollar", "percent", "ampersand",
        "quoteright", "parenleft", "parenright", "asterisk", "plus", "comma", "hyphen", "period",
        "slash", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "colon", "semicolon", "less", "equal", "greater", "question", "at", "A", "B", "C", "D",
        "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
        "W", "X", "Y", "Z", "bracketleft", "backslash", "bracketright", "asciicircum", "underscore",
        "quoteleft", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
        "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "braceleft", "bar", "braceright",
        "asciitilde", "exclamdown", "cent", "sterling", "fraction", "yen", "florin", "section",
        "currency", "quotesingle", "quotedblleft", "guillemotleft", "guilsinglleft",
        "guilsinglright", "fi", "fl", "endash", "dagger", "daggerdbl", "periodcentered",
        "paragraph", "bullet", "quotesinglbase", "quotedblbase", "quotedblright", "guillemotright",
        "ellipsis", "perthousand", "questiondown", "grave", "acute", "circumflex", "tilde",
        "macron", "breve", "dotaccent", "dieresis", "ring", "cedilla", "hungarumlaut", "ogonek",
        "caron", "emdash", "AE", "ordfeminine", "Lslash", "Oslash", "OE", "ordmasculine", "ae",
        "dotlessi", "lslash", "oslash", "oe", "germandbls", "onesuperior", "logicalnot", "mu",
        "trademark", "Eth", "onehalf", "plusminus", "Thorn", "onequarter", "divide", "brokenbar",
        "degree", "thorn", "threequarters", "twosuperior", "registered", "minus", "eth",
        "multiply", "threesuperior", "copyright", "Aacute", "Acircumflex", "Adieresis", "Agrave",
        "Aring", "Atilde", "Ccedilla", "Eacute", "Ecircumflex", "Edieresis", "Egrave", "Iacute",
        "Icircumflex", "Idieresis", "Igrave", "Ntilde", "Oacute", "Ocircumflex", "Odieresis",
        "Ograve", "Otilde", "Scaron", "Uacute", "Ucircumflex", "Udieresis", "Ugrave", "Yacute",
        "Ydieresis", "Zcaron", "aacute", "acircumflex", "adieresis", "agrave", "aring", "atilde",
        "ccedilla", "eacute", "ecircumflex", "edieresis", "egrave", "iacute", "icircumflex",
        "idieresis", "igrave", "ntilde", "oacute", "ocircumflex", "odieresis", "ograve", "otilde",
        "scaron", "uacute", "ucircumflex", "udieresis", "ugrave", "yacute", "ydieresis", "zcaron",
        "exclamsmall", "Hungarumlautsmall", "dollaroldstyle", "dollarsuperior", "ampersandsmall",
        "Acutesmall", "parenleftsuperior", "parenrightsuperior", "twodotenleader",
        "onedotenleader", "zerooldstyle", "oneoldstyle", "twooldstyle", "threeoldstyle",
        "fouroldstyle", "fiveoldstyle", "sixoldstyle", "sevenoldstyle", "eightoldstyle",
        "nineoldstyle", "commasuperior", "threequartersemdash", "periodsuperior", "questionsmall",
        "asuperior", "bsuperior", "centsuperior", "dsuperior", "esuperior", "isuperior",
        "lsuperior", "msuperior", "nsuperior", "osuperior", "rsuperior", "ssuperior", "tsuperior",
        "ff", "ffi", "ffl", "parenleftinferior", "parenrightinferior", "Circumflexsmall",
        "hyphensuperior", "Gravesmall", "Asmall", "Bsmall", "Csmall", "Dsmall", "Esmall", "Fsmall",
        "Gsmall", "Hsmall", "Ismall", "Jsmall", "Ksmall", "Lsmall", "Msmall", "Nsmall", "Osmall",
        "Psmall", "Qsmall", "Rsmall", "Ssmall", "Tsmall", "Usmall", "Vsmall", "Wsmall", "Xsmall",
        "Ysmall", "Zsmall", "colonmonetary", "onefitted", "rupiah", "Tildesmall",
        "exclamdownsmall", "centoldstyle", "Lslashsmall", "Scaronsmall", "Zcaronsmall",
        "Dieresissmall", "Brevesmall", "Caronsmall", "Dotaccentsmall", "Macronsmall",
        "figuredash", "hypheninferior", "Ogoneksmall", "Ringsmall", "Cedillasmall",
        "questiondownsmall", "oneeighth", "threeeighths", "fiveeighths", "seveneighths",
        "onethird", "twothirds", "zerosuperior", "foursuperior", "fivesuperior", "sixsuperior",
        "sevensuperior", "eightsuperior", "ninesuperior", "zeroinferior", "oneinferior",
        "twoinferior", "threeinferior", "fourinferior", "fiveinferior", "sixinferior",
        "seveninferior", "eightinferior", "nineinferior", "centinferior", "dollarinferior",
        "periodinferior", "commainferior", "Agravesmall", "Aacutesmall", "Acircumflexsmall",
        "Atildesmall", "Adieresissmall", "Aringsmall", "AEsmall", "Ccedillasmall", "Egravesmall",
        "Eacutesmall", "Ecircumflexsmall", "Edieresissmall", "Igravesmall", "Iacutesmall",
        "Icircumflexsmall", "Idieresissmall", "Ethsmall", "Ntildesmall", "Ogravesmall",
        "Oacutesmall", "Ocircumflexsmall", "Otildesmall", "Odieresissmall", "OEsmall",
        "Oslashsmall", "Ugravesmall", "Uacutesmall", "Ucircumflexsmall", "Udieresissmall",
        "Yacutesmall", "Thornsmall", "Ydieresissmall", "001.000", "001.001", "001.002", "001.003",
        "Black", "Bold", "Book", "Light", "Medium", "Regular", "Roman", "Semibold",
    ];
    if sid < STD_STRINGS.len() {
        return Some(STD_STRINGS[sid].to_string());
    }
    if sid >= 391 {
        return custom
            .get(sid - 391)
            .filter(|b| b.len() <= 256)
            .map(|b| String::from_utf8_lossy(b).into_owned());
    }
    None
}

struct Type2Runner<'a> {
    font: &'a CffFont,
    local_subrs: &'a [(u32, u32)],
    nominal_width_x: f64,
    stack: Vec<f64>,
    path: Path,
    x: f64,
    y: f64,
    has_width: bool,
    width: f64,
    num_stems: usize,
    open: bool,
    transient: [f64; 32],
    seac_depth: usize,
    steps: usize,
}

impl<'a> Type2Runner<'a> {
    fn check_width(&mut self, expected_even: bool) {
        if !self.has_width {
            if !self.stack.is_empty() {
                let odd = (self.stack.len() % 2) == 1;
                if odd == expected_even {
                    self.width = self.nominal_width_x + self.stack.remove(0);
                }
            }
            self.has_width = true;
        }
    }

    fn subr_bias(n: usize) -> i32 {
        if n < 1240 {
            107
        } else if n < 33900 {
            1131
        } else {
            32768
        }
    }

    fn exec(&mut self, cs: &[u8], depth: usize) {
        const MAX_STEPS: usize = 65_536;
        const MAX_GLYPH_PATH_OPS: usize = 16_384;
        if depth > 16 || self.steps >= MAX_STEPS || self.path.ops.len() >= MAX_GLYPH_PATH_OPS {
            return;
        }
        let mut i = 0usize;
        while i < cs.len() {
            if self.steps >= MAX_STEPS || self.path.ops.len() >= MAX_GLYPH_PATH_OPS {
                return;
            }
            self.steps += 1;
            let b0 = cs[i];
            i += 1;
            match b0 {
                1 | 3 | 18 | 23 => {
                    // hstem / vstem / hstemhm / vstemhm
                    self.check_width(true);
                    self.num_stems += self.stack.len() / 2;
                    self.stack.clear();
                }
                19 | 20 => {
                    // hintmask / cntrmask
                    self.check_width(true);
                    self.num_stems += self.stack.len() / 2;
                    self.stack.clear();
                    let mask_bytes = (self.num_stems + 7) / 8;
                    i = i.saturating_add(mask_bytes).min(cs.len());
                }
                4 => {
                    // vmoveto (read top of stack to tolerate redundant width operands in malformed CFF subsets)
                    self.check_width(false);
                    if let Some(&dy) = self.stack.last() {
                        if self.open {
                            self.path.close();
                        }
                        self.y += dy;
                        self.path.move_to(self.x, self.y);
                        self.open = true;
                    }
                    self.stack.clear();
                }
                22 => {
                    // hmoveto (read top of stack to tolerate redundant width operands in malformed CFF subsets)
                    self.check_width(false);
                    if let Some(&dx) = self.stack.last() {
                        if self.open {
                            self.path.close();
                        }
                        self.x += dx;
                        self.path.move_to(self.x, self.y);
                        self.open = true;
                    }
                    self.stack.clear();
                }
                21 => {
                    // rmoveto (read top two operands to tolerate redundant width operands on subsequent contours)
                    self.check_width(true);
                    let slen = self.stack.len();
                    if slen >= 2 {
                        if self.open {
                            self.path.close();
                        }
                        self.x += self.stack[slen - 2];
                        self.y += self.stack[slen - 1];
                        self.path.move_to(self.x, self.y);
                        self.open = true;
                    }
                    self.stack.clear();
                }
                5 => {
                    // rlineto
                    let mut k = 0;
                    while k + 1 < self.stack.len() {
                        self.x += self.stack[k];
                        self.y += self.stack[k + 1];
                        self.path.line_to(self.x, self.y);
                        k += 2;
                    }
                    self.stack.clear();
                }
                6 => {
                    // hlineto (alternating dx, dy, ...)
                    let mut horiz = true;
                    for &d in &self.stack {
                        if horiz {
                            self.x += d;
                        } else {
                            self.y += d;
                        }
                        self.path.line_to(self.x, self.y);
                        horiz = !horiz;
                    }
                    self.stack.clear();
                }
                7 => {
                    // vlineto (alternating dy, dx, ...)
                    let mut horiz = false;
                    for &d in &self.stack {
                        if horiz {
                            self.x += d;
                        } else {
                            self.y += d;
                        }
                        self.path.line_to(self.x, self.y);
                        horiz = !horiz;
                    }
                    self.stack.clear();
                }
                8 => {
                    // rrcurveto
                    let mut k = 0;
                    while k + 5 < self.stack.len() {
                        let x1 = self.x + self.stack[k];
                        let y1 = self.y + self.stack[k + 1];
                        let x2 = x1 + self.stack[k + 2];
                        let y2 = y1 + self.stack[k + 3];
                        let x3 = x2 + self.stack[k + 4];
                        let y3 = y2 + self.stack[k + 5];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                        k += 6;
                    }
                    self.stack.clear();
                }
                24 => {
                    // rcurveline
                    let mut k = 0;
                    while k + 7 < self.stack.len() {
                        let x1 = self.x + self.stack[k];
                        let y1 = self.y + self.stack[k + 1];
                        let x2 = x1 + self.stack[k + 2];
                        let y2 = y1 + self.stack[k + 3];
                        let x3 = x2 + self.stack[k + 4];
                        let y3 = y2 + self.stack[k + 5];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                        k += 6;
                    }
                    if k + 1 < self.stack.len() {
                        self.x += self.stack[k];
                        self.y += self.stack[k + 1];
                        self.path.line_to(self.x, self.y);
                    }
                    self.stack.clear();
                }
                25 => {
                    // rlinecurve
                    let mut k = 0;
                    while k + 7 < self.stack.len() {
                        self.x += self.stack[k];
                        self.y += self.stack[k + 1];
                        self.path.line_to(self.x, self.y);
                        k += 2;
                    }
                    if k + 5 < self.stack.len() {
                        let x1 = self.x + self.stack[k];
                        let y1 = self.y + self.stack[k + 1];
                        let x2 = x1 + self.stack[k + 2];
                        let y2 = y1 + self.stack[k + 3];
                        let x3 = x2 + self.stack[k + 4];
                        let y3 = y2 + self.stack[k + 5];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                    }
                    self.stack.clear();
                }
                26 => {
                    // vvcurveto
                    let mut k = 0;
                    let mut dx1 = 0.0;
                    if self.stack.len() % 4 == 1 {
                        dx1 = self.stack[0];
                        k = 1;
                    }
                    while k + 3 < self.stack.len() {
                        let x1 = self.x + dx1;
                        let y1 = self.y + self.stack[k];
                        let x2 = x1 + self.stack[k + 1];
                        let y2 = y1 + self.stack[k + 2];
                        let x3 = x2;
                        let y3 = y2 + self.stack[k + 3];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                        dx1 = 0.0;
                        k += 4;
                    }
                    self.stack.clear();
                }
                27 => {
                    // hhcurveto
                    let mut k = 0;
                    let mut dy1 = 0.0;
                    if self.stack.len() % 4 == 1 {
                        dy1 = self.stack[0];
                        k = 1;
                    }
                    while k + 3 < self.stack.len() {
                        let x1 = self.x + self.stack[k];
                        let y1 = self.y + dy1;
                        let x2 = x1 + self.stack[k + 1];
                        let y2 = y1 + self.stack[k + 2];
                        let x3 = x2 + self.stack[k + 3];
                        let y3 = y2;
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                        dy1 = 0.0;
                        k += 4;
                    }
                    self.stack.clear();
                }
                30 | 31 => {
                    // vhcurveto (30) / hvcurveto (31)
                    let mut horiz = b0 == 31;
                    let mut k = 0;
                    while k + 3 < self.stack.len() {
                        let rem = self.stack.len() - k;
                        let extra = if rem == 5 { self.stack[k + 4] } else { 0.0 };
                        let (x1, y1, x2, y2, x3, y3) = if horiz {
                            let x1 = self.x + self.stack[k];
                            let y1 = self.y;
                            let x2 = x1 + self.stack[k + 1];
                            let y2 = y1 + self.stack[k + 2];
                            let x3 = x2 + extra;
                            let y3 = y2 + self.stack[k + 3];
                            (x1, y1, x2, y2, x3, y3)
                        } else {
                            let x1 = self.x;
                            let y1 = self.y + self.stack[k];
                            let x2 = x1 + self.stack[k + 1];
                            let y2 = y1 + self.stack[k + 2];
                            let x3 = x2 + self.stack[k + 3];
                            let y3 = y2 + extra;
                            (x1, y1, x2, y2, x3, y3)
                        };
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                        horiz = !horiz;
                        k += if rem == 5 { 5 } else { 4 };
                    }
                    self.stack.clear();
                }
                10 => {
                    // callsubr
                    if let Some(v) = self.stack.pop() {
                        if v.is_finite() {
                            let idx = (v as i64).saturating_add(Self::subr_bias(self.local_subrs.len()) as i64);
                            if idx >= 0 && (idx as usize) < self.local_subrs.len() {
                                let sub = self.font.slice_range(self.local_subrs[idx as usize]);
                                self.exec(sub, depth + 1);
                            }
                        }
                    }
                }
                29 => {
                    // callgsubr
                    if let Some(v) = self.stack.pop() {
                        if v.is_finite() {
                            let idx = (v as i64).saturating_add(Self::subr_bias(self.font.global_subrs.len()) as i64);
                            if idx >= 0 && (idx as usize) < self.font.global_subrs.len() {
                                let sub = self.font.slice_range(self.font.global_subrs[idx as usize]);
                                self.exec(sub, depth + 1);
                            }
                        }
                    }
                }
                11 => return, // return
                14 => {
                    // endchar (also handles deprecated 4/5-arg SEAC accented composite glyphs!)
                    if self.stack.len() >= 4 && depth == 0 && self.seac_depth < 2 {
                        let n = self.stack.len();
                        if !self.has_width && n >= 5 {
                            self.width = self.nominal_width_x + self.stack[0];
                            self.has_width = true;
                        }
                        let adx = self.stack[n - 4];
                        let ady = self.stack[n - 3];
                        let bchar = self.stack[n - 2] as u8;
                        let achar = self.stack[n - 1] as u8;
                        self.stack.clear();
                        if adx.is_finite() && ady.is_finite() {
                            if let Some(bname) = std_encoding_name(bchar) {
                                if let Some(&bgid) = self.font.name_to_gid.get(bname) {
                                    let (bp, _, _) =
                                        self.font.glyph_outline_unscaled_inner(bgid, self.seac_depth + 1);
                                    self.path
                                        .extend_transformed(&bp, crate::render::state::Matrix::IDENTITY);
                                }
                            }
                            if let Some(aname) = std_encoding_name(achar) {
                                if let Some(&agid) = self.font.name_to_gid.get(aname) {
                                    let (ap, _, _) =
                                        self.font.glyph_outline_unscaled_inner(agid, self.seac_depth + 1);
                                    self.path.extend_transformed(
                                        &ap,
                                        crate::render::state::Matrix([1.0, 0.0, 0.0, 1.0, adx, ady]),
                                    );
                                }
                            }
                        }
                        return;
                    }
                    if !self.has_width && !self.stack.is_empty() {
                        self.width = self.nominal_width_x + self.stack[0];
                        self.has_width = true;
                    }
                    return;
                }
                12 => {
                    if i < cs.len() {
                        let esc = cs[i];
                        i += 1;
                        match esc {
                            3 => {
                                // and
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 });
                                }
                            }
                            4 => {
                                // or
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 });
                                }
                            }
                            5 => {
                                // not
                                if let Some(a) = self.stack.pop() {
                                    self.stack.push(if a == 0.0 { 1.0 } else { 0.0 });
                                }
                            }
                            9 => {
                                // abs
                                if let Some(a) = self.stack.pop() {
                                    self.stack.push(a.abs());
                                }
                            }
                            10 => {
                                // add
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(a + b);
                                }
                            }
                            11 => {
                                // sub
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(a - b);
                                }
                            }
                            12 => {
                                // div
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(if b != 0.0 { a / b } else { 0.0 });
                                }
                            }
                            14 => {
                                // neg
                                if let Some(a) = self.stack.pop() {
                                    self.stack.push(-a);
                                }
                            }
                            15 => {
                                // eq
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(if a == b { 1.0 } else { 0.0 });
                                }
                            }
                            18 => {
                                // drop
                                self.stack.pop();
                            }
                            20 => {
                                // put
                                if self.stack.len() >= 2 {
                                    let idx_f = self.stack.pop().unwrap_or(-1.0);
                                    let val = self.stack.pop().unwrap_or(0.0);
                                    if idx_f >= 0.0 && idx_f.is_finite() {
                                        let idx = idx_f as usize;
                                        if idx < self.transient.len() {
                                            self.transient[idx] = val;
                                        }
                                    }
                                }
                            }
                            21 => {
                                // get
                                if let Some(v) = self.stack.pop() {
                                    let res = if v >= 0.0 && v.is_finite() {
                                        self.transient.get(v as usize).copied().unwrap_or(0.0)
                                    } else {
                                        0.0
                                    };
                                    self.stack.push(res);
                                }
                            }
                            22 => {
                                // ifelse
                                if self.stack.len() >= 4 {
                                    let v2 = self.stack.pop().unwrap_or(0.0);
                                    let v1 = self.stack.pop().unwrap_or(0.0);
                                    let s2 = self.stack.pop().unwrap_or(0.0);
                                    let s1 = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(if v1 <= v2 { s1 } else { s2 });
                                }
                            }
                            23 => {
                                // random (deterministic non-zero in (0, 1])
                                self.stack.push(0.5);
                            }
                            24 => {
                                // mul
                                if self.stack.len() >= 2 {
                                    let b = self.stack.pop().unwrap_or(0.0);
                                    let a = self.stack.pop().unwrap_or(0.0);
                                    self.stack.push(a * b);
                                }
                            }
                            26 => {
                                // sqrt
                                if let Some(a) = self.stack.pop() {
                                    self.stack.push(if a > 0.0 { a.sqrt() } else { 0.0 });
                                }
                            }
                            27 => {
                                // dup
                                if let Some(&a) = self.stack.last() {
                                    self.stack.push(a);
                                }
                            }
                            28 => {
                                // exch
                                let len = self.stack.len();
                                if len >= 2 {
                                    self.stack.swap(len - 1, len - 2);
                                }
                            }
                            29 => {
                                // index
                                if let Some(v) = self.stack.pop() {
                                    let idx = if v > 0.0 {
                                        (v.min(usize::MAX as f64)) as usize
                                    } else {
                                        0
                                    };
                                    let len = self.stack.len();
                                    if len > 0 {
                                        let pos = len.saturating_sub(1).saturating_sub(idx);
                                        self.stack.push(self.stack[pos]);
                                    }
                                }
                            }
                            30 => {
                                // roll
                                if self.stack.len() >= 2 {
                                    let j = self.stack.pop().unwrap_or(0.0) as i64;
                                    let n_raw = self.stack.pop().unwrap_or(0.0);
                                    let n = if n_raw > 0.0 {
                                        (n_raw.min(self.stack.len() as f64)) as usize
                                    } else {
                                        0
                                    };
                                    let len = self.stack.len();
                                    if n > 1 && n <= len {
                                        let slice = &mut self.stack[len - n..len];
                                        let shift = (-(j as i128)).rem_euclid(n as i128) as usize;
                                        slice.rotate_left(shift);
                                    }
                                }
                            }
                            34 => {
                                // hflex: dx1 dx2 dy2 dx3 dx4 dx5 dx6
                                if self.stack.len() >= 7 {
                                    let y0 = self.y;
                                    let x1 = self.x + self.stack[0];
                                    let y1 = y0;
                                    let x2 = x1 + self.stack[1];
                                    let y2 = y1 + self.stack[2];
                                    let x3 = x2 + self.stack[3];
                                    let y3 = y2;
                                    self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                                    let x4 = x3 + self.stack[4];
                                    let y4 = y3;
                                    let x5 = x4 + self.stack[5];
                                    let y5 = y0;
                                    let x6 = x5 + self.stack[6];
                                    let y6 = y0;
                                    self.path.cubic_to(x4, y4, x5, y5, x6, y6);
                                    self.x = x6;
                                    self.y = y6;
                                }
                                self.stack.clear();
                            }
                            35 => {
                                // flex: dx1 dy1 dx2 dy2 dx3 dy3 dx4 dy4 dx5 dy5 dx6 dy6 fd
                                if self.stack.len() >= 13 {
                                    let x1 = self.x + self.stack[0];
                                    let y1 = self.y + self.stack[1];
                                    let x2 = x1 + self.stack[2];
                                    let y2 = y1 + self.stack[3];
                                    let x3 = x2 + self.stack[4];
                                    let y3 = y2 + self.stack[5];
                                    self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                                    let x4 = x3 + self.stack[6];
                                    let y4 = y3 + self.stack[7];
                                    let x5 = x4 + self.stack[8];
                                    let y5 = y4 + self.stack[9];
                                    let x6 = x5 + self.stack[10];
                                    let y6 = y5 + self.stack[11];
                                    self.path.cubic_to(x4, y4, x5, y5, x6, y6);
                                    self.x = x6;
                                    self.y = y6;
                                }
                                self.stack.clear();
                            }
                            36 => {
                                // hflex1: dx1 dy1 dx2 dy2 dx3 dx4 dx5 dy5 dx6
                                if self.stack.len() >= 9 {
                                    let y0 = self.y;
                                    let x1 = self.x + self.stack[0];
                                    let y1 = y0 + self.stack[1];
                                    let x2 = x1 + self.stack[2];
                                    let y2 = y1 + self.stack[3];
                                    let x3 = x2 + self.stack[4];
                                    let y3 = y2;
                                    self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                                    let x4 = x3 + self.stack[5];
                                    let y4 = y3;
                                    let x5 = x4 + self.stack[6];
                                    let y5 = y4 + self.stack[7];
                                    let x6 = x5 + self.stack[8];
                                    let y6 = y0;
                                    self.path.cubic_to(x4, y4, x5, y5, x6, y6);
                                    self.x = x6;
                                    self.y = y6;
                                }
                                self.stack.clear();
                            }
                            37 => {
                                // flex1: dx1 dy1 dx2 dy2 dx3 dy3 dx4 dy4 dx5 dy5 d6
                                if self.stack.len() >= 11 {
                                    let x0 = self.x;
                                    let y0 = self.y;
                                    let x1 = x0 + self.stack[0];
                                    let y1 = y0 + self.stack[1];
                                    let x2 = x1 + self.stack[2];
                                    let y2 = y1 + self.stack[3];
                                    let x3 = x2 + self.stack[4];
                                    let y3 = y2 + self.stack[5];
                                    self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                                    let x4 = x3 + self.stack[6];
                                    let y4 = y3 + self.stack[7];
                                    let x5 = x4 + self.stack[8];
                                    let y5 = y4 + self.stack[9];
                                    let dx = x5 - x0;
                                    let dy = y5 - y0;
                                    let (x6, y6) = if dx.abs() > dy.abs() {
                                        (x5 + self.stack[10], y0)
                                    } else {
                                        (x0, y5 + self.stack[10])
                                    };
                                    self.path.cubic_to(x4, y4, x5, y5, x6, y6);
                                    self.x = x6;
                                    self.y = y6;
                                }
                                self.stack.clear();
                            }
                            _ => {
                                self.stack.clear();
                            }
                        }
                    }
                }
                28 => {
                    if i + 2 <= cs.len() {
                        let v = i16::from_be_bytes([cs[i], cs[i + 1]]) as f64;
                        self.stack.push(v);
                        i += 2;
                    }
                }
                255 => {
                    if i + 4 <= cs.len() {
                        let v = i32::from_be_bytes([cs[i], cs[i + 1], cs[i + 2], cs[i + 3]]) as f64
                            / 65536.0;
                        self.stack.push(v);
                        i += 4;
                    }
                }
                32..=246 => self.stack.push((b0 as i32 - 139) as f64),
                247..=250 => {
                    if i < cs.len() {
                        let b1 = cs[i] as i32;
                        i += 1;
                        self.stack.push(((b0 as i32 - 247) * 256 + b1 + 108) as f64);
                    }
                }
                251..=254 => {
                    if i < cs.len() {
                        let b1 = cs[i] as i32;
                        i += 1;
                        self.stack.push((-(b0 as i32 - 251) * 256 - b1 - 108) as f64);
                    }
                }
                _ => {}
            }
        }
    }
}

/// StandardEncoding glyph name lookup (Adobe Technical Note #5176 Appendix B) for deprecated Type 2 `endchar` SEAC.
pub(crate) fn std_encoding_name(code: u8) -> Option<&'static str> {
    match code {
        32 => Some("space"), 33 => Some("exclam"), 34 => Some("quotedbl"), 35 => Some("numbersign"),
        36 => Some("dollar"), 37 => Some("percent"), 38 => Some("ampersand"), 39 => Some("quoteright"),
        40 => Some("parenleft"), 41 => Some("parenright"), 42 => Some("asterisk"), 43 => Some("plus"),
        44 => Some("comma"), 45 => Some("hyphen"), 46 => Some("period"), 47 => Some("slash"),
        48 => Some("zero"), 49 => Some("one"), 50 => Some("two"), 51 => Some("three"),
        52 => Some("four"), 53 => Some("five"), 54 => Some("six"), 55 => Some("seven"),
        56 => Some("eight"), 57 => Some("nine"), 58 => Some("colon"), 59 => Some("semicolon"),
        60 => Some("less"), 61 => Some("equal"), 62 => Some("greater"), 63 => Some("question"),
        64 => Some("at"), 65 => Some("A"), 66 => Some("B"), 67 => Some("C"), 68 => Some("D"),
        69 => Some("E"), 70 => Some("F"), 71 => Some("G"), 72 => Some("H"), 73 => Some("I"),
        74 => Some("J"), 75 => Some("K"), 76 => Some("L"), 77 => Some("M"), 78 => Some("N"),
        79 => Some("O"), 80 => Some("P"), 81 => Some("Q"), 82 => Some("R"), 83 => Some("S"),
        84 => Some("T"), 85 => Some("U"), 86 => Some("V"), 87 => Some("W"), 88 => Some("X"),
        89 => Some("Y"), 90 => Some("Z"), 91 => Some("bracketleft"), 92 => Some("backslash"),
        93 => Some("bracketright"), 94 => Some("asciicircum"), 95 => Some("underscore"), 96 => Some("quoteleft"),
        97 => Some("a"), 98 => Some("b"), 99 => Some("c"), 100 => Some("d"), 101 => Some("e"),
        102 => Some("f"), 103 => Some("g"), 104 => Some("h"), 105 => Some("i"), 106 => Some("j"),
        107 => Some("k"), 108 => Some("l"), 109 => Some("m"), 110 => Some("n"), 111 => Some("o"),
        112 => Some("p"), 113 => Some("q"), 114 => Some("r"), 115 => Some("s"), 116 => Some("t"),
        117 => Some("u"), 118 => Some("v"), 119 => Some("w"), 120 => Some("x"), 121 => Some("y"),
        122 => Some("z"), 123 => Some("braceleft"), 124 => Some("bar"), 125 => Some("braceright"),
        126 => Some("asciitilde"),
        161 => Some("exclamdown"), 162 => Some("cent"), 163 => Some("sterling"), 164 => Some("fraction"),
        165 => Some("yen"), 166 => Some("florin"), 167 => Some("section"), 168 => Some("currency"),
        169 => Some("quotesingle"), 170 => Some("quotedblleft"), 171 => Some("guillemotleft"),
        172 => Some("guilsinglleft"), 173 => Some("guilsinglright"), 174 => Some("fi"), 175 => Some("fl"),
        177 => Some("endash"), 178 => Some("dagger"), 179 => Some("daggerdbl"), 180 => Some("periodcentered"),
        182 => Some("paragraph"), 183 => Some("bullet"), 184 => Some("quotesinglbase"), 185 => Some("quotedblbase"),
        186 => Some("quotedblright"), 187 => Some("guillemotright"), 188 => Some("ellipsis"),
        189 => Some("perthousand"), 191 => Some("questiondown"),
        193 => Some("grave"), 194 => Some("acute"), 195 => Some("circumflex"), 196 => Some("tilde"),
        197 => Some("macron"), 198 => Some("breve"), 199 => Some("dotaccent"), 200 => Some("dieresis"),
        202 => Some("ring"), 203 => Some("cedilla"), 205 => Some("hungarumlaut"), 206 => Some("ogonek"),
        207 => Some("caron"), 208 => Some("emdash"),
        225 => Some("AE"), 227 => Some("ordfeminine"), 232 => Some("Lslash"), 233 => Some("Oslash"),
        234 => Some("OE"), 235 => Some("ordmasculine"), 241 => Some("ae"), 245 => Some("dotlessi"),
        248 => Some("lslash"), 249 => Some("oslash"), 250 => Some("oe"), 251 => Some("germandbls"),
        _ => None,
    }
}
