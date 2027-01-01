// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use crate::pdf::lexer::is_whitespace;

/// Embedded CMap parser (ISO 32000 §9.7.5) with iterative non-recursive tokenization.
/// Immune to hostile `cmap_enorme` (4M `{` characters will never stack-overflow or hang!).

#[derive(Debug, Clone)]
pub struct CodeSpaceRange {
    pub len: usize, // 1..=4 bytes
    pub lo: u32,
    pub hi: u32,
}

#[derive(Debug, Clone)]
pub struct CidRange {
    pub len: usize,
    pub lo: u32,
    pub hi: u32,
    pub start_cid: u32,
    pub rank: u32,
    pub max_hi: u32,
}

impl CidRange {
    #[inline]
    pub fn new(len: usize, lo: u32, hi: u32, start_cid: u32) -> Self {
        Self {
            len,
            lo,
            hi,
            start_cid,
            rank: 0,
            max_hi: hi,
        }
    }

    #[inline]
    pub fn with_rank(len: usize, lo: u32, hi: u32, start_cid: u32, rank: u32) -> Self {
        Self {
            len,
            lo,
            hi,
            start_cid,
            rank,
            max_hi: hi,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CMap {
    pub wmode: u8, // 0 = horizontal, 1 = vertical
    pub has_explicit_wmode: bool,
    pub has_explicit_codespace: bool,
    pub next_rank: u32,
    pub is_identity: bool,
    pub codespaces: Vec<CodeSpaceRange>,
    /// Sorted, merged non-overlapping `(lo, hi)` codespace ranges indexed by `nbytes - 1` (`0..4`),
    /// enabling O(log N) lookup even on hostile 200k-range CMaps (`codigos_rangos`).
    pub codespaces_by_len: [Vec<(u32, u32)>; 4],
    /// Exact unmerged `(lo, hi)` codespace rectangles indexed by `nbytes - 1` (`0..4`) for exact
    /// per-byte ISO 32000-1 §9.7.6.2 bounds checking (e.g. `GBK2K-H` 2B `<8140>..<FEFE>` vs 4B `<81308130>..<FE39FE39>`).
    pub raw_codespaces_by_len: [Vec<(u32, u32)>; 4],
    pub cid_chars: HashMap<(usize, u32), u32>,
    pub cid_char_ranks: HashMap<(usize, u32), u32>,
    pub cid_ranges: Vec<CidRange>,
    /// ISO 32000-1 §9.7.6.2–§9.7.6.3 `notdefchar` / `notdefrange` fallback mappings (each range maps to a fixed single CID).
    pub notdef_chars: HashMap<(usize, u32), u32>,
    pub notdef_char_ranks: HashMap<(usize, u32), u32>,
    pub notdef_ranges: Vec<CidRange>,
    /// Zero-allocation static 2-byte `(lo, hi, start_cid)` ranges for predefined Adobe CMaps.
    pub static_2b: &'static [(u16, u16, u16)],
    /// Zero-allocation static 4-byte `(lo, hi, start_cid)` ranges (UTF-16BE surrogates, EUC-TW, GB18030).
    pub static_4b: &'static [(u32, u32, u16)],
    /// True when 4-byte codes are UTF-32BE scalar values (`Uni*-UTF32-H/V`) rather than UTF-16BE surrogates.
    pub utf32_4b: bool,
    /// True when variable 1..4-byte codes are UTF-8 sequences (`Uni*-UTF8-H/V`).
    pub utf8_mode: bool,
    /// Optional parent CMap name referenced via `/Name usecmap` (ISO 32000-1 §9.7.5.2).
    pub use_cmap: Option<String>,
}

impl Default for CMap {
    fn default() -> Self {
        Self {
            wmode: 0,
            has_explicit_wmode: false,
            has_explicit_codespace: false,
            next_rank: 1,
            is_identity: false,
            codespaces: Vec::new(),
            codespaces_by_len: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            raw_codespaces_by_len: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            cid_chars: HashMap::new(),
            cid_char_ranks: HashMap::new(),
            cid_ranges: Vec::new(),
            notdef_chars: HashMap::new(),
            notdef_char_ranks: HashMap::new(),
            notdef_ranges: Vec::new(),
            static_2b: &[],
            static_4b: &[],
            utf32_4b: false,
            utf8_mode: false,
            use_cmap: None,
        }
    }
}

/// Decode a UTF-16BE hex value from a ToUnicode `bfchar`/`bfrange` destination:
/// if it is a 4-byte surrogate pair (`0xD800..=0xDBFF` + `0xDC00..=0xDFFF`), decode to
/// its Unicode scalar value (`0x10000..=0x10FFFF`); otherwise return raw `val`.
#[inline]
fn decode_utf16be_hex(nbytes: usize, val: u32) -> u32 {
    if nbytes == 4 {
        let hi = (val >> 16) & 0xFFFF;
        let lo = val & 0xFFFF;
        if (0xD800..=0xDBFF).contains(&hi) && (0xDC00..=0xDFFF).contains(&lo) {
            return 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
        }
    }
    val
}

impl CMap {
    #[inline]
    fn alloc_rank(&mut self) -> u32 {
        let r = self.next_rank;
        self.next_rank = self.next_rank.saturating_add(1);
        r
    }

    pub fn identity_h() -> Self {
        let mut cm = Self {
            wmode: 0,
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            is_identity: true,
            codespaces: vec![CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            }],
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    pub fn identity_v() -> Self {
        let mut cm = Self {
            wmode: 1,
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            is_identity: true,
            codespaces: vec![CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            }],
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    /// Predefined UTF-16BE CJK CMap (`UniJIS-UTF16-H/V`, `UniGB-UTF16-H/V`, `UniCNS-UTF16-H/V`, `UniKS-UTF16-H/V`):
    /// handles both 2-byte BMP codes and 4-byte UTF-16BE surrogate pairs (`A2-ALTO-08` & `A2-MEDIO-12`).
    pub fn utf16_cjk(vertical: bool) -> Self {
        let mut cm = Self {
            wmode: if vertical { 1 } else { 0 },
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            is_identity: true,
            codespaces: vec![
                CodeSpaceRange { len: 2, lo: 0x0000, hi: 0xD7FF },
                CodeSpaceRange { len: 2, lo: 0xE000, hi: 0xFFFF },
                CodeSpaceRange { len: 4, lo: 0xD800DC00, hi: 0xDBFFDFFF },
            ],
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    /// Predefined official Adobe Unicode-to-CID CMap (`UniJIS-*`, `UniGB-*`, `UniCNS-*`, `UniKS-*`,
    /// supporting `-UTF16-H/V`, `-UCS2-H/V`, `-UTF32-H/V`, and `-UTF8-H/V` with zero heap copy of static ranges).
    pub fn from_adobe_uni(
        vertical: bool,
        is_ucs2: bool,
        is_utf32: bool,
        is_utf8: bool,
        static_2b: &'static [(u16, u16, u16)],
        static_4b: &'static [(u32, u32, u16)],
        diff_2b: &'static [(u16, u16, u16)],
        vert_2b: &'static [(u16, u16, u16)],
    ) -> Self {
        let codespaces = if is_utf8 {
            vec![
                CodeSpaceRange { len: 1, lo: 0x00, hi: 0x7F },
                CodeSpaceRange { len: 2, lo: 0xC280, hi: 0xDFBF },
                CodeSpaceRange { len: 3, lo: 0xE08080, hi: 0xEFBFBF },
                CodeSpaceRange { len: 4, lo: 0xF0808080, hi: 0xF48FBFBF },
            ]
        } else if is_utf32 {
            vec![CodeSpaceRange {
                len: 4,
                lo: 0x0000_0000,
                hi: 0x0010_FFFF,
            }]
        } else if is_ucs2 {
            vec![CodeSpaceRange {
                len: 2,
                lo: 0x0000,
                hi: 0xFFFF,
            }]
        } else {
            vec![
                CodeSpaceRange { len: 2, lo: 0x0000, hi: 0xD7FF },
                CodeSpaceRange { len: 2, lo: 0xE000, hi: 0xFFFF },
                CodeSpaceRange { len: 4, lo: 0xD800_DC00, hi: 0xDBFF_DFFF },
            ]
        };
        let mut cid_chars = HashMap::new();
        let insert_override = |map: &mut HashMap<(usize, u32), u32>, code16: u16, cid: u32| {
            if is_utf8 {
                let mut buf = [0u8; 4];
                if let Some(ch) = char::from_u32(code16 as u32) {
                    let s = ch.encode_utf8(&mut buf);
                    let mut v = 0u32;
                    for &b in s.as_bytes() {
                        v = (v << 8) | (b as u32);
                    }
                    map.insert((s.len(), v), cid);
                }
            } else {
                let key_len = if is_utf32 { 4usize } else { 2usize };
                map.insert((key_len, code16 as u32), cid);
            }
        };
        for &(lo, hi, cid0) in diff_2b {
            for code in lo..=hi {
                insert_override(&mut cid_chars, code, (cid0 as u32) + (code - lo) as u32);
            }
        }
        if vertical {
            for &(lo, hi, cid0) in vert_2b {
                for code in lo..=hi {
                    insert_override(&mut cid_chars, code, (cid0 as u32) + (code - lo) as u32);
                }
            }
        }
        let mut cm = Self {
            wmode: if vertical { 1 } else { 0 },
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            next_rank: 2,
            is_identity: false,
            codespaces,
            cid_chars,
            static_2b,
            static_4b,
            utf32_4b: is_utf32,
            utf8_mode: is_utf8,
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    /// Predefined 1-byte ASCII + 2-byte EUC/GBK/Big5/UHC CJK CMap (`A2-ALTO-08`):
    /// cleanly separates 1-byte ASCII (`0x00..=0x7F` -> CID `1..=95` for `0x20..=0x7E`) from 2-byte CJK codes
    /// so 1-byte ASCII strings are never mis-paired as 2-byte Identity-H codes, while preserving
    /// 2-byte CJK codes (instead of dropping them to CID 0).
    pub fn cjk_multibyte(vertical: bool, ascii_cid_base: u32, hi_lo: u32, hi_hi: u32) -> Self {
        let mut cm = Self {
            wmode: if vertical { 1 } else { 0 },
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            next_rank: 3,
            is_identity: false,
            codespaces: vec![
                CodeSpaceRange { len: 1, lo: 0x00, hi: 0x80 },
                CodeSpaceRange { len: 2, lo: hi_lo, hi: hi_hi },
            ],
            cid_ranges: vec![
                CidRange::with_rank(1, 0x20, 0x7E, ascii_cid_base, 1),
                CidRange::with_rank(2, hi_lo, hi_hi, hi_lo, 2),
            ],
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    /// Predefined Adobe-Japan1 Shift-JIS CMap (`90ms-RKSJ-H` / `90ms-RKSJ-V` / `90msp-RKSJ-*`).
    /// Maps 1-byte ASCII (`0x20..=0x7E` -> CID `1..=95`), 1-byte halfwidth Katakana
    /// (`0xA1..=0xDF` -> CID `326..=388`), and 2-byte Shift-JIS Kana/Fullwidth/Symbols to
    /// standard Adobe-Japan1 CIDs (ISO 32000-1 §9.7.5.2 Table 118).
    pub fn rksj(vertical: bool) -> Self {
        let codespaces = vec![
            CodeSpaceRange { len: 1, lo: 0x00, hi: 0x80 },
            CodeSpaceRange { len: 1, lo: 0xA0, hi: 0xDF },
            CodeSpaceRange { len: 1, lo: 0xFD, hi: 0xFF },
            CodeSpaceRange { len: 2, lo: 0x8140, hi: 0x9FFC },
            CodeSpaceRange { len: 2, lo: 0xE040, hi: 0xFCFC },
        ];
        let mut cid_ranges = vec![
            // 1-byte ASCII printable (0x20..=0x7E -> Adobe-Japan1 CID 1..=95)
            CidRange::with_rank(1, 0x20, 0x7E, 1, 1),
            // 1-byte halfwidth Katakana (0xA1..=0xDF -> CID 326..=388)
            CidRange::with_rank(1, 0xA1, 0xDF, 326, 2),
            // 2-byte Shift-JIS fullwidth digits (0x824F..=0x8258 -> CID 780..=789)
            CidRange::with_rank(2, 0x824F, 0x8258, 780, 3),
            // 2-byte Shift-JIS fullwidth uppercase Latin (0x8260..=0x8279 -> CID 790..=815)
            CidRange::with_rank(2, 0x8260, 0x8279, 790, 4),
            // 2-byte Shift-JIS fullwidth lowercase Latin (0x8281..=0x829A -> CID 816..=841)
            CidRange::with_rank(2, 0x8281, 0x829A, 816, 5),
            // 2-byte Shift-JIS Hiragana ぁ..ん (0x829F..=0x82F1 -> CID 842..=924)
            CidRange::with_rank(2, 0x829F, 0x82F1, 842, 6),
            // 2-byte Shift-JIS Katakana ァ..ミ (0x8340..=0x837E -> CID 925..=987)
            CidRange::with_rank(2, 0x8340, 0x837E, 925, 7),
            // 2-byte Shift-JIS Katakana ム..ヶ (0x8380..=0x8396 -> CID 988..=1010)
            CidRange::with_rank(2, 0x8380, 0x8396, 988, 8),
            // Common Shift-JIS punctuation block (0x8140..=0x817E -> CID 633..=695)
            CidRange::with_rank(2, 0x8140, 0x817E, 633, 9),
        ];
        let mut cid_chars = HashMap::new();
        if vertical {
            // Vertical punctuation forms in 90ms-RKSJ-V (Adobe-Japan1)
            cid_chars.insert((2, 0x8141), 7887); // 、
            cid_chars.insert((2, 0x8142), 7888); // 。
            cid_chars.insert((2, 0x815B), 7895); // ー
            cid_chars.insert((2, 0x8169), 7901); // （
            cid_chars.insert((2, 0x816A), 7902); // ）
            cid_chars.insert((2, 0x8175), 7911); // 「
            cid_chars.insert((2, 0x8176), 7912); // 」
            cid_chars.insert((2, 0x8177), 7913); // 『
            cid_chars.insert((2, 0x8178), 7914); // 』
            // Keep cid_ranges ordered after cid_chars overrides (decode_cids checks cid_chars first!)
            cid_ranges.push(CidRange::with_rank(1, 0x00, 0x1F, 0, 10));
        }
        let mut cm = Self {
            wmode: if vertical { 1 } else { 0 },
            has_explicit_wmode: true,
            has_explicit_codespace: true,
            next_rank: 12,
            is_identity: false,
            codespaces,
            cid_chars,
            cid_ranges,
            ..Self::default()
        };
        cm.finalize_ranges();
        cm
    }

    pub fn parse(data: &[u8]) -> Self {
        let mut cmap = Self::default();

        // Iterative flat tokenizer (ZERO recursion -> immune to `cmap_enorme`!)
        let mut toks: Vec<CMapTok> = Vec::new();
        let mut i = 0usize;
        let len = data.len();
        const MAX_TOKENS: usize = 4_000_000;

        while i < len && toks.len() < MAX_TOKENS {
            let b = data[i];
            if is_whitespace(b) {
                i += 1;
            } else if b == b'%' {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            } else if b == b'<' {
                if i + 1 < len && data[i + 1] == b'<' {
                    i += 2;
                } else {
                    i += 1;
                    let mut val = 0u32;
                    let mut nhex = 0usize;
                    while i < len && data[i] != b'>' {
                        let c = data[i];
                        i += 1;
                        let nib = match c {
                            b'0'..=b'9' => Some(c - b'0'),
                            b'a'..=b'f' => Some(c - b'a' + 10),
                            b'A'..=b'F' => Some(c - b'A' + 10),
                            _ => None,
                        };
                        if let Some(n) = nib {
                            if nhex < 8 {
                                val = (val << 4) | (n as u32);
                            }
                            nhex += 1;
                        }
                    }
                    if i < len && data[i] == b'>' {
                        i += 1;
                    }
                    let nbytes = ((nhex + 1) / 2).clamp(1, 4);
                    toks.push(CMapTok::Hex(nbytes, val));
                }
            } else if b == b'[' {
                toks.push(CMapTok::LBracket);
                i += 1;
            } else if b == b']' {
                toks.push(CMapTok::RBracket);
                i += 1;
            } else if b == b'>' || b == b'{' || b == b'}' {
                i += 1;
            } else if b == b'(' {
                // Skip literal string iteratively
                let mut depth = 1i32;
                i += 1;
                while i < len && depth > 0 {
                    match data[i] {
                        b'\\' => i += 2,
                        b'(' => {
                            depth += 1;
                            i += 1;
                        }
                        b')' => {
                            depth -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
            } else {
                let start = i;
                while i < len
                    && !is_whitespace(data[i])
                    && !matches!(
                        data[i],
                        b'<' | b'>' | b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'%'
                    )
                {
                    i += 1;
                }
                let word = &data[start..i];
                if let Ok(s) = std::str::from_utf8(word) {
                    if let Ok(n) = s.parse::<u32>() {
                        toks.push(CMapTok::Int(n));
                    } else {
                        toks.push(CMapTok::Word(s.to_string()));
                    }
                }
            }
        }

        let mut p = 0usize;
        while p < toks.len() {
            match &toks[p] {
                CMapTok::Word(w) if w == "usecmap" => {
                    if p > 0 {
                        if let CMapTok::Word(prev) = &toks[p - 1] {
                            let name = prev.strip_prefix('/').unwrap_or(prev);
                            if !name.is_empty() {
                                cmap.use_cmap = Some(name.to_string());
                            }
                        }
                    }
                    p += 1;
                }
                CMapTok::Word(w) if w == "/WMode" => {
                    if let Some(CMapTok::Int(m)) = toks.get(p + 1) {
                        cmap.wmode = (*m).min(1) as u8;
                        cmap.has_explicit_wmode = true;
                    }
                    p += 1;
                }
                CMapTok::Word(w) if w == "begincodespacerange" => {
                    p += 1;
                    while p + 1 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endcodespacerange") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l1, lo), CMapTok::Hex(_, hi)) = (&toks[p], &toks[p + 1])
                        {
                            cmap.has_explicit_codespace = true;
                            cmap.codespaces.push(CodeSpaceRange {
                                len: *l1,
                                lo: *lo,
                                hi: *hi,
                            });
                            p += 2;
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "beginbfchar" => {
                    p += 1;
                    while p + 1 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endbfchar") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, code), CMapTok::Hex(ul, uni)) = (&toks[p], &toks[p + 1])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.cid_chars.insert((*l, *code), decode_utf16be_hex(*ul, *uni));
                            cmap.cid_char_ranks.insert((*l, *code), rk);
                            p += 2;
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "beginbfrange" => {
                    p += 1;
                    while p + 2 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endbfrange") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, lo), CMapTok::Hex(_, hi), CMapTok::Hex(ul, uni)) =
                            (&toks[p], &toks[p + 1], &toks[p + 2])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.cid_ranges.push(CidRange::with_rank(
                                *l,
                                *lo,
                                *hi,
                                decode_utf16be_hex(*ul, *uni),
                                rk,
                            ));
                            p += 3;
                        } else if let (CMapTok::Hex(l, lo), CMapTok::Hex(_, hi), CMapTok::LBracket) =
                            (&toks[p], &toks[p + 1], &toks[p + 2])
                        {
                            let mut cur = *lo;
                            let end = *hi;
                            let len_b = *l;
                            p += 3;
                            while p < toks.len() {
                                if matches!(&toks[p], CMapTok::RBracket) {
                                    p += 1;
                                    break;
                                }
                                if let CMapTok::Hex(ul, uni) = &toks[p] {
                                    if cur <= end {
                                        let rk = cmap.alloc_rank();
                                        cmap.cid_chars
                                            .insert((len_b, cur), decode_utf16be_hex(*ul, *uni));
                                        cmap.cid_char_ranks.insert((len_b, cur), rk);
                                        cur = cur.saturating_add(1);
                                    }
                                }
                                p += 1;
                            }
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "begincidchar" => {
                    p += 1;
                    while p + 1 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endcidchar") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, code), CMapTok::Int(cid)) = (&toks[p], &toks[p + 1])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.cid_chars.insert((*l, *code), *cid);
                            cmap.cid_char_ranks.insert((*l, *code), rk);
                            p += 2;
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "begincidrange" => {
                    p += 1;
                    while p + 2 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endcidrange") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, lo), CMapTok::Hex(_, hi), CMapTok::Int(cid)) =
                            (&toks[p], &toks[p + 1], &toks[p + 2])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.cid_ranges
                                .push(CidRange::with_rank(*l, *lo, *hi, *cid, rk));
                            p += 3;
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "beginnotdefchar" => {
                    p += 1;
                    while p + 1 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endnotdefchar") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, code), CMapTok::Int(cid)) = (&toks[p], &toks[p + 1])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.notdef_chars.insert((*l, *code), *cid);
                            cmap.notdef_char_ranks.insert((*l, *code), rk);
                            p += 2;
                        } else {
                            p += 1;
                        }
                    }
                }
                CMapTok::Word(w) if w == "beginnotdefrange" => {
                    p += 1;
                    while p + 2 < toks.len() {
                        if matches!(&toks[p], CMapTok::Word(e) if e == "endnotdefrange") {
                            p += 1;
                            break;
                        }
                        if let (CMapTok::Hex(l, lo), CMapTok::Hex(_, hi), CMapTok::Int(cid)) =
                            (&toks[p], &toks[p + 1], &toks[p + 2])
                        {
                            let rk = cmap.alloc_rank();
                            cmap.notdef_ranges
                                .push(CidRange::with_rank(*l, *lo, *hi, *cid, rk));
                            p += 3;
                        } else {
                            p += 1;
                        }
                    }
                }
                _ => p += 1,
            }
        }

        if cmap.codespaces.is_empty() && cmap.use_cmap.is_none() {
            cmap.codespaces.push(CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            });
        }
        cmap.finalize_ranges();
        cmap
    }

    /// Inherit codespaces, character mappings and ranges from a parent CMap (`/UseCMap` / `usecmap`),
    /// preserving any child overrides across arbitrary 20..256-deep inheritance chains (`cmap_veinte_padres`).
    pub fn merge_base(&mut self, base: CMap) {
        if !self.has_explicit_wmode && base.has_explicit_wmode {
            self.wmode = base.wmode;
            self.has_explicit_wmode = true;
        }
        if !self.has_explicit_codespace {
            self.codespaces = base.codespaces;
            self.has_explicit_codespace = base.has_explicit_codespace;
        } else if base.has_explicit_codespace {
            self.codespaces.extend(base.codespaces);
        }

        // Shift all child definitions above `base.next_rank` so child `cidchar`s AND `cidrange`s
        // strictly outrank all ancestor definitions regardless of chain depth!
        let offset = base.next_rank.saturating_add(1);
        for (&k, _) in &self.cid_chars {
            let entry = self.cid_char_ranks.entry(k).or_insert(self.next_rank);
            *entry = entry.saturating_add(offset);
        }
        for r in &mut self.cid_ranges {
            r.rank = r.rank.saturating_add(offset);
        }
        for (&k, _) in &self.notdef_chars {
            let entry = self.notdef_char_ranks.entry(k).or_insert(self.next_rank);
            *entry = entry.saturating_add(offset);
        }
        for r in &mut self.notdef_ranges {
            r.rank = r.rank.saturating_add(offset);
        }
        self.next_rank = self.next_rank.saturating_add(offset);

        let base_default_rk = base.next_rank;
        for (k, v) in base.cid_chars {
            if !self.cid_chars.contains_key(&k) {
                let rk = base.cid_char_ranks.get(&k).copied().unwrap_or(base_default_rk);
                self.cid_chars.insert(k, v);
                self.cid_char_ranks.insert(k, rk);
            }
        }
        for (k, v) in base.notdef_chars {
            if !self.notdef_chars.contains_key(&k) {
                let rk = base
                    .notdef_char_ranks
                    .get(&k)
                    .copied()
                    .unwrap_or(base_default_rk);
                self.notdef_chars.insert(k, v);
                self.notdef_char_ranks.insert(k, rk);
            }
        }
        self.notdef_ranges.extend(base.notdef_ranges);
        if self.static_2b.is_empty() {
            self.static_2b = base.static_2b;
        }
        if self.static_4b.is_empty() {
            self.static_4b = base.static_4b;
            self.utf32_4b = base.utf32_4b;
            self.utf8_mode = base.utf8_mode;
        }
        if base.is_identity && self.cid_chars.is_empty() && self.cid_ranges.is_empty() {
            self.is_identity = true;
        } else {
            if base.is_identity {
                // Identity base covers 2-byte codes 0x0000..=0xFFFF -> CID == code at rank 0
                self.cid_ranges.push(CidRange::with_rank(2, 0, 0xffff, 0, 0));
            }
            self.cid_ranges.extend(base.cid_ranges);
        }
        if self.codespaces.is_empty() {
            self.codespaces.push(CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            });
        }
        self.finalize_ranges();
    }

    pub fn finalize_ranges(&mut self) {
        self.cid_ranges.sort_by_key(|r| (r.len, r.lo, r.rank));
        let mut cur_len = 0usize;
        let mut cur_max = 0u32;
        for r in &mut self.cid_ranges {
            if r.len != cur_len {
                cur_len = r.len;
                cur_max = r.hi;
            } else if r.hi > cur_max {
                cur_max = r.hi;
            }
            r.max_hi = cur_max;
        }

        self.notdef_ranges.sort_by_key(|r| (r.len, r.lo, r.rank));
        cur_len = 0;
        cur_max = 0;
        for r in &mut self.notdef_ranges {
            if r.len != cur_len {
                cur_len = r.len;
                cur_max = r.hi;
            } else if r.hi > cur_max {
                cur_max = r.hi;
            }
            r.max_hi = cur_max;
        }

        let mut by_len: [Vec<(u32, u32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut raw_by_len: [Vec<(u32, u32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for cs in &self.codespaces {
            if cs.len >= 1 && cs.len <= 4 && cs.lo <= cs.hi {
                by_len[cs.len - 1].push((cs.lo, cs.hi));
                if raw_by_len[cs.len - 1].len() < 4096 {
                    raw_by_len[cs.len - 1].push((cs.lo, cs.hi));
                }
            }
        }
        for v in &mut by_len {
            if v.len() > 1 {
                v.sort_unstable();
                let mut merged: Vec<(u32, u32)> = Vec::with_capacity(v.len());
                for &(lo, hi) in v.iter() {
                    if let Some(last) = merged.last_mut() {
                        if lo <= last.1.saturating_add(1) {
                            if hi > last.1 {
                                last.1 = hi;
                            }
                            continue;
                        }
                    }
                    merged.push((lo, hi));
                }
                *v = merged;
            }
        }
        self.codespaces_by_len = by_len;
        self.raw_codespaces_by_len = raw_by_len;
    }

    #[inline]
    fn code_in_byte_rect(nbytes: usize, val: u32, lo: u32, hi: u32) -> bool {
        for k in 0..nbytes {
            let shift = (k * 8) as u32;
            let b = (val >> shift) & 0xFF;
            let l = (lo >> shift) & 0xFF;
            let h = (hi >> shift) & 0xFF;
            if b < l || b > h {
                return false;
            }
        }
        true
    }

    #[inline]
    fn in_codespace(&self, nbytes: usize, val: u32) -> bool {
        if !(1..=4).contains(&nbytes) {
            return false;
        }
        let ranges = &self.codespaces_by_len[nbytes - 1];
        if ranges.is_empty() {
            return false;
        }
        let raw = &self.raw_codespaces_by_len[nbytes - 1];
        if nbytes >= 2 && raw.len() <= 256 {
            return raw
                .iter()
                .any(|&(lo, hi)| Self::code_in_byte_rect(nbytes, val, lo, hi));
        }
        let pos = ranges.partition_point(|&(lo, _)| lo <= val);
        pos > 0 && val <= ranges[pos - 1].1
    }

    #[inline]
    fn lookup_cid_ranked(&self, nbytes: usize, code: u32) -> Option<u32> {
        let mut best: Option<(u32, u32)> = self.cid_chars.get(&(nbytes, code)).map(|&c| {
            let rk = self
                .cid_char_ranks
                .get(&(nbytes, code))
                .copied()
                .unwrap_or(self.next_rank);
            (c, rk)
        });
        let idx = self
            .cid_ranges
            .partition_point(|r| (r.len, r.lo) <= (nbytes, code));
        let mut j = idx;
        while j > 0 {
            j -= 1;
            let r = &self.cid_ranges[j];
            if r.len != nbytes || r.max_hi < code {
                break;
            }
            if code >= r.lo && code <= r.hi {
                let cid = r.start_cid.wrapping_add(code - r.lo);
                if best.map_or(true, |(_, brk)| r.rank >= brk) {
                    best = Some((cid, r.rank));
                }
            }
        }
        if let Some((cid, _)) = best {
            return Some(cid);
        }
        self.lookup_static(nbytes, code)
    }

    #[inline]
    fn lookup_unicode_scalar_static(&self, cp: u32) -> Option<u32> {
        if cp <= 0xFFFF {
            if !self.static_2b.is_empty() {
                let pos = self
                    .static_2b
                    .partition_point(|&(lo, _, _)| (lo as u32) <= cp);
                if pos > 0 {
                    let (lo, hi, cid0) = self.static_2b[pos - 1];
                    if cp <= hi as u32 {
                        return Some((cid0 as u32) + (cp - lo as u32));
                    }
                }
            }
            return None;
        }
        if cp <= 0x10_FFFF && !self.static_4b.is_empty() {
            let u = cp - 0x10000;
            let surr = ((0xD800 + (u >> 10)) << 16) | (0xDC00 + (u & 0x3FF));
            let pos = self.static_4b.partition_point(|&(lo, _, _)| lo <= surr);
            if pos > 0 {
                let (lo, hi, cid0) = self.static_4b[pos - 1];
                if surr <= hi {
                    return Some((cid0 as u32) + (surr - lo));
                }
            }
        }
        None
    }

    #[inline]
    fn lookup_static(&self, nbytes: usize, code: u32) -> Option<u32> {
        if self.utf8_mode {
            let cp = match nbytes {
                1 => Some(code),
                2 => Some((((code >> 8) & 0x1F) << 6) | (code & 0x3F)),
                3 => Some((((code >> 16) & 0x0F) << 12) | (((code >> 8) & 0x3F) << 6) | (code & 0x3F)),
                4 => Some(
                    (((code >> 24) & 0x07) << 18)
                        | (((code >> 16) & 0x3F) << 12)
                        | (((code >> 8) & 0x3F) << 6)
                        | (code & 0x3F),
                ),
                _ => None,
            }?;
            return self.lookup_unicode_scalar_static(cp);
        }
        if nbytes == 2 && !self.static_2b.is_empty() {
            let pos = self
                .static_2b
                .partition_point(|&(lo, _, _)| (lo as u32) <= code);
            if pos > 0 {
                let (lo, hi, cid0) = self.static_2b[pos - 1];
                if code <= hi as u32 {
                    return Some((cid0 as u32) + (code - lo as u32));
                }
            }
            return None;
        }
        if nbytes == 4 {
            if self.utf32_4b {
                return self.lookup_unicode_scalar_static(code);
            }
            if !self.static_4b.is_empty() {
                let pos = self.static_4b.partition_point(|&(lo, _, _)| lo <= code);
                if pos > 0 {
                    let (lo, hi, cid0) = self.static_4b[pos - 1];
                    if code <= hi {
                        return Some((cid0 as u32) + (code - lo));
                    }
                }
            }
        }
        None
    }

    /// ISO 32000-1 §9.7.6.3 `notdefchar` / `notdefrange` fallback: every code in a matching
    /// `notdefrange` maps to the SINGLE fixed `start_cid` (unlike `cidrange`, it does NOT increment).
    #[inline]
    fn lookup_notdef(&self, nbytes: usize, code: u32) -> Option<u32> {
        let mut best: Option<(u32, u32)> = self.notdef_chars.get(&(nbytes, code)).map(|&c| {
            let rk = self
                .notdef_char_ranks
                .get(&(nbytes, code))
                .copied()
                .unwrap_or(self.next_rank);
            (c, rk)
        });
        if !self.notdef_ranges.is_empty() {
            let idx = self
                .notdef_ranges
                .partition_point(|r| (r.len, r.lo) <= (nbytes, code));
            let mut j = idx;
            while j > 0 {
                j -= 1;
                let r = &self.notdef_ranges[j];
                if r.len != nbytes || r.max_hi < code {
                    break;
                }
                if code >= r.lo && code <= r.hi && Self::code_in_byte_rect(nbytes, code, r.lo, r.hi)
                {
                    if best.map_or(true, |(_, brk)| r.rank >= brk) {
                        best = Some((r.start_cid, r.rank));
                    }
                }
            }
        }
        best.map(|(c, _)| c)
    }

    /// Map a single character code to its mapped value (CID or Unicode for ToUnicode CMaps).
    pub fn map_code(&self, code: u32) -> Option<u32> {
        for nbytes in 1..=4usize {
            if let Some(v) = self.lookup_cid_ranked(nbytes, code) {
                return Some(v);
            }
        }
        for nbytes in 1..=4usize {
            if let Some(v) = self.lookup_notdef(nbytes, code) {
                return Some(v);
            }
        }
        None
    }

    /// Decode a PDF string byte slice into a sequence of `(char_code, cid)` pairs.
    pub fn decode_cids(&self, bytes: &[u8]) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        if self.is_identity {
            let mut i = 0;
            while i + 1 < bytes.len() {
                let cid = ((bytes[i] as u32) << 8) | (bytes[i + 1] as u32);
                out.push((cid, cid));
                i += 2;
            }
            return out;
        }

        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            for nbytes in 1..=4usize {
                if i + nbytes > bytes.len() {
                    break;
                }
                let mut val = 0u32;
                for k in 0..nbytes {
                    val = (val << 8) | (bytes[i + k] as u32);
                }
                if self.in_codespace(nbytes, val) {
                    matched = Some((nbytes, val));
                    break;
                }
            }
            let (nbytes, code) = matched.unwrap_or((1, bytes[i] as u32));
            i += nbytes;

            let cid = if let Some(c) = self.lookup_cid_ranked(nbytes, code) {
                c
            } else if let Some(c) = self.lookup_notdef(nbytes, code) {
                c
            } else {
                0
            };
            out.push((code, cid));
        }
        out
    }
}

enum CMapTok {
    Hex(usize, u32),
    Int(u32),
    Word(String),
    LBracket,
    RBracket,
}
