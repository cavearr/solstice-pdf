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
}

#[derive(Debug, Clone)]
pub struct CMap {
    pub wmode: u8, // 0 = horizontal, 1 = vertical
    pub is_identity: bool,
    pub codespaces: Vec<CodeSpaceRange>,
    pub cid_chars: HashMap<(usize, u32), u32>,
    pub cid_ranges: Vec<CidRange>,
}

impl CMap {
    pub fn identity_h() -> Self {
        Self {
            wmode: 0,
            is_identity: true,
            codespaces: vec![CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            }],
            cid_chars: HashMap::new(),
            cid_ranges: Vec::new(),
        }
    }

    pub fn identity_v() -> Self {
        Self {
            wmode: 1,
            is_identity: true,
            codespaces: vec![CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            }],
            cid_chars: HashMap::new(),
            cid_ranges: Vec::new(),
        }
    }

    pub fn parse(data: &[u8]) -> Self {
        let mut cmap = Self {
            wmode: 0,
            is_identity: false,
            codespaces: Vec::new(),
            cid_chars: HashMap::new(),
            cid_ranges: Vec::new(),
        };

        // Iterative flat tokenizer (ZERO recursion -> immune to `cmap_enorme`!)
        let mut toks: Vec<CMapTok> = Vec::new();
        let mut i = 0usize;
        let len = data.len();
        const MAX_TOKENS: usize = 200_000;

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
                CMapTok::Word(w) if w == "/WMode" => {
                    if let Some(CMapTok::Int(m)) = toks.get(p + 1) {
                        cmap.wmode = (*m).min(1) as u8;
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
                        if let (CMapTok::Hex(l, code), CMapTok::Hex(_, uni)) = (&toks[p], &toks[p + 1])
                        {
                            cmap.cid_chars.insert((*l, *code), *uni);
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
                        if let (CMapTok::Hex(l, lo), CMapTok::Hex(_, hi), CMapTok::Hex(_, uni)) =
                            (&toks[p], &toks[p + 1], &toks[p + 2])
                        {
                            cmap.cid_ranges.push(CidRange {
                                len: *l,
                                lo: *lo,
                                hi: *hi,
                                start_cid: *uni,
                            });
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
                                if let CMapTok::Hex(_, uni) = &toks[p] {
                                    if cur <= end {
                                        cmap.cid_chars.insert((len_b, cur), *uni);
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
                            cmap.cid_chars.insert((*l, *code), *cid);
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
                            cmap.cid_ranges.push(CidRange {
                                len: *l,
                                lo: *lo,
                                hi: *hi,
                                start_cid: *cid,
                            });
                            p += 3;
                        } else {
                            p += 1;
                        }
                    }
                }
                _ => p += 1,
            }
        }

        if cmap.codespaces.is_empty() {
            cmap.codespaces.push(CodeSpaceRange {
                len: 2,
                lo: 0,
                hi: 0xffff,
            });
        }
        cmap
    }

    /// Map a single character code to its mapped value (CID or Unicode for ToUnicode CMaps).
    pub fn map_code(&self, code: u32) -> Option<u32> {
        for nbytes in 1..=4usize {
            if let Some(&v) = self.cid_chars.get(&(nbytes, code)) {
                return Some(v);
            }
            if let Some(r) = self
                .cid_ranges
                .iter()
                .find(|r| r.len == nbytes && code >= r.lo && code <= r.hi)
            {
                return Some(r.start_cid + (code - r.lo));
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
                if self
                    .codespaces
                    .iter()
                    .any(|cs| cs.len == nbytes && val >= cs.lo && val <= cs.hi)
                {
                    matched = Some((nbytes, val));
                    break;
                }
            }
            let (nbytes, code) = matched.unwrap_or((1, bytes[i] as u32));
            i += nbytes;

            let cid = if let Some(&c) = self.cid_chars.get(&(nbytes, code)) {
                c
            } else if let Some(r) = self
                .cid_ranges
                .iter()
                .find(|r| r.len == nbytes && code >= r.lo && code <= r.hi)
            {
                r.start_cid + (code - r.lo)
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
