// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};
use crate::pdf::object::{PdfObj, PdfStream};

pub const MAX_PARSE_DEPTH: usize = 2048;
pub const MAX_NAME_LEN: usize = 65536;
pub const MAX_STRING_LEN: usize = 64 * 1024 * 1024;
pub const MAX_ARRAY_LEN: usize = 4 * 1024 * 1024;
pub const MAX_DICT_ENTRIES: usize = 1024 * 1024;

/// 256-byte PDF character class LUT: bit 0 = whitespace, bit 1 = delimiter.
pub const PDF_CHAR_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    t[0x00] = 1; t[0x09] = 1; t[0x0a] = 1; t[0x0c] = 1; t[0x0d] = 1; t[0x20] = 1;
    t[b'(' as usize] = 2; t[b')' as usize] = 2;
    t[b'<' as usize] = 2; t[b'>' as usize] = 2;
    t[b'[' as usize] = 2; t[b']' as usize] = 2;
    t[b'{' as usize] = 2; t[b'}' as usize] = 2;
    t[b'/' as usize] = 2; t[b'%' as usize] = 2;
    t
};

#[inline(always)]
pub fn is_whitespace(b: u8) -> bool {
    const WS_MASK: u64 = (1u64 << 0) | (1u64 << 9) | (1u64 << 10) | (1u64 << 12) | (1u64 << 13) | (1u64 << 32);
    b <= 32 && ((WS_MASK >> b) & 1) != 0
}

#[inline(always)]
pub fn is_delimiter(b: u8) -> bool {
    (PDF_CHAR_CLASS[b as usize] & 2) != 0
}

#[inline(always)]
pub fn is_ws_or_delim(b: u8) -> bool {
    PDF_CHAR_CLASS[b as usize] != 0
}

#[inline(always)]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub struct Lexer<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> Lexer<'a> {
    #[inline]
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos: pos.min(data.len()),
        }
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    pub fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    #[inline]
    pub fn skip_ws_and_comments(&mut self) {
        let data = self.data;
        let len = data.len();
        let mut p = self.pos;
        while p < len {
            let b = data[p];
            if is_whitespace(b) {
                p += 1;
            } else if b == b'%' {
                p += 1;
                while p < len && data[p] != b'\n' && data[p] != b'\r' {
                    p += 1;
                }
            } else {
                break;
            }
        }
        self.pos = p;
    }

    /// Read a PDF Name token (leading `/` already expected at `self.pos`), decoding `#xx` escapes.
    pub fn read_name(&mut self) -> Result<Vec<u8>> {
        if self.peek() != Some(b'/') {
            return Err(PdfError::Syntax("expected '/' for name".into()));
        }
        self.pos += 1;
        let mut out = Vec::with_capacity(16);
        let data = self.data;
        let len = data.len();
        while self.pos < len {
            let b = data[self.pos];
            if is_whitespace(b) || is_delimiter(b) {
                break;
            }
            if b == b'#' && self.pos + 2 < len {
                if let (Some(hi), Some(lo)) = (hex_val(data[self.pos + 1]), hex_val(data[self.pos + 2]))
                {
                    if out.len() < MAX_NAME_LEN {
                        out.push((hi << 4) | lo);
                    }
                    self.pos += 3;
                    continue;
                }
            }
            if out.len() < MAX_NAME_LEN {
                out.push(b);
            }
            self.pos += 1;
        }
        Ok(out)
    }

    /// Read a literal string `(...)`.
    pub fn read_literal_string(&mut self) -> Result<Vec<u8>> {
        if self.peek() != Some(b'(') {
            return Err(PdfError::Syntax("expected '(' for string".into()));
        }
        self.pos += 1;
        let mut out = Vec::new();
        let mut depth: i32 = 1;
        let data = self.data;
        let len = data.len();

        while self.pos < len && depth > 0 {
            let b = data[self.pos];
            self.pos += 1;
            match b {
                b'(' => {
                    depth += 1;
                    if out.len() < MAX_STRING_LEN {
                        out.push(b'(');
                    }
                }
                b')' => {
                    depth -= 1;
                    if depth > 0 && out.len() < MAX_STRING_LEN {
                        out.push(b')');
                    }
                }
                b'\\' => {
                    if self.pos >= len {
                        break;
                    }
                    let esc = data[self.pos];
                    self.pos += 1;
                    let ch = match esc {
                        b'n' => Some(b'\n'),
                        b'r' => Some(b'\r'),
                        b't' => Some(b'\t'),
                        b'b' => Some(0x08),
                        b'f' => Some(0x0c),
                        b'(' => Some(b'('),
                        b')' => Some(b')'),
                        b'\\' => Some(b'\\'),
                        b'\r' => {
                            if self.pos < len && data[self.pos] == b'\n' {
                                self.pos += 1;
                            }
                            None
                        }
                        b'\n' => None,
                        b'0'..=b'7' => {
                            let mut val = (esc - b'0') as u16;
                            for _ in 0..2 {
                                if self.pos < len && matches!(data[self.pos], b'0'..=b'7') {
                                    val = (val << 3) | ((data[self.pos] - b'0') as u16);
                                    self.pos += 1;
                                } else {
                                    break;
                                }
                            }
                            Some((val & 0xff) as u8)
                        }
                        other => Some(other),
                    };
                    if let Some(c) = ch {
                        if out.len() < MAX_STRING_LEN {
                            out.push(c);
                        }
                    }
                }
                b'\r' => {
                    if self.pos < len && data[self.pos] == b'\n' {
                        self.pos += 1;
                    }
                    if out.len() < MAX_STRING_LEN {
                        out.push(b'\n');
                    }
                }
                _ => {
                    if out.len() < MAX_STRING_LEN {
                        out.push(b);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Read a hex string `<...>`.
    pub fn read_hex_string(&mut self) -> Result<Vec<u8>> {
        if self.peek() != Some(b'<') {
            return Err(PdfError::Syntax("expected '<' for hex string".into()));
        }
        self.pos += 1;
        let mut out = Vec::new();
        let mut hi: Option<u8> = None;
        let data = self.data;
        let len = data.len();

        while self.pos < len {
            let b = data[self.pos];
            self.pos += 1;
            if b == b'>' {
                break;
            }
            if is_whitespace(b) {
                continue;
            }
            if let Some(nib) = hex_val(b) {
                if let Some(h) = hi.take() {
                    if out.len() < MAX_STRING_LEN {
                        out.push((h << 4) | nib);
                    }
                } else {
                    hi = Some(nib);
                }
            }
        }
        if let Some(h) = hi {
            if out.len() < MAX_STRING_LEN {
                out.push(h << 4);
            }
        }
        Ok(out)
    }

    /// Read a regular token (keyword or number).
    #[inline]
    pub fn read_word(&mut self) -> &'a [u8] {
        let start = self.pos;
        let data = self.data;
        let len = data.len();
        while self.pos < len {
            let b = data[self.pos];
            if is_whitespace(b) || is_delimiter(b) {
                break;
            }
            self.pos += 1;
        }
        &data[start..self.pos]
    }

    /// Parse a single PDF object (not indirect `N G obj` wrapper, though handles `N G R` references).
    pub fn parse_obj(&mut self) -> Result<PdfObj> {
        self.parse_obj_depth(0)
    }

    /// Iterative O(1)-stack PDF object parser supporting deep array/dictionary nesting
    /// up to `MAX_PARSE_DEPTH` without consuming Rust/WASM call-stack frames.
    pub fn parse_obj_depth(&mut self, initial_depth: usize) -> Result<PdfObj> {
        enum Container {
            Array(Vec<PdfObj>),
            Dict(Vec<(Vec<u8>, PdfObj)>, Option<Vec<u8>>),
        }

        if initial_depth > MAX_PARSE_DEPTH {
            return Err(PdfError::Limit("object nesting depth exceeded".into()));
        }

        let mut stack: Vec<Container> = Vec::new();

        macro_rules! finish_value {
            ($val:expr) => {{
                let completed = $val;
                loop {
                    match stack.last_mut() {
                        None => return Ok(completed),
                        Some(Container::Array(items)) => {
                            items.push(completed);
                            break;
                        }
                        Some(Container::Dict(entries, pending_key)) => {
                            if let Some(k) = pending_key.take() {
                                entries.push((k, completed));
                                break;
                            } else {
                                return Ok(completed);
                            }
                        }
                    }
                }
            }};
        }

        loop {
            let cur_stack_len = stack.len();
            match stack.last_mut() {
                None => {
                    self.skip_ws_and_comments();
                    let Some(b) = self.peek() else {
                        return Err(PdfError::Syntax(
                            "unexpected EOF while parsing object".into(),
                        ));
                    };
                    if b == b'<' && self.pos + 1 < self.data.len() && self.data[self.pos + 1] == b'<' {
                        if initial_depth + 1 > MAX_PARSE_DEPTH {
                            return Err(PdfError::Limit("object nesting depth exceeded".into()));
                        }
                        self.pos += 2;
                        stack.push(Container::Dict(Vec::new(), None));
                    } else if b == b'[' {
                        if initial_depth + 1 > MAX_PARSE_DEPTH {
                            return Err(PdfError::Limit("object nesting depth exceeded".into()));
                        }
                        self.pos += 1;
                        stack.push(Container::Array(Vec::new()));
                    } else {
                        return self.parse_scalar_obj();
                    }
                }
                Some(Container::Array(items)) => {
                    self.skip_ws_and_comments();
                    match self.peek() {
                        None => {
                            let Some(Container::Array(done)) = stack.pop() else {
                                unreachable!()
                            };
                            finish_value!(PdfObj::Array(done));
                        }
                        Some(b']') => {
                            self.pos += 1;
                            let Some(Container::Array(done)) = stack.pop() else {
                                unreachable!()
                            };
                            finish_value!(PdfObj::Array(done));
                        }
                        Some(b'<')
                            if self.pos + 1 < self.data.len()
                                && self.data[self.pos + 1] == b'<' =>
                        {
                            if items.len() >= MAX_ARRAY_LEN {
                                return Err(PdfError::Limit("array length limit exceeded".into()));
                            }
                            if initial_depth + cur_stack_len + 1 > MAX_PARSE_DEPTH {
                                return Err(PdfError::Limit("object nesting depth exceeded".into()));
                            }
                            self.pos += 2;
                            stack.push(Container::Dict(Vec::new(), None));
                        }
                        Some(b'[') => {
                            if items.len() >= MAX_ARRAY_LEN {
                                return Err(PdfError::Limit("array length limit exceeded".into()));
                            }
                            if initial_depth + cur_stack_len + 1 > MAX_PARSE_DEPTH {
                                return Err(PdfError::Limit("object nesting depth exceeded".into()));
                            }
                            self.pos += 1;
                            stack.push(Container::Array(Vec::new()));
                        }
                        Some(_) => {
                            if items.len() >= MAX_ARRAY_LEN {
                                return Err(PdfError::Limit("array length limit exceeded".into()));
                            }
                            let before = self.pos;
                            match self.parse_scalar_obj() {
                                Ok(obj) => items.push(obj),
                                Err(PdfError::Syntax(_)) => {
                                    // Tolerate stray operator keywords inside broken PDF arrays (e.g. `[(A) 0.0 Tc -250 (B)] TJ`)
                                    if self.pos == before {
                                        let _ = self.read_word();
                                        if self.pos == before {
                                            self.pos += 1;
                                        }
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                Some(Container::Dict(entries, pending_key)) => {
                    self.skip_ws_and_comments();
                    if self.pos + 1 < self.data.len()
                        && self.data[self.pos] == b'>'
                        && self.data[self.pos + 1] == b'>'
                    {
                        self.pos += 2;
                        let Some(Container::Dict(done, _)) = stack.pop() else {
                            unreachable!()
                        };
                        finish_value!(PdfObj::Dict(crate::pdf::object::PdfDict::new(done)));
                        continue;
                    }
                    if self.is_eof() {
                        let Some(Container::Dict(done, _)) = stack.pop() else {
                            unreachable!()
                        };
                        finish_value!(PdfObj::Dict(crate::pdf::object::PdfDict::new(done)));
                        continue;
                    }
                    if self.peek() != Some(b'/') {
                        // Skip stray token or delimiter; guarantee forward progress!
                        let before = self.pos;
                        let _ = self.read_word();
                        if self.pos == before {
                            self.pos += 1;
                        }
                        continue;
                    }
                    if entries.len() >= MAX_DICT_ENTRIES {
                        return Err(PdfError::Limit("dict entry limit exceeded".into()));
                    }
                    let key = self.read_name()?;
                    self.skip_ws_and_comments();
                    if self.pos + 1 < self.data.len()
                        && self.data[self.pos] == b'>'
                        && self.data[self.pos + 1] == b'>'
                    {
                        entries.push((key, PdfObj::Null));
                        self.pos += 2;
                        let Some(Container::Dict(done, _)) = stack.pop() else {
                            unreachable!()
                        };
                        finish_value!(PdfObj::Dict(crate::pdf::object::PdfDict::new(done)));
                        continue;
                    }
                    let Some(vb) = self.peek() else {
                        return Err(PdfError::Syntax(
                            "unexpected EOF while parsing object".into(),
                        ));
                    };
                    if vb == b'<'
                        && self.pos + 1 < self.data.len()
                        && self.data[self.pos + 1] == b'<'
                    {
                        if initial_depth + cur_stack_len + 1 > MAX_PARSE_DEPTH {
                            return Err(PdfError::Limit("object nesting depth exceeded".into()));
                        }
                        *pending_key = Some(key);
                        self.pos += 2;
                        stack.push(Container::Dict(Vec::new(), None));
                    } else if vb == b'[' {
                        if initial_depth + cur_stack_len + 1 > MAX_PARSE_DEPTH {
                            return Err(PdfError::Limit("object nesting depth exceeded".into()));
                        }
                        *pending_key = Some(key);
                        self.pos += 1;
                        stack.push(Container::Array(Vec::new()));
                    } else {
                        let val = self.parse_scalar_obj()?;
                        entries.push((key, val));
                    }
                }
            }
        }
    }

    fn parse_scalar_obj(&mut self) -> Result<PdfObj> {
        let b = match self.peek() {
            Some(b) => b,
            None => return Err(PdfError::Syntax("unexpected EOF while parsing object".into())),
        };
        match b {
            b'/' => Ok(PdfObj::Name(self.read_name()?)),
            b'(' => Ok(PdfObj::Str(self.read_literal_string()?)),
            b'<' => Ok(PdfObj::Str(self.read_hex_string()?)),
            b']' | b'>' => Err(PdfError::Syntax(format!(
                "unexpected delimiter '{}'",
                b as char
            ))),
            _ => {
                let saved = self.pos;
                let word = self.read_word();
                if word.is_empty() {
                    self.pos += 1;
                    return Err(PdfError::Syntax("unexpected byte".into()));
                }
                match word {
                    b"true" => return Ok(PdfObj::Bool(true)),
                    b"false" => return Ok(PdfObj::Bool(false)),
                    b"null" => return Ok(PdfObj::Null),
                    _ => {}
                }
                // Try integer + potential indirect reference `N G R`
                if let Some(n) = parse_i64_strict(word) {
                    if n >= 0 && n <= u32::MAX as i64 {
                        let after_first = self.pos;
                        self.skip_ws_and_comments();
                        let w2 = self.read_word();
                        if let Some(g) = parse_i64_strict(w2) {
                            if g >= 0 && g <= u16::MAX as i64 {
                                self.skip_ws_and_comments();
                                let w3 = self.read_word();
                                if w3 == b"R" {
                                    return Ok(PdfObj::Ref(n as u32, g as u16));
                                }
                            }
                        }
                        self.pos = after_first;
                    }
                    return Ok(PdfObj::Int(n));
                }
                if let Some(r) = parse_f64_pdf(word) {
                    return Ok(PdfObj::Real(r));
                }
                self.pos = saved;
                Err(PdfError::Syntax(format!(
                    "unexpected token '{}'",
                    String::from_utf8_lossy(word)
                )))
            }
        }
    }

    /// Parse an indirect object `N G obj <obj> [stream ... endstream] endobj`.
    /// `resolve_len` is an optional callback to resolve an indirect `/Length` reference safely.
    pub fn parse_indirect_obj<F>(&mut self, resolve_len: F) -> Result<(u32, u16, PdfObj)>
    where
        F: Fn(u32, u16) -> Option<i64>,
    {
        self.skip_ws_and_comments();
        let w_num = self.read_word();
        let obj_num = parse_i64_strict(w_num)
            .filter(|&v| v >= 0 && v <= u32::MAX as i64)
            .ok_or_else(|| PdfError::Syntax("expected object number".into()))?
            as u32;
        self.skip_ws_and_comments();
        let w_gen = self.read_word();
        let gen_num = parse_i64_strict(w_gen)
            .filter(|&v| v >= 0 && v <= u16::MAX as i64)
            .ok_or_else(|| PdfError::Syntax("expected generation number".into()))?
            as u16;
        self.skip_ws_and_comments();
        let w_obj = self.read_word();
        if w_obj != b"obj" {
            return Err(PdfError::Syntax(format!(
                "expected 'obj', got '{}'",
                String::from_utf8_lossy(w_obj)
            )));
        }

        self.skip_ws_and_comments();
        // Handle empty `N G obj endobj`
        if self.data[self.pos..].starts_with(b"endobj") {
            return Ok((obj_num, gen_num, PdfObj::Null));
        }

        let mut obj = self.parse_obj()?;
        self.skip_ws_and_comments();

        if let PdfObj::Dict(dict) = obj {
            let after_dict = self.pos;
            let kw = self.read_word();
            if kw == b"stream" {
                // Resolve /Length first (before consuming EOL) so we can disambiguate corrupted
                // 3-byte `stream\r\r\n` line endings cleanly (`4872903.pdf`).
                let raw_declared_len: Option<usize> = match dict.get(b"Length") {
                    Some(PdfObj::Int(n)) if *n >= 0 => Some(*n as usize),
                    Some(PdfObj::Ref(rn, rg)) => {
                        if *rn == obj_num {
                            // Self-referential /Length (hostile `longitud_propia`)
                            None
                        } else {
                            resolve_len(*rn, *rg).filter(|&v| v >= 0).map(|v| v as usize)
                        }
                    }
                    _ => None,
                };

                // ISO 32000 §7.3.8.1: skip optional spaces/tabs before EOL (`A2-BAJO-11`), then CRLF/LF/CR
                let mut sp = self.pos;
                while sp < self.data.len() && (self.data[sp] == b' ' || self.data[sp] == b'\t') {
                    sp += 1;
                }
                if sp < self.data.len() && (self.data[sp] == b'\r' || self.data[sp] == b'\n') {
                    self.pos = sp;
                }
                if self.pos < self.data.len() && self.data[self.pos] == b'\r' {
                    if self.pos + 2 < self.data.len()
                        && self.data[self.pos + 1] == b'\r'
                        && self.data[self.pos + 2] == b'\n'
                    {
                        let prefer_3 = match raw_declared_len {
                            Some(dl) => {
                                let p1 = self.pos.saturating_add(1).saturating_add(dl);
                                let p3 = self.pos.saturating_add(3).saturating_add(dl);
                                let ok1 = p1 <= self.data.len() && check_endstream_near(self.data, p1);
                                let ok3 = p3 <= self.data.len() && check_endstream_near(self.data, p3);
                                ok3 || !ok1
                            }
                            None => true,
                        };
                        if prefer_3 {
                            self.pos += 3;
                        } else {
                            self.pos += 1;
                        }
                    } else {
                        self.pos += 1;
                        if self.pos < self.data.len() && self.data[self.pos] == b'\n' {
                            self.pos += 1;
                        }
                    }
                } else if self.pos < self.data.len() && self.data[self.pos] == b'\n' {
                    self.pos += 1;
                }
                let data_offset = self.pos;
                let max_avail = self.data.len().saturating_sub(data_offset);
                let declared_len: Option<usize> = raw_declared_len.map(|dl| dl.min(max_avail));

                let data_len = match declared_len {
                    Some(dl) => {
                        // Validate that endstream appears near data_offset + dl (for small/corrupt Length)
                        let end_pos = data_offset + dl;
                        if end_pos <= self.data.len() && check_endstream_near(self.data, end_pos) {
                            dl
                        } else if let Some(found) = find_endstream(self.data, data_offset, dl.saturating_add(65_536).min(max_avail)) {
                            found
                        } else {
                            dl
                        }
                    }
                    None => find_endstream(self.data, data_offset, max_avail.min(262_144)).unwrap_or(0),
                };

                obj = PdfObj::Stream(PdfStream {
                    dict: dict.into_vec(),
                    data_offset,
                    data_len,
                    obj_num,
                    gen_num,
                });
            } else {
                self.pos = after_dict;
                obj = PdfObj::Dict(dict);
            }
        }

        Ok((obj_num, gen_num, obj))
    }
}

fn check_endstream_near(data: &[u8], mut pos: usize) -> bool {
    let limit = (pos + 16).min(data.len());
    while pos < limit && matches!(data[pos], b'\r' | b'\n' | b' ' | b'\t') {
        pos += 1;
    }
    data[pos..].starts_with(b"endstream")
}

fn find_endstream(data: &[u8], start: usize, hint_max: usize) -> Option<usize> {
    // Only scan forward within a reasonable window (don't scan gigabytes linearly if Length lied!),
    // and stop early if we encounter another indirect object header (`\n<digits> 0 obj`) or `endobj`
    // so thousands of truncated streams without `endstream` terminate in O(1) each!
    let scan_limit = (start + hint_max.min(64 * 1024 * 1024)).min(data.len());
    let needle = b"endstream";
    let slice = &data[start..scan_limit];
    if slice.len() < needle.len() {
        return None;
    }
    let mut i = 0usize;
    let limit = slice.len() - needle.len() + 1;
    while i < limit {
        let b = slice[i];
        if b == b'e' {
            if &slice[i..i + 9] == needle {
                let mut end = i;
                if end > 0 && slice[end - 1] == b'\n' {
                    end -= 1;
                    if end > 0 && slice[end - 1] == b'\r' {
                        end -= 1;
                    }
                } else if end > 0 && slice[end - 1] == b'\r' {
                    end -= 1;
                }
                return Some(end);
            }
            if i + 6 <= slice.len() && &slice[i..i + 6] == b"endobj" {
                return None;
            }
        } else if b == b'\n' && i + 6 < slice.len() && slice[i + 1].is_ascii_digit() {
            // Check for `<digits> <digits> obj` at start of line
            let mut k = i + 1;
            while k < slice.len() && slice[k].is_ascii_digit() {
                k += 1;
            }
            if k < slice.len() && slice[k] == b' ' {
                k += 1;
                let g0 = k;
                while k < slice.len() && slice[k].is_ascii_digit() {
                    k += 1;
                }
                if k > g0 && k + 4 <= slice.len() && &slice[k..k + 4] == b" obj" {
                    return None;
                }
            }
        }
        i += 1;
    }
    None
}

#[inline]
pub fn parse_i64_strict(word: &[u8]) -> Option<i64> {
    if word.is_empty() {
        return None;
    }
    let mut i = 0;
    let neg = if word[0] == b'-' {
        i = 1;
        true
    } else if word[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    if i >= word.len() {
        return None;
    }
    let mut val: i64 = 0;
    for &b in &word[i..] {
        if !b.is_ascii_digit() {
            return None;
        }
        let d = (b - b'0') as i64;
        val = val.checked_mul(10)?;
        val = if neg {
            val.checked_sub(d)?
        } else {
            val.checked_add(d)?
        };
    }
    Some(val)
}

#[inline]
pub fn parse_f64_pdf(word: &[u8]) -> Option<f64> {
    if word.is_empty() {
        return None;
    }
    // Check basic numeric characters (handles +.850, -.5, 1e-5, etc.)
    let mut has_digit = false;
    for (idx, &b) in word.iter().enumerate() {
        match b {
            b'0'..=b'9' => has_digit = true,
            b'+' | b'-' if idx == 0 => {}
            b'.' => {}
            b'e' | b'E' if has_digit => {}
            b'+' | b'-' if idx > 0 && matches!(word[idx - 1], b'e' | b'E') => {}
            _ => return None,
        }
    }
    if !has_digit {
        return None;
    }
    let s = std::str::from_utf8(word).ok()?;
    let v = s.parse::<f64>().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        Some(if v.is_sign_negative() { -1e300 } else { 1e300 })
    }
}
