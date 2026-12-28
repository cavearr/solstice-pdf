// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{PdfError, Result};
use crate::render::path::Path;

/// Pure-Rust Type 1 (`FontFile`) parser: cleartext + eexec decryption + lazy Type 1 CharString interpreter.

#[derive(Clone)]
pub struct Type1Font {
    eexec: Arc<[u8]>,
    len_iv: usize,
    pub charstrings: HashMap<String, (usize, usize)>,
    pub subrs: Vec<(usize, usize)>,
    pub encoding: [Option<String>; 256],
    pub font_matrix: [f64; 6],
}

impl Type1Font {
    pub fn parse(data: &[u8], len1: usize, len2: usize) -> Result<Self> {
        let mut encoding: [Option<String>; 256] = std::array::from_fn(|_| None);

        // Unwrap PFB binary wrapper (`0x80 0x01 <4-byte LE len>` ASCII, `0x80 0x02` binary, `0x80 0x03` EOF)
        let unwrapped_owned: Option<(Vec<u8>, Vec<u8>)> = if data.len() >= 6 && data[0] == 0x80 && (data[1] == 1 || data[1] == 2) {
            let mut clear = Vec::new();
            let mut eexec = Vec::new();
            let mut p = 0usize;
            while p + 2 <= data.len() && data[p] == 0x80 {
                let stype = data[p + 1];
                if stype == 3 {
                    break;
                }
                if p + 6 > data.len() {
                    break;
                }
                let slen = u32::from_le_bytes([data[p + 2], data[p + 3], data[p + 4], data[p + 5]]) as usize;
                p += 6;
                let end = p.saturating_add(slen).min(data.len());
                if stype == 1 {
                    if eexec.is_empty() {
                        clear.extend_from_slice(&data[p..end]);
                    }
                } else if stype == 2 {
                    eexec.extend_from_slice(&data[p..end]);
                }
                p = end;
            }
            if !eexec.is_empty() {
                Some((clear, eexec))
            } else {
                None
            }
        } else {
            None
        };

        // Locate cleartext/eexec boundary (always verify past `eexec` keyword if `len1` is slightly off!)
        let (cleartext, eexec_raw): (&[u8], &[u8]) = if let Some((ref c, ref e)) = unwrapped_owned {
            (c.as_slice(), e.as_slice())
        } else if let Some(pos) = find_bytes(data, b"eexec") {
            let mut after_eexec = pos + 5;
            while after_eexec < data.len() && matches!(data[after_eexec], b' ' | b'\t' | b'\r' | b'\n') {
                after_eexec += 1;
            }
            if len1 >= after_eexec && len1 < data.len() {
                let e2 = if len2 > 0 {
                    len1.saturating_add(len2).min(data.len())
                } else {
                    data.len()
                };
                (&data[..len1], &data[len1..e2])
            } else {
                (&data[..pos], &data[after_eexec..])
            }
        } else if len1 > 0 && len1 < data.len() {
            let e2 = if len2 > 0 {
                len1.saturating_add(len2).min(data.len())
            } else {
                data.len()
            };
            (&data[..len1], &data[len1..e2])
        } else {
            return Err(PdfError::Syntax("type1: missing eexec".into()));
        };

        // Parse custom /Encoding entries and /FontMatrix in cleartext
        parse_t1_encoding(cleartext, &mut encoding);
        let font_matrix = parse_t1_font_matrix(cleartext).unwrap_or([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]);

        // Detect ASCII hex vs binary eexec
        let eexec_bytes = maybe_decode_hex_eexec(eexec_raw);
        let decrypted = t1_decrypt(&eexec_bytes, 55665, 4);

        // Parse /lenIV (default 4), /Subrs, and /CharStrings byte ranges lazily from decrypted eexec section
        let len_iv = find_len_iv(&decrypted).unwrap_or(4);
        let subrs = parse_t1_subrs(&decrypted);
        let charstrings = parse_t1_charstrings(&decrypted);
        let eexec: Arc<[u8]> = Arc::from(decrypted);

        Ok(Self {
            eexec,
            len_iv,
            charstrings,
            subrs,
            encoding,
            font_matrix,
        })
    }

    pub fn glyph_outline_1000(&self, name: &str) -> (Path, f64) {
        let (raw_path, raw_w) = self.glyph_outline_unscaled(name, 0);
        let fm = self.font_matrix;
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

    fn glyph_outline_unscaled(&self, name: &str, seac_depth: usize) -> (Path, f64) {
        let Some(&(s, e)) = self.charstrings.get(name) else {
            return (Path::new(), 500.0);
        };
        let cs = t1_decrypt(&self.eexec[s..e], 4330, self.len_iv);
        let mut runner = Type1Runner {
            font: self,
            stack: Vec::with_capacity(32),
            ps_stack: Vec::with_capacity(16),
            path: Path::new(),
            x: 0.0,
            y: 0.0,
            width: 500.0,
            in_flex: false,
            flex_pts: Vec::new(),
            seac_depth,
            steps: 0,
        };
        runner.exec(&cs, 0);
        (runner.path, runner.width)
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn maybe_decode_hex_eexec(raw: &[u8]) -> Vec<u8> {
    // Trim leading whitespace
    let mut start = 0;
    while start < raw.len() && matches!(raw[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &raw[start..];
    // Per Type 1 spec: if first 4 bytes are ASCII hex digits, eexec is ASCII-hex encoded
    let is_hex = s.len() >= 4
        && s[..4]
            .iter()
            .all(|b| b.is_ascii_hexdigit() || matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
    if !is_hex {
        return s.to_vec();
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in s {
        let nib = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => continue,
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nib);
        } else {
            hi = Some(nib);
        }
    }
    out
}

fn t1_decrypt(data: &[u8], mut r: u16, skip: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_sub(skip));
    for (idx, &cipher) in data.iter().enumerate() {
        let plain = cipher ^ ((r >> 8) as u8);
        r = (cipher as u16)
            .wrapping_add(r)
            .wrapping_mul(52845)
            .wrapping_add(22719);
        if idx >= skip {
            out.push(plain);
        }
    }
    out
}

fn parse_t1_encoding(data: &[u8], enc: &mut [Option<String>; 256]) {
    let text = String::from_utf8_lossy(data);
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0;
    while i + 3 < tokens.len() {
        if tokens[i] == "dup" && tokens[i + 3] == "put" {
            if let Ok(code) = tokens[i + 1].parse::<usize>() {
                if code < 256 && tokens[i + 2].starts_with('/') {
                    enc[code] = Some(tokens[i + 2][1..].to_string());
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
}

fn parse_t1_font_matrix(data: &[u8]) -> Option<[f64; 6]> {
    let pos = find_bytes(data, b"/FontMatrix")?;
    let rest = &data[pos + 11..];
    let lb = rest.iter().position(|&b| b == b'[' || b == b'{')?;
    let rb = rest[lb + 1..].iter().position(|&b| b == b']' || b == b'}')?;
    let inside = std::str::from_utf8(&rest[lb + 1..lb + 1 + rb]).ok()?;
    let nums: Vec<f64> = inside
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if nums.len() >= 6 && nums.iter().all(|v| v.is_finite()) {
        Some([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]])
    } else {
        None
    }
}

fn find_len_iv(data: &[u8]) -> Option<usize> {
    let pos = find_bytes(data, b"/lenIV")?;
    let mut i = pos + 6;
    while i < data.len() && data[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    while i < data.len() && data[i].is_ascii_digit() {
        i += 1;
    }
    std::str::from_utf8(&data[start..i]).ok()?.parse().ok()
}

fn parse_t1_subrs(data: &[u8]) -> Vec<(usize, usize)> {
    let mut subrs: Vec<(usize, usize)> = Vec::new();
    let Some(mut pos) = find_bytes(data, b"/Subrs") else {
        return subrs;
    };
    pos += 6;
    let end_limit = find_bytes(&data[pos..], b"/CharStrings")
        .map(|off| pos + off)
        .unwrap_or(data.len());
    while pos < end_limit {
        if data[pos..end_limit].starts_with(b"dup ") || data[pos..end_limit].starts_with(b"dup\t") {
            pos += 4;
            while pos < end_limit && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            let s1 = pos;
            while pos < end_limit && data[pos].is_ascii_digit() {
                pos += 1;
            }
            let idx: usize = std::str::from_utf8(&data[s1..pos])
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(usize::MAX);
            while pos < end_limit && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            let s2 = pos;
            while pos < end_limit && data[pos].is_ascii_digit() {
                pos += 1;
            }
            let blen: usize = std::str::from_utf8(&data[s2..pos])
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&b| b <= data.len())
                .unwrap_or(usize::MAX);
            // Skip RD or -| and single space
            while pos < end_limit && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            while pos < end_limit && !data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < end_limit {
                pos += 1;
            }
            if idx < 4096 {
                if let Some(slice_end) = pos.checked_add(blen).filter(|&e| e <= end_limit) {
                    if idx >= subrs.len() {
                        subrs.resize(idx + 1, (0, 0));
                    }
                    let (old_s, old_e) = subrs[idx];
                    // Preserve first/hi-res subr definition if a font defines a second low-res `/Subrs` block
                    if old_e == old_s || (slice_end - pos) > (old_e - old_s) {
                        subrs[idx] = (pos, slice_end);
                    }
                    pos = slice_end;
                }
            }
        } else {
            pos += 1;
        }
    }
    subrs
}

fn parse_t1_charstrings(data: &[u8]) -> HashMap<String, (usize, usize)> {
    let mut map = HashMap::new();
    let Some(mut pos) = find_bytes(data, b"/CharStrings") else {
        return map;
    };
    pos += 12;
    if let Some(b) = find_bytes(&data[pos..], b"begin") {
        pos += b + 5;
    }
    while pos < data.len() {
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= data.len() || data[pos..].starts_with(b"end") {
            break;
        }
        if data[pos] != b'/' {
            pos += 1;
            continue;
        }
        pos += 1;
        let name_start = pos;
        while pos < data.len() && !data[pos].is_ascii_whitespace() && data[pos] != b'/' {
            pos += 1;
        }
        let name = String::from_utf8_lossy(&data[name_start..pos]).into_owned();
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let len_start = pos;
        while pos < data.len() && data[pos].is_ascii_digit() {
            pos += 1;
        }
        let Ok(blen) = std::str::from_utf8(&data[len_start..pos])
            .unwrap_or("")
            .parse::<usize>()
        else {
            continue;
        };
        // Skip RD / -| and 1 whitespace separator
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        while pos < data.len() && !data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < data.len() {
            pos += 1;
        }
        if let Some(slice_end) = pos.checked_add(blen).filter(|&e| e <= data.len()) {
            map.insert(name, (pos, slice_end));
            pos = slice_end;
        } else {
            break;
        }
    }
    map
}

struct Type1Runner<'a> {
    font: &'a Type1Font,
    stack: Vec<f64>,
    ps_stack: Vec<f64>,
    path: Path,
    x: f64,
    y: f64,
    width: f64,
    in_flex: bool,
    flex_pts: Vec<(f64, f64)>,
    seac_depth: usize,
    steps: usize,
}

impl<'a> Type1Runner<'a> {
    fn exec(&mut self, cs: &[u8], depth: usize) {
        const MAX_STEPS: usize = 65_536;
        if depth > 16 || self.steps >= MAX_STEPS {
            return;
        }
        let mut i = 0usize;
        while i < cs.len() {
            if self.steps >= MAX_STEPS {
                return;
            }
            self.steps += 1;
            let b0 = cs[i];
            i += 1;
            match b0 {
                1 | 3 => self.stack.clear(), // hstem / vstem
                4 => {
                    // vmoveto
                    if let Some(&dy) = self.stack.last() {
                        self.y += dy;
                        if self.in_flex {
                            self.flex_pts.push((self.x, self.y));
                        } else {
                            self.path.move_to(self.x, self.y);
                        }
                    }
                    self.stack.clear();
                }
                5 => {
                    // rlineto
                    if self.stack.len() >= 2 {
                        self.x += self.stack[0];
                        self.y += self.stack[1];
                        self.path.line_to(self.x, self.y);
                    }
                    self.stack.clear();
                }
                6 => {
                    // hlineto
                    if let Some(&dx) = self.stack.first() {
                        self.x += dx;
                        self.path.line_to(self.x, self.y);
                    }
                    self.stack.clear();
                }
                7 => {
                    // vlineto
                    if let Some(&dy) = self.stack.first() {
                        self.y += dy;
                        self.path.line_to(self.x, self.y);
                    }
                    self.stack.clear();
                }
                8 => {
                    // rrcurveto
                    if self.stack.len() >= 6 {
                        let x1 = self.x + self.stack[0];
                        let y1 = self.y + self.stack[1];
                        let x2 = x1 + self.stack[2];
                        let y2 = y1 + self.stack[3];
                        let x3 = x2 + self.stack[4];
                        let y3 = y2 + self.stack[5];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                    }
                    self.stack.clear();
                }
                9 => {
                    self.path.close();
                    self.stack.clear();
                }
                10 => {
                    // callsubr
                    if let Some(v) = self.stack.pop() {
                        if v >= 0.0 && v.is_finite() {
                            let idx = v as usize;
                            if idx < self.font.subrs.len() {
                                let (s, e) = self.font.subrs[idx];
                                if e > s {
                                    let sub = t1_decrypt(&self.font.eexec[s..e], 4330, self.font.len_iv);
                                    self.exec(&sub, depth + 1);
                                }
                            }
                        }
                    }
                }
                11 => return, // return
                12 => {
                    if i >= cs.len() {
                        break;
                    }
                    let esc = cs[i];
                    i += 1;
                    match esc {
                        0 | 1 | 2 => self.stack.clear(), // dotsection / vstem3 / hstem3
                        6 => {
                            // seac (Adobe Type 1 Black Book §6.3): asb adx ady bchar achar seac
                            if self.stack.len() >= 5 && self.seac_depth < 2 {
                                let asb = self.stack[0];
                                let adx = self.stack[1];
                                let ady = self.stack[2];
                                let bchar = self.stack[3].clamp(0.0, 255.0) as u8;
                                let achar = self.stack[4].clamp(0.0, 255.0) as u8;
                                if let Some(bname) = crate::font::cff::std_encoding_name(bchar) {
                                    let (bp, bw) = self
                                        .font
                                        .glyph_outline_unscaled(bname, self.seac_depth + 1);
                                    self.path.extend_transformed(
                                        &bp,
                                        crate::render::state::Matrix::IDENTITY,
                                    );
                                    if self.width == 500.0 && bw != 500.0 {
                                        self.width = bw;
                                    }
                                }
                                if let Some(aname) = crate::font::cff::std_encoding_name(achar) {
                                    let (ap, _) = self
                                        .font
                                        .glyph_outline_unscaled(aname, self.seac_depth + 1);
                                    self.path.extend_transformed(
                                        &ap,
                                        crate::render::state::Matrix([
                                            1.0,
                                            0.0,
                                            0.0,
                                            1.0,
                                            adx - asb,
                                            ady,
                                        ]),
                                    );
                                }
                            }
                            self.stack.clear();
                            return;
                        }
                        7 => {
                            // sbw
                            if self.stack.len() >= 4 {
                                self.x = self.stack[0];
                                self.y = self.stack[1];
                                self.width = self.stack[2];
                            }
                            self.stack.clear();
                        }
                        12 => {
                            // div
                            if self.stack.len() >= 2 {
                                let b = self.stack.pop().unwrap_or(0.0);
                                let a = self.stack.pop().unwrap_or(0.0);
                                self.stack.push(if b != 0.0 { a / b } else { 0.0 });
                            }
                        }
                        16 => {
                            // callothersubr (Adobe Type 1 Black Book §7.2 Flex: othersubrs 1, 2, 0)
                            if self.stack.len() >= 2 {
                                let idx = self.stack.pop().unwrap_or(0.0) as i32;
                                let n = (self.stack.pop().unwrap_or(0.0) as usize).min(self.stack.len());
                                match idx {
                                    1 => {
                                        // Start flex
                                        self.in_flex = true;
                                        self.flex_pts.clear();
                                        for _ in 0..n {
                                            if let Some(v) = self.stack.pop() {
                                                self.ps_stack.push(v);
                                            }
                                        }
                                    }
                                    2 => {
                                        // Record flex point (already captured in rmoveto/hmoveto/vmoveto while in_flex)
                                        for _ in 0..n {
                                            if let Some(v) = self.stack.pop() {
                                                self.ps_stack.push(v);
                                            }
                                        }
                                    }
                                    0 => {
                                        // End flex: stack args are [fd, x_end, y_end] -> emit 2 cubics and
                                        // push (y_end, x_end) onto ps_stack so `pop pop setcurrentpoint` sets (x_end, y_end).
                                        self.in_flex = false;
                                        let mut args = Vec::with_capacity(n);
                                        for _ in 0..n {
                                            if let Some(v) = self.stack.pop() {
                                                args.push(v);
                                            }
                                        }
                                        // args[0] = y_end, args[1] = x_end, args[2] = fd
                                        if self.flex_pts.len() >= 7 {
                                            let p = &self.flex_pts;
                                            self.path.cubic_to(p[1].0, p[1].1, p[2].0, p[2].1, p[3].0, p[3].1);
                                            self.path.cubic_to(p[4].0, p[4].1, p[5].0, p[5].1, p[6].0, p[6].1);
                                            self.x = p[6].0;
                                            self.y = p[6].1;
                                        } else if self.flex_pts.len() == 6 {
                                            let p = &self.flex_pts;
                                            self.path.cubic_to(p[0].0, p[0].1, p[1].0, p[1].1, p[2].0, p[2].1);
                                            self.path.cubic_to(p[3].0, p[3].1, p[4].0, p[4].1, p[5].0, p[5].1);
                                            self.x = p[5].0;
                                            self.y = p[5].1;
                                        }
                                        self.flex_pts.clear();
                                        if args.len() >= 2 {
                                            self.ps_stack.push(args[0]); // y_end (popped second)
                                            self.ps_stack.push(args[1]); // x_end (popped first)
                                        }
                                    }
                                    _ => {
                                        for _ in 0..n {
                                            if let Some(v) = self.stack.pop() {
                                                self.ps_stack.push(v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        17 => {
                            // pop
                            if let Some(v) = self.ps_stack.pop() {
                                self.stack.push(v);
                            }
                        }
                        33 => {
                            // setcurrentpoint
                            if self.stack.len() >= 2 {
                                self.x = self.stack[0];
                                self.y = self.stack[1];
                            }
                            self.stack.clear();
                        }
                        _ => self.stack.clear(),
                    }
                }
                13 => {
                    // hsbw
                    if self.stack.len() >= 2 {
                        self.x = self.stack[0];
                        self.y = 0.0;
                        self.width = self.stack[1];
                    }
                    self.stack.clear();
                }
                14 => return, // endchar
                21 => {
                    // rmoveto
                    if self.stack.len() >= 2 {
                        self.x += self.stack[0];
                        self.y += self.stack[1];
                        if self.in_flex {
                            self.flex_pts.push((self.x, self.y));
                        } else {
                            self.path.move_to(self.x, self.y);
                        }
                    }
                    self.stack.clear();
                }
                22 => {
                    // hmoveto
                    if let Some(&dx) = self.stack.first() {
                        self.x += dx;
                        if self.in_flex {
                            self.flex_pts.push((self.x, self.y));
                        } else {
                            self.path.move_to(self.x, self.y);
                        }
                    }
                    self.stack.clear();
                }
                30 => {
                    // vhcurveto
                    if self.stack.len() >= 4 {
                        let x1 = self.x;
                        let y1 = self.y + self.stack[0];
                        let x2 = x1 + self.stack[1];
                        let y2 = y1 + self.stack[2];
                        let x3 = x2 + self.stack[3];
                        let y3 = y2;
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                    }
                    self.stack.clear();
                }
                31 => {
                    // hvcurveto
                    if self.stack.len() >= 4 {
                        let x1 = self.x + self.stack[0];
                        let y1 = self.y;
                        let x2 = x1 + self.stack[1];
                        let y2 = y1 + self.stack[2];
                        let x3 = x2;
                        let y3 = y2 + self.stack[3];
                        self.path.cubic_to(x1, y1, x2, y2, x3, y3);
                        self.x = x3;
                        self.y = y3;
                    }
                    self.stack.clear();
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
                255 => {
                    if i + 4 <= cs.len() {
                        let v = i32::from_be_bytes([cs[i], cs[i + 1], cs[i + 2], cs[i + 3]]) as f64;
                        self.stack.push(v);
                        i += 4;
                    }
                }
                _ => {}
            }
        }
    }
}
