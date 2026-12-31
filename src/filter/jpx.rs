// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust ISO 15444-1 (JPEG 2000 Part 1) `/JPXDecode` decoder (zero external dependencies).
//! Supports JP2 file format boxes (`jp2h`, `ihdr`, `colr`, `pclr`, `cmap`, `cdef`, `jp2c`) and
//! raw J2K codestreams (`SOC`/`SIZ`/`COD`/`COC`/`QCD`/`QCC`/`SOT`/`SOD`/`EOC`), all 5
//! progression orders (LRCP/RLCP/RPCL/PCRL/CPRL), custom precincts, SOP/EPH markers,
//! Tag-Trees, EBCOT Tier-1 MQ arithmetic coder (including BYPASS/RESET/TERMALL/CAUSAL/SEGMARK),
//! reversible 5-3 & irreversible 9-7 2D inverse DWT with native multi-resolution discard,
//! RCT & ICT multi-component transforms, and strict bounds checking (immune to 0-width components).

use crate::error::{PdfError, Result};

const MAX_JPX_PIXELS: u64 = 64_000_000;
const MAX_COMPS: usize = 32;
const MAX_DECOMP_LEVELS: usize = 32;

/// Decoded JPEG 2000 image with metadata for PDF `/JPXDecode` integration.
pub struct JpxImage {
    pub width: usize,
    pub height: usize,
    pub ncomp: usize,
    pub bpc: usize,
    /// Interleaved packed samples (row-major, MSB-first if `bpc < 8`, big-endian if `bpc == 16`).
    pub data: Vec<u8>,
    pub is_sycc: bool,
}

// ============================================================================
// 1. JP2 Box Unwrapper (ISO 15444-1 Annex I)
// ============================================================================

#[derive(Default)]
struct Jp2Meta {
    enum_cs: Option<u32>,
    palette: Option<Jp2Palette>,
    cmap: Vec<(u16, u8, u8)>, // (cmp, mtyp, pcol)
    cdef: Vec<(u16, u16, u16)>, // (cn, typ, asoc)
}

struct Jp2Palette {
    entries: Vec<Vec<u32>>,
    col_bits: Vec<u8>,
}

fn unwrap_jp2(input: &[u8]) -> (&[u8], Jp2Meta) {
    let mut meta = Jp2Meta::default();
    if input.len() >= 2 && input[0] == 0xFF && input[1] == 0x4F {
        return (input, meta);
    }
    let mut pos = 0usize;
    let mut codestream: Option<&[u8]> = None;
    while pos + 8 <= input.len() {
        let lbox = u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]) as usize;
        let tbox = &input[pos + 4..pos + 8];
        let (hdr_len, box_end) = if lbox == 0 {
            (8usize, input.len())
        } else if lbox == 1 {
            if pos + 16 > input.len() {
                break;
            }
            let xl = u64::from_be_bytes([
                input[pos + 8],
                input[pos + 9],
                input[pos + 10],
                input[pos + 11],
                input[pos + 12],
                input[pos + 13],
                input[pos + 14],
                input[pos + 15],
            ]);
            if xl < 16 {
                break;
            }
            (16usize, pos.saturating_add(xl.min(input.len() as u64) as usize).min(input.len()))
        } else if lbox < 8 {
            break;
        } else {
            (8usize, pos.saturating_add(lbox).min(input.len()))
        };
        if box_end < pos + hdr_len || box_end > input.len() {
            break;
        }
        let body = &input[pos + hdr_len..box_end];
        match tbox {
            b"jp2h" => parse_jp2h_boxes(body, &mut meta),
            b"jp2c" => {
                if codestream.is_none() {
                    codestream = Some(body);
                }
            }
            _ => {}
        }
        if box_end <= pos {
            break;
        }
        pos = box_end;
    }
    if let Some(cs) = codestream {
        return (cs, meta);
    }
    // Fallback: search for SOC marker `FF 4F FF 51`
    if let Some(idx) = input.windows(4).position(|w| w == [0xFF, 0x4F, 0xFF, 0x51]) {
        return (&input[idx..], meta);
    }
    (input, meta)
}

fn parse_jp2h_boxes(data: &[u8], meta: &mut Jp2Meta) {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let lbox = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let tbox = &data[pos + 4..pos + 8];
        let (hdr_len, box_end) = if lbox == 0 {
            (8usize, data.len())
        } else if lbox == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let xl = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            if xl < 16 {
                break;
            }
            (16usize, pos.saturating_add(xl.min(data.len() as u64) as usize).min(data.len()))
        } else if lbox < 8 {
            break;
        } else {
            (8usize, pos.saturating_add(lbox).min(data.len()))
        };
        if box_end < pos + hdr_len || box_end > data.len() {
            break;
        }
        let body = &data[pos + hdr_len..box_end];
        match tbox {
            b"colr" if body.len() >= 7 => {
                if body[0] == 1 {
                    let ecs = u32::from_be_bytes([body[3], body[4], body[5], body[6]]);
                    meta.enum_cs = Some(ecs);
                }
            }
            b"pclr" if body.len() >= 3 => {
                let ne = u16::from_be_bytes([body[0], body[1]]) as usize;
                let npc = body[2] as usize;
                if npc > 0 && npc <= 8 && 3 + npc <= body.len() {
                    let col_bits: Vec<u8> = body[3..3 + npc].iter().map(|&b| (b & 0x7F) + 1).collect();
                    let mut p = 3 + npc;
                    let mut entries = Vec::with_capacity(ne.min(65536));
                    for _ in 0..ne.min(65536) {
                        let mut row = Vec::with_capacity(npc);
                        for &bits in &col_bits {
                            let nbytes = ((bits as usize) + 7) / 8;
                            if p + nbytes > body.len() {
                                break;
                            }
                            let mut v = 0u32;
                            for k in 0..nbytes {
                                v = (v << 8) | (body[p + k] as u32);
                            }
                            p += nbytes;
                            row.push(v);
                        }
                        if row.len() == npc {
                            entries.push(row);
                        }
                    }
                    meta.palette = Some(Jp2Palette { entries, col_bits });
                }
            }
            b"cmap" => {
                let mut p = 0;
                while p + 4 <= body.len() {
                    let cmp = u16::from_be_bytes([body[p], body[p + 1]]);
                    let mtyp = body[p + 2];
                    let pcol = body[p + 3];
                    meta.cmap.push((cmp, mtyp, pcol));
                    p += 4;
                }
            }
            b"cdef" if body.len() >= 2 => {
                let n = u16::from_be_bytes([body[0], body[1]]) as usize;
                let mut p = 2;
                for _ in 0..n {
                    if p + 6 > body.len() {
                        break;
                    }
                    let cn = u16::from_be_bytes([body[p], body[p + 1]]);
                    let typ = u16::from_be_bytes([body[p + 2], body[p + 3]]);
                    let asoc = u16::from_be_bytes([body[p + 4], body[p + 5]]);
                    meta.cdef.push((cn, typ, asoc));
                    p += 6;
                }
            }
            _ => {}
        }
        if box_end <= pos {
            break;
        }
        pos = box_end;
    }
}

// ============================================================================
// 2. Codestream Header Structures (`SIZ`, `COD`, `COC`, `QCD`, `QCC`)
// ============================================================================

#[derive(Clone, Copy)]
struct CompInfo {
    bpc: u8,
    #[allow(dead_code)]
    signed: bool,
    xrsiz: u32,
    yrsiz: u32,
}

#[derive(Clone)]
struct CodingParams {
    scod: u8,
    prog_order: u8,
    num_layers: usize,
    mct: u8,
    num_decomp: usize,
    cb_w_exp: u8,
    cb_h_exp: u8,
    cb_style: u8,
    transform: u8, // 0 = 9-7 irreversible, 1 = 5-3 reversible
    precinct_exps: Vec<(u8, u8)>, // per resolution level 0..=num_decomp
}

impl Default for CodingParams {
    fn default() -> Self {
        Self {
            scod: 0,
            prog_order: 0,
            num_layers: 1,
            mct: 0,
            num_decomp: 0,
            cb_w_exp: 6,
            cb_h_exp: 6,
            cb_style: 0,
            transform: 1,
            precinct_exps: Vec::new(),
        }
    }
}

#[derive(Clone, Default)]
struct QuantParams {
    style: u8, // 0 = none (reversible), 1 = scalar derived, 2 = scalar expounded
    guard_bits: u8,
    steps: Vec<(u8, u16)>, // (exp, mant) per subband
}

struct SizInfo {
    xsiz: u32,
    ysiz: u32,
    xosiz: u32,
    yosiz: u32,
    xtsiz: u32,
    ytsiz: u32,
    xtosiz: u32,
    ytosiz: u32,
    comps: Vec<CompInfo>,
}

impl SizInfo {
    fn num_tiles_x(&self) -> usize {
        if self.xtsiz == 0 || self.xsiz <= self.xtosiz {
            return 0;
        }
        ceil_div_u32(self.xsiz - self.xtosiz, self.xtsiz) as usize
    }

    fn num_tiles_y(&self) -> usize {
        if self.ytsiz == 0 || self.ysiz <= self.ytosiz {
            return 0;
        }
        ceil_div_u32(self.ysiz - self.ytosiz, self.ytsiz) as usize
    }
}

#[inline]
fn ceil_div_u32(a: u32, b: u32) -> u32 {
    if b == 0 {
        return 0;
    }
    ((a as u64 + b as u64 - 1) / b as u64) as u32
}

#[inline]
fn ceil_div_pow2(a: u32, shift: usize) -> u32 {
    if shift == 0 {
        return a;
    }
    let d = 1u64 << shift.min(31);
    ((a as u64 + d - 1) / d) as u32
}

#[inline]
fn floor_div_pow2(a: u32, shift: usize) -> u32 {
    if shift >= 32 {
        0
    } else {
        a >> shift
    }
}

// ============================================================================
// 3. Packet Header Bit-Stuffing Reader & Tag-Tree (Annex B.10)
// ============================================================================

struct PktBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u8,
    bits: u8,
    last_ff: bool,
}

impl<'a> PktBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            buf: 0,
            bits: 0,
            last_ff: false,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        if self.bits == 0 {
            if self.pos >= self.data.len() {
                return None;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if self.last_ff {
                self.buf = b << 1;
                self.bits = 7;
                self.last_ff = false;
            } else {
                self.buf = b;
                self.bits = 8;
                self.last_ff = b == 0xFF;
            }
        }
        let bit = (self.buf >> 7) as u32;
        self.buf <<= 1;
        self.bits -= 1;
        Some(bit)
    }

    fn read_bits(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Some(v)
    }

    /// Byte-align at end of packet header (consuming stuffed trailing byte whenever last header byte was `0xFF`).
    fn finish_header(&mut self) -> usize {
        if self.last_ff && self.pos < self.data.len() {
            self.pos += 1;
        }
        self.bits = 0;
        self.last_ff = false;
        self.pos
    }
}

struct TagTreeNode {
    parent: Option<usize>,
    value: u32,
    low: u32,
    known: bool,
}

struct TagTree {
    nodes: Vec<TagTreeNode>,
    width: usize,
    height: usize,
}

impl TagTree {
    fn new(w: usize, h: usize) -> Self {
        if w == 0 || h == 0 {
            return Self {
                nodes: Vec::new(),
                width: w,
                height: h,
            };
        }
        let mut levels = Vec::new();
        let (mut cw, mut ch) = (w, h);
        loop {
            levels.push((cw, ch));
            if cw == 1 && ch == 1 {
                break;
            }
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
        }
        let mut nodes = Vec::new();
        let mut offsets = Vec::with_capacity(levels.len());
        for &(lw, lh) in &levels {
            offsets.push(nodes.len());
            for _ in 0..(lw * lh) {
                nodes.push(TagTreeNode {
                    parent: None,
                    value: 0,
                    low: 0,
                    known: false,
                });
            }
        }
        for lv in 0..levels.len() - 1 {
            let (lw, lh) = levels[lv];
            let (pw, _) = levels[lv + 1];
            let loff = offsets[lv];
            let poff = offsets[lv + 1];
            for y in 0..lh {
                for x in 0..lw {
                    let p_idx = poff + (y / 2) * pw + (x / 2);
                    nodes[loff + y * lw + x].parent = Some(p_idx);
                }
            }
        }
        Self {
            nodes,
            width: w,
            height: h,
        }
    }

    fn decode(&mut self, x: usize, y: usize, threshold: u32, br: &mut PktBitReader<'_>) -> Option<u32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let mut stack = [0usize; 32];
        let mut sp = 0usize;
        let mut cur = y * self.width + x;
        loop {
            stack[sp] = cur;
            sp += 1;
            match self.nodes[cur].parent {
                Some(p) if sp < 32 => cur = p,
                _ => break,
            }
        }
        let mut low = 0u32;
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = &mut self.nodes[idx];
            if node.low < low {
                node.low = low;
            }
            while !node.known && node.low < threshold {
                if br.read_bit()? == 1 {
                    node.value = node.low;
                    node.known = true;
                } else {
                    node.low += 1;
                }
            }
            low = if node.known { node.value } else { node.low };
        }
        let leaf = &self.nodes[y * self.width + x];
        Some(if leaf.known { leaf.value } else { leaf.low })
    }
}

// ============================================================================
// 4. EBCOT Tier-1 MQ Arithmetic Coder & Bitplane Decoder (Annex C & D)
// ============================================================================

#[derive(Clone, Copy)]
struct Qe {
    qe: u16,
    nmps: u8,
    nlps: u8,
    sw: bool,
}

const QE: [Qe; 47] = [
    Qe { qe: 0x5601, nmps: 1, nlps: 1, sw: true },
    Qe { qe: 0x3401, nmps: 2, nlps: 6, sw: false },
    Qe { qe: 0x1801, nmps: 3, nlps: 9, sw: false },
    Qe { qe: 0x0AC1, nmps: 4, nlps: 12, sw: false },
    Qe { qe: 0x0521, nmps: 5, nlps: 29, sw: false },
    Qe { qe: 0x0221, nmps: 38, nlps: 33, sw: false },
    Qe { qe: 0x5601, nmps: 7, nlps: 6, sw: true },
    Qe { qe: 0x5401, nmps: 8, nlps: 14, sw: false },
    Qe { qe: 0x4801, nmps: 9, nlps: 14, sw: false },
    Qe { qe: 0x3801, nmps: 10, nlps: 14, sw: false },
    Qe { qe: 0x3001, nmps: 11, nlps: 17, sw: false },
    Qe { qe: 0x2401, nmps: 12, nlps: 18, sw: false },
    Qe { qe: 0x1C01, nmps: 13, nlps: 20, sw: false },
    Qe { qe: 0x1601, nmps: 29, nlps: 21, sw: false },
    Qe { qe: 0x5601, nmps: 15, nlps: 14, sw: true },
    Qe { qe: 0x5401, nmps: 16, nlps: 14, sw: false },
    Qe { qe: 0x5101, nmps: 17, nlps: 15, sw: false },
    Qe { qe: 0x4801, nmps: 18, nlps: 16, sw: false },
    Qe { qe: 0x3801, nmps: 19, nlps: 17, sw: false },
    Qe { qe: 0x3401, nmps: 20, nlps: 18, sw: false },
    Qe { qe: 0x3001, nmps: 21, nlps: 19, sw: false },
    Qe { qe: 0x2801, nmps: 22, nlps: 19, sw: false },
    Qe { qe: 0x2401, nmps: 23, nlps: 20, sw: false },
    Qe { qe: 0x2201, nmps: 24, nlps: 21, sw: false },
    Qe { qe: 0x1C01, nmps: 25, nlps: 22, sw: false },
    Qe { qe: 0x1801, nmps: 26, nlps: 23, sw: false },
    Qe { qe: 0x1601, nmps: 27, nlps: 24, sw: false },
    Qe { qe: 0x1401, nmps: 28, nlps: 25, sw: false },
    Qe { qe: 0x1201, nmps: 29, nlps: 26, sw: false },
    Qe { qe: 0x1101, nmps: 30, nlps: 27, sw: false },
    Qe { qe: 0x0AC1, nmps: 31, nlps: 28, sw: false },
    Qe { qe: 0x09C1, nmps: 32, nlps: 29, sw: false },
    Qe { qe: 0x08A1, nmps: 33, nlps: 30, sw: false },
    Qe { qe: 0x0521, nmps: 34, nlps: 31, sw: false },
    Qe { qe: 0x0441, nmps: 35, nlps: 32, sw: false },
    Qe { qe: 0x02A1, nmps: 36, nlps: 33, sw: false },
    Qe { qe: 0x0221, nmps: 37, nlps: 34, sw: false },
    Qe { qe: 0x0141, nmps: 38, nlps: 35, sw: false },
    Qe { qe: 0x0111, nmps: 39, nlps: 36, sw: false },
    Qe { qe: 0x0085, nmps: 40, nlps: 37, sw: false },
    Qe { qe: 0x0049, nmps: 41, nlps: 38, sw: false },
    Qe { qe: 0x0025, nmps: 42, nlps: 39, sw: false },
    Qe { qe: 0x0015, nmps: 43, nlps: 40, sw: false },
    Qe { qe: 0x0009, nmps: 44, nlps: 41, sw: false },
    Qe { qe: 0x0005, nmps: 45, nlps: 42, sw: false },
    Qe { qe: 0x0001, nmps: 45, nlps: 43, sw: false },
    Qe { qe: 0x5601, nmps: 46, nlps: 46, sw: false },
];

struct J2kMq<'a> {
    data: &'a [u8],
    pos: usize,
    c: u32,
    a: u32,
    ct: u32,
}

impl<'a> J2kMq<'a> {
    fn new(data: &'a [u8]) -> Self {
        let b0 = if data.is_empty() { 0xFF } else { data[0] as u32 };
        let mut d = Self {
            data,
            pos: 0,
            c: b0 << 16,
            a: 0x8000,
            ct: 0,
        };
        d.bytein();
        d.c <<= 7;
        d.ct = d.ct.saturating_sub(7);
        d.a = 0x8000;
        d
    }

    #[inline(always)]
    fn bytein(&mut self) {
        let b = if self.pos < self.data.len() { self.data[self.pos] } else { 0xFF };
        if b == 0xFF {
            let b1 = if self.pos + 1 < self.data.len() { self.data[self.pos + 1] } else { 0xFF };
            if b1 > 0x8F {
                self.c = self.c.wrapping_add(0xFF00);
                self.ct = 8;
            } else {
                self.pos += 1;
                self.c = self.c.wrapping_add((b1 as u32) << 9);
                self.ct = 7;
            }
        } else {
            self.pos += 1;
            let b1 = if self.pos < self.data.len() { self.data[self.pos] } else { 0xFF };
            self.c = self.c.wrapping_add((b1 as u32) << 8);
            self.ct = 8;
        }
    }

    #[inline(always)]
    fn decode(&mut self, cx: &mut u8) -> u8 {
        let idx = (*cx & 0x7F) as usize;
        let mps = (*cx >> 7) & 1;
        let e = QE[idx];
        let qe = e.qe as u32;
        self.a -= qe;
        if (self.c >> 16) < qe {
            let d = if self.a < qe {
                *cx = (mps << 7) | e.nmps;
                mps
            } else {
                let nm = if e.sw { mps ^ 1 } else { mps };
                *cx = (nm << 7) | e.nlps;
                mps ^ 1
            };
            self.a = qe;
            self.renorm();
            d
        } else {
            self.c -= qe << 16;
            if (self.a & 0x8000) == 0 {
                let d = if self.a < qe {
                    let nm = if e.sw { mps ^ 1 } else { mps };
                    *cx = (nm << 7) | e.nlps;
                    mps ^ 1
                } else {
                    *cx = (mps << 7) | e.nmps;
                    mps
                };
                self.renorm();
                d
            } else {
                mps
            }
        }
    }

    #[inline(always)]
    fn renorm(&mut self) {
        loop {
            if self.ct == 0 {
                self.bytein();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if (self.a & 0x8000) != 0 {
                break;
            }
        }
    }
}

fn init_ebcot_contexts() -> [u8; 19] {
    let mut cx = [0u8; 19];
    cx[0] = 4;   // ZC all-zero
    cx[17] = 3;  // RLC / AGG
    cx[18] = 46; // UNI
    cx
}

const FLAG_SIG: u8 = 1;
const FLAG_SIGN: u8 = 2; // 1 = negative
const FLAG_VISITED: u8 = 4;
const FLAG_REFINE: u8 = 8;

/// Compile-time 1-cycle ZC context LUT indexed by `[subband][nb_byte]` where
/// `nb_byte = h | (v << 2) | (d << 4)` (`h <= 2, v <= 2, d <= 4`, always `< 128`).
const ZC_LUT: [[u8; 128]; 4] = {
    let mut t = [[0u8; 128]; 4];
    let mut sb = 0usize;
    while sb < 4 {
        let mut nb = 0usize;
        while nb < 128 {
            let h = (nb & 3) as u8;
            let v = ((nb >> 2) & 3) as u8;
            let d = (nb >> 4) as u8;
            let ctx: u8 = match sb {
                0 | 1 => {
                    if h >= 2 { 8 }
                    else if h == 1 {
                        if v >= 1 { 7 } else if d >= 1 { 6 } else { 5 }
                    } else if v >= 2 { 4 }
                    else if v == 1 { 3 }
                    else if d >= 2 { 2 }
                    else if d == 1 { 1 }
                    else { 0 }
                }
                2 => {
                    if v >= 2 { 8 }
                    else if v == 1 {
                        if h >= 1 { 7 } else if d >= 1 { 6 } else { 5 }
                    } else if h >= 2 { 4 }
                    else if h == 1 { 3 }
                    else if d >= 2 { 2 }
                    else if d == 1 { 1 }
                    else { 0 }
                }
                _ => {
                    let hv = h + v;
                    if d >= 3 { 8 }
                    else if d == 2 { if hv >= 1 { 7 } else { 6 } }
                    else if d == 1 { if hv >= 2 { 5 } else if hv == 1 { 4 } else { 3 } }
                    else if hv >= 2 { 2 }
                    else if hv == 1 { 1 }
                    else { 0 }
                }
            };
            t[sb][nb] = ctx;
            nb += 1;
        }
        sb += 1;
    }
    t
};

#[inline(always)]
fn sign_context_at(flags: &[u8], fi: usize, fw: usize, row_in_stripe: usize, causal: bool) -> (usize, u8) {
    #[inline(always)]
    fn sgn(f: u8) -> i8 {
        if (f & FLAG_SIG) == 0 { 0 } else if (f & FLAG_SIGN) != 0 { -1 } else { 1 }
    }
    let f_l = unsafe { *flags.get_unchecked(fi - 1) };
    let f_r = unsafe { *flags.get_unchecked(fi + 1) };
    let f_u = unsafe { *flags.get_unchecked(fi - fw) };
    let f_d = if causal && row_in_stripe == 3 {
        0
    } else {
        unsafe { *flags.get_unchecked(fi + fw) }
    };
    sc_context(sgn(f_l) + sgn(f_r), sgn(f_u) + sgn(f_d))
}

#[inline(always)]
fn mark_sig(flags: &mut [u8], nb: &mut [u8], fi: usize, fw: usize, y: usize, causal: bool, sign: u8) {
    unsafe {
        *flags.get_unchecked_mut(fi) |= FLAG_SIG | if sign != 0 { FLAG_SIGN } else { 0 };
        *nb.get_unchecked_mut(fi - 1) += 1;
        *nb.get_unchecked_mut(fi + 1) += 1;
        *nb.get_unchecked_mut(fi + fw) += 4;
        *nb.get_unchecked_mut(fi + fw - 1) += 16;
        *nb.get_unchecked_mut(fi + fw + 1) += 16;
        if !(causal && (y & 3) == 0) {
            *nb.get_unchecked_mut(fi - fw) += 4;
            *nb.get_unchecked_mut(fi - fw - 1) += 16;
            *nb.get_unchecked_mut(fi - fw + 1) += 16;
        }
    }
}

#[inline(always)]
fn sc_context(hc_in: i8, vc_in: i8) -> (usize, u8) {
    let mut hc = hc_in.clamp(-1, 1);
    let mut vc = vc_in.clamp(-1, 1);
    let mut xor_bit = 0u8;
    if hc < 0 || (hc == 0 && vc < 0) {
        hc = -hc;
        vc = -vc;
        xor_bit = 1;
    }
    let ctx = match (hc, vc) {
        (1, 1) => 13,
        (1, 0) => 12,
        (1, -1) => 11,
        (0, 1) => 10,
        _ => 9,
    };
    (ctx, xor_bit)
}

struct CodeblockSegment {
    data: Vec<u8>,
    num_passes: usize,
}

struct CodeblockState {
    included: bool,
    lblock: u32,
    zero_bps: u32,
    total_passes: usize,
    segments: Vec<CodeblockSegment>,
}

impl CodeblockState {
    fn new() -> Self {
        Self {
            included: false,
            lblock: 3,
            zero_bps: 0,
            total_passes: 0,
            segments: Vec::new(),
        }
    }
}

/// Decode one EBCOT codeblock into signed integer magnitudes (in bitplane units at `bp = 0`)
/// and return `lowest_decoded_bp`. Uses zero-heap-alloc stack scratch for standard `<= 64×64` blocks
/// plus incremental neighbor significance counters (`nb[fi]`) + 1-cycle `ZC_LUT`!
fn decode_codeblock_into(
    cb_w: usize,
    cb_h: usize,
    subband: u8,
    cb_style: u8,
    num_bps: u32,
    cb: &CodeblockState,
    out: &mut [i32],
) -> u32 {
    let n = cb_w * cb_h;
    if cb.total_passes == 0 || cb.zero_bps >= num_bps || n == 0 {
        return 0;
    }
    let fw = cb_w + 2;
    let fn_grid = fw * (cb_h + 2);

    if n <= 4096 && fn_grid <= 4356 {
        let mut mag = [0u32; 4096];
        let mut flags = [0u8; 4356];
        let mut nb = [0u8; 4356];
        decode_codeblock_core(
            cb_w,
            cb_h,
            subband,
            cb_style,
            num_bps,
            cb,
            &mut mag[..n],
            &mut flags[..fn_grid],
            &mut nb[..fn_grid],
            out,
        )
    } else {
        let mut mag = vec![0u32; n];
        let mut flags = vec![0u8; fn_grid];
        let mut nb = vec![0u8; fn_grid];
        decode_codeblock_core(
            cb_w,
            cb_h,
            subband,
            cb_style,
            num_bps,
            cb,
            &mut mag,
            &mut flags,
            &mut nb,
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_codeblock_core(
    cb_w: usize,
    cb_h: usize,
    subband: u8,
    cb_style: u8,
    num_bps: u32,
    cb: &CodeblockState,
    mag: &mut [u32],
    flags: &mut [u8],
    nb: &mut [u8],
    out: &mut [i32],
) -> u32 {
    let bypass_mode = (cb_style & 0x01) != 0;
    let reset_ctx = (cb_style & 0x02) != 0;
    let termall = (cb_style & 0x04) != 0;
    let causal = (cb_style & 0x08) != 0;
    let segmark = (cb_style & 0x20) != 0;

    let fw = cb_w + 2;
    let zc_tbl = &ZC_LUT[(subband as usize).min(3)];
    let mut cx = init_ebcot_contexts();

    let is_raw_pass = |pass_idx: usize| -> bool {
        if !bypass_mode || pass_idx < 10 {
            return false;
        }
        let pass_type = pass_idx % 3;
        pass_type == 1 || pass_type == 2
    };

    let mut pass_to_seg: [(usize, bool); 128] = [(0, false); 128];
    let mut pass_to_seg_heap: Vec<(usize, bool)> = Vec::new();
    let total_p = cb.total_passes;
    let pass_slice: &[(usize, bool)] = if total_p <= 128 {
        let mut idx = 0usize;
        for (si, seg) in cb.segments.iter().enumerate() {
            for pi in 0..seg.num_passes {
                if idx < 128 {
                    pass_to_seg[idx] = (si, pi == 0);
                    idx += 1;
                }
            }
        }
        &pass_to_seg[..idx]
    } else {
        pass_to_seg_heap.reserve(total_p);
        for (si, seg) in cb.segments.iter().enumerate() {
            for pi in 0..seg.num_passes {
                pass_to_seg_heap.push((si, pi == 0));
            }
        }
        &pass_to_seg_heap
    };
    if pass_slice.is_empty() {
        return 0;
    }

    let mut cur_mq: Option<J2kMq<'_>> = None;
    let mut cur_raw: Option<PktBitReader<'_>> = None;
    let clamped_bps = num_bps.min(31);
    let mut cur_bp: i32 = ((clamped_bps as i32) - 1 - (cb.zero_bps as i32)).min(30);
    let mut lowest_bp: u32 = cur_bp.max(0) as u32;
    let mut pass_type: u8 = 0; // 0 = Cleanup, 1 = SigProp, 2 = MagRef

    for (pass_idx, &(seg_idx, is_seg_start)) in pass_slice.iter().enumerate() {
        if cur_bp < 0 {
            break;
        }
        let bp_u = (cur_bp as u32).min(30);
        lowest_bp = bp_u;
        let bit_val = 1u32 << bp_u;
        let raw_pass = is_raw_pass(pass_idx);

        if is_seg_start || termall || (raw_pass && cur_raw.is_none()) || (!raw_pass && cur_mq.is_none()) {
            let sdata = &cb.segments[seg_idx].data;
            if raw_pass {
                cur_raw = Some(PktBitReader::new(sdata, 0));
                cur_mq = None;
            } else {
                cur_mq = Some(J2kMq::new(sdata));
                cur_raw = None;
            }
        }

        match pass_type {
            1 => {
                // Significance Propagation Pass (SPP)
                if raw_pass {
                    if let Some(raw) = cur_raw.as_mut() {
                        for sy in (0..cb_h).step_by(4) {
                            let sh = (cb_h - sy).min(4);
                            for x in 0..cb_w {
                                for r in 0..sh {
                                    let y = sy + r;
                                    let fi = (y + 1) * fw + (x + 1);
                                    if (flags[fi] & FLAG_SIG) != 0 || nb[fi] == 0 {
                                        continue;
                                    }
                                    flags[fi] |= FLAG_VISITED;
                                    if raw.read_bit().unwrap_or(0) != 0 {
                                        let sign = raw.read_bit().unwrap_or(0) as u8;
                                        mark_sig(flags, nb, fi, fw, y, causal, sign);
                                        mag[y * cb_w + x] |= bit_val;
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(mq) = cur_mq.as_mut() {
                    for sy in (0..cb_h).step_by(4) {
                        let sh = (cb_h - sy).min(4);
                        for x in 0..cb_w {
                            let mut fi = (sy + 1) * fw + (x + 1);
                            for r in 0..sh {
                                let fl = unsafe { *flags.get_unchecked(fi) };
                                let n_v = unsafe { *nb.get_unchecked(fi) };
                                if (fl & FLAG_SIG) == 0 && n_v != 0 {
                                    unsafe { *flags.get_unchecked_mut(fi) = fl | FLAG_VISITED };
                                    let zctx = unsafe { *zc_tbl.get_unchecked(n_v as usize) } as usize;
                                    if mq.decode(&mut cx[zctx]) != 0 {
                                        let y = sy + r;
                                        let (sctx, xbit) = sign_context_at(flags, fi, fw, r, causal);
                                        let sign = mq.decode(&mut cx[sctx]) ^ xbit;
                                        mark_sig(flags, nb, fi, fw, y, causal, sign);
                                        mag[y * cb_w + x] |= bit_val;
                                    }
                                }
                                fi += fw;
                            }
                        }
                    }
                }
            }
            2 => {
                // Magnitude Refinement Pass (MRP)
                if raw_pass {
                    if let Some(raw) = cur_raw.as_mut() {
                        for sy in (0..cb_h).step_by(4) {
                            let sh = (cb_h - sy).min(4);
                            for x in 0..cb_w {
                                for r in 0..sh {
                                    let y = sy + r;
                                    let fi = (y + 1) * fw + (x + 1);
                                    let fl = flags[fi];
                                    if (fl & (FLAG_SIG | FLAG_VISITED)) != FLAG_SIG {
                                        continue;
                                    }
                                    flags[fi] = fl | FLAG_REFINE;
                                    if raw.read_bit().unwrap_or(0) != 0 {
                                        mag[y * cb_w + x] |= bit_val;
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(mq) = cur_mq.as_mut() {
                    for sy in (0..cb_h).step_by(4) {
                        let sh = (cb_h - sy).min(4);
                        for x in 0..cb_w {
                            let mut fi = (sy + 1) * fw + (x + 1);
                            for r in 0..sh {
                                let fl = unsafe { *flags.get_unchecked(fi) };
                                if (fl & (FLAG_SIG | FLAG_VISITED)) == FLAG_SIG {
                                    let mctx = if (fl & FLAG_REFINE) != 0 {
                                        16
                                    } else if unsafe { *nb.get_unchecked(fi) } != 0 {
                                        15
                                    } else {
                                        14
                                    };
                                    unsafe { *flags.get_unchecked_mut(fi) = fl | FLAG_REFINE };
                                    if mq.decode(&mut cx[mctx]) != 0 {
                                        mag[(sy + r) * cb_w + x] |= bit_val;
                                    }
                                }
                                fi += fw;
                            }
                        }
                    }
                }
            }
            _ => {
                // Cleanup Pass (CP)
                let Some(mq) = cur_mq.as_mut() else {
                    break;
                };
                for sy in (0..cb_h).step_by(4) {
                    let sh = (cb_h - sy).min(4);
                    for x in 0..cb_w {
                        let fi0 = (sy + 1) * fw + (x + 1);
                        let mut r = 0usize;
                        if sh == 4 {
                            let f0 = unsafe { *flags.get_unchecked(fi0) };
                            let f1 = unsafe { *flags.get_unchecked(fi0 + fw) };
                            let f2 = unsafe { *flags.get_unchecked(fi0 + fw * 2) };
                            let f3 = unsafe { *flags.get_unchecked(fi0 + fw * 3) };
                            if ((f0 | f1 | f2 | f3) & (FLAG_SIG | FLAG_VISITED)) == 0 {
                                let n0 = unsafe { *nb.get_unchecked(fi0) };
                                let n1 = unsafe { *nb.get_unchecked(fi0 + fw) };
                                let n2 = unsafe { *nb.get_unchecked(fi0 + fw * 2) };
                                let n3 = unsafe { *nb.get_unchecked(fi0 + fw * 3) };
                                if (n0 | n1 | n2 | n3) == 0 {
                                    if mq.decode(&mut cx[17]) == 0 {
                                        continue;
                                    }
                                    let b1 = mq.decode(&mut cx[18]) as usize;
                                    let b0 = mq.decode(&mut cx[18]) as usize;
                                    r = (b1 << 1) | b0;
                                    let y = sy + r;
                                    let fi = fi0 + r * fw;
                                    let (sctx, xbit) = sign_context_at(flags, fi, fw, r, causal);
                                    let sign = mq.decode(&mut cx[sctx]) ^ xbit;
                                    mark_sig(flags, nb, fi, fw, y, causal, sign);
                                    mag[y * cb_w + x] |= bit_val;
                                    r += 1;
                                }
                            }
                        }
                        let mut fi = fi0 + r * fw;
                        while r < sh {
                            let fl = unsafe { *flags.get_unchecked(fi) };
                            if (fl & (FLAG_SIG | FLAG_VISITED)) == 0 {
                                let n_v = unsafe { *nb.get_unchecked(fi) };
                                let zctx = unsafe { *zc_tbl.get_unchecked(n_v as usize) } as usize;
                                if mq.decode(&mut cx[zctx]) != 0 {
                                    let y = sy + r;
                                    let (sctx, xbit) = sign_context_at(flags, fi, fw, r, causal);
                                    let sign = mq.decode(&mut cx[sctx]) ^ xbit;
                                    mark_sig(flags, nb, fi, fw, y, causal, sign);
                                    mag[y * cb_w + x] |= bit_val;
                                }
                            }
                            r += 1;
                            fi += fw;
                        }
                    }
                }
                if segmark {
                    for _ in 0..4 {
                        let _ = mq.decode(&mut cx[18]);
                    }
                }
                for f in flags.iter_mut() {
                    *f &= !FLAG_VISITED;
                }
            }
        }

        if reset_ctx {
            cx = init_ebcot_contexts();
        }
        if pass_type == 0 {
            cur_bp -= 1;
            pass_type = 1;
        } else if pass_type == 1 {
            pass_type = 2;
        } else {
            pass_type = 0;
        }
    }

    for y in 0..cb_h {
        let mrow = y * cb_w;
        let frow = (y + 1) * fw + 1;
        for x in 0..cb_w {
            let m = mag[mrow + x] & 0x7FFF_FFFF;
            if m != 0 {
                out[mrow + x] = if (flags[frow + x] & FLAG_SIGN) != 0 {
                    -(m as i32)
                } else {
                    m as i32
                };
            } else {
                out[mrow + x] = 0;
            }
        }
    }
    lowest_bp
}

// ============================================================================
// 5. 1D & 2D Inverse DWT (5-3 Reversible & 9-7 Irreversible, Annex F.3)
// ============================================================================

#[inline]
fn mirror_idx(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let ni = n as isize;
    while i < 0 || i >= ni {
        if i < 0 {
            i = -i;
        }
        if i >= ni {
            i = 2 * ni - 2 - i;
        }
    }
    i as usize
}

/// 1D inverse 5-3 reversible lifting (`cas = x0 & 1`, ISO 15444-1 Annex F.3.8.1).
fn idwt_1d_53(low: &[i32], high: &[i32], out: &mut [i32], cas: usize) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = if cas == 0 { low[0] } else { high[0] >> 1 };
        return;
    }
    // Interleave low (even coords) and high (odd coords)
    if cas == 0 {
        for (i, &v) in low.iter().enumerate() {
            if 2 * i < n { out[2 * i] = v; }
        }
        for (i, &v) in high.iter().enumerate() {
            if 2 * i + 1 < n { out[2 * i + 1] = v; }
        }
        // Step 1: update even indices
        for i in (0..n).step_by(2) {
            let l = out[mirror_idx(i as isize - 1, n)];
            let r = out[mirror_idx(i as isize + 1, n)];
            out[i] -= (l + r + 2) >> 2;
        }
        // Step 2: predict odd indices
        for i in (1..n).step_by(2) {
            let l = out[mirror_idx(i as isize - 1, n)];
            let r = out[mirror_idx(i as isize + 1, n)];
            out[i] += (l + r) >> 1;
        }
    } else {
        for (i, &v) in high.iter().enumerate() {
            if 2 * i < n { out[2 * i] = v; }
        }
        for (i, &v) in low.iter().enumerate() {
            if 2 * i + 1 < n { out[2 * i + 1] = v; }
        }
        // Even coords are at odd indices `1, 3, ...`
        for i in (1..n).step_by(2) {
            let l = out[mirror_idx(i as isize - 1, n)];
            let r = out[mirror_idx(i as isize + 1, n)];
            out[i] -= (l + r + 2) >> 2;
        }
        for i in (0..n).step_by(2) {
            let l = out[mirror_idx(i as isize - 1, n)];
            let r = out[mirror_idx(i as isize + 1, n)];
            out[i] += (l + r) >> 1;
        }
    }
}

/// Branch-free 1D inverse 9-7 irreversible lifting (`f32`, `cas = x0 & 1`, ISO 15444-1 Annex F.3.8.2).
fn idwt_1d_97_f32(low: &[f32], high: &[f32], out: &mut [f32], cas: usize) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = if cas == 0 { low[0] } else { high[0] * 0.5 };
        return;
    }
    const ALPHA: f32 = -1.586134342059924;
    const BETA: f32 = -0.052980118572961;
    const GAMMA: f32 = 0.882911075530934;
    const DELTA: f32 = 0.443506852043971;
    const K: f32 = 1.230174104914001;
    const INV_K: f32 = 1.0 / K;

    let even_start = cas;
    let odd_start = 1 - cas;

    if cas == 0 {
        for (i, &v) in low.iter().enumerate() {
            if 2 * i < n { out[2 * i] = v * K; }
        }
        for (i, &v) in high.iter().enumerate() {
            if 2 * i + 1 < n { out[2 * i + 1] = v * INV_K; }
        }
    } else {
        for (i, &v) in high.iter().enumerate() {
            if 2 * i < n { out[2 * i] = v * INV_K; }
        }
        for (i, &v) in low.iter().enumerate() {
            if 2 * i + 1 < n { out[2 * i + 1] = v * K; }
        }
    }

    #[inline(always)]
    fn lift_step(out: &mut [f32], start: usize, coeff: f32) {
        let n = out.len();
        let mut i = start;
        if i == 0 {
            out[0] -= coeff * (out[1] + out[1]);
            i = 2;
        }
        while i + 1 < n {
            out[i] -= coeff * (out[i - 1] + out[i + 1]);
            i += 2;
        }
        if i == n - 1 {
            out[i] -= coeff * (out[i - 1] + out[i - 1]);
        }
    }

    lift_step(out, even_start, DELTA);
    lift_step(out, odd_start, GAMMA);
    lift_step(out, even_start, BETA);
    lift_step(out, odd_start, ALPHA);
}

/// Cache-resident row-wise 2D vertical 9-7 IDWT over a column strip `[bx0..bx1)` in 64-wide L1 tiles!
/// Eliminates strided column gather/scatter cache misses and enables NEON `fmls v.4s` auto-vectorization.
fn idwt_2d_vert_97_strip(
    top: &[f32],
    bot: &[f32],
    next_ptr: usize,
    nw: usize,
    ll_h: usize,
    lh_h: usize,
    nh: usize,
    cas_y: usize,
    bx0: usize,
    bx1: usize,
) {
    if nh == 0 || bx0 >= bx1 {
        return;
    }
    const ALPHA: f32 = -1.586134342059924;
    const BETA: f32 = -0.052980118572961;
    const GAMMA: f32 = 0.882911075530934;
    const DELTA: f32 = 0.443506852043971;
    const K: f32 = 1.230174104914001;
    const INV_K: f32 = 1.0 / K;

    let base = next_ptr as *mut f32;
    if nh == 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(bx0), bx1 - bx0) };
        if cas_y == 0 {
            dst.copy_from_slice(&top[bx0..bx1]);
        } else {
            for (d, &s) in dst.iter_mut().zip(&bot[bx0..bx1]) {
                *d = s * 0.5;
            }
        }
        return;
    }

    let even_start = cas_y;
    let odd_start = 1 - cas_y;
    const TILE: usize = 64;

    let mut tx0 = bx0;
    while tx0 < bx1 {
        let tx1 = (tx0 + TILE).min(bx1);
        let tw = tx1 - tx0;
        if cas_y == 0 {
            for y in 0..ll_h {
                let dy = 2 * y;
                if dy < nh {
                    let src = &top[y * nw + tx0..y * nw + tx1];
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s * K;
                    }
                }
            }
            for y in 0..lh_h {
                let dy = 2 * y + 1;
                if dy < nh {
                    let src = &bot[y * nw + tx0..y * nw + tx1];
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s * INV_K;
                    }
                }
            }
        } else {
            for y in 0..lh_h {
                let dy = 2 * y;
                if dy < nh {
                    let src = &bot[y * nw + tx0..y * nw + tx1];
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s * INV_K;
                    }
                }
            }
            for y in 0..ll_h {
                let dy = 2 * y + 1;
                if dy < nh {
                    let src = &top[y * nw + tx0..y * nw + tx1];
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s * K;
                    }
                }
            }
        }

        let lift_rows = |start: usize, coeff: f32| {
            let mut y = start;
            while y < nh {
                let ym = if y == 0 { 1 } else { y - 1 };
                let yp = if y + 1 == nh { nh - 2 } else { y + 1 };
                unsafe {
                    let cur = std::slice::from_raw_parts_mut(base.add(y * nw + tx0), tw);
                    let prev = std::slice::from_raw_parts(base.add(ym * nw + tx0), tw);
                    let nxt = std::slice::from_raw_parts(base.add(yp * nw + tx0), tw);
                    for i in 0..tw {
                        cur[i] -= coeff * (prev[i] + nxt[i]);
                    }
                }
                y += 2;
            }
        };
        lift_rows(even_start, DELTA);
        lift_rows(odd_start, GAMMA);
        lift_rows(even_start, BETA);
        lift_rows(odd_start, ALPHA);

        tx0 = tx1;
    }
}

/// Cache-resident row-wise 2D vertical 5-3 reversible IDWT over a column strip `[bx0..bx1)`.
fn idwt_2d_vert_53_strip(
    top: &[i32],
    bot: &[i32],
    next_ptr: usize,
    nw: usize,
    ll_h: usize,
    lh_h: usize,
    nh: usize,
    cas_y: usize,
    bx0: usize,
    bx1: usize,
) {
    if nh == 0 || bx0 >= bx1 {
        return;
    }
    let base = next_ptr as *mut i32;
    if nh == 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(bx0), bx1 - bx0) };
        if cas_y == 0 {
            dst.copy_from_slice(&top[bx0..bx1]);
        } else {
            for (d, &s) in dst.iter_mut().zip(&bot[bx0..bx1]) {
                *d = s >> 1;
            }
        }
        return;
    }
    let even_start = cas_y;
    let odd_start = 1 - cas_y;
    const TILE: usize = 64;

    let mut tx0 = bx0;
    while tx0 < bx1 {
        let tx1 = (tx0 + TILE).min(bx1);
        let tw = tx1 - tx0;
        if cas_y == 0 {
            for y in 0..ll_h {
                let dy = 2 * y;
                if dy < nh {
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    dst.copy_from_slice(&top[y * nw + tx0..y * nw + tx1]);
                }
            }
            for y in 0..lh_h {
                let dy = 2 * y + 1;
                if dy < nh {
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    dst.copy_from_slice(&bot[y * nw + tx0..y * nw + tx1]);
                }
            }
        } else {
            for y in 0..lh_h {
                let dy = 2 * y;
                if dy < nh {
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    dst.copy_from_slice(&bot[y * nw + tx0..y * nw + tx1]);
                }
            }
            for y in 0..ll_h {
                let dy = 2 * y + 1;
                if dy < nh {
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(dy * nw + tx0), tw) };
                    dst.copy_from_slice(&top[y * nw + tx0..y * nw + tx1]);
                }
            }
        }
        let mut y = even_start;
        while y < nh {
            let ym = if y == 0 { 1 } else { y - 1 };
            let yp = if y + 1 == nh { nh - 2 } else { y + 1 };
            unsafe {
                let cur = std::slice::from_raw_parts_mut(base.add(y * nw + tx0), tw);
                let prev = std::slice::from_raw_parts(base.add(ym * nw + tx0), tw);
                let nxt = std::slice::from_raw_parts(base.add(yp * nw + tx0), tw);
                for i in 0..tw {
                    cur[i] -= (prev[i] + nxt[i] + 2) >> 2;
                }
            }
            y += 2;
        }
        let mut y = odd_start;
        while y < nh {
            let ym = if y == 0 { 1 } else { y - 1 };
            let yp = if y + 1 == nh { nh - 2 } else { y + 1 };
            unsafe {
                let cur = std::slice::from_raw_parts_mut(base.add(y * nw + tx0), tw);
                let prev = std::slice::from_raw_parts(base.add(ym * nw + tx0), tw);
                let nxt = std::slice::from_raw_parts(base.add(yp * nw + tx0), tw);
                for i in 0..tw {
                    cur[i] += (prev[i] + nxt[i]) >> 1;
                }
            }
            y += 2;
        }
        tx0 = tx1;
    }
}

// ============================================================================
// 6. Tile Packet Parsing, Subband Reconstruction & Image Assembly
// ============================================================================

struct SubbandGeom {
    subband_type: u8, // 0=LL, 1=HL, 2=LH, 3=HH (note: ZC uses 0=LL, 1=LH, 2=HL, 3=HH!)
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    cb_w: u32,
    cb_h: u32,
    cb_x0: u32,
    cb_y0: u32,
    ncbx: usize,
    ncby: usize,
    step_exp: u8,
    step_mant: u16,
    guard_bits: u8,
    cbs: Vec<CodeblockState>,
}

struct PrecinctTrees {
    // Per subband inside this resolution (1 for r=0 [LL], 3 for r>0 [HL, LH, HH])
    inc: Vec<TagTree>,
    zbp: Vec<TagTree>,
    // Local codeblock ranges `(cbx0, cby0, cbx1, cby1)` in subband grid
    cb_ranges: Vec<(usize, usize, usize, usize)>,
}

struct ResolutionGeom {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    ppx: u8,
    ppy: u8,
    npx: usize,
    npy: usize,
    subbands: Vec<SubbandGeom>, // r=0: [LL]; r>0: [HL, LH, HH]
    precincts: Vec<PrecinctTrees>,
}

const MAX_JPX_PRECINCTS: usize = 262_144;
const MAX_JPX_CODEBLOCKS: usize = 262_144;
const MAX_JPX_WORK_BYTES: usize = 512 * 1024 * 1024;

fn build_tile_component_resolutions(
    tcx0: u32,
    tcy0: u32,
    tcx1: u32,
    tcy1: u32,
    cod: &CodingParams,
    qcd: &QuantParams,
    precinct_budget: &mut usize,
    cb_budget: &mut usize,
) -> Result<Vec<ResolutionGeom>> {
    let nl = cod.num_decomp;
    let mut res_list = Vec::with_capacity(nl + 1);
    let mut sb_idx = 0usize;

    for r in 0..=nl {
        let shift = nl - r;
        let rx0 = ceil_div_pow2(tcx0, shift);
        let ry0 = ceil_div_pow2(tcy0, shift);
        let rx1 = ceil_div_pow2(tcx1, shift);
        let ry1 = ceil_div_pow2(tcy1, shift);

        let (ppx, ppy) = cod.precinct_exps.get(r).copied().unwrap_or((15, 15));
        let (npx, npy) = if rx1 <= rx0 || ry1 <= ry0 {
            (0, 0)
        } else {
            let px0 = floor_div_pow2(rx0, ppx as usize);
            let px1 = ceil_div_pow2(rx1, ppx as usize);
            let py0 = floor_div_pow2(ry0, ppy as usize);
            let py1 = ceil_div_pow2(ry1, ppy as usize);
            ((px1 - px0) as usize, (py1 - py0) as usize)
        };
        let n_prec = npx
            .checked_mul(npy)
            .ok_or_else(|| PdfError::Limit("jpx: precinct count overflow".into()))?;
        if n_prec > *precinct_budget {
            return Err(PdfError::Limit("jpx: precinct count exceeds limit".into()));
        }
        *precinct_budget -= n_prec;

        // Effective codeblock exponents clipped to precinct exponents (ISO 15444-1 B.7, `A2-ALTO-01`:
        // no artificial `.max(2)` floor so small precincts `ppx/ppy == 1..2` produce valid codeblocks!)
        let xcb = if r == 0 {
            cod.cb_w_exp.min(ppx)
        } else {
            cod.cb_w_exp.min(ppx.saturating_sub(1))
        };
        let ycb = if r == 0 {
            cod.cb_h_exp.min(ppy)
        } else {
            cod.cb_h_exp.min(ppy.saturating_sub(1))
        };

        let sb_types: &[u8] = if r == 0 { &[0] } else { &[1, 2, 3] }; // 0=LL, 1=HL, 2=LH, 3=HH
        let mut subbands = Vec::with_capacity(sb_types.len());

        for &st in sb_types {
            let (nb, xo, yo) = if r == 0 {
                (nl, 0u32, 0u32)
            } else {
                let nb = nl + 1 - r;
                let xo = if st == 1 || st == 3 { 1u32 } else { 0u32 }; // HL, HH
                let yo = if st == 2 || st == 3 { 1u32 } else { 0u32 }; // LH, HH
                (nb, xo, yo)
            };
            let denom = 1u64 << nb.min(31);
            let half = if nb > 0 { 1u64 << (nb - 1) } else { 0 };
            let sx0 = ((tcx0 as u64).saturating_sub(xo as u64 * half) + denom - 1) / denom;
            let sy0 = ((tcy0 as u64).saturating_sub(yo as u64 * half) + denom - 1) / denom;
            let sx1 = ((tcx1 as u64).saturating_sub(xo as u64 * half) + denom - 1) / denom;
            let sy1 = ((tcy1 as u64).saturating_sub(yo as u64 * half) + denom - 1) / denom;
            let (sx0, sy0, sx1, sy1) = (sx0 as u32, sy0 as u32, sx1 as u32, sy1 as u32);

            let (cb_x0, cb_y0, ncbx, ncby) = if sx1 <= sx0 || sy1 <= sy0 {
                (0, 0, 0, 0)
            } else {
                let cx0 = floor_div_pow2(sx0, xcb as usize);
                let cy0 = floor_div_pow2(sy0, ycb as usize);
                let cx1 = ceil_div_pow2(sx1, xcb as usize);
                let cy1 = ceil_div_pow2(sy1, ycb as usize);
                (cx0, cy0, (cx1 - cx0) as usize, (cy1 - cy0) as usize)
            };

            let (step_exp, step_mant) = if qcd.style == 1 {
                // Scalar derived: derive from LL step (exp0, mant0)
                let (e0, m0) = qcd.steps.first().copied().unwrap_or((8, 0));
                let e = (e0 as i32 - nl as i32 + nb as i32).max(0) as u8;
                (e, m0)
            } else {
                qcd.steps.get(sb_idx).copied().unwrap_or((8, 0))
            };
            sb_idx += 1;

            let n_cbs = ncbx
                .checked_mul(ncby)
                .ok_or_else(|| PdfError::Limit("jpx: codeblock count overflow".into()))?;
            if n_cbs > *cb_budget {
                return Err(PdfError::Limit("jpx: codeblock count exceeds limit".into()));
            }
            *cb_budget -= n_cbs;
            let mut cbs = Vec::with_capacity(n_cbs);
            for _ in 0..n_cbs {
                cbs.push(CodeblockState::new());
            }
            subbands.push(SubbandGeom {
                subband_type: st,
                x0: sx0,
                y0: sy0,
                x1: sx1,
                y1: sy1,
                cb_w: 1u32 << xcb,
                cb_h: 1u32 << ycb,
                cb_x0,
                cb_y0,
                ncbx,
                ncby,
                step_exp,
                step_mant,
                guard_bits: qcd.guard_bits,
                cbs,
            });
        }

        // Build per-precinct inclusion & ZBP tag-trees
        let mut precincts = Vec::with_capacity(npx * npy);
        let p_sb_x = if r == 0 { ppx } else { ppx.saturating_sub(1) };
        let p_sb_y = if r == 0 { ppy } else { ppy.saturating_sub(1) };
        let px_orig = floor_div_pow2(rx0, ppx as usize);
        let py_orig = floor_div_pow2(ry0, ppy as usize);

        for py in 0..npy {
            for px in 0..npx {
                let mut inc = Vec::with_capacity(subbands.len());
                let mut zbp = Vec::with_capacity(subbands.len());
                let mut cb_ranges = Vec::with_capacity(subbands.len());
                let pr_x0 = (px_orig + px as u32) << p_sb_x.min(30);
                let pr_y0 = (py_orig + py as u32) << p_sb_y.min(30);
                let pr_x1 = pr_x0.saturating_add(1u32 << p_sb_x.min(30));
                let pr_y1 = pr_y0.saturating_add(1u32 << p_sb_y.min(30));

                for sb in &subbands {
                    let ix0 = pr_x0.max(sb.x0);
                    let iy0 = pr_y0.max(sb.y0);
                    let ix1 = pr_x1.min(sb.x1);
                    let iy1 = pr_y1.min(sb.y1);
                    if ix1 <= ix0 || iy1 <= iy0 || sb.ncbx == 0 || sb.ncby == 0 {
                        inc.push(TagTree::new(0, 0));
                        zbp.push(TagTree::new(0, 0));
                        cb_ranges.push((0, 0, 0, 0));
                    } else {
                        let c0x = (floor_div_pow2(ix0, xcb as usize).saturating_sub(sb.cb_x0) as usize).min(sb.ncbx);
                        let c0y = (floor_div_pow2(iy0, ycb as usize).saturating_sub(sb.cb_y0) as usize).min(sb.ncby);
                        let c1x = (ceil_div_pow2(ix1, xcb as usize).saturating_sub(sb.cb_x0) as usize).min(sb.ncbx);
                        let c1y = (ceil_div_pow2(iy1, ycb as usize).saturating_sub(sb.cb_y0) as usize).min(sb.ncby);
                        let w = c1x.saturating_sub(c0x);
                        let h = c1y.saturating_sub(c0y);
                        inc.push(TagTree::new(w, h));
                        zbp.push(TagTree::new(w, h));
                        cb_ranges.push((c0x, c0y, c1x, c1y));
                    }
                }
                precincts.push(PrecinctTrees {
                    inc,
                    zbp,
                    cb_ranges,
                });
            }
        }

        res_list.push(ResolutionGeom {
            x0: rx0,
            y0: ry0,
            x1: rx1,
            y1: ry1,
            ppx,
            ppy,
            npx,
            npy,
            subbands,
            precincts,
        });
    }
    Ok(res_list)
}

fn read_num_passes(br: &mut PktBitReader<'_>) -> Option<usize> {
    if br.read_bit()? == 0 {
        return Some(1);
    }
    if br.read_bit()? == 0 {
        return Some(2);
    }
    let v2 = br.read_bits(2)?;
    if v2 < 3 {
        return Some(3 + v2 as usize);
    }
    let v5 = br.read_bits(5)?;
    if v5 < 31 {
        return Some(6 + v5 as usize);
    }
    let v7 = br.read_bits(7)?;
    Some(37 + v7 as usize)
}

fn parse_one_packet(
    data: &[u8],
    mut pos: usize,
    layer: u32,
    scod: u8,
    cb_style: u8,
    res: &mut ResolutionGeom,
    prec_idx: usize,
) -> usize {
    if pos >= data.len() || prec_idx >= res.precincts.len() {
        return pos;
    }
    // Optional SOP marker (`FF 91 00 04 Lsop`, 6 bytes)
    if (scod & 0x02) != 0 && pos + 6 <= data.len() && data[pos] == 0xFF && data[pos + 1] == 0x91 {
        pos += 6;
    }
    let mut br = PktBitReader::new(data, pos);
    let Some(non_empty) = br.read_bit() else {
        return data.len();
    };
    if non_empty == 0 {
        let mut next = br.finish_header();
        if (scod & 0x04) != 0 && next + 2 <= data.len() && data[next] == 0xFF && data[next + 1] == 0x92 {
            next += 2;
        }
        return next;
    }

    let bypass = (cb_style & 0x01) != 0;
    let termall = (cb_style & 0x04) != 0;

    // Collect `(sb_idx, cb_idx, segment_lengths)` to slice packet body after header ends
    let mut contribs: Vec<(usize, usize, Vec<(usize, usize)>)> = Vec::new();
    let prec = &mut res.precincts[prec_idx];

    for (sbi, sb) in res.subbands.iter_mut().enumerate() {
        let (c0x, c0y, c1x, c1y) = prec.cb_ranges[sbi];
        for cy in c0y..c1y {
            for cx in c0x..c1x {
                let lx = cx - c0x;
                let ly = cy - c0y;
                let cb_idx = cy * sb.ncbx + cx;
                let cb = &mut sb.cbs[cb_idx];

                let included_now = if cb.included {
                    match br.read_bit() {
                        Some(b) => b != 0,
                        None => return data.len(),
                    }
                } else {
                    match prec.inc[sbi].decode(lx, ly, layer + 1, &mut br) {
                        Some(v) => v <= layer,
                        None => return data.len(),
                    }
                };
                if !included_now {
                    continue;
                }
                if !cb.included {
                    cb.included = true;
                    // Decode number of leading zero bitplanes via ZBP tag tree
                    let mut thr = 1u32;
                    loop {
                        let Some(val) = prec.zbp[sbi].decode(lx, ly, thr, &mut br) else {
                            return data.len();
                        };
                        if val < thr {
                            cb.zero_bps = val;
                            break;
                        }
                        thr += 1;
                        if thr > 64 {
                            return data.len();
                        }
                    }
                }
                let Some(np) = read_num_passes(&mut br) else {
                    return data.len();
                };
                // Lblock increment (unary 1s terminated by 0)
                while let Some(b) = br.read_bit() {
                    if b == 1 {
                        cb.lblock = cb.lblock.saturating_add(1);
                    } else {
                        break;
                    }
                }

                // Determine segment partition for these `np` passes (TERMALL / BYPASS vs normal)
                let start_pass = cb.total_passes;
                let mut seg_passes: Vec<usize> = Vec::new();
                if termall {
                    for _ in 0..np {
                        seg_passes.push(1);
                    }
                } else if bypass {
                    let mut rem = np;
                    let mut cur = start_pass;
                    while rem > 0 {
                        let is_raw = cur >= 10 && (cur % 3 == 1 || cur % 3 == 2);
                        let run = if cur < 10 {
                            rem.min(10 - cur)
                        } else if is_raw {
                            // SPP + MRP together (up to 2 passes)
                            let until_clean = 3 - (cur % 3);
                            rem.min(until_clean)
                        } else {
                            // Single Cleanup pass
                            1
                        };
                        seg_passes.push(run);
                        cur += run;
                        rem -= run;
                    }
                } else {
                    seg_passes.push(np);
                }

                let mut seg_lens: Vec<(usize, usize)> = Vec::with_capacity(seg_passes.len());
                for sp in seg_passes {
                    let floor_log2 = (usize::BITS - 1 - sp.leading_zeros()) as u32;
                    let nbits = cb.lblock.saturating_add(floor_log2).min(30);
                    let Some(slen) = br.read_bits(nbits) else {
                        return data.len();
                    };
                    seg_lens.push((sp, slen as usize));
                }
                cb.total_passes += np;
                contribs.push((sbi, cb_idx, seg_lens));
            }
        }
    }

    let mut body_pos = br.finish_header();
    // Optional EPH marker (`FF 92`, 2 bytes)
    if (scod & 0x04) != 0 && body_pos + 2 <= data.len() && data[body_pos] == 0xFF && data[body_pos + 1] == 0x92 {
        body_pos += 2;
    }

    // ISO 15444-1 Table D.9 (`A2-ALTO-02`): under `BYPASS` without `TERMALL`, passes 0..10 share
    // segment 0 (MQ), then each bitplane alternates a 2-pass RAW segment (SPP+MRP) and 1-pass MQ segment (Cleanup).
    #[inline]
    fn bypass_seg_id(pass_idx: usize) -> usize {
        if pass_idx < 10 {
            0
        } else {
            let rel = pass_idx - 10;
            1 + (rel / 3) * 2 + if (rel % 3) < 2 { 0 } else { 1 }
        }
    }

    for (sbi, cb_idx, seg_lens) in contribs {
        let cb = &mut res.subbands[sbi].cbs[cb_idx];
        let mut cur_pass_start = cb.segments.iter().map(|s| s.num_passes).sum::<usize>();
        for (sp, slen) in seg_lens {
            let end = body_pos.saturating_add(slen).min(data.len());
            if slen > 0 || sp > 0 {
                if !termall && !bypass {
                    if let Some(last) = cb.segments.last_mut() {
                        last.data.extend_from_slice(&data[body_pos..end]);
                        last.num_passes += sp;
                    } else {
                        cb.segments.push(CodeblockSegment {
                            data: data[body_pos..end].to_vec(),
                            num_passes: sp,
                        });
                    }
                } else if bypass && !termall {
                    let same_seg = cur_pass_start > 0
                        && bypass_seg_id(cur_pass_start) == bypass_seg_id(cur_pass_start - 1);
                    if same_seg {
                        if let Some(last) = cb.segments.last_mut() {
                            last.data.extend_from_slice(&data[body_pos..end]);
                            last.num_passes += sp;
                        } else {
                            cb.segments.push(CodeblockSegment {
                                data: data[body_pos..end].to_vec(),
                                num_passes: sp,
                            });
                        }
                    } else {
                        cb.segments.push(CodeblockSegment {
                            data: data[body_pos..end].to_vec(),
                            num_passes: sp,
                        });
                    }
                } else {
                    cb.segments.push(CodeblockSegment {
                        data: data[body_pos..end].to_vec(),
                        num_passes: sp,
                    });
                }
                cur_pass_start += sp;
            }
            body_pos = end;
        }
    }
    body_pos
}

fn parse_tile_packets(
    tile_data: &[u8],
    cod_per_comp: &[CodingParams],
    comps_res: &mut [Vec<ResolutionGeom>],
    siz: &SizInfo,
    tx0: u32,
    ty0: u32,
    tx1: u32,
    ty1: u32,
) {
    let ncomp = comps_res.len();
    if ncomp == 0 || tile_data.is_empty() {
        return;
    }
    let main_cod = &cod_per_comp[0];
    let nlay = main_cod.num_layers;
    let max_res = comps_res.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut pos = 0usize;

    match main_cod.prog_order {
        0 => {
            // LRCP
            for l in 0..nlay {
                for r in 0..max_res {
                    for c in 0..ncomp {
                        if r < comps_res[c].len() {
                            let nprec = comps_res[c][r].precincts.len();
                            for p in 0..nprec {
                                if pos >= tile_data.len() { return; }
                                pos = parse_one_packet(tile_data, pos, l as u32, cod_per_comp[c].scod, cod_per_comp[c].cb_style, &mut comps_res[c][r], p);
                            }
                        }
                    }
                }
            }
        }
        1 => {
            // RLCP
            for r in 0..max_res {
                for l in 0..nlay {
                    for c in 0..ncomp {
                        if r < comps_res[c].len() {
                            let nprec = comps_res[c][r].precincts.len();
                            for p in 0..nprec {
                                if pos >= tile_data.len() { return; }
                                pos = parse_one_packet(tile_data, pos, l as u32, cod_per_comp[c].scod, cod_per_comp[c].cb_style, &mut comps_res[c][r], p);
                            }
                        }
                    }
                }
            }
        }
        2 => {
            // RPCL
            for r in 0..max_res {
                let mut dx = u32::MAX;
                let mut dy = u32::MAX;
                for c in 0..ncomp {
                    if r < comps_res[c].len() {
                        let nl = cod_per_comp[c].num_decomp;
                        let s = nl - r;
                        let step_x = siz.comps[c].xrsiz.saturating_mul(1u32 << (comps_res[c][r].ppx as usize + s).min(30));
                        let step_y = siz.comps[c].yrsiz.saturating_mul(1u32 << (comps_res[c][r].ppy as usize + s).min(30));
                        if step_x > 0 { dx = dx.min(step_x); }
                        if step_y > 0 { dy = dy.min(step_y); }
                    }
                }
                if dx == u32::MAX || dy == u32::MAX { continue; }
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for c in 0..ncomp {
                            if r < comps_res[c].len() {
                                let nl = cod_per_comp[c].num_decomp;
                                let s = nl - r;
                                let ppx = comps_res[c][r].ppx as usize;
                                let ppy = comps_res[c][r].ppy as usize;
                                let sx = siz.comps[c].xrsiz.saturating_mul(1u32 << (ppx + s).min(30));
                                let sy = siz.comps[c].yrsiz.saturating_mul(1u32 << (ppy + s).min(30));
                                let r_x0 = comps_res[c][r].x0;
                                let r_y0 = comps_res[c][r].y0;
                                let match_x = (x % sx == 0) || (x == tx0 && (r_x0 << s) % (1u32 << (ppx + s).min(30)) != 0);
                                let match_y = (y % sy == 0) || (y == ty0 && (r_y0 << s) % (1u32 << (ppy + s).min(30)) != 0);
                                if match_x && match_y {
                                    let px = (ceil_div_u32(x, siz.comps[c].xrsiz) >> (ppx + s).min(31))
                                        .saturating_sub(floor_div_pow2(r_x0, ppx)) as usize;
                                    let py = (ceil_div_u32(y, siz.comps[c].yrsiz) >> (ppy + s).min(31))
                                        .saturating_sub(floor_div_pow2(r_y0, ppy)) as usize;
                                    if px < comps_res[c][r].npx && py < comps_res[c][r].npy {
                                        let pidx = py * comps_res[c][r].npx + px;
                                        for l in 0..nlay {
                                            if pos >= tile_data.len() { return; }
                                            pos = parse_one_packet(tile_data, pos, l as u32, cod_per_comp[c].scod, cod_per_comp[c].cb_style, &mut comps_res[c][r], pidx);
                                        }
                                    }
                                }
                            }
                        }
                        x = if x == tx0 { ((tx0 / dx) + 1).saturating_mul(dx) } else { x.saturating_add(dx) };
                    }
                    y = if y == ty0 { ((ty0 / dy) + 1).saturating_mul(dy) } else { y.saturating_add(dy) };
                }
            }
        }
        3 => {
            // PCRL
            let mut dx = u32::MAX;
            let mut dy = u32::MAX;
            for c in 0..ncomp {
                let nl = cod_per_comp[c].num_decomp;
                for r in 0..comps_res[c].len() {
                    let s = nl - r;
                    let step_x = siz.comps[c].xrsiz.saturating_mul(1u32 << (comps_res[c][r].ppx as usize + s).min(30));
                    let step_y = siz.comps[c].yrsiz.saturating_mul(1u32 << (comps_res[c][r].ppy as usize + s).min(30));
                    if step_x > 0 { dx = dx.min(step_x); }
                    if step_y > 0 { dy = dy.min(step_y); }
                }
            }
            if dx == u32::MAX || dy == u32::MAX { return; }
            let mut y = ty0;
            while y < ty1 {
                let mut x = tx0;
                while x < tx1 {
                    for c in 0..ncomp {
                        let nl = cod_per_comp[c].num_decomp;
                        for r in 0..comps_res[c].len() {
                            let s = nl - r;
                            let ppx = comps_res[c][r].ppx as usize;
                            let ppy = comps_res[c][r].ppy as usize;
                            let sx = siz.comps[c].xrsiz.saturating_mul(1u32 << (ppx + s).min(30));
                            let sy = siz.comps[c].yrsiz.saturating_mul(1u32 << (ppy + s).min(30));
                            let r_x0 = comps_res[c][r].x0;
                            let r_y0 = comps_res[c][r].y0;
                            let match_x = (x % sx == 0) || (x == tx0 && (r_x0 << s) % (1u32 << (ppx + s).min(30)) != 0);
                            let match_y = (y % sy == 0) || (y == ty0 && (r_y0 << s) % (1u32 << (ppy + s).min(30)) != 0);
                            if match_x && match_y {
                                let px = (ceil_div_u32(x, siz.comps[c].xrsiz) >> (ppx + s).min(31))
                                    .saturating_sub(floor_div_pow2(r_x0, ppx)) as usize;
                                let py = (ceil_div_u32(y, siz.comps[c].yrsiz) >> (ppy + s).min(31))
                                    .saturating_sub(floor_div_pow2(r_y0, ppy)) as usize;
                                if px < comps_res[c][r].npx && py < comps_res[c][r].npy {
                                    let pidx = py * comps_res[c][r].npx + px;
                                    for l in 0..nlay {
                                        if pos >= tile_data.len() { return; }
                                        pos = parse_one_packet(tile_data, pos, l as u32, cod_per_comp[c].scod, cod_per_comp[c].cb_style, &mut comps_res[c][r], pidx);
                                    }
                                }
                            }
                        }
                    }
                    x = if x == tx0 { ((tx0 / dx) + 1).saturating_mul(dx) } else { x.saturating_add(dx) };
                }
                y = if y == ty0 { ((ty0 / dy) + 1).saturating_mul(dy) } else { y.saturating_add(dy) };
            }
        }
        _ => {
            // CPRL
            for c in 0..ncomp {
                let nl = cod_per_comp[c].num_decomp;
                let mut dx = u32::MAX;
                let mut dy = u32::MAX;
                for r in 0..comps_res[c].len() {
                    let s = nl - r;
                    let step_x = siz.comps[c].xrsiz.saturating_mul(1u32 << (comps_res[c][r].ppx as usize + s).min(30));
                    let step_y = siz.comps[c].yrsiz.saturating_mul(1u32 << (comps_res[c][r].ppy as usize + s).min(30));
                    if step_x > 0 { dx = dx.min(step_x); }
                    if step_y > 0 { dy = dy.min(step_y); }
                }
                if dx == u32::MAX || dy == u32::MAX { continue; }
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for r in 0..comps_res[c].len() {
                            let s = nl - r;
                            let ppx = comps_res[c][r].ppx as usize;
                            let ppy = comps_res[c][r].ppy as usize;
                            let sx = siz.comps[c].xrsiz.saturating_mul(1u32 << (ppx + s).min(30));
                            let sy = siz.comps[c].yrsiz.saturating_mul(1u32 << (ppy + s).min(30));
                            let r_x0 = comps_res[c][r].x0;
                            let r_y0 = comps_res[c][r].y0;
                            let match_x = (x % sx == 0) || (x == tx0 && (r_x0 << s) % (1u32 << (ppx + s).min(30)) != 0);
                            let match_y = (y % sy == 0) || (y == ty0 && (r_y0 << s) % (1u32 << (ppy + s).min(30)) != 0);
                            if match_x && match_y {
                                let px = (ceil_div_u32(x, siz.comps[c].xrsiz) >> (ppx + s).min(31))
                                    .saturating_sub(floor_div_pow2(r_x0, ppx)) as usize;
                                let py = (ceil_div_u32(y, siz.comps[c].yrsiz) >> (ppy + s).min(31))
                                    .saturating_sub(floor_div_pow2(r_y0, ppy)) as usize;
                                if px < comps_res[c][r].npx && py < comps_res[c][r].npy {
                                    let pidx = py * comps_res[c][r].npx + px;
                                    for l in 0..nlay {
                                        if pos >= tile_data.len() { return; }
                                        pos = parse_one_packet(tile_data, pos, l as u32, cod_per_comp[c].scod, cod_per_comp[c].cb_style, &mut comps_res[c][r], pidx);
                                    }
                                }
                            }
                        }
                        x = if x == tx0 { ((tx0 / dx) + 1).saturating_mul(dx) } else { x.saturating_add(dx) };
                    }
                    y = if y == ty0 { ((ty0 / dy) + 1).saturating_mul(dy) } else { y.saturating_add(dy) };
                }
            }
        }
    }
}

fn decode_cb_to_i32(sb: &SubbandGeom, idx: usize, cb_style: u8, out_ptr: usize, sw: usize) {
    let cy = idx / sb.ncbx;
    let cx = idx - cy * sb.ncbx;
    let by0 = ((sb.cb_y0 + cy as u32) * sb.cb_h).max(sb.y0);
    let by1 = ((sb.cb_y0 + cy as u32 + 1) * sb.cb_h).min(sb.y1);
    let ch = by1.saturating_sub(by0) as usize;
    let bx0 = ((sb.cb_x0 + cx as u32) * sb.cb_w).max(sb.x0);
    let bx1 = ((sb.cb_x0 + cx as u32 + 1) * sb.cb_w).min(sb.x1);
    let cw = bx1.saturating_sub(bx0) as usize;
    if cw == 0 || ch == 0 {
        return;
    }
    let cb = &sb.cbs[idx];
    if cb.total_passes == 0 {
        return;
    }
    let zc_sb = match sb.subband_type {
        0 => 0,
        1 => 2,
        2 => 1,
        _ => 3,
    };
    let num_bps = (sb.guard_bits as u32 + sb.step_exp as u32).saturating_sub(1).min(31);
    let n = cw * ch;
    let mut stack_buf = [0i32; 4096];
    let mut heap_buf: Vec<i32> = Vec::new();
    let vals: &mut [i32] = if n <= 4096 {
        &mut stack_buf[..n]
    } else {
        heap_buf.resize(n, 0);
        &mut heap_buf
    };
    let _ = decode_codeblock_into(cw, ch, zc_sb, cb_style, num_bps, cb, vals);
    let ox = (bx0 - sb.x0) as usize;
    let oy = (by0 - sb.y0) as usize;
    for y in 0..ch {
        let dst_row = (oy + y) * sw + ox;
        let src_row = y * cw;
        unsafe {
            std::ptr::copy_nonoverlapping(
                vals.as_ptr().add(src_row),
                (out_ptr as *mut i32).add(dst_row),
                cw,
            );
        }
    }
}

fn decode_cb_to_f32(sb: &SubbandGeom, idx: usize, cb_style: u8, bpc: u8, out_ptr: usize, sw: usize) {
    let cy = idx / sb.ncbx;
    let cx = idx - cy * sb.ncbx;
    let by0 = ((sb.cb_y0 + cy as u32) * sb.cb_h).max(sb.y0);
    let by1 = ((sb.cb_y0 + cy as u32 + 1) * sb.cb_h).min(sb.y1);
    let ch = by1.saturating_sub(by0) as usize;
    let bx0 = ((sb.cb_x0 + cx as u32) * sb.cb_w).max(sb.x0);
    let bx1 = ((sb.cb_x0 + cx as u32 + 1) * sb.cb_w).min(sb.x1);
    let cw = bx1.saturating_sub(bx0) as usize;
    if cw == 0 || ch == 0 {
        return;
    }
    let cb = &sb.cbs[idx];
    if cb.total_passes == 0 {
        return;
    }
    let zc_sb = match sb.subband_type {
        0 => 0,
        1 => 2,
        2 => 1,
        _ => 3,
    };
    let gain_log2: i32 = match sb.subband_type {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    };
    let num_bps = (sb.guard_bits as u32 + sb.step_exp as u32).saturating_sub(1).min(31);
    let delta = (2.0f64.powi(bpc as i32 + gain_log2 - sb.step_exp as i32)
        * (1.0 + sb.step_mant as f64 / 2048.0)) as f32;
    let n = cw * ch;
    let mut stack_buf = [0i32; 4096];
    let mut heap_buf: Vec<i32> = Vec::new();
    let vals: &mut [i32] = if n <= 4096 {
        &mut stack_buf[..n]
    } else {
        heap_buf.resize(n, 0);
        &mut heap_buf
    };
    let lowest_bp = decode_codeblock_into(cw, ch, zc_sb, cb_style, num_bps, cb, vals);
    let mid = if lowest_bp > 0 { 0.5 * (1u64 << lowest_bp) as f32 } else { 0.0 };
    let ox = (bx0 - sb.x0) as usize;
    let oy = (by0 - sb.y0) as usize;
    for y in 0..ch {
        let dst_row = (oy + y) * sw + ox;
        let src_row = y * cw;
        unsafe {
            let dst = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(dst_row), cw);
            for x in 0..cw {
                let v = vals[src_row + x];
                if v > 0 {
                    dst[x] = (v as f32 + mid) * delta;
                } else if v < 0 {
                    dst[x] = (v as f32 - mid) * delta;
                }
            }
        }
    }
}

fn decode_subband_i32(sb: &SubbandGeom, cb_style: u8) -> Vec<i32> {
    let sw = sb.x1.saturating_sub(sb.x0) as usize;
    let sh = sb.y1.saturating_sub(sb.y0) as usize;
    let mut out = vec![0i32; sw * sh];
    if sw == 0 || sh == 0 {
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let ncb = sb.ncbx * sb.ncby;
    if ncb >= 4 && crate::pool::available_threads() >= 2 {
        crate::pool::parallel_for(ncb, |idx| {
            decode_cb_to_i32(sb, idx, cb_style, out_ptr, sw);
        });
    } else {
        for idx in 0..ncb {
            decode_cb_to_i32(sb, idx, cb_style, out_ptr, sw);
        }
    }
    out
}

fn decode_subband_f32(sb: &SubbandGeom, cb_style: u8, bpc: u8) -> Vec<f32> {
    let sw = sb.x1.saturating_sub(sb.x0) as usize;
    let sh = sb.y1.saturating_sub(sb.y0) as usize;
    let mut out = vec![0.0f32; sw * sh];
    if sw == 0 || sh == 0 {
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let ncb = sb.ncbx * sb.ncby;
    if ncb >= 4 && crate::pool::available_threads() >= 2 {
        crate::pool::parallel_for(ncb, |idx| {
            decode_cb_to_f32(sb, idx, cb_style, bpc, out_ptr, sw);
        });
    } else {
        for idx in 0..ncb {
            decode_cb_to_f32(sb, idx, cb_style, bpc, out_ptr, sw);
        }
    }
    out
}

/// Decode HL + LH + HH subbands of one resolution level in ONE dynamic work-stealing `parallel_for`!
fn decode_3_subbands_i32(
    s0: &SubbandGeom,
    s1: &SubbandGeom,
    s2: &SubbandGeom,
    cb_style: u8,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let sw0 = s0.x1.saturating_sub(s0.x0) as usize;
    let sh0 = s0.y1.saturating_sub(s0.y0) as usize;
    let sw1 = s1.x1.saturating_sub(s1.x0) as usize;
    let sh1 = s1.y1.saturating_sub(s1.y0) as usize;
    let sw2 = s2.x1.saturating_sub(s2.x0) as usize;
    let sh2 = s2.y1.saturating_sub(s2.y0) as usize;
    let mut o0 = vec![0i32; sw0 * sh0];
    let mut o1 = vec![0i32; sw1 * sh1];
    let mut o2 = vec![0i32; sw2 * sh2];
    let mut jobs: Vec<(u8, usize)> = Vec::with_capacity(
        s0.ncbx * s0.ncby + s1.ncbx * s1.ncby + s2.ncbx * s2.ncby,
    );
    if sw0 > 0 && sh0 > 0 {
        for i in 0..(s0.ncbx * s0.ncby) {
            if s0.cbs[i].total_passes > 0 { jobs.push((0, i)); }
        }
    }
    if sw1 > 0 && sh1 > 0 {
        for i in 0..(s1.ncbx * s1.ncby) {
            if s1.cbs[i].total_passes > 0 { jobs.push((1, i)); }
        }
    }
    if sw2 > 0 && sh2 > 0 {
        for i in 0..(s2.ncbx * s2.ncby) {
            if s2.cbs[i].total_passes > 0 { jobs.push((2, i)); }
        }
    }
    let ptrs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, o2.as_mut_ptr() as usize];
    let sws = [sw0, sw1, sw2];
    let sbs = [s0, s1, s2];
    if jobs.len() >= 4 && crate::pool::available_threads() >= 2 {
        let jobs_ref = &jobs;
        crate::pool::parallel_for(jobs_ref.len(), |ji| {
            let (which, idx) = jobs_ref[ji];
            let w = which as usize;
            decode_cb_to_i32(sbs[w], idx, cb_style, ptrs[w], sws[w]);
        });
    } else {
        for &(which, idx) in &jobs {
            let w = which as usize;
            decode_cb_to_i32(sbs[w], idx, cb_style, ptrs[w], sws[w]);
        }
    }
    (o0, o1, o2)
}

/// Decode HL + LH + HH subbands (`f32`) of one resolution level in ONE dynamic work-stealing `parallel_for`!
fn decode_3_subbands_f32(
    s0: &SubbandGeom,
    s1: &SubbandGeom,
    s2: &SubbandGeom,
    cb_style: u8,
    bpc: u8,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let sw0 = s0.x1.saturating_sub(s0.x0) as usize;
    let sh0 = s0.y1.saturating_sub(s0.y0) as usize;
    let sw1 = s1.x1.saturating_sub(s1.x0) as usize;
    let sh1 = s1.y1.saturating_sub(s1.y0) as usize;
    let sw2 = s2.x1.saturating_sub(s2.x0) as usize;
    let sh2 = s2.y1.saturating_sub(s2.y0) as usize;
    let mut o0 = vec![0.0f32; sw0 * sh0];
    let mut o1 = vec![0.0f32; sw1 * sh1];
    let mut o2 = vec![0.0f32; sw2 * sh2];
    let mut jobs: Vec<(u8, usize)> = Vec::with_capacity(
        s0.ncbx * s0.ncby + s1.ncbx * s1.ncby + s2.ncbx * s2.ncby,
    );
    if sw0 > 0 && sh0 > 0 {
        for i in 0..(s0.ncbx * s0.ncby) {
            if s0.cbs[i].total_passes > 0 { jobs.push((0, i)); }
        }
    }
    if sw1 > 0 && sh1 > 0 {
        for i in 0..(s1.ncbx * s1.ncby) {
            if s1.cbs[i].total_passes > 0 { jobs.push((1, i)); }
        }
    }
    if sw2 > 0 && sh2 > 0 {
        for i in 0..(s2.ncbx * s2.ncby) {
            if s2.cbs[i].total_passes > 0 { jobs.push((2, i)); }
        }
    }
    let ptrs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, o2.as_mut_ptr() as usize];
    let sws = [sw0, sw1, sw2];
    let sbs = [s0, s1, s2];
    if jobs.len() >= 4 && crate::pool::available_threads() >= 2 {
        let jobs_ref = &jobs;
        crate::pool::parallel_for(jobs_ref.len(), |ji| {
            let (which, idx) = jobs_ref[ji];
            let w = which as usize;
            decode_cb_to_f32(sbs[w], idx, cb_style, bpc, ptrs[w], sws[w]);
        });
    } else {
        for &(which, idx) in &jobs {
            let w = which as usize;
            decode_cb_to_f32(sbs[w], idx, cb_style, bpc, ptrs[w], sws[w]);
        }
    }
    (o0, o1, o2)
}

/// Decoded coefficients of one tile-component, in the order `reconstruct_component` asks for them:
/// the lowest band first, then HL, LH and HH of each resolution level above it. Integer for the
/// reversible wavelet, real for the irreversible one.
#[derive(Default)]
struct ComponentCoefs {
    int: Vec<std::sync::Mutex<Vec<i32>>>,
    real: Vec<std::sync::Mutex<Vec<f32>>>,
}

/// Every code-block of every component and resolution level of a tile, decoded in one parallel
/// loop. Code-blocks are independent of each other and of the wavelet, which can only go level by
/// level: decoded as each level asked for them, most cores were idle most of the time.
fn decode_all_codeblocks(
    comps_res: &[Vec<ResolutionGeom>],
    cods: &[CodingParams],
    bpcs: &[u8],
    discard: usize,
) -> Vec<ComponentCoefs> {
    struct Job<'a> {
        sb: &'a SubbandGeom,
        idx: usize,
        out_ptr: usize,
        sw: usize,
        cb_style: u8,
        bpc: u8,
        int: bool,
    }
    let mut out: Vec<ComponentCoefs> = Vec::with_capacity(comps_res.len());
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for (c, res_list) in comps_res.iter().enumerate() {
        let mut coefs = ComponentCoefs::default();
        if res_list.is_empty() {
            out.push(coefs);
            continue;
        }
        let cod = &cods[c];
        let int = cod.transform == 1;
        let tr = cod.num_decomp.saturating_sub(discard).min(res_list.len() - 1);
        for r in 0..=tr {
            let rg = &res_list[r];
            let level_empty = r > 0 && (rg.x1 <= rg.x0 || rg.y1 <= rg.y0);
            let bands = if r == 0 { 1 } else { 3 };
            for sb in rg.subbands.iter().take(bands) {
                let sw = sb.x1.saturating_sub(sb.x0) as usize;
                let sh = sb.y1.saturating_sub(sb.y0) as usize;
                let n = if level_empty { 0 } else { sw * sh };
                let out_ptr = if int {
                    let mut v = vec![0i32; n];
                    let ptr = v.as_mut_ptr() as usize;
                    coefs.int.push(std::sync::Mutex::new(v));
                    ptr
                } else {
                    let mut v = vec![0.0f32; n];
                    let ptr = v.as_mut_ptr() as usize;
                    coefs.real.push(std::sync::Mutex::new(v));
                    ptr
                };
                if n == 0 {
                    continue;
                }
                for idx in 0..(sb.ncbx * sb.ncby) {
                    if r == 0 || sb.cbs[idx].total_passes > 0 {
                        jobs.push(Job {
                            sb,
                            idx,
                            out_ptr,
                            sw,
                            cb_style: cod.cb_style,
                            bpc: bpcs[c],
                            int,
                        });
                    }
                }
            }
        }
        out.push(coefs);
    }
    let jobs_ref = &jobs;
    crate::pool::parallel_for(jobs.len(), |ji| {
        let j = &jobs_ref[ji];
        if j.int {
            decode_cb_to_i32(j.sb, j.idx, j.cb_style, j.out_ptr, j.sw);
        } else {
            decode_cb_to_f32(j.sb, j.idx, j.cb_style, j.bpc, j.out_ptr, j.sw);
        }
    });
    out
}

/// Reconstruct one tile-component up to resolution `target_res` (`<= num_decomp`) via 2D inverse DWT.
fn reconstruct_component(
    res_list: &[ResolutionGeom],
    cod: &CodingParams,
    bpc: u8,
    target_res: usize,
    pre: Option<&ComponentCoefs>,
) -> (usize, usize, Vec<f32>) {
    if res_list.is_empty() {
        return (0, 0, Vec::new());
    }
    let take_int = |k: usize| pre.and_then(|p| p.int.get(k)).map(|m| std::mem::take(&mut *m.lock().unwrap()));
    let take_real = |k: usize| pre.and_then(|p| p.real.get(k)).map(|m| std::mem::take(&mut *m.lock().unwrap()));
    let tr = target_res.min(res_list.len() - 1);
    let r0 = &res_list[0];
    let mut ll_w = r0.x1.saturating_sub(r0.x0) as usize;
    let mut ll_h = r0.y1.saturating_sub(r0.y0) as usize;

    if cod.transform == 1 {
        // 5-3 Reversible integer DWT
        let mut ll = take_int(0).unwrap_or_else(|| decode_subband_i32(&r0.subbands[0], cod.cb_style));
        for r in 1..=tr {
            let rg = &res_list[r];
            let nw = rg.x1.saturating_sub(rg.x0) as usize;
            let nh = rg.y1.saturating_sub(rg.y0) as usize;
            if nw == 0 || nh == 0 {
                ll = Vec::new();
                ll_w = nw;
                ll_h = nh;
                continue;
            }
            let k = 1 + 3 * (r - 1);
            let (hl, lh, hh) = match (take_int(k), take_int(k + 1), take_int(k + 2)) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => decode_3_subbands_i32(&rg.subbands[0], &rg.subbands[1], &rg.subbands[2], cod.cb_style),
            };
            let hl_w = rg.subbands[0].x1.saturating_sub(rg.subbands[0].x0) as usize;
            let lh_h = rg.subbands[1].y1.saturating_sub(rg.subbands[1].y0) as usize;
            let cas_x = (rg.x0 & 1) as usize;
            let cas_y = (rg.y0 & 1) as usize;

            // Combined single-barrier Horizontal 1D IDWT (top + bot)
            let mut top = Vec::with_capacity(ll_h * nw);
            unsafe { top.set_len(ll_h * nw); }
            let mut bot = Vec::with_capacity(lh_h * nw);
            unsafe { bot.set_len(lh_h * nw); }
            let tot_rows = ll_h + lh_h;
            if nw * nh >= 65_536 && tot_rows >= 32 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(tot_rows);
                let rpb = (tot_rows + n_threads - 1) / n_threads;
                let nb = (tot_rows + rpb - 1) / rpb;
                let ll_ref = &ll;
                let hl_ref = &hl;
                let lh_ref = &lh;
                let hh_ref = &hh;
                let top_ptr = top.as_mut_ptr() as usize;
                let bot_ptr = bot.as_mut_ptr() as usize;
                crate::pool::parallel_for(nb, |tid| {
                    let y0 = tid * rpb;
                    let y1 = (y0 + rpb).min(tot_rows);
                    for ry in y0..y1 {
                        if ry < ll_h {
                            let l_row = &ll_ref[ry * ll_w..(ry + 1) * ll_w];
                            let h_row = &hl_ref[ry * hl_w..(ry + 1) * hl_w];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((top_ptr as *mut i32).add(ry * nw), nw)
                            };
                            idwt_1d_53(l_row, h_row, dst, cas_x);
                        } else {
                            let y = ry - ll_h;
                            let l_row = &lh_ref[y * ll_w..(y + 1) * ll_w];
                            let h_row = &hh_ref[y * hl_w..(y + 1) * hl_w];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((bot_ptr as *mut i32).add(y * nw), nw)
                            };
                            idwt_1d_53(l_row, h_row, dst, cas_x);
                        }
                    }
                });
            } else {
                for y in 0..ll_h {
                    idwt_1d_53(
                        &ll[y * ll_w..(y + 1) * ll_w],
                        &hl[y * hl_w..(y + 1) * hl_w],
                        &mut top[y * nw..(y + 1) * nw],
                        cas_x,
                    );
                }
                for y in 0..lh_h {
                    idwt_1d_53(
                        &lh[y * ll_w..(y + 1) * ll_w],
                        &hh[y * hl_w..(y + 1) * hl_w],
                        &mut bot[y * nw..(y + 1) * nw],
                        cas_x,
                    );
                }
            }
            // Cache-resident row-wise vertical 5-3 IDWT
            let mut next = Vec::with_capacity(nh * nw);
            unsafe { next.set_len(nh * nw); }
            let next_ptr = next.as_mut_ptr() as usize;
            if nw * nh >= 65_536 && nw >= 64 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(nw / 32).max(1);
                let cols_per = (nw + n_threads - 1) / n_threads;
                let n_bands = (nw + cols_per - 1) / cols_per;
                let top_ref = &top;
                let bot_ref = &bot;
                crate::pool::parallel_for(n_bands, |tid| {
                    let x0 = tid * cols_per;
                    let x1 = (x0 + cols_per).min(nw);
                    idwt_2d_vert_53_strip(top_ref, bot_ref, next_ptr, nw, ll_h, lh_h, nh, cas_y, x0, x1);
                });
            } else {
                idwt_2d_vert_53_strip(&top, &bot, next_ptr, nw, ll_h, lh_h, nh, cas_y, 0, nw);
            }
            ll = next;
            ll_w = nw;
            ll_h = nh;
        }
        let out_f: Vec<f32> = ll.into_iter().map(|v| v as f32).collect();
        (ll_w, ll_h, out_f)
    } else {
        // 9-7 Irreversible floating-point DWT (`f32` SIMD + L1-tiled row-wise vertical lifting!)
        let mut ll = take_real(0).unwrap_or_else(|| decode_subband_f32(&r0.subbands[0], cod.cb_style, bpc));
        for r in 1..=tr {
            let rg = &res_list[r];
            let nw = rg.x1.saturating_sub(rg.x0) as usize;
            let nh = rg.y1.saturating_sub(rg.y0) as usize;
            if nw == 0 || nh == 0 {
                ll = Vec::new();
                ll_w = nw;
                ll_h = nh;
                continue;
            }
            let k = 1 + 3 * (r - 1);
            let (hl, lh, hh) = match (take_real(k), take_real(k + 1), take_real(k + 2)) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => decode_3_subbands_f32(&rg.subbands[0], &rg.subbands[1], &rg.subbands[2], cod.cb_style, bpc),
            };
            let hl_w = rg.subbands[0].x1.saturating_sub(rg.subbands[0].x0) as usize;
            let lh_h = rg.subbands[1].y1.saturating_sub(rg.subbands[1].y0) as usize;
            let cas_x = (rg.x0 & 1) as usize;
            let cas_y = (rg.y0 & 1) as usize;

            let mut top = Vec::with_capacity(ll_h * nw);
            unsafe { top.set_len(ll_h * nw); }
            let mut bot = Vec::with_capacity(lh_h * nw);
            unsafe { bot.set_len(lh_h * nw); }
            let tot_rows = ll_h + lh_h;
            if nw * nh >= 65_536 && tot_rows >= 32 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(tot_rows);
                let rpb = (tot_rows + n_threads - 1) / n_threads;
                let nb = (tot_rows + rpb - 1) / rpb;
                let ll_ref = &ll;
                let hl_ref = &hl;
                let lh_ref = &lh;
                let hh_ref = &hh;
                let top_ptr = top.as_mut_ptr() as usize;
                let bot_ptr = bot.as_mut_ptr() as usize;
                crate::pool::parallel_for(nb, |tid| {
                    let y0 = tid * rpb;
                    let y1 = (y0 + rpb).min(tot_rows);
                    for ry in y0..y1 {
                        if ry < ll_h {
                            let l_row = &ll_ref[ry * ll_w..(ry + 1) * ll_w];
                            let h_row = &hl_ref[ry * hl_w..(ry + 1) * hl_w];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((top_ptr as *mut f32).add(ry * nw), nw)
                            };
                            idwt_1d_97_f32(l_row, h_row, dst, cas_x);
                        } else {
                            let y = ry - ll_h;
                            let l_row = &lh_ref[y * ll_w..(y + 1) * ll_w];
                            let h_row = &hh_ref[y * hl_w..(y + 1) * hl_w];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((bot_ptr as *mut f32).add(y * nw), nw)
                            };
                            idwt_1d_97_f32(l_row, h_row, dst, cas_x);
                        }
                    }
                });
            } else {
                for y in 0..ll_h {
                    idwt_1d_97_f32(
                        &ll[y * ll_w..(y + 1) * ll_w],
                        &hl[y * hl_w..(y + 1) * hl_w],
                        &mut top[y * nw..(y + 1) * nw],
                        cas_x,
                    );
                }
                for y in 0..lh_h {
                    idwt_1d_97_f32(
                        &lh[y * ll_w..(y + 1) * ll_w],
                        &hh[y * hl_w..(y + 1) * hl_w],
                        &mut bot[y * nw..(y + 1) * nw],
                        cas_x,
                    );
                }
            }
            let mut next = Vec::with_capacity(nh * nw);
            unsafe { next.set_len(nh * nw); }
            let next_ptr = next.as_mut_ptr() as usize;
            if nw * nh >= 65_536 && nw >= 64 && crate::pool::available_threads() >= 2 {
                let n_threads = crate::pool::available_threads().min(nw / 32).max(1);
                let cols_per = (nw + n_threads - 1) / n_threads;
                let n_bands = (nw + cols_per - 1) / cols_per;
                let top_ref = &top;
                let bot_ref = &bot;
                crate::pool::parallel_for(n_bands, |tid| {
                    let x0 = tid * cols_per;
                    let x1 = (x0 + cols_per).min(nw);
                    idwt_2d_vert_97_strip(top_ref, bot_ref, next_ptr, nw, ll_h, lh_h, nh, cas_y, x0, x1);
                });
            } else {
                idwt_2d_vert_97_strip(&top, &bot, next_ptr, nw, ll_h, lh_h, nh, cas_y, 0, nw);
            }
            ll = next;
            ll_w = nw;
            ll_h = nh;
        }
        (ll_w, ll_h, ll)
    }
}

// ============================================================================
// 7. Marker Parsers & Top-Level Entry Points
// ============================================================================

fn parse_cod_body(body: &[u8]) -> Result<CodingParams> {
    if body.len() < 10 {
        return Err(PdfError::Syntax("jpx: truncated COD".into()));
    }
    let scod = body[0];
    let prog_order = body[1];
    let num_layers = u16::from_be_bytes([body[2], body[3]]).max(1) as usize;
    let mct = body[4];
    let num_decomp = (body[5] as usize).min(MAX_DECOMP_LEVELS);
    let cb_w_exp = (body[6] & 0x0F) + 2;
    let cb_h_exp = (body[7] & 0x0F) + 2;
    let cb_style = body[8];
    let transform = body[9];
    let mut precinct_exps = Vec::with_capacity(num_decomp + 1);
    if (scod & 0x01) != 0 {
        for r in 0..=num_decomp {
            if 10 + r < body.len() {
                let b = body[10 + r];
                precinct_exps.push((b & 0x0F, (b >> 4) & 0x0F));
            } else {
                precinct_exps.push((15, 15));
            }
        }
    }
    Ok(CodingParams {
        scod,
        prog_order,
        num_layers,
        mct,
        num_decomp,
        cb_w_exp,
        cb_h_exp,
        cb_style,
        transform,
        precinct_exps,
    })
}

fn parse_qcd_body(body: &[u8]) -> Result<QuantParams> {
    if body.is_empty() {
        return Err(PdfError::Syntax("jpx: truncated QCD".into()));
    }
    let sqcd = body[0];
    let style = sqcd & 0x1F;
    let guard_bits = sqcd >> 5;
    let mut steps = Vec::new();
    if style == 0 {
        for &b in &body[1..] {
            steps.push((b >> 3, 0));
        }
    } else {
        let mut p = 1;
        while p + 1 < body.len() {
            let v = u16::from_be_bytes([body[p], body[p + 1]]);
            steps.push(((v >> 11) as u8, v & 0x7FF));
            p += 2;
        }
    }
    Ok(QuantParams {
        style,
        guard_bits,
        steps,
    })
}

/// Decode a `/JPXDecode` stream with optional `max_side_hint` for native DWT multi-resolution downscaling,
/// optional `pdf_ncomp` / `pdf_bpc` overrides from the PDF Image XObject dictionary.
pub fn decode_jpx_image(
    input: &[u8],
    max_side_hint: Option<usize>,
    pdf_ncomp: Option<usize>,
    pdf_bpc: Option<usize>,
    max_out: usize,
) -> Result<JpxImage> {
    #[cfg(feature = "trace")]
    let _trace_all = crate::trace::Phase::new("jpx: whole decode");
    let (cs, meta) = unwrap_jp2(input);
    if cs.len() < 4 || cs[0] != 0xFF || cs[1] != 0x4F {
        return Err(PdfError::Syntax("jpx: missing SOC marker".into()));
    }

    let mut pos = 2usize;
    let mut siz: Option<SizInfo> = None;
    let mut main_cod = CodingParams::default();
    let mut main_coc: Vec<Option<CodingParams>> = Vec::new();
    let mut main_qcd = QuantParams::default();
    let mut main_qcc: Vec<Option<QuantParams>> = Vec::new();

    struct TileAccum {
        cod: Option<CodingParams>,
        coc: Vec<Option<CodingParams>>,
        qcd: Option<QuantParams>,
        qcc: Vec<Option<QuantParams>>,
        data: Vec<u8>,
    }
    let mut tiles: Vec<TileAccum> = Vec::new();

    // Parse main header and all tile-parts
    while pos + 2 <= cs.len() {
        if cs[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = cs[pos + 1];
        pos += 2;
        if marker == 0xD9 {
            // EOC
            break;
        }
        if marker == 0x4F || marker == 0x92 || marker == 0x93 || (0x30..=0x3F).contains(&marker) {
            continue;
        }
        if pos + 2 > cs.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([cs[pos], cs[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > cs.len() {
            break;
        }
        let body = &cs[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0x51 => {
                // SIZ
                if body.len() < 36 {
                    return Err(PdfError::Syntax("jpx: truncated SIZ".into()));
                }
                let xsiz = u32::from_be_bytes([body[2], body[3], body[4], body[5]]);
                let ysiz = u32::from_be_bytes([body[6], body[7], body[8], body[9]]);
                let xosiz = u32::from_be_bytes([body[10], body[11], body[12], body[13]]);
                let yosiz = u32::from_be_bytes([body[14], body[15], body[16], body[17]]);
                let xtsiz = u32::from_be_bytes([body[18], body[19], body[20], body[21]]);
                let ytsiz = u32::from_be_bytes([body[22], body[23], body[24], body[25]]);
                let xtosiz = u32::from_be_bytes([body[26], body[27], body[28], body[29]]);
                let ytosiz = u32::from_be_bytes([body[30], body[31], body[32], body[33]]);
                let csiz = u16::from_be_bytes([body[34], body[35]]) as usize;
                if csiz == 0 || csiz > MAX_COMPS || 36 + csiz * 3 > body.len() {
                    return Err(PdfError::Limit("jpx: invalid SIZ component count".into()));
                }
                let mut comps = Vec::with_capacity(csiz);
                for c in 0..csiz {
                    let ssiz = body[36 + 3 * c];
                    let xrsiz = body[36 + 3 * c + 1].max(1) as u32;
                    let yrsiz = body[36 + 3 * c + 2].max(1) as u32;
                    comps.push(CompInfo {
                        bpc: (ssiz & 0x7F) + 1,
                        signed: (ssiz & 0x80) != 0,
                        xrsiz,
                        yrsiz,
                    });
                }
                let s = SizInfo {
                    xsiz,
                    ysiz,
                    xosiz,
                    yosiz,
                    xtsiz,
                    ytsiz,
                    xtosiz,
                    ytosiz,
                    comps,
                };
                let ntiles = s.num_tiles_x().saturating_mul(s.num_tiles_y());
                if ntiles == 0 || ntiles > 65_536 {
                    return Err(PdfError::Limit("jpx: invalid tile grid".into()));
                }
                main_coc = vec![None; csiz];
                main_qcc = vec![None; csiz];
                tiles = (0..ntiles)
                    .map(|_| TileAccum {
                        cod: None,
                        coc: vec![None; csiz],
                        qcd: None,
                        qcc: vec![None; csiz],
                        data: Vec::new(),
                    })
                    .collect();
                siz = Some(s);
            }
            0x52 => {
                // COD
                main_cod = parse_cod_body(body)?;
            }
            0x53 => {
                // COC
                let ncomp = main_coc.len();
                let (ci, off) = if ncomp < 257 && body.len() >= 2 {
                    (body[0] as usize, 1)
                } else if body.len() >= 3 {
                    (u16::from_be_bytes([body[0], body[1]]) as usize, 2)
                } else {
                    continue;
                };
                if ci < ncomp && off + 6 <= body.len() {
                    let mut cp = main_cod.clone();
                    cp.scod = body[off];
                    cp.num_decomp = (body[off + 1] as usize).min(MAX_DECOMP_LEVELS);
                    cp.cb_w_exp = (body[off + 2] & 0x0F) + 2;
                    cp.cb_h_exp = (body[off + 3] & 0x0F) + 2;
                    cp.cb_style = body[off + 4];
                    cp.transform = body[off + 5];
                    if (cp.scod & 1) != 0 {
                        cp.precinct_exps.clear();
                        for r in 0..=cp.num_decomp {
                            let b = body.get(off + 6 + r).copied().unwrap_or(0xFF);
                            cp.precinct_exps.push((b & 0x0F, (b >> 4) & 0x0F));
                        }
                    }
                    main_coc[ci] = Some(cp);
                }
            }
            0x5C => {
                // QCD
                main_qcd = parse_qcd_body(body)?;
            }
            0x5D => {
                // QCC
                let ncomp = main_qcc.len();
                let (ci, off) = if ncomp < 257 && !body.is_empty() {
                    (body[0] as usize, 1)
                } else if body.len() >= 2 {
                    (u16::from_be_bytes([body[0], body[1]]) as usize, 2)
                } else {
                    continue;
                };
                if ci < ncomp && off < body.len() {
                    main_qcc[ci] = Some(parse_qcd_body(&body[off..])?);
                }
            }
            0x90 => {
                // SOT: tile-part header + SOD + tile-part bitstream!
                if body.len() < 8 {
                    break;
                }
                let sot_start = pos - seg_len - 2;
                let isot = u16::from_be_bytes([body[0], body[1]]) as usize;
                let psot = u32::from_be_bytes([body[2], body[3], body[4], body[5]]) as usize;
                let tp_end = if psot == 0 {
                    cs.len()
                } else {
                    sot_start.saturating_add(psot).min(cs.len())
                };
                // Parse tile-part markers until SOD (`FF 93`)
                while pos + 2 <= tp_end {
                    if cs[pos] != 0xFF {
                        pos += 1;
                        continue;
                    }
                    let tm = cs[pos + 1];
                    pos += 2;
                    if tm == 0x93 {
                        // SOD: rest of tile-part up to `tp_end` (or EOC) is tile bitstream
                        let mut end = tp_end;
                        if psot == 0 && end >= 2 && cs[end - 2] == 0xFF && cs[end - 1] == 0xD9 {
                            end -= 2;
                        }
                        if isot < tiles.len() && pos <= end {
                            tiles[isot].data.extend_from_slice(&cs[pos..end]);
                        }
                        pos = tp_end;
                        break;
                    }
                    if pos + 2 > tp_end {
                        pos = tp_end;
                        break;
                    }
                    let tlen = u16::from_be_bytes([cs[pos], cs[pos + 1]]) as usize;
                    if tlen < 2 || pos + tlen > tp_end {
                        pos = tp_end;
                        break;
                    }
                    let tbody = &cs[pos + 2..pos + tlen];
                    pos += tlen;
                    if isot < tiles.len() {
                        match tm {
                            0x52 => tiles[isot].cod = Some(parse_cod_body(tbody)?),
                            0x5C => tiles[isot].qcd = Some(parse_qcd_body(tbody)?),
                            0x53 => {
                                let nc = tiles[isot].coc.len();
                                let (ci, off) = if nc < 257 && tbody.len() >= 2 {
                                    (tbody[0] as usize, 1)
                                } else if tbody.len() >= 3 {
                                    (u16::from_be_bytes([tbody[0], tbody[1]]) as usize, 2)
                                } else {
                                    continue;
                                };
                                if ci < nc && off + 6 <= tbody.len() {
                                    let mut cp = tiles[isot].cod.clone().unwrap_or_else(|| main_cod.clone());
                                    cp.scod = tbody[off];
                                    cp.num_decomp = (tbody[off + 1] as usize).min(MAX_DECOMP_LEVELS);
                                    cp.cb_w_exp = (tbody[off + 2] & 0x0F) + 2;
                                    cp.cb_h_exp = (tbody[off + 3] & 0x0F) + 2;
                                    cp.cb_style = tbody[off + 4];
                                    cp.transform = tbody[off + 5];
                                    if (cp.scod & 1) != 0 {
                                        cp.precinct_exps.clear();
                                        for r in 0..=cp.num_decomp {
                                            let b = tbody.get(off + 6 + r).copied().unwrap_or(0xFF);
                                            cp.precinct_exps.push((b & 0x0F, (b >> 4) & 0x0F));
                                        }
                                    }
                                    tiles[isot].coc[ci] = Some(cp);
                                }
                            }
                            0x5D => {
                                let nc = tiles[isot].qcc.len();
                                let (ci, off) = if nc < 257 && !tbody.is_empty() {
                                    (tbody[0] as usize, 1)
                                } else if tbody.len() >= 2 {
                                    (u16::from_be_bytes([tbody[0], tbody[1]]) as usize, 2)
                                } else {
                                    continue;
                                };
                                if ci < nc && off < tbody.len() {
                                    tiles[isot].qcc[ci] = Some(parse_qcd_body(&tbody[off..])?);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let siz = siz.ok_or_else(|| PdfError::Syntax("jpx: missing SIZ marker".into()))?;
    let full_w = siz.xsiz.saturating_sub(siz.xosiz) as usize;
    let full_h = siz.ysiz.saturating_sub(siz.yosiz) as usize;
    if full_w == 0 || full_h == 0 {
        return Err(PdfError::Syntax("jpx: empty image".into()));
    }

    // Native JPEG 2000 multi-resolution discard when image resolution exceeds on-screen need!
    let mut discard = 0usize;
    if let Some(hint) = max_side_hint {
        let max_nl = main_cod.num_decomp;
        let target = hint.max(128);
        while discard < max_nl && (full_w >> (discard + 1)).max(full_h >> (discard + 1)) >= target {
            discard += 1;
        }
    }
    let out_w = (ceil_div_pow2(siz.xsiz, discard) - ceil_div_pow2(siz.xosiz, discard)).max(1) as usize;
    let out_h = (ceil_div_pow2(siz.ysiz, discard) - ceil_div_pow2(siz.yosiz, discard)).max(1) as usize;
    if (out_w as u64) * (out_h as u64) > MAX_JPX_PIXELS {
        return Err(PdfError::Limit("jpx: decoded image exceeds pixel limit".into()));
    }

    let ncomp = siz.comps.len();
    let est_bpc = pdf_bpc.unwrap_or(siz.comps.first().map(|c| c.bpc as usize).unwrap_or(8)).clamp(1, 16);
    let est_out_ncomp = pdf_ncomp.map(|pn| pn.min(ncomp).max(1)).unwrap_or(ncomp);
    let est_row_bytes = (out_w.saturating_mul(est_out_ncomp).saturating_mul(est_bpc) + 7) / 8;
    let est_total_bytes = est_row_bytes
        .checked_mul(out_h)
        .ok_or_else(|| PdfError::Limit("jpx: output size overflow".into()))?;
    if est_total_bytes > max_out {
        return Err(PdfError::Limit("jpx: output exceeds limit".into()));
    }
    let work_bytes = (out_w as u64)
        .saturating_mul(out_h as u64)
        .saturating_mul(ncomp as u64)
        .saturating_mul(4);
    if work_bytes > MAX_JPX_WORK_BYTES as u64 {
        return Err(PdfError::Limit("jpx: working memory exceeds limit".into()));
    }

    let ntx = siz.num_tiles_x();
    let nty = siz.num_tiles_y();
    let single_tile = ntx == 1 && nty == 1;
    let mut planes: Vec<Vec<f32>> = if single_tile {
        Vec::new()
    } else {
        (0..ncomp).map(|_| vec![0.0f32; out_w * out_h]).collect()
    };
    let ox_base = ceil_div_pow2(siz.xosiz, discard);
    let oy_base = ceil_div_pow2(siz.yosiz, discard);
    let mut precinct_budget = MAX_JPX_PRECINCTS;
    let mut cb_budget = MAX_JPX_CODEBLOCKS;

    for ty in 0..nty {
        for tx in 0..ntx {
            let tid = ty * ntx + tx;
            let t = &tiles[tid];
            let tx0 = (siz.xtosiz + tx as u32 * siz.xtsiz).max(siz.xosiz);
            let ty0 = (siz.ytosiz + ty as u32 * siz.ytsiz).max(siz.yosiz);
            let tx1 = (siz.xtosiz + (tx as u32 + 1) * siz.xtsiz).min(siz.xsiz);
            let ty1 = (siz.ytosiz + (ty as u32 + 1) * siz.ytsiz).min(siz.ysiz);
            if tx1 <= tx0 || ty1 <= ty0 {
                continue;
            }

            let base_cod = t.cod.as_ref().unwrap_or(&main_cod);
            let base_qcd = t.qcd.as_ref().unwrap_or(&main_qcd);
            let mut cod_per_comp = Vec::with_capacity(ncomp);
            let mut comps_res = Vec::with_capacity(ncomp);
            for c in 0..ncomp {
                let cp = t.coc[c]
                    .as_ref()
                    .or(main_coc[c].as_ref())
                    .unwrap_or(base_cod)
                    .clone();
                let qp = t.qcc[c]
                    .as_ref()
                    .or(main_qcc[c].as_ref())
                    .unwrap_or(base_qcd);
                let tcx0 = ceil_div_u32(tx0, siz.comps[c].xrsiz);
                let tcy0 = ceil_div_u32(ty0, siz.comps[c].yrsiz);
                let tcx1 = ceil_div_u32(tx1, siz.comps[c].xrsiz);
                let tcy1 = ceil_div_u32(ty1, siz.comps[c].yrsiz);
                comps_res.push(build_tile_component_resolutions(
                    tcx0,
                    tcy0,
                    tcx1,
                    tcy1,
                    &cp,
                    qp,
                    &mut precinct_budget,
                    &mut cb_budget,
                )?);
                cod_per_comp.push(cp);
            }

            {
                #[cfg(feature = "trace")]
                let _trace_t2 = crate::trace::Phase::new("jpx: packets (tier 2)");
                parse_tile_packets(&t.data, &cod_per_comp, &mut comps_res, &siz, tx0, ty0, tx1, ty1);
            }
            #[cfg(feature = "trace")]
            let trace_t1 = crate::trace::Phase::new("jpx: code-blocks + wavelet");

            let parallel = crate::pool::available_threads() >= 2;
            let pre: Option<Vec<ComponentCoefs>> = if parallel {
                let bpcs: Vec<u8> = (0..ncomp).map(|c| siz.comps[c].bpc).collect();
                Some(decode_all_codeblocks(&comps_res, &cod_per_comp, &bpcs, discard))
            } else {
                None
            };
            let mut tile_planes: Vec<(usize, usize, Vec<f32>)> = if ncomp >= 2 && parallel {
                let mut slots: Vec<(usize, usize, Vec<f32>)> = (0..ncomp)
                    .map(|_| (0usize, 0usize, Vec::new()))
                    .collect();
                let slots_ptr = slots.as_mut_ptr() as usize;
                let comps_res_ref = &comps_res;
                let cod_ref = &cod_per_comp;
                let siz_ref = &siz;
                let pre_ref = pre.as_ref();
                crate::pool::parallel_for(ncomp, |c| {
                    let tr = cod_ref[c].num_decomp.saturating_sub(discard);
                    let p = reconstruct_component(
                        &comps_res_ref[c],
                        &cod_ref[c],
                        siz_ref.comps[c].bpc,
                        tr,
                        pre_ref.map(|p| &p[c]),
                    );
                    unsafe {
                        *(slots_ptr as *mut (usize, usize, Vec<f32>)).add(c) = p;
                    }
                });
                slots
            } else {
                let mut tp = Vec::with_capacity(ncomp);
                for c in 0..ncomp {
                    let tr = cod_per_comp[c].num_decomp.saturating_sub(discard);
                    let p = reconstruct_component(
                        &comps_res[c],
                        &cod_per_comp[c],
                        siz.comps[c].bpc,
                        tr,
                        pre.as_ref().map(|p| &p[c]),
                    );
                    tp.push(p);
                }
                tp
            };

            #[cfg(feature = "trace")]
            drop(trace_t1);
            #[cfg(feature = "trace")]
            let trace_mct = crate::trace::Phase::new("jpx: component transform");
            // Inverse Multi-Component Transform (RCT / ICT) on first 3 components if `mct == 1`
            if base_cod.mct == 1 && ncomp >= 3 {
                let (w0, h0, _) = &tile_planes[0];
                let (w1, h1, _) = &tile_planes[1];
                let (w2, h2, _) = &tile_planes[2];
                let len = (*w0) * (*h0);
                if *w0 == *w1 && *w0 == *w2 && *h0 == *h1 && *h0 == *h2 && len > 0 {
                    let (p0, rest) = tile_planes.split_at_mut(1);
                    let (p1, p2) = rest.split_at_mut(1);
                    let c0 = &mut p0[0].2;
                    let c1 = &mut p1[0].2;
                    let c2 = &mut p2[0].2;
                    // Sample by sample, so any split of the planes into stretches does the same work.
                    let reversible = base_cod.transform == 1;
                    let stretch = if len >= 131_072 {
                        (len / (crate::pool::available_threads() * 2).max(1)).max(32_768)
                    } else {
                        len
                    };
                    let ptrs = [c0.as_mut_ptr() as usize, c1.as_mut_ptr() as usize, c2.as_mut_ptr() as usize];
                    crate::pool::parallel_for((len + stretch - 1) / stretch, |t| {
                        let a = t * stretch;
                        let n = (len - a).min(stretch);
                        let (c0, c1, c2) = unsafe {
                            (
                                std::slice::from_raw_parts_mut((ptrs[0] as *mut f32).add(a), n),
                                std::slice::from_raw_parts_mut((ptrs[1] as *mut f32).add(a), n),
                                std::slice::from_raw_parts_mut((ptrs[2] as *mut f32).add(a), n),
                            )
                        };
                        if reversible {
                            // RCT (5-3 reversible)
                            for i in 0..n {
                                let y = c0[i] as i32;
                                let cb = c1[i] as i32;
                                let cr = c2[i] as i32;
                                let g = y - ((cb + cr) >> 2);
                                let r = cr + g;
                                let b = cb + g;
                                c0[i] = r as f32;
                                c1[i] = g as f32;
                                c2[i] = b as f32;
                            }
                        } else {
                            // ICT (9-7 irreversible)
                            for i in 0..n {
                                let y = c0[i];
                                let cb = c1[i];
                                let cr = c2[i];
                                c0[i] = y + 1.402f32 * cr;
                                c1[i] = y - 0.344136f32 * cb - 0.714136f32 * cr;
                                c2[i] = y + 1.772f32 * cb;
                            }
                        }
                    });
                }
            }

            #[cfg(feature = "trace")]
            drop(trace_mct);
            #[cfg(feature = "trace")]
            let _trace_place = crate::trace::Phase::new("jpx: level shift + place");
            // DC level shift & place each tile-component into output image planes (guarding 0-width planes!)
            let dst_tx0 = ceil_div_pow2(tx0, discard).saturating_sub(ox_base) as usize;
            let dst_ty0 = ceil_div_pow2(ty0, discard).saturating_sub(oy_base) as usize;
            let dst_tx1 = ceil_div_pow2(tx1, discard).saturating_sub(ox_base).min(out_w as u32) as usize;
            let dst_ty1 = ceil_div_pow2(ty1, discard).saturating_sub(oy_base).min(out_h as u32) as usize;

            if single_tile {
                // Zero-copy single-tile fast-path: reuse tile_planes buffers in-place when dimensions match!
                planes = Vec::with_capacity(ncomp);
                let mut take_planes = tile_planes;
                for c in 0..ncomp {
                    let (cw, ch, mut vals) = std::mem::take(&mut take_planes[c]);
                    let ci = siz.comps[c];
                    let max_val = ((1u64 << ci.bpc.min(16)) - 1) as f32;
                    // `A2-MEDIO-03`: both unsigned (after DC level shift) and signed JP2 samples
                    // occupy `[-2^(p-1), 2^(p-1)-1]` and map to `[0, 2^p - 1]` via `+ 2^(p-1)`!
                    let shift = (1u64 << (ci.bpc.min(16) - 1)) as f32;
                    if cw == out_w && ch == out_h && dst_tx0 == 0 && dst_ty0 == 0 && vals.len() == out_w * out_h {
                        if vals.len() >= 131_072 && crate::pool::available_threads() >= 2 {
                            let nt = crate::pool::available_threads();
                            let chunk = (vals.len() + nt - 1) / nt;
                            crate::pool::parallel_chunks_mut(&mut vals, chunk, |_, sl| {
                                for v in sl.iter_mut() {
                                    *v = (*v + shift).clamp(0.0, max_val);
                                }
                            });
                        } else {
                            for v in vals.iter_mut() {
                                *v = (*v + shift).clamp(0.0, max_val);
                            }
                        }
                        planes.push(vals);
                    } else {
                        let mut p = vec![0.0f32; out_w * out_h];
                        let tw = dst_tx1.saturating_sub(dst_tx0);
                        let th = dst_ty1.saturating_sub(dst_ty0);
                        if cw > 0 && ch > 0 && !vals.is_empty() && tw > 0 && th > 0 {
                            for dy in 0..th {
                                let sy = ((dy * ch) / th).min(ch - 1);
                                let dst_row = (dst_ty0 + dy) * out_w + dst_tx0;
                                let src_row = sy * cw;
                                for dx in 0..tw {
                                    let sx = ((dx * cw) / tw).min(cw - 1);
                                    p[dst_row + dx] = (vals[src_row + sx] + shift).clamp(0.0, max_val);
                                }
                            }
                        }
                        planes.push(p);
                    }
                }
            } else {
                for c in 0..ncomp {
                    let (cw, ch, ref vals) = tile_planes[c];
                    if cw == 0 || ch == 0 || vals.is_empty() {
                        continue;
                    }
                    let ci = siz.comps[c];
                    let max_val = ((1u64 << ci.bpc.min(16)) - 1) as f32;
                    // `A2-MEDIO-03`: both unsigned (after DC level shift) and signed JP2 samples
                    // occupy `[-2^(p-1), 2^(p-1)-1]` and map to `[0, 2^p - 1]` via `+ 2^(p-1)`!
                    let shift = (1u64 << (ci.bpc.min(16) - 1)) as f32;
                    let tw = dst_tx1.saturating_sub(dst_tx0);
                    let th = dst_ty1.saturating_sub(dst_ty0);
                    if tw == 0 || th == 0 {
                        continue;
                    }
                    if cw == tw && ch == th {
                        for dy in 0..th {
                            let dst_row = (dst_ty0 + dy) * out_w + dst_tx0;
                            let src_row = dy * cw;
                            for dx in 0..tw {
                                planes[c][dst_row + dx] = (vals[src_row + dx] + shift).clamp(0.0, max_val);
                            }
                        }
                    } else {
                        for dy in 0..th {
                            let sy = ((dy * ch) / th).min(ch - 1);
                            let dst_row = (dst_ty0 + dy) * out_w + dst_tx0;
                            let src_row = sy * cw;
                            for dx in 0..tw {
                                let sx = ((dx * cw) / tw).min(cw - 1);
                                let v = (vals[src_row + sx] + shift).clamp(0.0, max_val);
                                planes[c][dst_row + dx] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply JP2 palette (`pclr`/`cmap`) ONLY when PDF did NOT override ColorSpace (e.g. PDF /Indexed keeps raw index!)
    let mut final_planes = planes;
    let mut final_bpc = siz.comps[0].bpc as usize;
    if pdf_ncomp.is_none() {
        if let Some(ref pal) = meta.palette {
            if !meta.cmap.is_empty() && !pal.entries.is_empty() {
                let mut mapped = Vec::with_capacity(meta.cmap.len());
                let mut mbpc = 8usize;
                for &(cmp, mtyp, pcol) in &meta.cmap {
                    let ci = cmp as usize;
                    if ci >= final_planes.len() {
                        continue;
                    }
                    if mtyp == 0 {
                        mapped.push(final_planes[ci].clone());
                    } else if mtyp == 1 && (pcol as usize) < pal.col_bits.len() {
                        mbpc = pal.col_bits[pcol as usize] as usize;
                        let mut ch = vec![0.0f32; out_w * out_h];
                        for (dst, &idx_f) in ch.iter_mut().zip(final_planes[ci].iter()) {
                            let ei = ((idx_f + 0.5) as usize).min(pal.entries.len() - 1);
                            *dst = pal.entries[ei][pcol as usize] as f32;
                        }
                        mapped.push(ch);
                    }
                }
                if !mapped.is_empty() {
                    final_planes = mapped;
                    final_bpc = mbpc;
                }
            }
        }
    }

    // Reorder / filter color channels by JP2 `cdef` (`A2-MEDIO-04`: sort by `asoc` so BGR -> RGB!)
    if !meta.cdef.is_empty() {
        let mut color_entries: Vec<(u16, usize)> = meta
            .cdef
            .iter()
            .filter(|&&(_, typ, _)| typ == 0)
            .map(|&(cn, _, asoc)| (asoc, cn as usize))
            .filter(|&(_, cn)| cn < final_planes.len())
            .collect();
        if !color_entries.is_empty() {
            // Sort by association index `asoc` (1=R/C/Y, 2=G/M/Cb, 3=B/Y/Cr, 4=K; 0/65535 keep order)
            if color_entries.iter().all(|&(a, _)| a >= 1 && a != 65535) {
                color_entries.sort_by_key(|&(a, _)| a);
            }
            let reordered: Vec<usize> = color_entries.into_iter().map(|(_, cn)| cn).collect();
            let needs_change = reordered.len() != final_planes.len()
                || reordered.iter().enumerate().any(|(i, &cn)| i != cn);
            if needs_change && pdf_ncomp.map_or(true, |pn| pn == reordered.len()) {
                let filtered: Vec<Vec<f32>> =
                    reordered.into_iter().map(|i| final_planes[i].clone()).collect();
                final_planes = filtered;
            }
        }
    }
    if let Some(pn) = pdf_ncomp {
        if pn > 0 && pn < final_planes.len() {
            final_planes.truncate(pn);
        }
    }

    // sYCC -> sRGB conversion (enum_cs == 18) when PDF didn't override ColorSpace
    let is_sycc = meta.enum_cs == Some(18);
    if is_sycc && pdf_ncomp.is_none() && final_planes.len() >= 3 {
        let max_v = ((1u64 << final_bpc.min(16)) - 1) as f32;
        let half = (1u64 << (final_bpc.min(16) - 1)) as f32;
        for i in 0..(out_w * out_h) {
            let y = final_planes[0][i];
            let cb = final_planes[1][i] - half;
            let cr = final_planes[2][i] - half;
            final_planes[0][i] = (y + 1.402f32 * cr).clamp(0.0, max_v);
            final_planes[1][i] = (y - 0.344136f32 * cb - 0.714136f32 * cr).clamp(0.0, max_v);
            final_planes[2][i] = (y + 1.772f32 * cb).clamp(0.0, max_v);
        }
    }

    #[cfg(feature = "trace")]
    let _trace_pack = crate::trace::Phase::new("jpx: pack bytes");
    // Pack into interleaved byte buffer at valid PDF `target_bpc` (`{1, 2, 4, 8, 16}`, `A2-ALTO-03`):
    // non-standard JPX depths like 5/6/10/12-bit normalize cleanly to 8 or 16 bit so `blit_image` renders them!
    let out_ncomp = final_planes.len();
    let raw_target_bpc = pdf_bpc.unwrap_or(final_bpc).clamp(1, 16);
    let target_bpc = match raw_target_bpc {
        1 => 1,
        2 => 2,
        3 | 4 => 4,
        5..=8 => 8,
        _ => 16,
    };
    let src_max = ((1u64 << final_bpc.min(16)) - 1).max(1) as f32;
    let dst_max = ((1u64 << target_bpc) - 1) as f32;
    let scale = if target_bpc == final_bpc { 1.0f32 } else { dst_max / src_max };

    let row_bytes = (out_w * out_ncomp * target_bpc + 7) / 8;
    let total_bytes = row_bytes
        .checked_mul(out_h)
        .ok_or_else(|| PdfError::Limit("jpx: output size overflow".into()))?;
    if total_bytes > max_out {
        return Err(PdfError::Limit("jpx: output exceeds limit".into()));
    }
    let mut data = vec![0u8; total_bytes];

    if target_bpc == 8 {
        if out_w * out_h >= 65_536 && out_h >= 16 {
            let n_threads = crate::pool::num_threads().min(out_h);
            let rows_per = (out_h + n_threads - 1) / n_threads;
            let n_bands = (out_h + rows_per - 1) / rows_per;
            let planes_ref = &final_planes;
            let data_ptr = data.as_mut_ptr() as usize;
            crate::pool::parallel_for(n_bands, |tid| {
                let y0 = tid * rows_per;
                let y1 = (y0 + rows_per).min(out_h);
                for y in y0..y1 {
                    let drow = y * row_bytes;
                    let srow = y * out_w;
                    let out_row = unsafe {
                        std::slice::from_raw_parts_mut((data_ptr as *mut u8).add(drow), row_bytes)
                    };
                    if out_ncomp == 4 {
                        let p0 = &planes_ref[0][srow..srow + out_w];
                        let p1 = &planes_ref[1][srow..srow + out_w];
                        let p2 = &planes_ref[2][srow..srow + out_w];
                        let p3 = &planes_ref[3][srow..srow + out_w];
                        for x in 0..out_w {
                            let o = x * 4;
                            out_row[o] = (p0[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            out_row[o + 1] = (p1[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            out_row[o + 2] = (p2[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            out_row[o + 3] = (p3[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    } else if out_ncomp == 3 {
                        let p0 = &planes_ref[0][srow..srow + out_w];
                        let p1 = &planes_ref[1][srow..srow + out_w];
                        let p2 = &planes_ref[2][srow..srow + out_w];
                        for x in 0..out_w {
                            let o = x * 3;
                            out_row[o] = (p0[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            out_row[o + 1] = (p1[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            out_row[o + 2] = (p2[x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    } else {
                        for x in 0..out_w {
                            for c in 0..out_ncomp {
                                out_row[x * out_ncomp + c] =
                                    (planes_ref[c][srow + x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            });
        } else {
            for y in 0..out_h {
                let drow = y * row_bytes;
                let srow = y * out_w;
                for x in 0..out_w {
                    for c in 0..out_ncomp {
                        let v = (final_planes[c][srow + x] * scale + 0.5).clamp(0.0, 255.0) as u8;
                        data[drow + x * out_ncomp + c] = v;
                    }
                }
            }
        }
    } else if target_bpc == 16 {
        for y in 0..out_h {
            let drow = y * row_bytes;
            let srow = y * out_w;
            for x in 0..out_w {
                for c in 0..out_ncomp {
                    let v = (final_planes[c][srow + x] * scale + 0.5).clamp(0.0, 65535.0) as u16;
                    let off = drow + (x * out_ncomp + c) * 2;
                    data[off] = (v >> 8) as u8;
                    data[off + 1] = (v & 0xFF) as u8;
                }
            }
        }
    } else {
        // Generic bit-packed (1, 2, 4 bpc — e.g. `issue12213` 4-bit indexed!)
        let mask = (1u32 << target_bpc) - 1;
        for y in 0..out_h {
            let drow = y * row_bytes;
            let srow = y * out_w;
            let mut bit_pos = 0usize;
            for x in 0..out_w {
                for c in 0..out_ncomp {
                    let v = ((final_planes[c][srow + x] * scale + 0.5).clamp(0.0, dst_max) as u32) & mask;
                    for b in (0..target_bpc).rev() {
                        if ((v >> b) & 1) != 0 {
                            data[drow + (bit_pos >> 3)] |= 1u8 << (7 - (bit_pos & 7));
                        }
                        bit_pos += 1;
                    }
                }
            }
        }
    }

    Ok(JpxImage {
        width: out_w,
        height: out_h,
        ncomp: out_ncomp,
        bpc: target_bpc,
        data,
        is_sycc,
    })
}

/// Filter-pipeline entry point for `/JPXDecode`.
pub fn decode_jpx(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let img = decode_jpx_image(input, None, None, None, max_out)?;
    Ok(img.data)
}
