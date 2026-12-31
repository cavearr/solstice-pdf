// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};

/// Fast lookup-table-based RFC 1951 Deflate / RFC 1950 Zlib decompressor in pure Rust.
/// Supports bounded output (anti-zip-bomb), streaming/row callbacks, and PNG/TIFF predictors.

const MAX_BITS: usize = 15;
const FAST_BITS: usize = 11;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;

// Length base and extra bits for codes 257..=285
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

// Distance base and extra bits for codes 0..=29
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn at_bit(data: &'a [u8], bit_pos: usize) -> Self {
        let byte_pos = bit_pos >> 3;
        let bit_off = (bit_pos & 7) as u32;
        if byte_pos >= data.len() {
            return Self {
                data,
                pos: data.len(),
                buf: 0,
                bits: 0,
            };
        }
        let b = (data[byte_pos] >> bit_off) as u64;
        Self {
            data,
            pos: byte_pos + 1,
            buf: b,
            bits: 8 - bit_off,
        }
    }

    #[inline(always)]
    fn bit_pos(&self) -> usize {
        self.pos * 8 - self.bits as usize
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits <= 32 {
            if self.pos + 8 <= self.data.len() {
                let v = u64::from_le_bytes([
                    self.data[self.pos],
                    self.data[self.pos + 1],
                    self.data[self.pos + 2],
                    self.data[self.pos + 3],
                    self.data[self.pos + 4],
                    self.data[self.pos + 5],
                    self.data[self.pos + 6],
                    self.data[self.pos + 7],
                ]);
                let consume = (64 - self.bits) >> 3;
                self.buf |= v << self.bits;
                self.bits += consume << 3;
                self.pos += consume as usize;
            } else {
                while self.bits <= 55 && self.pos < self.data.len() {
                    self.buf |= (self.data[self.pos] as u64) << self.bits;
                    self.bits += 8;
                    self.pos += 1;
                }
            }
        }
    }

    /// Branchless `libdeflate`-style 64-bit refill when `self.pos + 8 <= self.data.len()`.
    /// Guarantees `self.bits >= 56` in 4 CPU instructions!
    #[inline(always)]
    unsafe fn refill_unchecked(&mut self) {
        let v = (self.data.as_ptr().add(self.pos) as *const u64)
            .read_unaligned()
            .to_le();
        self.buf |= v << self.bits;
        self.pos += ((63 - self.bits) >> 3) as usize;
        self.bits |= 56;
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(PdfError::Syntax("flate: unexpected EOF".into()));
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn read_aligned_u16(&mut self) -> Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>, max_out: usize) -> Result<()> {
        if out.len().saturating_add(len) > max_out {
            return Err(PdfError::Limit("flate: output limit exceeded".into()));
        }
        // Drain bytes buffered in `buf` first
        let mut remaining = len;
        while remaining > 0 && self.bits >= 8 {
            out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self
                .pos
                .checked_add(remaining)
                .ok_or_else(|| PdfError::Syntax("flate: stored block overflow".into()))?;
            if end > self.data.len() {
                return Err(PdfError::Syntax("flate: stored block truncated".into()));
            }
            out.extend_from_slice(&self.data[self.pos..end]);
            self.pos = end;
            self.buf = 0;
        }
        Ok(())
    }
}

/// Canonical Huffman table with 9-bit direct lookup + slow canonical fallback.
struct HuffTable {
    /// Entry: `(symbol << 4) | bit_len` (0 means invalid / slow path needed).
    fast: [u16; 1 << FAST_BITS],
    counts: [u16; MAX_BITS + 1],
    first_code: [u32; MAX_BITS + 1],
    first_sym: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
    max_len: usize,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self> {
        Self::build_inner(lengths, false)
    }

    fn build_complete(lengths: &[u8]) -> Result<Self> {
        Self::build_inner(lengths, true)
    }

    fn build_inner(lengths: &[u8], require_complete: bool) -> Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        let mut max_len = 0usize;
        for &l in lengths {
            let li = l as usize;
            if li > MAX_BITS {
                return Err(PdfError::Syntax("flate: invalid huffman code length".into()));
            }
            if li > 0 {
                counts[li] += 1;
                if li > max_len {
                    max_len = li;
                }
            }
        }

        // Check for oversubscribed tree (allow single-symbol or empty distance table)
        let mut left = 1i32;
        for l in 1..=MAX_BITS {
            left = (left << 1) - (counts[l] as i32);
            if left < 0 {
                return Err(PdfError::Syntax("flate: oversubscribed huffman tree".into()));
            }
        }
        if require_complete && left != 0 && !(max_len == 1 && counts[1] == 1) {
            return Err(PdfError::Syntax("flate: incomplete huffman tree".into()));
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        let mut first_code = [0u32; MAX_BITS + 1];
        let mut first_sym = [0u16; MAX_BITS + 1];
        let mut code = 0u32;
        let mut sym_idx = 0u16;
        for l in 1..=MAX_BITS {
            first_code[l] = code;
            first_sym[l] = sym_idx;
            offsets[l] = sym_idx;
            sym_idx += counts[l];
            code = (code + counts[l] as u32) << 1;
        }

        let mut symbols = vec![0u16; sym_idx as usize];
        let mut fast = [0u16; 1 << FAST_BITS];

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let idx = offsets[l] as usize;
            offsets[l] += 1;
            symbols[idx] = sym as u16;

            if l <= FAST_BITS {
                let c = first_code[l] + (idx as u32 - first_sym[l] as u32);
                // Bit-reverse `c` of width `l`
                let rev = (c.reverse_bits() >> (32 - l)) as usize;
                let entry = ((sym as u16) << 4) | (l as u16);
                let step = 1usize << l;
                let mut k = rev;
                while k < (1 << FAST_BITS) {
                    fast[k] = entry;
                    k += step;
                }
            }
        }

        Ok(Self {
            fast,
            counts,
            first_code,
            first_sym,
            symbols,
            max_len,
        })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        if br.bits < FAST_BITS as u32 {
            br.refill();
        }
        let entry = self.fast[(br.buf as usize) & FAST_MASK];
        if entry != 0 {
            let blen = (entry & 0xf) as u32;
            if br.bits >= blen {
                br.buf >>= blen;
                br.bits -= blen;
                return Ok(entry >> 4);
            }
        }
        self.decode_slow(br)
    }

    #[cold]
    fn decode_slow(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0u32;
        for l in 1..=self.max_len {
            let bit = br.read_bits(1)?;
            code = (code << 1) | bit;
            let cnt = self.counts[l] as u32;
            if cnt > 0 && code >= self.first_code[l] && code - self.first_code[l] < cnt {
                let idx = self.first_sym[l] as usize + (code - self.first_code[l]) as usize;
                return Ok(self.symbols[idx]);
            }
        }
        Err(PdfError::Syntax("flate: invalid huffman code".into()))
    }
}

const LIT_BITS: usize = 10;
const LIT_MASK: usize = (1 << LIT_BITS) - 1;
const LIT_FLAG_LITERAL: u32 = 0x8000_0000;
const LIT_FLAG_EOB: u32 = 0x4000_0000;
const LIT_FLAG_SUB: u32 = 0x2000_0000;

const DIST_BITS: usize = 9;
const DIST_MASK: usize = (1 << DIST_BITS) - 1;
const DIST_FLAG_SUB: u32 = 0x8000_0000;

/// 2-level 32-bit packed litlen Huffman table (`libdeflate`-style):
/// - Bit 31 (`0x8000_0000`): literal (`byte = (e >> 8) as u8`, `blen = e & 0x1F`)
/// - Bit 30 (`0x4000_0000`): EOB (`blen = e & 0x1F`)
/// - Bit 29 (`0x2000_0000`): subtable (`sub_off = (e >> 8) & 0xFFFF`, `sub_bits = e & 0xF`)
/// - Otherwise (`e != 0`): length (`base = e >> 16`, `extra = (e >> 8) & 0xF`, `blen = e & 0x1F`)
struct PackedLitTable {
    table: Vec<u32>,
}

/// 2-level 32-bit packed distance Huffman table:
/// - Bit 31 (`0x8000_0000`): subtable (`sub_off = (e >> 8) & 0xFFFF`, `sub_bits = e & 0xF`)
/// - Otherwise (`e != 0`): distance (`base = e >> 16`, `extra = (e >> 8) & 0xF`, `blen = e & 0xF`)
struct PackedDistTable {
    table: Vec<u32>,
}

enum SafeLitSym {
    Literal(u8),
    Eob,
    Length(usize),
}

impl PackedLitTable {
    fn new() -> Self {
        Self {
            table: Vec::with_capacity((1 << LIT_BITS) + 512),
        }
    }

    fn rebuild(&mut self, lengths: &[u8]) -> Result<()> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            let li = l as usize;
            if li > MAX_BITS {
                return Err(PdfError::Syntax("flate: invalid huffman code length".into()));
            }
            if li > 0 {
                counts[li] += 1;
            }
        }
        let mut left = 1i32;
        for l in 1..=MAX_BITS {
            left = (left << 1) - (counts[l] as i32);
            if left < 0 {
                return Err(PdfError::Syntax("flate: oversubscribed huffman tree".into()));
            }
        }

        let mut next_code = [0u32; MAX_BITS + 1];
        let mut code = 0u32;
        for l in 1..=MAX_BITS {
            next_code[l] = code;
            code = (code + counts[l] as u32) << 1;
        }

        let primary_len = 1usize << LIT_BITS;
        self.table.clear();
        self.table.resize(primary_len, 0);

        let mut long_syms: [(u16, u8, u32); 288] = [(0, 0, 0); 288];
        let mut n_long = 0usize;

        let make_entry = |sym: usize, l: u32| -> u32 {
            if sym < 256 {
                LIT_FLAG_LITERAL | ((sym as u32) << 8) | l
            } else if sym == 256 {
                LIT_FLAG_EOB | l
            } else {
                let li = sym - 257;
                if li < 29 {
                    ((LEN_BASE[li] as u32) << 16) | ((LEN_EXTRA[li] as u32) << 8) | l
                } else {
                    0
                }
            }
        };

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let c = next_code[l];
            next_code[l] += 1;
            let rev = (c.reverse_bits() >> (32 - l)) as usize;
            if l <= LIT_BITS {
                let entry = make_entry(sym, l as u32);
                let step = 1usize << l;
                let mut k = rev;
                while k < primary_len {
                    self.table[k] = entry;
                    k += step;
                }
            } else if n_long < long_syms.len() {
                long_syms[n_long] = (sym as u16, len, rev as u32);
                n_long += 1;
            }
        }

        if n_long > 0 {
            let mut sub_max = [0u8; 1 << LIT_BITS];
            for i in 0..n_long {
                let (_, len, rev) = long_syms[i];
                let p = (rev as usize) & LIT_MASK;
                if len > sub_max[p] {
                    sub_max[p] = len;
                }
            }
            for p in 0..primary_len {
                let ml = sub_max[p] as usize;
                if ml > LIT_BITS {
                    let sub_bits = ml - LIT_BITS;
                    let sub_off = self.table.len();
                    self.table[p] = LIT_FLAG_SUB | ((sub_off as u32) << 8) | (sub_bits as u32);
                    self.table.resize(sub_off + (1usize << sub_bits), 0);
                }
            }
            for i in 0..n_long {
                let (sym, len, rev) = long_syms[i];
                let l = len as usize;
                let p = (rev as usize) & LIT_MASK;
                let ptr_e = self.table[p];
                let sub_off = ((ptr_e >> 8) & 0xFFFF) as usize;
                let sub_bits = (ptr_e & 0xF) as usize;
                let sub_len = 1usize << sub_bits;
                let entry = make_entry(sym as usize, l as u32);
                let sub_rev = (rev as usize) >> LIT_BITS;
                let step = 1usize << (l - LIT_BITS);
                let mut k = sub_rev;
                while k < sub_len {
                    self.table[sub_off + k] = entry;
                    k += step;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn decode_safe(&self, br: &mut BitReader<'_>) -> Result<SafeLitSym> {
        if br.bits < 20 {
            br.refill();
        }
        let mut e = self.table[(br.buf as usize) & LIT_MASK];
        if (e & LIT_FLAG_SUB) != 0 {
            let sub_off = ((e >> 8) & 0xFFFF) as usize;
            let sub_mask = (1usize << (e & 0xF)) - 1;
            e = self.table[sub_off + (((br.buf >> LIT_BITS) as usize) & sub_mask)];
        }
        if e == 0 {
            return Err(PdfError::Syntax("flate: invalid litlen symbol".into()));
        }
        let blen = e & 0x1F;
        if br.bits < blen {
            br.refill();
            if br.bits < blen {
                return Err(PdfError::Syntax("flate: unexpected EOF".into()));
            }
        }
        br.buf >>= blen;
        br.bits -= blen;
        if (e as i32) < 0 {
            Ok(SafeLitSym::Literal((e >> 8) as u8))
        } else if (e & LIT_FLAG_EOB) != 0 {
            Ok(SafeLitSym::Eob)
        } else {
            let lex = (e >> 8) & 0xF;
            let extra = br.read_bits(lex)? as usize;
            Ok(SafeLitSym::Length((e >> 16) as usize + extra))
        }
    }
}

impl PackedDistTable {
    fn new() -> Self {
        Self {
            table: Vec::with_capacity((1 << DIST_BITS) + 256),
        }
    }

    fn rebuild(&mut self, lengths: &[u8]) -> Result<()> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            let li = l as usize;
            if li > MAX_BITS {
                return Err(PdfError::Syntax("flate: invalid distance code length".into()));
            }
            if li > 0 {
                counts[li] += 1;
            }
        }
        let mut left = 1i32;
        for l in 1..=MAX_BITS {
            left = (left << 1) - (counts[l] as i32);
            if left < 0 {
                return Err(PdfError::Syntax("flate: oversubscribed distance tree".into()));
            }
        }

        let mut next_code = [0u32; MAX_BITS + 1];
        let mut code = 0u32;
        for l in 1..=MAX_BITS {
            next_code[l] = code;
            code = (code + counts[l] as u32) << 1;
        }

        let primary_len = 1usize << DIST_BITS;
        self.table.clear();
        self.table.resize(primary_len, 0);

        let mut long_syms: [(u16, u8, u32); 32] = [(0, 0, 0); 32];
        let mut n_long = 0usize;

        let make_entry = |sym: usize, l: u32| -> u32 {
            if sym < 30 {
                ((DIST_BASE[sym] as u32) << 16) | ((DIST_EXTRA[sym] as u32) << 8) | l
            } else {
                0
            }
        };

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let c = next_code[l];
            next_code[l] += 1;
            let rev = (c.reverse_bits() >> (32 - l)) as usize;
            if l <= DIST_BITS {
                let entry = make_entry(sym, l as u32);
                let step = 1usize << l;
                let mut k = rev;
                while k < primary_len {
                    self.table[k] = entry;
                    k += step;
                }
            } else if n_long < long_syms.len() {
                long_syms[n_long] = (sym as u16, len, rev as u32);
                n_long += 1;
            }
        }

        if n_long > 0 {
            let mut sub_max = [0u8; 1 << DIST_BITS];
            for i in 0..n_long {
                let (_, len, rev) = long_syms[i];
                let p = (rev as usize) & DIST_MASK;
                if len > sub_max[p] {
                    sub_max[p] = len;
                }
            }
            for p in 0..primary_len {
                let ml = sub_max[p] as usize;
                if ml > DIST_BITS {
                    let sub_bits = ml - DIST_BITS;
                    let sub_off = self.table.len();
                    self.table[p] = DIST_FLAG_SUB | ((sub_off as u32) << 8) | (sub_bits as u32);
                    self.table.resize(sub_off + (1usize << sub_bits), 0);
                }
            }
            for i in 0..n_long {
                let (sym, len, rev) = long_syms[i];
                let l = len as usize;
                let p = (rev as usize) & DIST_MASK;
                let ptr_e = self.table[p];
                let sub_off = ((ptr_e >> 8) & 0xFFFF) as usize;
                let sub_bits = (ptr_e & 0xF) as usize;
                let sub_len = 1usize << sub_bits;
                let entry = make_entry(sym as usize, l as u32);
                let sub_rev = (rev as usize) >> DIST_BITS;
                let step = 1usize << (l - DIST_BITS);
                let mut k = sub_rev;
                while k < sub_len {
                    self.table[sub_off + k] = entry;
                    k += step;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn decode_safe(&self, br: &mut BitReader<'_>) -> Result<usize> {
        if br.bits < 28 {
            br.refill();
        }
        let mut e = self.table[(br.buf as usize) & DIST_MASK];
        if (e as i32) < 0 {
            let sub_off = ((e >> 8) & 0xFFFF) as usize;
            let sub_mask = (1usize << (e & 0xF)) - 1;
            e = self.table[sub_off + (((br.buf >> DIST_BITS) as usize) & sub_mask)];
        }
        if e == 0 {
            return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
        }
        let blen = e & 0xF;
        if br.bits < blen {
            br.refill();
            if br.bits < blen {
                return Err(PdfError::Syntax("flate: unexpected EOF".into()));
            }
        }
        br.buf >>= blen;
        br.bits -= blen;
        let dex = (e >> 8) & 0xF;
        let extra = br.read_bits(dex)? as usize;
        Ok((e >> 16) as usize + extra)
    }
}

fn build_fixed_packed_tables(lit: &mut PackedLitTable, dist: &mut PackedDistTable) {
    let mut lit_len = [0u8; 288];
    lit_len[0..=143].fill(8);
    lit_len[144..=255].fill(9);
    lit_len[256..=279].fill(7);
    lit_len[280..=287].fill(8);
    let dist_len = [5u8; 32];
    let _ = lit.rebuild(&lit_len);
    let _ = dist.rebuild(&dist_len);
}

/// Zero-output RFC 1950 zlib stream length scanner for inline `/FlateDecode` images (`BI ... ID ... EI`).
/// Walks Deflate block headers and Huffman codes without allocating or writing uncompressed bytes
/// (skips stored `BTYPE == 0` payloads in O(1)), returning the exact compressed byte length
/// (including the 2/6-byte zlib header and 4-byte Adler-32 trailer) so embedded `EI` byte sequences
/// inside compressed payloads never truncate the inline image stream!
pub fn zlib_compressed_stream_len(input: &[u8]) -> Option<usize> {
    if input.len() < 6 {
        return None;
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8
        || ((cmf as usize) >> 4) > 7
        || (((cmf as u16) << 8 | flg as u16) % 31) != 0
    {
        return None;
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if input.len() <= start {
        return None;
    }
    let mut br = BitReader::new(&input[start..]);
    let mut lit = PackedLitTable::new();
    let mut dist = PackedDistTable::new();
    loop {
        let bfinal = br.read_bits(1).ok()?;
        let btype = br.read_bits(2).ok()?;
        match btype {
            0 => {
                let len = br.read_aligned_u16().ok()? as usize;
                let nlen = br.read_aligned_u16().ok()? as usize;
                if (len ^ nlen) != 0xFFFF {
                    return None;
                }
                let mut rem = len;
                while rem > 0 && br.bits >= 8 {
                    br.buf >>= 8;
                    br.bits -= 8;
                    rem -= 1;
                }
                if rem > 0 {
                    let end = br.pos.checked_add(rem)?;
                    if end > br.data.len() {
                        return None;
                    }
                    br.pos = end;
                    br.buf = 0;
                }
            }
            1 | 2 => {
                if btype == 1 {
                    build_fixed_packed_tables(&mut lit, &mut dist);
                } else {
                    read_dynamic_packed_tables(&mut br, &mut lit, &mut dist).ok()?;
                }
                loop {
                    match lit.decode_safe(&mut br).ok()? {
                        SafeLitSym::Literal(_) => {}
                        SafeLitSym::Length(_) => {
                            let _ = dist.decode_safe(&mut br).ok()?;
                        }
                        SafeLitSym::Eob => break,
                    }
                }
            }
            _ => return None,
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    let deflate_bytes = br.bit_pos() >> 3;
    let end_no_adler = start.checked_add(deflate_bytes)?;
    if end_no_adler + 4 <= input.len() {
        Some(end_no_adler + 4)
    } else if end_no_adler <= input.len() {
        Some(end_no_adler)
    } else {
        None
    }
}

fn read_dynamic_packed_tables(
    br: &mut BitReader<'_>,
    lit: &mut PackedLitTable,
    dist: &mut PackedDistTable,
) -> Result<()> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(PdfError::Syntax("flate: invalid dynamic header".into()));
    }
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::build(&cl_lens)?;
    let total = hlit + hdist;
    let mut lengths = [0u8; 320];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => {
                lengths[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(PdfError::Syntax("flate: repeat at index 0".into()));
                }
                let prev = lengths[i - 1];
                let rep = br.read_bits(2)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: repeat overflow".into()));
                }
                lengths[i..i + rep].fill(prev);
                i += rep;
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: zero repeat overflow".into()));
                }
                i += rep;
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: long zero repeat overflow".into()));
                }
                i += rep;
            }
            _ => return Err(PdfError::Syntax("flate: bad code-length symbol".into())),
        }
    }
    if lengths[256] == 0 {
        return Err(PdfError::Syntax("flate: missing EOB symbol".into()));
    }
    lit.rebuild(&lengths[..hlit])?;
    dist.rebuild(&lengths[hlit..total])?;
    Ok(())
}

fn build_fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit_len = [0u8; 288];
    lit_len[0..=143].fill(8);
    lit_len[144..=255].fill(9);
    lit_len[256..=279].fill(7);
    lit_len[280..=287].fill(8);
    let dist = [5u8; 32];
    (
        HuffTable::build(&lit_len).unwrap(),
        HuffTable::build(&dist).unwrap(),
    )
}

fn read_dynamic_tables(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable)> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(PdfError::Syntax("flate: invalid dynamic header".into()));
    }

    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::build(&cl_lens)?;

    let total = hlit + hdist;
    let mut lengths = vec![0u8; total];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => {
                lengths[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(PdfError::Syntax("flate: repeat at index 0".into()));
                }
                let prev = lengths[i - 1];
                let rep = br.read_bits(2)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: repeat overflow".into()));
                }
                lengths[i..i + rep].fill(prev);
                i += rep;
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: zero repeat overflow".into()));
                }
                i += rep;
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: long zero repeat overflow".into()));
                }
                i += rep;
            }
            _ => return Err(PdfError::Syntax("flate: bad code-length symbol".into())),
        }
    }

    if lengths[256] == 0 {
        return Err(PdfError::Syntax("flate: missing EOB symbol".into()));
    }

    let lit_table = HuffTable::build(&lengths[..hlit])?;
    let dist_table = HuffTable::build(&lengths[hlit..])?;
    Ok((lit_table, dist_table))
}

/// Decompress only the first `exact_bytes` of a zlib-wrapped (or raw deflate) stream
/// serially with zero speculative RAM, stopping cleanly once `exact_bytes` are produced (`A2-CRIT-04`).
pub fn inflate_zlib_prefix(input: &[u8], exact_bytes: usize) -> Result<Vec<u8>> {
    if exact_bytes == 0 {
        return Ok(Vec::new());
    }
    let mut start = 0;
    while start < input.len() && matches!(input[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &input[start..];
    let payload = if s.len() >= 2 {
        let cmf = s[0];
        let flg = s[1];
        let cm = cmf & 0x0f;
        let cinfo = cmf >> 4;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && cinfo <= 7 && check % 31 == 0 {
            let hdr = if (flg & 0x20) != 0 { 6 } else { 2 };
            if hdr <= s.len() { &s[hdr..] } else { s }
        } else {
            s
        }
    } else {
        s
    };

    let mut out = Vec::with_capacity(exact_bytes.min(16 * 1024 * 1024));
    let res = inflate_raw_streaming_serial(payload, exact_bytes as u64 + 65536, |chunk| {
        let need = exact_bytes.saturating_sub(out.len());
        let take = need.min(chunk.len());
        out.extend_from_slice(&chunk[..take]);
        if out.len() >= exact_bytes {
            return Err(PdfError::Limit("__PREFIX_DONE__".into()));
        }
        Ok(())
    });
    match res {
        Ok(()) => Ok(out),
        Err(PdfError::Limit(ref m)) if m == "__PREFIX_DONE__" => Ok(out),
        Err(e) => {
            if out.len() >= exact_bytes {
                Ok(out)
            } else {
                Err(e)
            }
        }
    }
}

/// Decompress zlib-wrapped (or raw deflate fallback) stream with strict output cap.
pub fn inflate_zlib(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    // Strip leading whitespace sometimes present in PDF streams
    let mut start = 0;
    while start < input.len() && matches!(input[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &input[start..];
    if s.len() >= 2 {
        let cmf = s[0];
        let flg = s[1];
        let cm = cmf & 0x0f;
        let cinfo = cmf >> 4;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && cinfo <= 7 && check % 31 == 0 {
            let mut hdr = 2usize;
            if (flg & 0x20) != 0 {
                // FDICT present (4 bytes)
                hdr += 4;
            }
            if hdr <= s.len() {
                return inflate_raw(&s[hdr..], max_out);
            }
        }
    }
    // Some PDFs omit the 2-byte zlib header: attempt raw deflate directly.
    inflate_raw(s, max_out)
}

/// Decompress zlib-wrapped stream into zero-copy patched chunks (`Vec<Vec<u8>>`) for giant streams,
/// eliminating the 515 MB contiguous output allocation, memcpy, and double-free!
pub fn inflate_zlib_chunks(input: &[u8], max_out: usize) -> Result<Vec<Vec<u8>>> {
    let mut start = 0;
    while start < input.len() && matches!(input[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &input[start..];
    let payload = if s.len() >= 2 {
        let cmf = s[0];
        let flg = s[1];
        let cm = cmf & 0x0f;
        let cinfo = cmf >> 4;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && cinfo <= 7 && check % 31 == 0 {
            let mut hdr = 2usize;
            if (flg & 0x20) != 0 {
                hdr += 4;
            }
            if hdr <= s.len() { &s[hdr..] } else { s }
        } else {
            s
        }
    } else {
        s
    };
    if payload.len() >= 262_144 {
        let n_threads = crate::pool::num_threads();
        if n_threads >= 2 {
            if let Ok(chunks) = inflate_raw_parallel_chunks(payload, max_out, n_threads) {
                return Ok(chunks);
            }
        }
    }
    let v = inflate_raw_serial(payload, max_out)?;
    Ok(if v.is_empty() { Vec::new() } else { vec![v] })
}

/// Decompress raw RFC 1951 deflate stream with strict output cap.
/// Automatically uses 10-core parallel speculative Deflate (`pugz`) for streams >= 256 KB!
pub fn inflate_raw(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if input.len() >= 262_144 {
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1);
        if n_threads >= 2 {
            if let Ok(out) = inflate_raw_parallel(input, max_out, n_threads) {
                return Ok(out);
            }
        }
    }
    inflate_raw_serial(input, max_out)
}

fn inflate_raw_serial(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let init_cap = input.len().saturating_mul(3).min(max_out).min(4 * 1024 * 1024);
    let buf = Vec::with_capacity(init_cap);
    match decode_chunk_known_u8_core(input, 0, usize::MAX, None, max_out, buf, false) {
        Ok((out, _, _, _)) => return Ok(out),
        Err(PdfError::Limit(e)) => return Err(PdfError::Limit(e)),
        Err(_) => {}
    }
    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(init_cap);
    match inflate_raw_serial_into(&mut br, input, max_out, &mut out) {
        Ok(()) => Ok(out),
        // Lenient recovery for real-world PDFs with truncated Flate tails:
        // if valid bytes were already decoded (and not a memory limit error), return them!
        Err(PdfError::Syntax(_)) if !out.is_empty() => Ok(out),
        Err(e) => Err(e),
    }
}

fn inflate_raw_serial_into(
    br: &mut BitReader<'_>,
    input: &[u8],
    max_out: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut fixed_tables: Option<(HuffTable, HuffTable)> = None;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored (uncompressed) block
                let len = br.read_aligned_u16()?;
                let nlen = br.read_aligned_u16()?;
                if len != !nlen {
                    return Err(PdfError::Syntax("flate: stored block length mismatch".into()));
                }
                br.read_aligned_bytes(len as usize, out, max_out)?;
            }
            1 | 2 => {
                let (lit_ref, dist_ref);
                let dyn_tables;
                if btype == 1 {
                    let ft = fixed_tables.get_or_insert_with(build_fixed_tables);
                    lit_ref = &ft.0;
                    dist_ref = &ft.1;
                } else {
                    dyn_tables = read_dynamic_tables(br)?;
                    lit_ref = &dyn_tables.0;
                    dist_ref = &dyn_tables.1;
                }
                // Ultra-fast branchless inner loop when >= 16 input bytes left and headroom below max_out
                let safe_in_end = input.len().saturating_sub(16);
                loop {
                    if br.pos < safe_in_end && out.len() + 512 <= max_out {
                        if out.capacity() - out.len() < 512 {
                            let grow = out.len().min(32 * 1024 * 1024).max(65536);
                            out.reserve(grow);
                        }
                        let mut out_len = out.len();
                        let out_limit = (out.capacity().saturating_sub(270))
                            .min(max_out.saturating_sub(270));
                        let out_ptr = out.as_mut_ptr();
                        let lit_fast = lit_ref.fast.as_ptr();
                        let dist_fast = dist_ref.fast.as_ptr();
                        let mut hit_eob = false;

                        while br.pos < safe_in_end && out_len < out_limit {
                            unsafe {
                                br.refill_unchecked();
                                let entry = *lit_fast.add((br.buf as usize) & FAST_MASK);
                                if entry != 0 {
                                    let blen = (entry & 0xf) as u32;
                                    let sym = entry >> 4;
                                    br.buf >>= blen;
                                    br.bits -= blen;
                                    if sym < 256 {
                                        *out_ptr.add(out_len) = sym as u8;
                                        out_len += 1;
                                        let e2 = *lit_fast.add((br.buf as usize) & FAST_MASK);
                                        if e2 != 0 {
                                            let s2 = e2 >> 4;
                                            if s2 < 256 {
                                                let bl2 = (e2 & 0xf) as u32;
                                                br.buf >>= bl2;
                                                br.bits -= bl2;
                                                *out_ptr.add(out_len) = s2 as u8;
                                                out_len += 1;
                                                let e3 = *lit_fast.add((br.buf as usize) & FAST_MASK);
                                                if e3 != 0 {
                                                    let s3 = e3 >> 4;
                                                    if s3 < 256 {
                                                        let bl3 = (e3 & 0xf) as u32;
                                                        br.buf >>= bl3;
                                                        br.bits -= bl3;
                                                        *out_ptr.add(out_len) = s3 as u8;
                                                        out_len += 1;
                                                    }
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                    if sym == 256 {
                                        hit_eob = true;
                                        break;
                                    }
                                    let li = (sym - 257) as usize;
                                    if li >= 29 {
                                        out.set_len(out_len);
                                        return Err(PdfError::Syntax("flate: invalid length symbol".into()));
                                    }
                                    let lex = *LEN_EXTRA.get_unchecked(li) as u32;
                                    let length = *LEN_BASE.get_unchecked(li) as usize
                                        + (br.buf & ((1u64 << lex) - 1)) as usize;
                                    br.buf >>= lex;
                                    br.bits -= lex;

                                    let dentry = *dist_fast.add((br.buf as usize) & FAST_MASK);
                                    let dsym = if dentry != 0 {
                                        let dbl = (dentry & 0xf) as u32;
                                        br.buf >>= dbl;
                                        br.bits -= dbl;
                                        (dentry >> 4) as usize
                                    } else {
                                        out.set_len(out_len);
                                        dist_ref.decode(br)? as usize
                                    };
                                    if dsym >= 30 {
                                        out.set_len(out_len);
                                        return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                    }
                                    let dex = *DIST_EXTRA.get_unchecked(dsym) as u32;
                                    let dist = *DIST_BASE.get_unchecked(dsym) as usize
                                        + (br.buf & ((1u64 << dex) - 1)) as usize;
                                    br.buf >>= dex;
                                    br.bits -= dex;
                                    if dist == 0 || dist > out_len {
                                        out.set_len(out_len);
                                        return Err(PdfError::Syntax("flate: distance out of range".into()));
                                    }

                                    let src_p = out_ptr.add(out_len - dist);
                                    let dst_p = out_ptr.add(out_len);
                                    if dist >= 8 {
                                        let mut copied = 0usize;
                                        while copied < length {
                                            let w = (src_p.add(copied) as *const u64).read_unaligned();
                                            (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                            copied += 8;
                                        }
                                    } else if dist == 1 {
                                        std::ptr::write_bytes(dst_p, *src_p, length);
                                    } else {
                                        for k in 0..length {
                                            *dst_p.add(k) = *src_p.add(k);
                                        }
                                    }
                                    out_len += length;
                                    continue;
                                }
                            }
                            unsafe { out.set_len(out_len); }
                            let sym = lit_ref.decode(br)?;
                            if sym < 256 {
                                out.push(sym as u8);
                                out_len = out.len();
                            } else if sym == 256 {
                                hit_eob = true;
                                break;
                            } else {
                                let li = (sym - 257) as usize;
                                if li >= 29 {
                                    return Err(PdfError::Syntax("flate: invalid length symbol".into()));
                                }
                                let length = LEN_BASE[li] as usize
                                    + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                                let dsym = dist_ref.decode(br)? as usize;
                                if dsym >= 30 {
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dist = DIST_BASE[dsym] as usize
                                    + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                                if dist == 0 || dist > out.len() {
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }
                                let start = out.len() - dist;
                                for k in 0..length {
                                    let b = out[start + k];
                                    out.push(b);
                                }
                                out_len = out.len();
                            }
                        }
                        unsafe { out.set_len(out_len); }
                        if hit_eob {
                            break;
                        }
                        continue;
                    }

                    let sym = lit_ref.decode(br)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err(PdfError::Syntax("flate: invalid length symbol".into()));
                        }
                        let length =
                            LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;

                        let dsym = dist_ref.decode(br)? as usize;
                        if dsym >= 30 {
                            return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                        }
                        let dist = DIST_BASE[dsym] as usize
                            + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(PdfError::Syntax("flate: distance out of range".into()));
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }

                        // Fast copy
                        let start = out.len() - dist;
                        if dist == 1 {
                            let b = out[start];
                            out.resize(out.len() + length, b);
                        } else if dist >= length {
                            out.extend_from_within(start..start + length);
                        } else {
                            // Overlapping copy: double chunk size exponentially
                            let mut rem = length;
                            let mut src = start;
                            while rem > 0 {
                                let avail = out.len() - src;
                                let take = rem.min(avail);
                                out.extend_from_within(src..src + take);
                                rem -= take;
                                src += take;
                                if src >= out.len() {
                                    src = out.len() - dist;
                                }
                            }
                        }
                    }
                }
            }
            _ => return Err(PdfError::Syntax("flate: reserved block type 3".into())),
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok(())
}

/// Streaming zlib/raw-deflate decompressor using a fixed 64 KB sliding ring buffer.
/// Emits decoded bytes to `on_chunk` without ever materializing multi-gigabyte streams in RAM,
/// enforcing a strict `max_out` byte ceiling to prevent unbounded decompression bombs!
pub fn inflate_zlib_streaming<F>(input: &[u8], max_out: u64, on_chunk: F) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    let mut start = 0;
    while start < input.len() && matches!(input[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &input[start..];
    let payload = if s.len() >= 2 {
        let cmf = s[0];
        let flg = s[1];
        let cm = cmf & 0x0f;
        let cinfo = cmf >> 4;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && cinfo <= 7 && check % 31 == 0 {
            let hdr = if (flg & 0x20) != 0 { 6 } else { 2 };
            if hdr <= s.len() { &s[hdr..] } else { s }
        } else {
            s
        }
    } else {
        s
    };

    if payload.len() >= 4 * 1024 * 1024 {
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1);
        if n_threads >= 2 {
            return inflate_raw_streaming_parallel(payload, n_threads, max_out, on_chunk);
        }
    }
    inflate_raw_streaming_serial(payload, max_out, on_chunk)
}

fn inflate_raw_streaming_serial<F>(payload: &[u8], max_out: u64, mut on_chunk: F) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    let mut br = BitReader::new(payload);
    // 64 KB sliding window: emit top/bottom 32 KB half whenever pos crosses 32 KB boundary
    let mut win = vec![0u8; 65536];
    let mut wpos = 0usize; // position in win [0..65536)
    let mut emitted_up_to = 0usize;
    let mut total_written = 0u64;
    let mut fixed_tables: Option<(HuffTable, HuffTable)> = None;

    macro_rules! flush_if_needed {
        () => {
            if total_written > max_out {
                return Err(PdfError::Limit("flate: streaming output exceeds limit".into()));
            }
            if wpos >= 32768 && emitted_up_to == 0 {
                on_chunk(&win[0..32768])?;
                emitted_up_to = 32768;
            } else if wpos >= 65536 {
                on_chunk(&win[32768..65536])?;
                wpos = 0;
                emitted_up_to = 0;
            }
        };
    }

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if len as u16 != !nlen {
                    return Err(PdfError::Syntax("flate: stored block mismatch".into()));
                }
                let mut rem = len;
                while rem > 0 {
                    let b = if br.bits >= 8 {
                        let v = (br.buf & 0xff) as u8;
                        br.buf >>= 8;
                        br.bits -= 8;
                        v
                    } else if br.pos < br.data.len() {
                        let v = br.data[br.pos];
                        br.pos += 1;
                        v
                    } else {
                        return Err(PdfError::Syntax("flate: stored block truncated".into()));
                    };
                    win[wpos] = b;
                    wpos += 1;
                    total_written += 1;
                    rem -= 1;
                    flush_if_needed!();
                }
            }
            1 | 2 => {
                let (lit_ref, dist_ref);
                let dyn_tables;
                if btype == 1 {
                    let ft = fixed_tables.get_or_insert_with(build_fixed_tables);
                    lit_ref = &ft.0;
                    dist_ref = &ft.1;
                } else {
                    dyn_tables = read_dynamic_tables(&mut br)?;
                    lit_ref = &dyn_tables.0;
                    dist_ref = &dyn_tables.1;
                }
                loop {
                    let sym = lit_ref.decode(&mut br)?;
                    if sym < 256 {
                        win[wpos] = sym as u8;
                        wpos += 1;
                        total_written += 1;
                        flush_if_needed!();
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err(PdfError::Syntax("flate: invalid length symbol".into()));
                        }
                        let length =
                            LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let dsym = dist_ref.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                        }
                        let dist = DIST_BASE[dsym] as usize
                            + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || (dist as u64) > total_written || dist > 32768 {
                            return Err(PdfError::Syntax("flate: distance out of range".into()));
                        }
                        let mut src = (wpos.wrapping_sub(dist)) & 0xffff;
                        for _ in 0..length {
                            let b = win[src];
                            win[wpos] = b;
                            src = (src + 1) & 0xffff;
                            wpos += 1;
                            total_written += 1;
                            flush_if_needed!();
                        }
                    }
                }
            }
            _ => return Err(PdfError::Syntax("flate: reserved block type 3".into())),
        }
        if bfinal != 0 {
            break;
        }
    }

    if wpos > emitted_up_to {
        on_chunk(&win[emitted_up_to..wpos])?;
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Parallel Speculative RFC 1951 Deflate Engine (`pugz`-style)
// -----------------------------------------------------------------------------

fn read_dynamic_tables_strict(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable)> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(PdfError::Syntax("flate: invalid dynamic header".into()));
    }
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::build_complete(&cl_lens)?;

    let total = hlit + hdist;
    let mut lengths = [0u8; 320];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => {
                lengths[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(PdfError::Syntax("flate: repeat at index 0".into()));
                }
                let prev = lengths[i - 1];
                let rep = br.read_bits(2)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: repeat overflow".into()));
                }
                lengths[i..i + rep].fill(prev);
                i += rep;
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: zero repeat overflow".into()));
                }
                i += rep;
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if i + rep > total {
                    return Err(PdfError::Syntax("flate: long zero repeat overflow".into()));
                }
                i += rep;
            }
            _ => return Err(PdfError::Syntax("flate: bad cl sym".into())),
        }
    }
    if lengths[256] == 0 {
        return Err(PdfError::Syntax("flate: missing EOB".into()));
    }
    let lit_table = HuffTable::build_complete(&lengths[..hlit])?;
    let dist_table = HuffTable::build_complete(&lengths[hlit..total])?;
    Ok((lit_table, dist_table))
}

/// Scan forward from `start_bit` up to `end_bit` to locate a genuine Dynamic Huffman Deflate block boundary.
/// Validates complete Huffman trees + 4 KB trial decode (false-positive rate < 10^-40; exact bit-alignment
/// is additionally verified during stitching!). Uses an inline register Kraft-inequality pre-filter on
/// the code-length tree to reject 99.9%+ of non-block bit positions in ~15 ns before touching `BitReader`!
fn find_deflate_sync(data: &[u8], start_bit: usize, end_bit: usize) -> Option<usize> {
    let limit = end_bit.min(data.len().saturating_mul(8).saturating_sub(80));
    let ptr = data.as_ptr();
    let mut bit = start_bit;
    while bit < limit {
        // Fast 17-bit header pre-filter: bfinal=0, btype=2 (bits 0..3 == 0b100), hlit_raw<=29, hdist_raw<=29
        let byte_i = bit >> 3;
        let shift = bit & 7;
        let raw = unsafe { (ptr.add(byte_i) as *const u32).read_unaligned() } >> shift;
        if (raw & 0x7) == 0b100 {
            let hlit_raw = (raw >> 3) & 0x1f;
            let hdist_raw = (raw >> 8) & 0x1f;
            if hlit_raw <= 29 && hdist_raw <= 29 {
                // Fast register Kraft-inequality check on the `hclen = 4..=19` 3-bit code-length tree lengths!
                // Reads the 57 bits starting at `bit + 17` via a single unaligned `u64` load!
                let hclen = (((raw >> 13) & 0xf) + 4) as usize;
                let cl_bit = bit + 17;
                let cl_byte = cl_bit >> 3;
                let cl_shift = cl_bit & 7;
                let mut cl_bits = unsafe { (ptr.add(cl_byte) as *const u64).read_unaligned() } >> cl_shift;
                let mut kraft = 0u32;
                let mut nonzero = 0u32;
                for _ in 0..hclen {
                    let l = (cl_bits & 7) as u32;
                    cl_bits >>= 3;
                    if l != 0 {
                        kraft += 128u32 >> l;
                        nonzero += 1;
                    }
                }
                if (kraft == 128 || (nonzero == 1 && kraft == 64))
                    && validate_sync_candidate(data, bit)
                {
                    return Some(bit);
                }
            }
        }
        bit += 1;
    }
    None
}

fn validate_sync_candidate(data: &[u8], start_bit: usize) -> bool {
    let mut br = BitReader::at_bit(data, start_bit);
    let mut decoded = 0usize;
    let mut blocks = 0usize;
    const TARGET_BYTES: usize = 4_096;

    while decoded < TARGET_BYTES {
        let Ok(bfinal) = br.read_bits(1) else {
            return false;
        };
        let Ok(btype) = br.read_bits(2) else {
            return false;
        };
        match btype {
            0 => {
                let Ok(len) = br.read_aligned_u16() else {
                    return false;
                };
                let Ok(nlen) = br.read_aligned_u16() else {
                    return false;
                };
                if len != !nlen {
                    return false;
                }
                // Skip stored bytes
                let mut rem = len as usize;
                while rem > 0 && br.bits >= 8 {
                    br.buf >>= 8;
                    br.bits -= 8;
                    rem -= 1;
                }
                if br.pos + rem > br.data.len() {
                    return false;
                }
                br.pos += rem;
                decoded += len as usize;
            }
            1 => {
                // Only accept fixed block after validating at least one complete dynamic block
                if blocks == 0 {
                    return false;
                }
                let (lt, dt) = build_fixed_tables();
                if !trial_decode_block(&mut br, &lt, &dt, &mut decoded, TARGET_BYTES) {
                    return false;
                }
            }
            2 => {
                let Ok((lt, dt)) = read_dynamic_tables_strict(&mut br) else {
                    return false;
                };
                if !trial_decode_block(&mut br, &lt, &dt, &mut decoded, TARGET_BYTES) {
                    return false;
                }
            }
            _ => return false,
        }
        blocks += 1;
        if bfinal != 0 {
            // Valid only if we landed near the very end of the stream (within 8 bytes for zlib adler32 trailer)
            let rem_bytes = br.data.len().saturating_sub(br.bit_pos() / 8);
            return decoded >= 1024 && rem_bytes <= 8;
        }
    }
    true
}

fn trial_decode_block(
    br: &mut BitReader<'_>,
    lit: &HuffTable,
    dist_tbl: &HuffTable,
    decoded: &mut usize,
    target: usize,
) -> bool {
    while *decoded < target {
        let Ok(sym) = lit.decode(br) else {
            return false;
        };
        if sym < 256 {
            *decoded += 1;
        } else if sym == 256 {
            return true;
        } else {
            let li = (sym - 257) as usize;
            if li >= 29 {
                return false;
            }
            let Ok(lex) = br.read_bits(LEN_EXTRA[li] as u32) else {
                return false;
            };
            let length = LEN_BASE[li] as usize + lex as usize;
            let Ok(dsym) = dist_tbl.decode(br) else {
                return false;
            };
            let dsi = dsym as usize;
            if dsi >= 30 {
                return false;
            }
            let Ok(dex) = br.read_bits(DIST_EXTRA[dsi] as u32) else {
                return false;
            };
            let dist = DIST_BASE[dsi] as usize + dex as usize;
            if dist == 0 || dist > 32768 {
                return false;
            }
            *decoded += length;
        }
    }
    true
}

struct SpecChunk {
    /// Pure decoded `u8` buffer from byte 0 (unresolved pre-window slots hold `0` until patched).
    data: Vec<u8>,
    /// Strictly sorted sparse patches `(byte_offset, pre_window_idx_0_to_32767)` for unresolved bytes.
    patches: Vec<(u32, u16)>,
    end_bit: usize,
    hit_stop: bool,
    hit_bfinal: bool,
}

/// Decode Deflate blocks starting at `start_bit` until reaching `stop_bit` (exact block boundary) or `bfinal`.
/// Always writes directly into a pure `u8` buffer (`data`) while tracking any unresolved pre-window
/// references in a 32 KB ring + sparse `patches` list; graduates to 600 MB/s pure-u8 branchless decoding
/// the instant 32 KB pass with zero unresolved bytes!
fn decode_chunk_speculative(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    has_pre_window: bool,
    max_chunk_out: usize,
) -> Result<SpecChunk> {
    let mut br = BitReader::at_bit(input, start_bit);
    let est_out = if stop_bit < usize::MAX && stop_bit > start_bit {
        (((stop_bit - start_bit) / 8) * 5).clamp(256 * 1024, 96 * 1024 * 1024)
    } else {
        4 * 1024 * 1024
    };
    let mut data: Vec<u8> = Vec::with_capacity(est_out);
    let mut patches: Vec<(u32, u16)> = Vec::new();
    let mut unres_ring: Vec<u16> = if has_pre_window {
        vec![0u16; 32768]
    } else {
        Vec::new()
    };
    let mut blk_cnt = [0u16; 64];
    let mut unres_blk_mask: u64 = 0;
    let mut unres_live: usize = 0;
    let mut in_prefix = has_pre_window;
    let mut last_unresolved: usize = 0;
    let mut lit_tbl_obj = PackedLitTable::new();
    let mut dist_tbl_obj = PackedDistTable::new();
    let mut fixed_loaded = false;

    loop {
        let bp = br.bit_pos();
        if bp == stop_bit {
            return Ok(SpecChunk {
                data,
                patches,
                end_bit: bp,
                hit_stop: true,
                hit_bfinal: false,
            });
        }
        if bp > stop_bit {
            return Ok(SpecChunk {
                data,
                patches,
                end_bit: bp,
                hit_stop: false,
                hit_bfinal: false,
            });
        }

        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if len as u16 != !nlen {
                    return Err(PdfError::Syntax("flate: stored block length mismatch".into()));
                }
                let start_off = data.len();
                br.read_aligned_bytes(len, &mut data, max_chunk_out)?;
                if in_prefix {
                    if len >= 32768 || data.len() >= last_unresolved + 32768 {
                        in_prefix = false;
                        unres_blk_mask = 0;
                        unres_live = 0;
                    } else if unres_live > 0 {
                        for p in start_off..data.len() {
                            let w = p & 32767;
                            let blk = w >> 9;
                            if (unres_blk_mask & (1u64 << blk)) != 0 && unres_ring[w] != 0 {
                                unres_ring[w] = 0;
                                blk_cnt[blk] -= 1;
                                unres_live -= 1;
                                if blk_cnt[blk] == 0 {
                                    unres_blk_mask &= !(1u64 << blk);
                                }
                            }
                        }
                        if unres_live == 0 && data.len() >= 32768 {
                            in_prefix = false;
                        }
                    }
                }
            }
            1 | 2 => {
                if btype == 1 {
                    if !fixed_loaded {
                        build_fixed_packed_tables(&mut lit_tbl_obj, &mut dist_tbl_obj);
                        fixed_loaded = true;
                    }
                } else {
                    read_dynamic_packed_tables(&mut br, &mut lit_tbl_obj, &mut dist_tbl_obj)?;
                    fixed_loaded = false;
                }
                let safe_in_end = input.len().saturating_sub(24);
                loop {
                    // Fast Path 1: `libdeflate`-style 2-level 32-bit packed branchless decoding + u128 wild copy!
                    if !in_prefix
                        && data.len() >= 32768
                        && br.pos < safe_in_end
                        && data.len() + 512 <= max_chunk_out
                    {
                        if data.capacity() - data.len() < 512 {
                            let grow = data.len().min(32 * 1024 * 1024).max(65536);
                            data.reserve(grow);
                        }
                        let mut out_len = data.len();
                        let out_limit = (data.capacity().saturating_sub(300))
                            .min(max_chunk_out.saturating_sub(300));
                        let out_ptr = data.as_mut_ptr();
                        let lit_tbl = lit_tbl_obj.table.as_ptr();
                        let dist_tbl = dist_tbl_obj.table.as_ptr();
                        let mut hit_eob = false;

                        while br.pos < safe_in_end && out_len < out_limit {
                            unsafe {
                                br.refill_unchecked();
                                let mut e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                if (e as i32) < 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    *out_ptr.add(out_len) = (e >> 8) as u8;
                                    out_len += 1;

                                    e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        *out_ptr.add(out_len) = (e >> 8) as u8;
                                        out_len += 1;

                                        e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                        if (e as i32) < 0 {
                                            let bl = e & 0x1F;
                                            br.buf >>= bl;
                                            br.bits -= bl;
                                            *out_ptr.add(out_len) = (e >> 8) as u8;
                                            out_len += 1;

                                            e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                            if (e as i32) < 0 {
                                                let bl = e & 0x1F;
                                                br.buf >>= bl;
                                                br.bits -= bl;
                                                *out_ptr.add(out_len) = (e >> 8) as u8;
                                                out_len += 1;
                                                continue;
                                            }
                                        }
                                    }
                                    if br.bits < 48 {
                                        br.refill_unchecked();
                                    }
                                }
                                if (e & LIT_FLAG_SUB) != 0 {
                                    let sub_off = ((e >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (e & 0xF)) - 1;
                                    e = *lit_tbl.add(sub_off + (((br.buf >> LIT_BITS) as usize) & sub_mask));
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        *out_ptr.add(out_len) = (e >> 8) as u8;
                                        out_len += 1;
                                        continue;
                                    }
                                }
                                if (e & LIT_FLAG_EOB) != 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    hit_eob = true;
                                    break;
                                }
                                if e == 0 {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: invalid litlen symbol".into()));
                                }
                                let bl = e & 0x1F;
                                let lex = (e >> 8) & 0xF;
                                br.buf >>= bl;
                                let length = (e >> 16) as usize
                                    + (br.buf & ((1u64 << lex) - 1)) as usize;
                                br.buf >>= lex;
                                br.bits -= bl + lex;

                                let mut de = *dist_tbl.add((br.buf as usize) & DIST_MASK);
                                if (de as i32) < 0 {
                                    let sub_off = ((de >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (de & 0xF)) - 1;
                                    de = *dist_tbl.add(sub_off + (((br.buf >> DIST_BITS) as usize) & sub_mask));
                                }
                                if de == 0 {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dbl = de & 0xF;
                                let dex = (de >> 8) & 0xF;
                                br.buf >>= dbl;
                                let dist = (de >> 16) as usize
                                    + (br.buf & ((1u64 << dex) - 1)) as usize;
                                br.buf >>= dex;
                                br.bits -= dbl + dex;
                                if dist == 0 || dist > out_len {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }

                                let src_p = out_ptr.add(out_len - dist);
                                let dst_p = out_ptr.add(out_len);
                                if dist >= 16 {
                                    let w0 = (src_p as *const u128).read_unaligned();
                                    (dst_p as *mut u128).write_unaligned(w0);
                                    if length > 16 {
                                        let mut copied = 16usize;
                                        while copied < length {
                                            let w = (src_p.add(copied) as *const u128).read_unaligned();
                                            (dst_p.add(copied) as *mut u128).write_unaligned(w);
                                            copied += 16;
                                        }
                                    }
                                } else if dist >= 8 {
                                    let w0 = (src_p as *const u64).read_unaligned();
                                    (dst_p as *mut u64).write_unaligned(w0);
                                    if length > 8 {
                                        let mut copied = 8usize;
                                        while copied < length {
                                            let w = (src_p.add(copied) as *const u64).read_unaligned();
                                            (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                            copied += 8;
                                        }
                                    }
                                } else if dist == 1 {
                                    let b = *src_p;
                                    let w = u128::from_ne_bytes([b; 16]);
                                    (dst_p as *mut u128).write_unaligned(w);
                                    if length > 16 {
                                        std::ptr::write_bytes(dst_p.add(16), b, length - 16);
                                    }
                                } else {
                                    for k in 0..length {
                                        *dst_p.add(k) = *src_p.add(k);
                                    }
                                }
                                out_len += length;
                            }
                        }
                        unsafe { data.set_len(out_len); }
                        if hit_eob {
                            break;
                        }
                        continue;
                    }

                    // Fast Path 2: O(1) 64-bit block-mask speculative path (`~800 MB/s`, matches Fast Path 1 when blocks are clean!).
                    if in_prefix
                        && data.len() >= 32768
                        && br.pos < safe_in_end
                        && data.len() + 512 <= max_chunk_out
                        && data.len() < (u32::MAX as usize - 512)
                    {
                        if unres_live == 0 || data.len() >= last_unresolved + 32768 {
                            in_prefix = false;
                            continue;
                        }
                        if data.capacity() - data.len() < 512 {
                            let grow = data.len().min(32 * 1024 * 1024).max(65536);
                            data.reserve(grow);
                        }
                        let mut out_len = data.len();
                        let out_limit = (data.capacity().saturating_sub(300))
                            .min(max_chunk_out.saturating_sub(300))
                            .min(u32::MAX as usize - 300);
                        let out_ptr = data.as_mut_ptr();
                        let ring_ptr = unres_ring.as_mut_ptr();
                        let lit_tbl = lit_tbl_obj.table.as_ptr();
                        let dist_tbl = dist_tbl_obj.table.as_ptr();
                        let mut hit_eob = false;

                        while br.pos < safe_in_end && out_len < out_limit {
                            if unres_live == 0 || out_len >= last_unresolved + 32768 {
                                in_prefix = false;
                                break;
                            }
                            unsafe {
                                br.refill_unchecked();
                                let mut e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                if (e as i32) < 0 {
                                    // Macro-like inline clear: 1 cycle when 512B block has no unresolved bytes!
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    *out_ptr.add(out_len) = (e >> 8) as u8;
                                    let w0 = out_len & 32767;
                                    let b0 = w0 >> 9;
                                    if (unres_blk_mask & (1u64 << b0)) != 0 {
                                        let sl = ring_ptr.add(w0);
                                        if *sl != 0 {
                                            *sl = 0;
                                            blk_cnt[b0] -= 1;
                                            unres_live -= 1;
                                            if blk_cnt[b0] == 0 {
                                                unres_blk_mask &= !(1u64 << b0);
                                            }
                                        }
                                    }
                                    out_len += 1;

                                    e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        *out_ptr.add(out_len) = (e >> 8) as u8;
                                        let w1 = out_len & 32767;
                                        let b1 = w1 >> 9;
                                        if (unres_blk_mask & (1u64 << b1)) != 0 {
                                            let sl = ring_ptr.add(w1);
                                            if *sl != 0 {
                                                *sl = 0;
                                                blk_cnt[b1] -= 1;
                                                unres_live -= 1;
                                                if blk_cnt[b1] == 0 {
                                                    unres_blk_mask &= !(1u64 << b1);
                                                }
                                            }
                                        }
                                        out_len += 1;

                                        e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                        if (e as i32) < 0 {
                                            let bl = e & 0x1F;
                                            br.buf >>= bl;
                                            br.bits -= bl;
                                            *out_ptr.add(out_len) = (e >> 8) as u8;
                                            let w2 = out_len & 32767;
                                            let b2 = w2 >> 9;
                                            if (unres_blk_mask & (1u64 << b2)) != 0 {
                                                let sl = ring_ptr.add(w2);
                                                if *sl != 0 {
                                                    *sl = 0;
                                                    blk_cnt[b2] -= 1;
                                                    unres_live -= 1;
                                                    if blk_cnt[b2] == 0 {
                                                        unres_blk_mask &= !(1u64 << b2);
                                                    }
                                                }
                                            }
                                            out_len += 1;
                                            continue;
                                        }
                                    }
                                    if br.bits < 48 {
                                        br.refill_unchecked();
                                    }
                                }
                                if (e & LIT_FLAG_SUB) != 0 {
                                    let sub_off = ((e >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (e & 0xF)) - 1;
                                    e = *lit_tbl.add(sub_off + (((br.buf >> LIT_BITS) as usize) & sub_mask));
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        *out_ptr.add(out_len) = (e >> 8) as u8;
                                        let w0 = out_len & 32767;
                                        let b0 = w0 >> 9;
                                        if (unres_blk_mask & (1u64 << b0)) != 0 {
                                            let sl = ring_ptr.add(w0);
                                            if *sl != 0 {
                                                *sl = 0;
                                                blk_cnt[b0] -= 1;
                                                unres_live -= 1;
                                                if blk_cnt[b0] == 0 {
                                                    unres_blk_mask &= !(1u64 << b0);
                                                }
                                            }
                                        }
                                        out_len += 1;
                                        continue;
                                    }
                                }
                                if (e & LIT_FLAG_EOB) != 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    hit_eob = true;
                                    break;
                                }
                                if e == 0 {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: invalid litlen symbol".into()));
                                }
                                let bl = e & 0x1F;
                                let lex = (e >> 8) & 0xF;
                                br.buf >>= bl;
                                let length = (e >> 16) as usize
                                    + (br.buf & ((1u64 << lex) - 1)) as usize;
                                br.buf >>= lex;
                                br.bits -= bl + lex;

                                let mut de = *dist_tbl.add((br.buf as usize) & DIST_MASK);
                                if (de as i32) < 0 {
                                    let sub_off = ((de >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (de & 0xF)) - 1;
                                    de = *dist_tbl.add(sub_off + (((br.buf >> DIST_BITS) as usize) & sub_mask));
                                }
                                if de == 0 {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dbl = de & 0xF;
                                let dex = (de >> 8) & 0xF;
                                br.buf >>= dbl;
                                let dist = (de >> 16) as usize
                                    + (br.buf & ((1u64 << dex) - 1)) as usize;
                                br.buf >>= dex;
                                br.bits -= dbl + dex;
                                if dist == 0 || dist > 32768 {
                                    data.set_len(out_len);
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }
                                let src_base = out_len - dist;
                                let sr = src_base & 32767;
                                let dr = out_len & 32767;
                                // O(1) register check: since length <= 258 < 512, src & dst each span at most 2 blocks!
                                let sb0 = sr >> 9;
                                let sb1 = ((sr + length - 1) & 32767) >> 9;
                                let db0 = dr >> 9;
                                let db1 = ((dr + length - 1) & 32767) >> 9;
                                let touch_mask = (1u64 << sb0) | (1u64 << sb1) | (1u64 << db0) | (1u64 << db1);
                                if (unres_blk_mask & touch_mask) == 0 {
                                    let src_p = out_ptr.add(src_base);
                                    let dst_p = out_ptr.add(out_len);
                                    if dist >= 16 {
                                        let w0 = (src_p as *const u128).read_unaligned();
                                        (dst_p as *mut u128).write_unaligned(w0);
                                        if length > 16 {
                                            let mut copied = 16usize;
                                            while copied < length {
                                                let w = (src_p.add(copied) as *const u128).read_unaligned();
                                                (dst_p.add(copied) as *mut u128).write_unaligned(w);
                                                copied += 16;
                                            }
                                        }
                                    } else if dist >= 8 {
                                        let w0 = (src_p as *const u64).read_unaligned();
                                        (dst_p as *mut u64).write_unaligned(w0);
                                        if length > 8 {
                                            let mut copied = 8usize;
                                            while copied < length {
                                                let w = (src_p.add(copied) as *const u64).read_unaligned();
                                                (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                                copied += 8;
                                            }
                                        }
                                    } else if dist == 1 {
                                        let b = *src_p;
                                        let w = u128::from_ne_bytes([b; 16]);
                                        (dst_p as *mut u128).write_unaligned(w);
                                        if length > 16 {
                                            std::ptr::write_bytes(dst_p.add(16), b, length - 16);
                                        }
                                    } else {
                                        for k in 0..length {
                                            *dst_p.add(k) = *src_p.add(k);
                                        }
                                    }
                                    out_len += length;
                                    continue;
                                }
                                for k in 0..length {
                                    let sp = src_base + k;
                                    let dp = out_len + k;
                                    *out_ptr.add(dp) = *out_ptr.add(sp);
                                    let u = *ring_ptr.add(sp & 32767);
                                    let dw = dp & 32767;
                                    let db = dw >> 9;
                                    let dst_slot = ring_ptr.add(dw);
                                    let old = *dst_slot;
                                    *dst_slot = u;
                                    if old != 0 && u == 0 {
                                        blk_cnt[db] -= 1;
                                        unres_live -= 1;
                                        if blk_cnt[db] == 0 {
                                            unres_blk_mask &= !(1u64 << db);
                                        }
                                    } else if old == 0 && u != 0 {
                                        blk_cnt[db] += 1;
                                        unres_live += 1;
                                        unres_blk_mask |= 1u64 << db;
                                    }
                                    if u != 0 {
                                        patches.push((dp as u32, u & 0x7fff));
                                        last_unresolved = dp + 1;
                                    }
                                }
                                out_len += length;
                            }
                        }
                        unsafe { data.set_len(out_len); }
                        if hit_eob {
                            break;
                        }
                        continue;
                    }

                    // Exact safe path (first 32 KB of chunk or final 24 input bytes)
                    match lit_tbl_obj.decode_safe(&mut br)? {
                        SafeLitSym::Literal(b) => {
                            if data.len() >= max_chunk_out {
                                return Err(PdfError::Limit("flate: output limit exceeded".into()));
                            }
                            let p = data.len();
                            data.push(b);
                            if in_prefix {
                                let w = p & 32767;
                                let blk = w >> 9;
                                if (unres_blk_mask & (1u64 << blk)) != 0 && unres_ring[w] != 0 {
                                    unres_ring[w] = 0;
                                    blk_cnt[blk] -= 1;
                                    unres_live -= 1;
                                    if blk_cnt[blk] == 0 {
                                        unres_blk_mask &= !(1u64 << blk);
                                    }
                                }
                                if (unres_live == 0 && data.len() >= 32768)
                                    || data.len() >= last_unresolved + 32768
                                {
                                    in_prefix = false;
                                }
                            }
                        }
                        SafeLitSym::Eob => break,
                        SafeLitSym::Length(length) => {
                            let dist = dist_tbl_obj.decode_safe(&mut br)?;
                            if dist == 0 || dist > 32768 {
                                return Err(PdfError::Syntax("flate: distance out of range".into()));
                            }
                            if data.len().saturating_add(length) > max_chunk_out {
                                return Err(PdfError::Limit("flate: output limit exceeded".into()));
                            }
                            if in_prefix {
                                for _ in 0..length {
                                    let cur = data.len();
                                    let dw = cur & 32767;
                                    let db = dw >> 9;
                                    let old = unres_ring[dw];
                                    let u = if dist <= cur {
                                        let sp = cur - dist;
                                        let b = data[sp];
                                        data.push(b);
                                        let v = unres_ring[sp & 32767];
                                        if v != 0 {
                                            if cur > u32::MAX as usize {
                                                return Err(PdfError::Limit("flate: chunk offset overflow".into()));
                                            }
                                            patches.push((cur as u32, v & 0x7fff));
                                            last_unresolved = cur + 1;
                                        }
                                        v
                                    } else {
                                        if !has_pre_window {
                                            return Err(PdfError::Syntax(
                                                "flate: distance out of range".into(),
                                            ));
                                        }
                                        let pre_idx = (32768 - (dist - cur)) as u16;
                                        data.push(0);
                                        patches.push((cur as u32, pre_idx));
                                        last_unresolved = cur + 1;
                                        0x8000 | pre_idx
                                    };
                                    unres_ring[dw] = u;
                                    if old != 0 && u == 0 {
                                        blk_cnt[db] -= 1;
                                        unres_live -= 1;
                                        if blk_cnt[db] == 0 {
                                            unres_blk_mask &= !(1u64 << db);
                                        }
                                    } else if old == 0 && u != 0 {
                                        blk_cnt[db] += 1;
                                        unres_live += 1;
                                        unres_blk_mask |= 1u64 << db;
                                    }
                                }
                                if (unres_live == 0 && data.len() >= 32768)
                                    || data.len() >= last_unresolved + 32768
                                {
                                    in_prefix = false;
                                }
                            } else {
                                if dist > data.len() {
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }
                                let start = data.len() - dist;
                                if dist == 1 {
                                    let b = data[start];
                                    data.resize(data.len() + length, b);
                                } else if dist >= length {
                                    data.extend_from_within(start..start + length);
                                } else {
                                    let mut rem = length;
                                    let mut src = start;
                                    while rem > 0 {
                                        let avail = data.len() - src;
                                        let take = rem.min(avail);
                                        data.extend_from_within(src..src + take);
                                        rem -= take;
                                        src += take;
                                        if src >= data.len() {
                                            src = data.len() - dist;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => return Err(PdfError::Syntax("flate: reserved block type 3".into())),
        }

        if bfinal != 0 {
            return Ok(SpecChunk {
                data,
                patches,
                end_bit: br.bit_pos(),
                hit_stop: false,
                hit_bfinal: true,
            });
        }
    }
}

/// Update 32 KB sliding history window `win` (stored right-aligned at `[32768 - win_len .. 32768]`) with `slice`.
fn push_window(win: &mut [u8; 32768], win_len: &mut usize, slice: &[u8]) {
    let n = slice.len();
    if n == 0 {
        return;
    }
    if n >= 32768 {
        win.copy_from_slice(&slice[n - 32768..]);
        *win_len = 32768;
    } else {
        win.copy_within(n..32768, 0);
        win[32768 - n..32768].copy_from_slice(slice);
        *win_len = (*win_len + n).min(32768);
    }
}

/// Serial continuation from an exact `start_bit` with an existing 32 KB `win`, stopping at `stop_bit` or `bfinal`.
fn decode_serial_with_window(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    win: &[u8; 32768],
    win_len: usize,
    max_out: usize,
) -> Result<(Vec<u8>, usize, bool, bool)> {
    let mut br = BitReader::at_bit(input, start_bit);
    let mut out = Vec::with_capacity(65536);
    let mut fixed_tables: Option<(HuffTable, HuffTable)> = None;

    loop {
        let bp = br.bit_pos();
        if bp == stop_bit {
            return Ok((out, bp, true, false));
        }
        if bp > stop_bit {
            return Ok((out, bp, false, false));
        }
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if len as u16 != !nlen {
                    return Err(PdfError::Syntax("flate: stored block length mismatch".into()));
                }
                br.read_aligned_bytes(len, &mut out, max_out)?;
            }
            1 | 2 => {
                let (lit_ref, dist_ref);
                let dyn_tables;
                if btype == 1 {
                    let ft = fixed_tables.get_or_insert_with(build_fixed_tables);
                    lit_ref = &ft.0;
                    dist_ref = &ft.1;
                } else {
                    dyn_tables = read_dynamic_tables(&mut br)?;
                    lit_ref = &dyn_tables.0;
                    dist_ref = &dyn_tables.1;
                }
                loop {
                    let sym = lit_ref.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err(PdfError::Syntax("flate: invalid length symbol".into()));
                        }
                        let length =
                            LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let dsym = dist_ref.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                        }
                        let dist = DIST_BASE[dsym] as usize
                            + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() + win_len {
                            return Err(PdfError::Syntax("flate: distance out of range".into()));
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }
                        if dist <= out.len() {
                            let start = out.len() - dist;
                            if dist == 1 {
                                let b = out[start];
                                out.resize(out.len() + length, b);
                            } else if dist >= length {
                                out.extend_from_within(start..start + length);
                            } else {
                                let mut rem = length;
                                let mut src = start;
                                while rem > 0 {
                                    let avail = out.len() - src;
                                    let take = rem.min(avail);
                                    out.extend_from_within(src..src + take);
                                    rem -= take;
                                    src += take;
                                    if src >= out.len() {
                                        src = out.len() - dist;
                                    }
                                }
                            }
                        } else {
                            for _ in 0..length {
                                let b = if dist <= out.len() {
                                    out[out.len() - dist]
                                } else {
                                    win[32768 - (dist - out.len())]
                                };
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err(PdfError::Syntax("flate: reserved block type 3".into())),
        }
        if bfinal != 0 {
            return Ok((out, br.bit_pos(), false, true));
        }
    }
}

/// Multi-core work-stealing speculative RFC 1951 Deflate decompressor (accelerates `abismo`, `helipuerto`, `ovillo`!).
/// Uses 3× oversubscribed chunks dynamically scheduled on `crate::pool` to eliminate P-core/E-core stragglers!
fn inflate_raw_parallel(input: &[u8], max_out: usize, n_threads: usize) -> Result<Vec<u8>> {
    let chunks = inflate_raw_parallel_chunks(input, max_out, n_threads)?;
    if chunks.len() == 1 {
        return Ok(chunks.into_iter().next().unwrap_or_default());
    }
    let total_len: usize = chunks.iter().map(|c| c.len()).sum();
    let mut out = Vec::with_capacity(total_len);
    unsafe {
        out.set_len(total_len);
    }
    let mut offs = Vec::with_capacity(chunks.len());
    let mut cur = 0usize;
    for c in &chunks {
        offs.push(cur);
        cur += c.len();
    }
    if total_len >= 4 * 1024 * 1024 && chunks.len() >= 2 {
        let out_ptr = out.as_mut_ptr() as usize;
        let chunks_ref = &chunks;
        let offs_ref = &offs;
        crate::pool::parallel_for(chunks.len(), |i| {
            let src = &chunks_ref[i];
            let off = offs_ref[i];
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (out_ptr as *mut u8).add(off), src.len());
            }
        });
    } else {
        for (c, &off) in chunks.iter().zip(offs.iter()) {
            out[off..off + c.len()].copy_from_slice(c);
        }
    }
    Ok(out)
}

struct InplaceSpecChunk {
    /// Backing `Vec<u8>` holding either final `u8` (`already_u8 == true`) or `(32768 + out_symbols)`
    /// `u16` entries at byte offset `0..2*(32768 + out_symbols)` (`already_u8 == false`).
    raw: Vec<u8>,
    out_symbols: usize,
    /// True if `raw[0..out_symbols]` is already final `u8` (possibly with a short unresolved
    /// prefix stored in `unresolved_prefix` after early speculative-to-u8 convergence!).
    already_u8: bool,
    /// When `already_u8 == true`, optional short prefix of speculative `u16` symbols (`0..len`)
    /// that must be resolved against the previous chunk's 32 KB window into `raw[0..len]`.
    unresolved_prefix: Vec<u16>,
    end_bit: usize,
    hit_stop: bool,
    hit_bfinal: bool,
}

/// Zero-copy, zero-realloc, in-place-resolvable branchless `u16` speculative Deflate chunk decoder!
/// Stores `u16` symbols inside a pre-sized `Vec<u8>` (`byte_cap = 2 * (est_syms + 32768 + 512)`) so
/// Stage 3 compacts `u16 -> u8` IN-PLACE directly into `raw[0..out_symbols]` via 8-way NEON `xtn`,
/// eliminating `~467 MB` of `Vec<u8>` page faults AND `~924 MB` of prefix copies!
fn decode_chunk_speculative_inplace(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    max_chunk_out: usize,
) -> Result<InplaceSpecChunk> {
    decode_chunk_speculative_inplace_into(input, start_bit, stop_bit, max_chunk_out, Vec::new())
}

fn decode_chunk_speculative_inplace_into(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    max_chunk_out: usize,
    mut raw: Vec<u8>,
) -> Result<InplaceSpecChunk> {
    let mut br = BitReader::at_bit(input, start_bit);
    let est_syms = if stop_bit < usize::MAX && stop_bit > start_bit {
        (((stop_bit - start_bit) / 8) * 6).clamp(256 * 1024, 48 * 1024 * 1024)
    } else {
        4 * 1024 * 1024
    };
    // Pre-reserve 2× `u8` capacity (reused across all waves via `buf_pool`!) to avoid Wave 0 realloc+memcpy
    raw.clear();
    let need_cap = (est_syms.saturating_mul(2) + 65536).clamp(256 * 1024, 32 * 1024 * 1024);
    if raw.capacity() < need_cap {
        raw.reserve(need_cap - raw.capacity());
    }
    // Pre-fill 32 KB pre-window sentinel `[0x8000 | 0 .. 0x8000 | 32767]` at byte offset `0..65536`
    let mut sym_len = 32768usize;
    unsafe {
        raw.set_len(65536);
        let p = raw.as_mut_ptr() as *mut u16;
        for j in 0..32768usize {
            p.add(j).write_unaligned((0x8000 | j) as u16);
        }
    }

    let mut lit_tbl_obj = PackedLitTable::new();
    let mut dist_tbl_obj = PackedDistTable::new();
    let mut fixed_loaded = false;
    let max_spec_total = max_chunk_out.saturating_add(32768);
    // Exponential backoff for convergence checks: check at 64 KB, 128 KB, 256 KB, 512 KB, 1 MB...
    // Eliminates scanning 64 KB every 48 KB on chunks with long-distance repeated echoes!
    let mut check_step = 65536usize;
    let mut next_check = 65536usize;
    // Cap speculative `u16` unconverged output at 32 MB (16M symbols) per chunk (`A2-CRIT-04`):
    // if a run-length bomb never converges (e.g. `dist = 1` across 1 GB), bail out of parallel
    // speculation so the caller cleanly finishes via exact 1×-RSS serial inflate!
    let max_unconverged_syms = max_chunk_out.min(16 * 1024 * 1024).saturating_add(32768);

    loop {
        let bp = br.bit_pos();
        if bp == stop_bit {
            unsafe { raw.set_len(sym_len * 2); }
            return Ok(InplaceSpecChunk {
                raw,
                out_symbols: sym_len - 32768,
                already_u8: false,
                unresolved_prefix: Vec::new(),
                end_bit: bp,
                hit_stop: true,
                hit_bfinal: false,
            });
        }
        if bp > stop_bit {
            unsafe { raw.set_len(sym_len * 2); }
            return Ok(InplaceSpecChunk {
                raw,
                out_symbols: sym_len - 32768,
                already_u8: false,
                unresolved_prefix: Vec::new(),
                end_bit: bp,
                hit_stop: false,
                hit_bfinal: false,
            });
        }

        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if len as u16 != !nlen {
                    return Err(PdfError::Syntax("flate: stored block length mismatch".into()));
                }
                if sym_len.saturating_add(len) > max_spec_total {
                    return Err(PdfError::Limit("flate: output limit exceeded".into()));
                }
                let mut tmp = Vec::with_capacity(len);
                br.read_aligned_bytes(len, &mut tmp, max_chunk_out)?;
                let need_bytes = (sym_len + tmp.len() + 512) * 2;
                if raw.capacity() < need_bytes {
                    raw.reserve(need_bytes - raw.len());
                }
                unsafe {
                    let p = (raw.as_mut_ptr() as *mut u16).add(sym_len);
                    for (j, b) in tmp.into_iter().enumerate() {
                        p.add(j).write_unaligned(b as u16);
                    }
                    sym_len += len;
                    raw.set_len(sym_len * 2);
                }
            }
            1 | 2 => {
                if btype == 1 {
                    if !fixed_loaded {
                        build_fixed_packed_tables(&mut lit_tbl_obj, &mut dist_tbl_obj);
                        fixed_loaded = true;
                    }
                } else {
                    read_dynamic_packed_tables(&mut br, &mut lit_tbl_obj, &mut dist_tbl_obj)?;
                    fixed_loaded = false;
                }
                let safe_in_end = input.len().saturating_sub(24);
                loop {
                    if br.pos < safe_in_end && sym_len + 512 <= max_spec_total {
                        let sym_cap = raw.capacity() / 2;
                        if sym_cap - sym_len < 512 {
                            let grow_syms = (sym_len - 32768).min(16 * 1024 * 1024).max(65536);
                            raw.reserve(grow_syms * 2);
                        }
                        let mut out_len = sym_len;
                        // Run uninterrupted until `next_check` (exponentially backed off) or capacity limit!
                        let out_limit = next_check
                            .max(sym_len + 65536)
                            .min((raw.capacity() / 2).saturating_sub(300))
                            .min(max_spec_total.saturating_sub(300));
                        let out_ptr = raw.as_mut_ptr() as *mut u16;
                        let lit_tbl = lit_tbl_obj.table.as_ptr();
                        let dist_tbl = dist_tbl_obj.table.as_ptr();
                        let mut hit_eob = false;

                        while br.pos < safe_in_end && out_len < out_limit {
                            unsafe {
                                br.refill_unchecked();
                                let mut e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                if (e as i32) < 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    out_ptr.add(out_len).write_unaligned(((e >> 8) & 0xFF) as u16);
                                    out_len += 1;

                                    e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        out_ptr.add(out_len).write_unaligned(((e >> 8) & 0xFF) as u16);
                                        out_len += 1;

                                        e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                        if (e as i32) < 0 {
                                            let bl = e & 0x1F;
                                            br.buf >>= bl;
                                            br.bits -= bl;
                                            out_ptr.add(out_len).write_unaligned(((e >> 8) & 0xFF) as u16);
                                            out_len += 1;

                                            e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                            if (e as i32) < 0 {
                                                let bl = e & 0x1F;
                                                br.buf >>= bl;
                                                br.bits -= bl;
                                                out_ptr.add(out_len).write_unaligned(((e >> 8) & 0xFF) as u16);
                                                out_len += 1;
                                                continue;
                                            }
                                        }
                                    }
                                    if br.bits < 48 {
                                        br.refill_unchecked();
                                    }
                                }
                                if (e & LIT_FLAG_SUB) != 0 {
                                    let sub_off = ((e >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (e & 0xF)) - 1;
                                    e = *lit_tbl.add(sub_off + (((br.buf >> LIT_BITS) as usize) & sub_mask));
                                    if (e as i32) < 0 {
                                        let bl = e & 0x1F;
                                        br.buf >>= bl;
                                        br.bits -= bl;
                                        out_ptr.add(out_len).write_unaligned(((e >> 8) & 0xFF) as u16);
                                        out_len += 1;
                                        continue;
                                    }
                                }
                                if (e & LIT_FLAG_EOB) != 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    hit_eob = true;
                                    break;
                                }
                                if e == 0 {
                                    return Err(PdfError::Syntax("flate: invalid litlen symbol".into()));
                                }
                                let bl = e & 0x1F;
                                let lex = (e >> 8) & 0xF;
                                br.buf >>= bl;
                                let length = (e >> 16) as usize
                                    + (br.buf & ((1u64 << lex) - 1)) as usize;
                                br.buf >>= lex;
                                br.bits -= bl + lex;

                                let mut de = *dist_tbl.add((br.buf as usize) & DIST_MASK);
                                if (de as i32) < 0 {
                                    let sub_off = ((de >> 8) & 0xFFFF) as usize;
                                    let sub_mask = (1usize << (de & 0xF)) - 1;
                                    de = *dist_tbl.add(sub_off + (((br.buf >> DIST_BITS) as usize) & sub_mask));
                                }
                                if de == 0 {
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dbl = de & 0xF;
                                let dex = (de >> 8) & 0xF;
                                br.buf >>= dbl;
                                let dist = (de >> 16) as usize
                                    + (br.buf & ((1u64 << dex) - 1)) as usize;
                                br.buf >>= dex;
                                br.bits -= dbl + dex;
                                if dist == 0 || dist > 32768 {
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }

                                let src_p = out_ptr.add(out_len - dist);
                                let dst_p = out_ptr.add(out_len);
                                if dist >= 8 {
                                    let w0 = (src_p as *const u128).read_unaligned();
                                    (dst_p as *mut u128).write_unaligned(w0);
                                    if length > 8 {
                                        let mut copied = 8usize;
                                        while copied < length {
                                            let w = (src_p.add(copied) as *const u128).read_unaligned();
                                            (dst_p.add(copied) as *mut u128).write_unaligned(w);
                                            copied += 8;
                                        }
                                    }
                                } else if dist >= 4 {
                                    let w0 = (src_p as *const u64).read_unaligned();
                                    (dst_p as *mut u64).write_unaligned(w0);
                                    if length > 4 {
                                        let mut copied = 4usize;
                                        while copied < length {
                                            let w = (src_p.add(copied) as *const u64).read_unaligned();
                                            (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                            copied += 4;
                                        }
                                    }
                                } else if dist == 1 {
                                    let s = src_p.read_unaligned();
                                    let lo = s as u8;
                                    let hi = (s >> 8) as u8;
                                    let w = u128::from_ne_bytes([
                                        lo, hi, lo, hi, lo, hi, lo, hi,
                                        lo, hi, lo, hi, lo, hi, lo, hi,
                                    ]);
                                    (dst_p as *mut u128).write_unaligned(w);
                                    if length > 8 {
                                        let mut copied = 8usize;
                                        while copied < length {
                                            (dst_p.add(copied) as *mut u128).write_unaligned(w);
                                            copied += 8;
                                        }
                                    }
                                } else {
                                    for k in 0..length {
                                        dst_p.add(k).write_unaligned(src_p.add(k).read_unaligned());
                                    }
                                }
                                out_len += length;
                            }
                        }
                        sym_len = out_len;
                        unsafe { raw.set_len(sym_len * 2); }
                        if hit_eob {
                            break;
                        }
                        // Mid-block Early-Convergence Speculative-to-u8 Handoff (with exponential backoff)!
                        if sym_len >= next_check {
                            let win_start = sym_len - 32768;
                            let mut acc = 0u128;
                            unsafe {
                                let tail_p = (raw.as_ptr() as *const u16).add(win_start);
                                let mut j = 0usize;
                                while j < 32768 {
                                    acc |= (tail_p.add(j) as *const u128).read_unaligned();
                                    j += 8;
                                }
                            }
                            if (acc & 0x8000_8000_8000_8000_8000_8000_8000_8000u128) != 0
                                && sym_len > max_unconverged_syms
                            {
                                return Err(PdfError::Limit("flate: speculative chunk unconverged".into()));
                            }
                            if (acc & 0x8000_8000_8000_8000_8000_8000_8000_8000u128) == 0 {
                                let mut last_u = win_start;
                                unsafe {
                                    let u16_p = raw.as_ptr() as *const u16;
                                    while last_u > 32768 && u16_p.add(last_u - 1).read_unaligned() < 256 {
                                        last_u -= 1;
                                    }
                                }
                                let prefix_len = last_u - 32768;
                                let mut unresolved_prefix = Vec::with_capacity(prefix_len);
                                let out_u8_len = sym_len - 32768;
                                unsafe {
                                    let u16_p = raw.as_ptr() as *const u16;
                                    for j in 0..prefix_len {
                                        unresolved_prefix.push(u16_p.add(32768 + j).read_unaligned());
                                    }
                                    let dst_p = raw.as_mut_ptr();
                                    for j in 0..(sym_len - last_u) {
                                        *dst_p.add(prefix_len + j) = u16_p.add(last_u + j).read_unaligned() as u8;
                                    }
                                    raw.set_len(out_u8_len);
                                }
                                // Finish current Huffman block directly in `u8` at full `~840 MB/s`!
                                decode_huffman_block_u8(
                                    &mut br,
                                    &lit_tbl_obj,
                                    &dist_tbl_obj,
                                    input,
                                    0,
                                    max_chunk_out,
                                    &mut raw,
                                )?;
                                if bfinal != 0 {
                                    let out_symbols = raw.len();
                                    return Ok(InplaceSpecChunk {
                                        raw,
                                        out_symbols,
                                        already_u8: true,
                                        unresolved_prefix,
                                        end_bit: br.bit_pos(),
                                        hit_stop: false,
                                        hit_bfinal: true,
                                    });
                                }
                                let (final_raw, end_bit, hit_stop, hit_bfinal) = decode_chunk_known_u8_core(
                                    input,
                                    br.bit_pos(),
                                    stop_bit,
                                    None,
                                    max_chunk_out,
                                    raw,
                                    true,
                                )?;
                                let out_symbols = final_raw.len();
                                return Ok(InplaceSpecChunk {
                                    raw: final_raw,
                                    out_symbols,
                                    already_u8: true,
                                    unresolved_prefix,
                                    end_bit,
                                    hit_stop,
                                    hit_bfinal,
                                });
                            } else {
                                check_step = (check_step * 2).min(4 * 1024 * 1024);
                                next_check = sym_len + check_step;
                            }
                        }
                        continue;
                    }

                    // Exact safe tail (final 24 input bytes)
                    match lit_tbl_obj.decode_safe(&mut br)? {
                        SafeLitSym::Literal(b) => {
                            if sym_len >= max_spec_total {
                                return Err(PdfError::Limit("flate: output limit exceeded".into()));
                            }
                            if (sym_len + 1) * 2 > raw.capacity() {
                                raw.reserve(65536);
                            }
                            unsafe {
                                (raw.as_mut_ptr() as *mut u16).add(sym_len).write_unaligned(b as u16);
                                sym_len += 1;
                                raw.set_len(sym_len * 2);
                            }
                        }
                        SafeLitSym::Eob => break,
                        SafeLitSym::Length(length) => {
                            let dist = dist_tbl_obj.decode_safe(&mut br)?;
                            if dist == 0 || dist > 32768 {
                                return Err(PdfError::Syntax("flate: distance out of range".into()));
                            }
                            if sym_len.saturating_add(length) > max_spec_total {
                                return Err(PdfError::Limit("flate: output limit exceeded".into()));
                            }
                            if (sym_len + length) * 2 > raw.capacity() {
                                raw.reserve((length + 4096) * 2);
                            }
                            unsafe {
                                let p = raw.as_mut_ptr() as *mut u16;
                                for _ in 0..length {
                                    let v = p.add(sym_len - dist).read_unaligned();
                                    p.add(sym_len).write_unaligned(v);
                                    sym_len += 1;
                                }
                                raw.set_len(sym_len * 2);
                            }
                        }
                    }
                }
            }
            _ => return Err(PdfError::Syntax("flate: invalid block type 3".into())),
        }

        if bfinal != 0 {
            unsafe { raw.set_len(sym_len * 2); }
            return Ok(InplaceSpecChunk {
                raw,
                out_symbols: sym_len - 32768,
                already_u8: false,
                unresolved_prefix: Vec::new(),
                end_bit: br.bit_pos(),
                hit_stop: false,
                hit_bfinal: true,
            });
        }

        // Early-Convergence Speculative-to-u8 Handoff (3 µs exact `u128` check at block boundary!):
        // Once the trailing 32 KB window has ZERO symbols with bit 15 set (`>= 0x8000`),
        // NO future LZ77 back-reference (max dist 32,768) can ever reference the unknown pre-window!
        // Save only the tiny unresolved prefix (`32768..last_u`), compact `last_u..sym_len` to `u8`,
        // and decode the remaining ~98% of the chunk directly at full `~840 MB/s` `u8` speed!
        if sym_len >= next_check {
            let win_start = sym_len - 32768;
            let mut acc = 0u128;
            unsafe {
                let tail_p = (raw.as_ptr() as *const u16).add(win_start);
                let mut j = 0usize;
                while j < 32768 {
                    acc |= (tail_p.add(j) as *const u128).read_unaligned();
                    j += 8;
                }
            }
            if (acc & 0x8000_8000_8000_8000_8000_8000_8000_8000u128) == 0 {
                // Find exact last unresolved symbol index `< win_start`
                let mut last_u = win_start;
                unsafe {
                    let u16_p = raw.as_ptr() as *const u16;
                    while last_u > 32768 && u16_p.add(last_u - 1).read_unaligned() < 256 {
                        last_u -= 1;
                    }
                }
                let prefix_len = last_u - 32768;
                let mut unresolved_prefix = Vec::with_capacity(prefix_len);
                let out_u8_len = sym_len - 32768;
                unsafe {
                    let u16_p = raw.as_ptr() as *const u16;
                    for j in 0..prefix_len {
                        unresolved_prefix.push(u16_p.add(32768 + j).read_unaligned());
                    }
                    let dst_p = raw.as_mut_ptr();
                    // Strict non-overlap proof: `prefix_len + j < 2 * (last_u + j)` since `last_u >= 32768`.
                    for j in 0..(sym_len - last_u) {
                        *dst_p.add(prefix_len + j) = u16_p.add(last_u + j).read_unaligned() as u8;
                    }
                    raw.set_len(out_u8_len);
                }
                let (final_raw, end_bit, hit_stop, hit_bfinal) = decode_chunk_known_u8_core(
                    input,
                    br.bit_pos(),
                    stop_bit,
                    None,
                    max_chunk_out,
                    raw,
                    true,
                )?;
                let out_symbols = final_raw.len();
                return Ok(InplaceSpecChunk {
                    raw: final_raw,
                    out_symbols,
                    already_u8: true,
                    unresolved_prefix,
                    end_bit,
                    hit_stop,
                    hit_bfinal,
                });
            } else {
                check_step = (check_step * 2).min(4 * 1024 * 1024);
                next_check = sym_len + check_step;
            }
        }
    }
}

fn decode_huffman_block_u8(
    br: &mut BitReader<'_>,
    lit_tbl_obj: &PackedLitTable,
    dist_tbl_obj: &PackedDistTable,
    input: &[u8],
    prefix: usize,
    max_total: usize,
    data: &mut Vec<u8>,
) -> Result<()> {
    let safe_in_end = input.len().saturating_sub(24);
    loop {
        if br.pos < safe_in_end && data.len() + 512 <= max_total {
            if data.capacity() - data.len() < 512 {
                let grow = data
                    .len()
                    .saturating_sub(prefix)
                    .max(input.len().saturating_mul(4))
                    .clamp(1024, 16 * 1024 * 1024);
                data.reserve(grow);
            }
            let mut out_len = data.len();
            let out_limit = (data.capacity().saturating_sub(300))
                .min(max_total.saturating_sub(300));
            let out_ptr = data.as_mut_ptr();
            let lit_tbl = lit_tbl_obj.table.as_ptr();
            let dist_tbl = dist_tbl_obj.table.as_ptr();
            let mut hit_eob = false;
            while br.pos < safe_in_end && out_len < out_limit {
                unsafe {
                    br.refill_unchecked();
                    let mut e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                    if (e as i32) < 0 {
                        let bl = e & 0x1F;
                        br.buf >>= bl;
                        br.bits -= bl;
                        *out_ptr.add(out_len) = (e >> 8) as u8;
                        out_len += 1;
                        e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                        if (e as i32) < 0 {
                            let bl = e & 0x1F;
                            br.buf >>= bl;
                            br.bits -= bl;
                            *out_ptr.add(out_len) = (e >> 8) as u8;
                            out_len += 1;
                            e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                            if (e as i32) < 0 {
                                let bl = e & 0x1F;
                                br.buf >>= bl;
                                br.bits -= bl;
                                *out_ptr.add(out_len) = (e >> 8) as u8;
                                out_len += 1;
                                e = *lit_tbl.add((br.buf as usize) & LIT_MASK);
                                if (e as i32) < 0 {
                                    let bl = e & 0x1F;
                                    br.buf >>= bl;
                                    br.bits -= bl;
                                    *out_ptr.add(out_len) = (e >> 8) as u8;
                                    out_len += 1;
                                    continue;
                                }
                            }
                        }
                        br.refill_unchecked();
                    }
                    if (e & LIT_FLAG_SUB) != 0 {
                        let sub_off = ((e >> 8) & 0xFFFF) as usize;
                        let sub_mask = (1usize << (e & 0xF)) - 1;
                        e = *lit_tbl.add(sub_off + (((br.buf >> LIT_BITS) as usize) & sub_mask));
                        if (e as i32) < 0 {
                            let bl = e & 0x1F;
                            br.buf >>= bl;
                            br.bits -= bl;
                            *out_ptr.add(out_len) = (e >> 8) as u8;
                            out_len += 1;
                            continue;
                        }
                    }
                    if (e & LIT_FLAG_EOB) != 0 {
                        let bl = e & 0x1F;
                        br.buf >>= bl;
                        br.bits -= bl;
                        hit_eob = true;
                        break;
                    }
                    if e == 0 {
                        data.set_len(out_len);
                        return Err(PdfError::Syntax("flate: invalid litlen symbol".into()));
                    }
                    let bl = e & 0x1F;
                    let lex = (e >> 8) & 0xF;
                    br.buf >>= bl;
                    let length = (e >> 16) as usize
                        + (br.buf & ((1u64 << lex) - 1)) as usize;
                    br.buf >>= lex;
                    br.bits -= bl + lex;
                    let mut de = *dist_tbl.add((br.buf as usize) & DIST_MASK);
                    if (de as i32) < 0 {
                        let sub_off = ((de >> 8) & 0xFFFF) as usize;
                        let sub_mask = (1usize << (de & 0xF)) - 1;
                        de = *dist_tbl.add(sub_off + (((br.buf >> DIST_BITS) as usize) & sub_mask));
                    }
                    if de == 0 {
                        data.set_len(out_len);
                        return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                    }
                    let dbl = de & 0xF;
                    let dex = (de >> 8) & 0xF;
                    br.buf >>= dbl;
                    let dist = (de >> 16) as usize
                        + (br.buf & ((1u64 << dex) - 1)) as usize;
                    br.buf >>= dex;
                    br.bits -= dbl + dex;
                    if dist == 0 || dist > out_len {
                        data.set_len(out_len);
                        return Err(PdfError::Syntax("flate: distance out of range".into()));
                    }
                    let src_p = out_ptr.add(out_len - dist);
                    let dst_p = out_ptr.add(out_len);
                    if dist >= 16 {
                        let w0 = (src_p as *const u128).read_unaligned();
                        (dst_p as *mut u128).write_unaligned(w0);
                        if length > 16 {
                            let mut copied = 16usize;
                            while copied < length {
                                let w = (src_p.add(copied) as *const u128).read_unaligned();
                                (dst_p.add(copied) as *mut u128).write_unaligned(w);
                                copied += 16;
                            }
                        }
                    } else if dist >= 8 {
                        let w0 = (src_p as *const u64).read_unaligned();
                        (dst_p as *mut u64).write_unaligned(w0);
                        if length > 8 {
                            let mut copied = 8usize;
                            while copied < length {
                                let w = (src_p.add(copied) as *const u64).read_unaligned();
                                (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                copied += 8;
                            }
                        }
                    } else if dist == 1 {
                        let b = *src_p;
                        let w = u128::from_ne_bytes([b; 16]);
                        (dst_p as *mut u128).write_unaligned(w);
                        if length > 16 {
                            std::ptr::write_bytes(dst_p.add(16), b, length - 16);
                        }
                    } else {
                        for k in 0..length {
                            *dst_p.add(k) = *src_p.add(k);
                        }
                    }
                    out_len += length;
                }
            }
            unsafe { data.set_len(out_len); }
            if hit_eob {
                break;
            }
            continue;
        }
        match lit_tbl_obj.decode_safe(br)? {
            SafeLitSym::Literal(b) => {
                if data.len() >= max_total {
                    return Err(PdfError::Limit("flate: output limit exceeded".into()));
                }
                data.push(b);
            }
            SafeLitSym::Eob => break,
            SafeLitSym::Length(length) => {
                let dist = dist_tbl_obj.decode_safe(br)?;
                if dist == 0 || dist > data.len() {
                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                }
                if data.len().saturating_add(length) > max_total {
                    return Err(PdfError::Limit("flate: output limit exceeded".into()));
                }
                let start = data.len() - dist;
                if dist == 1 {
                    let b = data[start];
                    data.resize(data.len() + length, b);
                } else if dist >= length {
                    data.extend_from_within(start..start + length);
                } else {
                    for _ in 0..length {
                        let b = data[data.len() - dist];
                        data.push(b);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fast pure-`u8` Deflate chunk decoder when the exact 32 KB entry window is ALREADY known!
/// Runs at full `~840 MB/s` per P-core with ZERO speculative overhead!
fn decode_chunk_known_u8(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    entry_win: Option<&[u8; 32768]>,
    max_chunk_out: usize,
) -> Result<(Vec<u8>, usize, bool, bool)> {
    decode_chunk_known_u8_into(input, start_bit, stop_bit, entry_win, max_chunk_out, Vec::new())
}

fn decode_chunk_known_u8_into(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    entry_win: Option<&[u8; 32768]>,
    max_chunk_out: usize,
    data: Vec<u8>,
) -> Result<(Vec<u8>, usize, bool, bool)> {
    decode_chunk_known_u8_core(input, start_bit, stop_bit, entry_win, max_chunk_out, data, false)
}

fn decode_chunk_known_u8_core(
    input: &[u8],
    start_bit: usize,
    stop_bit: usize,
    entry_win: Option<&[u8; 32768]>,
    max_chunk_out: usize,
    mut data: Vec<u8>,
    append_existing: bool,
) -> Result<(Vec<u8>, usize, bool, bool)> {
    let mut br = BitReader::at_bit(input, start_bit);
    let prefix = if !append_existing && entry_win.is_some() { 32768usize } else { 0usize };
    let est = if stop_bit < usize::MAX && stop_bit > start_bit {
        (((stop_bit - start_bit) / 8) * 6).clamp(256 * 1024, 48 * 1024 * 1024)
    } else {
        4 * 1024 * 1024
    };
    if !append_existing {
        data.clear();
        let need_cap = est + prefix + 512;
        if data.capacity() < need_cap {
            data.reserve(need_cap - data.capacity());
        }
        if let Some(w) = entry_win {
            data.extend_from_slice(w);
        }
    } else {
        let need_cap = data.len() + est + 512;
        if data.capacity() < need_cap {
            data.reserve(need_cap - data.capacity());
        }
    }
    let max_total = max_chunk_out.saturating_add(prefix);
    let mut lit_tbl_obj = PackedLitTable::new();
    let mut dist_tbl_obj = PackedDistTable::new();
    let mut fixed_loaded = false;

    loop {
        let bp = br.bit_pos();
        if bp == stop_bit {
            if prefix > 0 {
                data.drain(..prefix);
            }
            return Ok((data, bp, true, false));
        }
        if bp > stop_bit {
            if prefix > 0 {
                data.drain(..prefix);
            }
            return Ok((data, bp, false, false));
        }
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if len as u16 != !nlen {
                    return Err(PdfError::Syntax("flate: stored block length mismatch".into()));
                }
                br.read_aligned_bytes(len, &mut data, max_total)?;
            }
            1 | 2 => {
                if btype == 1 {
                    if !fixed_loaded {
                        build_fixed_packed_tables(&mut lit_tbl_obj, &mut dist_tbl_obj);
                        fixed_loaded = true;
                    }
                } else {
                    read_dynamic_packed_tables(&mut br, &mut lit_tbl_obj, &mut dist_tbl_obj)?;
                    fixed_loaded = false;
                }
                decode_huffman_block_u8(
                    &mut br,
                    &lit_tbl_obj,
                    &dist_tbl_obj,
                    input,
                    prefix,
                    max_total,
                    &mut data,
                )?;
            }
            _ => return Err(PdfError::Syntax("flate: invalid block type 3".into())),
        }
        if bfinal != 0 {
            if prefix > 0 {
                data.drain(..prefix);
            }
            return Ok((data, br.bit_pos(), false, true));
        }
    }
}

/// Multi-core zero-copy IN-PLACE speculative RFC 1951 Deflate decompressor returning zero-copy chunks!
/// Runs ALL chunks in a single work-stealing `parallel_for`; Stage 3 compacts `u16 -> u8` IN-PLACE
/// directly inside each chunk's pre-sized `Vec<u8>` via 8-way NEON `xtn` (zero second allocation!).
fn inflate_raw_parallel_chunks(input: &[u8], max_out: usize, n_threads: usize) -> Result<Vec<Vec<u8>>> {
    let total_bits = input.len() * 8;
    // Optimal work-stealing chunk count (`~3.6x` cores -> 36 chunks on 8P+2E balances dec speed vs tail!)
    let target_chunks = if n_threads >= 6 { n_threads * 4 - 4 } else { n_threads * 2 };
    let max_by_size = (input.len() / (1536 * 1024)).max(n_threads.min((input.len() / 131_072).max(1)));
    let n_chunks = target_chunks.min(max_by_size);
    if n_chunks < 2 {
        let v = inflate_raw_serial(input, max_out)?;
        return Ok(if v.is_empty() { Vec::new() } else { vec![v] });
    }
    let chunk_bits = total_bits / n_chunks;

    // Stage 1: Find genuine dynamic Huffman block boundaries in parallel
    let sync_bits: Vec<std::sync::atomic::AtomicUsize> = (0..n_chunks)
        .map(|i| std::sync::atomic::AtomicUsize::new(if i == 0 { 0 } else { usize::MAX }))
        .collect();
    crate::pool::parallel_for(n_chunks - 1, |idx| {
        let t = idx + 1;
        let start = t * chunk_bits;
        let end = (start + (chunk_bits / 2).min(4_000_000)).min(total_bits);
        if let Some(sb) = find_deflate_sync(input, start, end) {
            sync_bits[t].store(sb, std::sync::atomic::Ordering::Relaxed);
        }
    });

    let mut active_starts: Vec<usize> = vec![0];
    for sb_atom in sync_bits.iter().skip(1) {
        let sb = sb_atom.load(std::sync::atomic::Ordering::Relaxed);
        if sb != usize::MAX && sb > active_starts.last().copied().unwrap_or(0) + 65536 {
            active_starts.push(sb);
        }
    }
    let k = active_starts.len();
    if k < 2 {
        let v = inflate_raw_serial(input, max_out)?;
        return Ok(if v.is_empty() { Vec::new() } else { vec![v] });
    }

    // Stage 2: Decode ALL `k` chunks in a single dynamic work-stealing `parallel_for`
    // with a shared atomic byte budget so total peak RSS across all chunks stays bounded (`A2-CRIT-04`)!
    let per_chunk_cap = (max_out / k.max(1)).saturating_mul(3).max(8 * 1024 * 1024).min(max_out);
    let shared_syms = std::sync::atomic::AtomicUsize::new(0);
    let budget_tripped = std::sync::atomic::AtomicBool::new(false);
    let slots: Vec<std::sync::Mutex<Option<Result<InplaceSpecChunk>>>> =
        (0..k).map(|_| std::sync::Mutex::new(None)).collect();
    let starts_ref = &active_starts;
    let shared_ref = &shared_syms;
    let tripped_ref = &budget_tripped;
    crate::pool::parallel_for(k, |ci| {
        if tripped_ref.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let st = starts_ref[ci];
        let sp = if ci + 1 < k { starts_ref[ci + 1] } else { usize::MAX };
        let res = if ci == 0 {
            decode_chunk_known_u8(input, st, sp, None, per_chunk_cap).map(|(raw, end_bit, hit_stop, hit_bfinal)| {
                let out_symbols = raw.len();
                InplaceSpecChunk {
                    raw,
                    out_symbols,
                    already_u8: true,
                    unresolved_prefix: Vec::new(),
                    end_bit,
                    hit_stop,
                    hit_bfinal,
                }
            })
        } else {
            decode_chunk_speculative_inplace(input, st, sp, per_chunk_cap)
        };
        match &res {
            Ok(sc) => {
                // Count actual allocated bytes (u16 unconverged counts 2x!) against `max_out`
                let alloc_est = if sc.already_u8 { sc.out_symbols } else { sc.out_symbols.saturating_mul(2) };
                let prev = shared_ref.fetch_add(alloc_est, std::sync::atomic::Ordering::Relaxed);
                if prev.saturating_add(alloc_est) > max_out.saturating_add(64 * 1024 * 1024) {
                    tripped_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
            Err(PdfError::Limit(_)) => {
                tripped_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Err(_) => {
                // Speculative false sync point: let Stage 3 do local serial catch-up without aborting all chunks!
            }
        }
        *slots[ci].lock().unwrap() = Some(res);
    });
    if budget_tripped.load(std::sync::atomic::Ordering::Relaxed) {
        drop(slots);
        let v = inflate_raw_serial(input, max_out)?;
        return Ok(if v.is_empty() { Vec::new() } else { vec![v] });
    }

    // Stage 3: Stitch exact 32 KB windows sequentially (~0.1 ms!) and resolve IN-PLACE in parallel!
    let mut win = [0u8; 32768];
    let mut win_len = 0usize;
    let mut prev_end_bit = 0usize;
    let mut prev_hit_stop = true;
    let mut prev_hit_bfinal = false;
    let mut total_len = 0usize;
    let mut out_chunks: Vec<Vec<u8>> = Vec::with_capacity(k + 1);
    let mut to_resolve: Vec<(usize, usize, [u8; 32768])> = Vec::with_capacity(k);

    for (ci, slot) in slots.into_iter().enumerate() {
        if prev_hit_bfinal {
            break;
        }
        if prev_hit_stop {
            if let Some(Ok(mut sc)) = slot.into_inner().unwrap() {
                let n_syms = sc.out_symbols;
                total_len += n_syms;
                if total_len > max_out {
                    return Err(PdfError::Limit("flate: output limit exceeded".into()));
                }
                if sc.already_u8 {
                    if !sc.unresolved_prefix.is_empty() {
                        let p_len = sc.unresolved_prefix.len().min(sc.raw.len());
                        for (d, &v) in sc.raw[..p_len].iter_mut().zip(&sc.unresolved_prefix) {
                            *d = if v < 256 { v as u8 } else { win[(v & 0x7fff) as usize] };
                        }
                    }
                    push_window(&mut win, &mut win_len, &sc.raw);
                    out_chunks.push(sc.raw);
                } else {
                    let entry_win = win;
                    let u16_base = sc.raw.as_ptr() as *const u16;
                    if n_syms >= 32768 {
                        let tail_p = unsafe { u16_base.add(n_syms) };
                        let mut next_win = [0u8; 32768];
                        for j in 0..32768usize {
                            let v = unsafe { tail_p.add(j).read_unaligned() };
                            next_win[j] = if v < 256 { v as u8 } else { entry_win[(v & 0x7fff) as usize] };
                        }
                        win = next_win;
                        win_len = 32768;
                    } else if n_syms > 0 {
                        let sp = unsafe { u16_base.add(32768) };
                        let mut small = Vec::with_capacity(n_syms);
                        for j in 0..n_syms {
                            let v = unsafe { sp.add(j).read_unaligned() };
                            small.push(if v < 256 { v as u8 } else { entry_win[(v & 0x7fff) as usize] });
                        }
                        push_window(&mut win, &mut win_len, &small);
                        out_chunks.push(small);
                        prev_end_bit = sc.end_bit;
                        prev_hit_stop = sc.hit_stop;
                        prev_hit_bfinal = sc.hit_bfinal;
                        continue;
                    }
                    let slot_idx = out_chunks.len();
                    out_chunks.push(sc.raw);
                    to_resolve.push((slot_idx, n_syms, entry_win));
                }
                prev_end_bit = sc.end_bit;
                prev_hit_stop = sc.hit_stop;
                prev_hit_bfinal = sc.hit_bfinal;
                continue;
            }
        }
        // Serial catch-up on rare sync miss
        let next_stop = if ci + 1 < k { active_starts[ci + 1] } else { usize::MAX };
        let (buf, eb, hs, hbf) = decode_serial_with_window(
            input,
            prev_end_bit,
            next_stop,
            &win,
            win_len,
            max_out.saturating_sub(total_len),
        )?;
        total_len += buf.len();
        push_window(&mut win, &mut win_len, &buf);
        out_chunks.push(buf);
        prev_end_bit = eb;
        prev_hit_stop = hs;
        prev_hit_bfinal = hbf;
    }

    // Compact `u16 -> u8` IN-PLACE in parallel via a per-thread reusable 64 KB direct LUT!
    // `lut[0..256] = 0..=255` (literals, 84.5% of hits -> 4 cache lines) and `lut[32768..65536] = ew`
    // (32 KB window, active working set = 32.25 KB -> 100% L1D resident!).
    // ZERO ALU ops, ZERO masks, ZERO branches: 2 instructions/byte (`ldrh` + `ldrb`) on ALL platforms!
    if !to_resolve.is_empty() {
        let mut ptrs: Vec<usize> = Vec::with_capacity(to_resolve.len());
        for &(slot_idx, _, _) in &to_resolve {
            ptrs.push(out_chunks[slot_idx].as_mut_ptr() as usize);
        }
        let tr_ref = &to_resolve;
        let ptrs_ref = &ptrs;
        crate::pool::parallel_for(to_resolve.len(), |ri| {
            let (_, n_syms, ref ew) = tr_ref[ri];
            let base = ptrs_ref[ri] as *mut u8;
            let sp = unsafe { (base as *const u16).add(32768) };
            let dp = base;
            thread_local! {
                static RESOLVE_LUT: std::cell::RefCell<Box<[u8]>> = std::cell::RefCell::new({
                    let mut b = vec![0u8; 65536].into_boxed_slice();
                    for j in 0..256usize {
                        b[j] = j as u8;
                    }
                    b
                });
            }
            RESOLVE_LUT.with(|cell| {
                let mut lut = cell.borrow_mut();
                lut[32768..65536].copy_from_slice(ew);
                let lp = lut.as_ptr();
                let mut i = 0usize;
                unsafe {
                    while i + 8 <= n_syms {
                        let out8 = [
                            *lp.add(sp.add(i).read_unaligned() as usize),
                            *lp.add(sp.add(i + 1).read_unaligned() as usize),
                            *lp.add(sp.add(i + 2).read_unaligned() as usize),
                            *lp.add(sp.add(i + 3).read_unaligned() as usize),
                            *lp.add(sp.add(i + 4).read_unaligned() as usize),
                            *lp.add(sp.add(i + 5).read_unaligned() as usize),
                            *lp.add(sp.add(i + 6).read_unaligned() as usize),
                            *lp.add(sp.add(i + 7).read_unaligned() as usize),
                        ];
                        (dp.add(i) as *mut [u8; 8]).write_unaligned(out8);
                        i += 8;
                    }
                    while i < n_syms {
                        *dp.add(i) = *lp.add(sp.add(i).read_unaligned() as usize);
                        i += 1;
                    }
                }
            });
        });
        for &(slot_idx, n_syms, _) in &to_resolve {
            unsafe { out_chunks[slot_idx].set_len(n_syms); }
        }
    }

    if !prev_hit_bfinal {
        let (buf, _, _, _) = decode_serial_with_window(
            input,
            prev_end_bit,
            usize::MAX,
            &win,
            win_len,
            max_out.saturating_sub(total_len),
        )?;
        if !buf.is_empty() {
            out_chunks.push(buf);
        }
    }

    out_chunks.retain(|c| !c.is_empty());
    Ok(out_chunks)
}

/// A wave of chunks being inflated speculatively in the background while the resolved current wave
/// is interpreted (`on_wave`), filling every serial section and E-core barrier tail with useful work.
struct SpecWave<'p> {
    job: Option<crate::pool::Fork<'p>>,
    #[allow(dead_code, clippy::type_complexity)]
    run: Box<Box<dyn Fn(usize) + Sync + 'p>>,
    #[allow(clippy::type_complexity)]
    slots: std::sync::Arc<Vec<std::sync::Mutex<Option<Result<InplaceSpecChunk>>>>>,
    w_start: usize,
}

impl<'p> SpecWave<'p> {
    #[allow(clippy::too_many_arguments)]
    fn start(
        payload: &'p [u8],
        starts: &'p [usize],
        total_bits: usize,
        w_start: usize,
        w_end: usize,
        known_first: bool,
        first_win: Option<[u8; 32768]>,
        max_out: usize,
        mut popped_desc: Vec<Vec<u8>>,
    ) -> Self {
        let k = starts.len();
        let b_len = w_end - w_start;
        let mut order: Vec<usize> = (0..b_len).collect();
        let bits_of = |ci: usize| {
            if ci + 1 < k { starts[ci + 1] } else { total_bits }.saturating_sub(starts[ci])
        };
        order.sort_unstable_by(|&a, &b| bits_of(w_start + b).cmp(&bits_of(w_start + a)));

        // Match largest recycled buffers (`~15 MB` `u16`) to largest `j >= 1` chunks, and smallest
        // buffer (`~7.5 MB` `u8`) to `j == 0` when `known_first` is true!
        let mut assigned_bufs: Vec<Vec<u8>> = (0..b_len).map(|_| Vec::new()).collect();
        let small_buf_for_first = if known_first && b_len > 1 {
            popped_desc.pop()
        } else {
            None
        };
        let mut pop_iter = popped_desc.into_iter();
        for &j in &order {
            if j == 0 && small_buf_for_first.is_some() {
                continue;
            }
            if let Some(b) = pop_iter.next() {
                assigned_bufs[j] = b;
            }
        }
        if let Some(sb) = small_buf_for_first {
            assigned_bufs[0] = sb;
        }

        let in_bufs: Vec<std::sync::Mutex<Vec<u8>>> =
            assigned_bufs.into_iter().map(std::sync::Mutex::new).collect();
        let slots: std::sync::Arc<Vec<std::sync::Mutex<Option<Result<InplaceSpecChunk>>>>> =
            std::sync::Arc::new((0..b_len).map(|_| std::sync::Mutex::new(None)).collect());
        let slots_in = slots.clone();
        let run: Box<Box<dyn Fn(usize) + Sync + 'p>> = Box::new(Box::new(move |oi: usize| {
            let j = order[oi];
            let ci = w_start + j;
            let st = starts[ci];
            let sp = if ci + 1 < k { starts[ci + 1] } else { usize::MAX };
            let buf = std::mem::take(&mut *in_bufs[j].lock().unwrap());
            let res = if j == 0 && known_first {
                decode_chunk_known_u8_into(payload, st, sp, first_win.as_ref(), max_out, buf).map(
                    |(raw, end_bit, hit_stop, hit_bfinal)| {
                        let out_symbols = raw.len();
                        InplaceSpecChunk {
                            raw,
                            out_symbols,
                            already_u8: true,
                            unresolved_prefix: Vec::new(),
                            end_bit,
                            hit_stop,
                            hit_bfinal,
                        }
                    },
                )
            } else {
                decode_chunk_speculative_inplace_into(payload, st, sp, max_out, buf)
            };
            *slots_in[j].lock().unwrap() = Some(res);
        }));
        let f: &'p Box<dyn Fn(usize) + Sync + 'p> =
            unsafe { &*(&*run as *const Box<dyn Fn(usize) + Sync + 'p>) };
        let job = Some(crate::pool::fork(b_len, f));
        Self {
            job,
            run,
            slots,
            w_start,
        }
    }

    #[allow(clippy::type_complexity)]
    fn finish(self) -> Vec<std::sync::Mutex<Option<Result<InplaceSpecChunk>>>> {
        let SpecWave { job, run, slots, .. } = self;
        drop(job);
        drop(run);
        match std::sync::Arc::try_unwrap(slots) {
            Ok(v) => v,
            Err(shared) => shared
                .iter()
                .map(|m| std::sync::Mutex::new(m.lock().unwrap().take()))
                .collect(),
        }
    }
}

/// Bounded-RAM Wave-Pipelined Parallel Zlib Decompressor!
/// Decodes giant streams (e.g. 122 MB -> 515 MB) in balanced waves (`wave_n = 18` chunks on 10 cores)
/// reusing a fixed pool of `Vec<u8>` buffers (~250 MB peak instead of 1.22 GB!), eliminating kernel
/// zero-page faults on Waves 1..N, keeping resolved `u8` chunks warm in L2/SLC for immediate execution,
/// and running Chunk 0 of EVERY wave as pure-`u8` (zero `u16` overhead) using the previous wave's 32 KB window!
pub fn inflate_zlib_wave_pooled<F>(
    input: &[u8],
    max_out: usize,
    mut on_wave: F,
) -> Result<()>
where
    F: FnMut(&mut Vec<Vec<u8>>, &mut Vec<Vec<u8>>, bool) -> Result<()>,
{
    let mut start = 0;
    while start < input.len() && matches!(input[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let s = &input[start..];
    let payload = if s.len() >= 2 {
        let cmf = s[0];
        let flg = s[1];
        let cm = cmf & 0x0f;
        let cinfo = cmf >> 4;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && cinfo <= 7 && check % 31 == 0 {
            let mut hdr = 2usize;
            if (flg & 0x20) != 0 {
                hdr += 4;
            }
            if hdr <= s.len() { &s[hdr..] } else { s }
        } else {
            s
        }
    } else {
        s
    };

    #[cfg(feature = "trace")]
    let _trace_whole = crate::trace::Phase::new("wave: whole stream");
    let n_threads = crate::pool::num_threads();
    if payload.len() < 1024 * 1024 || n_threads < 2 {
        let mut cks = inflate_zlib_chunks(input, max_out)?;
        let mut recycle = Vec::new();
        return on_wave(&mut cks, &mut recycle, true);
    }

    let total_bits = payload.len() * 8;
    // Scale wave width to stream size: `n_threads` for 1-8 MB streams (`obj 13` in `abismo`),
    // `2 * n_threads` for giant streams (`obj 15`) so peak RSS stays lean (~120 MB) with LPT balance!
    let wave_n = if payload.len() < 8 * 1024 * 1024 {
        n_threads.clamp(4, 12)
    } else {
        (n_threads * 2).clamp(16, 24)
    };
    let n_waves = ((payload.len() / (750 * 1024)) / wave_n).clamp(1, 8);
    let total_chunks = (n_waves * wave_n).max(wave_n);
    let chunk_bits = total_bits / total_chunks;

    // Stage 1: Find ALL dynamic Huffman block sync points ONCE in parallel (~3 ms for 71 chunks!)
    let sync_bits: Vec<std::sync::atomic::AtomicUsize> = (0..total_chunks)
        .map(|i| std::sync::atomic::AtomicUsize::new(if i == 0 { 0 } else { usize::MAX }))
        .collect();
    #[cfg(feature = "trace")]
    let trace_sync = crate::trace::Phase::new("wave: find sync points");
    crate::pool::parallel_for(total_chunks - 1, |idx| {
        let t = idx + 1;
        let st = t * chunk_bits;
        let en = (st + (chunk_bits / 2).min(4_000_000)).min(total_bits);
        if let Some(sb) = find_deflate_sync(payload, st, en) {
            sync_bits[t].store(sb, std::sync::atomic::Ordering::Relaxed);
        }
    });
    #[cfg(feature = "trace")]
    drop(trace_sync);
    let mut active_starts: Vec<usize> = vec![0];
    for sb_atom in sync_bits.iter().skip(1) {
        let sb = sb_atom.load(std::sync::atomic::Ordering::Relaxed);
        if sb != usize::MAX && sb > active_starts.last().copied().unwrap_or(0) + 65536 {
            active_starts.push(sb);
        }
    }
    let k = active_starts.len();
    if k < 2 {
        let v = inflate_raw_serial(payload, max_out)?;
        let mut cks = if v.is_empty() { Vec::new() } else { vec![v] };
        let mut recycle = Vec::new();
        return on_wave(&mut cks, &mut recycle, true);
    }

    // Reusable chunk buffer pool across all waves (holds 2 waves of buffers for zero-fault pipelining!)
    let mut buf_pool: Vec<Vec<u8>> = Vec::with_capacity(wave_n * 2 + 8);
    let mut recycle_bin: Vec<Vec<u8>> = Vec::with_capacity(wave_n);
    let mut win = [0u8; 32768];
    let mut win_len = 0usize;
    let mut prev_end_bit = 0usize;
    let mut prev_hit_stop = true;
    let mut prev_hit_bfinal = false;
    let mut total_len = 0usize;

    let mut pending: Option<SpecWave<'_>> = None;
    let mut w_start = 0usize;
    while w_start < k && !prev_hit_bfinal {
        let w_end = (w_start + wave_n).min(k);
        let b_len = w_end - w_start;

        #[cfg(feature = "trace")]
        let trace_spec = crate::trace::Phase::new("wave: speculative inflate (wait)");
        let wave = match pending.take() {
            Some(wv) if wv.w_start == w_start => wv,
            _ => {
                let known_first = prev_hit_stop && (w_start == 0 || win_len == 32768);
                buf_pool.sort_unstable_by_key(|v| v.capacity());
                let bufs: Vec<Vec<u8>> =
                    (0..b_len).map(|_| buf_pool.pop().unwrap_or_default()).collect();
                SpecWave::start(
                    payload,
                    &active_starts,
                    total_bits,
                    w_start,
                    w_end,
                    known_first,
                    if w_start > 0 && known_first { Some(win) } else { None },
                    max_out,
                    bufs,
                )
            }
        };
        let slots = wave.finish();
        #[cfg(feature = "trace")]
        drop(trace_spec);
        #[cfg(feature = "trace")]
        let trace_chain = crate::trace::Phase::new("wave: window chain (serial)");

        let mut wave_chunks: Vec<Vec<u8>> = Vec::with_capacity(b_len + 1);
        let mut to_resolve: Vec<(usize, usize, [u8; 32768])> = Vec::with_capacity(b_len);

        for (j, slot) in slots.into_iter().enumerate() {
            let ci = w_start + j;
            if prev_hit_bfinal {
                if let Some(Ok(sc)) = slot.into_inner().unwrap() {
                    if sc.raw.capacity() >= 65536 {
                        buf_pool.push(sc.raw);
                    }
                }
                continue;
            }
            if prev_hit_stop {
                if let Some(Ok(mut sc)) = slot.into_inner().unwrap() {
                    let n_syms = sc.out_symbols;
                    total_len += n_syms;
                    if total_len > max_out {
                        return Err(PdfError::Limit("flate: output limit exceeded".into()));
                    }
                    if sc.already_u8 {
                        if !sc.unresolved_prefix.is_empty() {
                            let p_len = sc.unresolved_prefix.len().min(sc.raw.len());
                            for (d, &v) in sc.raw[..p_len].iter_mut().zip(&sc.unresolved_prefix) {
                                *d = if v < 256 { v as u8 } else { win[(v & 0x7fff) as usize] };
                            }
                        }
                        push_window(&mut win, &mut win_len, &sc.raw);
                        wave_chunks.push(sc.raw);
                    } else {
                        let entry_win = win;
                        let u16_base = sc.raw.as_ptr() as *const u16;
                        if n_syms >= 32768 {
                            let tail_p = unsafe { u16_base.add(n_syms) };
                            let mut next_win = [0u8; 32768];
                            for idx in 0..32768usize {
                                let v = unsafe { tail_p.add(idx).read_unaligned() };
                                next_win[idx] =
                                    if v < 256 { v as u8 } else { entry_win[(v & 0x7fff) as usize] };
                            }
                            win = next_win;
                            win_len = 32768;
                            let slot_idx = wave_chunks.len();
                            wave_chunks.push(sc.raw);
                            to_resolve.push((slot_idx, n_syms, entry_win));
                        } else if n_syms > 0 {
                            let sp = unsafe { u16_base.add(32768) };
                            let mut small = Vec::with_capacity(n_syms);
                            for idx in 0..n_syms {
                                let v = unsafe { sp.add(idx).read_unaligned() };
                                small.push(
                                    if v < 256 { v as u8 } else { entry_win[(v & 0x7fff) as usize] },
                                );
                            }
                            push_window(&mut win, &mut win_len, &small);
                            if sc.raw.capacity() >= 65536 {
                                buf_pool.push(sc.raw);
                            }
                            wave_chunks.push(small);
                        } else if sc.raw.capacity() >= 65536 {
                            buf_pool.push(sc.raw);
                        }
                    }
                    prev_end_bit = sc.end_bit;
                    prev_hit_stop = sc.hit_stop;
                    prev_hit_bfinal = sc.hit_bfinal;
                    continue;
                }
            }
            // Serial catch-up on rare sync miss
            let next_stop = if ci + 1 < k { active_starts[ci + 1] } else { usize::MAX };
            let (buf, eb, hs, hbf) = decode_serial_with_window(
                payload,
                prev_end_bit,
                next_stop,
                &win,
                win_len,
                max_out.saturating_sub(total_len),
            )?;
            total_len += buf.len();
            push_window(&mut win, &mut win_len, &buf);
            wave_chunks.push(buf);
            prev_end_bit = eb;
            prev_hit_stop = hs;
            prev_hit_bfinal = hbf;
        }

        #[cfg(feature = "trace")]
        drop(trace_chain);
        #[cfg(feature = "trace")]
        let trace_res = crate::trace::Phase::new("wave: resolve u16 -> u8");
        // Resolve `u16 -> u8` IN-PLACE across all 10 undivided cores using LPT scheduling
        // (largest chunks first) and a per-thread reusable 64 KB LUT (zero heap allocations!).
        if !to_resolve.is_empty() {
            let mut ptrs: Vec<usize> = Vec::with_capacity(to_resolve.len());
            let mut order: Vec<usize> = (0..to_resolve.len()).collect();
            for &(slot_idx, _, _) in &to_resolve {
                ptrs.push(wave_chunks[slot_idx].as_mut_ptr() as usize);
            }
            order.sort_unstable_by(|&a, &b| to_resolve[b].1.cmp(&to_resolve[a].1));
            let tr_ref = &to_resolve;
            let ptrs_ref = &ptrs;
            let order_ref = &order;
            crate::pool::parallel_for(order.len(), |oi| {
                let ri = order_ref[oi];
                let (_, n_syms, ref ew) = tr_ref[ri];
                let base = ptrs_ref[ri] as *mut u8;
                let sp = unsafe { (base as *const u16).add(32768) };
                let dp = base;
                thread_local! {
                    static WAVE_RESOLVE_LUT: std::cell::RefCell<Box<[u8]>> = std::cell::RefCell::new({
                        let mut b = vec![0u8; 65536].into_boxed_slice();
                        for j in 0..256usize {
                            b[j] = j as u8;
                        }
                        b
                    });
                }
                WAVE_RESOLVE_LUT.with(|cell| {
                    let mut lut = cell.borrow_mut();
                    lut[32768..65536].copy_from_slice(&ew[..]);
                    let lp = lut.as_ptr();
                    let mut i = 0usize;
                    unsafe {
                        // Writing byte `i` never overtakes the symbols still to read (`65536 + 2 * i`).
                        while i + 8 <= n_syms {
                            let v = (sp.add(i) as *const [u16; 8]).read_unaligned();
                            let out8 = [
                                *lp.add(v[0] as usize),
                                *lp.add(v[1] as usize),
                                *lp.add(v[2] as usize),
                                *lp.add(v[3] as usize),
                                *lp.add(v[4] as usize),
                                *lp.add(v[5] as usize),
                                *lp.add(v[6] as usize),
                                *lp.add(v[7] as usize),
                            ];
                            (dp.add(i) as *mut [u8; 8]).write_unaligned(out8);
                            i += 8;
                        }
                        while i < n_syms {
                            *dp.add(i) = *lp.add(sp.add(i).read_unaligned() as usize);
                            i += 1;
                        }
                    }
                });
            });
            for &(slot_idx, n_syms, _) in &to_resolve {
                unsafe { wave_chunks[slot_idx].set_len(n_syms); }
            }
        }

        let is_last_wave = w_end >= k || prev_hit_bfinal;
        if is_last_wave && !prev_hit_bfinal {
            let (buf, _, _, _) = decode_serial_with_window(
                payload,
                prev_end_bit,
                usize::MAX,
                &win,
                win_len,
                max_out.saturating_sub(total_len),
            )?;
            total_len += buf.len();
            if !buf.is_empty() {
                wave_chunks.push(buf);
            }
            prev_hit_bfinal = true;
        }

        #[cfg(feature = "trace")]
        drop(trace_res);
        // Launch speculative inflate of Wave `w + 1` AFTER `resolve u16 -> u8` completes on all 10
        // undivided cores: LIFO `pool.jobs` ensures `on_wave`'s parallel batches take top priority
        // while every serial merge/composite section and E-core barrier tail drains `SpecWave`!
        if !is_last_wave {
            let next_end = (w_end + wave_n).min(k);
            let known_first = prev_hit_stop && win_len == 32768;
            buf_pool.sort_unstable_by_key(|v| v.capacity());
            let bufs: Vec<Vec<u8>> = (0..next_end - w_end)
                .map(|_| buf_pool.pop().unwrap_or_default())
                .collect();
            pending = Some(SpecWave::start(
                payload,
                &active_starts,
                total_bits,
                w_end,
                next_end,
                known_first,
                if known_first { Some(win) } else { None },
                max_out,
                bufs,
            ));
        }
        {
            #[cfg(feature = "trace")]
            let _trace_exec = crate::trace::Phase::new("wave: consumer (interpret)");
            on_wave(&mut wave_chunks, &mut recycle_bin, is_last_wave)?;
        }

        // Recycle all returned buffers back into `buf_pool` (preserving heap allocations for next wave!)
        for v in wave_chunks.drain(..).chain(recycle_bin.drain(..)) {
            if v.capacity() >= 256 * 1024 && buf_pool.len() < wave_n * 2 + 8 {
                buf_pool.push(v);
            }
        }
        w_start = w_end;
    }

    Ok(())
}

/// Batched 10-core parallel streaming RFC 1951 Deflate (crushes `gigapixel`'s 2.2 GB stream in ~2.5s with < 900 MB RAM!).
fn inflate_raw_streaming_parallel<F>(
    payload: &[u8],
    n_threads: usize,
    max_out: u64,
    mut on_chunk: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    let total_bits = payload.len() * 8;
    // Target ~2 MB compressed per segment (keeps peak RSS bounded ~150-350 MB even at 20:1 PNG-predicted ratios!)
    let target_seg_bytes = 2 * 1024 * 1024;
    let total_segs = (payload.len() / target_seg_bytes).max(n_threads);
    let seg_bits = total_bits / total_segs;

    let mut win = [0u8; 32768];
    let mut win_len = 0usize;
    let mut cur_bit = 0usize;
    let mut finished = false;
    let mut seg_idx = 0usize;
    let mut total_emitted = 0u64;

    while !finished && seg_idx < total_segs {
        let batch_n = n_threads.min(total_segs - seg_idx);
        // Find sync points for batch segments 1..batch_n (plus optional stop_bit after batch!)
        let is_last_batch = seg_idx + batch_n >= total_segs;
        let find_cnt = if is_last_batch {
            batch_n.saturating_sub(1)
        } else {
            batch_n
        };

        let mut raw_syncs = vec![None::<usize>; find_cnt];
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(find_cnt);
            for j in 0..find_cnt {
                let approx = (seg_idx + j + 1) * seg_bits;
                let start = approx.max(cur_bit + 65536);
                let end = (start + (seg_bits / 2).min(4_000_000)).min(total_bits);
                handles.push((j, s.spawn(move || {
                    if start < end { find_deflate_sync(payload, start, end) } else { None }
                })));
            }
            for (j, h) in handles {
                raw_syncs[j] = h.join().ok().flatten();
            }
        });

        let mut starts = vec![cur_bit];
        for sb in raw_syncs.into_iter().flatten() {
            if sb > starts.last().copied().unwrap_or(0) + 65536 {
                starts.push(sb);
            }
        }
        let next_batch_stop = if !is_last_batch && starts.len() > 1 {
            starts.pop().unwrap_or(usize::MAX)
        } else {
            usize::MAX
        };
        let k = starts.len();

        // Decode all `k` segments in this batch in parallel!
        let rem_budget = max_out.saturating_sub(total_emitted);
        let per_seg_cap = (rem_budget.min(512 * 1024 * 1024) as usize).max(1);
        let mut results: Vec<Result<SpecChunk>> = Vec::with_capacity(k);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(k);
            for i in 0..k {
                let st = starts[i];
                let sp = if i + 1 < k { starts[i + 1] } else { next_batch_stop };
                let has_pre = i > 0 || cur_bit > 0;
                handles.push(s.spawn(move || {
                    decode_chunk_speculative(payload, st, sp, has_pre, per_seg_cap)
                }));
            }
            for h in handles {
                results.push(
                    h.join()
                        .unwrap_or_else(|_| Err(PdfError::Syntax("flate: streaming worker panicked".into()))),
                );
            }
        });

        // Stitch batch in exact sequential order, resolve 32 KB prefixes, emit directly to `on_chunk`, and drop!
        let mut prev_hit_stop = true;
        let mut prev_end_bit = cur_bit;
        for (i, res) in results.into_iter().enumerate() {
            if finished {
                break;
            }
            if prev_hit_stop {
                if let Ok(mut sc) = res {
                    if !sc.patches.is_empty() {
                        for &(pos, wi) in &sc.patches {
                            sc.data[pos as usize] = win[wi as usize];
                        }
                    }
                    if !sc.data.is_empty() {
                        total_emitted = total_emitted.saturating_add(sc.data.len() as u64);
                        if total_emitted > max_out {
                            return Err(PdfError::Limit("flate: streaming output exceeds limit".into()));
                        }
                        push_window(&mut win, &mut win_len, &sc.data);
                        on_chunk(&sc.data)?;
                    }
                    prev_end_bit = sc.end_bit;
                    prev_hit_stop = sc.hit_stop;
                    finished = sc.hit_bfinal;
                    continue;
                }
            }
            // Serial catchup to next boundary
            let target_stop = if i + 1 < k { starts[i + 1] } else { next_batch_stop };
            let serial_cap = max_out.saturating_sub(total_emitted).min(512 * 1024 * 1024) as usize;
            let (buf, eb, hs, hbf) = decode_serial_with_window(
                payload,
                prev_end_bit,
                target_stop,
                &win,
                win_len,
                serial_cap,
            )?;
            if !buf.is_empty() {
                total_emitted = total_emitted.saturating_add(buf.len() as u64);
                if total_emitted > max_out {
                    return Err(PdfError::Limit("flate: streaming output exceeds limit".into()));
                }
                push_window(&mut win, &mut win_len, &buf);
                on_chunk(&buf)?;
            }
            prev_end_bit = eb;
            prev_hit_stop = hs;
            finished = hbf;
        }

        cur_bit = prev_end_bit;
        seg_idx += batch_n;
    }

    if !finished {
        let serial_cap = max_out.saturating_sub(total_emitted).min(512 * 1024 * 1024) as usize;
        let (buf, _, _, _) = decode_serial_with_window(
            payload,
            cur_bit,
            usize::MAX,
            &win,
            win_len,
            serial_cap,
        )?;
        if !buf.is_empty() {
            total_emitted = total_emitted.saturating_add(buf.len() as u64);
            if total_emitted > max_out {
                return Err(PdfError::Limit("flate: streaming output exceeds limit".into()));
            }
            on_chunk(&buf)?;
        }
    }
    Ok(())
}

/// Apply PDF DecodeParms predictor (TIFF predictor 2, PNG predictors 10..=15).
pub fn apply_predictor(
    data: Vec<u8>,
    predictor: i64,
    colors: usize,
    bpc: usize,
    columns: usize,
) -> Result<Vec<u8>> {
    if predictor <= 1 {
        return Ok(data);
    }
    let colors = colors.max(1);
    let bpc = bpc.max(1);
    let columns = columns.max(1);

    let bits_per_pixel = colors
        .checked_mul(bpc)
        .ok_or_else(|| PdfError::Limit("predictor overflow".into()))?;
    let bpp = (bits_per_pixel + 7) / 8;
    let row_bits = columns
        .checked_mul(bits_per_pixel)
        .ok_or_else(|| PdfError::Limit("predictor row overflow".into()))?;
    let row_bytes = (row_bits + 7) / 8;
    if row_bytes == 0 {
        return Ok(data);
    }

    if predictor == 2 {
        // TIFF Predictor 2 (horizontal differencing, ISO 32000-1 §7.4.4.4)
        let mut out = data;
        if bpc == 8 {
            // Each scanline is independent: undo the horizontal difference in parallel.
            tiff_unpredict_bpc8(&mut out, row_bytes, bpp);
        } else if bpc == 16 {
            for row in out.chunks_mut(row_bytes) {
                let mut i = bpp;
                while i + 1 < row.len() {
                    let prev = u16::from_be_bytes([row[i - bpp], row[i - bpp + 1]]);
                    let cur = u16::from_be_bytes([row[i], row[i + 1]]);
                    let sum = cur.wrapping_add(prev).to_be_bytes();
                    row[i] = sum[0];
                    row[i + 1] = sum[1];
                    i += 2;
                }
            }
        } else if bpc == 1 || bpc == 2 || bpc == 4 {
            let mask = (1u8 << bpc) - 1;
            let mut prev = vec![0u8; colors];
            for row in out.chunks_mut(row_bytes) {
                prev.fill(0);
                let total_bits = row.len() * 8;
                let max_cols = columns.min(total_bits / bits_per_pixel);
                let mut bit_pos = 0usize;
                for _col in 0..max_cols {
                    for c in 0..colors {
                        let byte_i = bit_pos >> 3;
                        let shift = 8 - bpc - (bit_pos & 7);
                        let diff = (row[byte_i] >> shift) & mask;
                        let val = diff.wrapping_add(prev[c]) & mask;
                        prev[c] = val;
                        row[byte_i] = (row[byte_i] & !(mask << shift)) | (val << shift);
                        bit_pos += bpc;
                    }
                }
            }
        }
        return Ok(out);
    }

    if (10..=15).contains(&predictor) {
        // PNG predictors: each scanline starts with a 1-byte filter type.
        // Capacity is bounded strictly by `data.len()` (never `nrows * row_bytes`, which could
        // allocate gigabytes for a tiny stream with a huge `/Columns` header!).
        return Ok(png_unpredict_all(&data, bpp, row_bytes));
    }

    Ok(data)
}

/// Undo TIFF Predictor 2 at 8 bits per component. Scanlines do not depend on each other.
fn tiff_unpredict_bpc8(out: &mut [u8], row_bytes: usize, bpp: usize) {
    let undo_row = |row: &mut [u8]| {
        for i in bpp..row.len() {
            row[i] = row[i].wrapping_add(row[i - bpp]);
        }
    };
    let parallel = out.len() >= 64 * 1024
        && row_bytes > 0
        && crate::pool::available_threads() >= 2
        && out.len() / row_bytes >= 8;
    if parallel {
        crate::pool::parallel_chunks_mut(out, row_bytes, |_, row| undo_row(row));
    } else {
        for row in out.chunks_mut(row_bytes) {
            undo_row(row);
        }
    }
}

#[inline(always)]
fn png_paeth_byte(a: i32, b: i32, c: i32) -> u8 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Reconstruct one horizontal slice `[c0..c1)` of a PNG scanline (`c0` aligned to `bpp` when `c0 > 0`).
/// `left_a` holds the `bpp` reconstructed bytes immediately to the left of `c0` on this row (`0` at `c0 == 0`);
/// `up_left_c` holds the `bpp` reconstructed bytes above-left of `c0` on the previous row (`0` at `r == 0 || c0 == 0`);
/// `prev` is `Some(&prev_row[c0..c1])` when `r > 0` (and previous row had at least `c1` bytes).
#[inline]
fn unpredict_png_strip(
    filter: u8,
    src: &[u8],
    dst: &mut [u8],
    prev: Option<&[u8]>,
    left_a: &[u8],
    up_left_c: &[u8],
    bpp: usize,
) {
    let avail = dst.len();
    if avail == 0 {
        return;
    }
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            let head = bpp.min(avail);
            for k in 0..head {
                dst[k] = src[k].wrapping_add(left_a.get(k).copied().unwrap_or(0));
            }
            if bpp == 3 && avail > 3 {
                let (mut a0, mut a1, mut a2) = (dst[0], dst[1], dst[2]);
                let mut i = 3;
                while i + 2 < avail {
                    a0 = src[i].wrapping_add(a0);
                    a1 = src[i + 1].wrapping_add(a1);
                    a2 = src[i + 2].wrapping_add(a2);
                    dst[i] = a0;
                    dst[i + 1] = a1;
                    dst[i + 2] = a2;
                    i += 3;
                }
                while i < avail {
                    dst[i] = src[i].wrapping_add(dst[i - 3]);
                    i += 1;
                }
            } else if bpp == 4 && avail > 4 {
                let (mut a0, mut a1, mut a2, mut a3) = (dst[0], dst[1], dst[2], dst[3]);
                let mut i = 4;
                while i + 3 < avail {
                    a0 = src[i].wrapping_add(a0);
                    a1 = src[i + 1].wrapping_add(a1);
                    a2 = src[i + 2].wrapping_add(a2);
                    a3 = src[i + 3].wrapping_add(a3);
                    dst[i] = a0;
                    dst[i + 1] = a1;
                    dst[i + 2] = a2;
                    dst[i + 3] = a3;
                    i += 4;
                }
                while i < avail {
                    dst[i] = src[i].wrapping_add(dst[i - 4]);
                    i += 1;
                }
            } else {
                for i in head..avail {
                    dst[i] = src[i].wrapping_add(dst[i - bpp]);
                }
            }
        }
        2 => {
            if let Some(p) = prev {
                let plen = p.len().min(avail);
                for i in 0..plen {
                    dst[i] = src[i].wrapping_add(p[i]);
                }
                if plen < avail {
                    dst[plen..avail].copy_from_slice(&src[plen..avail]);
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        3 => {
            let head = bpp.min(avail);
            if let Some(p) = prev {
                for k in 0..head {
                    let b = p.get(k).copied().unwrap_or(0) as u16;
                    let a = left_a.get(k).copied().unwrap_or(0) as u16;
                    dst[k] = src[k].wrapping_add(((a + b) >> 1) as u8);
                }
                if bpp == 3 && p.len() >= avail && avail > 3 {
                    let (mut a0, mut a1, mut a2) = (dst[0] as u16, dst[1] as u16, dst[2] as u16);
                    let mut i = 3;
                    while i + 2 < avail {
                        let r0 = src[i].wrapping_add(((a0 + p[i] as u16) >> 1) as u8);
                        let r1 = src[i + 1].wrapping_add(((a1 + p[i + 1] as u16) >> 1) as u8);
                        let r2 = src[i + 2].wrapping_add(((a2 + p[i + 2] as u16) >> 1) as u8);
                        dst[i] = r0;
                        dst[i + 1] = r1;
                        dst[i + 2] = r2;
                        a0 = r0 as u16;
                        a1 = r1 as u16;
                        a2 = r2 as u16;
                        i += 3;
                    }
                    while i < avail {
                        let a = dst[i - 3] as u16;
                        let b = p[i] as u16;
                        dst[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
                        i += 1;
                    }
                } else if p.len() >= avail {
                    for i in head..avail {
                        let a = dst[i - bpp] as u16;
                        let b = p[i] as u16;
                        dst[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
                    }
                } else {
                    for i in head..avail {
                        let a = dst[i - bpp] as u16;
                        let b = p.get(i).copied().unwrap_or(0) as u16;
                        dst[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
                    }
                }
            } else {
                for k in 0..head {
                    dst[k] = src[k].wrapping_add(left_a.get(k).copied().unwrap_or(0) >> 1);
                }
                for i in head..avail {
                    dst[i] = src[i].wrapping_add(dst[i - bpp] >> 1);
                }
            }
        }
        4 => {
            let head = bpp.min(avail);
            if let Some(p) = prev {
                for k in 0..head {
                    let b = p.get(k).copied().unwrap_or(0) as i32;
                    dst[k] = src[k].wrapping_add(png_paeth_byte(
                        left_a.get(k).copied().unwrap_or(0) as i32,
                        b,
                        up_left_c.get(k).copied().unwrap_or(0) as i32,
                    ));
                }
                if bpp == 3 && p.len() >= avail && avail > 3 {
                    let (mut a0, mut a1, mut a2) = (dst[0] as i32, dst[1] as i32, dst[2] as i32);
                    let (mut c0, mut c1, mut c2) = (p[0] as i32, p[1] as i32, p[2] as i32);
                    let mut i = 3;
                    while i + 2 < avail {
                        let b0 = p[i] as i32;
                        let b1 = p[i + 1] as i32;
                        let b2 = p[i + 2] as i32;
                        let r0 = src[i].wrapping_add(png_paeth_byte(a0, b0, c0));
                        let r1 = src[i + 1].wrapping_add(png_paeth_byte(a1, b1, c1));
                        let r2 = src[i + 2].wrapping_add(png_paeth_byte(a2, b2, c2));
                        dst[i] = r0;
                        dst[i + 1] = r1;
                        dst[i + 2] = r2;
                        a0 = r0 as i32;
                        a1 = r1 as i32;
                        a2 = r2 as i32;
                        c0 = b0;
                        c1 = b1;
                        c2 = b2;
                        i += 3;
                    }
                    while i < avail {
                        let a = dst[i - 3] as i32;
                        let b = p[i] as i32;
                        let c = p[i - 3] as i32;
                        dst[i] = src[i].wrapping_add(png_paeth_byte(a, b, c));
                        i += 1;
                    }
                } else if p.len() >= avail {
                    for i in head..avail {
                        let a = dst[i - bpp] as i32;
                        let b = p[i] as i32;
                        let c = p[i - bpp] as i32;
                        dst[i] = src[i].wrapping_add(png_paeth_byte(a, b, c));
                    }
                } else {
                    for i in head..avail {
                        let a = dst[i - bpp] as i32;
                        let b = p.get(i).copied().unwrap_or(0) as i32;
                        let c = p.get(i - bpp).copied().unwrap_or(0) as i32;
                        dst[i] = src[i].wrapping_add(png_paeth_byte(a, b, c));
                    }
                }
            } else {
                // On row 0 (`b == 0, c == 0`), `paeth(a, 0, 0) == a` (identical to Sub).
                for k in 0..head {
                    dst[k] = src[k].wrapping_add(left_a.get(k).copied().unwrap_or(0));
                }
                for i in head..avail {
                    dst[i] = src[i].wrapping_add(dst[i - bpp]);
                }
            }
        }
        _ => dst.copy_from_slice(src),
    }
}

#[repr(align(64))]
struct AlignedRowProgress(std::sync::atomic::AtomicUsize);

/// Reconstruct all PNG-predicted scanlines (`Predictor 10..=15`) without output zero-fill:
/// 1) Independent rows (`None`/`Sub` only): 10-core parallel across scanlines.
/// 2) Independent columns (`None`/`Up` only, `/Predictor 12`): 10-core parallel across disjoint column stripes.
/// 3) General mixed filters (`0..=4`, `/Predictor 15` Optimum): 10-core lock-free 2D column-strip wavefront!
fn png_unpredict_all(data: &[u8], bpp: usize, row_bytes: usize) -> Vec<u8> {
    if row_bytes == 0 || data.is_empty() {
        return Vec::new();
    }
    let est_rows = data.len() / (row_bytes + 1) + 2;
    let mut rows: Vec<(usize, usize, usize)> = Vec::with_capacity(est_rows.min(65_536));
    let mut offset = 0usize;
    let mut out_len = 0usize;
    let mut filter_mask = 0u32;
    let mut full_rows = 0usize;
    let mut still_full = true;
    while offset < data.len() {
        let filter = data[offset];
        offset += 1;
        let avail = (data.len() - offset).min(row_bytes);
        if avail == 0 {
            break;
        }
        filter_mask |= 1u32 << (filter.min(5) as u32);
        if still_full && avail == row_bytes {
            full_rows += 1;
        } else {
            still_full = false;
        }
        rows.push((offset, out_len, avail));
        offset += avail;
        out_len += avail;
    }
    if rows.is_empty() {
        return Vec::new();
    }

    // Every byte `0..out_len` is unconditionally written below: skip zero-filling multi-MB buffers!
    let mut out = Vec::with_capacity(out_len);
    unsafe {
        out.set_len(out_len);
    }
    let zero64 = [0u8; 64];
    let n_threads = crate::pool::available_threads();
    let want_parallel = data.len() >= 64 * 1024 && n_threads >= 2 && rows.len() >= 8;

    // Path 1: Only row-independent filters (`0` None, `1` Sub, or unknown `>= 5`).
    if want_parallel && (filter_mask & 0b01_1100) == 0 {
        let data_ptr = data.as_ptr() as usize;
        let out_ptr = out.as_mut_ptr() as usize;
        let rows_ref = &rows;
        crate::pool::parallel_for(rows.len(), |ri| {
            let (payload_off, out_off, avail) = rows_ref[ri];
            let filter = unsafe { *(data_ptr as *const u8).add(payload_off - 1) };
            let src =
                unsafe { std::slice::from_raw_parts((data_ptr as *const u8).add(payload_off), avail) };
            let dst =
                unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(out_off), avail) };
            unpredict_png_strip(filter, src, dst, None, &zero64, &zero64, bpp);
        });
        return out;
    }

    // Path 2: Only column-independent filters (`0` None, `2` Up, or unknown `>= 5`).
    // Columns have zero horizontal dependency -> partition `[0..row_bytes)` into disjoint L1 stripes!
    if want_parallel && (filter_mask & 0b01_1010) == 0 && full_rows >= 8 && row_bytes >= 256 {
        let n_strips = n_threads.min(row_bytes / 128).max(2);
        let base_w = (row_bytes + n_strips - 1) / n_strips;
        let data_ptr = data.as_ptr() as usize;
        let out_ptr = out.as_mut_ptr() as usize;
        let rows_ref = &rows[..full_rows];
        crate::pool::parallel_for(n_strips, |si| {
            let c0 = (si * base_w).min(row_bytes);
            let c1 = ((si + 1) * base_w).min(row_bytes);
            if c0 >= c1 {
                return;
            }
            let sw = c1 - c0;
            for (ri, &(payload_off, out_off, _)) in rows_ref.iter().enumerate() {
                let filter = unsafe { *(data_ptr as *const u8).add(payload_off - 1) };
                let src = unsafe {
                    std::slice::from_raw_parts((data_ptr as *const u8).add(payload_off + c0), sw)
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(out_off + c0), sw)
                };
                let prev = if ri > 0 {
                    let prev_off = rows_ref[ri - 1].1 + c0;
                    Some(unsafe {
                        std::slice::from_raw_parts((out_ptr as *const u8).add(prev_off), sw)
                    })
                } else {
                    None
                };
                unpredict_png_strip(filter, src, dst, prev, &zero64, &zero64, bpp);
            }
        });
        for ri in full_rows..rows.len() {
            let (payload_off, out_off, avail) = rows[ri];
            let filter = data[payload_off - 1];
            let (before, rest) = out.split_at_mut(out_off);
            let prev = if ri > 0 {
                let (_, p_off, p_avail) = rows[ri - 1];
                Some(&before[p_off..p_off + p_avail])
            } else {
                None
            };
            unpredict_png_strip(
                filter,
                &data[payload_off..payload_off + avail],
                &mut rest[..avail],
                prev,
                &zero64,
                &zero64,
                bpp,
            );
        }
        return out;
    }

    // Path 3: General mixed PNG filters `0..=4` (`Sub`, `Up`, `Average`, `Paeth`) — 10-core 2D wavefront!
    // Tasks are handed out strictly in order `0, 1, ..., n_strips - 1` by `pool::parallel_for`, so any
    // active strip `si > 0` has predecessor `si - 1` already running or completed (deadlock-free even nested).
    let bpp_unit = bpp.max(1);
    let min_strip_bytes = (bpp_unit * 32).max(256);
    if want_parallel
        && bpp <= 64
        && full_rows >= 24
        && row_bytes >= min_strip_bytes * 2
    {
        let max_strips = (row_bytes / min_strip_bytes).min(n_threads).min(16);
        if max_strips >= 2 {
            let mut bounds = Vec::with_capacity(max_strips + 1);
            bounds.push(0usize);
            for s in 1..max_strips {
                let raw = (s * row_bytes) / max_strips;
                let aligned = (raw / bpp_unit) * bpp_unit;
                let prev_b = *bounds.last().unwrap();
                if aligned >= prev_b + bpp_unit && aligned + bpp_unit <= row_bytes {
                    bounds.push(aligned);
                }
            }
            bounds.push(row_bytes);
            let n_strips = bounds.len() - 1;
            if n_strips >= 2 {
                use std::sync::atomic::{AtomicUsize, Ordering};
                let progress: Vec<AlignedRowProgress> = (0..n_strips)
                    .map(|_| AlignedRowProgress(AtomicUsize::new(0)))
                    .collect();
                let data_ptr = data.as_ptr() as usize;
                let out_ptr = out.as_mut_ptr() as usize;
                let rows_ref = &rows[..full_rows];
                let bounds_ref = &bounds;
                let prog_ref = &progress;
                const BATCH_ROWS: usize = 8;

                struct FinishGuard<'a>(&'a AtomicUsize);
                impl<'a> Drop for FinishGuard<'a> {
                    fn drop(&mut self) {
                        self.0.store(usize::MAX, Ordering::Release);
                    }
                }

                crate::pool::parallel_for(n_strips, |si| {
                    let _guard = FinishGuard(&prog_ref[si].0);
                    let c0 = bounds_ref[si];
                    let c1 = bounds_ref[si + 1];
                    let sw = c1 - c0;
                    let mut left_a = [0u8; 64];
                    let mut up_left_c = [0u8; 64];
                    let mut r_base = 0usize;
                    while r_base < full_rows {
                        let r_end = (r_base + BATCH_ROWS).min(full_rows);
                        if si > 0 {
                            let pred = &prog_ref[si - 1].0;
                            let mut spins = 0u32;
                            while pred.load(Ordering::Acquire) < r_end {
                                if spins < 128 {
                                    std::hint::spin_loop();
                                    spins += 1;
                                } else {
                                    std::thread::yield_now();
                                }
                            }
                        }
                        for ri in r_base..r_end {
                            let (payload_off, out_off, _) = rows_ref[ri];
                            if si > 0 && bpp > 0 {
                                unsafe {
                                    let lp = (out_ptr as *const u8).add(out_off + c0 - bpp);
                                    std::ptr::copy_nonoverlapping(lp, left_a.as_mut_ptr(), bpp);
                                    if ri > 0 {
                                        let prev_off = rows_ref[ri - 1].1;
                                        let clp = (out_ptr as *const u8).add(prev_off + c0 - bpp);
                                        std::ptr::copy_nonoverlapping(
                                            clp,
                                            up_left_c.as_mut_ptr(),
                                            bpp,
                                        );
                                    } else {
                                        up_left_c[..bpp].fill(0);
                                    }
                                }
                            }
                            let filter = unsafe { *(data_ptr as *const u8).add(payload_off - 1) };
                            let src = unsafe {
                                std::slice::from_raw_parts(
                                    (data_ptr as *const u8).add(payload_off + c0),
                                    sw,
                                )
                            };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut u8).add(out_off + c0),
                                    sw,
                                )
                            };
                            let prev = if ri > 0 {
                                let prev_off = rows_ref[ri - 1].1 + c0;
                                Some(unsafe {
                                    std::slice::from_raw_parts(
                                        (out_ptr as *const u8).add(prev_off),
                                        sw,
                                    )
                                })
                            } else {
                                None
                            };
                            unpredict_png_strip(
                                filter, src, dst, prev, &left_a, &up_left_c, bpp,
                            );
                        }
                        prog_ref[si].0.store(r_end, Ordering::Release);
                        r_base = r_end;
                    }
                });

                for ri in full_rows..rows.len() {
                    let (payload_off, out_off, avail) = rows[ri];
                    let filter = data[payload_off - 1];
                    let (before, rest) = out.split_at_mut(out_off);
                    let prev = if ri > 0 {
                        let (_, p_off, p_avail) = rows[ri - 1];
                        Some(&before[p_off..p_off + p_avail])
                    } else {
                        None
                    };
                    unpredict_png_strip(
                        filter,
                        &data[payload_off..payload_off + avail],
                        &mut rest[..avail],
                        prev,
                        &zero64,
                        &zero64,
                        bpp,
                    );
                }
                return out;
            }
        }
    }

    // Serial fallback (small streams or bpp > 64), still zero-zero-fill!
    for (ri, &(payload_off, out_off, avail)) in rows.iter().enumerate() {
        let filter = data[payload_off - 1];
        let (before, rest) = out.split_at_mut(out_off);
        let prev = if ri > 0 {
            let (_, p_off, p_avail) = rows[ri - 1];
            Some(&before[p_off..p_off + p_avail])
        } else {
            None
        };
        unpredict_png_strip(
            filter,
            &data[payload_off..payload_off + avail],
            &mut rest[..avail],
            prev,
            &zero64,
            &zero64,
            bpp,
        );
    }
    out
}
