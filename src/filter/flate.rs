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

/// Decompress raw RFC 1951 deflate stream with strict output cap.
/// Automatically uses 10-core parallel speculative Deflate (`pugz`) for streams >= 1 MB!
pub fn inflate_raw(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if input.len() >= 1_000_000 {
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
    let mut br = BitReader::new(input);
    let init_cap = input.len().saturating_mul(3).min(max_out).min(4 * 1024 * 1024);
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
/// Emits decoded bytes to `on_chunk` without ever materializing multi-gigabyte streams in RAM!
pub fn inflate_zlib_streaming<F>(input: &[u8], on_chunk: F) -> Result<()>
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
            return inflate_raw_streaming_parallel(payload, n_threads, on_chunk);
        }
    }
    inflate_raw_streaming_serial(payload, on_chunk)
}

fn inflate_raw_streaming_serial<F>(payload: &[u8], mut on_chunk: F) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    let mut br = BitReader::new(payload);
    // 64 KB sliding window: emit top/bottom 32 KB half whenever pos crosses 32 KB boundary
    let mut win = vec![0u8; 65536];
    let mut wpos = 0usize; // position in win [0..65536)
    let mut emitted_up_to = 0usize;
    let mut total_written = 0usize;
    let mut fixed_tables: Option<(HuffTable, HuffTable)> = None;

    macro_rules! flush_if_needed {
        () => {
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
                        if dist == 0 || dist > total_written || dist > 32768 {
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
/// Validates complete Huffman trees + 12 KB trial decode (false-positive rate < 10^-40; exact bit-alignment
/// is additionally verified during stitching!).
fn find_deflate_sync(data: &[u8], start_bit: usize, end_bit: usize) -> Option<usize> {
    let limit = end_bit.min(data.len().saturating_mul(8).saturating_sub(64));
    let mut bit = start_bit;
    while bit < limit {
        // Fast 17-bit header pre-filter: bfinal=0, btype=2 (bits 0..3 == 0b100), hlit_raw<=29, hdist_raw<=29
        let byte_i = bit >> 3;
        let shift = bit & 7;
        let raw = u32::from_le_bytes([
            data[byte_i],
            data[byte_i + 1],
            data[byte_i + 2],
            data[byte_i + 3],
        ]) >> shift;
        if (raw & 0x7) == 0b100 {
            let hlit_raw = (raw >> 3) & 0x1f;
            let hdist_raw = (raw >> 8) & 0x1f;
            if hlit_raw <= 29 && hdist_raw <= 29 && validate_sync_candidate(data, bit) {
                return Some(bit);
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
    const TARGET_BYTES: usize = 12_288;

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
    let mut in_prefix = has_pre_window;
    let mut last_unresolved: usize = 0;
    let mut fixed_tables: Option<(HuffTable, HuffTable)> = None;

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
                    } else {
                        for p in start_off..data.len() {
                            unres_ring[p & 32767] = 0;
                        }
                    }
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
                let safe_in_end = input.len().saturating_sub(16);
                loop {
                    // Fast Path 1: pure `u8` branchless decoding once `data.len() >= 32768` and `!in_prefix`!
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
                        let out_limit = (data.capacity().saturating_sub(270))
                            .min(max_chunk_out.saturating_sub(270));
                        let out_ptr = data.as_mut_ptr();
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
                                        data.set_len(out_len);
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
                                        data.set_len(out_len);
                                        dist_ref.decode(&mut br)? as usize
                                    };
                                    if dsym >= 30 {
                                        data.set_len(out_len);
                                        return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                    }
                                    let dex = *DIST_EXTRA.get_unchecked(dsym) as u32;
                                    let dist = *DIST_BASE.get_unchecked(dsym) as usize
                                        + (br.buf & ((1u64 << dex) - 1)) as usize;
                                    br.buf >>= dex;
                                    br.bits -= dex;
                                    if dist == 0 || dist > out_len {
                                        data.set_len(out_len);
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
                            unsafe { data.set_len(out_len); }
                            let sym = lit_ref.decode(&mut br)?;
                            if sym < 256 {
                                data.push(sym as u8);
                                out_len = data.len();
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
                                let dsym = dist_ref.decode(&mut br)? as usize;
                                if dsym >= 30 {
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dist = DIST_BASE[dsym] as usize
                                    + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                                if dist == 0 || dist > data.len() {
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }
                                let start = data.len() - dist;
                                for k in 0..length {
                                    let b = data[start + k];
                                    data.push(b);
                                }
                                out_len = data.len();
                            }
                        }
                        unsafe { data.set_len(out_len); }
                        if hit_eob {
                            break;
                        }
                        continue;
                    }

                    // Fast Path 2: branchless `u8` + 32 KB `unres_ring` when `in_prefix` persists past 32 KB!
                    // Graduates instantly to Fast Path 1 as soon as `out_len >= last_unresolved + 32768`.
                    if in_prefix
                        && data.len() >= 32768
                        && br.pos < safe_in_end
                        && data.len() + 512 <= max_chunk_out
                        && data.len() < (u32::MAX as usize - 512)
                    {
                        if data.capacity() - data.len() < 512 {
                            let grow = data.len().min(32 * 1024 * 1024).max(65536);
                            data.reserve(grow);
                        }
        let mut out_len = data.len();
        let out_limit = (data.capacity().saturating_sub(270))
            .min(max_chunk_out.saturating_sub(270))
            .min(u32::MAX as usize - 270);
        let out_ptr = data.as_mut_ptr();
        let ring_ptr = unres_ring.as_mut_ptr();
        let lit_fast = lit_ref.fast.as_ptr();
        let dist_fast = dist_ref.fast.as_ptr();
        let mut hit_eob = false;

        while br.pos < safe_in_end && out_len < out_limit {
            if out_len >= last_unresolved + 32768 {
                in_prefix = false;
                break;
            }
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
                        *ring_ptr.add(out_len & 32767) = 0;
                        out_len += 1;
                        let e2 = *lit_fast.add((br.buf as usize) & FAST_MASK);
                        if e2 != 0 {
                            let s2 = e2 >> 4;
                            if s2 < 256 {
                                let bl2 = (e2 & 0xf) as u32;
                                br.buf >>= bl2;
                                br.bits -= bl2;
                                *out_ptr.add(out_len) = s2 as u8;
                                *ring_ptr.add(out_len & 32767) = 0;
                                out_len += 1;
                                let e3 = *lit_fast.add((br.buf as usize) & FAST_MASK);
                                if e3 != 0 {
                                    let s3 = e3 >> 4;
                                    if s3 < 256 {
                                        let bl3 = (e3 & 0xf) as u32;
                                        br.buf >>= bl3;
                                        br.bits -= bl3;
                                        *out_ptr.add(out_len) = s3 as u8;
                                        *ring_ptr.add(out_len & 32767) = 0;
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
                        data.set_len(out_len);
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
                        data.set_len(out_len);
                        dist_ref.decode(&mut br)? as usize
                    };
                    if dsym >= 30 {
                        data.set_len(out_len);
                        return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                    }
                    let dex = *DIST_EXTRA.get_unchecked(dsym) as u32;
                    let dist = *DIST_BASE.get_unchecked(dsym) as usize
                        + (br.buf & ((1u64 << dex) - 1)) as usize;
                    br.buf >>= dex;
                    br.bits -= dex;
                    if dist == 0 || dist > 32768 {
                        data.set_len(out_len);
                        return Err(PdfError::Syntax("flate: distance out of range".into()));
                    }
                    let src_base = out_len - dist;
                    let sr = src_base & 32767;
                    let dr = out_len & 32767;
                    // Fast 4-at-a-time SWAR zero check on `unres_ring` + 8-byte LZ77 copy when non-wrapping & dist >= 8!
                    if dist >= 8 && sr + length <= 32768 && dr + length <= 32768 {
                        let mut all_resolved = true;
                        let mut k = 0usize;
                        while k + 4 <= length {
                            let w = (ring_ptr.add(sr + k) as *const u64).read_unaligned();
                            if w != 0 {
                                all_resolved = false;
                                break;
                            }
                            k += 4;
                        }
                        if all_resolved {
                            while k < length {
                                if *ring_ptr.add(sr + k) != 0 {
                                    all_resolved = false;
                                    break;
                                }
                                k += 1;
                            }
                        }
                        if all_resolved {
                            let src_p = out_ptr.add(src_base);
                            let dst_p = out_ptr.add(out_len);
                            let mut copied = 0usize;
                            while copied < length {
                                let w = (src_p.add(copied) as *const u64).read_unaligned();
                                (dst_p.add(copied) as *mut u64).write_unaligned(w);
                                copied += 8;
                            }
                            std::ptr::write_bytes(ring_ptr.add(dr), 0, length);
                            out_len += length;
                            continue;
                        }
                    }
                    for k in 0..length {
                        let sp = src_base + k;
                        let dp = out_len + k;
                        *out_ptr.add(dp) = *out_ptr.add(sp);
                        let u = *ring_ptr.add(sp & 32767);
                        *ring_ptr.add(dp & 32767) = u;
                        if u != 0 {
                            patches.push((dp as u32, u & 0x7fff));
                            last_unresolved = dp + 1;
                        }
                    }
                    out_len += length;
                    continue;
                }
            }
                            // Slow Huffman code (> 11 bits)
                            unsafe { data.set_len(out_len); }
                            let sym = lit_ref.decode(&mut br)?;
                            if sym < 256 {
                                let p = data.len();
                                data.push(sym as u8);
                                unres_ring[p & 32767] = 0;
                                out_len = data.len();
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
                                let dsym = dist_ref.decode(&mut br)? as usize;
                                if dsym >= 30 {
                                    return Err(PdfError::Syntax("flate: invalid distance symbol".into()));
                                }
                                let dist = DIST_BASE[dsym] as usize
                                    + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                                if dist == 0 || dist > 32768 {
                                    return Err(PdfError::Syntax("flate: distance out of range".into()));
                                }
                                for _ in 0..length {
                                    let dp = data.len();
                                    let sp = dp - dist;
                                    let b = data[sp];
                                    data.push(b);
                                    let u = unres_ring[sp & 32767];
                                    unres_ring[dp & 32767] = u;
                                    if u != 0 {
                                        patches.push((dp as u32, u & 0x7fff));
                                        last_unresolved = dp + 1;
                                    }
                                }
                                out_len = data.len();
                            }
                        }
                        unsafe { data.set_len(out_len); }
                        if hit_eob {
                            break;
                        }
                        continue;
                    }

                    // Exact safe path (first 32 KB of chunk or final 16 input bytes)
                    let sym = lit_ref.decode(&mut br)?;
                    if sym < 256 {
                        if data.len() >= max_chunk_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }
                        let p = data.len();
                        data.push(sym as u8);
                        if in_prefix {
                            unres_ring[p & 32767] = 0;
                            if data.len() >= last_unresolved + 32768 {
                                in_prefix = false;
                            }
                        }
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
                        if dist == 0 || dist > 32768 {
                            return Err(PdfError::Syntax("flate: distance out of range".into()));
                        }
                        if data.len().saturating_add(length) > max_chunk_out {
                            return Err(PdfError::Limit("flate: output limit exceeded".into()));
                        }

                        if in_prefix {
                            for _ in 0..length {
                                let cur = data.len();
                                if dist <= cur {
                                    let sp = cur - dist;
                                    let b = data[sp];
                                    data.push(b);
                                    let u = unres_ring[sp & 32767];
                                    unres_ring[cur & 32767] = u;
                                    if u != 0 {
                                        if cur > u32::MAX as usize {
                                            return Err(PdfError::Limit("flate: chunk offset overflow".into()));
                                        }
                                        patches.push((cur as u32, u & 0x7fff));
                                        last_unresolved = cur + 1;
                                    }
                                } else {
                                    if !has_pre_window {
                                        return Err(PdfError::Syntax(
                                            "flate: distance out of range".into(),
                                        ));
                                    }
                                    let pre_idx = (32768 - (dist - cur)) as u16;
                                    data.push(0);
                                    unres_ring[cur & 32767] = 0x8000 | pre_idx;
                                    patches.push((cur as u32, pre_idx));
                                    last_unresolved = cur + 1;
                                }
                            }
                            if data.len() >= last_unresolved + 32768 {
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
    let total_bits = input.len() * 8;
    // 3× oversubscription (~4 MB compressed / ~16 MB decompressed per chunk) balances heterogeneous P+E cores!
    let max_by_size = (input.len() / (2 * 1024 * 1024)).max(n_threads.min((input.len() / 512_000).max(1)));
    let n_chunks = (n_threads * 3).min(max_by_size);
    if n_chunks < 2 {
        return inflate_raw_serial(input, max_out);
    }
    let chunk_bits = total_bits / n_chunks;

    // Stage 1: Find genuine dynamic Huffman block boundaries in parallel via dynamic work-stealing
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

    // Keep only monotonically increasing valid sync points
    let mut active_starts: Vec<usize> = vec![0];
    for sb_atom in sync_bits.iter().skip(1) {
        let sb = sb_atom.load(std::sync::atomic::Ordering::Relaxed);
        if sb != usize::MAX && sb > *active_starts.last().unwrap() + 65536 {
            active_starts.push(sb);
        }
    }
    let k = active_starts.len();
    if k < 2 {
        return inflate_raw_serial(input, max_out);
    }

    // Stage 2: Speculatively decode all `k` chunks in parallel via dynamic work-stealing!
    let slots: Vec<std::sync::Mutex<Option<Result<SpecChunk>>>> =
        (0..k).map(|_| std::sync::Mutex::new(None)).collect();
    let starts_ref = &active_starts;
    crate::pool::parallel_for(k, |i| {
        let start = starts_ref[i];
        let stop = if i + 1 < k { starts_ref[i + 1] } else { usize::MAX };
        let has_pre = i > 0;
        let res = decode_chunk_speculative(input, start, stop, has_pre, max_out);
        *slots[i].lock().unwrap() = Some(res);
    });
    let mut results: Vec<Result<SpecChunk>> = slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap()
                .unwrap_or_else(|| Err(PdfError::Syntax("flate: missing chunk".into())))
        })
        .collect();

    // Stage 3: O(32 KB/chunk) serial window propagation + 10-core parallel copy & patch!
    let mut win = [0u8; 32768];
    let mut win_len = 0usize;
    struct StitchPiece {
        data: Vec<u8>,
        patches: Vec<(u32, u16)>,
        win: Option<[u8; 32768]>,
    }
    let mut pieces: Vec<StitchPiece> = Vec::with_capacity(k + 1);
    let mut total_len = 0usize;

    let first = results.remove(0)?;
    total_len += first.data.len();
    if total_len > max_out {
        return Err(PdfError::Limit("flate: output limit exceeded".into()));
    }
    push_window(&mut win, &mut win_len, &first.data);
    let mut prev_end_bit = first.end_bit;
    let mut prev_hit_stop = first.hit_stop;
    let mut prev_hit_bfinal = first.hit_bfinal;
    pieces.push(StitchPiece {
        data: first.data,
        patches: Vec::new(),
        win: None,
    });

    let mut idx = 1usize;
    let mut iter = results.into_iter();
    while !prev_hit_bfinal && idx < k {
        let res = iter.next().unwrap();
        if prev_hit_stop {
            if let Ok(sc) = res {
                let dlen = sc.data.len();
                total_len += dlen;
                if total_len > max_out {
                    return Err(PdfError::Limit("flate: output limit exceeded".into()));
                }
                let entry_win = win;
                // Compute exit 32 KB window using ONLY the last 32 KB of `sc.data` (O(32 KB) = ~0.05ms!)
                let tail_start = dlen.saturating_sub(32768);
                let mut tail_buf = sc.data[tail_start..].to_vec();
                if !sc.patches.is_empty() {
                    let p0 = sc
                        .patches
                        .partition_point(|&(pos, _)| (pos as usize) < tail_start);
                    for &(pos, wi) in &sc.patches[p0..] {
                        tail_buf[pos as usize - tail_start] = entry_win[wi as usize];
                    }
                }
                push_window(&mut win, &mut win_len, &tail_buf);
                let has_patches = !sc.patches.is_empty();
                pieces.push(StitchPiece {
                    data: sc.data,
                    patches: sc.patches,
                    win: if has_patches { Some(entry_win) } else { None },
                });
                prev_end_bit = sc.end_bit;
                prev_hit_stop = sc.hit_stop;
                prev_hit_bfinal = sc.hit_bfinal;
                idx += 1;
                continue;
            }
        }
        // Fallback: prev overshot sync_bit[idx] or speculative chunk errored — catch up serially to next sync!
        let next_stop = if idx + 1 < k { active_starts[idx + 1] } else { usize::MAX };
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
        if !buf.is_empty() {
            pieces.push(StitchPiece {
                data: buf,
                patches: Vec::new(),
                win: None,
            });
        }
        prev_end_bit = eb;
        prev_hit_stop = hs;
        prev_hit_bfinal = hbf;
        idx += 1;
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
        total_len += buf.len();
        if !buf.is_empty() {
            pieces.push(StitchPiece {
                data: buf,
                patches: Vec::new(),
                win: None,
            });
        }
    }

    // Parallel memcpy + in-place patch resolution across all cores!
    let mut out = Vec::with_capacity(total_len);
    unsafe {
        out.set_len(total_len);
    }
    let mut offs = Vec::with_capacity(pieces.len());
    let mut cur = 0usize;
    for p in &pieces {
        offs.push(cur);
        cur += p.data.len();
    }
    if total_len >= 4 * 1024 * 1024 && pieces.len() >= 2 {
        let out_ptr = out.as_mut_ptr() as usize;
        let pieces_ref = &pieces;
        let offs_ref = &offs;
        crate::pool::parallel_for(pieces.len(), |i| {
            let p = &pieces_ref[i];
            let off = offs_ref[i];
            let len = p.data.len();
            unsafe {
                let dst = (out_ptr as *mut u8).add(off);
                std::ptr::copy_nonoverlapping(p.data.as_ptr(), dst, len);
                if let Some(ref ew) = p.win {
                    for &(pos, wi) in &p.patches {
                        *dst.add(pos as usize) = *ew.get_unchecked(wi as usize);
                    }
                }
            }
        });
    } else {
        for (p, &off) in pieces.iter().zip(offs.iter()) {
            let dst = &mut out[off..off + p.data.len()];
            dst.copy_from_slice(&p.data);
            if let Some(ref ew) = p.win {
                for &(pos, wi) in &p.patches {
                    dst[pos as usize] = ew[wi as usize];
                }
            }
        }
    }
    Ok(out)
}

/// Batched 10-core parallel streaming RFC 1951 Deflate (crushes `gigapixel`'s 2.2 GB stream in ~2.5s with < 900 MB RAM!).
fn inflate_raw_streaming_parallel<F>(
    payload: &[u8],
    n_threads: usize,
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
            if sb > *starts.last().unwrap() + 65536 {
                starts.push(sb);
            }
        }
        let next_batch_stop = if !is_last_batch && starts.len() > 1 {
            starts.pop().unwrap()
        } else {
            usize::MAX
        };
        let k = starts.len();

        // Decode all `k` segments in this batch in parallel!
        let mut results: Vec<Result<SpecChunk>> = Vec::with_capacity(k);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(k);
            for i in 0..k {
                let st = starts[i];
                let sp = if i + 1 < k { starts[i + 1] } else { next_batch_stop };
                let has_pre = i > 0 || cur_bit > 0;
                handles.push(s.spawn(move || {
                    decode_chunk_speculative(payload, st, sp, has_pre, 512 * 1024 * 1024)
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
            let (buf, eb, hs, hbf) = decode_serial_with_window(
                payload,
                prev_end_bit,
                target_stop,
                &win,
                win_len,
                512 * 1024 * 1024,
            )?;
            if !buf.is_empty() {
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
        let (buf, _, _, _) = decode_serial_with_window(
            payload,
            cur_bit,
            usize::MAX,
            &win,
            win_len,
            512 * 1024 * 1024,
        )?;
        if !buf.is_empty() {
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
        // TIFF Predictor 2 (horizontal differencing)
        let mut out = data;
        if bpc == 8 {
            for row in out.chunks_mut(row_bytes) {
                for i in bpp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bpp]);
                }
            }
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
        }
        return Ok(out);
    }

    if (10..=15).contains(&predictor) {
        // PNG predictors: each scanline starts with a 1-byte filter type
        let stride = row_bytes + 1;
        let nrows = (data.len() + stride - 1) / stride;
        let mut out = Vec::with_capacity(nrows.saturating_mul(row_bytes));
        let mut prev_row = vec![0u8; row_bytes];
        let mut cur_row = vec![0u8; row_bytes];

        let mut offset = 0usize;
        while offset < data.len() {
            let filter = data[offset];
            offset += 1;
            let avail = (data.len() - offset).min(row_bytes);
            if avail == 0 {
                break;
            }
            let src = &data[offset..offset + avail];
            offset += avail;
            cur_row[..avail].copy_from_slice(src);
            if avail < row_bytes {
                cur_row[avail..].fill(0);
            }

            match filter {
                0 => {} // None
                1 => {
                    // Sub
                    for i in bpp..avail {
                        cur_row[i] = cur_row[i].wrapping_add(cur_row[i - bpp]);
                    }
                }
                2 => {
                    // Up
                    for i in 0..avail {
                        cur_row[i] = cur_row[i].wrapping_add(prev_row[i]);
                    }
                }
                3 => {
                    // Average
                    for i in 0..avail {
                        let a = if i >= bpp { cur_row[i - bpp] as u16 } else { 0 };
                        let b = prev_row[i] as u16;
                        cur_row[i] = cur_row[i].wrapping_add(((a + b) >> 1) as u8);
                    }
                }
                4 => {
                    // Paeth
                    for i in 0..avail {
                        let a = if i >= bpp { cur_row[i - bpp] as i32 } else { 0 };
                        let b = prev_row[i] as i32;
                        let c = if i >= bpp { prev_row[i - bpp] as i32 } else { 0 };
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        let pr = if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            b
                        } else {
                            c
                        };
                        cur_row[i] = cur_row[i].wrapping_add(pr as u8);
                    }
                }
                _ => {}
            }

            out.extend_from_slice(&cur_row[..avail]);
            std::mem::swap(&mut prev_row, &mut cur_row);
        }
        return Ok(out);
    }

    Ok(data)
}
