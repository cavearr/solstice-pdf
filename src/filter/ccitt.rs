// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};

/// Pure-Rust ITU-T T.4 (Group 3 1-D / 2-D) and T.6 (Group 4) CCITTFaxDecode filter.
/// Strictly bounded against hostile `ccitt_gigante` (never allocates unbounded rows on EOFB/EOF).

const WHITE_TERM: &[(u16, u8, u16)] = &[
    (0b00110101, 8, 0),
    (0b000111, 6, 1),
    (0b0111, 4, 2),
    (0b1000, 4, 3),
    (0b1011, 4, 4),
    (0b1100, 4, 5),
    (0b1110, 4, 6),
    (0b1111, 4, 7),
    (0b10011, 5, 8),
    (0b10100, 5, 9),
    (0b00111, 5, 10),
    (0b01000, 5, 11),
    (0b001000, 6, 12),
    (0b000011, 6, 13),
    (0b110100, 6, 14),
    (0b110101, 6, 15),
    (0b101010, 6, 16),
    (0b101011, 6, 17),
    (0b0100111, 7, 18),
    (0b0001100, 7, 19),
    (0b0001000, 7, 20),
    (0b0010111, 7, 21),
    (0b0000011, 7, 22),
    (0b0000100, 7, 23),
    (0b0101000, 7, 24),
    (0b0101011, 7, 25),
    (0b0010011, 7, 26),
    (0b0100100, 7, 27),
    (0b0011000, 7, 28),
    (0b00000010, 8, 29),
    (0b00000011, 8, 30),
    (0b00011010, 8, 31),
    (0b00011011, 8, 32),
    (0b00010010, 8, 33),
    (0b00010011, 8, 34),
    (0b00010100, 8, 35),
    (0b00010101, 8, 36),
    (0b00010110, 8, 37),
    (0b00010111, 8, 38),
    (0b00101000, 8, 39),
    (0b00101001, 8, 40),
    (0b00101010, 8, 41),
    (0b00101011, 8, 42),
    (0b00101100, 8, 43),
    (0b00101101, 8, 44),
    (0b00000100, 8, 45),
    (0b00000101, 8, 46),
    (0b00001010, 8, 47),
    (0b00001011, 8, 48),
    (0b01010010, 8, 49),
    (0b01010011, 8, 50),
    (0b01010100, 8, 51),
    (0b01010101, 8, 52),
    (0b00100100, 8, 53),
    (0b00100101, 8, 54),
    (0b01011000, 8, 55),
    (0b01011001, 8, 56),
    (0b01011010, 8, 57),
    (0b01011011, 8, 58),
    (0b01001010, 8, 59),
    (0b01001011, 8, 60),
    (0b00110010, 8, 61),
    (0b00110011, 8, 62),
    (0b00110100, 8, 63),
];

const WHITE_MAKEUP: &[(u16, u8, u16)] = &[
    (0b11011, 5, 64),
    (0b10010, 5, 128),
    (0b010111, 6, 192),
    (0b0110111, 7, 256),
    (0b00110110, 8, 320),
    (0b00110111, 8, 384),
    (0b01100100, 8, 448),
    (0b01100101, 8, 512),
    (0b01101000, 8, 576),
    (0b01100111, 8, 640),
    (0b011001100, 9, 704),
    (0b011001101, 9, 768),
    (0b011010010, 9, 832),
    (0b011010011, 9, 896),
    (0b011010100, 9, 960),
    (0b011010101, 9, 1024),
    (0b011010110, 9, 1088),
    (0b011010111, 9, 1152),
    (0b011011000, 9, 1216),
    (0b011011001, 9, 1280),
    (0b011011010, 9, 1344),
    (0b011011011, 9, 1408),
    (0b010011000, 9, 1472),
    (0b010011001, 9, 1536),
    (0b010011010, 9, 1600),
    (0b011000, 6, 1664),
    (0b010011011, 9, 1728),
];

const BLACK_TERM: &[(u16, u8, u16)] = &[
    (0b0000110111, 10, 0),
    (0b010, 3, 1),
    (0b11, 2, 2),
    (0b10, 2, 3),
    (0b011, 3, 4),
    (0b0011, 4, 5),
    (0b0010, 4, 6),
    (0b00011, 5, 7),
    (0b000101, 6, 8),
    (0b000100, 6, 9),
    (0b0000100, 7, 10),
    (0b0000101, 7, 11),
    (0b0000111, 7, 12),
    (0b00000100, 8, 13),
    (0b00000111, 8, 14),
    (0b000011000, 9, 15),
    (0b0000010111, 10, 16),
    (0b0000011000, 10, 17),
    (0b0000001000, 10, 18),
    (0b00001100111, 11, 19),
    (0b00001101000, 11, 20),
    (0b00001101100, 11, 21),
    (0b00000110111, 11, 22),
    (0b00000101000, 11, 23),
    (0b00000010111, 11, 24),
    (0b00000011000, 11, 25),
    (0b000011001010, 12, 26),
    (0b000011001011, 12, 27),
    (0b000011001100, 12, 28),
    (0b000011001101, 12, 29),
    (0b000001101000, 12, 30),
    (0b000001101001, 12, 31),
    (0b000001101010, 12, 32),
    (0b000001101011, 12, 33),
    (0b000011010010, 12, 34),
    (0b000011010011, 12, 35),
    (0b000011010100, 12, 36),
    (0b000011010101, 12, 37),
    (0b000011010110, 12, 38),
    (0b000011010111, 12, 39),
    (0b000001101100, 12, 40),
    (0b000001101101, 12, 41),
    (0b000011011010, 12, 42),
    (0b000011011011, 12, 43),
    (0b000001010100, 12, 44),
    (0b000001010101, 12, 45),
    (0b000001010110, 12, 46),
    (0b000001010111, 12, 47),
    (0b000001100100, 12, 48),
    (0b000001100101, 12, 49),
    (0b000001010010, 12, 50),
    (0b000001010011, 12, 51),
    (0b000000100100, 12, 52),
    (0b000000110111, 12, 53),
    (0b000000111000, 12, 54),
    (0b000000100111, 12, 55),
    (0b000000101000, 12, 56),
    (0b000001011000, 12, 57),
    (0b000001011001, 12, 58),
    (0b000000101011, 12, 59),
    (0b000000101100, 12, 60),
    (0b000001011010, 12, 61),
    (0b000001100110, 12, 62),
    (0b000001100111, 12, 63),
];

const BLACK_MAKEUP: &[(u16, u8, u16)] = &[
    (0b0000001111, 10, 64),
    (0b000011001000, 12, 128),
    (0b000011001001, 12, 192),
    (0b000001011011, 12, 256),
    (0b000000110011, 12, 320),
    (0b000000110100, 12, 384),
    (0b000000110101, 12, 448),
    (0b0000001101100, 13, 512),
    (0b0000001101101, 13, 576),
    (0b0000001001010, 13, 640),
    (0b0000001001011, 13, 704),
    (0b0000001001100, 13, 768),
    (0b0000001001101, 13, 832),
    (0b0000001110010, 13, 896),
    (0b0000001110011, 13, 960),
    (0b0000001110100, 13, 1024),
    (0b0000001110101, 13, 1088),
    (0b0000001110110, 13, 1152),
    (0b0000001110111, 13, 1216),
    (0b0000001010010, 13, 1280),
    (0b0000001010011, 13, 1344),
    (0b0000001010100, 13, 1408),
    (0b0000001010101, 13, 1472),
    (0b0000001011010, 13, 1536),
    (0b0000001011011, 13, 1600),
    (0b0000001100100, 13, 1664),
    (0b0000001100101, 13, 1728),
];

const COMMON_MAKEUP: &[(u16, u8, u16)] = &[
    (0b00000001000, 11, 1792),
    (0b00000001100, 11, 1856),
    (0b00000001101, 11, 1920),
    (0b000000010010, 12, 1984),
    (0b000000010011, 12, 2048),
    (0b000000010100, 12, 2112),
    (0b000000010101, 12, 2176),
    (0b000000010110, 12, 2240),
    (0b000000010111, 12, 2304),
    (0b000000011100, 12, 2368),
    (0b000000011101, 12, 2432),
    (0b000000011110, 12, 2496),
    (0b000000011111, 12, 2560),
];

const TRIE_NONE: i16 = i16::MIN;
const TRIE_EOL: i16 = i16::MIN + 1;

use std::sync::OnceLock;

/// Flat 13-bit MSB-first Huffman lookup table: `(value, bit_len)` where `bit_len == 0` means invalid.
struct FastLut {
    bits: u32,
    entries: Vec<(i16, u8)>,
}

impl FastLut {
    fn from_codes(bits: u32, slices: &[&[(u16, u8, u16)]], extras: &[(u16, u8, i16)]) -> Self {
        let size = 1usize << bits;
        let mut entries = vec![(TRIE_NONE, 0u8); size];
        let mut insert = |code: u16, len: u8, val: i16| {
            let l = len as u32;
            if l == 0 || l > bits {
                return;
            }
            let shift = bits - l;
            let base = (code as usize) << shift;
            let count = 1usize << shift;
            for slot in &mut entries[base..base + count] {
                *slot = (val, len);
            }
        };
        for slice in slices {
            for &(c, l, v) in *slice {
                insert(c, l, v as i16);
            }
        }
        for &(c, l, v) in extras {
            insert(c, l, v);
        }
        Self { bits, entries }
    }

    #[inline(always)]
    fn decode(&self, br: &mut MsbBitReader<'_>) -> Option<i16> {
        let rem = br.remaining();
        if rem == 0 {
            return None;
        }
        let idx = br.peek_top(self.bits);
        let (val, len) = unsafe { *self.entries.get_unchecked(idx) };
        if len == 0 || (len as usize) > rem {
            return None;
        }
        br.consume(len as usize);
        Some(val)
    }
}

struct CcittLuts {
    white: FastLut,
    black: FastLut,
    mode: FastLut,
}

fn ccitt_luts() -> &'static CcittLuts {
    static LUTS: OnceLock<CcittLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let eol = [(0b000000000001u16, 12u8, TRIE_EOL)];
        let white = FastLut::from_codes(12, &[WHITE_TERM, WHITE_MAKEUP, COMMON_MAKEUP], &eol);
        let black = FastLut::from_codes(13, &[BLACK_TERM, BLACK_MAKEUP, COMMON_MAKEUP], &eol);
        let mode_codes: &[(u16, u8, i16)] = &[
            (0b1, 1, 0),
            (0b011, 3, 1),
            (0b010, 3, -1),
            (0b001, 3, 100),
            (0b0001, 4, 101),
            (0b000011, 6, 2),
            (0b000010, 6, -2),
            (0b0000011, 7, 3),
            (0b0000010, 7, -3),
            (0b000000000001, 12, TRIE_EOL),
        ];
        let mode = FastLut::from_codes(12, &[], mode_codes);
        CcittLuts { white, black, mode }
    })
}

struct MsbBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> MsbBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len() * 8,
        }
    }

    #[inline(always)]
    fn remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    #[inline(always)]
    fn consume(&mut self, n: usize) {
        self.bit_pos += n;
    }

    /// Peek up to 24 MSB-first bits, zero-padded past EOF (fast branch-free u32 load).
    #[inline(always)]
    fn peek_top(&self, bits: u32) -> usize {
        let byte_idx = self.bit_pos >> 3;
        let bit_off = (self.bit_pos & 7) as u32;
        let raw = if byte_idx + 4 <= self.data.len() {
            u32::from_be_bytes([
                self.data[byte_idx],
                self.data[byte_idx + 1],
                self.data[byte_idx + 2],
                self.data[byte_idx + 3],
            ])
        } else {
            let mut b = [0u8; 4];
            let avail = self.data.len().saturating_sub(byte_idx).min(4);
            b[..avail].copy_from_slice(&self.data[byte_idx..byte_idx + avail]);
            u32::from_be_bytes(b)
        };
        ((raw << bit_off) >> (32 - bits)) as usize
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Option<u8> {
        if self.bit_pos >= self.total_bits {
            return None;
        }
        let byte = self.data[self.bit_pos >> 3];
        let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Some(bit)
    }

    #[inline(always)]
    fn peek_bits(&self, n: usize) -> Option<u32> {
        if self.bit_pos + n > self.total_bits {
            return None;
        }
        Some(self.peek_top(n as u32) as u32)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }
}

#[inline(always)]
fn decode_run(br: &mut MsbBitReader<'_>, lut: &FastLut) -> Option<i32> {
    let mut total = 0i32;
    for _ in 0..8192 {
        let v = lut.decode(br)?;
        if v == TRIE_EOL {
            return Some(-2); // EOL
        }
        total += v as i32;
        if v < 64 {
            return Some(total);
        }
    }
    Some(total)
}

/// Skip optional fill zeros + 12-bit EOL (000000000001). Returns true if EOL consumed.
fn try_consume_eol(br: &mut MsbBitReader<'_>) -> bool {
    let saved = br.bit_pos;
    let mut zeros = 0usize;
    while let Some(b) = br.read_bit() {
        if b == 0 {
            zeros += 1;
            if zeros > 64 {
                br.bit_pos = saved;
                return false;
            }
        } else {
            if zeros >= 11 {
                return true;
            }
            br.bit_pos = saved;
            return false;
        }
    }
    br.bit_pos = saved;
    false
}

/// Record a black run `[start, end)` into the sparse changing-element list `changes`,
/// merging contiguous black runs produced by Pass mode so even indices are white->black
/// transitions and odd indices are black->white transitions.
#[inline(always)]
fn push_black_run(changes: &mut Vec<usize>, start: usize, end: usize) {
    if end <= start {
        return;
    }
    if let Some(last) = changes.last_mut() {
        if *last == start {
            *last = end;
            return;
        }
    }
    changes.push(start);
    changes.push(end);
}

/// O(1)-amortized lookup of changing elements `(b1, b2)` on the sparse reference line
/// (which is terminated by 3 sentinels `[cols, cols, cols]`).
#[inline(always)]
fn find_b1_b2_sparse(ref_changes: &[usize], ri: &mut usize, a0: i32, color: u8) -> (usize, usize) {
    if a0 < 0 {
        // Imaginary pixel at -1 is white: first changing element >= 0 of color 1 (even index 0).
        *ri = 0;
        return (ref_changes[0], ref_changes[1]);
    }
    let mut k = *ri;
    let a0u = a0 as usize;
    while k > 0 && ref_changes[k - 1] > a0u {
        k -= 1;
    }
    while ref_changes[k] <= a0u {
        k += 1;
    }
    // Even index = transition to black (1); odd index = transition to white (0).
    // Need opposite of `color`: if color == 0 need even (`0`), if color == 1 need odd (`1`).
    if (k & 1) != (color as usize) {
        k += 1;
    }
    *ri = k;
    (ref_changes[k], ref_changes[k + 1])
}

/// Write packed row directly from sparse black runs `[s, e)` into `out` (SIMD-friendly byte fills!).
#[inline]
fn pack_sparse_row(changes: &[usize], cols: usize, black_is_1: bool, out: &mut Vec<u8>) {
    let row_bytes = (cols + 7) >> 3;
    let base = out.len();
    // Default PDF CCITT: white = 1 (0xFF), black = 0 (0x00); BlackIs1 = true: white = 0, black = 1.
    let bg_byte: u8 = if black_is_1 { 0x00 } else { 0xFF };
    out.resize(base + row_bytes, bg_byte);
    let row = &mut out[base..base + row_bytes];
    if !black_is_1 {
        // Clear bits in `[s, e)`
        for pair in changes.chunks_exact(2) {
            let s = pair[0];
            let e = pair[1].min(cols);
            if s >= e {
                continue;
            }
            let sb = s >> 3;
            let eb = (e - 1) >> 3;
            let smask = 0xFFu8 >> (s & 7);
            let emask = 0xFFu8 << (7 - ((e - 1) & 7));
            if sb == eb {
                row[sb] &= !(smask & emask);
            } else {
                row[sb] &= !smask;
                if sb + 1 < eb {
                    row[sb + 1..eb].fill(0x00);
                }
                row[eb] &= !emask;
            }
        }
        // Clear trailing pad bits beyond `cols`? PDF spec ignores padding bits, leave 0xFF or mask cleanly
        let rem = cols & 7;
        if rem != 0 {
            let tail_mask = 0xFFu8 << (8 - rem);
            row[row_bytes - 1] &= tail_mask;
        }
    } else {
        // Set bits in `[s, e)`
        for pair in changes.chunks_exact(2) {
            let s = pair[0];
            let e = pair[1].min(cols);
            if s >= e {
                continue;
            }
            let sb = s >> 3;
            let eb = (e - 1) >> 3;
            let smask = 0xFFu8 >> (s & 7);
            let emask = 0xFFu8 << (7 - ((e - 1) & 7));
            if sb == eb {
                row[sb] |= smask & emask;
            } else {
                row[sb] |= smask;
                if sb + 1 < eb {
                    row[sb + 1..eb].fill(0xFF);
                }
                row[eb] |= emask;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CcittParams {
    pub k: i64,
    pub columns: usize,
    pub rows: usize,
    pub black_is_1: bool,
    pub encoded_byte_align: bool,
    pub end_of_line: bool,
    pub end_of_block: bool,
}

pub fn decode_ccitt(input: &[u8], params: CcittParams, max_out: usize) -> Result<Vec<u8>> {
    let cols = params.columns;
    if cols == 0 || cols > 16_777_216 {
        return Err(PdfError::Limit(format!("ccitt: invalid /Columns {cols}")));
    }
    let row_bytes = (cols + 7) / 8;
    if row_bytes > max_out {
        return Err(PdfError::Limit(format!("ccitt: row_bytes {row_bytes} exceeds budget")));
    }
    let max_rows_by_mem = (max_out / row_bytes.max(1)).min(16_777_216);
    let target_rows = if params.rows > 0 && !params.end_of_block {
        params.rows.min(max_rows_by_mem)
    } else {
        max_rows_by_mem
    };

    let luts = ccitt_luts();
    let mut br = MsbBitReader::new(input);
    let mut ref_changes: Vec<usize> = vec![cols, cols, cols];
    let mut cur_changes: Vec<usize> = Vec::with_capacity(256);

    let init_cap = if params.rows > 0 && params.rows <= 8192 {
        params.rows.saturating_mul(row_bytes).min(max_out)
    } else {
        (input.len() * 8).min(max_out).min(1 << 20)
    };
    let mut out = Vec::with_capacity(init_cap);

    let mut row_idx = 0usize;
    while row_idx < target_rows {
        if br.remaining() == 0 {
            break;
        }
        if params.k < 0 {
            if params.encoded_byte_align {
                br.align_byte();
            }
            if params.end_of_block
                && (br.peek_bits(24) == Some(0x001001) || br.peek_bits(12) == Some(0x001))
            {
                break;
            }
            cur_changes.clear();
            if !decode_2d_line_sparse(&mut br, &ref_changes, &mut cur_changes, cols, luts) {
                break;
            }
            pack_sparse_row(&cur_changes, cols, params.black_is_1, &mut out);
            cur_changes.push(cols);
            cur_changes.push(cols);
            cur_changes.push(cols);
            std::mem::swap(&mut ref_changes, &mut cur_changes);
            row_idx += 1;
        } else {
            let consumed_eol = if params.end_of_line {
                let ok = try_consume_eol(&mut br);
                if !ok && params.encoded_byte_align {
                    br.align_byte();
                    try_consume_eol(&mut br)
                } else {
                    ok
                }
            } else {
                if params.encoded_byte_align {
                    br.align_byte();
                }
                try_consume_eol(&mut br)
            };
            if br.remaining() == 0 {
                break;
            }
            let is_1d = if params.k == 0 {
                if params.end_of_block && consumed_eol && br.peek_bits(12) == Some(0x001) {
                    let saved = br.bit_pos;
                    if try_consume_eol(&mut br) && br.peek_bits(12) == Some(0x001) {
                        break;
                    }
                    br.bit_pos = saved;
                }
                true
            } else {
                // ITU-T T.4 §4.2.1.2 (Group 3 mixed 1-D/2-D, `K > 0`): the 1-bit row tag
                // (`1` = 1-D, `0` = 2-D) is ALWAYS present at the start of every row, whether or
                // not optional EOL markers are included (`ccitt_mixto` & `ccitt_mixto_bytes`).
                match br.read_bit() {
                    Some(1) => {
                        if params.end_of_block && consumed_eol && br.peek_bits(12) == Some(0x001) {
                            let saved = br.bit_pos;
                            if try_consume_eol(&mut br) && br.read_bit() == Some(1) {
                                break;
                            }
                            br.bit_pos = saved;
                        }
                        true
                    }
                    Some(0) => false,
                    _ => break,
                }
            };

            cur_changes.clear();
            let ok = if is_1d {
                decode_1d_line_sparse(&mut br, &mut cur_changes, cols, luts)
            } else {
                decode_2d_line_sparse(&mut br, &ref_changes, &mut cur_changes, cols, luts)
            };
            if !ok {
                break;
            }
            pack_sparse_row(&cur_changes, cols, params.black_is_1, &mut out);
            cur_changes.push(cols);
            cur_changes.push(cols);
            cur_changes.push(cols);
            std::mem::swap(&mut ref_changes, &mut cur_changes);
            row_idx += 1;
        }

        if out.len() >= max_out {
            return Err(PdfError::Limit("ccitt: output limit exceeded".into()));
        }
    }

    Ok(out)
}

fn decode_1d_line_sparse(
    br: &mut MsbBitReader<'_>,
    cur_changes: &mut Vec<usize>,
    cols: usize,
    luts: &CcittLuts,
) -> bool {
    let mut x = 0usize;
    let mut color = 0u8;
    while x < cols {
        let lut = if color == 0 { &luts.white } else { &luts.black };
        let Some(run) = decode_run(br, lut) else {
            return x > 0;
        };
        if run == -2 {
            return x > 0;
        }
        let r = (run as usize).min(cols - x);
        if color == 1 && r > 0 {
            push_black_run(cur_changes, x, x + r);
        }
        x += r;
        color ^= 1;
    }
    true
}

fn decode_2d_line_sparse(
    br: &mut MsbBitReader<'_>,
    ref_changes: &[usize],
    cur_changes: &mut Vec<usize>,
    cols: usize,
    luts: &CcittLuts,
) -> bool {
    let mut a0: i32 = -1;
    let mut color: u8 = 0;
    let mut ri: usize = 0;

    while (a0 as isize) < (cols as isize) {
        let Some(mode) = luts.mode.decode(br) else {
            return a0 >= 0;
        };
        if mode == TRIE_EOL {
            return a0 >= 0;
        }
        match mode {
            101 => {
                // Pass mode (P)
                let (_, b2) = find_b1_b2_sparse(ref_changes, &mut ri, a0, color);
                let start = a0.max(0) as usize;
                let end = b2.min(cols);
                if color == 1 {
                    push_black_run(cur_changes, start, end);
                }
                a0 = end as i32;
                if a0 as usize >= cols {
                    break;
                }
            }
            100 => {
                // Horizontal mode (H)
                let start = a0.max(0) as usize;
                let (l1, l2) = if color == 0 {
                    (&luts.white, &luts.black)
                } else {
                    (&luts.black, &luts.white)
                };
                let Some(r1) = decode_run(br, l1) else {
                    return false;
                };
                if r1 < 0 {
                    return false;
                }
                let a1 = (start + r1 as usize).min(cols);
                if color == 1 {
                    push_black_run(cur_changes, start, a1);
                }
                let Some(r2) = decode_run(br, l2) else {
                    return false;
                };
                if r2 < 0 {
                    return false;
                }
                let a2 = (a1 + r2 as usize).min(cols);
                if color == 0 {
                    push_black_run(cur_changes, a1, a2);
                }
                a0 = a2 as i32;
                if a0 as usize >= cols {
                    break;
                }
            }
            dv @ (-3..=3) => {
                // Vertical mode V(dv)
                let (b1, _) = find_b1_b2_sparse(ref_changes, &mut ri, a0, color);
                let a1 = ((b1 as i32) + (dv as i32)).clamp(0, cols as i32) as usize;
                let start = a0.max(0) as usize;
                if color == 1 {
                    push_black_run(cur_changes, start, a1);
                }
                a0 = a1 as i32;
                color ^= 1;
                if a0 as usize >= cols {
                    break;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Decode a raw ITU-T T.6 MMR (Group 4) bitmap for JBIG2 generic/halftone/symbol regions.
/// Returns `(packed_rows_black_is_1, bytes_consumed)`.
pub fn decode_mmr_raw(input: &[u8], width: usize, height: usize) -> Result<(Vec<u8>, usize)> {
    if width == 0 || height == 0 {
        return Ok((Vec::new(), 0));
    }
    let stride = (width + 7) / 8;
    let total_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| PdfError::Limit("jbig2 mmr: size overflow".into()))?;
    if width > 16_777_216 || height > 262_144 || total_bytes > 128 * 1024 * 1024 {
        return Err(PdfError::Limit(format!(
            "jbig2 mmr: bitmap {width}x{height} exceeds limit"
        )));
    }

    let luts = ccitt_luts();
    let mut br = MsbBitReader::new(input);
    let mut ref_changes: Vec<usize> = vec![width, width, width];
    let mut cur_changes: Vec<usize> = Vec::with_capacity(256);
    let mut out = Vec::with_capacity(total_bytes);

    for _ in 0..height {
        if br.remaining() == 0 {
            out.resize(out.len() + stride, 0);
            continue;
        }
        if br.peek_bits(24) == Some(0x001001) {
            break;
        }
        cur_changes.clear();
        if !decode_2d_line_sparse(&mut br, &ref_changes, &mut cur_changes, width, luts) {
            out.resize(out.len() + stride, 0);
            break;
        }
        pack_sparse_row(&cur_changes, width, true, &mut out);
        cur_changes.push(width);
        cur_changes.push(width);
        cur_changes.push(width);
        std::mem::swap(&mut ref_changes, &mut cur_changes);
    }
    if out.len() < total_bytes {
        out.resize(total_bytes, 0);
    }
    // Consume optional trailing EOFB (24 bits: 000000000001 000000000001) per ITU-T T.88 §6.2.6
    if br.peek_bits(24) == Some(0x001001) {
        br.bit_pos += 24;
    }
    let consumed = ((br.bit_pos + 7) / 8).min(input.len());
    Ok((out, consumed))
}
