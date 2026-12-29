// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};

/// Pure-Rust JPEG (DCTDecode) decoder supporting:
/// - Baseline DCT (SOF0) and Extended Sequential (SOF1)
/// - Progressive DCT (SOF2) with spectral selection & successive approximation (DC & AC)
/// - 1 (Gray), 3 (YCbCr -> RGB), and 4 (CMYK) components
/// - Restart intervals (DRI / RSTm)
/// - Safe error handling on missing DHT tables (`jpeg_sin_huffman`) and huge dimensions.

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const FAST_HUFF_BITS: u32 = 11;
const FAST_HUFF_SIZE: usize = 1 << FAST_HUFF_BITS;

#[derive(Clone)]
struct HuffTable {
    /// L1-resident fast LUT for all Huffman codes of length `1..=11`:
    /// `((len as u16) << 8) | (sym as u16)`, or `0` if code length > 11.
    fast: [u16; FAST_HUFF_SIZE],
    /// Combined AC Huffman + EOB + sign-extended value LUT (L1-resident, 8 KB):
    /// - `val > 0` (`(val_i16 << 8) | (run << 4) | total_bits`) if `s > 0 && huff_len + s <= 11`
    /// - `val == -((l as i32) << 1) - 1` (odd negative? No: use `i32::MIN | l` for EOB!)
    /// Encoding:
    /// - `0` => slow path (ZRL, or `huff_len + s > 11`, or `huff_len > 11`)
    /// - `entry & 0x10 != 0`? Wait: simpler! `total_bits` is in `1..=11` (bits 0..4), `run` in `0..=15` (bits 4..8),
    ///   bit 8 = `is_eob` (`1` if EOB `sym == 0x00`), bits `9..32` = signed `val`!
    ///   Since `total_bits >= 1`, EVERY fast entry is strictly non-zero!
    fast_ac: [i32; FAST_HUFF_SIZE],
    counts: [u16; 17],
    first_code: [u32; 17],
    first_sym: [u16; 17],
    symbols: Vec<u8>,
}

impl HuffTable {
    fn from_dht(bits: &[u8; 16], syms: &[u8]) -> Self {
        let mut fast = [0u16; FAST_HUFF_SIZE];
        let mut fast_ac = [0i32; FAST_HUFF_SIZE];
        let mut counts = [0u16; 17];
        let mut first_code = [0u32; 17];
        let mut first_sym = [0u16; 17];
        let mut code = 0u32;
        let mut sym_i = 0u16;
        for l in 1..=16 {
            counts[l] = bits[l - 1] as u16;
            first_code[l] = code;
            first_sym[l] = sym_i;
            if l <= FAST_HUFF_BITS as usize {
                let shift = FAST_HUFF_BITS as usize - l;
                let fill = 1usize << shift;
                for i in 0..counts[l] as usize {
                    if let Some(&sym) = syms.get(sym_i as usize + i) {
                        let entry = ((l as u16) << 8) | (sym as u16);
                        let base = ((code as usize) + i) << shift;
                        if base + fill <= FAST_HUFF_SIZE {
                            fast[base..base + fill].fill(entry);
                            let r = (sym >> 4) as i32;
                            let s = (sym & 0x0f) as usize;
                            if sym == 0x00 {
                                // Fast EOB marker directly in `fast_ac`! (bit 8 = 1, bits 0..4 = huff_len)
                                fast_ac[base..base + fill].fill(0x100 | (l as i32));
                            } else if s > 0 && l + s <= FAST_HUFF_BITS as usize {
                                let total = (l + s) as i32;
                                let extra_shift = FAST_HUFF_BITS as usize - (l + s);
                                let half = 1i32 << (s - 1);
                                let offset = -((1i32 << s) - 1);
                                for sub in 0..fill {
                                    let vbits = (sub >> extra_shift) as i32;
                                    let val = if vbits < half { vbits + offset } else { vbits };
                                    fast_ac[base + sub] = (val << 9) | (r << 4) | total;
                                }
                            }
                        }
                    }
                }
            }
            sym_i += counts[l];
            code = (code + counts[l] as u32) << 1;
        }
        Self {
            fast,
            fast_ac,
            counts,
            first_code,
            first_sym,
            symbols: syms.to_vec(),
        }
    }

    #[inline(always)]
    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8> {
        if br.bits < 16 {
            br.refill();
        }
        br.check_eof()?;
        let entry = self.fast[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
        if entry != 0 {
            let len = (entry >> 8) as u32;
            br.consume(len);
            return Ok((entry & 0xff) as u8);
        }
        self.decode_slow(br)
    }

    /// Next symbol, or `-1` if the bits ahead are no code of this table (no error value is built:
    /// a speculative reader meets many of those before it falls into step).
    #[inline(always)]
    fn symbol(&self, br: &mut JpegBitReader<'_>) -> i32 {
        if br.bits < 16 {
            br.refill();
        }
        let entry = self.fast[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
        if entry != 0 {
            br.consume((entry >> 8) as u32);
            return (entry & 0xff) as i32;
        }
        for l in (FAST_HUFF_BITS as usize + 1)..=16 {
            let cnt = self.counts[l] as u32;
            if cnt == 0 {
                continue;
            }
            let code = (br.buf >> (64 - l as u32)) as u32;
            if code >= self.first_code[l] && code - self.first_code[l] < cnt {
                let idx = self.first_sym[l] as usize + (code - self.first_code[l]) as usize;
                br.consume(l as u32);
                return self.symbols.get(idx).map_or(-1, |&v| v as i32);
            }
        }
        -1
    }

    #[cold]
    #[inline(never)]
    fn decode_slow(&self, br: &mut JpegBitReader<'_>) -> Result<u8> {
        for l in (FAST_HUFF_BITS as usize + 1)..=16 {
            let cnt = self.counts[l] as u32;
            if cnt == 0 {
                continue;
            }
            let code = (br.buf >> (64 - l as u32)) as u32;
            if code >= self.first_code[l] && code - self.first_code[l] < cnt {
                let idx = self.first_sym[l] as usize + (code - self.first_code[l]) as usize;
                br.consume(l as u32);
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or_else(|| PdfError::Syntax("jpeg: huffman symbol OOB".into()));
            }
        }
        Err(PdfError::Syntax("jpeg: invalid huffman code".into()))
    }
}

/// 64-bit MSB-aligned SWAR register bit-reservoir for JPEG entropy decoding.
/// Invariant: valid bits occupy the top `bits` positions of `buf`; all lower `64 - bits` are 0.
struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    hit_marker: Option<u8>,
    eof_zero_bytes: usize,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            hit_marker: None,
            eof_zero_bytes: 0,
        }
    }

    #[inline]
    fn check_eof(&self) -> Result<()> {
        if self.eof_zero_bytes > 16 {
            return Err(PdfError::Syntax("jpeg: unexpected end of scan".into()));
        }
        Ok(())
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.hit_marker.is_some() || self.pos >= self.data.len() {
            self.eof_zero_bytes = self.eof_zero_bytes.saturating_add(1);
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xff {
            while self.pos < self.data.len() && self.data[self.pos] == 0xff {
                self.pos += 1;
            }
            if self.pos < self.data.len() {
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1; // byte-stuffed 0xFF
                    return 0xff;
                } else {
                    // Encountered marker: rewind before 0xFF so outer loop sees it
                    self.pos = self.pos.saturating_sub(1);
                    self.hit_marker = Some(next);
                    return 0;
                }
            }
        }
        b
    }

    /// Refill bit-reservoir to >= 57 bits using an 8-byte SWAR zero-0xFF fast-path.
    #[inline(always)]
    fn refill(&mut self) {
        if self.bits > 56 {
            return;
        }
        if self.hit_marker.is_none() && self.pos + 8 <= self.data.len() {
            let p = self.pos;
            let w = u64::from_be_bytes([
                self.data[p],
                self.data[p + 1],
                self.data[p + 2],
                self.data[p + 3],
                self.data[p + 4],
                self.data[p + 5],
                self.data[p + 6],
                self.data[p + 7],
            ]);
            // SWAR test: any byte == 0xFF <=> any byte of (!w) == 0x00.
            let inv = !w;
            if (inv.wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) == 0 {
                if self.bits == 0 {
                    self.buf = w;
                    self.bits = 64;
                    self.pos = p + 8;
                    return;
                }
                let free_bytes = ((64 - self.bits) >> 3) as usize; // 1..=7
                let free_bits = (free_bytes as u32) * 8; // 8..=56
                let drop_low = 64 - free_bits; // 8..=56
                let masked = (w >> drop_low) << drop_low;
                self.buf |= masked >> self.bits;
                self.pos = p + free_bytes;
                self.bits += free_bits;
                return;
            }
        }
        self.refill_slow();
    }

    #[cold]
    #[inline(never)]
    fn refill_slow(&mut self) {
        while self.bits <= 56 {
            let b = self.next_byte();
            self.buf |= (b as u64) << (56 - self.bits);
            self.bits += 8;
        }
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.bits = self.bits.saturating_sub(n);
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Result<u32> {
        if self.bits == 0 {
            self.refill();
        }
        self.check_eof()?;
        let bit = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.bits = self.bits.saturating_sub(1);
        Ok(bit)
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(PdfError::Syntax("jpeg: bit count > 32".into()));
        }
        if self.bits < n {
            self.refill();
        }
        self.check_eof()?;
        let v = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.bits = self.bits.saturating_sub(n);
        Ok(v)
    }

    /// Branchless ITU-T T.81 `EXTEND(RECEIVE(n), n)`.
    #[inline(always)]
    fn receive_extend(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(PdfError::Syntax("jpeg: extend bit count > 32".into()));
        }
        if self.bits < n {
            self.refill();
        }
        self.check_eof()?;
        let v = (self.buf >> (64 - n)) as i32;
        let neg_mask = !((self.buf as i64) >> 63) as i32;
        self.buf <<= n;
        self.bits = self.bits.saturating_sub(n);
        Ok(v + (neg_mask & (-1i32).wrapping_shl(n).wrapping_add(1)))
    }

    fn reset_restart(&mut self) {
        self.buf = 0;
        self.bits = 0;
        self.eof_zero_bytes = 0;
        if let Some(m) = self.hit_marker.take() {
            if (0xd0..=0xd7).contains(&m) && self.pos + 2 <= self.data.len() {
                self.pos += 2;
            }
        } else {
            // Skip ahead to RST marker if present
            while self.pos + 1 < self.data.len() {
                if self.data[self.pos] == 0xff && (0xd0..=0xd7).contains(&self.data[self.pos + 1])
                {
                    self.pos += 2;
                    break;
                }
                self.pos += 1;
            }
        }
    }

    /// Position, in bits, of the next unread bit in the raw byte-stuffed data, or `u64::MAX` once
    /// the reader has consumed bits past the end of the entropy-coded data.
    fn raw_bit_pos(&self) -> u64 {
        let phantom = (self.eof_zero_bytes as u64) * 8;
        let bits = self.bits as u64;
        if phantom > bits {
            return u64::MAX;
        }
        // The unread real bits are the tail of the last data bytes loaded before `pos`; a stuffed
        // `FF 00` pair is one data byte.
        let real = bits - phantom;
        let mut p = self.pos;
        let mut need = (real + 7) / 8;
        while need > 0 && p > 0 {
            p -= 1;
            if self.data[p] == 0x00 && p > 0 && self.data[p - 1] == 0xff {
                p -= 1;
            }
            need -= 1;
        }
        (p as u64) * 8 + (8 - real % 8) % 8
    }

    /// A reader whose next bit is raw bit `bit` (a position returned by `raw_bit_pos`).
    fn at_bit(data: &'a [u8], bit: u64) -> Self {
        let mut br = Self::new(data, (bit / 8) as usize);
        let skip = (bit % 8) as u32;
        if skip > 0 {
            br.refill();
            br.consume(skip);
        }
        br
    }

    fn sync_to_next_marker(&mut self) -> usize {
        if self.hit_marker.is_some() {
            return self.pos;
        }
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xff && self.data[self.pos + 1] != 0x00 && self.data[self.pos + 1] != 0xff {
                return self.pos;
            }
            self.pos += 1;
        }
        self.data.len()
    }
}

#[derive(Clone)]
struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    q_id: usize,
    dc_id: usize,
    ac_id: usize,
    dc_pred: i32,
    blocks_w: usize,
    blocks_h: usize,
    /// Flat coefficient buffer (`nblocks * coeff_stride`). For sequential fallback `coeff_stride == 64`
    /// in natural 8×8 order; for progressive `coeff_stride` is 64 (`scale_shift=0`), 28 (`scale_shift=1`),
    /// or 6 (`scale_shift=2`) stored in zigzag order (`A2-CRIT-02`: 6.4× less RAM on 1/4× giant JPEGs!).
    coeffs: Vec<i16>,
    coeff_stride: usize,
    /// Exact 64-bit non-zero coefficient mask per block in zigzag order (bit `k` = coeff `k != 0`):
    /// gives O(1) `EOBRUN` refinement skip (`A2-CRIT-01`) AND bit-exact refinement for `k >= coeff_stride` (`A2-CRIT-02`)!
    nz_mask: Vec<u64>,
    /// Last `Al` seen per zigzag band (`-1` = unseen) for ITU-T T.81 G.1.1.1.1 validation.
    coef_bits: [i8; 64],
}

pub fn decode_jpeg(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let (_, _, _, out) = decode_jpeg_inner(input, 0, None, max_out)?;
    Ok(out)
}

pub fn decode_jpeg_scaled_with_ct(
    input: &[u8],
    scale_shift: usize,
    color_transform: Option<i64>,
    max_out: usize,
) -> Result<(usize, usize, usize, Vec<u8>)> {
    decode_jpeg_inner(input, scale_shift.min(2), color_transform, max_out)
}

pub fn decode_jpeg_with_parms(
    input: &[u8],
    color_transform: Option<i64>,
    max_out: usize,
) -> Result<Vec<u8>> {
    let (_, _, _, out) = decode_jpeg_inner(input, 0, color_transform, max_out)?;
    Ok(out)
}

/// Exact mathematically box-averaged JPEG decoder at `1/(1 << scale_shift)` resolution
/// (`scale_shift = 1` -> exact 2×2 box-average via 4×4 IDCT; `scale_shift = 2` -> exact 4×4 box-average via 2×2 IDCT).
/// Works identically for baseline SOF0 and progressive SOF2 JPEGs (Gray, RGB, YCbCr, CMYK, YCCK, DeviceN).
pub fn decode_jpeg_scaled(
    input: &[u8],
    scale_shift: usize,
    max_out: usize,
) -> Result<(usize, usize, usize, Vec<u8>)> {
    decode_jpeg_inner(input, scale_shift.min(2), None, max_out)
}

/// Exact 2×2 box-average of an 8×8 IDCT via exact trigonometric 4-point IDCT:
/// `0.5 * (f(2k) + f(2k+1)) = 0.5 * (inv_sqrt2 * F[0] + sum_{u=1..3} G[u] * cos((2k+1)*u*pi/8))`
/// where `G[u] = F[u]*cos(u*pi/16) - F[8-u]*cos((8-u)*pi/16)`.
#[inline]
fn idct_box_4x4(block: &[i32; 64]) -> [u8; 16] {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const C16: [f32; 8] = [
        1.0,
        0.98078528, // cos(1*pi/16)
        0.92387953, // cos(2*pi/16)
        0.83146961, // cos(3*pi/16)
        0.70710678, // cos(4*pi/16)
        0.55557023, // cos(5*pi/16)
        0.38268343, // cos(6*pi/16)
        0.19509032, // cos(7*pi/16)
    ];
    // cos((2k+1)*u*pi/8) for k=0..3, u=1..3
    const M4: [[f32; 3]; 4] = [
        [0.92387953, 0.70710678, 0.38268343],
        [0.38268343, -0.70710678, -0.92387953],
        [-0.38268343, -0.70710678, 0.92387953],
        [-0.92387953, 0.70710678, -0.38268343],
    ];
    let mut tmp = [0.0f32; 32]; // 8 rows × 4 cols
    for r in 0..8 {
        let base = r * 8;
        let b0 = block[base];
        let b1 = block[base + 1];
        let b2 = block[base + 2];
        let b3 = block[base + 3];
        let b5 = block[base + 5];
        let b6 = block[base + 6];
        let b7 = block[base + 7];
        if (b0 | b1 | b2 | b3 | b5 | b6 | b7) == 0 {
            continue;
        }
        let g0 = INV_SQRT2 * b0 as f32;
        if (b1 | b2 | b3 | b5 | b6 | b7) == 0 {
            let v = 0.5 * g0;
            let o = r * 4;
            tmp[o] = v; tmp[o + 1] = v; tmp[o + 2] = v; tmp[o + 3] = v;
            continue;
        }
        let g1 = b1 as f32 * C16[1] - b7 as f32 * C16[7];
        let g2 = b2 as f32 * C16[2] - b6 as f32 * C16[6];
        let g3 = b3 as f32 * C16[3] - b5 as f32 * C16[5];
        let o = r * 4;
        tmp[o] = 0.5 * (g0 + g1 * M4[0][0] + g2 * M4[0][1] + g3 * M4[0][2]);
        tmp[o + 1] = 0.5 * (g0 + g1 * M4[1][0] + g2 * M4[1][1] + g3 * M4[1][2]);
        tmp[o + 2] = 0.5 * (g0 + g1 * M4[2][0] + g2 * M4[2][1] + g3 * M4[2][2]);
        tmp[o + 3] = 0.5 * (g0 + g1 * M4[3][0] + g2 * M4[3][1] + g3 * M4[3][2]);
    }
    let mut out = [0u8; 16];
    for c in 0..4 {
        let g0 = INV_SQRT2 * tmp[c];
        let g1 = tmp[4 + c] * C16[1] - tmp[28 + c] * C16[7];
        let g2 = tmp[8 + c] * C16[2] - tmp[24 + c] * C16[6];
        let g3 = tmp[12 + c] * C16[3] - tmp[20 + c] * C16[5];
        for k in 0..4 {
            let v = 0.5 * (g0 + g1 * M4[k][0] + g2 * M4[k][1] + g3 * M4[k][2]) + 128.0;
            out[k * 4 + c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Exact 4×4 box-average of an 8×8 IDCT into 2×2 output pixels (even AC terms vanish identically!).
#[inline]
fn idct_box_2x2(block: &[i32; 64]) -> [u8; 4] {
    const DC_S: f32 = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
    const W1: f32 = 0.32036443;
    const W3: f32 = -0.11249703;
    const W5: f32 = 0.07516811;
    const W7: f32 = -0.06372445;
    // Ultra-fast 4-coeff shortcut when only `k <= 5` (`r < 2, c < 2`) were populated!
    if (block[3] | block[5] | block[7] | block[16] | block[24] | block[40] | block[56]) == 0
        && (block[17] | block[25] | block[41] | block[57]) == 0
    {
        let r0_dc = DC_S * block[0] as f32;
        let r0_d = W1 * block[1] as f32;
        let t00 = r0_dc + r0_d;
        let t01 = r0_dc - r0_d;
        let r1_dc = DC_S * block[8] as f32;
        let r1_d = W1 * block[9] as f32;
        let t10 = r1_dc + r1_d;
        let t11 = r1_dc - r1_d;
        let c0_dc = DC_S * t00 + 128.0;
        let c0_d = W1 * t10;
        let c1_dc = DC_S * t01 + 128.0;
        let c1_d = W1 * t11;
        return [
            (c0_dc + c0_d).round().clamp(0.0, 255.0) as u8,
            (c1_dc + c1_d).round().clamp(0.0, 255.0) as u8,
            (c0_dc - c0_d).round().clamp(0.0, 255.0) as u8,
            (c1_dc - c1_d).round().clamp(0.0, 255.0) as u8,
        ];
    }
    let mut tmp = [0.0f32; 16]; // 8 rows × 2 cols
    for r in 0..8 {
        let base = r * 8;
        let dc = DC_S * block[base] as f32;
        let diff = W1 * block[base + 1] as f32
            + W3 * block[base + 3] as f32
            + W5 * block[base + 5] as f32
            + W7 * block[base + 7] as f32;
        tmp[r * 2] = dc + diff;
        tmp[r * 2 + 1] = dc - diff;
    }
    let mut out = [0u8; 4];
    for c in 0..2 {
        let dc = DC_S * tmp[c];
        let diff = W1 * tmp[2 + c] + W3 * tmp[6 + c] + W5 * tmp[10 + c] + W7 * tmp[14 + c];
        out[c] = (dc + diff + 128.0).round().clamp(0.0, 255.0) as u8;
        out[2 + c] = (dc - diff + 128.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

thread_local! {
    /// How to read a scan without restart markers: 0, as it suits; 1, in order; 2, with the
    /// parallel readers whenever the image is large enough.
    static SCAN_MODE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static SCAN_WAS_PARALLEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// For tests: decodes with the entropy-coded data read in order (`parallel == false`) or by the
/// self-synchronising parallel readers; the last value tells whether those did the work.
#[doc(hidden)]
pub fn decode_jpeg_probe(
    input: &[u8],
    scale_shift: usize,
    parallel: bool,
) -> Result<(usize, usize, usize, Vec<u8>, bool)> {
    SCAN_MODE.with(|m| m.set(if parallel { 2 } else { 1 }));
    SCAN_WAS_PARALLEL.with(|m| m.set(false));
    let res = decode_jpeg_inner(input, scale_shift.min(2), None, usize::MAX / 8);
    SCAN_MODE.with(|m| m.set(0));
    let was = SCAN_WAS_PARALLEL.with(|m| m.replace(false));
    res.map(|(w, h, n, data)| (w, h, n, data, was))
}

/// One block of an MCU in scan order: its component and that component's tables.
struct McuBlock<'a> {
    ci: usize,
    dc: &'a HuffTable,
    ac: &'a HuffTable,
}

/// What decoding the MCUs of an interleaved baseline scan into the component planes needs.
struct ScanTarget<'a> {
    mcu_w: usize,
    total_mcus: usize,
    scan_comps: &'a [usize],
    hts: &'a [(&'a HuffTable, &'a HuffTable)],
    qts: &'a [&'a [i32; 64]],
    /// Per component: plane address, plane width, horizontal and vertical sampling.
    planes: &'a [(usize, usize, usize, usize)],
    scale_shift: usize,
    max_k: usize,
}

/// Reads one MCU without keeping its coefficients; every DC difference is added to its
/// component's running sum. `false`: the bits ahead are not an MCU.
#[inline]
fn skip_mcu(br: &mut JpegBitReader<'_>, seq: &[McuBlock<'_>], dc_sum: &mut [i32; 4]) -> bool {
    for b in seq {
        let t = b.dc.symbol(br);
        if !(0..=15).contains(&t) {
            return false;
        }
        if t > 0 {
            let t = t as u32;
            if br.bits < t {
                br.refill();
            }
            let v = (br.buf >> (64 - t)) as i32;
            let neg_mask = !((br.buf as i64) >> 63) as i32;
            br.consume(t);
            let diff = v + (neg_mask & (-1i32).wrapping_shl(t).wrapping_add(1));
            dc_sum[b.ci] = dc_sum[b.ci].wrapping_add(diff);
        }
        let mut k = 1usize;
        while k < 64 {
            if br.bits < 32 {
                br.refill();
            }
            let fv = b.ac.fast_ac[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
            if fv != 0 {
                br.consume((fv & 0x0f) as u32);
                if (fv & 0x100) != 0 {
                    break;
                }
                k += ((fv >> 4) & 0x0f) as usize + 1;
                continue;
            }
            let rs = b.ac.symbol(br);
            if rs < 0 {
                return false;
            }
            let r = (rs >> 4) as usize;
            let sz = (rs & 0x0f) as u32;
            if sz == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    break;
                }
            } else {
                k += r + 1;
                if br.bits < sz {
                    br.refill();
                }
                br.consume(sz);
            }
        }
    }
    br.eof_zero_bytes <= 16
}

/// Decodes MCUs `m_start..m_end` from `br`, each block dequantised, transformed and written to its
/// place in the component planes. `false` on invalid data.
fn decode_mcus_into_planes(
    br: &mut JpegBitReader<'_>,
    dc_preds: &mut [i32; 4],
    m_start: usize,
    m_end: usize,
    g: &ScanTarget<'_>,
) -> bool {
    let max_k = g.max_k;
    for mi in m_start..m_end {
        let my = mi / g.mcu_w;
        let mx = mi - my * g.mcu_w;
        for (si, &ci) in g.scan_comps.iter().enumerate() {
            let (dc_ht, ac_ht) = g.hts[si];
            let qt = g.qts[si];
            let (base_ptr, pw, hs, vs) = g.planes[ci];
            let mut dc_pred = dc_preds[ci];
            for vy in 0..vs {
                let by = my * vs + vy;
                for hx in 0..hs {
                    let bx = mx * hs + hx;
                    let mut deq = [0i32; 64];
                    let Ok(t) = dc_ht.decode(br) else {
                        return false;
                    };
                    if t > 15 {
                        return false;
                    }
                    let Ok(diff) = br.receive_extend(t as u32) else {
                        return false;
                    };
                    dc_pred += diff;
                    deq[0] = dc_pred * qt[0];
                    let mut k = 1usize;
                    while k < 64 {
                        if br.bits < 16 {
                            br.refill();
                        }
                        let fv = ac_ht.fast_ac[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
                        if fv != 0 {
                            br.consume((fv & 0x0f) as u32);
                            if (fv & 0x100) != 0 {
                                break;
                            }
                            k += ((fv >> 4) & 0x0f) as usize;
                            if k >= 64 {
                                break;
                            }
                            if k <= max_k {
                                let zz = ZIGZAG[k];
                                deq[zz] = (fv >> 9) * qt[zz];
                            }
                            k += 1;
                            continue;
                        }
                        let Ok(rs) = ac_ht.decode(br) else {
                            return false;
                        };
                        let r = (rs >> 4) as usize;
                        let s = (rs & 0x0f) as u32;
                        if s == 0 {
                            if r == 15 {
                                k += 16;
                            } else {
                                break;
                            }
                        } else {
                            k += r;
                            if k >= 64 {
                                break;
                            }
                            if k <= max_k {
                                let Ok(v) = br.receive_extend(s) else {
                                    return false;
                                };
                                let zz = ZIGZAG[k];
                                deq[zz] = v * qt[zz];
                            } else if br.read_bits(s).is_err() {
                                return false;
                            }
                            k += 1;
                        }
                    }
                    unsafe {
                        match g.scale_shift {
                            0 => {
                                let pix = idct_8x8(&deq);
                                for y in 0..8 {
                                    let dst = (base_ptr as *mut u8).add((by * 8 + y) * pw + bx * 8);
                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 8), dst, 8);
                                }
                            }
                            1 => {
                                let pix = idct_box_4x4(&deq);
                                for y in 0..4 {
                                    let dst = (base_ptr as *mut u8).add((by * 4 + y) * pw + bx * 4);
                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 4), dst, 4);
                                }
                            }
                            _ => {
                                let pix = idct_box_2x2(&deq);
                                for y in 0..2 {
                                    let dst = (base_ptr as *mut u8).add((by * 2 + y) * pw + bx * 2);
                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 2), dst, 2);
                                }
                            }
                        }
                    }
                }
            }
            dc_preds[ci] = dc_pred;
        }
    }
    true
}

/// End of the entropy-coded data that starts at `from`: the offset of the first `FF` that opens a
/// marker (`None` if a restart marker turns up, or no marker at all).
fn find_scan_end(input: &[u8], from: usize) -> Option<usize> {
    let mut p = from;
    let n = input.len();
    loop {
        // Eight bytes at a time until one of them is `FF`.
        while p + 8 <= n {
            let w = u64::from_le_bytes([
                input[p],
                input[p + 1],
                input[p + 2],
                input[p + 3],
                input[p + 4],
                input[p + 5],
                input[p + 6],
                input[p + 7],
            ]);
            if ((!w).wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) != 0 {
                break;
            }
            p += 8;
        }
        while p < n && input[p] != 0xff {
            p += 1;
        }
        if p + 1 >= n {
            return None;
        }
        match input[p + 1] {
            0x00 => p += 2,
            0xff => p += 1,
            0xd0..=0xd7 => return None,
            _ => return Some(p),
        }
    }
}

/// A place where a speculative reader started an MCU: raw bit position, MCUs read so far and the
/// sum of the DC differences of each component so far.
#[derive(Clone, Copy)]
struct McuMark {
    pos: u64,
    count: u32,
    dc: [i32; 4],
}

/// Entropy-coded data of a baseline scan without restart markers, decoded on all cores.
///
/// Huffman-coded data can only be read in order, but it forgives: a reader started at any byte
/// soon reads the very MCUs the real one reads. The data is cut into chunks. A reader starts at
/// each cut, marks where its first MCUs begin, and reads on (coefficients are not kept) until it
/// starts an MCU on a mark of the next chunk: from there both read the same bits. Following those
/// meetings from the start of the scan gives, for every chunk, a bit position where an MCU truly
/// starts, its index and the DC predictors there; with that each chunk is decoded for real, like a
/// restart interval. `false` (nothing is assumed about the planes then) if some reader never met
/// the next one or the data is damaged: the caller reads the scan in order instead.
fn decode_scan_speculative(
    input: &[u8],
    scan_start: usize,
    scan_end: usize,
    seq: &[McuBlock<'_>],
    g: &ScanTarget<'_>,
) -> bool {
    let scan_len = scan_end - scan_start;
    let n = (crate::pool::num_threads() * 3)
        .min(scan_len / (12 * 1024))
        .min(g.total_mcus / 256);
    if n < 4 {
        return false;
    }
    let max_marks = ((g.total_mcus / n) / 3).clamp(48, 768);
    let mut starts: Vec<usize> = Vec::with_capacity(n + 1);
    starts.push(scan_start);
    for i in 1..n {
        let mut c = scan_start + ((scan_len as u64 * i as u64) / n as u64) as usize;
        // Not on the second byte of a stuffed pair: every position must mean the same to all.
        while c < scan_end && input[c - 1] == 0xff {
            c += 1;
        }
        if c <= starts[i - 1] || c >= scan_end {
            return false;
        }
        starts.push(c);
    }
    starts.push(scan_end);

    struct Lead {
        marks: Vec<McuMark>,
        /// Where the reader stood when it stopped marking.
        resume: McuMark,
        alive: bool,
    }
    let leads: Vec<std::sync::Mutex<Option<Lead>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();

    // 1) Every reader but the first marks the starts of its first MCUs.
    crate::pool::parallel_for(n - 1, |t| {
        let i = t + 1;
        let mut br = JpegBitReader::new(input, starts[i]);
        let mut cur = McuMark {
            pos: (starts[i] as u64) * 8,
            count: 0,
            dc: [0; 4],
        };
        let mut marks = Vec::with_capacity(max_marks + 1);
        marks.push(cur);
        let mut alive = true;
        while marks.len() <= max_marks {
            let ok = skip_mcu(&mut br, seq, &mut cur.dc);
            let pos = if ok { br.raw_bit_pos() } else { u64::MAX };
            if pos == u64::MAX {
                // Not an MCU: out of step still. Try from the next byte.
                let mut byte = (cur.pos / 8) as usize + 1;
                while byte < scan_end && input[byte - 1] == 0xff {
                    byte += 1;
                }
                if byte >= scan_end {
                    alive = false;
                    break;
                }
                br = JpegBitReader::new(input, byte);
                cur.pos = (byte as u64) * 8;
            } else {
                cur.count += 1;
                cur.pos = pos;
            }
            marks.push(cur);
        }
        *leads[i].lock().unwrap() = Some(Lead {
            marks,
            resume: cur,
            alive,
        });
    });
    let leads: Vec<Option<Lead>> = leads.into_iter().map(|m| m.into_inner().unwrap()).collect();

    // 2) Every reader but the last reads on until it starts an MCU on a mark of the next chunk.
    //    `(index of that mark, MCUs read, DC sums)` in the reader's own count.
    let meetings: Vec<std::sync::Mutex<Option<(usize, u32, [i32; 4])>>> =
        (0..n - 1).map(|_| std::sync::Mutex::new(None)).collect();
    let leads_ref = &leads;
    let starts_ref = &starts;
    crate::pool::parallel_for(n - 1, |i| {
        let Some(next) = leads_ref[i + 1].as_ref() else {
            return;
        };
        let next_marks = &next.marks;
        let mut j = 0usize;
        // Positions this reader marked itself come first (a dense chunk can be shorter than the
        // stretch its reader marked).
        let mut cur = McuMark {
            pos: (starts_ref[i] as u64) * 8,
            count: 0,
            dc: [0; 4],
        };
        if i > 0 {
            let Some(own) = leads_ref[i].as_ref() else {
                return;
            };
            for m in &own.marks {
                while j < next_marks.len() && next_marks[j].pos < m.pos {
                    j += 1;
                }
                if j == next_marks.len() {
                    return;
                }
                if next_marks[j].pos == m.pos {
                    *meetings[i].lock().unwrap() = Some((j, m.count, m.dc));
                    return;
                }
            }
            if !own.alive {
                return;
            }
            cur = own.resume;
        }
        let mut br = if i == 0 {
            JpegBitReader::new(input, scan_start)
        } else {
            JpegBitReader::at_bit(input, cur.pos)
        };
        let next_start = starts_ref[i + 1];
        loop {
            if !skip_mcu(&mut br, seq, &mut cur.dc) {
                return;
            }
            cur.count += 1;
            if br.pos >= next_start {
                let pos = br.raw_bit_pos();
                if pos == u64::MAX {
                    return;
                }
                while j < next_marks.len() && next_marks[j].pos < pos {
                    j += 1;
                }
                if j == next_marks.len() {
                    return;
                }
                if next_marks[j].pos == pos {
                    *meetings[i].lock().unwrap() = Some((j, cur.count, cur.dc));
                    return;
                }
            }
        }
    });

    // 3) From the start of the scan, meeting by meeting: where each chunk truly starts.
    //    `(bit position, MCU index, DC predictors)`.
    let mut segs: Vec<(u64, usize, [i32; 4])> = Vec::with_capacity(n + 1);
    segs.push(((scan_start as u64) * 8, 0, [0; 4]));
    // The current chunk's own count and sums at its true start.
    let mut base = McuMark {
        pos: (scan_start as u64) * 8,
        count: 0,
        dc: [0; 4],
    };
    for i in 0..n - 1 {
        let Some((j, count, dc)) = *meetings[i].lock().unwrap() else {
            return false;
        };
        let Some(next) = leads[i + 1].as_ref() else {
            return false;
        };
        let (_, m_here, d_here) = segs[i];
        let (mark, m_next, d_next) = if next.marks[j].pos >= base.pos && count >= base.count {
            let mut d = d_here;
            for c in 0..4 {
                d[c] = d[c].wrapping_add(dc[c].wrapping_sub(base.dc[c]));
            }
            (next.marks[j], m_here + (count - base.count) as usize, d)
        } else {
            // The two readers met while this one was still out of step: they read alike from
            // there on, so this chunk's true start is a start for the next one too.
            let Some(m) = next.marks.iter().find(|m| m.pos == base.pos) else {
                return false;
            };
            (*m, m_here, d_here)
        };
        if m_next > g.total_mcus {
            return false;
        }
        segs.push((mark.pos, m_next, d_next));
        base = mark;
    }

    // 4) Every chunk for real, from its true start to the next one's.
    let ok = std::sync::atomic::AtomicBool::new(true);
    let segs_ref = &segs;
    crate::pool::parallel_for(n, |i| {
        let (pos, m_start, dc) = segs_ref[i];
        let m_end = if i + 1 < n { segs_ref[i + 1].1 } else { g.total_mcus };
        let mut br = JpegBitReader::at_bit(input, pos);
        let mut dc_preds = dc;
        let good = decode_mcus_into_planes(&mut br, &mut dc_preds, m_start, m_end, g)
            && (i + 1 == n || br.raw_bit_pos() == segs_ref[i + 1].0);
        if !good {
            ok.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    ok.load(std::sync::atomic::Ordering::Relaxed)
}

fn decode_jpeg_inner(
    input: &[u8],
    scale_shift: usize,
    color_transform: Option<i64>,
    max_out: usize,
) -> Result<(usize, usize, usize, Vec<u8>)> {
    #[cfg(feature = "trace")]
    let _trace_all = crate::trace::Phase::new("jpeg: whole decode");
    if input.len() < 4 {
        return Err(PdfError::Syntax("jpeg: too short".into()));
    }
    let mut pos = 0usize;
    // Find SOI (0xFF 0xD8)
    while pos + 1 < input.len() && !(input[pos] == 0xff && input[pos + 1] == 0xd8) {
        pos += 1;
    }
    if pos + 2 > input.len() {
        return Err(PdfError::Syntax("jpeg: missing SOI".into()));
    }
    pos += 2;

    let mut qtables: [Option<[i32; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];

    let mut width = 0usize;
    let mut scan_work: u64 = 0;
    let mut max_scan_work: u64 = 4_000_000;
    let mut height = 0usize;
    let mut progressive = false;
    let mut comps: Vec<Component> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut streamed_planes: Option<Vec<(usize, usize, Vec<u8>)>> = None;

    while pos + 1 < input.len() {
        // Find next 0xFF marker
        if input[pos] != 0xff {
            pos += 1;
            continue;
        }
        while pos < input.len() && input[pos] == 0xff {
            pos += 1;
        }
        if pos >= input.len() {
            break;
        }
        let marker = input[pos];
        pos += 1;

        if marker == 0xd9 {
            break; // EOI
        }
        if marker == 0x00 || marker == 0xd8 || (0xd0..=0xd7).contains(&marker) {
            continue;
        }

        if pos + 2 > input.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([input[pos], input[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > input.len() {
            return Err(PdfError::Syntax("jpeg: truncated segment".into()));
        }
        let seg = &input[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xee => {
                // APP14 Adobe marker
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xdb => {
                // DQT
                let mut i = 0;
                while i < seg.len() {
                    let pq_tq = seg[i];
                    i += 1;
                    let prec = (pq_tq >> 4) as usize;
                    let tq = (pq_tq & 0x0f) as usize;
                    if tq >= 4 {
                        return Err(PdfError::Syntax("jpeg: invalid DQT id".into()));
                    }
                    let mut qt = [0i32; 64];
                    if prec == 0 {
                        if i + 64 > seg.len() {
                            return Err(PdfError::Syntax("jpeg: truncated DQT".into()));
                        }
                        for k in 0..64 {
                            qt[ZIGZAG[k]] = seg[i + k] as i32;
                        }
                        i += 64;
                    } else {
                        if i + 128 > seg.len() {
                            return Err(PdfError::Syntax("jpeg: truncated 16-bit DQT".into()));
                        }
                        for k in 0..64 {
                            qt[ZIGZAG[k]] = u16::from_be_bytes([seg[i + k * 2], seg[i + k * 2 + 1]]) as i32;
                        }
                        i += 128;
                    }
                    qtables[tq] = Some(qt);
                }
            }
            0xc4 => {
                // DHT
                let mut i = 0;
                while i < seg.len() {
                    let tc_th = seg[i];
                    i += 1;
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0f) as usize;
                    if th >= 4 || i + 16 > seg.len() {
                        return Err(PdfError::Syntax("jpeg: invalid DHT".into()));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let nsyms: usize = bits.iter().map(|&b| b as usize).sum();
                    if i + nsyms > seg.len() {
                        return Err(PdfError::Syntax("jpeg: truncated DHT symbols".into()));
                    }
                    let ht = HuffTable::from_dht(&bits, &seg[i..i + nsyms]);
                    i += nsyms;
                    if tc == 0 {
                        dc_tables[th] = Some(ht);
                    } else {
                        ac_tables[th] = Some(ht);
                    }
                }
            }
            0xdd => {
                // DRI
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xc0 | 0xc1 | 0xc2 => {
                // SOF0 / SOF1 (sequential) or SOF2 (progressive)
                if seg.len() < 6 {
                    return Err(PdfError::Syntax("jpeg: truncated SOF".into()));
                }
                progressive = marker == 0xc2;
                let precision = seg[0];
                if precision != 8 {
                    return Err(PdfError::Unsupported(format!("jpeg: precision {precision}")));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if width == 0 || height == 0 || nf == 0 || nf > 4 || seg.len() < 6 + nf * 3 {
                    return Err(PdfError::Syntax("jpeg: invalid SOF dimensions".into()));
                }
                let out_w_est = ((width + (1usize << scale_shift) - 1) >> scale_shift).max(1);
                let out_h_est = ((height + (1usize << scale_shift) - 1) >> scale_shift).max(1);
                let out_bytes = out_w_est.saturating_mul(out_h_est).saturating_mul(nf);
                if out_bytes > max_out {
                    return Err(PdfError::Limit("jpeg: decoded image exceeds limit".into()));
                }
                comps.clear();
                max_h = 1;
                max_v = 1;
                for c in 0..nf {
                    let cid = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let hs = ((hv >> 4) as usize).max(1);
                    let vs = ((hv & 0x0f) as usize).max(1);
                    let qid = (seg[6 + c * 3 + 2] as usize).min(3);
                    max_h = max_h.max(hs);
                    max_v = max_v.max(vs);
                    comps.push(Component {
                        id: cid,
                        h_samp: hs,
                        v_samp: vs,
                        q_id: qid,
                        dc_id: 0,
                        ac_id: 0,
                        dc_pred: 0,
                        blocks_w: 0,
                        blocks_h: 0,
                        coeffs: Vec::new(),
                        coeff_stride: 64,
                        nz_mask: Vec::new(),
                        coef_bits: [-1i8; 64],
                    });
                }
                let mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = (height + max_v * 8 - 1) / (max_v * 8);
                let mut total_blocks: usize = 0;
                for comp in &mut comps {
                    comp.blocks_w = mcu_w * comp.h_samp;
                    comp.blocks_h = mcu_h * comp.v_samp;
                    let nblocks = comp.blocks_w.saturating_mul(comp.blocks_h);
                    if nblocks > 4_000_000 {
                        return Err(PdfError::Limit("jpeg: too many blocks".into()));
                    }
                    total_blocks = total_blocks.saturating_add(nblocks);
                }
                // Total working-memory budget (`A2-CRIT-02`): progressive stores only needed zigzag
                // coefficients (`6` for 1/4×, `28` for 1/2×, `64` for 1×) + 8-byte `nz_mask` per block!
                if progressive {
                    let c_stride: usize = match scale_shift {
                        0 => 64,
                        1 => 28,
                        _ => 6,
                    };
                    let bytes_per_block = c_stride * 2 + 8;
                    let coeffs_bytes = total_blocks.saturating_mul(bytes_per_block);
                    // `max_out` is the 8-bit pixel output budget; `i16` coefficients + `nz_mask` take ~2.13×
                    // plus final output (`~3.13×` total), so allow up to `5× max_out` (clamped to 32..512 MB).
                    let work_limit = max_out
                        .saturating_mul(5)
                        .max(32 * 1024 * 1024)
                        .min(512 * 1024 * 1024);
                    if coeffs_bytes.saturating_add(out_bytes) > work_limit {
                        return Err(PdfError::Limit(
                            "jpeg: progressive working memory exceeds limit".into(),
                        ));
                    }
                    for comp in &mut comps {
                        let nblocks = comp.blocks_w * comp.blocks_h;
                        comp.coeff_stride = c_stride;
                        comp.coeffs = vec![0i16; nblocks * c_stride];
                        comp.nz_mask = vec![0u64; nblocks];
                    }
                }
                // Work budget across progressive scans (`A2-CRIT-01` & `A2-MEDIO-10`):
                max_scan_work = (total_blocks as u64)
                    .saturating_mul(256)
                    .saturating_add(4_000_000)
                    .min(250_000_000);
            }
            0xda => {
                // SOS (Start of Scan)
                if comps.is_empty() || seg.is_empty() {
                    return Err(PdfError::Syntax("jpeg: SOS before SOF".into()));
                }
                let ns = seg[0] as usize;
                if seg.len() < 1 + ns * 2 + 3 {
                    return Err(PdfError::Syntax("jpeg: truncated SOS".into()));
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for s in 0..ns {
                    let cs = seg[1 + s * 2];
                    let td_ta = seg[1 + s * 2 + 1];
                    let td = ((td_ta >> 4) as usize).min(3);
                    let ta = ((td_ta & 0x0f) as usize).min(3);
                    let idx = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| PdfError::Syntax("jpeg: unknown SOS component".into()))?;
                    comps[idx].dc_id = td;
                    comps[idx].ac_id = ta;
                    comps[idx].dc_pred = 0;
                    scan_comps.push(idx);
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[1 + ns * 2 + 1] as usize;
                let ah_al = seg[1 + ns * 2 + 2];
                let ah = (ah_al >> 4) as u32;
                let al = (ah_al & 0x0f) as u32;
                if progressive && (ss > se || se >= 64 || al > 13 || ah > 14) {
                    return Err(PdfError::Syntax(
                        "jpeg: invalid progressive SOS parameters".into(),
                    ));
                }
                if progressive && scan_work >= max_scan_work {
                    break;
                }

                let mut br = JpegBitReader::new(input, pos);
                let mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = (height + max_v * 8 - 1) / (max_v * 8);

                if !progressive {
                    // Sequential baseline scan
                    let mut mcu_idx = 0usize;
                    if scan_comps.len() == 1 {
                        // ITU-T T.81 §A.2.2: non-interleaved scan (ns == 1) ALWAYS has 1×1 block per MCU,
                        // iterating over the component's actual block grid `nbw × nbh` (ignoring h_samp/v_samp)!
                        let ci = scan_comps[0];
                        let dc_ht = dc_tables[comps[ci].dc_id]
                            .as_ref()
                            .ok_or_else(|| PdfError::Syntax("jpeg: missing DC DHT".into()))?;
                        let ac_ht = ac_tables[comps[ci].ac_id]
                            .as_ref()
                            .ok_or_else(|| PdfError::Syntax("jpeg: missing AC DHT".into()))?;
                        let comp_w = (width * comps[ci].h_samp + max_h - 1) / max_h;
                        let comp_h = (height * comps[ci].v_samp + max_v - 1) / max_v;
                        let nbw = ((comp_w + 7) / 8).min(comps[ci].blocks_w);
                        let nbh = ((comp_h + 7) / 8).min(comps[ci].blocks_h);
                        // Ensure `coeffs` allocated for non-interleaved baseline scan
                        if comps[ci].coeffs.is_empty() {
                            let nblocks = comps[ci].blocks_w.saturating_mul(comps[ci].blocks_h);
                            comps[ci].coeff_stride = 64;
                            comps[ci].coeffs = vec![0i16; nblocks * 64];
                        }
                        let bw = comps[ci].blocks_w;
                        let mut dc_pred = comps[ci].dc_pred;
                        for by in 0..nbh {
                            for bx in 0..nbw {
                                if restart_interval > 0
                                    && mcu_idx > 0
                                    && mcu_idx % restart_interval == 0
                                {
                                    br.reset_restart();
                                    dc_pred = 0;
                                }
                                let boff = (by * bw + bx) * 64;
                                let block = &mut comps[ci].coeffs[boff..boff + 64];
                                block.fill(0);
                                let t = dc_ht.decode(&mut br)? as u32;
                                if t > 15 {
                                    return Err(PdfError::Syntax("jpeg: bad DC cat".into()));
                                }
                                let diff = br.receive_extend(t)?;
                                dc_pred += diff;
                                block[0] = dc_pred.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

                                let mut k = 1usize;
                                while k < 64 {
                                    let rs = ac_ht.decode(&mut br)?;
                                    let r = (rs >> 4) as usize;
                                    let s = (rs & 0x0f) as u32;
                                    if s == 0 {
                                        if r == 15 {
                                            k += 16;
                                        } else {
                                            break;
                                        }
                                    } else {
                                        k += r;
                                        if k >= 64 {
                                            break;
                                        }
                                        block[ZIGZAG[k]] = br.receive_extend(s)? as i16;
                                        k += 1;
                                    }
                                }
                                mcu_idx += 1;
                            }
                        }
                        comps[ci].dc_pred = dc_pred;
                    } else {
                        // Pre-resolve Huffman table & quantization table references once per scan
                        let mut scan_hts: Vec<(&HuffTable, &HuffTable)> =
                            Vec::with_capacity(scan_comps.len());
                        let mut scan_qts: Vec<&[i32; 64]> = Vec::with_capacity(scan_comps.len());
                        for &ci in &scan_comps {
                            let dc_ht = dc_tables[comps[ci].dc_id]
                                .as_ref()
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing DC DHT".into()))?;
                            let ac_ht = ac_tables[comps[ci].ac_id]
                                .as_ref()
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing AC DHT".into()))?;
                            let qt = qtables[comps[ci].q_id]
                                .as_ref()
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing DQT".into()))?;
                            scan_hts.push((dc_ht, ac_ht));
                            scan_qts.push(qt);
                        }
                        let max_k: usize = match scale_shift {
                            2 => 5,
                            1 => 27,
                            _ => 63,
                        };
                        let blk = 8usize >> scale_shift;
                        let total_mcus = mcu_w.saturating_mul(mcu_h);

                        // Fast path A: Multi-core parallel Restart-Interval (DRI/RST) baseline decode!
                        // Zero `comp.coeffs` allocation, scans `0xFF 0xD0..0xD7` markers in ~0.1 ms,
                        // and decodes + IDCTs all restart segments in parallel across all CPU cores!
                        let mut did_stream = false;
                        if scan_comps.len() == comps.len()
                            && restart_interval > 0
                            && total_mcus >= 256
                            && crate::pool::available_threads() >= 2
                        {
                            let n_segs = (total_mcus + restart_interval - 1) / restart_interval;
                            if n_segs >= 2 {
                                let mut seg_starts: Vec<usize> = Vec::with_capacity(n_segs + 1);
                                seg_starts.push(pos);
                                let mut scan_p = pos;
                                let mut expect_rst = 0u8;
                                while scan_p + 1 < input.len() {
                                    if input[scan_p] == 0xff {
                                        let nxt = input[scan_p + 1];
                                        if nxt == 0x00 {
                                            scan_p += 2;
                                            continue;
                                        }
                                        if nxt == 0xff {
                                            scan_p += 1;
                                            continue;
                                        }
                                        if (0xd0..=0xd7).contains(&nxt) {
                                            if nxt == 0xd0 + (expect_rst & 7) {
                                                seg_starts.push(scan_p + 2);
                                                expect_rst = expect_rst.wrapping_add(1);
                                                scan_p += 2;
                                                continue;
                                            }
                                            break;
                                        }
                                        // Any other marker (EOI / DNL / etc.) ends entropy scan
                                        break;
                                    }
                                    scan_p += 1;
                                }
                                if seg_starts.len() == n_segs {
                                    let mut spl: Vec<(usize, usize, Vec<u8>)> =
                                        Vec::with_capacity(comps.len());
                                    let mut ptrs: Vec<(usize, usize, usize, usize)> =
                                        Vec::with_capacity(comps.len());
                                    for comp in &comps {
                                        let pw = comp.blocks_w * blk;
                                        let ph = comp.blocks_h * blk;
                                        let mut plane = vec![128u8; pw * ph];
                                        ptrs.push((plane.as_mut_ptr() as usize, pw, comp.h_samp, comp.v_samp));
                                        spl.push((pw, ph, plane));
                                    }
                                    let seg_ref = &seg_starts;
                                    let target = ScanTarget {
                                        mcu_w,
                                        total_mcus,
                                        scan_comps: &scan_comps,
                                        hts: &scan_hts,
                                        qts: &scan_qts,
                                        planes: &ptrs,
                                        scale_shift,
                                        max_k,
                                    };
                                    let target_ref = &target;
                                    let ok_all = std::sync::atomic::AtomicBool::new(true);
                                    crate::pool::parallel_for(n_segs, |seg_i| {
                                        let mut lbr = JpegBitReader::new(input, seg_ref[seg_i]);
                                        let mut dc_preds = [0i32; 4];
                                        let m_start = seg_i * restart_interval;
                                        let m_end = (m_start + restart_interval).min(total_mcus);
                                        if !decode_mcus_into_planes(&mut lbr, &mut dc_preds, m_start, m_end, target_ref) {
                                            ok_all.store(false, std::sync::atomic::Ordering::Relaxed);
                                        }
                                    });
                                    if ok_all.load(std::sync::atomic::Ordering::Relaxed) {
                                        streamed_planes = Some(spl);
                                        br.pos = scan_p;
                                        did_stream = true;
                                    }
                                }
                            }
                        }

                        // No restart markers: readers started in the middle of the data fall into
                        // step by themselves (see `decode_scan_speculative`).
                        let scan_mode = SCAN_MODE.with(|m| m.get());
                        if !did_stream
                            && scan_comps.len() == comps.len()
                            && scan_comps.len() <= 4
                            && restart_interval == 0
                            && total_mcus >= 2048
                            && match scan_mode {
                                0 => crate::pool::num_threads() >= 4 && crate::pool::idle_workers() >= 3,
                                1 => false,
                                _ => crate::pool::num_threads() >= 2,
                            }
                        {
                            if let Some(scan_end) = find_scan_end(input, pos).filter(|&e| e >= pos + 64 * 1024) {
                                let mut seq: Vec<McuBlock<'_>> = Vec::new();
                                for (si, &ci) in scan_comps.iter().enumerate() {
                                    for _ in 0..comps[ci].h_samp * comps[ci].v_samp {
                                        seq.push(McuBlock {
                                            ci,
                                            dc: scan_hts[si].0,
                                            ac: scan_hts[si].1,
                                        });
                                    }
                                }
                                // Every MCU writes its own blocks: the planes need no initial value
                                // (and their pages are first touched by the workers, in parallel).
                                let mut spl: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(comps.len());
                                let mut ptrs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(comps.len());
                                for comp in &comps {
                                    let pw = comp.blocks_w * blk;
                                    let ph = comp.blocks_h * blk;
                                    let mut plane: Vec<u8> = Vec::with_capacity(pw * ph);
                                    unsafe {
                                        plane.set_len(pw * ph);
                                    }
                                    ptrs.push((plane.as_mut_ptr() as usize, pw, comp.h_samp, comp.v_samp));
                                    spl.push((pw, ph, plane));
                                }
                                let target = ScanTarget {
                                    mcu_w,
                                    total_mcus,
                                    scan_comps: &scan_comps,
                                    hts: &scan_hts,
                                    qts: &scan_qts,
                                    planes: &ptrs,
                                    scale_shift,
                                    max_k,
                                };
                                if decode_scan_speculative(input, pos, scan_end, &seq, &target) {
                                    SCAN_WAS_PARALLEL.with(|m| m.set(true));
                                    streamed_planes = Some(spl);
                                    br.pos = scan_end;
                                    did_stream = true;
                                }
                            }
                        }

                        // Fast path B: Zero-`coeffs` streaming L1/L2-cache baseline decode (`scale_shift == 0, 1, 2`)!
                        // Eliminates 30–70 MB DRAM `comp.coeffs` allocation + page-faults on EVERY baseline JPEG
                        // (`perf_images_jpeg_large`, `1449238|1`, `3949713|19`, `6024889|9`)!
                        // For `scale_shift == 0` on large images (`mcu_h >= 32`), batches 16 MCU rows into a tiny
                        // L2-resident buffer and runs 10-core parallel `idct_8x8` directly into `spl`!
                        if !did_stream && scan_comps.len() == comps.len() {
                            let mut spl: Vec<(usize, usize, Vec<u8>)> =
                                Vec::with_capacity(comps.len());
                            for comp in &comps {
                                let pw = comp.blocks_w * blk;
                                let ph = comp.blocks_h * blk;
                                spl.push((pw, ph, vec![128u8; pw * ph]));
                            }
                            // Large images go through a two-stage pipeline: this thread only reads
                            // the entropy-coded data (inherently serial) into small batches of raw
                            // coefficients, and each finished batch is handed to the pool for
                            // dequantisation and inverse transform while the next one is being read.
                            let mut mcu_blks = 0usize;
                            let mut comp_blk_off = [0usize; 4];
                            for (si, &ci) in scan_comps.iter().enumerate() {
                                comp_blk_off[si.min(3)] = mcu_blks;
                                mcu_blks += comps[ci].h_samp * comps[ci].v_samp;
                            }
                            let row_blks = mcu_w * mcu_blks;
                            let use_pipeline = scan_comps.len() <= 4
                                && mcu_h >= 8
                                && total_mcus.saturating_mul(mcu_blks) >= 2048
                                && crate::pool::available_threads() >= 2;
                            if use_pipeline {
                                // Natural-order coefficients kept per block: every one at full size,
                                // rows 0..=6 for the half-size transform (zigzag 0..=27) and rows
                                // 0..=2 for the quarter-size one (zigzag 0..=5).
                                let stride: usize = match scale_shift {
                                    0 => 64,
                                    1 => 56,
                                    _ => 24,
                                };
                                let batch_rows = (8192 / row_blks.max(1)).clamp(2, 32);
                                let batch_len = batch_rows * row_blks * stride;
                                let mut batch_a: Vec<i16> = vec![0i16; batch_len];
                                let mut batch_b: Vec<i16> = vec![0i16; batch_len];
                                let batch_ptrs =
                                    [batch_a.as_mut_ptr() as usize, batch_b.as_mut_ptr() as usize];
                                let batch_my0 = [
                                    std::sync::atomic::AtomicUsize::new(0),
                                    std::sync::atomic::AtomicUsize::new(0),
                                ];
                                let ptrs: Vec<(usize, usize, usize, usize)> = comps
                                    .iter()
                                    .enumerate()
                                    .map(|(ci, c)| {
                                        (spl[ci].2.as_mut_ptr() as usize, spl[ci].0, c.h_samp, c.v_samp)
                                    })
                                    .collect();
                                let qts_ref = &scan_qts;
                                let sc_ref = &scan_comps;
                                let ptrs_ref = &ptrs;
                                let my0_ref = &batch_my0;
                                // One MCU row of batch `which`: every block is written to its own
                                // place in the component planes.
                                let transform_row = |which: usize, dmy: usize| {
                                    let my = my0_ref[which].load(std::sync::atomic::Ordering::Acquire) + dmy;
                                    let coefs = batch_ptrs[which] as *const i16;
                                    let row_base = dmy * row_blks;
                                    for mx in 0..mcu_w {
                                        let mcu_base = row_base + mx * mcu_blks;
                                        for (si, &ci) in sc_ref.iter().enumerate() {
                                            let qt = qts_ref[si];
                                            let (base_ptr, pw, hs, vs) = ptrs_ref[ci];
                                            let mut b_i = mcu_base + comp_blk_off[si];
                                            for vy in 0..vs {
                                                let by = my * vs + vy;
                                                for hx in 0..hs {
                                                    let bx = mx * hs + hx;
                                                    let src = unsafe {
                                                        std::slice::from_raw_parts(coefs.add(b_i * stride), stride)
                                                    };
                                                    let mut deq = [0i32; 64];
                                                    for i in 0..stride {
                                                        deq[i] = (src[i] as i32) * qt[i];
                                                    }
                                                    unsafe {
                                                        match scale_shift {
                                                            0 => {
                                                                let pix = idct_8x8(&deq);
                                                                for y in 0..8 {
                                                                    let dst = (base_ptr as *mut u8).add((by * 8 + y) * pw + bx * 8);
                                                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 8), dst, 8);
                                                                }
                                                            }
                                                            1 => {
                                                                let pix = idct_box_4x4(&deq);
                                                                for y in 0..4 {
                                                                    let dst = (base_ptr as *mut u8).add((by * 4 + y) * pw + bx * 4);
                                                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 4), dst, 4);
                                                                }
                                                            }
                                                            _ => {
                                                                let pix = idct_box_2x2(&deq);
                                                                for y in 0..2 {
                                                                    let dst = (base_ptr as *mut u8).add((by * 2 + y) * pw + bx * 2);
                                                                    std::ptr::copy_nonoverlapping(pix.as_ptr().add(y * 2), dst, 2);
                                                                }
                                                            }
                                                        }
                                                    }
                                                    b_i += 1;
                                                }
                                            }
                                        }
                                    }
                                };
                                let run_a = |dmy: usize| transform_row(0, dmy);
                                let run_b = |dmy: usize| transform_row(1, dmy);
                                // Declared after everything the jobs borrow: an early return joins
                                // them before the batches and the planes go away.
                                let mut job_a: Option<crate::pool::Fork<'_>> = None;
                                let mut job_b: Option<crate::pool::Fork<'_>> = None;
                                let mut dc_preds = [0i32; 4];
                                let mut my0 = 0usize;
                                let mut batch_no = 0usize;
                                #[cfg(feature = "trace")]
                                let _trace_scan = crate::trace::Phase::new("jpeg: scan (entropy + pipeline)");
                                while my0 < mcu_h {
                                    let which = batch_no & 1;
                                    // The batch is free again once the pool has finished with it.
                                    if which == 0 {
                                        job_a = None;
                                    } else {
                                        job_b = None;
                                    }
                                    let rows_this = (mcu_h - my0).min(batch_rows);
                                    let batch_buf: &mut [i16] = unsafe {
                                        std::slice::from_raw_parts_mut(batch_ptrs[which] as *mut i16, batch_len)
                                    };
                                    for dmy in 0..rows_this {
                                        let row_base = dmy * row_blks;
                                        for mx in 0..mcu_w {
                                            if restart_interval > 0
                                                && mcu_idx > 0
                                                && mcu_idx % restart_interval == 0
                                            {
                                                br.reset_restart();
                                                dc_preds = [0i32; 4];
                                            }
                                            let mcu_base = row_base + mx * mcu_blks;
                                            for (si, &ci) in scan_comps.iter().enumerate() {
                                                let (dc_ht, ac_ht) = scan_hts[si];
                                                let n_blocks = comps[ci].h_samp * comps[ci].v_samp;
                                                let mut dc_pred = dc_preds[ci];
                                                let b0 = mcu_base + comp_blk_off[si];
                                                for b_i in b0..b0 + n_blocks {
                                                    let blk_dst = &mut batch_buf[b_i * stride..(b_i + 1) * stride];
                                                    blk_dst.fill(0);
                                                    let t = dc_ht.decode(&mut br)? as u32;
                                                    if t > 15 {
                                                        return Err(PdfError::Syntax(
                                                            "jpeg: bad DC cat".into(),
                                                        ));
                                                    }
                                                    let diff = br.receive_extend(t)?;
                                                    dc_pred += diff;
                                                    blk_dst[0] = dc_pred
                                                        .clamp(i16::MIN as i32, i16::MAX as i32)
                                                        as i16;
                                                    let mut k = 1usize;
                                                    while k < 64 {
                                                        if br.bits < 16 {
                                                            br.refill();
                                                        }
                                                        let fv = ac_ht.fast_ac
                                                            [(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
                                                        if fv != 0 {
                                                            br.consume((fv & 0x0f) as u32);
                                                            if (fv & 0x100) != 0 {
                                                                break;
                                                            }
                                                            k += ((fv >> 4) & 0x0f) as usize;
                                                            if k >= 64 {
                                                                break;
                                                            }
                                                            if k <= max_k {
                                                                blk_dst[ZIGZAG[k]] = (fv >> 9) as i16;
                                                            }
                                                            k += 1;
                                                            continue;
                                                        }
                                                        let rs = ac_ht.decode(&mut br)?;
                                                        let r = (rs >> 4) as usize;
                                                        let s = (rs & 0x0f) as u32;
                                                        if s == 0 {
                                                            if r == 15 {
                                                                k += 16;
                                                            } else {
                                                                break;
                                                            }
                                                        } else {
                                                            k += r;
                                                            if k >= 64 {
                                                                break;
                                                            }
                                                            if k <= max_k {
                                                                blk_dst[ZIGZAG[k]] =
                                                                    br.receive_extend(s)? as i16;
                                                            } else {
                                                                let _ = br.read_bits(s)?;
                                                            }
                                                            k += 1;
                                                        }
                                                    }
                                                }
                                                dc_preds[ci] = dc_pred;
                                            }
                                            mcu_idx += 1;
                                        }
                                    }
                                    batch_my0[which].store(my0, std::sync::atomic::Ordering::Release);
                                    if which == 0 {
                                        job_a = Some(crate::pool::fork(rows_this, &run_a));
                                    } else {
                                        job_b = Some(crate::pool::fork(rows_this, &run_b));
                                    }
                                    my0 += rows_this;
                                    batch_no += 1;
                                }
                                drop(job_a);
                                drop(job_b);
                            } else {
                            let mut dc_preds = [0i32; 4];
                            for my in 0..mcu_h {
                                for mx in 0..mcu_w {
                                    if restart_interval > 0
                                        && mcu_idx > 0
                                        && mcu_idx % restart_interval == 0
                                    {
                                        br.reset_restart();
                                        dc_preds = [0i32; 4];
                                    }
                                    for (si, &ci) in scan_comps.iter().enumerate() {
                                        let (dc_ht, ac_ht) = scan_hts[si];
                                        let qt = qtables[comps[ci].q_id].as_ref().unwrap();
                                        let hs = comps[ci].h_samp;
                                        let vs = comps[ci].v_samp;
                                        let (pw, _, ref mut plane) = spl[ci];
                                        let mut dc_pred = dc_preds[ci];
                                        for vy in 0..vs {
                                            let by = my * vs + vy;
                                            for hx in 0..hs {
                                                let bx = mx * hs + hx;
                                                let mut deq = [0i32; 64];
                                                let t = dc_ht.decode(&mut br)? as u32;
                                                if t > 15 {
                                                    return Err(PdfError::Syntax("jpeg: bad DC cat".into()));
                                                }
                                                let diff = br.receive_extend(t)?;
                                                dc_pred += diff;
                                                deq[0] = dc_pred * qt[0];
                                                let mut k = 1usize;
                                                while k < 64 {
                                                    if br.bits < 16 {
                                                        br.refill();
                                                    }
                                                    let fv = ac_ht.fast_ac[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
                                                    if fv != 0 {
                                                        br.consume((fv & 0x0f) as u32);
                                                        if (fv & 0x100) != 0 { break; }
                                                        k += ((fv >> 4) & 0x0f) as usize;
                                                        if k >= 64 { break; }
                                                        if k <= max_k {
                                                            let zz = ZIGZAG[k];
                                                            deq[zz] = (fv >> 9) * qt[zz];
                                                        }
                                                        k += 1;
                                                        continue;
                                                    }
                                                    let rs = ac_ht.decode(&mut br)?;
                                                    let r = (rs >> 4) as usize;
                                                    let s = (rs & 0x0f) as u32;
                                                    if s == 0 {
                                                        if r == 15 { k += 16; } else { break; }
                                                    } else {
                                                        k += r;
                                                        if k >= 64 { break; }
                                                        if k <= max_k {
                                                            let zz = ZIGZAG[k];
                                                            deq[zz] = br.receive_extend(s)? * qt[zz];
                                                        } else {
                                                            let _ = br.read_bits(s)?;
                                                        }
                                                        k += 1;
                                                    }
                                                }
                                                if scale_shift == 0 {
                                                    let pix = idct_8x8(&deq);
                                                    for y in 0..8 {
                                                        let dst_off = (by * 8 + y) * pw + bx * 8;
                                                        plane[dst_off..dst_off + 8].copy_from_slice(&pix[y * 8..y * 8 + 8]);
                                                    }
                                                } else if scale_shift == 1 {
                                                    let pix = idct_box_4x4(&deq);
                                                    for y in 0..4 {
                                                        let dst_off = (by * 4 + y) * pw + bx * 4;
                                                        plane[dst_off..dst_off + 4].copy_from_slice(&pix[y * 4..y * 4 + 4]);
                                                    }
                                                } else {
                                                    let pix = idct_box_2x2(&deq);
                                                    for y in 0..2 {
                                                        let dst_off = (by * 2 + y) * pw + bx * 2;
                                                        plane[dst_off..dst_off + 2].copy_from_slice(&pix[y * 2..y * 2 + 2]);
                                                    }
                                                }
                                            }
                                        }
                                        dc_preds[ci] = dc_pred;
                                    }
                                    mcu_idx += 1;
                                }
                            }
                            }
                            streamed_planes = Some(spl);
                            did_stream = true;
                        }

                        if !did_stream {
                            for &ci in &scan_comps {
                                if comps[ci].coeffs.is_empty() {
                                    let nblocks = comps[ci].blocks_w.saturating_mul(comps[ci].blocks_h);
                                    comps[ci].coeff_stride = 64;
                                    comps[ci].coeffs = vec![0i16; nblocks * 64];
                                }
                            }
                            for my in 0..mcu_h {
                                for mx in 0..mcu_w {
                                    if restart_interval > 0
                                        && mcu_idx > 0
                                        && mcu_idx % restart_interval == 0
                                    {
                                        br.reset_restart();
                                        for &ci in &scan_comps {
                                            comps[ci].dc_pred = 0;
                                        }
                                    }
                                    for (si, &ci) in scan_comps.iter().enumerate() {
                                        let (dc_ht, ac_ht) = scan_hts[si];
                                        let comp = &mut comps[ci];
                                        let hs = comp.h_samp;
                                        let vs = comp.v_samp;
                                        let bw = comp.blocks_w;
                                        let mut dc_pred = comp.dc_pred;
                                        for vy in 0..vs {
                                            let row_off = (my * vs + vy) * bw + mx * hs;
                                            for hx in 0..hs {
                                                let bidx = row_off + hx;
                                                let boff = bidx * 64;
                                                if boff + 64 > comp.coeffs.len() {
                                                    continue;
                                                }
                                                let block = &mut comp.coeffs[boff..boff + 64];
                                                block.fill(0);
                                                let t = dc_ht.decode(&mut br)? as u32;
                                                if t > 15 {
                                                    return Err(PdfError::Syntax(
                                                        "jpeg: bad DC cat".into(),
                                                    ));
                                                }
                                                let diff = br.receive_extend(t)?;
                                                dc_pred += diff;
                                                block[0] =
                                                    dc_pred.clamp(i16::MIN as i32, i16::MAX as i32)
                                                        as i16;

                                                let mut k = 1usize;
                                                while k < 64 {
                                                    if br.bits < 16 {
                                                        br.refill();
                                                    }
                                                    let fv = ac_ht.fast_ac[(br.buf >> (64 - FAST_HUFF_BITS)) as usize];
                                                    if fv != 0 {
                                                        br.consume((fv & 0x0f) as u32);
                                                        if (fv & 0x100) != 0 { break; }
                                                        k += ((fv >> 4) & 0x0f) as usize;
                                                        if k >= 64 { break; }
                                                        block[ZIGZAG[k]] = (fv >> 9) as i16;
                                                        k += 1;
                                                        continue;
                                                    }
                                                    let rs = ac_ht.decode(&mut br)?;
                                                    let r = (rs >> 4) as usize;
                                                    let s = (rs & 0x0f) as u32;
                                                    if s == 0 {
                                                        if r == 15 {
                                                            k += 16;
                                                        } else {
                                                            break; // EOB
                                                        }
                                                    } else {
                                                        k += r;
                                                        if k >= 64 {
                                                            break;
                                                        }
                                                        block[ZIGZAG[k]] =
                                                            br.receive_extend(s)? as i16;
                                                        k += 1;
                                                    }
                                                }
                                            }
                                        }
                                        comp.dc_pred = dc_pred;
                                    }
                                    mcu_idx += 1;
                                }
                            }
                        }
                    }
                } else {
                    // Progressive scan (SOF2): validate T.81 G.1.1.1.1 successive approximation sequence!
                    let mut seq_valid = true;
                    for &ci in &scan_comps {
                        let cbits = &comps[ci].coef_bits;
                        for k in ss..=se {
                            if ah == 0 {
                                if cbits[k] != -1 {
                                    seq_valid = false;
                                    break;
                                }
                            } else if cbits[k] != ah as i8 || al >= ah {
                                seq_valid = false;
                                break;
                            }
                        }
                    }
                    if seq_valid {
                        for &ci in &scan_comps {
                            for k in ss..=se {
                                comps[ci].coef_bits[k] = al as i8;
                            }
                        }
                        let _ = decode_progressive_scan(
                            &mut br,
                            &mut comps,
                            &scan_comps,
                            &dc_tables,
                            &ac_tables,
                            ss,
                            se,
                            ah,
                            al,
                            mcu_w,
                            mcu_h,
                            width,
                            height,
                            max_h,
                            max_v,
                            restart_interval,
                            &mut scan_work,
                            max_scan_work,
                        );
                    }
                }

                pos = br.sync_to_next_marker();
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err(PdfError::Syntax("jpeg: no image data".into()));
    }

    // Dequantize + IDCT every 8×8 block (supports exact 1/1×, 1/2×, 1/4× box-IDCT, parallelized!)
    let blk = 8usize >> scale_shift;
    let out_w = ((width + (1usize << scale_shift) - 1) >> scale_shift).max(1);
    let out_h = ((height + (1usize << scale_shift) - 1) >> scale_shift).max(1);
    let planes: Vec<(usize, usize, Vec<u8>)> = if let Some(spl) = streamed_planes {
        spl
    } else {
        let mut built = Vec::with_capacity(comps.len());
        for comp in &mut comps {
            // Take & drop `comp.coeffs` immediately after IDCTing each component so `coeffs`
            // and `planes` never coexist at 4× peak RSS (`A2-CRIT-02`)!
            let coeffs_owned = std::mem::take(&mut comp.coeffs);
            comp.nz_mask = Vec::new();
            let c_stride = comp.coeff_stride;
            let is_prog_zz = progressive;
            let qt = qtables[comp.q_id]
                .as_ref()
                .ok_or_else(|| PdfError::Syntax("jpeg: missing DQT".into()))?;
            let pw = comp.blocks_w * blk;
            let ph = comp.blocks_h * blk;
            let mut plane = Vec::with_capacity(pw * ph);
            unsafe {
                plane.set_len(pw * ph);
            }
            if coeffs_owned.is_empty() {
                plane.fill(128);
            } else if comp.blocks_h >= 16 && comp.blocks_w * comp.blocks_h >= 1024 {
                let bw_c = comp.blocks_w;
                let coeffs = &coeffs_owned;
                let row_strip = pw * blk;
                let n_threads = crate::pool::available_threads().min(comp.blocks_h);
                let b_per = (comp.blocks_h + n_threads - 1) / n_threads;
                crate::pool::parallel_chunks_mut(&mut plane, b_per * row_strip, |tid, chunk| {
                    let by0 = tid * b_per;
                    let n_by = chunk.len() / row_strip;
                    for dby in 0..n_by {
                        let by = by0 + dby;
                        for bx in 0..bw_c {
                            let mut deq = [0i32; 64];
                            let boff = (by * bw_c + bx) * c_stride;
                            let src = &coeffs[boff..boff + c_stride];
                            if is_prog_zz {
                                for k in 0..c_stride {
                                    let v = src[k];
                                    if v != 0 {
                                        let zi = ZIGZAG[k];
                                        deq[zi] = (v as i32) * qt[zi];
                                    }
                                }
                            } else {
                                for i in 0..64 {
                                    deq[i] = (src[i] as i32) * qt[i];
                                }
                            }
                            match scale_shift {
                                0 => {
                                    let pix = idct_8x8(&deq);
                                    for y in 0..8 {
                                        let dst_off = (dby * 8 + y) * pw + bx * 8;
                                        chunk[dst_off..dst_off + 8].copy_from_slice(&pix[y * 8..y * 8 + 8]);
                                    }
                                }
                                1 => {
                                    let pix = idct_box_4x4(&deq);
                                    for y in 0..4 {
                                        let dst_off = (dby * 4 + y) * pw + bx * 4;
                                        chunk[dst_off..dst_off + 4].copy_from_slice(&pix[y * 4..y * 4 + 4]);
                                    }
                                }
                                _ => {
                                    let pix = idct_box_2x2(&deq);
                                    for y in 0..2 {
                                        let dst_off = (dby * 2 + y) * pw + bx * 2;
                                        chunk[dst_off..dst_off + 2].copy_from_slice(&pix[y * 2..y * 2 + 2]);
                                    }
                                }
                            }
                        }
                    }
                });
            } else {
                for by in 0..comp.blocks_h {
                    for bx in 0..comp.blocks_w {
                        let mut deq = [0i32; 64];
                        let boff = (by * comp.blocks_w + bx) * c_stride;
                        let src = &coeffs_owned[boff..boff + c_stride];
                        if is_prog_zz {
                            for k in 0..c_stride {
                                let v = src[k];
                                if v != 0 {
                                    let zi = ZIGZAG[k];
                                    deq[zi] = (v as i32) * qt[zi];
                                }
                            }
                        } else {
                            for i in 0..64 {
                                deq[i] = (src[i] as i32) * qt[i];
                            }
                        }
                        match scale_shift {
                            0 => {
                                let pix = idct_8x8(&deq);
                                for y in 0..8 {
                                    let dst_off = (by * 8 + y) * pw + bx * 8;
                                    plane[dst_off..dst_off + 8].copy_from_slice(&pix[y * 8..y * 8 + 8]);
                                }
                            }
                            1 => {
                                let pix = idct_box_4x4(&deq);
                                for y in 0..4 {
                                    let dst_off = (by * 4 + y) * pw + bx * 4;
                                    plane[dst_off..dst_off + 4].copy_from_slice(&pix[y * 4..y * 4 + 4]);
                                }
                            }
                            _ => {
                                let pix = idct_box_2x2(&deq);
                                for y in 0..2 {
                                    let dst_off = (by * 2 + y) * pw + bx * 2;
                                    plane[dst_off..dst_off + 2].copy_from_slice(&pix[y * 2..y * 2 + 2]);
                                }
                            }
                        }
                    }
                }
            }
            drop(coeffs_owned);
            built.push((pw, ph, plane));
        }
        built
    };

    let nf = comps.len();
    let mut out = Vec::with_capacity(out_w * out_h * nf);
    unsafe {
        out.set_len(out_w * out_h * nf);
    }
    // In PDF (ISO 32000-1 Table 13): Adobe APP14 overrides `/ColorTransform` when present;
    // otherwise `/ColorTransform 0|1` overrides the default (3-comp YCbCr unless 'R','G','B'; 4-comp CMYK).
    let is_rgb_ids =
        nf == 3 && comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B';
    let is_ycbcr = nf == 3
        && if let Some(at) = adobe_transform {
            at != 0
        } else if let Some(ct) = color_transform {
            ct != 0
        } else {
            !is_rgb_ids
        };
    let is_ycck_4 = nf == 4
        && if let Some(at) = adobe_transform {
            at == 2
        } else if let Some(ct) = color_transform {
            ct != 0
        } else {
            false
        };
    let row_stride = out_w * nf;
    let h_samps: Vec<usize> = comps.iter().map(|c| c.h_samp).collect();
    let v_samps: Vec<usize> = comps.iter().map(|c| c.v_samp).collect();

    let convert_rows = |y0: usize, chunk: &mut [u8]| {
        let rows = chunk.len() / row_stride;
        for dy in 0..rows {
            let y = y0 + dy;
            let dst_row = &mut chunk[dy * row_stride..(dy + 1) * row_stride];
            if nf == 1 {
                let (pw, ph, ref p0) = planes[0];
                let sy = y.min(ph.saturating_sub(1));
                let copy_w = out_w.min(pw);
                dst_row[..copy_w].copy_from_slice(&p0[sy * pw..sy * pw + copy_w]);
            } else if nf == 3 {
                let (pw0, ph0, ref p0) = planes[0];
                let (pw1, ph1, ref p1) = planes[1];
                let (pw2, ph2, ref p2) = planes[2];
                let sy0 = ((y * v_samps[0]) / max_v).min(ph0.saturating_sub(1)) * pw0;
                let sy1 = ((y * v_samps[1]) / max_v).min(ph1.saturating_sub(1)) * pw1;
                let sy2 = ((y * v_samps[2]) / max_v).min(ph2.saturating_sub(1)) * pw2;
                let hs0 = h_samps[0];
                let hs1 = h_samps[1];
                let hs2 = h_samps[2];
                if is_ycbcr && max_h == 1 {
                    // Fast 4:4:4 YCbCr -> RGB (zero integer divisions, 16-bit fixed-point)
                    let r0 = &p0[sy0..];
                    let r1 = &p1[sy1..];
                    let r2 = &p2[sy2..];
                    let max0 = pw0.saturating_sub(1);
                    let max1 = pw1.saturating_sub(1);
                    let max2 = pw2.saturating_sub(1);
                    for x in 0..out_w {
                        let yy = (r0[x.min(max0)] as i32) << 16;
                        let cb = r1[x.min(max1)] as i32 - 128;
                        let cr = r2[x.min(max2)] as i32 - 128;
                        let o = x * 3;
                        dst_row[o] = ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255) as u8;
                        dst_row[o + 1] =
                            ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255) as u8;
                        dst_row[o + 2] = ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255) as u8;
                    }
                } else if is_ycbcr && max_h == 2 && hs0 == 2 && hs1 == 1 && hs2 == 1 {
                    // Fast 4:2:0 / 4:2:2 YCbCr -> RGB (bit-shift x >> 1, 16-bit fixed-point)
                    let r0 = &p0[sy0..];
                    let r1 = &p1[sy1..];
                    let r2 = &p2[sy2..];
                    let max0 = pw0.saturating_sub(1);
                    let max1 = pw1.saturating_sub(1);
                    let max2 = pw2.saturating_sub(1);
                    for x in 0..out_w {
                        let cx = x >> 1;
                        let yy = (r0[x.min(max0)] as i32) << 16;
                        let cb = r1[cx.min(max1)] as i32 - 128;
                        let cr = r2[cx.min(max2)] as i32 - 128;
                        let o = x * 3;
                        dst_row[o] = ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255) as u8;
                        dst_row[o + 1] =
                            ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255) as u8;
                        dst_row[o + 2] = ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255) as u8;
                    }
                } else {
                    for x in 0..out_w {
                        let sx0 = ((x * hs0) / max_h).min(pw0.saturating_sub(1));
                        let sx1 = ((x * hs1) / max_h).min(pw1.saturating_sub(1));
                        let sx2 = ((x * hs2) / max_h).min(pw2.saturating_sub(1));
                        let o = x * 3;
                        if is_ycbcr {
                            let yy = (p0[sy0 + sx0] as i32) << 16;
                            let cb = p1[sy1 + sx1] as i32 - 128;
                            let cr = p2[sy2 + sx2] as i32 - 128;
                            dst_row[o] = ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255) as u8;
                            dst_row[o + 1] =
                                ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255) as u8;
                            dst_row[o + 2] =
                                ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255) as u8;
                        } else {
                            dst_row[o] = p0[sy0 + sx0];
                            dst_row[o + 1] = p1[sy1 + sx1];
                            dst_row[o + 2] = p2[sy2 + sx2];
                        }
                    }
                }
            } else if nf == 4 {
                let (pw0, ph0, ref p0) = planes[0];
                let (pw1, ph1, ref p1) = planes[1];
                let (pw2, ph2, ref p2) = planes[2];
                let (pw3, ph3, ref p3) = planes[3];
                let sy0 = ((y * v_samps[0]) / max_v).min(ph0.saturating_sub(1)) * pw0;
                let sy1 = ((y * v_samps[1]) / max_v).min(ph1.saturating_sub(1)) * pw1;
                let sy2 = ((y * v_samps[2]) / max_v).min(ph2.saturating_sub(1)) * pw2;
                let sy3 = ((y * v_samps[3]) / max_v).min(ph3.saturating_sub(1)) * pw3;
                let is_ycck = is_ycck_4;
                let max0 = pw0.saturating_sub(1);
                let max1 = pw1.saturating_sub(1);
                let max2 = pw2.saturating_sub(1);
                let max3 = pw3.saturating_sub(1);
                let r0 = &p0[sy0..];
                let r1 = &p1[sy1..];
                let r2 = &p2[sy2..];
                let r3 = &p3[sy3..];
                if max_h == 1 {
                    // Fast 4:4:4:4 CMYK / YCCK (zero divisions, 16-bit fixed-point YCCK -> CMYK!)
                    if is_ycck {
                        for x in 0..out_w {
                            let yy = (r0[x.min(max0)] as i32) << 16;
                            let cb = r1[x.min(max1)] as i32 - 128;
                            let cr = r2[x.min(max2)] as i32 - 128;
                            let o = x * 4;
                            dst_row[o] = (255 - ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 1] =
                                (255 - ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 2] = (255 - ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 3] = r3[x.min(max3)];
                        }
                    } else {
                        for x in 0..out_w {
                            let o = x * 4;
                            dst_row[o] = r0[x.min(max0)];
                            dst_row[o + 1] = r1[x.min(max1)];
                            dst_row[o + 2] = r2[x.min(max2)];
                            dst_row[o + 3] = r3[x.min(max3)];
                        }
                    }
                } else if max_h == 2 && h_samps[0] == 2 && h_samps[1] == 1 && h_samps[2] == 1 && h_samps[3] == 2 {
                    // Fast 4:2:0:4 / 4:2:2:4 YCCK / CMYK (shift x >> 1, 16-bit fixed-point!)
                    if is_ycck {
                        for x in 0..out_w {
                            let cx = x >> 1;
                            let yy = (r0[x.min(max0)] as i32) << 16;
                            let cb = r1[cx.min(max1)] as i32 - 128;
                            let cr = r2[cx.min(max2)] as i32 - 128;
                            let o = x * 4;
                            dst_row[o] = (255 - ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 1] =
                                (255 - ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 2] = (255 - ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 3] = r3[x.min(max3)];
                        }
                    } else {
                        for x in 0..out_w {
                            let cx = x >> 1;
                            let o = x * 4;
                            dst_row[o] = r0[x.min(max0)];
                            dst_row[o + 1] = r1[cx.min(max1)];
                            dst_row[o + 2] = r2[cx.min(max2)];
                            dst_row[o + 3] = r3[x.min(max3)];
                        }
                    }
                } else {
                    for x in 0..out_w {
                        let sx0 = ((x * h_samps[0]) / max_h).min(max0);
                        let sx1 = ((x * h_samps[1]) / max_h).min(max1);
                        let sx2 = ((x * h_samps[2]) / max_h).min(max2);
                        let sx3 = ((x * h_samps[3]) / max_h).min(max3);
                        let o = x * 4;
                        if is_ycck {
                            let yy = (r0[sx0] as i32) << 16;
                            let cb = r1[sx1] as i32 - 128;
                            let cr = r2[sx2] as i32 - 128;
                            dst_row[o] = (255 - ((yy + 91881 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 1] =
                                (255 - ((yy - 22553 * cb - 46802 * cr + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 2] = (255 - ((yy + 116130 * cb + 32768) >> 16).clamp(0, 255)) as u8;
                            dst_row[o + 3] = r3[sx3];
                        } else {
                            dst_row[o] = r0[sx0];
                            dst_row[o + 1] = r1[sx1];
                            dst_row[o + 2] = r2[sx2];
                            dst_row[o + 3] = r3[sx3];
                        }
                    }
                }
            } else {
                // Arbitrary N-component JPEG (e.g., 2-channel DeviceN!)
                for x in 0..out_w {
                    let o = x * nf;
                    for c in 0..nf {
                        let (pw, ph, ref pl) = planes[c];
                        let sx = ((x * h_samps[c]) / max_h).min(pw.saturating_sub(1));
                        let sy = ((y * v_samps[c]) / max_v).min(ph.saturating_sub(1));
                        dst_row[o + c] = pl[sy * pw + sx];
                    }
                }
            }
        }
    };

    #[cfg(feature = "trace")]
    let _trace_conv = crate::trace::Phase::new("jpeg: planes -> pixels");
    if out_w * out_h >= 100_000 && out_h >= 32 {
        let n_threads = crate::pool::available_threads().min(out_h);
        let rows_per = (out_h + n_threads - 1) / n_threads;
        crate::pool::parallel_chunks_mut(&mut out, rows_per * row_stride, |tid, chunk| {
            convert_rows(tid * rows_per, chunk);
        });
    } else {
        convert_rows(0, &mut out);
    }

    Ok((out_w, out_h, nf, out))
}

#[allow(clippy::too_many_arguments)]
fn decode_progressive_scan(
    br: &mut JpegBitReader<'_>,
    comps: &mut [Component],
    scan_comps: &[usize],
    dc_tables: &[Option<HuffTable>; 4],
    ac_tables: &[Option<HuffTable>; 4],
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
    mcu_w: usize,
    mcu_h: usize,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    restart_interval: usize,
    scan_work: &mut u64,
    max_scan_work: u64,
) -> Result<()> {
    let is_dc = ss == 0 && se == 0;
    let mut eob_run = 0usize;
    let mut mcu_idx = 0usize;

    if scan_comps.len() == 1 {
        // ITU-T T.81 §A.2.2–A.2.3: ALL non-interleaved progressive scans (BOTH DC and AC!)
        // iterate over the single component's actual block dimensions `nbw × nbh`!
        let ci = scan_comps[0];
        let comp_w = (width * comps[ci].h_samp + max_h - 1) / max_h;
        let comp_h = (height * comps[ci].v_samp + max_v - 1) / max_v;
        let nbw = ((comp_w + 7) / 8).min(comps[ci].blocks_w);
        let nbh = ((comp_h + 7) / 8).min(comps[ci].blocks_h);
        let bw = comps[ci].blocks_w;

        if is_dc {
            for by in 0..nbh {
                for bx in 0..nbw {
                    if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                        br.reset_restart();
                        comps[ci].dc_pred = 0;
                    }
                    let bidx = by * bw + bx;
                    let boff = bidx * comps[ci].coeff_stride;
                    if ah == 0 {
                        let dc_ht = dc_tables[comps[ci].dc_id].as_ref().ok_or_else(|| {
                            PdfError::Syntax("jpeg: missing progressive DC DHT".into())
                        })?;
                        let t = dc_ht.decode(br)? as u32;
                        if t > 15 {
                            return Err(PdfError::Syntax("jpeg: bad progressive DC cat".into()));
                        }
                        let diff = br.receive_extend(t)?;
                        comps[ci].dc_pred += diff;
                        comps[ci].coeffs[boff] =
                            (comps[ci].dc_pred << al).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    } else {
                        let bit = br.read_bit()? as i16;
                        comps[ci].coeffs[boff] |= bit << al;
                    }
                    mcu_idx += 1;
                }
            }
        } else {
            let ac_ht = ac_tables[comps[ci].ac_id]
                .as_ref()
                .ok_or_else(|| PdfError::Syntax("jpeg: missing progressive AC DHT".into()))?;
            let comp = &mut comps[ci];
            let c_stride = comp.coeff_stride;
            for by in 0..nbh {
                for bx in 0..nbw {
                    if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                        br.reset_restart();
                        eob_run = 0;
                    }
                    let bidx = by * bw + bx;
                    let boff = bidx * c_stride;
                    let work = decode_prog_ac_block(
                        br,
                        &mut comp.coeffs[boff..boff + c_stride],
                        &mut comp.nz_mask[bidx],
                        ac_ht,
                        ss,
                        se,
                        ah,
                        al,
                        &mut eob_run,
                    )?;
                    *scan_work = scan_work.saturating_add(work);
                    if *scan_work >= max_scan_work {
                        return Ok(());
                    }
                    mcu_idx += 1;
                }
            }
        }
        return Ok(());
    }

    // Interleaved DC (or multi-component) scan
    for my in 0..mcu_h {
        for mx in 0..mcu_w {
            if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                br.reset_restart();
                for &ci in scan_comps {
                    comps[ci].dc_pred = 0;
                }
                eob_run = 0;
            }
            for &ci in scan_comps {
                let hs = comps[ci].h_samp;
                let vs = comps[ci].v_samp;
                let bw = comps[ci].blocks_w;
                let c_stride = comps[ci].coeff_stride;
                for vy in 0..vs {
                    for hx in 0..hs {
                        let bidx = (my * vs + vy) * bw + (mx * hs + hx);
                        let boff = bidx * c_stride;
                        if boff + c_stride > comps[ci].coeffs.len() {
                            continue;
                        }
                        if is_dc {
                            if ah == 0 {
                                let dc_ht = dc_tables[comps[ci].dc_id].as_ref().ok_or_else(|| {
                                    PdfError::Syntax("jpeg: missing progressive DC DHT".into())
                                })?;
                                let t = dc_ht.decode(br)? as u32;
                                if t > 15 {
                                    return Err(PdfError::Syntax("jpeg: bad progressive DC cat".into()));
                                }
                                let diff = br.receive_extend(t)?;
                                comps[ci].dc_pred += diff;
                                comps[ci].coeffs[boff] = (comps[ci].dc_pred << al)
                                    .clamp(i16::MIN as i32, i16::MAX as i32)
                                    as i16;
                            } else {
                                // DC successive approximation refinement: 1 bit!
                                let bit = br.read_bit()? as i16;
                                comps[ci].coeffs[boff] |= bit << al;
                            }
                        } else {
                            let ac_ht = ac_tables[comps[ci].ac_id].as_ref().ok_or_else(|| {
                                PdfError::Syntax("jpeg: missing progressive AC DHT".into())
                            })?;
                            let comp = &mut comps[ci];
                            let work = decode_prog_ac_block(
                                br,
                                &mut comp.coeffs[boff..boff + c_stride],
                                &mut comp.nz_mask[bidx],
                                ac_ht,
                                ss,
                                se,
                                ah,
                                al,
                                &mut eob_run,
                            )?;
                            *scan_work = scan_work.saturating_add(work);
                            if *scan_work >= max_scan_work {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            mcu_idx += 1;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_prog_ac_block(
    br: &mut JpegBitReader<'_>,
    block_zz: &mut [i16],
    nz_mask: &mut u64,
    ac_ht: &HuffTable,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
    eob_run: &mut usize,
) -> Result<u64> {
    let se = se.min(63);
    let stride = block_zz.len();
    if ah == 0 {
        if *eob_run > 0 {
            *eob_run -= 1;
            return Ok(1);
        }
        let mut work = 1u64;
        let mut k = ss;
        while k <= se {
            let rs = ac_ht.decode(br)?;
            let r = (rs >> 4) as usize;
            let s = (rs & 0x0f) as u32;
            work += 1;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    let extra = if r > 0 { br.read_bits(r as u32)? as usize } else { 0 };
                    *eob_run = ((1usize << r) + extra).saturating_sub(1);
                    break;
                }
            } else {
                k += r;
                if k > se {
                    break;
                }
                let val = br.receive_extend(s)?;
                let v = (val << al).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                if v != 0 {
                    *nz_mask |= 1u64 << k;
                    if k < stride {
                        block_zz[k] = v;
                    }
                }
                k += 1;
            }
        }
        Ok(work)
    } else {
        // Band bitmask for `[ss..=se]`: O(1) skip when `eob_run > 0` and no coeff in this band is non-zero!
        let band_mask: u64 = if se == 63 {
            u64::MAX << ss
        } else {
            ((1u64 << (se + 1)) - 1) & (u64::MAX << ss)
        };
        if *eob_run > 0 && (*nz_mask & band_mask) == 0 {
            *eob_run -= 1;
            return Ok(1);
        }
        let p1 = (1i32 << al) as i16;
        let m1 = p1.wrapping_neg();
        let mut work = 1u64;
        let mut k = ss;
        if *eob_run == 0 {
            while k <= se {
                let rs = ac_ht.decode(br)?;
                let mut r = (rs >> 4) as usize;
                let s = (rs & 0x0f) as u32;
                let mut val = 0i16;
                if s != 0 {
                    let bit = br.read_bit()?;
                    val = if bit != 0 { p1 } else { m1 };
                } else if r != 15 {
                    let extra = if r > 0 { br.read_bits(r as u32)? as usize } else { 0 };
                    *eob_run = (1usize << r) + extra;
                    break;
                }
                // Advance past `r` zero coefficients, refining non-zero ones along the way
                loop {
                    if k > se {
                        break;
                    }
                    work += 1;
                    if ((*nz_mask >> k) & 1) != 0 {
                        if br.read_bit()? != 0 && k < stride {
                            let c = &mut block_zz[k];
                            if *c > 0 {
                                *c = c.saturating_add(p1);
                            } else {
                                *c = c.saturating_add(m1);
                            }
                        }
                    } else if r == 0 {
                        if val != 0 {
                            *nz_mask |= 1u64 << k;
                            if k < stride {
                                block_zz[k] = val;
                            }
                        }
                        k += 1;
                        break;
                    } else {
                        r -= 1;
                    }
                    k += 1;
                }
            }
        }
        if *eob_run > 0 {
            let rem_mask = *nz_mask & band_mask & (u64::MAX << k);
            if rem_mask != 0 {
                while k <= se {
                    work += 1;
                    if ((*nz_mask >> k) & 1) != 0 && br.read_bit()? != 0 && k < stride {
                        let c = &mut block_zz[k];
                        if *c > 0 {
                            *c = c.saturating_add(p1);
                        } else {
                            *c = c.saturating_add(m1);
                        }
                    }
                    k += 1;
                }
            }
            *eob_run -= 1;
        }
        Ok(work)
    }
}

/// Fast exact separable 8×8 Inverse DCT via even/odd butterfly factorization + DC-only / zero-AC shortcuts.
#[inline]
fn idct_8x8(block: &[i32; 64]) -> [u8; 64] {
    const C4: f32 = 0.35355338;
    const C2: f32 = 0.46193975;
    const C6: f32 = 0.19134171;
    const C1: f32 = 0.49039263;
    const C3: f32 = 0.41573480;
    const C5: f32 = 0.27778512;
    const C7: f32 = 0.09754516;

    // Ultra-fast DC-only block shortcut (common in flat backgrounds / skies / scans)
    let mut ac_or = 0i32;
    for i in 1..64 {
        ac_or |= block[i];
    }
    if ac_or == 0 {
        let v = ((block[0] as f32) * 0.125 + 128.0).round().clamp(0.0, 255.0) as u8;
        return [v; 64];
    }

    let mut tmp = [0.0f32; 64];
    for row in 0..8 {
        let off = row * 8;
        let b0 = block[off];
        let b1 = block[off + 1];
        let b2 = block[off + 2];
        let b3 = block[off + 3];
        let b4 = block[off + 4];
        let b5 = block[off + 5];
        let b6 = block[off + 6];
        let b7 = block[off + 7];
        if (b1 | b2 | b3 | b4 | b5 | b6 | b7) == 0 {
            let dc = (b0 as f32) * C4;
            tmp[off..off + 8].fill(dc);
            continue;
        }
        let x0 = b0 as f32;
        let x1 = b1 as f32;
        let x2 = b2 as f32;
        let x3 = b3 as f32;
        let x4 = b4 as f32;
        let x5 = b5 as f32;
        let x6 = b6 as f32;
        let x7 = b7 as f32;

        let z0 = (x0 + x4) * C4;
        let z1 = (x0 - x4) * C4;
        let z2 = x2 * C2 + x6 * C6;
        let z3 = x2 * C6 - x6 * C2;
        let e0 = z0 + z2;
        let e1 = z1 + z3;
        let e2 = z1 - z3;
        let e3 = z0 - z2;

        let o0 = x1 * C1 + x3 * C3 + x5 * C5 + x7 * C7;
        let o1 = x1 * C3 - x3 * C7 - x5 * C1 - x7 * C5;
        let o2 = x1 * C5 - x3 * C1 + x5 * C7 + x7 * C3;
        let o3 = x1 * C7 - x3 * C5 + x5 * C3 - x7 * C1;

        tmp[off] = e0 + o0;
        tmp[off + 1] = e1 + o1;
        tmp[off + 2] = e2 + o2;
        tmp[off + 3] = e3 + o3;
        tmp[off + 4] = e3 - o3;
        tmp[off + 5] = e2 - o2;
        tmp[off + 6] = e1 - o1;
        tmp[off + 7] = e0 - o0;
    }

    let mut out = [0u8; 64];
    for col in 0..8 {
        let x0 = tmp[col];
        let x1 = tmp[8 + col];
        let x2 = tmp[16 + col];
        let x3 = tmp[24 + col];
        let x4 = tmp[32 + col];
        let x5 = tmp[40 + col];
        let x6 = tmp[48 + col];
        let x7 = tmp[56 + col];

        let z0 = (x0 + x4) * C4;
        let z1 = (x0 - x4) * C4;
        let z2 = x2 * C2 + x6 * C6;
        let z3 = x2 * C6 - x6 * C2;
        let e0 = z0 + z2 + 128.0;
        let e1 = z1 + z3 + 128.0;
        let e2 = z1 - z3 + 128.0;
        let e3 = z0 - z2 + 128.0;

        let o0 = x1 * C1 + x3 * C3 + x5 * C5 + x7 * C7;
        let o1 = x1 * C3 - x3 * C7 - x5 * C1 - x7 * C5;
        let o2 = x1 * C5 - x3 * C1 + x5 * C7 + x7 * C3;
        let o3 = x1 * C7 - x3 * C5 + x5 * C3 - x7 * C1;

        out[col] = (e0 + o0).round().clamp(0.0, 255.0) as u8;
        out[8 + col] = (e1 + o1).round().clamp(0.0, 255.0) as u8;
        out[16 + col] = (e2 + o2).round().clamp(0.0, 255.0) as u8;
        out[24 + col] = (e3 + o3).round().clamp(0.0, 255.0) as u8;
        out[32 + col] = (e3 - o3).round().clamp(0.0, 255.0) as u8;
        out[40 + col] = (e2 - o2).round().clamp(0.0, 255.0) as u8;
        out[48 + col] = (e1 - o1).round().clamp(0.0, 255.0) as u8;
        out[56 + col] = (e0 - o0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Fast DC-only 1/8× box-downscaling decoder for giant baseline JPEGs (> 64 MP scans).
/// Because the DCT basis at `(u=0, v=0)` is constant `1/8`, `(DC * qt[0]) / 8 + 128` equals the
/// mathematically exact 8×8 block average — zero 64-element coefficient buffers and zero IDCT!
/// Returns `(out_width, out_height, num_components, pixel_bytes)`.
pub fn decode_jpeg_downscaled_8x_with_ct(
    input: &[u8],
    color_transform: Option<i64>,
) -> Result<(usize, usize, usize, Vec<u8>)> {
    decode_jpeg_downscaled_8x_impl(input, color_transform)
}

#[allow(dead_code)]
pub fn decode_jpeg_downscaled_8x(input: &[u8]) -> Result<(usize, usize, usize, Vec<u8>)> {
    decode_jpeg_downscaled_8x_impl(input, None)
}

fn decode_jpeg_downscaled_8x_impl(
    input: &[u8],
    color_transform: Option<i64>,
) -> Result<(usize, usize, usize, Vec<u8>)> {
    if input.len() < 4 {
        return Err(PdfError::Syntax("jpeg: too short".into()));
    }
    let mut pos = 0usize;
    while pos + 1 < input.len() && !(input[pos] == 0xff && input[pos + 1] == 0xd8) {
        pos += 1;
    }
    if pos + 2 > input.len() {
        return Err(PdfError::Syntax("jpeg: missing SOI".into()));
    }
    pos += 2;

    let mut qtables: [Option<i32>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];

    struct DcComp {
        id: u8,
        h_samp: usize,
        v_samp: usize,
        q_id: usize,
        dc_id: usize,
        ac_id: usize,
        dc_pred: i32,
        blocks_w: usize,
        blocks_h: usize,
        dc_plane: Vec<u8>,
    }

    let mut width = 0usize;
    let mut scan_count = 0usize;
    let mut height = 0usize;
    let mut comps: Vec<DcComp> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;

    while pos + 1 < input.len() {
        if input[pos] != 0xff {
            pos += 1;
            continue;
        }
        while pos < input.len() && input[pos] == 0xff {
            pos += 1;
        }
        if pos >= input.len() {
            break;
        }
        let marker = input[pos];
        pos += 1;

        if marker == 0xd9 {
            break;
        }
        if marker == 0x00 || marker == 0xd8 || (0xd0..=0xd7).contains(&marker) {
            continue;
        }
        if pos + 2 > input.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([input[pos], input[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > input.len() {
            return Err(PdfError::Syntax("jpeg: truncated segment".into()));
        }
        let seg = &input[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xee => {
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xdb => {
                let mut i = 0;
                while i < seg.len() {
                    let pq_tq = seg[i];
                    i += 1;
                    let prec = (pq_tq >> 4) as usize;
                    let tq = (pq_tq & 0x0f) as usize;
                    if tq >= 4 {
                        return Err(PdfError::Syntax("jpeg: invalid DQT id".into()));
                    }
                    if prec == 0 {
                        if i + 64 > seg.len() {
                            return Err(PdfError::Syntax("jpeg: truncated DQT".into()));
                        }
                        qtables[tq] = Some(seg[i] as i32);
                        i += 64;
                    } else {
                        if i + 128 > seg.len() {
                            return Err(PdfError::Syntax("jpeg: truncated 16-bit DQT".into()));
                        }
                        qtables[tq] = Some(u16::from_be_bytes([seg[i], seg[i + 1]]) as i32);
                        i += 128;
                    }
                }
            }
            0xc4 => {
                let mut i = 0;
                while i < seg.len() {
                    let tc_th = seg[i];
                    i += 1;
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0f) as usize;
                    if th >= 4 || i + 16 > seg.len() {
                        return Err(PdfError::Syntax("jpeg: invalid DHT".into()));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let nsyms: usize = bits.iter().map(|&b| b as usize).sum();
                    if i + nsyms > seg.len() {
                        return Err(PdfError::Syntax("jpeg: truncated DHT symbols".into()));
                    }
                    let ht = HuffTable::from_dht(&bits, &seg[i..i + nsyms]);
                    i += nsyms;
                    if tc == 0 {
                        dc_tables[th] = Some(ht);
                    } else {
                        ac_tables[th] = Some(ht);
                    }
                }
            }
            0xdd => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xc0 | 0xc1 => {
                if seg.len() < 6 || seg[0] != 8 {
                    return Err(PdfError::Unsupported("jpeg: unsupported SOF for 8x decode".into()));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if width == 0 || height == 0 || nf == 0 || nf > 4 || seg.len() < 6 + nf * 3 {
                    return Err(PdfError::Syntax("jpeg: invalid SOF dimensions".into()));
                }
                comps.clear();
                max_h = 1;
                max_v = 1;
                for c in 0..nf {
                    let cid = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let hs = ((hv >> 4) as usize).max(1);
                    let vs = ((hv & 0x0f) as usize).max(1);
                    let qid = (seg[6 + c * 3 + 2] as usize).min(3);
                    max_h = max_h.max(hs);
                    max_v = max_v.max(vs);
                    comps.push(DcComp {
                        id: cid,
                        h_samp: hs,
                        v_samp: vs,
                        q_id: qid,
                        dc_id: 0,
                        ac_id: 0,
                        dc_pred: 0,
                        blocks_w: 0,
                        blocks_h: 0,
                        dc_plane: Vec::new(),
                    });
                }
                let mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = (height + max_v * 8 - 1) / (max_v * 8);
                for comp in &mut comps {
                    comp.blocks_w = mcu_w * comp.h_samp;
                    comp.blocks_h = mcu_h * comp.v_samp;
                    let nblocks = comp.blocks_w.saturating_mul(comp.blocks_h);
                    if nblocks > 32_000_000 {
                        return Err(PdfError::Limit("jpeg: too many 8x8 blocks".into()));
                    }
                    comp.dc_plane = vec![128u8; nblocks];
                }
            }
            0xc2 => {
                return Err(PdfError::Unsupported("jpeg: progressive SOF2".into()));
            }
            0xda => {
                if comps.is_empty() || seg.is_empty() {
                    return Err(PdfError::Syntax("jpeg: SOS before SOF".into()));
                }
                scan_count += 1;
                if scan_count > 128 {
                    return Err(PdfError::Limit("jpeg: too many SOS scans".into()));
                }
                let ns = seg[0] as usize;
                if seg.len() < 1 + ns * 2 + 3 {
                    return Err(PdfError::Syntax("jpeg: truncated SOS".into()));
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for s in 0..ns {
                    let cs = seg[1 + s * 2];
                    let td_ta = seg[1 + s * 2 + 1];
                    let td = ((td_ta >> 4) as usize).min(3);
                    let ta = ((td_ta & 0x0f) as usize).min(3);
                    let idx = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| PdfError::Syntax("jpeg: unknown SOS component".into()))?;
                    comps[idx].dc_id = td;
                    comps[idx].ac_id = ta;
                    comps[idx].dc_pred = 0;
                    scan_comps.push(idx);
                }
                let mut br = JpegBitReader::new(input, pos);
                let mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = (height + max_v * 8 - 1) / (max_v * 8);
                let mut mcu_idx = 0usize;
                if scan_comps.len() == 1 {
                    // ITU-T T.81 §A.2.2 (`A2-MEDIO-01`): non-interleaved scan iterates raster blocks `nbw × nbh`!
                    let ci = scan_comps[0];
                    let qt0 = qtables[comps[ci].q_id]
                        .ok_or_else(|| PdfError::Syntax("jpeg: missing DQT".into()))?;
                    let dc_ht = dc_tables[comps[ci].dc_id]
                        .as_ref()
                        .ok_or_else(|| PdfError::Syntax("jpeg: missing DC DHT".into()))?;
                    let ac_ht = ac_tables[comps[ci].ac_id]
                        .as_ref()
                        .ok_or_else(|| PdfError::Syntax("jpeg: missing AC DHT".into()))?;
                    let comp_w = (width * comps[ci].h_samp + max_h - 1) / max_h;
                    let comp_h = (height * comps[ci].v_samp + max_v - 1) / max_v;
                    let nbw = ((comp_w + 7) / 8).min(comps[ci].blocks_w);
                    let nbh = ((comp_h + 7) / 8).min(comps[ci].blocks_h);
                    let bw = comps[ci].blocks_w;
                    for by in 0..nbh {
                        for bx in 0..nbw {
                            if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                                br.reset_restart();
                                comps[ci].dc_pred = 0;
                            }
                            let bidx = by * bw + bx;
                            let t = dc_ht.decode(&mut br)? as u32;
                            if t > 15 {
                                return Err(PdfError::Syntax("jpeg: bad DC cat".into()));
                            }
                            let diff = br.receive_extend(t)?;
                            comps[ci].dc_pred += diff;
                            let dc_val = ((comps[ci].dc_pred * qt0) as f32 * 0.125 + 128.0)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            comps[ci].dc_plane[bidx] = dc_val;
                            let mut k = 1usize;
                            while k < 64 {
                                let rs = ac_ht.decode(&mut br)?;
                                let r = (rs >> 4) as usize;
                                let s = (rs & 0x0f) as u32;
                                if s == 0 {
                                    if r == 15 {
                                        k += 16;
                                    } else {
                                        break;
                                    }
                                } else {
                                    k += r;
                                    if k >= 64 {
                                        break;
                                    }
                                    let _ = br.read_bits(s)?;
                                    k += 1;
                                }
                            }
                            mcu_idx += 1;
                        }
                    }
                } else {
                for my in 0..mcu_h {
                    for mx in 0..mcu_w {
                        if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                            br.reset_restart();
                            for &ci in &scan_comps {
                                comps[ci].dc_pred = 0;
                            }
                        }
                        for &ci in &scan_comps {
                            let qt0 = qtables[comps[ci].q_id]
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing DQT".into()))?;
                            let dc_ht = dc_tables[comps[ci].dc_id]
                                .as_ref()
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing DC DHT".into()))?;
                            let ac_ht = ac_tables[comps[ci].ac_id]
                                .as_ref()
                                .ok_or_else(|| PdfError::Syntax("jpeg: missing AC DHT".into()))?;
                            let hs = comps[ci].h_samp;
                            let vs = comps[ci].v_samp;
                            let bw = comps[ci].blocks_w;
                            for vy in 0..vs {
                                for hx in 0..hs {
                                    let bidx = (my * vs + vy) * bw + (mx * hs + hx);
                                    let t = dc_ht.decode(&mut br)? as u32;
                                    if t > 15 {
                                        return Err(PdfError::Syntax("jpeg: bad DC cat".into()));
                                    }
                                    let diff = br.receive_extend(t)?;
                                    comps[ci].dc_pred += diff;
                                    let dc_val = ((comps[ci].dc_pred * qt0) as f32 * 0.125 + 128.0)
                                        .round()
                                        .clamp(0.0, 255.0) as u8;
                                    comps[ci].dc_plane[bidx] = dc_val;

                                    // Skip AC coefficients without building an 8×8 array
                                    let mut k = 1usize;
                                    while k < 64 {
                                        let rs = ac_ht.decode(&mut br)?;
                                        let r = (rs >> 4) as usize;
                                        let s = (rs & 0x0f) as u32;
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                            } else {
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if k >= 64 {
                                                break;
                                            }
                                            let _ = br.read_bits(s)?;
                                            k += 1;
                                        }
                                    }
                                }
                            }
                        }
                        mcu_idx += 1;
                    }
                }
                }
                pos = br.sync_to_next_marker();
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err(PdfError::Syntax("jpeg: no image data".into()));
    }

    let out_w = (width + 7) / 8;
    let out_h = (height + 7) / 8;
    let nf = comps.len();
    let is_rgb_ids =
        nf == 3 && comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B';
    // `A2-MEDIO-08`: honor `/ColorTransform` when Adobe APP14 is absent (ISO 32000-1 Table 13)
    let is_ycbcr = nf == 3
        && if let Some(at) = adobe_transform {
            at != 0
        } else if let Some(ct) = color_transform {
            ct != 0
        } else {
            !is_rgb_ids
        };
    let is_ycck_4 = nf == 4
        && if let Some(at) = adobe_transform {
            at == 2
        } else if let Some(ct) = color_transform {
            ct != 0
        } else {
            false
        };

    let mut out = Vec::with_capacity(out_w * out_h * nf);
    for by in 0..out_h {
        for bx in 0..out_w {
            if nf == 1 {
                let idx = by.min(comps[0].blocks_h - 1) * comps[0].blocks_w
                    + bx.min(comps[0].blocks_w - 1);
                out.push(comps[0].dc_plane[idx]);
            } else if nf == 3 {
                let mut v = [0.0f32; 3];
                for c in 0..3 {
                    let sx = ((bx * comps[c].h_samp) / max_h).min(comps[c].blocks_w - 1);
                    let sy = ((by * comps[c].v_samp) / max_v).min(comps[c].blocks_h - 1);
                    v[c] = comps[c].dc_plane[sy * comps[c].blocks_w + sx] as f32;
                }
                if is_ycbcr {
                    let yy = v[0];
                    let cb = v[1] - 128.0;
                    let cr = v[2] - 128.0;
                    out.push((yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8);
                    out.push((yy - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8);
                    out.push((yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8);
                } else {
                    out.push(v[0] as u8);
                    out.push(v[1] as u8);
                    out.push(v[2] as u8);
                }
            } else if nf == 4 {
                let mut v = [0u8; 4];
                for c in 0..4 {
                    let sx = ((bx * comps[c].h_samp) / max_h).min(comps[c].blocks_w - 1);
                    let sy = ((by * comps[c].v_samp) / max_v).min(comps[c].blocks_h - 1);
                    v[c] = comps[c].dc_plane[sy * comps[c].blocks_w + sx];
                }
                if is_ycck_4 {
                    let yy = v[0] as f32;
                    let cb = v[1] as f32 - 128.0;
                    let cr = v[2] as f32 - 128.0;
                    let c = (255.0 - (yy + 1.402 * cr)).round().clamp(0.0, 255.0) as u8;
                    let m = (255.0 - (yy - 0.344136 * cb - 0.714136 * cr))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let yv = (255.0 - (yy + 1.772 * cb)).round().clamp(0.0, 255.0) as u8;
                    out.extend_from_slice(&[c, m, yv, v[3]]);
                } else {
                    out.extend_from_slice(&v);
                }
            } else {
                for c in 0..nf {
                    let sx = ((bx * comps[c].h_samp) / max_h).min(comps[c].blocks_w - 1);
                    let sy = ((by * comps[c].v_samp) / max_v).min(comps[c].blocks_h - 1);
                    out.push(comps[c].dc_plane[sy * comps[c].blocks_w + sx]);
                }
            }
        }
    }
    Ok((out_w, out_h, nf, out))
}
