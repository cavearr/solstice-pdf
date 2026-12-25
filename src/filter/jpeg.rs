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

#[derive(Clone)]
struct HuffTable {
    counts: [u16; 17],
    first_code: [u32; 17],
    first_sym: [u16; 17],
    symbols: Vec<u8>,
}

impl HuffTable {
    fn from_dht(bits: &[u8; 16], syms: &[u8]) -> Self {
        let mut counts = [0u16; 17];
        let mut first_code = [0u32; 17];
        let mut first_sym = [0u16; 17];
        let mut code = 0u32;
        let mut sym_i = 0u16;
        for l in 1..=16 {
            counts[l] = bits[l - 1] as u16;
            first_code[l] = code;
            first_sym[l] = sym_i;
            sym_i += counts[l];
            code = (code + counts[l] as u32) << 1;
        }
        Self {
            counts,
            first_code,
            first_sym,
            symbols: syms.to_vec(),
        }
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8> {
        let mut code = 0u32;
        for l in 1..=16 {
            let bit = br.read_bit()?;
            code = (code << 1) | bit;
            let cnt = self.counts[l] as u32;
            if cnt > 0 && code >= self.first_code[l] && code - self.first_code[l] < cnt {
                let idx = self.first_sym[l] as usize + (code - self.first_code[l]) as usize;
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

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u32,
    hit_marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            hit_marker: None,
        }
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.hit_marker.is_some() || self.pos >= self.data.len() {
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

    #[inline]
    fn read_bit(&mut self) -> Result<u32> {
        if self.bits == 0 {
            let b = self.next_byte();
            self.buf = b as u32;
            self.bits = 8;
        }
        self.bits -= 1;
        Ok((self.buf >> self.bits) & 1)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        while self.bits < n {
            let b = self.next_byte();
            self.buf = (self.buf << 8) | (b as u32);
            self.bits += 8;
        }
        self.bits -= n;
        Ok((self.buf >> self.bits) & ((1u32 << n) - 1))
    }

    #[inline]
    fn receive_extend(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read_bits(n)? as i32;
        let vt = 1i32 << (n - 1);
        if v < vt {
            Ok(v + ((-1i32) << n) + 1)
        } else {
            Ok(v)
        }
    }

    fn reset_restart(&mut self) {
        self.buf = 0;
        self.bits = 0;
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
    coeffs: Vec<[i32; 64]>,
}

pub fn decode_jpeg(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let (_, _, _, out) = decode_jpeg_inner(input, 0, max_out)?;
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
    decode_jpeg_inner(input, scale_shift.min(2), max_out)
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
        let g0 = INV_SQRT2 * block[base] as f32;
        let g1 = block[base + 1] as f32 * C16[1] - block[base + 7] as f32 * C16[7];
        let g2 = block[base + 2] as f32 * C16[2] - block[base + 6] as f32 * C16[6];
        let g3 = block[base + 3] as f32 * C16[3] - block[base + 5] as f32 * C16[5];
        for k in 0..4 {
            tmp[r * 4 + k] = 0.5 * (g0 + g1 * M4[k][0] + g2 * M4[k][1] + g3 * M4[k][2]);
        }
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

fn decode_jpeg_inner(
    input: &[u8],
    scale_shift: usize,
    max_out: usize,
) -> Result<(usize, usize, usize, Vec<u8>)> {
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
    let mut height = 0usize;
    let mut progressive = false;
    let mut comps: Vec<Component> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;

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
                let out_bytes = width.saturating_mul(height).saturating_mul(nf);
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
                    });
                }
                let mcu_w = (width + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = (height + max_v * 8 - 1) / (max_v * 8);
                for comp in &mut comps {
                    comp.blocks_w = mcu_w * comp.h_samp;
                    comp.blocks_h = mcu_h * comp.v_samp;
                    let nblocks = comp.blocks_w.saturating_mul(comp.blocks_h);
                    if nblocks > 4_000_000 {
                        return Err(PdfError::Limit("jpeg: too many blocks".into()));
                    }
                    comp.coeffs = vec![[0i32; 64]; nblocks];
                }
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
                        let bw = comps[ci].blocks_w;
                        for by in 0..nbh {
                            for bx in 0..nbw {
                                if restart_interval > 0
                                    && mcu_idx > 0
                                    && mcu_idx % restart_interval == 0
                                {
                                    br.reset_restart();
                                    comps[ci].dc_pred = 0;
                                }
                                let bidx = by * bw + bx;
                                let mut block = [0i32; 64];
                                let t = dc_ht.decode(&mut br)? as u32;
                                if t > 15 {
                                    return Err(PdfError::Syntax("jpeg: bad DC cat".into()));
                                }
                                let diff = br.receive_extend(t)?;
                                comps[ci].dc_pred += diff;
                                block[0] = comps[ci].dc_pred;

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
                                        block[ZIGZAG[k]] = br.receive_extend(s)?;
                                        k += 1;
                                    }
                                }
                                comps[ci].coeffs[bidx] = block;
                                mcu_idx += 1;
                            }
                        }
                    } else {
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
                                for &ci in &scan_comps {
                                    let dc_ht = dc_tables[comps[ci].dc_id].as_ref().ok_or_else(
                                        || PdfError::Syntax("jpeg: missing DC DHT".into()),
                                    )?;
                                    let ac_ht = ac_tables[comps[ci].ac_id].as_ref().ok_or_else(
                                        || PdfError::Syntax("jpeg: missing AC DHT".into()),
                                    )?;
                                    let hs = comps[ci].h_samp;
                                    let vs = comps[ci].v_samp;
                                    let bw = comps[ci].blocks_w;
                                    for vy in 0..vs {
                                        for hx in 0..hs {
                                            let bidx = (my * vs + vy) * bw + (mx * hs + hx);
                                            if bidx >= comps[ci].coeffs.len() {
                                                continue;
                                            }
                                            let mut block = [0i32; 64];
                                            let t = dc_ht.decode(&mut br)? as u32;
                                            if t > 15 {
                                                return Err(PdfError::Syntax(
                                                    "jpeg: bad DC cat".into(),
                                                ));
                                            }
                                            let diff = br.receive_extend(t)?;
                                            comps[ci].dc_pred += diff;
                                            block[0] = comps[ci].dc_pred;

                                            let mut k = 1usize;
                                            while k < 64 {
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
                                                    block[ZIGZAG[k]] = br.receive_extend(s)?;
                                                    k += 1;
                                                }
                                            }
                                            comps[ci].coeffs[bidx] = block;
                                        }
                                    }
                                }
                                mcu_idx += 1;
                            }
                        }
                    }
                } else {
                    // Progressive scan (SOF2)
                    decode_progressive_scan(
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
                    )?;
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
    let mut planes: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(comps.len());
    for comp in &comps {
        let qt = qtables[comp.q_id]
            .as_ref()
            .ok_or_else(|| PdfError::Syntax("jpeg: missing DQT".into()))?;
        let pw = comp.blocks_w * blk;
        let ph = comp.blocks_h * blk;
        let mut plane = vec![0u8; pw * ph];
        if comp.blocks_h >= 16 && comp.blocks_w * comp.blocks_h >= 1024 {
            let bw_c = comp.blocks_w;
            let coeffs = &comp.coeffs;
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
                        let src = &coeffs[by * bw_c + bx];
                        for i in 0..64 {
                            deq[i] = src[i] * qt[i];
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
                    let src = &comp.coeffs[by * comp.blocks_w + bx];
                    for i in 0..64 {
                        deq[i] = src[i] * qt[i];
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
        planes.push((pw, ph, plane));
    }

    let nf = comps.len();
    let mut out = vec![0u8; out_w * out_h * nf];
    // In PDF, 3-component JPEG is YCbCr unless Adobe APP14 transform == 0 or component IDs are 'R','G','B'
    let is_rgb_ids =
        nf == 3 && comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B';
    let is_ycbcr = nf == 3 && adobe_transform != Some(0) && !is_rgb_ids;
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
                for x in 0..out_w {
                    let sx0 = ((x * hs0) / max_h).min(pw0.saturating_sub(1));
                    let sx1 = ((x * hs1) / max_h).min(pw1.saturating_sub(1));
                    let sx2 = ((x * hs2) / max_h).min(pw2.saturating_sub(1));
                    let o = x * 3;
                    if is_ycbcr {
                        let yy = p0[sy0 + sx0] as f32;
                        let cb = p1[sy1 + sx1] as f32 - 128.0;
                        let cr = p2[sy2 + sx2] as f32 - 128.0;
                        dst_row[o] = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 1] =
                            (yy - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 2] = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                    } else {
                        dst_row[o] = p0[sy0 + sx0];
                        dst_row[o + 1] = p1[sy1 + sx1];
                        dst_row[o + 2] = p2[sy2 + sx2];
                    }
                }
            } else if nf == 4 {
                let mut sy = [0usize; 4];
                for c in 0..4 {
                    let (pw, ph, _) = &planes[c];
                    sy[c] = ((y * v_samps[c]) / max_v).min(ph.saturating_sub(1)) * *pw;
                }
                for x in 0..out_w {
                    let mut v = [0u8; 4];
                    for c in 0..4 {
                        let (pw, _, ref pl) = planes[c];
                        let sx = ((x * h_samps[c]) / max_h).min(pw.saturating_sub(1));
                        v[c] = pl[sy[c] + sx];
                    }
                    let o = x * 4;
                    if adobe_transform == Some(2) {
                        let yy = v[0] as f32;
                        let cb = v[1] as f32 - 128.0;
                        let cr = v[2] as f32 - 128.0;
                        dst_row[o] = (255.0 - (yy + 1.402 * cr)).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 1] = (255.0 - (yy - 0.344136 * cb - 0.714136 * cr))
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        dst_row[o + 2] =
                            (255.0 - (yy + 1.772 * cb)).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 3] = v[3];
                    } else {
                        dst_row[o..o + 4].copy_from_slice(&v);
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
                    if ah == 0 {
                        let dc_ht = dc_tables[comps[ci].dc_id].as_ref().ok_or_else(|| {
                            PdfError::Syntax("jpeg: missing progressive DC DHT".into())
                        })?;
                        let t = dc_ht.decode(br)? as u32;
                        let diff = br.receive_extend(t)?;
                        comps[ci].dc_pred += diff;
                        comps[ci].coeffs[bidx][0] = comps[ci].dc_pred << al;
                    } else {
                        let bit = br.read_bit()? as i32;
                        comps[ci].coeffs[bidx][0] |= bit << al;
                    }
                    mcu_idx += 1;
                }
            }
        } else {
            let ac_ht = ac_tables[comps[ci].ac_id]
                .as_ref()
                .ok_or_else(|| PdfError::Syntax("jpeg: missing progressive AC DHT".into()))?;
            for by in 0..nbh {
                for bx in 0..nbw {
                    if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                        br.reset_restart();
                        eob_run = 0;
                    }
                    let bidx = by * bw + bx;
                    decode_prog_ac_block(
                        br,
                        &mut comps[ci].coeffs[bidx],
                        ac_ht,
                        ss,
                        se,
                        ah,
                        al,
                        &mut eob_run,
                    )?;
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
                for vy in 0..vs {
                    for hx in 0..hs {
                        let bidx = (my * vs + vy) * bw + (mx * hs + hx);
                        if bidx >= comps[ci].coeffs.len() {
                            continue;
                        }
                        if is_dc {
                            if ah == 0 {
                                let dc_ht = dc_tables[comps[ci].dc_id].as_ref().ok_or_else(|| {
                                    PdfError::Syntax("jpeg: missing progressive DC DHT".into())
                                })?;
                                let t = dc_ht.decode(br)? as u32;
                                let diff = br.receive_extend(t)?;
                                comps[ci].dc_pred += diff;
                                comps[ci].coeffs[bidx][0] = comps[ci].dc_pred << al;
                            } else {
                                // DC successive approximation refinement: 1 bit!
                                let bit = br.read_bit()? as i32;
                                comps[ci].coeffs[bidx][0] |= bit << al;
                            }
                        } else {
                            let ac_ht = ac_tables[comps[ci].ac_id].as_ref().ok_or_else(|| {
                                PdfError::Syntax("jpeg: missing progressive AC DHT".into())
                            })?;
                            decode_prog_ac_block(
                                br,
                                &mut comps[ci].coeffs[bidx],
                                ac_ht,
                                ss,
                                se,
                                ah,
                                al,
                                &mut eob_run,
                            )?;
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
    block: &mut [i32; 64],
    ac_ht: &HuffTable,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
    eob_run: &mut usize,
) -> Result<()> {
    let se = se.min(63);
    if ah == 0 {
        if *eob_run > 0 {
            *eob_run -= 1;
            return Ok(());
        }
        let mut k = ss;
        while k <= se {
            let rs = ac_ht.decode(br)?;
            let r = (rs >> 4) as usize;
            let s = (rs & 0x0f) as u32;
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
                block[ZIGZAG[k]] = val << al;
                k += 1;
            }
        }
    } else {
        // AC successive approximation refinement
        let p1 = 1i32 << al;
        let m1 = -p1;
        let mut k = ss;
        if *eob_run == 0 {
            while k <= se {
                let rs = ac_ht.decode(br)?;
                let mut r = (rs >> 4) as usize;
                let s = (rs & 0x0f) as u32;
                let mut val = 0i32;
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
                    let c = &mut block[ZIGZAG[k]];
                    if *c != 0 {
                        if br.read_bit()? != 0 {
                            if *c > 0 {
                                *c += p1;
                            } else {
                                *c += m1;
                            }
                        }
                    } else if r == 0 {
                        *c = val;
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
            while k <= se {
                let c = &mut block[ZIGZAG[k]];
                if *c != 0 && br.read_bit()? != 0 {
                    if *c > 0 {
                        *c += p1;
                    } else {
                        *c += m1;
                    }
                }
                k += 1;
            }
            *eob_run -= 1;
        }
    }
    Ok(())
}

/// Exact separable 8×8 Inverse DCT (floating-point reference, fast and artifact-free).
fn idct_8x8(block: &[i32; 64]) -> [u8; 64] {
    // Precomputed cosine basis C[u][x] = alpha(u) * cos((2x+1)*u*pi/16) * 0.5
    const C: [[f32; 8]; 8] = [
        [0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338],
        [0.49039263, 0.41573480, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.41573480, -0.49039263],
        [0.46193975, 0.19134171, -0.19134171, -0.46193975, -0.46193975, -0.19134171, 0.19134171, 0.46193975],
        [0.41573480, -0.09754516, -0.49039263, -0.27778512, 0.27778512, 0.49039263, 0.09754516, -0.41573480],
        [0.35355338, -0.35355338, -0.35355338, 0.35355338, 0.35355338, -0.35355338, -0.35355338, 0.35355338],
        [0.27778512, -0.49039263, 0.09754516, 0.41573480, -0.41573480, -0.09754516, 0.49039263, -0.27778512],
        [0.19134171, -0.46193975, 0.46193975, -0.19134171, -0.19134171, 0.46193975, -0.46193975, 0.19134171],
        [0.09754516, -0.27778512, 0.41573480, -0.49039263, 0.49039263, -0.41573480, 0.27778512, -0.09754516],
    ];

    let mut tmp = [0.0f32; 64];
    for row in 0..8 {
        let off = row * 8;
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                sum += (block[off + u] as f32) * C[u][x];
            }
            tmp[off + x] = sum;
        }
    }

    let mut out = [0u8; 64];
    for col in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                sum += tmp[v * 8 + col] * C[v][y];
            }
            out[y * 8 + col] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Fast DC-only 1/8× box-downscaling decoder for giant baseline JPEGs (> 64 MP scans).
/// Because the DCT basis at `(u=0, v=0)` is constant `1/8`, `(DC * qt[0]) / 8 + 128` equals the
/// mathematically exact 8×8 block average — zero 64-element coefficient buffers and zero IDCT!
/// Returns `(out_width, out_height, num_components, pixel_bytes)`.
pub fn decode_jpeg_downscaled_8x(input: &[u8]) -> Result<(usize, usize, usize, Vec<u8>)> {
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
    let is_ycbcr = nf == 3 && adobe_transform != Some(0) && !is_rgb_ids;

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
            } else {
                let mut v = [0u8; 4];
                for c in 0..4 {
                    let sx = ((bx * comps[c].h_samp) / max_h).min(comps[c].blocks_w - 1);
                    let sy = ((by * comps[c].v_samp) / max_v).min(comps[c].blocks_h - 1);
                    v[c] = comps[c].dc_plane[sy * comps[c].blocks_w + sx];
                }
                if adobe_transform == Some(2) {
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
            }
        }
    }
    Ok((out_w, out_h, nf, out))
}
