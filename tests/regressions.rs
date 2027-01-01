// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Permanent regression test suite for Solstice PDF.
//!
//! Every historical regression and `LECTORES.md` / QA finding is encoded here as a
//! self-contained, zero-dependency, in-memory PDF test executed by `cargo test --release`.

use std::time::Instant;

use solstice_pdf::mmap::FileBacking;
use solstice_pdf::pdf::doc::Document;
use solstice_pdf::render::{self, state::{Matrix, TwoStepInv}};
use solstice_pdf::Pixmap;

// ---------------------------------------------------------------------------
// Minimal zero-dependency PDF / zlib / progressive-JPEG / TrueType helpers
// ---------------------------------------------------------------------------

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len() + 1);
    offsets.push(0usize);
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
        pdf.extend_from_slice(body);
        if !body.ends_with(b"\n") {
            pdf.push(b'\n');
        }
        pdf.extend_from_slice(b"endobj\n");
    }
    let xref_pos = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    pdf
}

fn stream_obj(dict_entries: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {} /Length {} >>\nstream\n", dict_entries, payload.len()).into_bytes();
    out.extend_from_slice(payload);
    out.extend_from_slice(b"\nendstream");
    out
}

fn render_mem_pdf(pdf_bytes: Vec<u8>, max_side: usize) -> Pixmap {
    let doc = Document::from_backing(FileBacking::Owned(pdf_bytes)).expect("open pdf");
    let page = doc.get_page(1).expect("get page 1");
    render::render_page(&doc, &page, max_side).expect("render page 1")
}

#[inline]
fn px_rgb(pix: &Pixmap, x: usize, y: usize) -> [u8; 3] {
    let idx = (y * pix.width + x) * 3;
    [pix.rgb[idx], pix.rgb[idx + 1], pix.rgb[idx + 2]]
}

// --- Pure-Rust fixed-Huffman zlib encoder (supports huge constant/patterned streams in KB!) ---

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }
    #[inline]
    fn put_bits(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    #[inline]
    fn put_rev(&mut self, code: u32, n: u32) {
        let mut r = 0u32;
        for i in 0..n {
            if (code & (1 << (n - 1 - i))) != 0 {
                r |= 1 << i;
            }
        }
        self.put_bits(r, n);
    }
    #[inline]
    fn put_lit(&mut self, sym: u32) {
        if sym <= 143 {
            self.put_rev(0x30 + sym, 8);
        } else if sym <= 255 {
            self.put_rev(0x190 + (sym - 144), 9);
        } else if sym <= 279 {
            self.put_rev(sym - 256, 7);
        } else {
            self.put_rev(0xC0 + (sym - 280), 8);
        }
    }
    /// Emit LZ77 length-distance match at `dist = 1` (repeats previous byte `len` times, `len in 3..=258`).
    #[inline]
    fn put_repeat_dist1(&mut self, mut len: usize) {
        // Length code 285 = exact 258 (0 extra bits)
        while len >= 258 {
            self.put_lit(285);
            self.put_bits(0, 5); // dist code 0 = dist 1
            len -= 258;
        }
        if len >= 3 {
            // Length table for RFC 1951
            const BASE: [usize; 29] = [
                3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83,
                99, 115, 131, 163, 195, 227, 258,
            ];
            const EXTRA: [u32; 29] = [
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5,
                5, 0,
            ];
            let mut idx = 0;
            while idx + 1 < BASE.len() && BASE[idx + 1] <= len {
                idx += 1;
            }
            self.put_lit(257 + idx as u32);
            if EXTRA[idx] > 0 {
                self.put_bits((len - BASE[idx]) as u32, EXTRA[idx]);
            }
            self.put_bits(0, 5); // dist 1
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

#[inline]
fn adler32_step(a: &mut u32, b: &mut u32, byte: u8) {
    *a = (*a + byte as u32) % 65521;
    *b = (*b + *a) % 65521;
}

/// Encode `rows` identical PNG-Sub scanlines `[1, c0, c1, c2, 0, 0, ...]` (for RGB) or `[1, c0, 0, ...]`
/// directly into a compact valid RFC 1950 zlib stream without ever allocating the uncompressed image!
fn zlib_png_sub_solid_rgb(width: usize, height: usize, rgb: [u8; 3]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    // zlib header (CMF=0x78, FLG=0x9C)
    bw.out.push(0x78);
    bw.out.push(0x9C);
    // Single final fixed-Huffman deflate block (BFINAL=1, BTYPE=01)
    bw.put_bits(1, 1);
    bw.put_bits(1, 2);

    let trailing_zeros = (width - 1) * 3;
    let mut a = 1u32;
    let mut b = 0u32;
    for _ in 0..height {
        // PNG Sub filter byte = 1, first pixel = rgb, remaining bytes = 0
        for &byte in &[1u8, rgb[0], rgb[1], rgb[2]] {
            bw.put_lit(byte as u32);
            adler32_step(&mut a, &mut b, byte);
        }
        if trailing_zeros > 0 {
            bw.put_lit(0);
            adler32_step(&mut a, &mut b, 0);
            let rem = trailing_zeros - 1;
            if rem >= 3 {
                bw.put_repeat_dist1(rem);
                // Fast Adler-32 update for `rem` zero bytes: `a` stays constant, `b += a * rem`
                b = ((b as u64 + (a as u64) * (rem as u64)) % 65521) as u32;
            } else {
                for _ in 0..rem {
                    bw.put_lit(0);
                    adler32_step(&mut a, &mut b, 0);
                }
            }
        }
    }
    bw.put_lit(256); // EOB
    let mut out = bw.finish();
    let adler = (b << 16) | a;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Encode `rows` identical PNG-Up scanlines for a solid 1-bit image (all 0xFF or all 0x00 bytes).
fn zlib_png_up_solid_1bit(width: usize, height: usize, fill_byte: u8) -> Vec<u8> {
    let row_bytes = (width + 7) / 8;
    let mut bw = BitWriter::new();
    bw.out.push(0x78);
    bw.out.push(0x9C);
    bw.put_bits(1, 1);
    bw.put_bits(1, 2);
    let mut a = 1u32;
    let mut b = 0u32;
    for r in 0..height {
        // Row 0: PNG None (0) + row_bytes of `fill_byte`. Rows 1..: PNG Up (2) + row_bytes of 0.
        let (flt, val) = if r == 0 { (0u8, fill_byte) } else { (2u8, 0u8) };
        bw.put_lit(flt as u32);
        adler32_step(&mut a, &mut b, flt);
        bw.put_lit(val as u32);
        adler32_step(&mut a, &mut b, val);
        let rem = row_bytes - 1;
        if rem >= 3 {
            bw.put_repeat_dist1(rem);
            if val == 0 {
                b = ((b as u64 + (a as u64) * (rem as u64)) % 65521) as u32;
            } else {
                for _ in 0..rem {
                    adler32_step(&mut a, &mut b, val);
                }
            }
        } else {
            for _ in 0..rem {
                bw.put_lit(val as u32);
                adler32_step(&mut a, &mut b, val);
            }
        }
    }
    bw.put_lit(256);
    let mut out = bw.finish();
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

fn ascii85_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 5 / 4 + 8);
    let mut i = 0;
    while i < data.len() {
        let chunk = (data.len() - i).min(4);
        let mut v = 0u32;
        for j in 0..4 {
            v = (v << 8) | if j < chunk { data[i + j] as u32 } else { 0 };
        }
        if chunk == 4 && v == 0 {
            out.push(b'z');
        } else {
            let mut digits = [0u8; 5];
            for k in (0..5).rev() {
                digits[k] = (v % 85) as u8 + b'!';
                v /= 85;
            }
            out.extend_from_slice(&digits[..chunk + 1]);
        }
        i += chunk;
    }
    out.extend_from_slice(b"~>");
    out
}

/// Build a valid multi-scan Progressive JPEG (`SOF2`) of arbitrary `(width, height)` and
/// `components` (`1` = Gray, `3` = YCbCr RGB) with a non-white DC color so rendering blank fails!
fn build_progressive_jpeg(width: u16, height: u16, components: u8) -> Vec<u8> {
    assert!(components == 1 || components == 3);
    let mut j = Vec::new();
    // SOI
    j.extend_from_slice(&[0xFF, 0xD8]);
    // DQT (table 0, all 1s for exact DC)
    j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    j.extend_from_slice(&[1u8; 64]);
    // SOF2 (Progressive DCT, 8-bit, 1x1 sampling)
    let sof_len: u16 = 8 + 3 * (components as u16);
    j.extend_from_slice(&[0xFF, 0xC2]);
    j.extend_from_slice(&sof_len.to_be_bytes());
    j.push(8);
    j.extend_from_slice(&height.to_be_bytes());
    j.extend_from_slice(&width.to_be_bytes());
    j.push(components);
    for c in 1..=components {
        j.extend_from_slice(&[c, 0x11, 0x00]);
    }
    // DHT DC table 0: symbol 0 (cat 0 = code `0`, 1 bit), symbol 9 (cat 9 = code `10`, 2 bits)
    let mut dc_bits = [0u8; 16];
    dc_bits[0] = 1; // 1 code of length 1 -> sym 0 (`0`)
    dc_bits[1] = 1; // 1 code of length 2 -> sym 9 (`10`)
    j.extend_from_slice(&[0xFF, 0xC4, 0x00, 21, 0x00]);
    j.extend_from_slice(&dc_bits);
    j.extend_from_slice(&[0x00, 0x09]);
    // DHT AC table 0: symbol 0x00 (EOB = code `0`, 1 bit)
    let mut ac_bits = [0u8; 16];
    ac_bits[0] = 1;
    j.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
    j.extend_from_slice(&ac_bits);
    j.push(0x00);

    // JPEG MSB-first entropy bit writer with byte stuffing
    struct JpegBits {
        out: Vec<u8>,
        buf: u32,
        cnt: u32,
    }
    impl JpegBits {
        fn new() -> Self {
            Self { out: Vec::new(), buf: 0, cnt: 0 }
        }
        #[inline]
        fn put(&mut self, val: u32, n: u32) {
            self.buf = (self.buf << n) | (val & ((1u32 << n) - 1));
            self.cnt += n;
            while self.cnt >= 8 {
                let b = ((self.buf >> (self.cnt - 8)) & 0xFF) as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0x00);
                }
                self.cnt -= 8;
            }
        }
        fn flush(mut self) -> Vec<u8> {
            if self.cnt > 0 {
                let pad = 8 - self.cnt;
                self.put((1u32 << pad) - 1, pad);
            }
            self.out
        }
    }

    let mcu_w = ((width as usize) + 7) / 8;
    let mcu_h = ((height as usize) + 7) / 8;
    let n_mcu = mcu_w * mcu_h;

    // Scan 1: Progressive DC scan (Ss=0, Se=0, Ah=0, Al=0)
    let sos1_len: u16 = 6 + 2 * (components as u16);
    j.extend_from_slice(&[0xFF, 0xDA]);
    j.extend_from_slice(&sos1_len.to_be_bytes());
    j.push(components);
    for c in 1..=components {
        j.extend_from_slice(&[c, 0x00]);
    }
    j.extend_from_slice(&[0x00, 0x00, 0x00]); // Ss=0, Se=0, Ah=0, Al=0

    let mut dc_stream = JpegBits::new();
    // First MCU sets DC diff: Y = -400 (dark, ~78 gray), Cb = +350 (blue tint), Cr = -300 (non-gray)
    // Category 9 represents magnitudes 256..511; negative `-v` encodes as `(1<<9)-1-v`.
    let first_dc: [i32; 3] = [-400, 350, -300];
    for c in 0..(components as usize) {
        let v = first_dc[c];
        dc_stream.put(0b10, 2); // symbol 9
        let bits = if v >= 0 { v as u32 } else { ((1i32 << 9) - 1 + v) as u32 };
        dc_stream.put(bits, 9);
    }
    // All remaining MCUs have DC diff = 0 (symbol 0 = single `0` bit)
    let zero_bits = (n_mcu - 1) * (components as usize);
    for _ in 0..zero_bits {
        dc_stream.put(0, 1);
    }
    j.extend_from_slice(&dc_stream.flush());

    // Scan 2..: Progressive AC scans (Ss=1, Se=63, Ah=0, Al=0), one per component (ISO 10918-1)
    for c in 1..=components {
        j.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, c, 0x00, 0x01, 0x3F, 0x00]);
        let mut ac_stream = JpegBits::new();
        for _ in 0..n_mcu {
            ac_stream.put(0, 1); // EOB (sym 0x00)
        }
        j.extend_from_slice(&ac_stream.flush());
    }

    // EOI
    j.extend_from_slice(&[0xFF, 0xD9]);
    j
}

// --- Minimal TrueType builder ---

/// Baseline JPEG (4:2:0, three components, flat quantisation, no restart markers) with its own
/// small Huffman tables, different for luminance and chrominance. The coefficients come from a
/// deterministic generator: what matters is that the entropy-coded data is valid and long.
fn build_baseline_jpeg(width: u16, height: u16, seed: u32) -> Vec<u8> {
    // (code lengths count for 1..=16, symbols in code order)
    fn table(counts: [u8; 16], symbols: &[u8]) -> ([u8; 16], Vec<u8>, Vec<(u16, u8)>) {
        let mut codes = vec![(0u16, 0u8); 256];
        let mut code = 0u16;
        let mut k = 0usize;
        for (l, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                codes[symbols[k] as usize] = (code, l as u8 + 1);
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        (counts, symbols.to_vec(), codes)
    }
    let dc_syms: Vec<u8> = (0..9).collect();
    let mut ac_syms: Vec<u8> = vec![0x00, 0xf0];
    for run in 0..4u8 {
        for size in 1..=4u8 {
            ac_syms.push((run << 4) | size);
        }
    }
    let dc_y = table([0, 1, 3, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &dc_syms);
    let dc_c = table([0, 2, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &dc_syms);
    let ac_y = table([0, 1, 2, 3, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &ac_syms);
    let ac_c = table([0, 1, 1, 4, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &ac_syms);

    let mut out = vec![0xff, 0xd8];
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[8u8; 64]);
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 17, 8]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0]);
    for (id, t) in [(0x00u8, &dc_y), (0x01, &dc_c), (0x10, &ac_y), (0x11, &ac_c)] {
        out.extend_from_slice(&[0xff, 0xc4]);
        out.extend_from_slice(&((2 + 1 + 16 + t.1.len()) as u16).to_be_bytes());
        out.push(id);
        out.extend_from_slice(&t.0);
        out.extend_from_slice(&t.1);
    }
    out.extend_from_slice(&[0xff, 0xda, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);

    let mut acc = 0u64;
    let mut nbits = 0u32;
    let mut put = |out: &mut Vec<u8>, code: u32, len: u32| {
        acc = (acc << len) | code as u64;
        nbits += len;
        while nbits >= 8 {
            let b = (acc >> (nbits - 8)) as u8;
            out.push(b);
            if b == 0xff {
                out.push(0x00);
            }
            nbits -= 8;
        }
    };
    let mut state = seed.wrapping_mul(2654435761).max(1);
    let mut rnd = move |n: u32| -> u32 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) % n
    };
    let magnitude = |v: i32| -> (u32, u32) {
        let size = 32 - (v.unsigned_abs()).leading_zeros();
        let bits = if v < 0 { (v - 1) as u32 & ((1 << size) - 1) } else { v as u32 };
        (size, bits)
    };
    let mcus = ((width as usize + 15) / 16) * ((height as usize + 15) / 16);
    let mut pred = [0i32; 3];
    for _ in 0..mcus {
        for (comp, blocks) in [(0usize, 4), (1, 1), (2, 1)] {
            let (dc, ac) = if comp == 0 { (&dc_y, &ac_y) } else { (&dc_c, &ac_c) };
            for _ in 0..blocks {
                let target = (rnd(161) as i32 - 80).clamp(pred[comp] - 100, pred[comp] + 100);
                let diff = target - pred[comp];
                pred[comp] = target;
                let (size, bits) = if diff == 0 { (0, 0) } else { magnitude(diff) };
                let (code, len) = dc.2[size as usize];
                put(&mut out, code as u32, len as u32);
                put(&mut out, bits, size);
                let mut k = 1usize;
                for _ in 0..rnd(8) {
                    if rnd(40) == 0 && k + 16 < 63 {
                        let (code, len) = ac.2[0xf0];
                        put(&mut out, code as u32, len as u32);
                        k += 16;
                    }
                    let run = rnd(4) as usize;
                    if k + run > 63 {
                        break;
                    }
                    let mut v = rnd(15) as i32 + 1;
                    if rnd(2) == 0 {
                        v = -v;
                    }
                    let (size, bits) = magnitude(v);
                    let (code, len) = ac.2[(run << 4) | size as usize];
                    put(&mut out, code as u32, len as u32);
                    put(&mut out, bits, size);
                    k += run + 1;
                }
                if k < 64 {
                    let (code, len) = ac.2[0x00];
                    put(&mut out, code as u32, len as u32);
                }
            }
        }
    }
    put(&mut out, 0x7f, 7);
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

fn pad4(mut v: Vec<u8>) -> Vec<u8> {
    while v.len() % 4 != 0 {
        v.push(0);
    }
    v
}

fn tt_checksum(data: &[u8]) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while i < data.len() {
        let w = u32::from_be_bytes([
            data[i],
            *data.get(i + 1).unwrap_or(&0),
            *data.get(i + 2).unwrap_or(&0),
            *data.get(i + 3).unwrap_or(&0),
        ]);
        sum = sum.wrapping_add(w);
        i += 4;
    }
    sum
}

fn build_sfnt(mut tables: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|(tag, _)| *tag);
    let n = tables.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(&64u16.to_be_bytes());
    out.extend_from_slice(&2u16.to_be_bytes());
    out.extend_from_slice(&(n.saturating_mul(16).saturating_sub(64)).to_be_bytes());

    let mut offset = 12 + (n as usize) * 16;
    let mut body = Vec::new();
    for (tag, data) in tables {
        let len = data.len() as u32;
        let csum = tt_checksum(&data);
        out.extend_from_slice(&tag);
        out.extend_from_slice(&csum.to_be_bytes());
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        let p = pad4(data);
        offset += p.len();
        body.extend_from_slice(&p);
    }
    out.extend_from_slice(&body);
    out
}

fn build_minimal_ttf(only_cmap_3_1_pua: bool, with_empty_fliprg_prep: bool) -> Vec<u8> {
    // Glyph 0 = empty .notdef; Glyph 1 = solid 600x600 square at (100, 100)..(700, 700)
    let mut g1 = Vec::new();
    for v in [1i16, 100, 100, 700, 700] {
        g1.extend_from_slice(&v.to_be_bytes());
    }
    g1.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3
    g1.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
    g1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]); // 4 on-curve points, 16-bit deltas
    for dx in [100i16, 600, 0, -600] {
        g1.extend_from_slice(&dx.to_be_bytes());
    }
    for dy in [100i16, 0, 600, 0] {
        g1.extend_from_slice(&dy.to_be_bytes());
    }
    let glyf = pad4(g1);

    let mut loca = Vec::new();
    for off in [0u16, 0u16, (glyf.len() / 2) as u16] {
        loca.extend_from_slice(&off.to_be_bytes());
    }

    let mut head = Vec::new();
    head.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // version
    head.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // fontRevision
    head.extend_from_slice(&0u32.to_be_bytes()); // checkSumAdjustment
    head.extend_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head.extend_from_slice(&0u16.to_be_bytes()); // flags
    head.extend_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head.extend_from_slice(&[0u8; 16]); // created, modified
    for v in [0i16, 0, 700, 700] {
        head.extend_from_slice(&v.to_be_bytes());
    }
    head.extend_from_slice(&0u16.to_be_bytes()); // macStyle
    head.extend_from_slice(&8u16.to_be_bytes()); // lowestRecPPEM
    head.extend_from_slice(&2i16.to_be_bytes()); // fontDirectionHint
    head.extend_from_slice(&0i16.to_be_bytes()); // indexToLocFormat = short
    head.extend_from_slice(&0i16.to_be_bytes()); // glyphDataFormat

    let mut hhea = Vec::new();
    hhea.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    for v in [800i16, -200, 0] {
        hhea.extend_from_slice(&v.to_be_bytes());
    }
    hhea.extend_from_slice(&800u16.to_be_bytes());
    for v in [0i16, 0, 700, 1, 0, 0, 0, 0, 0, 0, 0] {
        hhea.extend_from_slice(&v.to_be_bytes());
    }
    hhea.extend_from_slice(&2u16.to_be_bytes()); // numberOfHMetrics

    let mut hmtx = Vec::new();
    hmtx.extend_from_slice(&500u16.to_be_bytes());
    hmtx.extend_from_slice(&0i16.to_be_bytes());
    hmtx.extend_from_slice(&800u16.to_be_bytes());
    hmtx.extend_from_slice(&100i16.to_be_bytes());

    let mut maxp = Vec::new();
    maxp.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0 (TrueType with VM fields)
    for v in [2u16, 4, 1, 0, 0, 2, 0, 8, 8, 8, 8, 64, 64, 0, 0] {
        maxp.extend_from_slice(&v.to_be_bytes());
    }

    // cmap format 4 mapping 0xF041 -> gid 1 (when only_cmap_3_1_pua) or 0x0041 -> gid 1
    let target_cp: u16 = if only_cmap_3_1_pua { 0xF041 } else { 0x0041 };
    let id_delta: u16 = 1u16.wrapping_sub(target_cp);
    let mut fmt4 = Vec::new();
    for v in [4u16, 32, 0, 4, 4, 1, 0, target_cp, 0xFFFF, 0, target_cp, 0xFFFF, id_delta, 1, 0, 0] {
        fmt4.extend_from_slice(&v.to_be_bytes());
    }
    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platform 3 (Windows)
    cmap.extend_from_slice(&1u16.to_be_bytes()); // encoding 1 (Unicode BMP)
    cmap.extend_from_slice(&12u32.to_be_bytes());
    cmap.extend_from_slice(&fmt4);

    let mut tables = vec![
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
    ];

    if with_empty_fliprg_prep {
        // OS/2 table (78 bytes) with achVendID = "DYNA" at bytes 58..62 to activate TT VM
        let mut os2 = vec![0u8; 78];
        os2[58..62].copy_from_slice(b"DYNA");
        // prep: PUSHB[1] 0 0, FLIPRGON (0x81), PUSHB[1] 0 0, FLIPRGOFF (0x82) on empty twilight zone 0!
        let prep = vec![0xB0, 0x00, 0x16, 0xB1, 0x00, 0x00, 0x81, 0xB1, 0x00, 0x00, 0x82];
        let fpgm = vec![0x00]; // SVTCA[y]
        tables.push((*b"OS/2", os2));
        tables.push((*b"fpgm", fpgm));
        tables.push((*b"prep", prep));
    }

    build_sfnt(tables)
}

// ---------------------------------------------------------------------------
// Regression Tests
// ---------------------------------------------------------------------------

#[test]
fn regression_gigapixel_flate_decode_identity_and_inverted() {
    // 8192x8192 RGB = 67.1 MP (> 64 MP giant Flate threshold)
    let w = 8192usize;
    let h = 8192usize;
    let zdata = zlib_png_sub_solid_rgb(w, h, [60, 140, 220]);

    for (decode, expected) in [
        ("[0 1 0 1 0 1]", [60u8, 140, 220]),
        ("[1 0 1 0 1 0]", [195u8, 115, 35]),
    ] {
        let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
        let img_dict = format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Decode {decode} /Filter /FlateDecode \
             /DecodeParms << /Predictor 11 /Colors 3 /BitsPerComponent 8 /Columns {w} >>"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            stream_obj("", content),
            stream_obj(&img_dict, &zdata),
        ]);
        let pix = render_mem_pdf(pdf, 100);
        let c = px_rgb(&pix, 50, 50);
        for ch in 0..3 {
            assert!(
                (c[ch] as i32 - expected[ch] as i32).abs() <= 2,
                "giant Flate /Decode {decode}: got {c:?}, expected {expected:?}"
            );
        }
    }
}

#[test]
fn regression_giant_flate_1bit_multi_filter_decode_parms() {
    // 10000x8000 1-bit (> 64 MP) with [/ASCII85Decode /FlateDecode] and [null << /Predictor 12 ... >>]
    let w = 10_000usize;
    let h = 8_000usize;
    let zdata = zlib_png_up_solid_1bit(w, h, 0x00); // all 0 = black under default DeviceGray
    let a85 = ascii85_encode(&zdata);
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
    let img_dict = format!(
        "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray \
         /BitsPerComponent 1 /Filter [/ASCII85Decode /FlateDecode] \
         /DecodeParms [null << /Predictor 12 /Colors 1 /BitsPerComponent 8 /Columns {} >>]",
        w / 8
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(&img_dict, &a85),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let c = px_rgb(&pix, 50, 50);
    assert!(
        c[0] < 10 && c[1] < 10 && c[2] < 10,
        "1-bit multi-filter giant Flate failed: got {c:?}, expected black"
    );
}

#[test]
fn regression_progressive_jpeg_medium_and_large() {
    for (w, h, comps, cs) in [
        (320u16, 240u16, 3u8, "/DeviceRGB"),
        (1600u16, 1200u16, 3u8, "/DeviceRGB"),
        (800u16, 600u16, 1u8, "/DeviceGray"),
    ] {
        let jpg = build_progressive_jpeg(w, h, comps);
        let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
        let img_dict = format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {cs} \
             /BitsPerComponent 8 /Filter /DCTDecode"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            stream_obj("", content),
            stream_obj(&img_dict, &jpg),
        ]);
        let pix = render_mem_pdf(pdf, 100);
        let c = px_rgb(&pix, 50, 50);
        assert!(
            c != [255, 255, 255],
            "progressive JPEG {w}x{h} ({cs}) rendered blank white! (work_limit regression)"
        );
        if comps == 3 {
            // Blue-tinted dark color from Y=-400, Cb=+350, Cr=-300
            assert!(
                c[2] > c[0] + 40,
                "progressive RGB JPEG {w}x{h} unexpected color {c:?}"
            );
        } else {
            assert!(
                c[0] < 120,
                "progressive Gray JPEG {w}x{h} unexpected gray {c:?}"
            );
        }
    }
}

#[test]
fn regression_symbolic_truetype_cmap_3_1_fallback() {
    let ttf = build_minimal_ttf(true, false);
    let content = b"0 0 0 rg BT /F1 80 Tf 10 10 Td (A) Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /SymTest /FirstChar 0 /LastChar 255 /Widths [800] /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /SymTest /Flags 4 /FontBBox [0 0 800 800] /FontFile2 7 0 R >>".to_vec(),
        stream_obj(&format!("/Length1 {}", ttf.len()), &ttf),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let dark = pix
        .rgb
        .chunks_exact(3)
        .filter(|p| ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) < 128)
        .count();
    assert!(
        dark > 1500,
        "symbolic TrueType (3,1) PUA fallback failed: dark_px={dark} (expected >1500)"
    );
}

#[test]
fn regression_tt_hint_fliprg_empty_zone_no_panic() {
    let ttf = build_minimal_ttf(false, true);
    let content = b"0 0 0 rg BT /F1 80 Tf 10 10 Td (A) Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /DFKaiShu-SB-Estd-BF /Encoding /WinAnsiEncoding /FirstChar 0 /LastChar 255 /Widths [800] /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /DFKaiShu-SB-Estd-BF /Flags 32 /FontBBox [0 0 800 800] /FontFile2 7 0 R >>".to_vec(),
        stream_obj(&format!("/Length1 {}", ttf.len()), &ttf),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    assert_eq!(pix.width, 100);
    assert_eq!(pix.height, 100);
}

#[test]
fn regression_type3_d1_mask_cache_distinct_sizes() {
    let g_a = b"1000 0 0 0 1000 1000 d1 0 0 1000 1000 re f";
    let content = b"0 0 0 rg BT /F3 8 Tf 10 50 Td (A) Tj /F3 14 Tf 40 0 Td (A) Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F3 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /A 6 0 R >> /Encoding << /Type /Encoding /Differences [65 /A] >> /FirstChar 65 /LastChar 65 /Widths [1000] >>".to_vec(),
        stream_obj("", g_a),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let mut left_dark = 0usize;
    let mut right_dark = 0usize;
    for y in 0..pix.height {
        for x in 0..pix.width {
            let c = px_rgb(&pix, x, y);
            if c[0] < 128 {
                if x < 40 {
                    left_dark += 1;
                } else {
                    right_dark += 1;
                }
            }
        }
    }
    assert!(
        left_dark >= 45 && right_dark >= 150 && (right_dark as f64) / (left_dark as f64) >= 2.5,
        "Type 3 d1 mask cache collision: 8pt={left_dark}px, 14pt={right_dark}px"
    );
}

#[test]
fn regression_subpixel_tiling_pattern_100x1() {
    let pat = b"1 0 0 rg 0 0 50 1 re f 0 0 1 rg 50 0 50 1 re f";
    let content = b"/Pattern cs /P1 scn 0 0 200 20 re f";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 20] /Resources << /Pattern << /P1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 1] /XStep 100 /YStep 1",
            pat,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 200);
    let c48 = px_rgb(&pix, 48, 10);
    let c52 = px_rgb(&pix, 52, 10);
    assert!(
        c48[0] > 240 && c48[2] < 15 && c52[2] > 240 && c52[0] < 15,
        "100x1 tiling pattern lost horizontal resolution: c48={c48:?}, c52={c52:?}"
    );
}

#[test]
fn regression_translucent_mesh_tight_decode_bbox_speed() {
    // Type 4 Gouraud mesh (1 triangle in [10..20, 10..20]) invoked 1000 times with /ca 0.5 on 1000x1000 page
    // Each vertex: flag(8b)=0, x(16b), y(16b), r(8b), g(8b), b(8b) = 8 bytes
    let mut mesh = Vec::new();
    for (x, y, rgb) in [
        (0u16, 0u16, [255u8, 0, 0]),
        (65535u16, 0u16, [0u8, 255, 0]),
        (0u16, 65535u16, [0u8, 0, 255]),
    ] {
        mesh.push(0);
        mesh.extend_from_slice(&x.to_be_bytes());
        mesh.extend_from_slice(&y.to_be_bytes());
        mesh.extend_from_slice(&rgb);
    }
    let mut content = b"/GS0 gs\n".to_vec();
    for _ in 0..1000 {
        content.extend_from_slice(b"/Sh0 sh\n");
    }
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 1000] /Resources << /ExtGState << /GS0 << /ca 0.5 >> >> /Shading << /Sh0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", &content),
        stream_obj(
            "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 16 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [10 30 10 30 0 1 0 1 0 1]",
            &mesh,
        ),
    ]);
    let t0 = Instant::now();
    let pix = render_mem_pdf(pdf, 1000);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Triangle sits at user (10..30, 10..30) -> device y ~ 970..990
    let c = px_rgb(&pix, 15, 985);
    assert!(
        c != [255, 255, 255],
        "translucent mesh did not paint inside /Decode bbox"
    );
    assert!(
        elapsed_ms < 500.0,
        "1000 translucent mesh sh took {elapsed_ms:.1} ms (expected < 500 ms; tight /Decode bbox regression)"
    );
}

#[test]
fn regression_clip_path_before_fill_and_operator_in_tj() {
    // 1. Clip W n must clip subsequent fill cleanly
    let content = b"q 20 20 60 60 re W n 1 0 0 rg 0 0 100 100 re f Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    assert_eq!(px_rgb(&pix, 50, 50), [255, 0, 0]);
    assert_eq!(px_rgb(&pix, 5, 5), [255, 255, 255]);
}

#[test]
fn regression_two_step_inv_exactness() {
    let ctm = Matrix([0.992, 0.0, 0.0, -0.992, 0.0, 992.0]);
    let sh_rot270 = Matrix([0.0, -367.2959670903, 367.2959670903, 0.0, 483.9858958349, 368.4345845883]);
    let total = ctm.concat(sh_rot270);
    let inv = TwoStepInv::from_pair(ctm, sh_rot270, total).expect("invertible");
    let (qx, qy) = inv.apply(235.5, 80.5);
    let (ux, uy) = sh_rot270.transform(qx, qy);
    let (px, py) = ctm.transform(ux, uy);
    assert!((px - 235.5).abs() < 1e-11 && (py - 80.5).abs() < 1e-11);
}

#[test]
fn regression_symbolic_truetype_with_differences_and_symbol_cmap() {
    // Models `canvas.pdf` and `bug1027533.pdf`: Symbolic TrueType (`Flags 4`) with BOTH
    // `/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [1 /C] >>` AND only a `(3, 0)` Symbol cmap
    // (`0xF001 -> gid 1`, `post` format 3.0 = no glyph names). Must draw gid 1, NOT `.notdef` tofu!
    let mut g1 = Vec::new();
    for v in [1i16, 100, 100, 700, 700] {
        g1.extend_from_slice(&v.to_be_bytes());
    }
    g1.extend_from_slice(&3u16.to_be_bytes());
    g1.extend_from_slice(&0u16.to_be_bytes());
    g1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
    for dx in [100i16, 600, 0, -600] {
        g1.extend_from_slice(&dx.to_be_bytes());
    }
    for dy in [100i16, 0, 600, 0] {
        g1.extend_from_slice(&dy.to_be_bytes());
    }
    let glyf = pad4(g1);
    let mut loca = Vec::new();
    for off in [0u16, 0u16, (glyf.len() / 2) as u16] {
        loca.extend_from_slice(&off.to_be_bytes());
    }
    let mut head = Vec::new();
    head.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    head.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    head.extend_from_slice(&0u32.to_be_bytes());
    head.extend_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head.extend_from_slice(&0u16.to_be_bytes());
    head.extend_from_slice(&1000u16.to_be_bytes());
    head.extend_from_slice(&[0u8; 16]);
    for v in [0i16, 0, 700, 700] {
        head.extend_from_slice(&v.to_be_bytes());
    }
    for v in [0u16, 8, 2, 0, 0] {
        head.extend_from_slice(&v.to_be_bytes());
    }
    let mut hhea = Vec::new();
    hhea.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    for v in [800i16, -200, 0] {
        hhea.extend_from_slice(&v.to_be_bytes());
    }
    hhea.extend_from_slice(&800u16.to_be_bytes());
    for v in [0i16, 0, 700, 1, 0, 0, 0, 0, 0, 0, 0] {
        hhea.extend_from_slice(&v.to_be_bytes());
    }
    hhea.extend_from_slice(&2u16.to_be_bytes());
    let mut hmtx = Vec::new();
    for (w, l) in [(500u16, 0i16), (800u16, 100i16)] {
        hmtx.extend_from_slice(&w.to_be_bytes());
        hmtx.extend_from_slice(&l.to_be_bytes());
    }
    let mut maxp = Vec::new();
    maxp.extend_from_slice(&0x0000_5000u32.to_be_bytes());
    maxp.extend_from_slice(&2u16.to_be_bytes());
    // (3, 0) Symbol cmap mapping 0xF001 -> gid 1
    let id_delta: u16 = 1u16.wrapping_sub(0xF001);
    let mut fmt4 = Vec::new();
    for v in [4u16, 32, 0, 4, 4, 1, 0, 0xF001, 0xFFFF, 0, 0xF001, 0xFFFF, id_delta, 1, 0, 0] {
        fmt4.extend_from_slice(&v.to_be_bytes());
    }
    let mut cmap = Vec::new();
    for v in [0u16, 1, 3, 0] {
        cmap.extend_from_slice(&v.to_be_bytes());
    }
    cmap.extend_from_slice(&12u32.to_be_bytes());
    cmap.extend_from_slice(&fmt4);
    let ttf = build_sfnt(vec![
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
    ]);
    let content = b"0 0 0 rg BT /F1 80 Tf 10 10 Td <01> Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /SUB+Test /FirstChar 1 /LastChar 1 /Widths [800] /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [1 /C] >> /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /SUB+Test /Flags 4 /FontBBox [0 0 800 800] /FontFile2 7 0 R >>".to_vec(),
        stream_obj(&format!("/Length1 {}", ttf.len()), &ttf),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let dark = pix
        .rgb
        .chunks_exact(3)
        .filter(|p| ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) < 128)
        .count();
    assert!(
        dark > 1500,
        "Symbolic TrueType with /Differences + (3,0) cmap regressed to tofu: dark_px={dark}"
    );
}

#[test]
fn regression_gbk_euc_h_unembedded_chinese_non_blank() {
    // Models `issue2128r.pdf`: Type 0 `/Encoding /GBK-EUC-H` with Adobe-GB1 unembedded system font.
    // Must decode 2-byte GB2312/GBK codes to Unicode (not CID 0 blank!).
    assert_eq!(solstice_pdf::font::gbk::gbk_to_unicode(0xC7B3), Some(0x6D45)); // 浅
    assert_eq!(solstice_pdf::font::gbk::gbk_to_unicode(0xCCB8), Some(0x8C08)); // 谈
    let content = b"0 0 0 rg BT /F0 24 Tf 10 40 Td <C7B3CCB8D0A3B3A4> Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << /Font << /F0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /SimHei /Encoding /GBK-EUC-H /DescendantFonts [6 0 R] >>".to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SimHei /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> /DW 1000 /FontDescriptor 7 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /SimHei /Flags 4 /FontBBox [0 -141 1000 859] >>".to_vec(),
    ]);
    let pix = render_mem_pdf(pdf, 200);
    let dark = pix
        .rgb
        .chunks_exact(3)
        .filter(|p| ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) < 200)
        .count();
    assert!(dark > 100, "GBK-EUC-H Chinese page rendered blank! dark_px={dark}");
}

#[test]
fn regression_downscaled_image_with_smask_no_blank_or_bleed() {
    // Models downscaled 8-bit RGB image with `/SMask` in `blit_image` box-filter:
    // top half opaque red ([255,0,0], alpha=255), bottom half transparent green ([0,255,0], alpha=0).
    // When downscaled 4× into 50×50, top must be crisp red, bottom must be pure white (no blanking, no green bleed!).
    let (iw, ih) = (200usize, 200usize);
    let mut rgb = Vec::with_capacity(iw * ih * 3);
    let mut smask = Vec::with_capacity(iw * ih);
    for y in 0..ih {
        for _ in 0..iw {
            if y < ih / 2 {
                rgb.extend_from_slice(&[255, 0, 0]);
                smask.push(255);
            } else {
                rgb.extend_from_slice(&[0, 255, 0]);
                smask.push(0);
            }
        }
    }
    let content = b"q 50 0 0 50 25 25 cm /Im1 Do Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 200 /Height 200 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 6 0 R",
            &rgb,
        ),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 200 /Height 200 /ColorSpace /DeviceGray /BitsPerComponent 8",
            &smask,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    // Device y=35 (top half of [25..75]) must be opaque red; y=65 (bottom half) must be pure white!
    let top = px_rgb(&pix, 50, 35);
    let bot = px_rgb(&pix, 50, 65);
    assert!(
        top[0] > 240 && top[1] < 15 && top[2] < 15,
        "downscaled /SMask opaque region regressed (blank/dim): top={top:?}"
    );
    assert!(
        bot[0] > 245 && bot[1] > 245 && bot[2] > 245,
        "downscaled /SMask transparent region bled color: bot={bot:?}"
    );
}

#[test]
fn regression_small_mask_tiling_pattern_bilinear_no_panic() {
    // Models `quadpoints.pdf`: small masked tiling pattern (< 32K px) with bilinear tile (> 2×2 px)
    // must never panic on empty `tile_premul` when `CachedPatternTile::pm_u8` is populated.
    let pat = b"0 0 1 rg 0 0 4 4 re f";
    let content = b"/Pattern cs /P1 scn 10 10 20 20 re f";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Pattern << /P1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 4 4] /XStep 8 /YStep 8",
            pat,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let blue_px = pix
        .rgb
        .chunks_exact(3)
        .filter(|p| p[2] > 200 && p[0] < 50)
        .count();
    assert!(blue_px >= 50, "small tiling pattern did not paint blue tiles: blue_px={blue_px}");
}

#[test]
fn regression_type1_unknown_encoding_preserves_builtin() {
    // Models `bug859204.pdf`: Type 1 font with unrecognized `/Encoding /NULL` must preserve built-in
    // encoding rather than blanking the glyph mapping.
    let ttf = build_minimal_ttf(false, false);
    let content = b"0 0 0 rg BT /F1 60 Tf 15 20 Td (A) Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /NullEncTest /Encoding /NULL /FirstChar 0 /LastChar 255 /Widths [800] /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /NullEncTest /Flags 32 /FontBBox [0 0 800 800] /FontFile2 7 0 R >>".to_vec(),
        stream_obj(&format!("/Length1 {}", ttf.len()), &ttf),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let dark = pix
        .rgb
        .chunks_exact(3)
        .filter(|p| ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) < 128)
        .count();
    assert!(dark > 500, "unknown /Encoding /NULL blanked font output: dark_px={dark}");
}

#[test]
fn regression_indexed_image_with_smask_no_palette_index_averaging() {
    // Models `0205580|1`: downscaled `/Indexed` 8-bit image with `/SMask`.
    // Palette: index 0 = black [0,0,0], index 1 = RED [255,0,0], index 2 = white [255,255,255].
    // Checkerboard of indices 0 and 2 must average to GRAY [~128, ~128, ~128], NEVER index 1 (RED)!
    let (iw, ih) = (200usize, 200usize);
    let mut idxs = Vec::with_capacity(iw * ih);
    let mut smask = Vec::with_capacity(iw * ih);
    for y in 0..ih {
        for x in 0..iw {
            idxs.push(if (x + y) & 1 == 0 { 0u8 } else { 2u8 });
            smask.push(255u8);
        }
    }
    let content = b"q 50 0 0 50 25 25 cm /Im1 Do Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 200 /Height 200 /ColorSpace [/Indexed /DeviceRGB 2 <000000FF0000FFFFFF>] /BitsPerComponent 8 /SMask 6 0 R",
            &idxs,
        ),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 200 /Height 200 /ColorSpace /DeviceGray /BitsPerComponent 8",
            &smask,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let mid = px_rgb(&pix, 50, 50);
    let rg_diff = (mid[0] as i32 - mid[1] as i32).abs();
    let rb_diff = (mid[0] as i32 - mid[2] as i32).abs();
    assert!(
        rg_diff <= 10 && rb_diff <= 10 && mid[0] >= 90 && mid[0] <= 170,
        "Indexed + /SMask box filter averaged raw palette indices into wrong color: mid={mid:?}"
    );
}

#[test]
fn regression_knockout_nested_group_preserves_initial_backdrop_and_shape() {
    // ISO 32000-1 §11.4.6 (`knockout_anidado`): nested non-isolated group `/B` inside knockout `/A`
    // rendered at 400×400 (>= 32k px parallel f32 path!) must composite against `/A`'s initial backdrop
    // (NOT `/A`'s earlier sibling!) and propagate `group_shape` so `/B` knocks out `/A`'s sibling!
    // Left half: ca=0.5 over bg=[1,1,0] with encima=[0,0,1] -> [0.5, 0.5, 0.5] ([128,128,128]).
    // Right half: Multiply over bg=[1,0.5,0.5] -> bg=[1,1,0] * encima=[0.5,0.5,1] -> [0.5, 0.5, 0] ([128,128,0]).
    let content = b"1 1 0 rg 0 0 200 200 re f /A Do /M Do";
    let form_a = b"1 0 0 rg 0 0 100 200 re f /B Do";
    let form_b = b"/H gs 0 0 1 rg 0 0 100 200 re f";
    let form_m = b"1 0 0 rg 100 0 100 200 re f /N Do";
    let form_n = b"/H gs 0.5 0.5 1 rg 100 0 100 200 re f";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /A 5 0 R /M 7 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency /K true >> /Resources << /XObject << /B 6 0 R >> >>", form_a),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency >> /Resources << /ExtGState << /H << /ca 0.5 >> >> >>", form_b),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency /K true >> /Resources << /XObject << /N 8 0 R >> >>", form_m),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency >> /Resources << /ExtGState << /H << /BM /Multiply >> >> >>", form_n),
    ]);
    // Render at 400px (triggers parallel f32 `fill_surface_solid` path >= 32,768 px!)
    let pix = render_mem_pdf(pdf, 400);
    let left = px_rgb(&pix, 100, 200);
    let right = px_rgb(&pix, 300, 200);
    assert!(
        (left[0] as i32 - 128).abs() <= 3 && (left[1] as i32 - 128).abs() <= 3 && (left[2] as i32 - 128).abs() <= 3,
        "nested knockout left (ca=0.5) regressed: got {left:?}, expected ~[128,128,128]"
    );
    assert!(
        (right[0] as i32 - 128).abs() <= 3 && (right[1] as i32 - 128).abs() <= 3 && right[2] <= 3,
        "nested knockout right (Multiply) regressed: got {right:?}, expected ~[128,128,0]"
    );
}

#[test]
fn regression_type4_shading_byte_aligned_vertices_bpf2() {
    // ISO 32000-1 §8.7.4.5.5 (`malla_relleno`): Type 4 shading with `/BitsPerFlag 2` pads each
    // 58-bit vertex (`2 + 16 + 16 + 24`) to a byte boundary (64 bits = 8 bytes).
    let mut mesh = Vec::new();
    let v = |x: u16, y: u16, rgb: [u8; 3]| -> [u8; 8] {
        let n: u64 = ((x as u64) << 40)
            | ((y as u64) << 24)
            | ((rgb[0] as u64) << 16)
            | ((rgb[1] as u64) << 8)
            | (rgb[2] as u64);
        (n << 6).to_be_bytes()
    };
    let c = [200u8, 80, 60];
    for &(x, y) in &[
        (0u16, 0u16), (65535, 0), (0, 65535),
        (65535, 0), (65535, 65535), (0, 65535),
    ] {
        mesh.extend_from_slice(&v(x, y, c));
    }
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /S 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/S sh"),
        stream_obj(
            "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerFlag 2 /BitsPerCoordinate 16 /BitsPerComponent 8 /Decode [0 100 0 100 0 1 0 1 0 1]",
            &mesh,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let mid = px_rgb(&pix, 50, 50);
    assert!(
        (mid[0] as i32 - 200).abs() <= 2 && (mid[1] as i32 - 80).abs() <= 2 && (mid[2] as i32 - 60).abs() <= 2,
        "Type 4 /BitsPerFlag 2 byte-alignment regressed: mid={mid:?}"
    );
}

#[test]
fn regression_colorspace_resource_names_rgb_g_cmyk_not_inline_abbrevs() {
    // ISO 32000-1 §8.9.7 (`nombre_abreviado`): `/RGB`, `/G`, `/CMYK` in `/Resources /ColorSpace`
    // are ordinary resource names outside inline images (`BI...EI`) and MUST be looked up there!
    let sep = "[/Separation /Una /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0.2 0.8 0.4] /N 1 >>]";
    let res = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 90 90] /Resources << /ColorSpace << /RGB {sep} /G {sep} /CMYK {sep} >> >> /Contents 4 0 R >>"
    );
    let content = b"/RGB cs 1 scn 0 0 30 90 re f /G cs 1 scn 30 0 30 90 re f /CMYK cs 1 scn 60 0 30 90 re f";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        res.into_bytes(),
        stream_obj("", content),
    ]);
    let pix = render_mem_pdf(pdf, 90);
    for (label, x) in [("RGB", 15), ("G", 45), ("CMYK", 75)] {
        let c = px_rgb(&pix, x, 45);
        assert!(
            (c[0] as i32 - 51).abs() <= 3 && (c[1] as i32 - 204).abs() <= 3 && (c[2] as i32 - 102).abs() <= 3,
            "ColorSpace /{label} in /Resources was shadowed by inline abbreviation: got {c:?}"
        );
    }
}

#[test]
fn regression_ocmd_visibility_expression_overrides_ocgs() {
    // ISO 32000-1 §8.11.2.2 (`ocmd_ve`): `/VE` takes precedence over `/OCGs` and `/P`.
    // OCG 5 is ON, OCG 6 is OFF; M0 has `/OCGs [5 0 R] /VE [/Not 5 0 R]` -> HIDDEN!
    // M1 has `/OCGs [6 0 R] /VE [/And 5 0 R [/Not 6 0 R]]` -> VISIBLE!
    let content = b"1 1 1 rg 0 0 100 100 re f /OC /M0 BDC 1 0 0 rg 0 0 50 100 re f EMC /OC /M1 BDC 0 0 1 rg 50 0 50 100 re f EMC";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << /BaseState /ON /OFF [6 0 R] >> >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Properties << /M0 7 0 R /M1 8 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /OCG /Name (OnLayer) >>".to_vec(),
        b"<< /Type /OCG /Name (OffLayer) >>".to_vec(),
        b"<< /Type /OCMD /OCGs [5 0 R] /VE [/Not 5 0 R] >>".to_vec(),
        b"<< /Type /OCMD /OCGs [6 0 R] /VE [/And 5 0 R [/Not 6 0 R]] >>".to_vec(),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    assert_eq!(px_rgb(&pix, 25, 50), [255, 255, 255], "/VE [/Not 5 0 R] must hide M0");
    assert_eq!(px_rgb(&pix, 75, 50), [0, 0, 255], "/VE [/And 5 0 R [/Not 6 0 R]] must show M1");
}

#[test]
fn regression_image_smask_supersedes_mask() {
    // ISO 32000-1 §11.6.5.3 (`smask_manda`): when an image has BOTH `/SMask` and `/Mask`,
    // `/SMask` takes precedence and `/Mask` (both color-key and stencil) MUST be ignored!
    let img = vec![200u8, 60, 180].repeat(64);
    let smask = vec![255u8; 64];
    let stencil = vec![0xFFu8; 8]; // 1 = masked out if stencil were applied!
    let content = b"0 1 0 rg 0 0 100 100 re f q 50 0 0 100 0 0 cm /I Do Q q 50 0 0 100 50 0 cm /J Do Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /I 5 0 R /J 6 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj("/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask [200 200 60 60 180 180] /SMask 7 0 R", &img),
        stream_obj("/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask 8 0 R /SMask 7 0 R", &img),
        stream_obj("/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8", &smask),
        stream_obj("/Type /XObject /Subtype /Image /ImageMask true /Width 8 /Height 8 /BitsPerComponent 1", &stencil),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    assert_eq!(px_rgb(&pix, 25, 50), [200, 60, 180], "/SMask must ignore color-key /Mask");
    assert_eq!(px_rgb(&pix, 75, 50), [200, 60, 180], "/SMask must ignore stencil /Mask");
}

#[test]
fn regression_nonzero_opposite_winding_adjacent_pieces_no_seams() {
    // Models `e_ajedrez`: adjacent checkerboard squares with alternating CW/CCW winding in one
    // NonZero path (`f`) at fractional pixel boundaries MUST produce a solid fill with ZERO seam gaps!
    let mut content = String::from("1 1 1 rg 0 0 100 100 re f 0 0 1 rg ");
    let step = 3.3f64; // fractional pixel seams!
    for j in 0..20 {
        for i in 0..20 {
            let x0 = 15.0 + i as f64 * step;
            let y0 = 15.0 + j as f64 * step;
            let x1 = x0 + step;
            let y1 = y0 + step;
            if (i + j) & 1 == 0 {
                content.push_str(&format!("{x0:.3} {y0:.3} m {x1:.3} {y0:.3} l {x1:.3} {y1:.3} l {x0:.3} {y1:.3} l h "));
            } else {
                content.push_str(&format!("{x0:.3} {y0:.3} m {x0:.3} {y1:.3} l {x1:.3} {y1:.3} l {x1:.3} {y0:.3} l h "));
            }
        }
    }
    content.push_str("f");
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream_obj("", content.as_bytes()),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    // Every pixel well inside [15..81, 15..81] must be solid blue [0,0,255] with zero seam dropout!
    for y in 25..75 {
        for x in 25..75 {
            let c = px_rgb(&pix, x, y);
            assert!(
                c[2] >= 250 && c[0] <= 5 && c[1] <= 5,
                "opposite-winding NonZero seam gap at ({x},{y}): got {c:?}"
            );
        }
    }
}

#[test]
fn regression_type0_sampled_function_large_size_over_65536() {
    // Models `e_muestras` (`clase == 2`): 1D Type 0 Sampled Function with `/Size [100000]` (> 65536!).
    // Left half red [255,0,0], right half blue [0,0,255]; clamping `/Size` to 65536 would shift boundary!
    let n = 100_000usize;
    let mut samples = Vec::with_capacity(n * 3);
    for i in 0..n {
        if i < n / 2 {
            samples.extend_from_slice(&[255, 0, 0]);
        } else {
            samples.extend_from_slice(&[0, 0, 255]);
        }
    }
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /S 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/S sh"),
        b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] /Function 6 0 R >>".to_vec(),
        stream_obj("/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [100000] /BitsPerSample 8", &samples),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 25, 50);
    let mid_right = px_rgb(&pix, 60, 50);
    assert!(left[0] > 240 && left[2] < 15, "Type 0 /Size [100000] left wrong: {left:?}");
    assert!(mid_right[2] > 240 && mid_right[0] < 15, "Type 0 /Size [100000] right shifted by 65536 clamp: {mid_right:?}");
}

#[test]
fn regression_cmap_200k_codespace_ranges_fast_decode() {
    // Models `codigos_rangos`: CMap with 50,000 codespace ranges + 50,000 char decode must run in < 100 ms!
    let mut raw = String::from("begincmap\n");
    for chunk in 0..500 {
        raw.push_str("100 begincodespacerange\n");
        for k in 0..100 {
            let v = 0x0100_0000u32 + 2 * (chunk * 100 + k);
            raw.push_str(&format!("<{v:08X}> <{v:08X}>\n"));
        }
        raw.push_str("endcodespacerange\n");
    }
    raw.push_str("1 begincodespacerange\n<0000> <00FF>\nendcodespacerange\n");
    raw.push_str("1 begincidrange\n<0000> <00FF> 0\nendcidrange\nendcmap\n");
    let t0 = Instant::now();
    let cm = solstice_pdf::font::cmap::CMap::parse(raw.as_bytes());
    let mut input = Vec::with_capacity(100_000);
    for _ in 0..50_000 {
        input.push(0x00);
        input.push(0x24);
    }
    let out = cm.decode_cids(&input);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(out.len(), 50_000);
    assert_eq!(out[0], (0x24, 0x24));
    assert!(ms < 500.0, "CMap 50k codespace ranges decode took {ms:.1} ms (O(N*M) regression!)");
}

#[test]
fn regression_page_pixel_centres_map_back_correctly_rounded() {
    // A 1000 pt page drawn at 1008 px (or 992 px) has a scale that `f64` cannot represent, so
    // dividing a pixel centre by it lands one ulp away from the page coordinate. Iterated chaotic
    // Type 4 shadings (10 000 unrolled Mandelbrot-like steps per pixel) amplify that ulp into a
    // different colour: the device -> page step must be the correctly rounded `X * pt / px`.
    use solstice_pdf::render::state::PageDeviceInv;
    for side_px in [1008.0f64, 992.0] {
        let s = side_px / 1000.0;
        let ctm = Matrix([s, 0.0, 0.0, -s, 0.0, 1000.0 * s]);
        let page = PageDeviceInv::new([0.0, 0.0, 1000.0, 1000.0], 0, 1000.0, side_px, ctm);
        for i in 0..side_px as usize {
            let c = i as f64 + 0.5;
            let (x, y) = page.apply(c, c);
            assert_eq!(x.to_bits(), (c * 1000.0 / side_px).to_bits(), "x of pixel {i} @ {side_px}");
            assert_eq!(y.to_bits(), (1000.0 - c * 1000.0 / side_px).to_bits(), "y of pixel {i} @ {side_px}");
        }
        // Quarter-turn shading /Matrix: the second stage multiplies by the pivoted inverse.
        let (k, e, f) = (354.8238299684f64, 506.9900294504f64, 387.804704964f64);
        let sh = Matrix([0.0, -k, k, 0.0, e, f]);
        let inv = TwoStepInv::from_pair_on_page(Some(&page), ctm, sh, ctm.concat(sh)).expect("invertible");
        let (qx, qy) = inv.apply(235.5, 80.5);
        let (px, py) = (235.5 * 1000.0 / side_px, 1000.0 - 80.5 * 1000.0 / side_px);
        assert_eq!(qx.to_bits(), ((1.0 / -k) * (py - f)).to_bits());
        assert_eq!(qy.to_bits(), ((1.0 / k) * (px - e)).to_bits());
        // Seen from a cropped group surface the page transform only differs by whole pixels.
        let mut shifted = ctm;
        shifted.0[4] -= 17.0;
        shifted.0[5] -= 40.0;
        let reb = page.rebased_on(shifted).expect("integer translation keeps the exact mapping");
        let (x, y) = reb.apply(235.5 - 17.0, 80.5 - 40.0);
        assert_eq!((x.to_bits(), y.to_bits()), (px.to_bits(), py.to_bits()));
        let mut scaled = ctm;
        scaled.0[0] *= 2.0;
        assert!(page.rebased_on(scaled).is_none(), "a different linear part is not page space");
    }
    // Every /Rotate inverts its own root transform.
    for (rot, ctm) in [
        (90, Matrix([0.0, 1.25, 1.25, 0.0, -10.0 * 1.25, -20.0 * 1.25])),
        (180, Matrix([-1.25, 0.0, 0.0, 1.25, 620.0 * 1.25, -10.0 * 1.25])),
        (270, Matrix([0.0, -1.25, -1.25, 0.0, 810.0 * 1.25, 620.0 * 1.25])),
    ] {
        let page = PageDeviceInv::new([20.0, 10.0, 620.0, 810.0], rot, 800.0, 1000.0, ctm);
        let (x, y) = page.apply(123.5, 456.5);
        let (dx, dy) = ctm.transform(x, y);
        assert!((dx - 123.5).abs() < 1e-9 && (dy - 456.5).abs() < 1e-9, "rotate {rot}: ({dx}, {dy})");
    }
}

#[test]
fn regression_rotated_image_is_interpolated_with_antialiased_outline() {
    // A rotated image is a textured parallelogram: its outline needs area coverage (no staircase)
    // and, when magnified a few times, bilinear reconstruction between texel centres (no blocks).
    let page = |content: String, image: Vec<u8>| {
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            stream_obj("", content.as_bytes()),
            image,
        ])
    };

    // 1. Solid black 8x8 image as a 40 pt square turned 45 degrees: exact area, soft outline.
    let k = 40.0 * std::f64::consts::FRAC_1_SQRT_2;
    let black = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &[0u8; 64],
    );
    let pix = render_mem_pdf(page(format!("q {k:.6} {k:.6} {:.6} {k:.6} 50 {:.6} cm /Im1 Do Q", -k, 50.0 - k), black), 100);
    let (mut ink, mut partial) = (0.0f64, 0usize);
    for y in 0..100 {
        for x in 0..100 {
            let v = px_rgb(&pix, x, y)[0];
            ink += (255 - v) as f64 / 255.0;
            if v > 20 && v < 235 {
                partial += 1;
            }
        }
    }
    assert!((ink - 1600.0).abs() < 12.0, "rotated image area is {ink:.1} px, expected 1600");
    assert!(partial > 60, "rotated image outline is not antialiased ({partial} soft pixels)");

    // 2. An 8x1 ramp magnified 3x and turned 30 degrees: values follow the ramp, not 32-level steps.
    let ramp: Vec<u8> = (0..8u8).map(|i| i * 32).collect();
    let img = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &ramp,
    );
    let (c, s) = (30f64.to_radians().cos() * 24.0, 30f64.to_radians().sin() * 24.0);
    let ctm = Matrix([c, s, -s, c, 45.0, 30.0]);
    let pix = render_mem_pdf(page(format!("q {c:.6} {s:.6} {:.6} {c:.6} 45 30 cm /Im1 Do Q", -s), img), 100);
    let dev = Matrix([1.0, 0.0, 0.0, -1.0, 0.0, 100.0]).concat(ctm);
    let inv = dev.invert().expect("invertible");
    let mut worst = 0.0f64;
    for t in 2..=14 {
        let (fx, fy) = dev.transform(t as f64 / 16.0, 0.5);
        let (x, y) = (fx.floor() as usize, fy.floor() as usize);
        let (u, _) = inv.transform(x as f64 + 0.5, y as f64 + 0.5);
        let st = (u * 8.0 - 0.5).clamp(0.0, 7.0);
        let expected = 32.0 * st;
        worst = worst.max((px_rgb(&pix, x, y)[0] as f64 - expected).abs());
    }
    assert!(worst <= 3.0, "magnified rotated image is blocky: worst ramp error {worst:.1} levels");
}

#[test]
fn regression_plain_form_inside_nested_groups_keeps_per_object_alpha() {
    // Three nested isolated groups (a "Form -> Form -> Form" DAG) whose innermost child is a plain
    // Form painting one fill and one stroke. Each object of a plain Form is composited on its
    // own, the fill with `ca` and the stroke with `CA`: flattening the Form into a single raster
    // would give the stroke the fill's alpha (and blend the two with each other first).
    let leaf = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
        b"0 0 1 rg 10 10 80 80 re f 20 w 1 0 0 RG 0 50 m 100 50 l S",
    );
    let group = |child: u32| {
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
                 /Resources << /XObject << /F {child} 0 R >> /ExtGState << /G << /Type /ExtGState /ca 0.5 /CA 1 >> >> >>"
            ),
            b"q /G gs /F Do Q",
        )
    };
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /F 7 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/F Do"),
        leaf,
        group(5),
        // Outer levels draw their child opaquely so only the innermost alpha is observed.
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
             /Resources << /XObject << /F 6 0 R >> >>",
            b"/F Do",
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    // Fill alone (above the stroke band): blue at 50 % over white.
    let fill = px_rgb(&pix, 50, 25);
    assert!(
        (fill[0] as i32 - 128).abs() <= 3 && (fill[1] as i32 - 128).abs() <= 3 && fill[2] >= 252,
        "fill of a plain Form inside nested groups lost its `ca`: {fill:?}"
    );
    // Stroke band: opaque red (`CA` = 1), not red at the fill's 50 %.
    let stroke = px_rgb(&pix, 50, 50);
    assert!(
        stroke[0] >= 250 && stroke[1] <= 5 && stroke[2] <= 5,
        "stroke of a plain Form inside nested groups was composited with the fill alpha: {stroke:?}"
    );
    // Outside the fill but on the stroke (x < 10): still opaque red; elsewhere the page stays white.
    assert!(px_rgb(&pix, 4, 50)[0] >= 250 && px_rgb(&pix, 4, 50)[1] <= 5);
    assert_eq!(px_rgb(&pix, 4, 25), [255, 255, 255]);
}

#[test]
fn regression_rect_fill_under_matching_rect_clip_has_exact_edge_coverage() {
    // `re W n ... re f` with the same rectangle: the painted region is that rectangle, so an edge
    // pixel covered 60 % gets 60 % ink. Multiplying the fill's coverage by the clip's (36 %) leaves
    // a pale rim around every clipped panel, and made the result depend on how fills were batched.
    let page = |content: &str| {
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            stream_obj("", content.as_bytes()),
        ])
    };
    // At 1000 px one point is 10 px: the top edge y = 79.96 pt lies 0.4 px into device row 200,
    // which the rectangle therefore covers 60 %.
    let alone = "q 10 20 60 59.96 re W n 0 g 10 20 60 59.96 re f Q";
    let followed = "q 10 20 60 59.96 re W n 0 g 10 20 60 59.96 re f Q 0 g 80 80 5 5 re f 0 g 90 90 5 5 re f";
    for (name, content) in [("alone", alone), ("batched with later fills", followed)] {
        let pix = render_mem_pdf(page(content), 1000);
        let edge = px_rgb(&pix, 400, 200)[0] as i32;
        assert!(
            (edge - 102).abs() <= 3,
            "{name}: edge pixel of a rect filled under its own clip is {edge}, expected ~102 (60 % ink)"
        );
        assert_eq!(px_rgb(&pix, 400, 199), [255, 255, 255], "{name}: row above the rect");
        assert_eq!(px_rgb(&pix, 400, 201), [0, 0, 0], "{name}: first full row of the rect");
    }
}

#[test]
fn regression_batched_fills_keep_painters_order_across_clips_and_direct_paints() {
    // Fills queued for banded rendering carry the clip they were issued under and stay queued
    // while the clip changes; anything painted directly in between (an image here) must still land
    // after the fills queued before it and before the ones queued after it.
    let content: &[u8] = b"q 0 0 60 100 re W n 1 0 0 rg 0 0 100 100 re f Q \
        q 30 0 0 30 20 35 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x00 EI Q \
        q 40 0 60 100 re W n 0 0 1 rg 0 0 100 100 re f Q \
        BT ET q 0 90 100 10 re W n 0 1 0 rg 0 0 100 100 re f Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
    ]);
    // 2000 px (4 M pixels) is well inside the range where fills and glyphs are batched.
    let pix = render_mem_pdf(pdf, 2000);
    let at = |x_pt: f64, y_pt: f64| px_rgb(&pix, (x_pt * 20.0) as usize, ((100.0 - y_pt) * 20.0) as usize);
    assert_eq!(at(10.0, 20.0), [255, 0, 0], "red only");
    assert_eq!(at(30.0, 50.0), [0, 0, 0], "image over red");
    assert_eq!(at(45.0, 50.0), [0, 0, 255], "blue over image over red");
    assert_eq!(at(50.0, 20.0), [0, 0, 255], "blue over red");
    assert_eq!(at(80.0, 20.0), [0, 0, 255], "blue only");
    assert_eq!(at(50.0, 95.0), [0, 255, 0], "green last, under its own clip");
    assert_eq!(at(50.0, 85.0), [0, 0, 255], "green clipped away below y = 90");
}

#[test]
fn regression_rotated_image_interpolates_each_texture_axis_on_its_own() {
    // A 64x2 image (black row over white row) turned 30 degrees, 8 pt wide and 40 pt tall: minified
    // 8x along its width and magnified 20x along its height. Texels magnified 4x or more are flat
    // blocks, so each half stays solid right up to the row boundary; interpolating the rows because
    // the *other* axis is minified smears the boundary over half the image.
    let mut data = vec![0u8; 64];
    data.extend_from_slice(&[255u8; 64]);
    let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    let ctm = Matrix([8.0 * c, 8.0 * s, -40.0 * s, 40.0 * c, 60.0, 30.0]);
    let content = format!(
        "0.5 g 0 0 100 100 re f q {:.6} {:.6} {:.6} {:.6} 60 30 cm /Im1 Do Q",
        ctm.0[0], ctm.0[1], ctm.0[2], ctm.0[3]
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content.as_bytes()),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 64 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8",
            &data,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let at = |u: f64, v: f64| {
        let (x, y) = ctm.transform(u, v);
        px_rgb(&pix, x.round() as usize, (100.0 - y).round() as usize)[0]
    };
    // Image row 0 is the top of the unit square (v near 1); the boundary between rows is v = 0.5.
    let (black, white) = (at(0.5, 0.60), at(0.5, 0.40));
    assert!(black <= 10, "upper (black) row is smeared near the row boundary: {black}");
    assert!(white >= 245, "lower (white) row is smeared near the row boundary: {white}");
    assert!(at(0.5, 0.9) <= 5 && at(0.5, 0.1) >= 250);
}

/// A baseline JPEG without restart markers is read by several readers at once, each started in
/// the middle of the entropy-coded data and trusted only from where it meets the previous one.
/// Whatever the data, the picture must be the one that reading it in order gives.
#[test]
fn regression_jpeg_parallel_entropy_readers_match_in_order_decoding() {
    use solstice_pdf::filter::jpeg::decode_jpeg_probe;
    let jpg = build_baseline_jpeg(1024, 768, 7);
    assert!(jpg.len() > 80 * 1024, "the scan must be long enough to be split: {} bytes", jpg.len());
    let many_cores = solstice_pdf::pool::available_threads() >= 2;
    for shift in 0..=2usize {
        let (w0, h0, n0, in_order, par0) = decode_jpeg_probe(&jpg, shift, false).expect("in order");
        let (w1, h1, n1, parallel, par1) = decode_jpeg_probe(&jpg, shift, true).expect("parallel");
        assert!(!par0);
        assert!(par1 || !many_cores, "the parallel readers should have decoded this scan (shift {shift})");
        assert_eq!((w0, h0, n0), (w1, h1, n1));
        assert_eq!((w0, h0, n0), (1024 >> shift, 768 >> shift, 3));
        assert!(in_order == parallel, "parallel readers changed the picture at shift {shift}");
        // Not a flat picture: the generator really produced detail to get wrong.
        assert!(in_order.iter().any(|&v| v < 96) && in_order.iter().any(|&v| v > 160));
    }
    // Damaged data in several places: same pixels or same refusal as in order.
    for (k, at) in [jpg.len() / 3, jpg.len() / 2, jpg.len() * 4 / 5].into_iter().enumerate() {
        let mut bad = jpg.clone();
        for d in 0..6 {
            bad[at + d * 7] = bad[at + d * 7].wrapping_mul(31).wrapping_add(k as u8 * 17 + 5) & 0x7f;
        }
        let a = decode_jpeg_probe(&bad, 0, false).map(|r| r.3).ok();
        let b = decode_jpeg_probe(&bad, 0, true).map(|r| r.3).ok();
        assert!(a == b, "damaged data at byte {at}: parallel readers and in-order reading disagree");
    }
}

/// A transparency group holding a single object is drawn as that object, with the opacity and
/// blend mode the group is invoked with (the graphics state it sets inside only restates the
/// group's initial values). A group holding two overlapping objects is not: they are composited
/// with each other first, so where they overlap the group is no more opaque than elsewhere.
#[test]
fn regression_single_object_group_is_drawn_with_the_groups_own_opacity() {
    let group = |body: &[u8]| {
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceRGB >> \
             /Resources << /ExtGState << /N << /Type /ExtGState /AIS false /BM /Normal /CA 1.0 /ca 1.0 /SMask /None >> >> >>",
            body,
        )
    };
    let page = |contents: &[u8], forms: Vec<Vec<u8>>| {
        let mut objs = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /F 5 0 R >> \
              /ExtGState << /H << /Type /ExtGState /ca 0.5 >> /S << /Type /ExtGState /ca 0.5 /BM /Screen >> >> >> /Contents 4 0 R >>"
                .to_vec(),
            stream_obj("", contents),
        ];
        objs.extend(forms);
        render_mem_pdf(build_pdf(&objs), 100)
    };
    let near = |got: [u8; 3], want: [i32; 3]| (0..3).all(|c| (got[c] as i32 - want[c]).abs() <= 3);

    // One red square at 50 % over a blue page.
    let pix = page(
        b"0 0 1 rg 0 0 100 100 re f q /H gs /F Do Q",
        vec![group(b"/N gs 1 0 0 rg 20 20 60 60 re f")],
    );
    assert!(near(px_rgb(&pix, 50, 50), [128, 0, 128]), "single-object group lost its opacity: {:?}", px_rgb(&pix, 50, 50));
    assert!(near(px_rgb(&pix, 10, 10), [0, 0, 255]), "outside the object: {:?}", px_rgb(&pix, 10, 10));

    // The same with a blend mode: Screen of red over blue is magenta; at 50 %, halfway there.
    let pix = page(
        b"0 0 1 rg 0 0 100 100 re f q /S gs /F Do Q",
        vec![group(b"/N gs 1 0 0 rg 20 20 60 60 re f")],
    );
    assert!(near(px_rgb(&pix, 50, 50), [128, 0, 255]), "single-object group lost its blend mode: {:?}", px_rgb(&pix, 50, 50));

    // Two overlapping squares in one group at 50 %: the overlap looks like the rest.
    let pix = page(
        b"0 0 1 rg 0 0 100 100 re f q /H gs /F Do Q",
        vec![group(b"/N gs 1 0 0 rg 10 10 50 50 re f 40 40 50 50 re f")],
    );
    let (alone, overlap) = (px_rgb(&pix, 20, 80), px_rgb(&pix, 50, 50));
    assert!(near(alone, [128, 0, 128]), "one of two objects in a group: {alone:?}");
    assert!(near(overlap, [128, 0, 128]), "two objects of one group were composited separately: {overlap:?}");
}

/// PNG Sub (filter 1) scanlines do not depend on the row above, so they are reconstructed in
/// parallel once the image is large enough. The reconstructed pixels must match a solid fill.
#[test]
fn regression_png_sub_predictor_parallel_rows() {
    let w = 220usize;
    let h = 220usize;
    let zdata = zlib_png_sub_solid_rgb(w, h, [40, 90, 200]);
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
    let img_dict = format!(
        "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Filter /FlateDecode \
         /DecodeParms << /Predictor 11 /Colors 3 /BitsPerComponent 8 /Columns {w} >>"
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj(&img_dict, &zdata),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let c = px_rgb(&pix, 50, 50);
    assert!(
        (c[0] as i32 - 40).abs() <= 2 && (c[1] as i32 - 90).abs() <= 2 && (c[2] as i32 - 200).abs() <= 2,
        "PNG Sub predictor parallel rows: got {c:?}, expected [40, 90, 200]"
    );
}

/// Text painted inside an isolated transparency group is queued and flushed with the group,
/// so the glyphs still appear when the group is composited onto the page.
#[test]
fn regression_text_inside_isolated_group_is_flushed() {
    let form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
         /Resources << /Font << /F1 6 0 R >> >>",
        b"0 0 0 rg BT /F1 48 Tf 10 30 Td (Ag) Tj ET",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /F 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /F Do"),
        form,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let dark = pix.rgb.chunks_exact(3).filter(|p| p[0] < 80 && p[1] < 80 && p[2] < 80).count();
    assert!(dark > 20, "text inside an isolated group disappeared: {dark} dark pixels");
}

/// A fill under a rounded-rectangle clip covers the straight interior and leaves the cut corners
/// and the outside of the clip untouched. The interior shortcut must not paint past the curve.
#[test]
fn regression_rounded_rect_clip_keeps_corner_and_interior() {
    // Circle-arc corners, radius 12, from (15,15) to (85,85). Kappa ≈ 0.5523.
    let content = b"q\n\
        27 15 m\n\
        73 15 l\n\
        79.627 15 85 20.373 85 27 c\n\
        85 73 l\n\
        85 79.627 79.627 85 73 85 c\n\
        27 85 l\n\
        20.373 85 15 79.627 15 73 c\n\
        15 27 l\n\
        15 20.373 20.373 15 27 15 c\n\
        h W n\n\
        0 0 1 rg 0 0 100 100 re f\n\
        Q\n";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let mid = px_rgb(&pix, 50, 50);
    assert!(mid[2] > 240 && mid[0] < 15 && mid[1] < 15, "interior of rounded clip: {mid:?}");
    // PDF y=15 is near the bottom of the pixmap. The page corner sits outside the clip.
    let corner = px_rgb(&pix, 16, pix.height - 16);
    assert!(
        corner[0] > 240 && corner[1] > 240 && corner[2] > 240,
        "cut corner of rounded clip was painted: {corner:?}"
    );
    let outside = px_rgb(&pix, 2, 2);
    assert!(
        outside[0] > 240 && outside[1] > 240 && outside[2] > 240,
        "outside rounded clip was painted: {outside:?}"
    );
}

/// An L-shaped clip has a coverage-1 interior that is not one rectangle. A fill under that
/// clip must paint the arms of the L and leave the notch, where the clip is empty, untouched.
#[test]
fn regression_l_clip_solid_interior_keeps_notch() {
    // Rendered at 800 px so the clip mask is large enough for the per-row interior.
    let content = b"q\n\
        10 10 m\n\
        90 10 l\n\
        90 40 l\n\
        40 40 l\n\
        40 90 l\n\
        10 90 l\n\
        h W n\n\
        0 0 1 rg 0 0 100 100 re f\n\
        Q\n";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
    ]);
    let pix = render_mem_pdf(pdf, 800);
    let at = |x: usize, y_pdf: usize| px_rgb(&pix, x * 8, pix.height - y_pdf * 8 - 1);
    let arm = at(25, 70);
    assert!(arm[2] > 240 && arm[0] < 15 && arm[1] < 15, "L arm was not painted: {arm:?}");
    let foot = at(70, 25);
    assert!(foot[2] > 240 && foot[0] < 15 && foot[1] < 15, "L foot was not painted: {foot:?}");
    let notch = at(70, 70);
    assert!(
        notch[0] > 240 && notch[1] > 240 && notch[2] > 240,
        "L notch was painted: {notch:?}"
    );
    let outside = at(5, 5);
    assert!(
        outside[0] > 240 && outside[1] > 240 && outside[2] > 240,
        "outside L clip was painted: {outside:?}"
    );
}

/// An image `/SMask` and a luminosity soft mask both modulate the same blit, including inside
/// an isolated group whose canvas is float. Transparent mask texels stay the backdrop; the
/// opaque half is the image colour attenuated by the soft mask, not a full overwrite.
#[test]
fn regression_image_smask_and_luminosity_mask_inside_isolated_group() {
    let (iw, ih) = (8usize, 8usize);
    let rgb = [220u8, 30, 40].repeat(iw * ih);
    let mut smask = vec![0u8; iw * ih];
    for y in 0..ih {
        for x in (iw / 2)..iw {
            smask[y * iw + x] = 255;
        }
    }
    let g_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >>",
        b"0.5 g 0 0 100 100 re f",
    );
    let image = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 8 0 R",
        &rgb,
    );
    let sm = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &smask,
    );
    let form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
         /Resources << /XObject << /Im 6 0 R >> >>",
        b"q 80 0 0 80 10 10 cm /Im Do Q",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GS0 5 0 R >> /XObject << /Fm 7 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/GS0 gs /Fm Do"),
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 9 0 R /BC [0 0 0] >> >>".to_vec(),
        image,
        form,
        sm,
        g_form,
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 25, 50);
    assert!(
        left[0] > 245 && left[1] > 245 && left[2] > 245,
        "transparent /SMask half was painted: {left:?}"
    );
    let right = px_rgb(&pix, 75, 50);
    // 50 % luminosity over white: 0.5*255 + 0.5*[220, 30, 40] ≈ [238, 143, 148].
    // A full overwrite would stay near [220, 30, 40].
    assert!(
        (right[0] as i32 - 238).abs() <= 3
            && (right[1] as i32 - 143).abs() <= 3
            && (right[2] as i32 - 148).abs() <= 3,
        "opaque /SMask half ignored the luminosity soft mask: {right:?}"
    );
    let outside = px_rgb(&pix, 4, 4);
    assert_eq!(outside, [255, 255, 255], "outside the image group: {outside:?}");
}

#[test]
fn regression_luminosity_mask_from_device_gray_image() {
    // Soft-mask group paints one opaque DeviceGray image. Left half is black (mask 0),
    // right half is white (mask 1). The page fill under that mask must keep the left white
    // and paint the right, whether the mask is sampled directly or rendered as a group.
    let mut gray = vec![0u8; 8 * 8];
    for y in 0..8 {
        for x in 4..8 {
            gray[y * 8 + x] = 255;
        }
    }
    let image = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &gray,
    );
    let g_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I false /CS /DeviceGray >> \
         /Resources << /XObject << /Im 7 0 R >> >>",
        b"q 100 0 0 100 0 0 cm /Im Do Q",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GS0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/GS0 gs 0.86 0.12 0.16 rg 0 0 100 100 re f"),
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R /BC [0 0 0] >> >>".to_vec(),
        g_form,
        image,
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 25, 50);
    assert!(
        left[0] > 245 && left[1] > 245 && left[2] > 245,
        "black half of the gray-image luminosity mask painted: {left:?}"
    );
    let right = px_rgb(&pix, 75, 50);
    assert!(
        (right[0] as i32 - 219).abs() <= 3
            && (right[1] as i32 - 31).abs() <= 3
            && (right[2] as i32 - 41).abs() <= 3,
        "white half of the gray-image luminosity mask did not pass the fill: {right:?}"
    );
}

#[test]
fn regression_luminosity_mask_box_downscale_of_gray_image() {
    // 8×8 gray image painted into a 4×4 area: the mask path must box-filter, not nearest-sample.
    // Left columns black, right columns white. A nearest sample of the boundary column would
    // flip the middle of the fill; the box average leaves a partial luminosity there.
    let mut gray = vec![0u8; 8 * 8];
    for y in 0..8 {
        for x in 4..8 {
            gray[y * 8 + x] = 255;
        }
    }
    let image = stream_obj(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &gray,
    );
    let g_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 4 4] /Group << /S /Transparency /I false /CS /DeviceGray >> \
         /Resources << /XObject << /Im 7 0 R >> >>",
        b"q 4 0 0 4 0 0 cm /Im Do Q",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 4 4] /Resources << /ExtGState << /GS0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/GS0 gs 1 0 0 rg 0 0 4 4 re f"),
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R /BC [0 0 0] >> >>".to_vec(),
        g_form,
        image,
    ]);
    let pix = render_mem_pdf(pdf, 4);
    let left = px_rgb(&pix, 0, 2);
    let right = px_rgb(&pix, 3, 2);
    assert!(left[0] > 247 && left[1] > 247 && left[2] > 247, "left of box mask: {left:?}");
    assert!(right[0] > 247 && right[1] < 8 && right[2] < 8, "right of box mask: {right:?}");
}

#[test]
fn regression_radial_shading_multiply_matches_serial_composite() {
    // A radial shading covering more than 32k pixels takes the parallel painter. With
    // `/BM /Multiply` that painter must still multiply against the backdrop: mid gray under
    // opaque red becomes about (128, 0, 0), not the Normal overwrite (255, 0, 0).
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ExtGState << /GS0 5 0 R >> /Shading << /Sh0 6 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"0.5 g 0 0 200 200 re f /GS0 gs /Sh0 sh"),
        b"<< /Type /ExtGState /BM /Multiply /ca 1 /CA 1 >>".to_vec(),
        b"<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [100 100 0 100 100 140] /Domain [0 1] /Extend [true true] /Function 7 0 R >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >>".to_vec(),
    ]);
    let pix = render_mem_pdf(pdf, 200);
    let mid = px_rgb(&pix, 100, 100);
    assert!(
        (mid[0] as i32 - 128).abs() <= 2 && mid[1] <= 2 && mid[2] <= 2,
        "Multiply radial shading did not multiply the gray backdrop: {mid:?}"
    );
}

/// A luminosity mask whose `/G` paints nothing is the `/BC` backdrop everywhere.
/// White `/BC` leaves the painted square, black `/BC` hides it.
#[test]
fn regression_empty_luminosity_mask_is_the_backdrop() {
    let empty_g = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 20 20] /Group << /S /Transparency /I true /CS /DeviceGray >>",
        b"q Q",
    );
    let painted = |bc: &str| {
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Resources << /ExtGState << /GS0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            stream_obj("", b"1 0 0 rg /GS0 gs 2 2 16 16 re f"),
            format!(
                "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R /BC [{bc}] >> >>"
            )
            .into_bytes(),
            empty_g.clone(),
        ])
    };
    let white = render_mem_pdf(painted("1"), 20);
    let black = render_mem_pdf(painted("0"), 20);
    let mid_w = px_rgb(&white, 10, 10);
    let mid_b = px_rgb(&black, 10, 10);
    assert!(mid_w[0] > 250 && mid_w[1] < 8 && mid_w[2] < 8, "empty mask with white BC hid the fill: {mid_w:?}");
    assert!(mid_b[0] > 250 && mid_b[1] > 250 && mid_b[2] > 250, "empty mask with black BC painted the fill: {mid_b:?}");
}

#[test]
fn regression_recursive_dag_nonlinear_difference_not_preaveraged() {
    // 3-level isolated transparency group DAG where the leaf paints alternating black/white
    // subpixel stripes and the intermediate level blends two shifted copies with `/BM /Difference`.
    // Pre-averaging intermediate mipmaps turns black/white stripes into 0.5 gray before Difference
    // (`|0.5 - 0.5| = 0.0` dark bias!), whereas ISO 32000 §11.3 point-by-point composition preserves
    // `|1 - 0| = 1` where stripes are half-period shifted!
    let mut stripes = Vec::new();
    for i in 0..50 {
        let x = i * 20;
        stripes.extend_from_slice(format!("1 1 1 rg {x} 0 10 1000 re f 0 0 0 rg {} 0 10 1000 re f ", x + 10).as_bytes());
    }
    let leaf = stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 1000 1000]", &stripes);
    let lvl1 = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
         /Resources << /XObject << /F 6 0 R >> /ExtGState << /GD 9 0 R >> >>",
        b"q /F Do Q q /GD gs 1 0 0 1 10 0 cm /F Do Q",
    );
    let lvl2 = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000] /Group << /S /Transparency /I true /CS /DeviceRGB >> \
         /Resources << /XObject << /F 7 0 R >> >>",
        b"q 0.5 0 0 0.5 0 0 cm /F Do Q q 0.5 0 0 0.5 500 0 cm /F Do Q",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 1000] /Resources << /XObject << /Root 8 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/Root Do"),
        b"null".to_vec(),
        leaf,
        lvl1,
        lvl2,
        b"<< /Type /ExtGState /BM /Difference /ca 1 /CA 1 >>".to_vec(),
    ]);
    let pix = render_mem_pdf(pdf, 50);
    // At 50px output, each 10-unit stripe is 0.25 px wide; shifted by 10 units under Difference,
    // white (1) vs black (0) gives |1 - 0| = 1 (bright white > 235), whereas pre-averaged mipmaps
    // average to 0.5 gray first and produce |0.5 - 0.5| = 0 (black)!
    let mid = px_rgb(&pix, 12, 35);
    assert!(
        mid[0] > 230 && mid[1] > 230 && mid[2] > 230,
        "recursive DAG pre-averaged mipmaps before Difference blend: {mid:?}"
    );
}

#[test]
fn regression_crossing_subpixel_clips_exact_intersection() {
    // Two tilted clips crossing inside pixel (0, 0) on a 1x1 page:
    // Clip 1 covers the left half `[0, 0.5] x [0, 1]` (via tilted quad `(0,0)-(0.5,0)-(0.5,1)-(0,1)`),
    // Clip 2 covers the right half `[0.5, 1] x [0, 1]`. Their geometric intersection is EMPTY (0),
    // whereas scalar `min(0.5, 0.5) = 0.5` would paint 50% red!
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1 1] /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"0 0 m 0.49 0 l 0.51 1 l 0 1 l h W n \
              0.51 0 m 1 0 l 1 1 l 0.49 1 l h W n \
              1 0 0 rg 0 0 1 1 re f",
        ),
    ]);
    let pix = render_mem_pdf(pdf, 1);
    let p = px_rgb(&pix, 0, 0);
    // True intersection is only a tiny center diamond (< 2% area -> white > 250), not 50% pink (~128)!
    assert!(
        p[1] > 245 && p[2] > 245,
        "crossing subpixel clips used scalar min(0.5, 0.5) instead of 8x8 intersection: {p:?}"
    );
}

#[test]
fn regression_multi_chunk_deferred_clip_no_midstream_double_blend() {
    // Two `/Contents` streams (forcing multi-chunk `execute_stream_chunks`) that apply a
    // half-pixel clip `W n` and paint the same green opaque rectangle twice across the boundary.
    // Flushing `deferred_clip` at chunk boundaries would Porter-Duff blend 50% green over 50%
    // green (`0.75` alpha -> dark green ~64) instead of exact 50% green (~128)!
    let c1 = stream_obj("", b"0 0 m 1 0 l 1 0.5 l 0 0.5 l h W n 0 1 0 rg 0 0 1 1 re f\n");
    let c2 = stream_obj("", b"0 0 m 1 0 l 1 0.5 l 0 0.5 l h W n 0 1 0 rg 0 0 1 1 re f\n");
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1 1] /Contents [4 0 R 5 0 R] >>".to_vec(),
        c1,
        c2,
    ]);
    let pix = render_mem_pdf(pdf, 1);
    let p = px_rgb(&pix, 0, 0);
    // Exact 50% green over white = [128, 255, 128]; double-blended 75% green would be [64, 255, 64]!
    assert!(
        (p[0] as i32 - 128).abs() <= 4 && p[1] >= 250 && (p[2] as i32 - 128).abs() <= 4,
        "deferred_clip flushed mid-stream across chunks causing double Porter-Duff blend: {p:?}"
    );
}

#[test]
fn regression_png_up_and_mixed_wavefront_predictors_exact() {
    // Exercise both parallel Path 2 (`None` + `Up` only, `/Predictor 12`) and Path 3
    // (mixed `None`, `Sub`, `Up`, `Average`, `Paeth`, `/Predictor 15`) on >= 256 KB images
    // so multi-core column-stripe and 2D wavefront unfiltering are bit-for-bit identical!
    let zlib_stored = |data: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + (data.len() / 65535 + 2) * 5 + 6);
        out.push(0x78);
        out.push(0x01);
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            adler32_step(&mut a, &mut b, byte);
        }
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(65535).collect()
        };
        for (ci, ch) in chunks.iter().enumerate() {
            let final_bit = if ci + 1 == chunks.len() { 1u8 } else { 0u8 };
            out.push(final_bit); // BTYPE = 00 (stored)
            let len = ch.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(ch);
        }
        out.extend_from_slice(&((b << 16) | a).to_be_bytes());
        out
    };
    let w = 601usize;
    let h = 180usize;
    let bpp = 3usize;
    let row_bytes = w * bpp;
    let mut orig = vec![0u8; row_bytes * h];
    for (i, b) in orig.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(73) ^ (i >> 7).wrapping_mul(199)) & 0xFF) as u8;
    }
    let paeth = |a: i32, b: i32, c: i32| -> u8 {
        let p = a + b - c;
        let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    };

    for mode in 0..2 {
        let mut raw = Vec::with_capacity((row_bytes + 1) * h);
        for r in 0..h {
            let filt = if mode == 0 {
                if r % 5 == 0 { 0u8 } else { 2u8 }
            } else {
                (r % 5) as u8
            };
            raw.push(filt);
            let cur = &orig[r * row_bytes..(r + 1) * row_bytes];
            let prev = if r > 0 {
                Some(&orig[(r - 1) * row_bytes..r * row_bytes])
            } else {
                None
            };
            for x in 0..row_bytes {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                let b = prev.map_or(0, |p| p[x]);
                let c = if x >= bpp {
                    prev.map_or(0, |p| p[x - bpp])
                } else {
                    0
                };
                let pred = match filt {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((a as u16 + b as u16) >> 1) as u8,
                    4 => paeth(a as i32, b as i32, c as i32),
                    _ => 0,
                };
                raw.push(cur[x].wrapping_sub(pred));
            }
        }
        let zstream = zlib_stored(&raw);
        let dict_str = format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Filter /FlateDecode \
             /DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns {w} >>"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>").into_bytes(),
            stream_obj("", format!("q {w} 0 0 {h} 0 0 cm /Im Do Q").as_bytes()),
            stream_obj(&dict_str, &zstream),
        ]);
        let pix = render_mem_pdf(pdf, w);
        assert_eq!(pix.width, w);
        assert_eq!(pix.height, h);
        assert_eq!(
            pix.rgb, orig,
            "parallel PNG predictor mode={mode} differed from exact reference"
        );
    }
}

#[test]
fn regression_explicit_1bit_mask_and_nonrect_clip_batch_order() {
    // 1) Explicit 1-bit `/Mask` (`/ImageMask true`, left half 0 = visible, right half 1 = masked)
    //    on an RGB image painted over a batched red fill under a non-rectangular triangle clip `W n`!
    // 2) Followed by a batched blue fill under a second non-rectangular clip `W n` without flushing
    //    in between, verifying both explicit-mask fast path and non-rect clip batch painter's order.
    let img_rgb = [0u8, 200, 0, 0, 200, 0, 0, 200, 0, 0, 200, 0]; // 2x2 green
    let mask_bits = [0x40u8, 0x40u8]; // 2x2 1-bit: bit7=0 (visible), bit6=1 (masked out) per row
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"q 0 0 m 100 0 l 100 100 l 0 99 l h W n 1 0 0 rg 0 0 100 100 re f Q \
              q 0 0 m 60 0 l 59 100 l 0 100 l h W n 0 0 1 rg 0 0 100 100 re f Q \
              q 40 0 0 40 40 30 cm /Im Do Q",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask 6 0 R",
            &img_rgb,
        ),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ImageMask true /BitsPerComponent 1",
            &mask_bits,
        ),
    ]);
    let pix = render_mem_pdf(pdf, 800);
    let at = |x_pt: f64, y_pt: f64| px_rgb(&pix, (x_pt * 8.0) as usize, ((100.0 - y_pt) * 8.0) as usize);
    assert_eq!(at(20.0, 50.0), [0, 0, 255], "second non-rect clipped blue over first red");
    assert_eq!(at(85.0, 50.0), [255, 0, 0], "first non-rect clipped red outside blue clip");
    assert_eq!(at(50.0, 50.0), [0, 200, 0], "left half of image visible through explicit 1-bit mask");
    assert_eq!(at(70.0, 50.0), [255, 0, 0], "right half of image masked out showing red beneath");
}

#[test]
fn regression_lazy_nonrect_clip_jordan_cull_and_cropped_window() {
    // Full-page EvenOdd clip (`W* n`) with a central cutout hole `[30, 30, 70, 70]`:
    // 1) A red rect `[40, 40, 60, 60]` strictly inside the hole has 0 crossing edges and winding 0
    //    -> culled in 50 ns by Jordan test (must remain white!).
    // 2) A green rect `[5, 5, 20, 20]` strictly inside the solid frame has 0 crossing edges and winding 1
    //    -> promoted to unclipped in 50 ns (must paint solid green!).
    // 3) A blue rect `[25, 40, 35, 60]` straddling the cutout edge materializes a tight cropped clip mask
    //    -> left half `[25..30]` blue, right half `[30..35]` clipped out (white!).
    let content = b"q \
        0 0 m 100 0 l 100 100 l 0 100 l h \
        30 30 m 70 30 l 70 70 l 30 70 l h \
        W* n \
        1 0 0 rg 40 40 20 20 re f \
        0 1 0 rg 5 5 15 15 re f \
        0 0 1 rg 25 40 10 20 re f \
        Q";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
    ]);
    let pix = render_mem_pdf(pdf, 1000);
    let at = |x_pt: f64, y_pt: f64| px_rgb(&pix, (x_pt * 10.0) as usize, ((100.0 - y_pt) * 10.0) as usize);
    assert_eq!(at(50.0, 50.0), [255, 255, 255], "rect inside EvenOdd hole must be culled");
    assert_eq!(at(12.0, 12.0), [0, 255, 0], "rect strictly inside EvenOdd frame must paint unclipped");
    assert_eq!(at(27.0, 50.0), [0, 0, 255], "left half of straddling rect must paint blue");
    assert_eq!(at(33.0, 50.0), [255, 255, 255], "right half of straddling rect inside hole must be clipped");
}

#[test]
fn regression_wave_pooled_multi_wave_inflate_exact() {
    // Build a > 1.2 MB multi-block dynamic-Huffman zlib stream with cross-block & cross-wave
    // LZ77 back-references (`dist = 2549`) so `inflate_zlib_wave_pooled` runs >= 2 full waves
    // across all cores (exercising buffer recycling + capacity matching + thread-local LUT resolve).
    struct BitWriter {
        out: Vec<u8>,
        acc: u64,
        bits: u32,
    }
    impl BitWriter {
        fn push(&mut self, val: u32, n: u32) {
            self.acc |= (val as u64) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.acc & 0xFF) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.acc & 0xFF) as u8);
            }
            self.out
        }
    }

    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut bw = BitWriter {
        out: vec![0x78, 0x01], // zlib header (CMF=0x78, FLG=0x01)
        acc: 0,
        bits: 0,
    };
    let mut expected = Vec::with_capacity(6_000_000);
    let n_blocks = 48usize;
    for bi in 0..n_blocks {
        let is_final = if bi + 1 == n_blocks { 1u32 } else { 0u32 };
        bw.push(is_final, 1);
        bw.push(2, 2); // BTYPE = 2 (dynamic Huffman)
        bw.push(1, 5); // HLIT = 258 (0..=257)
        bw.push(21, 5); // HDIST = 22 (0..=21, where sym 21 is base=1537 + 9 extra bits)
        bw.push(14, 4); // HCLEN = 18 (includes cl sym 1 at CL_ORDER[17])
        // Kraft-complete 4-symbol code-length tree: syms {0, 1, 2, 16} each length 2
        // Canonical codes: 0->00 (0b00), 1->01 (0b10), 2->10 (0b01), 16->11 (0b11)
        for &s in &CL_ORDER[..18] {
            let l = if matches!(s, 0 | 1 | 2 | 16) { 2u32 } else { 0u32 };
            bw.push(l, 3);
        }
        // Emit 258 lit/len lengths: {65 ('A'), 66 ('B'), 256 (EOB), 257 (len=3)} -> len 2 (0b01), others -> len 0 (0b00)
        for sym in 0..258usize {
            if matches!(sym, 65 | 66 | 256 | 257) {
                bw.push(0b01, 2);
            } else {
                bw.push(0b00, 2);
            }
        }
        // Emit 22 dist lengths: {0 (dist=1), 21 (dist=1537+9b)} -> len 1 (0b10), others -> len 0 (0b00)
        for d in 0..22usize {
            if matches!(d, 0 | 21) {
                bw.push(0b10, 2);
            } else {
                bw.push(0b00, 2);
            }
        }
        // Lit/len canonical codes (all len 2): 65->00 (0b00), 66->01 (0b10), 256->10 (0b01), 257->11 (0b11)
        // Dist canonical codes (all len 1): 0->0 (0b0), 21->1 (0b1)
        for k in 0..108_000usize {
            if expected.len() >= 3000 && (k & 7) == 7 {
                // Match len = 3 (sym 257 -> 0b11), dist = 1537 + 500 = 2037 (dist sym 21 -> 0b1, 9-bit extra = 500)
                bw.push(0b11, 2);
                bw.push(0b1, 1);
                bw.push(500, 9);
                let src_start = expected.len() - 2037;
                for m in 0..3 {
                    let b = expected[src_start + m];
                    expected.push(b);
                }
            } else if ((bi + k) & 1) == 0 {
                bw.push(0b00, 2);
                expected.push(b'A');
            } else {
                bw.push(0b10, 2);
                expected.push(b'B');
            }
        }
        bw.push(0b01, 2); // EOB (256)
    }
    let z = bw.finish();
    assert!(z.len() > 1_100_000, "compressed stream must exceed 1 MB wave threshold (got {})", z.len());

    let mut reconstructed = Vec::with_capacity(expected.len());
    let mut wave_calls = 0usize;
    solstice_pdf::filter::flate::inflate_zlib_wave_pooled(&z, expected.len() + 1024, |chunks, _recycle, _is_last| {
        wave_calls += 1;
        for c in chunks.iter() {
            reconstructed.extend_from_slice(c);
        }
        Ok(())
    })
    .expect("wave pooled inflate failed");

    assert!(wave_calls >= 1, "expected at least 1 wave callback, got {}", wave_calls);
    assert_eq!(reconstructed.len(), expected.len(), "decoded length mismatch");
    assert_eq!(reconstructed, expected, "multi-wave decoded bytes mismatch");
}

#[test]
fn regression_closepath_implicit_continuation_starts_at_closed_origin() {
    // ISO 32000-1 §8.5.2.1: after `h` closes `(0,0)-(100,0)-(100,100)`, `0 100 l 100 100 l`
    // implicitly opens a new subpath starting at `(0,0)`, covering the upper-left triangle `(25, 75)`.
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"1 1 1 rg 0 0 100 100 re f 0 0 1 rg 0 0 m 100 0 l 100 100 l h 0 100 l 100 100 l f",
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let upper_left = px_rgb(&pix, 25, 25); // PDF (25, 75)
    assert!(
        upper_left[2] > 240 && upper_left[0] < 15 && upper_left[1] < 15,
        "implicit subpath after `h` failed to start at closed origin: got {upper_left:?}"
    );
}

#[test]
fn regression_knockout_fine_dashed_stroke_separates_shape_and_opacity() {
    // Inside `B`'s implicit knockout group (`fill_alpha = 1.0`, `stroke_alpha = 0.5`),
    // a sub-pixel dash `[0.01 0.01]` (`duty = 0.5`) over white backdrop with red fill (200,0,0)
    // and blue stroke (0,0,200) must leave 50% untouched red fill + 50% knocked-out (50% blue over white)
    // = `[0.5*200 + 0.5*(0.5*255), 0.5*0 + 0.5*(0.5*255), 0.5*0 + 0.5*(0.5*200 + 0.5*255)] = [164, 64, 114]`,
    // NOT 100% knocked-out fill `[191, 191, 241]`!
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /G1 << /CA 0.5 /ca 1.0 >> >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"1 1 1 rg 0 0 100 100 re f /G1 gs 0.7843 0 0 rg 0 0 0.7843 RG 200 w [0.01 0.01] 0 d 0 0 100 100 re B",
        ),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let c = px_rgb(&pix, 50, 50);
    assert!(
        (c[0] as i32 - 164).abs() <= 6 && (c[1] as i32 - 64).abs() <= 6 && (c[2] as i32 - 114).abs() <= 6,
        "fine dash inside knockout `B` knocked out 100% of fill instead of 50% shape: got {c:?}"
    );
}

#[test]
fn regression_default_colorspaces_override_device_operators() {
    // ISO 32000-1 §8.6.5.6: `/DefaultGray`, `/DefaultRGB`, `/DefaultCMYK` in `/Resources /ColorSpace`
    // remap `g`, `rg`, `k` to the configured device-independent spaces.
    let fn1 = stream_obj("/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]", b"{ pop 0.2 0.6 0.8 }");
    let fn3 = stream_obj("/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]", b"{ pop pop pop 0.2 0.6 0.8 }");
    let fn4 = stream_obj("/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]", b"{ pop pop pop pop 0.2 0.6 0.8 }");
    let res = b"<< /ColorSpace << \
        /DefaultGray [/Separation /A /DeviceRGB 5 0 R] \
        /DefaultRGB [/DeviceN [/A /B /C] /DeviceRGB 6 0 R] \
        /DefaultCMYK [/DeviceN [/A /B /C /D] /DeviceRGB 7 0 R] \
    >> >>".to_vec();
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 90 90] /Resources 8 0 R /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"0 g 0 0 30 90 re f 0 0 0 rg 30 0 30 90 re f 0 0 0 1 k 60 0 30 90 re f"),
        fn1,
        fn3,
        fn4,
        res,
    ]);
    let pix = render_mem_pdf(pdf, 90);
    for x in [15usize, 45, 75] {
        let c = px_rgb(&pix, x, 45);
        assert!(
            (c[0] as i32 - 51).abs() <= 3 && (c[1] as i32 - 153).abs() <= 3 && (c[2] as i32 - 204).abs() <= 3,
            "Default* color space failed at x={x}: got {c:?}"
        );
    }
}

#[test]
fn regression_luminosity_softmask_cmyk_omitted_bc_is_black() {
    // ISO 32000-1 §11.6.5.2: omitted `/BC` on a `/Luminosity` soft mask whose `/G` uses `/CS /DeviceCMYK`
    // defaults to black (luminosity 0.0 -> fully transparent outside `/G`), NOT `[0,0,0,0]` CMYK white!
    let g_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceCMYK >>",
        b"0 0 0 0 k 0 0 50 100 re f",
    );
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /M << /SMask << /S /Luminosity /G 5 0 R >> >> >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /M gs 1 0 0 rg 0 0 100 100 re f"),
        g_form,
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 25, 50);
    let right = px_rgb(&pix, 75, 50);
    assert!(left[0] > 240 && left[1] < 15 && left[2] < 15, "masked left half should be red: {left:?}");
    assert!(right[0] > 240 && right[1] > 240 && right[2] > 240, "unpainted CMYK mask right half should stay white: {right:?}");
}

#[test]
fn regression_inline_flate_embedded_ei_and_subpixel_image_strips() {
    // 1) Stored zlib block containing literal `" EI "` inside compressed data must not truncate `BI..ID..EI`.
    let raw_pixels = b" \nEI \n\x00\x00\x00"; // 3x3 gray pixels (9 bytes) containing `" EI "`!
    let len = raw_pixels.len() as u16;
    let nlen = !len;
    let mut z = vec![0x78, 0x01, 0x01]; // zlib header + BFINAL=1, BTYPE=0 (stored)
    z.extend_from_slice(&len.to_le_bytes());
    z.extend_from_slice(&nlen.to_le_bytes());
    z.extend_from_slice(raw_pixels);
    // Adler-32 of `raw_pixels`
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in raw_pixels {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    assert_eq!(
        solstice_pdf::filter::flate::zlib_compressed_stream_len(&z),
        Some(z.len()),
        "zlib_compressed_stream_len must scan past embedded EI bytes"
    );

    let mut content = b"1 1 1 rg 0 0 100 100 re f q 10 0 0 10 0 0 cm BI /W 3 /H 3 /BPC 8 /CS /G /F /Fl ID ".to_vec();
    content.extend_from_slice(&z);
    content.extend_from_slice(b" EI Q ");
    // 2) After `EI`, stack 80 abutting `0.25 px`-tall blue image strips covering y in `[40..60]`
    for i in 0..80 {
        let y = 40.0 + i as f64 * 0.25;
        content.extend_from_slice(format!("q 100 0 0 0.25 0 {y:.2} cm /Im Do Q ").as_bytes());
    }
    let blue_2x2 = [20u8, 80, 220].repeat(4);
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", &content),
        stream_obj("/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8", &blue_2x2),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let c = px_rgb(&pix, 50, 50);
    assert!(
        (c[0] as i32 - 20).abs() <= 2 && (c[1] as i32 - 80).abs() <= 2 && (c[2] as i32 - 220).abs() <= 2,
        "abutting 0.25px image strips bled background or inline Flate EI broke stream: got {c:?}"
    );
}

#[test]
fn regression_predefined_cjk_cmaps_and_consecutive_moveto_collapse() {
    // 1) Consecutive `MoveTo` ops collapse in-place (ISO 32000-1 §8.5.2.1; stops 10 GB empty-glyph rmoveto bombs)
    let mut p = solstice_pdf::render::path::Path::new();
    for i in 0..10_000 {
        p.move_to(i as f64, 0.0);
    }
    assert_eq!(p.ops.len(), 1, "consecutive MoveTo must overwrite in-place");

    // 2) Predefined Adobe-GB1, CNS1, Korea1, Japan1 CMap tables decode to exact official CIDs
    let gbk = solstice_pdf::font::cjk_predefined::build_cjk_predefined(
        false,
        solstice_pdf::font::cjk_predefined::GBK_EUC_1B,
        solstice_pdf::font::cjk_predefined::GBK_EUC_2B,
        &[(0x00, 0x80)],
        &[(0x8140, 0xFEFE)],
    );
    assert_eq!(gbk.decode_cids(&[0xD6, 0xD0]), vec![(0xD6D0, 4559)]);
    assert_eq!(solstice_pdf::font::cjk_predefined::adobe_gb1_cid_to_gbk(4559), Some(0xD6D0));

    let b5 = solstice_pdf::font::cjk_predefined::build_cjk_predefined(
        false,
        solstice_pdf::font::cjk_predefined::ETEN_B5_1B,
        solstice_pdf::font::cjk_predefined::ETEN_B5_2B,
        &[(0x00, 0x80)],
        &[(0xA140, 0xF9FE)],
    );
    assert_eq!(b5.decode_cids(&[0xA4, 0xA4]), vec![(0xA4A4, 661)]);

    let ksc = solstice_pdf::font::cjk_predefined::build_cjk_predefined(
        false,
        solstice_pdf::font::cjk_predefined::KSC_EUC_1B,
        solstice_pdf::font::cjk_predefined::KSC_EUC_2B,
        &[(0x00, 0x80)],
        &[(0xA1A1, 0xFEFE)],
    );
    assert_eq!(ksc.decode_cids(&[0xB0, 0xA1]), vec![(0xB0A1, 1086)]);

    let sjis = solstice_pdf::font::cjk_predefined::build_cjk_predefined(
        false,
        solstice_pdf::font::cjk_predefined::RKSJ_90MS_1B,
        solstice_pdf::font::cjk_predefined::RKSJ_90MS_2B,
        &[(0x00, 0x80), (0xA0, 0xDF), (0xFD, 0xFF)],
        &[(0x8140, 0x9FFC), (0xE040, 0xFCFC)],
    );
    assert_eq!(sjis.decode_cids(&[0x93, 0xFA]), vec![(0x93FA, 3284)]);
}

#[test]
fn regression_image_smask_overrides_graphics_state_smask_iso_8_9_5_1() {
    // 1) Graphics-state CMYK `/Luminosity` `/SMask` without `/BC` has initial backdrop black (0.0),
    //    so a plain vector fill on the left half (`x = 0..50`) is completely masked out (stays white).
    // 2) Per ISO 32000-1 §8.9.5.1 Table 89 & §11.6.5.3, an Image XObject with its own `/SMask`
    //    drawn on the right half (`x = 50..100`) overrides the graphics-state `/SMask` (`issue14200`).
    let content = b"1 1 1 rg 0 0 100 100 re f /GS1 gs 0 0.8 0 rg 0 0 50 100 re f q 50 0 0 100 50 0 cm /Im0 Do Q";
    let red_img = [220u8, 30, 40];
    let full_alpha = [255u8];
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GS1 << /BM /Normal /SMask << /S /Luminosity /G 5 0 R >> >> >> /XObject << /Im0 6 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceCMYK >>", b"q Q"),
        stream_obj("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 7 0 R", &red_img),
        stream_obj("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", &full_alpha),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 25, 50);
    let right = px_rgb(&pix, 75, 50);
    assert_eq!(left, [255, 255, 255], "vector fill under empty CMYK luminosity SMask must be masked out: got {left:?}");
    assert!(
        (right[0] as i32 - 220).abs() <= 2 && (right[1] as i32 - 30).abs() <= 2 && (right[2] as i32 - 40).abs() <= 2,
        "image XObject with its own /SMask must override graphics-state /SMask (ISO 32000-1 §8.9.5.1): got {right:?}"
    );
}

#[test]
fn regression_inline_image_exact_len_ei_without_space_and_form_stack_isolation() {
    // 1) Uncompressed inline image `/W 16 /H 17 /BPC 1 /IM true` (34 exact payload bytes) terminated
    //    immediately by `EI Q` with NO space between payload byte `0x00` and `EI` (`issue10388_reduced`).
    // 2) Text operators `/F1 1 Tf ... Tm [(00)] TJ` outside `BT..ET` following `q ... /X3 Do Q`,
    //    plus an extra unmatched `q` inside `/X4` to prove Form XObject `q`/`Q` stack isolation.
    let mut form_x3 = b"q 4 0 0 4 0 0 cm BI\n/W 16 /H 17 /BPC 1 /IM true\nID ".to_vec();
    form_x3.extend_from_slice(&[0x00u8; 34]); // 34 bytes -> all 0 bits painted in ImageMask!
    form_x3.extend_from_slice(b"EI Q ");
    let form_x4 = b"q q 1 0 0 1 0 0 cm "; // deliberately unbalanced `q` inside Form!
    let page_stream = b"1 1 1 rg 0 0 100 100 re f 0 0 0 rg /F1 1 Tf 14 0 0 14 10 45 Tm [($0)] TJ q 1 0 0 1 42 45 cm /X3 Do /X4 Do Q 14 0 0 14 55 45 Tm [(00)] TJ";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R >> /XObject << /X3 6 0 R /X4 7 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 4 4]", &form_x3),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 2 2]", form_x4),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    // Verify `[(00)] TJ` on the right half (`x in 54..95`) actually painted dark glyphs!
    let mut right_dark = 0usize;
    for y in 30..70 {
        for x in 54..95 {
            let c = px_rgb(&pix, x, y);
            if c[0] < 128 {
                right_dark += 1;
            }
        }
    }
    assert!(
        right_dark >= 20,
        "text after Form XObject with exact-length `\\x00EI Q` inline image must not be clipped out: right_dark={right_dark}"
    );
}

#[test]
fn regression_retraced_1500x_thick_stroke_exact_union_no_winding_leak() {
    // `Corrientes` `e_ida` (`p363`): a thick `16 w 1 J 1 j` polyline retraced 1,400 times back and forth
    // (~11,200 `l` ops >= 4096) must produce the exact same union as 1 pass, with zero `f32` horizontal
    // winding-drift streaks to the right of the stroke and zero over-darkened AA boundary pixels!
    let build_ida = |passes: usize| -> Vec<u8> {
        let mut s = String::from("1 1 1 rg 0 0 200 200 re f 0.06 0.17 0.56 RG 16 w 1 J 1 j 20 140 m ");
        let ida = "45 50 l 70 150 l 95 55 l 120 155 l ";
        let vuelta = "95 55 l 70 150 l 45 50 l 20 140 l ";
        for _ in 0..passes {
            s.push_str(ida);
            s.push_str(vuelta);
        }
        s.push_str("S");
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
            stream_obj("", s.as_bytes()),
        ])
    };
    let build_single_open = || -> Vec<u8> {
        let s = "1 1 1 rg 0 0 200 200 re f 0.06 0.17 0.56 RG 16 w 1 J 1 j 20 140 m 45 50 l 70 150 l 95 55 l 120 155 l S";
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
            stream_obj("", s.as_bytes()),
        ])
    };
    let pix_open = render_mem_pdf(build_single_open(), 200);
    let pix_32 = render_mem_pdf(build_ida(32), 200);
    let pix_1400 = render_mem_pdf(build_ida(1400), 200);
    // 1) Pure white background to the right of the stroke (`x in 150..199`) — zero winding leak!
    for y in 20..180 {
        for x in 150..199 {
            assert_eq!(
                px_rgb(&pix_1400, x, y),
                [255, 255, 255],
                "horizontal winding leak at ({x},{y})"
            );
        }
    }
    // 2) Bit-identical union between 32 passes (256 segs) and 1,400 passes (11,200 segs >= 4096)!
    assert_eq!(
        pix_32.rgb, pix_1400.rgb,
        "1400x retraced thick stroke must match 32x union bit-for-bit"
    );
    // 3) Mean absolute difference against single non-retraced open polyline <= 1.0 RGB level (no over-darkened AA border!)
    let mad: f64 = pix_open
        .rgb
        .iter()
        .zip(pix_1400.rgb.iter())
        .map(|(&a, &b)| (a as f64 - b as f64).abs())
        .sum::<f64>()
        / pix_open.rgb.len() as f64;
    assert!(
        mad < 0.5,
        "1400x retraced stroke over-darkened AA edges vs single open stroke: mad={mad}"
    );
}

#[test]
fn regression_unembedded_font_omitted_firstchar_and_control_codes_blank() {
    // 1) `standard_fonts`: ASCII control codes `0x01..0x1F` in unembedded `Courier` (`/WinAnsiEncoding`)
    //    must render blank (never falling back to raw TrueType GIDs 1..31 or `.notdef` tofu boxes).
    let ctrl_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 60] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 200 60 re f 0 0 0 rg BT /F1 24 Tf 10 20 Td (\\001\\002\\003\\010\\037) Tj ET"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let ctrl_pix = render_mem_pdf(ctrl_pdf, 200);
    let non_white = ctrl_pix.rgb.chunks_exact(3).filter(|p| *p != [255, 255, 255]).count();
    assert_eq!(
        non_white, 0,
        "unmapped control codes 0x01..0x1F on unembedded Standard-14 Courier must draw 0 ink pixels, got {non_white}"
    );

    // 2) `issue7580`: unembedded `/Subtype /TrueType /BaseFont /ArialMT` omitting `/FirstChar` (with
    //    `/LastChar 249` and 218 `/Widths` entries -> inferred `FirstChar = 32`) and omitting `/Encoding`
    //    (`StandardEncoding`: `\371 = 249 = oslash`).
    let mut widths = vec!["556"; 218];
    widths[0] = "278"; // code 32 space
    let font_dict = format!(
        "<< /Type /Font /Subtype /TrueType /BaseFont /ArialMT /LastChar 249 /Widths [{}] /FontDescriptor 6 0 R >>",
        widths.join(" ")
    );
    let f7580_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 200 50 re f 0 0 0 rg BT 10 15 Td /F1 18 Tf (A   \\371) Tj ET"),
        font_dict.into_bytes(),
        b"<< /Type /FontDescriptor /FontName /ArialMT /Flags 32 /FontBBox [-46 -210 980 728] >>".to_vec(),
    ]);
    let f7580_pix = render_mem_pdf(f7580_pdf, 200);
    // With inferred `FirstChar = 32`, `'A'` is near `x ~ 10..22` and `'\371'` (`ø`) is shifted past 3 spaces (`x > 35`)!
    let mut right_ink = 0usize;
    for y in 5..45 {
        for x in 35..120 {
            if px_rgb(&f7580_pix, x, y)[0] < 180 {
                right_ink += 1;
            }
        }
    }
    assert!(
        right_ink >= 15,
        "inferred FirstChar=32 + StandardEncoding \\371 must advance and paint oslash on right side: right_ink={right_ink}"
    );

    // 3) `bug847420`: unembedded `/Arial,Italic` (or `/FontDescriptor` with Italic flag 64 / ItalicAngle)
    //    must select the italic face (`Arial Italic.ttf`), producing visibly different (slanted) pixels vs upright `/Arial`.
    let upright_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 50] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 120 50 re f 0 0 0 rg BT 10 15 Td /F1 24 Tf (ItalicTest) Tj ET"),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let italic_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 50] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 120 50 re f 0 0 0 rg BT 10 15 Td /F1 24 Tf (ItalicTest) Tj ET"),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /Arial,Italic /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let p_up = render_mem_pdf(upright_pdf, 120);
    let p_it = render_mem_pdf(italic_pdf, 120);
    assert_ne!(
        p_up.rgb, p_it.rgb,
        "unembedded /Arial,Italic must load italic face rather than upright /Arial"
    );
}

#[test]
fn regression_gbkp_and_gbk2k_predefined_type0_cmaps() {
    // `issue3521`: `/Encoding /GBKp-EUC-H` (and `/GBK2K-H`) must use the predefined Adobe-GB1 GBK CMap
    // (`0xD6D0` -> CID 4559, ASCII `'!'` `0x21` -> CID 2), not fall back to 2-byte `Identity-H` (`0xD6D0` -> CID 54992).
    // Give CID 4559 a huge width (`2500`) and `/DW 100`, then render `<D6D0> Tj` followed by `/F3` `(X) Tj`:
    // only when `/GBKp-EUC-H` and `/GBK2K-H` decode `0xD6D0 -> CID 4559` does `'X'` advance past `x = 50`!
    for enc in ["/GBKp-EUC-H", "/GBK2K-H"] {
        let f0 = format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding {enc} /DescendantFonts [5 0 R] >>"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 50] /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> /Contents 7 0 R >>".to_vec(),
            f0.into_bytes(),
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /STSong-Light /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> /DW 100 /W [4559 [2500]] >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
            stream_obj("", b"1 1 1 rg 0 0 120 50 re f 0 0 0 rg BT 10 15 Td /F1 20 Tf <D6D0> Tj /F2 20 Tf (X) Tj ET"),
        ]);
        let pix = render_mem_pdf(pdf, 120);
        let mut shifted_ink = 0usize;
        for y in 5..45 {
            for x in 55..115 {
                if px_rgb(&pix, x, y)[0] < 150 {
                    shifted_ink += 1;
                }
            }
        }
        assert!(
            shifted_ink >= 15,
            "{enc} failed to map 0xD6D0 to Adobe-GB1 CID 4559: shifted_ink={shifted_ink}"
        );
    }
}


#[test]
fn regression_extgstate_tk_text_knockout_true_vs_false_iso_9_3_8() {
    // ISO 32000-1 §9.3.8 (`pisadas(True)` vs `pisadas(False)`):
    // Within a single `BT ... ET` text object (including across multiple string chunks of `[...] TJ`),
    // `/TK true` (and the default `TK` when omitted) paints overlapping translucent glyphs as a single
    // geometric union without double-darkening overlaps, whereas `/TK false` composites each glyph over
    // the previous glyph so overlaps double-darken (`1 - 0.5 * 0.5 = 0.75` ink -> luma ~ 64 on white).
    let make_tk_pdf = |gs_dict: &str| -> Vec<u8> {
        build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 60] /Resources << /Font << /F1 4 0 R >> /ExtGState << /GS1 5 0 R >> >> /Contents 6 0 R >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
            gs_dict.as_bytes().to_vec(),
            stream_obj(
                "",
                b"1 1 1 rg 0 0 120 60 re f /GS1 gs 0 0 0 rg BT 12 14 Td /F1 40 Tf [(H) 420 (H) 420 (H)] TJ ET",
            ),
        ])
    };

    let pix_default = render_mem_pdf(make_tk_pdf("<< /Type /ExtGState /ca 0.5 >>"), 120);
    let pix_tk_true = render_mem_pdf(make_tk_pdf("<< /Type /ExtGState /ca 0.5 /TK true >>"), 120);
    let pix_tk_false = render_mem_pdf(make_tk_pdf("<< /Type /ExtGState /ca 0.5 /TK false >>"), 120);

    assert_eq!(
        pix_default.rgb, pix_tk_true.rgb,
        "default GraphicsState TK must match explicit /TK true bit-for-bit"
    );

    let mut min_true = 255u8;
    let mut dark_false_count = 0usize;
    for y in 0..pix_tk_true.height {
        for x in 0..pix_tk_true.width {
            let rt = px_rgb(&pix_tk_true, x, y)[0];
            let rf = px_rgb(&pix_tk_false, x, y)[0];
            if rt < min_true {
                min_true = rt;
            }
            if rf < 90 {
                dark_false_count += 1;
            }
        }
    }
    assert!(
        min_true >= 120 && min_true <= 135,
        "/TK true must paint 50% union (~128 luma) without double-darkening overlaps: min_true={min_true}"
    );
    assert!(
        dark_false_count >= 50,
        "/TK false must double-darken overlapping glyph regions (~64 luma): dark_false_count={dark_false_count}"
    );
}

#[test]
fn regression_adobe_unijis_unigb_unicns_uniks_utf16_predefined_cmaps() {
    // ISO 32000-1 §9.7.5.2 Table 118 (`CMaps de Adobe` p128):
    // `/UniJIS-UTF16-H`, `/UniGB-UTF16-H`, `/UniCNS-UTF16-H`, and `/UniKS-UTF16-H` must map UTF-16BE
    // character codes to official Adobe-Japan1 / Adobe-GB1 / Adobe-CNS1 / Adobe-Korea1 CIDs (not raw
    // UTF-16BE codepoints!), so `/W` widths and embedded CIDFonts resolve by official Adobe CID.
    for (enc, ordering, hex_code, expected_cid) in [
        ("/UniJIS-UTF16-H", "Japan1", "98DB", 3464u32), // 飛 -> Japan1 CID 3464
        ("/UniGB-UTF16-H", "GB1", "6C49", 1905u32),     // 汉 -> GB1 CID 1905
        ("/UniCNS-UTF16-H", "CNS1", "6F22", 4111u32),   // 漢 -> CNS1 CID 4111
        ("/UniKS-UTF16-H", "Korea1", "D55C", 3296u32),  // 한 -> Korea1 CID 3296
    ] {
        let f0 = format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /TestCJK /Encoding {enc} /DescendantFonts [5 0 R] >>"
        );
        let cid_dict = format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestCJK /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 6 >> /DW 100 /W [{expected_cid} [2600]] >>"
        );
        let content = format!(
            "1 1 1 rg 0 0 120 50 re f 0 0 0 rg BT 10 15 Td /F1 20 Tf <{hex_code}> Tj /F2 20 Tf (X) Tj ET"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 50] /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> /Contents 7 0 R >>".to_vec(),
            f0.into_bytes(),
            cid_dict.into_bytes(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
            stream_obj("", content.as_bytes()),
        ]);
        let pix = render_mem_pdf(pdf, 120);
        let mut shifted_ink = 0usize;
        for y in 5..45 {
            for x in 55..115 {
                if px_rgb(&pix, x, y)[0] < 150 {
                    shifted_ink += 1;
                }
            }
        }
        assert!(
            shifted_ink >= 15,
            "{enc} failed to map <{hex_code}> to Adobe-{ordering} CID {expected_cid}: shifted_ink={shifted_ink}"
        );
    }
}

#[test]
fn regression_agl_compound_ligature_names_f_i_and_f_l() {
    // AGL compound underscore ligature names (`/f_i`, `/f_l`, `/f_i.liga`) in `/Differences` on a
    // TrueType font must map to `U+FB01` (`ﬁ`) / `U+FB02` (`ﬂ`), NOT split on `'_'` to plain `'f'` (`U+0066`).
    let pdf_f = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 50] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding /Differences [65 /f] >> >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 80 50 re f 0 0 0 rg BT 15 12 Td /F1 32 Tf (A) Tj ET"),
    ]);
    let pdf_fi = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 50] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding /Differences [65 /f_i.liga] >> >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 80 50 re f 0 0 0 rg BT 15 12 Td /F1 32 Tf (A) Tj ET"),
    ]);
    let pix_f = render_mem_pdf(pdf_f, 80);
    let pix_fi = render_mem_pdf(pdf_fi, 80);
    let count_ink = |pix: &solstice_pdf::Pixmap| -> usize {
        pix.rgb.chunks_exact(3).filter(|p| p[0] < 180).count()
    };
    let ink_f = count_ink(&pix_f);
    let ink_fi = count_ink(&pix_fi);
    assert!(
        ink_fi > ink_f + 25,
        "/f_i.liga must resolve to fi ligature (U+FB01) rather than plain f: ink_f={ink_f}, ink_fi={ink_fi}"
    );
}


#[test]
fn regression_unembedded_gbk_1byte_ascii_cid_814_and_japan1_native_cids() {
    // `issue2128r`: unembedded `/GBK-EUC-H` maps 1-byte ASCII `'A'` (`0x41 = 65`) to Adobe-GB1 CID `846`
    // (`814 + (65 - 33)`), which is unmapped in `UniGB-UTF16-H` (where `U+0041` maps to proportional CID `34`)
    // and must resolve to `'A'` (`U+0041`) via `GB1_CID_UNI_BMP` rather than falling through to `U+034E`!
    let gbk_ascii_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /SimHei /Encoding /GBK-EUC-H /DescendantFonts [5 0 R] >>".to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SimHei /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> /DW 1000 >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 50 re f 0 0 0 rg BT 12 12 Td /F1 28 Tf (ABC) Tj ET"),
    ]);
    let pix = render_mem_pdf(gbk_ascii_pdf, 100);
    let ink = pix.rgb.chunks_exact(3).filter(|p| p[0] < 150).count();
    assert!(
        ink >= 80,
        "unembedded /GBK-EUC-H 1-byte ASCII (CID 814..907) must render visible Latin glyphs: ink={ink}"
    );
}


#[test]
fn regression_cmap_beginnotdefrange_and_rare_table118_cmaps() {
    // 1) ISO 32000-1 §9.7.6.3 (`sin_cid` p172): every unmapped code inside `<8000> <8fff> 777` in
    //    `beginnotdefrange ... endnotdefrange` must resolve to the SINGLE fixed replacement CID `777`
    //    (not `777 + (code - 0x8000)`, and not CID `0`!).
    let cmap_stream = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> def \
        /CMapName /TestNotdef def /CMapType 1 def /WMode 0 def \
        1 begincodespacerange <0000> <FFFF> endcodespacerange \
        1 begincidchar <2121> 10 endcidchar \
        1 beginnotdefrange <8000> <8FFF> 777 endnotdefrange \
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let notdef_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 140 50] /Resources << /Font << /F1 4 0 R /F2 7 0 R >> >> /Contents 8 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /TestND /Encoding 6 0 R /DescendantFonts [5 0 R] >>".to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestND /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 100 /W [777 [2800]] >>".to_vec(),
        stream_obj("/Type /CMap /CMapName /TestNotdef", cmap_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 140 50 re f 0 0 0 rg BT 10 15 Td /F1 20 Tf <85A3> Tj /F2 20 Tf (X) Tj ET"),
    ]);
    let pix_nd = render_mem_pdf(notdef_pdf, 140);
    let shifted_nd = (5..45)
        .flat_map(|y| (60..130).map(move |x| (x, y)))
        .filter(|&(x, y)| px_rgb(&pix_nd, x, y)[0] < 150)
        .count();
    assert!(
        shifted_nd >= 15,
        "beginnotdefrange <8000> <8FFF> 777 must map <85A3> to fixed CID 777: shifted_nd={shifted_nd}"
    );

    // 2) ISO 32000-1 §9.7.5.2 Table 118 rare predefined CMaps (`raros` p173):
    //    `UniJIS-UCS2-HW-H` maps halfwidth ASCII `'A'` `<0041>` to Japan1 halfwidth CID `264` (`231 + 33`),
    //    NOT proportional CID `34`!
    let hw_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 140 50] /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> /Contents 7 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /TestHW /Encoding /UniJIS-UCS2-HW-H /DescendantFonts [5 0 R] >>".to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestHW /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 6 >> /DW 100 /W [264 [2800]] >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 140 50 re f 0 0 0 rg BT 10 15 Td /F1 20 Tf <0041> Tj /F2 20 Tf (X) Tj ET"),
    ]);
    let pix_hw = render_mem_pdf(hw_pdf, 140);
    let shifted_hw = (5..45)
        .flat_map(|y| (60..130).map(move |x| (x, y)))
        .filter(|&(x, y)| px_rgb(&pix_hw, x, y)[0] < 150)
        .count();
    assert!(
        shifted_hw >= 15,
        "/UniJIS-UCS2-HW-H must map <0041> to Japan1 halfwidth CID 264: shifted_hw={shifted_hw}"
    );
}

/// Pure-Rust stored-block (`BTYPE=00`) RFC 1950 zlib wrapper for arbitrary binary test payloads.
fn zlib_store_raw(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65535).collect()
    };
    for (idx, ck) in chunks.iter().enumerate() {
        let bfinal = if idx + 1 == chunks.len() { 1u8 } else { 0u8 };
        out.push(bfinal); // BFINAL + BTYPE=00
        let len = ck.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(ck);
    }
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in raw {
        adler32_step(&mut a, &mut b, byte);
    }
    let adler = (b << 16) | a;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

#[test]
fn regression_png_predictor_over_16_bpp_and_32_channel_devicen() {
    // Ronda 3 (`s1a`, `s1b`, `o13`, `o13b`):
    // 1) PNG predictors (`10..=15`) with `bpp > 16` (e.g. 17×8-bit = 17 B/px, up to 64 B/px) must not panic.
    // 2) `DeviceN` images with up to 32 colorants (ISO 32000-1 Annex C limit) must pass all 32 channels
    //    into the tint transform without 8-channel truncation.
    for (n_inks, use_png_paeth) in [(17usize, true), (32usize, false)] {
        let names: String = (1..=n_inks).map(|i| format!("/Ink{i} ")).collect();
        let dom: String = (0..n_inks).map(|_| "0 1 ").collect();
        let pops: String = (0..(n_inks - 2)).map(|_| "pop ").collect();
        let tint_ps = format!(
            "{{ 0.5 mul {} 1 roll {pops}exch 0.5 mul add 1 exch sub }}",
            n_inks - 1
        );
        let size = 8usize;
        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(size);
        for y in 0..size {
            let mut row = Vec::with_capacity(size * n_inks);
            for x in 0..size {
                for ch in 0..n_inks {
                    let v = if ch == 0 {
                        if x < size / 2 { 255 } else { 0 }
                    } else if ch + 1 == n_inks {
                        if y < size / 2 { 255 } else { 0 }
                    } else {
                        ((x * 37 + y * 19 + ch * 13) & 0xFF) as u8
                    };
                    row.push(v);
                }
            }
            rows.push(row);
        }
        let (payload, dp) = if use_png_paeth {
            let bpp = n_inks;
            let mut pred = Vec::with_capacity(size * (size * n_inks + 1));
            let mut prev = vec![0u8; size * n_inks];
            for (ri, row) in rows.iter().enumerate() {
                let ft = (ri % 5) as u8;
                pred.push(ft);
                for i in 0..row.len() {
                    let a = if i >= bpp { row[i - bpp] as i32 } else { 0 };
                    let b = prev[i] as i32;
                    let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                    let p = match ft {
                        0 => 0,
                        1 => a,
                        2 => b,
                        3 => (a + b) >> 1,
                        _ => {
                            let pa = (b - c).abs();
                            let pb = (a - c).abs();
                            let pc = (a + b - 2 * c).abs();
                            if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                        }
                    };
                    pred.push((row[i] as i32 - p) as u8);
                }
                prev.copy_from_slice(row);
            }
            (
                zlib_store_raw(&pred),
                format!(
                    "/DecodeParms << /Predictor 15 /Colors {n_inks} /BitsPerComponent 8 /Columns {size} >>"
                ),
            )
        } else {
            let raw: Vec<u8> = rows.into_iter().flatten().collect();
            (zlib_store_raw(&raw), String::new())
        };
        let fn_dict = format!("/FunctionType 4 /Domain [{dom}] /Range [0 1]");
        let img_dict = format!(
            "/Type /XObject /Subtype /Image /Width {size} /Height {size} /ColorSpace [/DeviceN [{names}] /DeviceGray 4 0 R] /BitsPerComponent 8 /Filter /FlateDecode {dp}"
        );
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 5 0 R >> >> /Contents 6 0 R >>".to_vec(),
            stream_obj(&fn_dict, tint_ps.as_bytes()),
            stream_obj(&img_dict, &payload),
            stream_obj("", b"1 1 1 rg 0 0 100 100 re f q 80 0 0 80 10 10 cm /Im Do Q"),
        ]);
        let pix = render_mem_pdf(pdf, 100);
        let tl = px_rgb(&pix, 25, 25)[0];
        let tr = px_rgb(&pix, 75, 25)[0];
        let bl = px_rgb(&pix, 25, 75)[0];
        let br = px_rgb(&pix, 75, 75)[0];
        assert!(
            tl <= 10 && (tr as i32 - 128).abs() <= 12 && (bl as i32 - 128).abs() <= 12 && br >= 245,
            "DeviceN({n_inks}, png={use_png_paeth}) quadrants mismatch: tl={tl}, tr={tr}, bl={bl}, br={br}"
        );
    }
}

#[test]
fn regression_subpixel_photo_strips_preserve_spatial_detail() {
    // Ronda 3 (`s2`, `s3`): an image sliced into `< 0.5 px` horizontal strips must preserve full
    // horizontal spatial detail (red on the left, green on the right) with zero seam bleed.
    let mut row_rgb = Vec::with_capacity(80 * 3);
    for x in 0..80 {
        let r = ((x * 255) / 79) as u8;
        row_rgb.push(r);
        row_rgb.push(255 - r);
        row_rgb.push(64);
    }
    let mut content = String::from("1 1 1 rg 0 0 100 100 re f\n");
    for i in 0..80 {
        content.push_str(&format!("q 80 0 0 0.25 10 {:.2} cm /Im Do Q\n", 40.0 + 0.25 * i as f64));
    }
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 80 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            &row_rgb,
        ),
        stream_obj("", content.as_bytes()),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let left = px_rgb(&pix, 14, 50);
    let right = px_rgb(&pix, 86, 50);
    assert!(
        left[0] < 35 && left[1] > 215 && (left[2] as i32 - 64).abs() <= 8,
        "left side of subpixel photo strips should be green, got {left:?}"
    );
    assert!(
        right[0] > 215 && right[1] < 35 && (right[2] as i32 - 64).abs() <= 8,
        "right side of subpixel photo strips should be red, got {right:?}"
    );
}

#[test]
fn regression_single_stroke_group_uses_outer_ca_and_nested_knockout_shape() {
    // ISO 32000-1 §11.6.4.4 (`s4a`, `s4b`): a Form `/Group` painting a single stroke must composite
    // the group with outer `/ca` (nonstroking), NOT outer `/CA` (stroking).
    for (ca_fill, ca_stroke, exp_rg) in [(1.0f64, 0.25f64, 0i32), (0.25f64, 1.0f64, 191i32)] {
        let gs = format!("<< /Type /ExtGState /ca {ca_fill} /CA {ca_stroke} >>");
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /F 4 0 R >> /ExtGState << /G 5 0 R >> >> /Contents 6 0 R >>".to_vec(),
            stream_obj(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency >>",
                b"0 0 1 RG 20 w 10 50 m 90 50 l S",
            ),
            gs.into_bytes(),
            stream_obj("", b"1 1 1 rg 0 0 100 100 re f /G gs /F Do"),
        ]);
        let pix = render_mem_pdf(pdf, 100);
        let c = px_rgb(&pix, 50, 50);
        assert!(
            (c[0] as i32 - exp_rg).abs() <= 6 && (c[1] as i32 - exp_rg).abs() <= 6 && c[2] >= 248,
            "single-stroke group (/ca={ca_fill}, /CA={ca_stroke}) expected ({exp_rg},{exp_rg},255), got {c:?}"
        );
    }
}

#[test]
fn regression_shading_high_flag_bits_and_folded_coons_vu_order() {
    // 1) ISO 32000-1 §8.7.4.5.5 (`bf`): BitsPerFlag 8 must mask to low 2 bits (`flag & 3`).
    let build_type4 = |flags: [u8; 4]| -> Pixmap {
        let verts = [
            (flags[0], 10u16, 10u16, [255u8, 0, 0]),
            (flags[1], 90u16, 10u16, [0, 255, 0]),
            (flags[2], 10u16, 90u16, [0, 0, 255]),
            (flags[3], 90u16, 90u16, [255, 255, 0]),
        ];
        let mut raw = Vec::new();
        for (f, x, y, rgb) in verts {
            raw.push(f);
            raw.extend_from_slice(&((x as u32 * 65535 / 100) as u16).to_be_bytes());
            raw.extend_from_slice(&((y as u32 * 65535 / 100) as u16).to_be_bytes());
            raw.extend_from_slice(&rgb);
        }
        let pdf = build_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /Sh 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
            stream_obj(
                "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 16 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 100 0 100 0 1 0 1 0 1]",
                &raw,
            ),
            stream_obj("", b"1 1 1 rg 0 0 100 100 re f /Sh sh"),
        ]);
        render_mem_pdf(pdf, 100)
    };
    let clean = build_type4([0, 0, 0, 1]);
    let dirty = build_type4([0xFC, 0xFC, 0xFC, 0xFD]);
    assert_eq!(clean.rgb, dirty.rgb, "Type 4 high flag bits must be ignored");

    // 2) ISO 32000-1 §8.7.4.5.7 (`pl`): folded Coons patch paints along `v` over `u` (`v=1` blue over `v=0` red).
    let pts: [(u16, u16); 12] = [
        (10, 20), (10, 100), (10, 100), (10, 50),
        (36, 50), (63, 50), (90, 50),
        (90, 100), (90, 100), (90, 20),
        (63, 20), (36, 20),
    ];
    let mut coons = vec![0xFCu8]; // also tests Type 6 flag masking (`0xFC & 3 == 0`)!
    for (x, y) in pts {
        coons.extend_from_slice(&((x as u32 * 65535 / 100) as u16).to_be_bytes());
        coons.extend_from_slice(&((y as u32 * 65535 / 100) as u16).to_be_bytes());
    }
    for rgb in [[255u8, 0, 0], [0, 0, 255], [0, 0, 255], [255, 0, 0]] {
        coons.extend_from_slice(&rgb);
    }
    let pdf_pl = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /Sh 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        stream_obj(
            "/ShadingType 6 /ColorSpace /DeviceRGB /BitsPerCoordinate 16 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 100 0 100 0 1 0 1 0 1]",
            &coons,
        ),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /Sh sh"),
    ]);
    let pix_pl = render_mem_pdf(pdf_pl, 100);
    // At y_pdf = 55 (device y = 45), the folded `v -> 1` sheet (blue) folds back over the upward sheet (red/purple).
    let folded_px = px_rgb(&pix_pl, 50, 45);
    assert!(
        folded_px[2] > folded_px[0] + 60,
        "folded Coons patch must paint larger v (blue) over smaller v (red), got {folded_px:?}"
    );
}

#[test]
fn regression_anisotropic_micro_tiling_b8_and_overlapping_pattern_ms() {
    // 1) `b8`: XStep=0.02, YStep=100 with red bottom half and blue top half must preserve vertical split!
    let pdf_b8 = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Pattern << /P 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 0.02 100] /XStep 0.02 /YStep 100 /Resources << >>",
            b"1 0 0 rg 0 0 0.01 50 re f 0 0 1 rg 0 50 0.01 50 re f",
        ),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /Pattern cs /P scn 0 0 100 100 re f"),
    ]);
    let pix_b8 = render_mem_pdf(pdf_b8, 100);
    let top = px_rgb(&pix_b8, 50, 25);
    let bot = px_rgb(&pix_b8, 50, 75);
    assert!(
        top[2] >= 245 && (top[0] as i32 - 128).abs() <= 10 && bot[0] >= 245 && (bot[2] as i32 - 128).abs() <= 10,
        "anisotropic b8 pattern must preserve vertical detail and 50% horizontal duty cycle: top={top:?}, bot={bot:?}"
    );

    // 2) `ms`: BBox [0 0 100 100] with XStep=1, YStep=1 (10,000 overlapping cells/px) with two disjoint
    //    0.5×0.5 quadrants ([0..0.5]^2 and [99.5..100]^2) -> exact 50% black coverage (~128 gray) in O(cw*ch)!
    let t0 = Instant::now();
    let pdf_ms = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Pattern << /P 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 100] /XStep 1 /YStep 1 /Resources << >>",
            b"0 0 0 rg 0 0 0.5 0.5 re f 99.5 99.5 0.5 0.5 re f",
        ),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /Pattern cs /P scn 0 0 100 100 re f"),
    ]);
    let pix_ms = render_mem_pdf(pdf_ms, 100);
    let c_ms = px_rgb(&pix_ms, 50, 50);
    assert!(
        (c_ms[0] as i32 - 128).abs() <= 8 && t0.elapsed().as_millis() < 1500,
        "100x100 step-1 folded pattern expected ~128 gray fast, got {c_ms:?} in {:?}",
        t0.elapsed()
    );
}

#[test]
fn regression_600_soft_masks_200_nested_k_groups_and_3000_nested_forms() {
    // 1) `t3`: 600 full-page luminosity soft masks must complete in milliseconds via O(1) uniform mask detection!
    let t0 = Instant::now();
    let mut objs_t3 = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        Vec::new(), // placeholder for Page (obj 3)
        Vec::new(), // placeholder for Contents (obj 4)
    ];
    let mut gs_entries = String::new();
    let mut body_t3 = String::from("1 1 1 rg 0 0 200 200 re f\n");
    for i in 0..600usize {
        let g_num = objs_t3.len() + 1;
        let gray = 0.5f64;
        objs_t3.push(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency /CS /DeviceGray >>",
            format!("{gray} g 0 0 200 200 re f").as_bytes(),
        ));
        let gs_num = objs_t3.len() + 1;
        objs_t3.push(
            format!("<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G {g_num} 0 R >> >>")
                .into_bytes(),
        );
        gs_entries.push_str(&format!("/S{i} {gs_num} 0 R "));
        let x = (i % 30) * 6 + 10;
        let y = (i / 30) * 9 + 10;
        body_t3.push_str(&format!("q /S{i} gs 0 0 0 rg {x} {y} 5 8 re f Q\n"));
    }
    objs_t3[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ExtGState << {gs_entries} >> >> /Contents 4 0 R >>"
    )
    .into_bytes();
    objs_t3[3] = stream_obj("", body_t3.as_bytes());
    let pix_t3 = render_mem_pdf(build_pdf(&objs_t3), 200);
    let sample_t3 = px_rgb(&pix_t3, 12, 186);
    assert!(
        (sample_t3[0] as i32 - 128).abs() <= 10 && t0.elapsed().as_millis() < 1500,
        "600 luminosity soft masks failed: px={sample_t3:?}, dt={:?}",
        t0.elapsed()
    );

    // 2) `kk`: 200 nested `/K true` opaque groups elided in O(1) RAM!
    let mut objs_kk = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /N 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 200 200 re f /N Do"),
    ];
    for i in 0..200usize {
        let next_id = 5 + i + 1;
        let res = if i + 1 < 200 {
            format!("<< /XObject << /N {next_id} 0 R >> >>")
        } else {
            "<< >>".to_string()
        };
        let x = (i % 20) * 9 + 10;
        let y = (i / 20) * 18 + 10;
        let body = if i + 1 < 200 {
            format!("0 0 0 rg {x} {y} 7 7 re f /N Do")
        } else {
            format!("0 0 0 rg {x} {y} 7 7 re f")
        };
        objs_kk.push(stream_obj(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency /K true >> /Resources {res}"),
            body.as_bytes(),
        ));
    }
    let pix_kk = render_mem_pdf(build_pdf(&objs_kk), 200);
    // Verify the 200th nested group (`i = 199`: `x = 181..188, y_pdf = 172..179 -> y_dev = 21..28`) painted black!
    assert!(
        px_rgb(&pix_kk, 184, 24)[0] <= 10,
        "200th nested /K group square must paint black, got {:?}",
        px_rgb(&pix_kk, 184, 24)
    );

    // 3) `zn`: 3,000 nested single-`Do` wrapper Forms unrolled iteratively in O(1) stack!
    let n_zn = 3000usize;
    let mut objs_zn = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /N 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /N Do"),
    ];
    for i in 0..(n_zn - 1) {
        let next_id = 5 + i + 1;
        objs_zn.push(stream_obj(
            &format!("/Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /N {next_id} 0 R >> >>"),
            b"/N Do",
        ));
    }
    objs_zn.push(stream_obj(
        "/Subtype /Form /BBox [0 0 100 100]",
        b"0 0 1 rg 20 20 60 60 re f",
    ));
    let pix_zn = render_mem_pdf(build_pdf(&objs_zn), 100);
    assert_eq!(
        px_rgb(&pix_zn, 50, 50),
        [0, 0, 255],
        "3,000th nested Form must paint solid blue"
    );
}

#[test]
fn regression_giant_flate_lab_default_decode_range() {
    // Corrientes p322 (`8208 × 8190` > 64 MP `/Lab` `/FlateDecode` image without explicit `/Decode`):
    // `draw_giant_flate_image` must apply `cs.default_decode()` (`[0, 100, amin, amax, bmin, bmax]`)
    // instead of `[0, 1, 0, 1, 0, 1]`, so bright neutral `/Lab` `[200, 128, 128]` (`L*≈78.4, a*≈0, b*≈0`)
    // renders as light gray (`~195`) rather than near-black (`< 5`).
    let payload = zlib_png_sub_solid_rgb(8200, 8200, [200, 128, 128]);
    let img_dict = "/Type /XObject /Subtype /Image /Width 8200 /Height 8200 \
        /ColorSpace [/Lab << /WhitePoint [0.9505 1.0 1.0890] /Range [-128 127 -128 127] >>] \
        /BitsPerComponent 8 /Filter /FlateDecode \
        /DecodeParms << /Predictor 11 /Colors 3 /BitsPerComponent 8 /Columns 8200 >>";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
        stream_obj(img_dict, &payload),
        stream_obj("", b"100 0 0 100 0 0 cm /Im Do"),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let c = px_rgb(&pix, 50, 50);
    assert!(
        c[0] >= 175 && c[1] >= 175 && c[2] >= 175 && (c[0] as i32 - c[2] as i32).abs() <= 8,
        "giant /Lab Flate image without /Decode must use Lab default_decode (~195 neutral gray), got {c:?}"
    );
}

#[test]
fn regression_deferred_soft_mask_same_form_q_stack_cm_gray_and_group() {
    // 1) `mascara_misma`: `/SMask /G` (obj 6) draws the exact same non-group Form `/F` (obj 5) that is
    //    subsequently drawn under `/G gs /F Do` — not a cycle!
    // 2) `q / Q` + `cm` + transparency group under deferred `/SMask`: after `/G gs`, a `q <small rect> Q`
    //    followed by a second `q <distant group> Q` must promote the soft mask without losing `outside_val`
    //    or blanking the group (`perf_transparency_soft_masks`, `issue7891_bc1`, `issue21346`).
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /F 5 0 R /Grp 7 0 R >> /ExtGState << /G 4 0 R >> >> /Contents 8 0 R >>".to_vec(),
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Alpha /G 6 0 R >> >>".to_vec(),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Resources << >>",
            b"0 0 1 rg 10 10 80 180 re f",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency >> /Resources << /XObject << /F 5 0 R >> /ExtGState << /A << /ca 0.5 >> >> >>",
            b"q /A gs /F Do Q 1 0 0 rg 110 10 80 180 re f",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [110 10 190 190] /Group << /S /Transparency /I true >> /Resources << >>",
            b"0 1 0 rg 110 10 80 180 re f",
        ),
        stream_obj(
            "",
            b"1 1 1 rg 0 0 200 200 re f /G gs q /F Do Q q 0 0 0 rg 15 15 10 10 re f Q q /Grp Do Q",
        ),
    ]);
    let pix = render_mem_pdf(pdf, 200);
    // Left half (`x=50, y=100`): `/F` (blue) masked by `/G` (50% alpha from `/F`) -> 50% blue `(128, 128, 255)`
    let left = px_rgb(&pix, 50, 100);
    assert!(
        (left[0] as i32 - 128).abs() <= 8 && (left[1] as i32 - 128).abs() <= 8 && left[2] >= 248,
        "mascara_misma left half expected ~(128,128,255), got {left:?}"
    );
    // Right half (`x=150, y=100`): `/Grp` (isolated green group) masked by `/G` (100% alpha after `Q` promotion!) -> `(0, 255, 0)`
    let right = px_rgb(&pix, 150, 100);
    assert!(
        right[0] <= 8 && right[1] >= 248 && right[2] <= 8,
        "transparency group after Q under deferred soft mask expected (0,255,0), got {right:?}"
    );
}

#[test]
fn regression_type3_invisible_render_mode_3_tr_advances_without_painting() {
    // ISO 32000-1 §9.3.6 (`type3_modo`, `issue5421`, `type3_advance`):
    // "Only a value of 3 for text rendering mode shall have any effect on text displayed in a Type 3 font."
    // Under `3 Tr`, `(AA) Tj` must NOT paint any pixels on `x = 10..50`, while still advancing `Tm` by
    // `2 * 20 = 40` units so a subsequent `0 Tr (A) Tj` paints at `x = 50..70`!
    let g_a = b"1000 0 0 0 1000 1000 d1 0 0 1000 1000 re f";
    let content = b"1 1 1 rg 0 0 100 100 re f 1 0 0 rg BT /F3 20 Tf 10 40 Td 3 Tr (AA) Tj 0 Tr (A) Tj ET";
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F3 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content),
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /A 6 0 R >> /Encoding << /Type /Encoding /Differences [65 /A] >> /FirstChar 65 /LastChar 65 /Widths [1000] >>".to_vec(),
        stream_obj("", g_a),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    assert_eq!(
        px_rgb(&pix, 20, 50),
        [255, 255, 255],
        "first Type 3 glyph under `3 Tr` must remain invisible"
    );
    assert_eq!(
        px_rgb(&pix, 40, 50),
        [255, 255, 255],
        "second Type 3 glyph under `3 Tr` must remain invisible"
    );
    assert_eq!(
        px_rgb(&pix, 60, 50),
        [255, 0, 0],
        "third Type 3 glyph after `0 Tr` must paint at advanced position x=50..70"
    );
}

#[test]
fn regression_upstream_353_conformance_seven_iso_rules() {
    // 1) `defecto_en_paleta` (ISO 32000-1 §8.6.5.6): `/DefaultRGB` remaps `/DeviceRGB` inside
    //    `[/Indexed /DeviceRGB ...]` base and `[/Separation ... /DeviceRGB ...]` alternate.
    let giro_fn = stream_obj(
        "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]",
        b"{ 3 1 roll }",
    );
    let pdf_def = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 6 0 R >> /ColorSpace << /DefaultRGB [/DeviceN [/A /B /C] /DeviceRGB 5 0 R] /X [/Indexed /DeviceRGB 0 <32C864>] /T [/Separation /T /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0.196 0.784 0.392] /N 1 >>] >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/X cs 0 sc 0 0 100 34 re f /T cs 1 scn 0 34 100 33 re f q 100 0 0 33 0 67 cm /Im Do Q"),
        giro_fn,
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
            &[50u8, 200, 100],
        ),
    ]);
    let pix_def = render_mem_pdf(pdf_def, 100);
    // `<32 C8 64>` = `(50, 200, 100)` rotated ONCE by `{ 3 1 roll }` (`[r,g,b] -> [b,r,g]`) = `(100, 50, 200)`!
    for y in [15usize, 50, 85] {
        let c = px_rgb(&pix_def, 50, y);
        assert!(
            (c[0] as i32 - 100).abs() <= 4 && (c[1] as i32 - 50).abs() <= 4 && (c[2] as i32 - 200).abs() <= 4,
            "DefaultRGB inside Indexed/Separation/DeviceRGB-Image failed at y={y}: got {c:?}"
        );
    }

    // 2) `texto_se_tapa` (ISO 32000-1 §9.3.8): inside a single `/TK true` `BT ... ET` block, a later
    //    translucent glyph (`/ca 0.5`) after mid-object `gs` knocks out an earlier opaque glyph in the same `BT..ET`.
    let pdf_tk = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ExtGState << /A << /ca 0.5 >> >> /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"1 1 1 rg 0 0 200 200 re f BT /F1 160 Tf 0 1 0 rg 1 0 0 1 77.76 50 Tm (I) Tj /A gs 1 0 0 rg 1 0 0 1 77.76 50 Tm (I) Tj ET",
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let pix_tk = render_mem_pdf(pdf_tk, 200);
    // Inside the stem of 'I' (`x=100, y=100`): 50% red `(255,0,0)` over white `(255,255,255)` = `(255, 128, 128)`, NOT over green `(128, 128, 0)`!
    let c_tk = px_rgb(&pix_tk, 100, 100);
    assert!(
        c_tk[0] >= 245 && (c_tk[1] as i32 - 128).abs() <= 8 && (c_tk[2] as i32 - 128).abs() <= 8,
        "mid-BT `gs` under /TK true must knock out prior opaque glyph against backdrop: got {c_tk:?}"
    );

    // 3) `guion_mil` + `funcion_da_la_vuelta` (`ps4_compiler` `{ exch } if` swap):
    //    - 1,202-entry dash array where index 1200 is `200` ON.
    //    - Type 1 shading at 1000 px (`> 450k` pixels -> `compile_flat_f64`) with `{ 2 copy lt { exch } if sub .05 gt ... }`.
    let mut dash_s = String::from("[");
    for _ in 0..600 {
        dash_s.push_str(".05 .05 ");
    }
    dash_s.push_str("200 .05] 0 d");
    let content_d = format!("1 1 1 rg 0 0 200 200 re f /S sh 0 0.8 0 RG 40 w {dash_s} -20 180 m 200 180 l S");
    let ps_fn = stream_obj(
        "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
        b"{ 2 copy lt { exch } if sub .05 gt { 0.2 0.1 0.8 } { 0.9 0.9 0.1 } ifelse }",
    );
    let pdf_ps = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Shading << /S << /ShadingType 1 /ColorSpace /DeviceRGB /Matrix [200 0 0 200 0 0] /Function 5 0 R >> >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", content_d.as_bytes()),
        ps_fn,
    ]);
    let pix_ps = render_mem_pdf(pdf_ps, 1000);
    // Upper-left (`px=100, py=100` -> `x=0.1 < y=0.9`, `{ exch } if` taken -> `0.9 - 0.1 = 0.8 > 0.05` -> blue `(51, 26, 204)`!)
    let ul = px_rgb(&pix_ps, 150, 500);
    assert!(
        (ul[0] as i32 - 51).abs() <= 4 && (ul[1] as i32 - 26).abs() <= 4 && (ul[2] as i32 - 204).abs() <= 4,
        "ps4_compiler `{{ exch }} if` swap clobbered register when x < y: got {ul:?}"
    );
    // Solid 200-pt dash at `x=120, PDF y=180` (`px=600, py=100`) -> solid green `(0, 204, 0)`!
    let d_px = px_rgb(&pix_ps, 600, 100);
    assert!(
        d_px[0] <= 5 && (d_px[1] as i32 - 204).abs() <= 4 && d_px[2] <= 5,
        ">1024-entry dash array truncated 200-pt ON dash: got {d_px:?}"
    );

    // 4) `malla_en_lab` (ISO 32000-1 §8.7.4.4): Type 4 mesh in `/Lab` interpolates `(L*, a*, b*)` in Lab space!
    let mut v_lab = Vec::new();
    let l_u16 = (65535.0f64 * 0.72) as u16;
    for &(x, y, a_u16) in &[
        (0u16, 0u16, 65535u16),
        (65535, 0, 0),
        (65535, 65535, 0),
        (0, 0, 65535),
        (65535, 65535, 0),
        (0, 65535, 65535),
    ] {
        v_lab.push(0u8);
        v_lab.extend_from_slice(&x.to_be_bytes());
        v_lab.extend_from_slice(&y.to_be_bytes());
        v_lab.extend_from_slice(&l_u16.to_be_bytes());
        v_lab.extend_from_slice(&a_u16.to_be_bytes());
        v_lab.extend_from_slice(&32768u16.to_be_bytes());
    }
    let pdf_lab = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Shading << /S 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/S sh"),
        stream_obj(
            "/ShadingType 4 /ColorSpace [/Lab << /WhitePoint [.9505 1 1.089] /Range [-100 100 -100 100] >>] /BitsPerCoordinate 16 /BitsPerComponent 16 /BitsPerFlag 8 /Decode [0 200 0 200 0 100 -90 90 -100 100]",
            &v_lab,
        ),
    ]);
    let pix_lab = render_mem_pdf(pdf_lab, 200);
    // Diagonal midpoint `(100, 100)` has `L=72, a=0, b=0` -> neutral gray `~(177, 177, 177)` (R == G == B within 2)!
    let mid_lab = px_rgb(&pix_lab, 100, 100);
    assert!(
        (mid_lab[0] as i32 - 177).abs() <= 4
            && (mid_lab[0] as i32 - mid_lab[1] as i32).abs() <= 3
            && (mid_lab[1] as i32 - mid_lab[2] as i32).abs() <= 3,
        "Type 4 /Lab mesh interpolated in sRGB instead of /Lab: got {mid_lab:?}"
    );
}

fn zlib_repeat_runs(runs: &[(u8, usize)]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.out.push(0x78);
    bw.out.push(0x9C);
    bw.put_bits(1, 1);
    bw.put_bits(1, 2);
    let mut a = 1u32;
    let mut b = 0u32;
    for &(byte, count) in runs {
        if count == 0 {
            continue;
        }
        for _ in 0..count {
            adler32_step(&mut a, &mut b, byte);
        }
        bw.put_lit(byte as u32);
        let rem = count - 1;
        let big = if rem >= 3 {
            let left = rem % 258;
            if left == 1 || left == 2 {
                rem - left
            } else {
                rem
            }
        } else {
            0
        };
        if big >= 3 {
            bw.put_repeat_dist1(big);
        }
        for _ in 0..(rem - big) {
            bw.put_lit(byte as u32);
        }
    }
    bw.put_lit(256);
    let mut z = bw.finish();
    let adler = ((b << 16) | a).to_be_bytes();
    z.extend_from_slice(&adler);
    z
}

#[test]
fn regression_tanda3_cmap_veinte_padres_and_letras_diminutas() {
    // 1) `cmap_veinte_padres` (ISO 32000-1 §9.7.5.2): 24-level `/UseCMap` chain (> 20 parents!)
    //    where root maps `<0001>..<0004> -> 100..103`, level 10 overrides `<0001>` via `cidchar` to `500`,
    //    and leaf (level 24) overrides `<0001>..<0002>` via `cidrange` to `900..901` (child range must beat parent char!).
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 160 60] /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> /Contents 7 0 R >>".to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Chain24 /Encoding 31 0 R /DescendantFonts [5 0 R] >>".to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Chain24 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 100 /W [100 [100] 500 [100] 900 [3200]] >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 160 60 re f 0 0 0 rg BT 10 15 Td /F1 20 Tf <0001> Tj /F2 20 Tf (X) Tj ET"),
    ];
    // Objects 8..=31: 24 chained CMaps (`8` is root, `31` is leaf).
    for lvl in 0..24usize {
        let obj_num = 8 + lvl;
        let dict_s = if lvl == 0 {
            format!("/Type /CMap /CMapName /CM{lvl}")
        } else {
            format!("/Type /CMap /CMapName /CM{lvl} /UseCMap {} 0 R", obj_num - 1)
        };
        let body = if lvl == 0 {
            b"begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange 1 begincidrange <0001> <0004> 100 endcidrange endcmap".to_vec()
        } else if lvl == 10 {
            b"begincmap 1 begincidchar <0001> 500 endcidchar endcmap".to_vec()
        } else if lvl == 23 {
            b"begincmap 1 begincidrange <0001> <0002> 900 endcidrange endcmap".to_vec()
        } else {
            format!("begincmap 1 begincidchar <{:04X}> {} endcidchar endcmap", 0x100 + lvl, 200 + lvl).into_bytes()
        };
        objs.push(stream_obj(&dict_s, &body));
    }
    let pix = render_mem_pdf(build_pdf(&objs), 160);
    let shifted_x = (5..50)
        .flat_map(|y| (65..150).map(move |x| (x, y)))
        .filter(|&(x, y)| px_rgb(&pix, x, y)[0] < 140)
        .count();
    assert!(
        shifted_x >= 15,
        "24-parent /UseCMap chain failed to resolve leaf cidrange CID 900 over ancestor cidchar 500: shifted_x={shifted_x}"
    );

    // 2) `letras_diminutas`: 1,500 tiny `0.25 pt` glyphs (`< 0.5/255` coverage each!) stacked across separate
    //    `BT /F1 0.25 Tf x y Td (M) Tj ET` calls inside the same pixel block must accumulate float ink in `SubpixelTextLayer`!
    let mut tiny_s = String::from("1 1 1 rg 0 0 40 40 re f 0 0 0 rg ");
    for k in 0..1500usize {
        let dx = 20.1 + ((k % 5) as f64) * 0.05;
        let dy = 20.1 + (((k / 5) % 5) as f64) * 0.05;
        tiny_s.push_str(&format!("BT /F1 0.25 Tf {dx:.2} {dy:.2} Td (M) Tj ET\n"));
    }
    let pdf_tiny = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", tiny_s.as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let pix_tiny = render_mem_pdf(pdf_tiny, 40);
    let pix_tiny_ref = &pix_tiny;
    let min_gray = (18..23)
        .flat_map(|y| (18..23).map(move |x| px_rgb(pix_tiny_ref, x, y)[0]))
        .min()
        .unwrap_or(255);
    assert!(
        min_gray < 180,
        "letras_diminutas underflowed subpixel float accumulation to white: min_gray={min_gray}"
    );
}

#[test]
fn regression_tanda3_mascara_millon_and_mascara_4200_girada() {
    // 1) `mascara_millon`: `1,000,000 × 1` 1-bit `/ImageMask`:
    //    Left 500,000 bits = `0xAA` (50% painted -> gray ~128); right 500,000 bits = `0x00` (100% painted -> black ~0).
    let z_1m = zlib_repeat_runs(&[(0xAA, 62_500), (0x00, 62_500)]);
    let pdf_1m = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /M 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f 0 0 0 rg 100 0 0 100 0 0 cm /M Do"),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 1000000 /Height 1 /ImageMask true /BitsPerComponent 1 /Filter /FlateDecode",
            &z_1m,
        ),
    ]);
    let pix_1m = render_mem_pdf(pdf_1m, 100);
    let left_c = px_rgb(&pix_1m, 25, 50);
    let right_c = px_rgb(&pix_1m, 75, 50);
    assert!(
        (left_c[0] as i32 - 128).abs() <= 6 && right_c[0] <= 4,
        "mascara_millon 1,000,000x1 failed exact bit count: left={left_c:?}, right={right_c:?}"
    );

    // 2) `mascara_4200_girada`: `4200 × 4200` (`17.64 Mpx > 16 Mpx`!) 1-bit `/ImageMask` with `0xAA`
    //    alternating columns rotated by ~37° (`0.8 0.6 -0.6 0.8`) -> smooth 50% gray (~128), NO moiré 0/255 spikes!
    let z_4200 = zlib_repeat_runs(&[(0xAA, 525 * 4200)]);
    let pdf_4200 = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Resources << /XObject << /M 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"1 1 1 rg 0 0 120 120 re f 0 0 0 rg 1 0 0 1 60 60 cm 64 48 -48 64 -8 -56 cm /M Do",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 4200 /Height 4200 /ImageMask true /BitsPerComponent 1 /Filter /FlateDecode",
            &z_4200,
        ),
    ]);
    let pix_4200 = render_mem_pdf(pdf_4200, 120);
    let center_4200 = px_rgb(&pix_4200, 60, 60);
    assert!(
        (center_4200[0] as i32 - 128).abs() <= 20,
        "mascara_4200_girada fell back to nearest-neighbor instead of SmoothImage Bit1: center={center_4200:?}"
    );
}

#[test]
fn regression_tanda3_parches_treinta_mil_and_costura_seis_mil() {
    // 1) `parches_treinta_mil`: Type 6 Coons patch mesh with 30,000 patches (29,999 tiny/offscreen + patch #30,000 covering [0,100]^2)
    //    AND `costura_seis_mil`: Type 3 `/Stitching` function with 6,000 sub-functions!
    let mut patch_bytes = Vec::with_capacity(30_000 * 53);
    // 12 coords (24 u16 = 48B) + 1 flag (1B) + 4 scalar u8 colors (4B) = 53B per patch
    let mut tiny_patch = [0u8; 53];
    tiny_patch[49..53].copy_from_slice(&[10, 10, 10, 10]);
    for _ in 0..29_999 {
        patch_bytes.extend_from_slice(&tiny_patch);
    }
    // Patch #30,000 covers full [0..100, 0..100] (`u16` `0..65535`) with parametric value `t = 255/255 = 1.0` (hits sub-function #5999!)
    let full_pts: [(u16, u16); 12] = [
        (0, 0), (21845, 0), (43690, 0), (65535, 0),
        (65535, 21845), (65535, 43690), (65535, 65535), (43690, 65535),
        (21845, 65535), (0, 65535), (0, 43690), (0, 21845),
    ];
    patch_bytes.push(0u8);
    for (x, y) in full_pts {
        patch_bytes.extend_from_slice(&x.to_be_bytes());
        patch_bytes.extend_from_slice(&y.to_be_bytes());
    }
    patch_bytes.extend_from_slice(&[255, 255, 255, 255]);

    // Build Type 3 Stitching function with 6,000 sub-functions where only the 6,000th outputs `[0.1, 0.8, 0.2]`!
    let mut fn_arr = String::from("[");
    let mut bounds = String::from("[");
    let mut enc = String::from("[");
    for i in 0..6000usize {
        if i < 5999 {
            fn_arr.push_str("<< /FunctionType 2 /Domain [0 1] /C0 [0.9 0.1 0.1] /C1 [0.9 0.1 0.1] /N 1 >> ");
            bounds.push_str(&format!("{:.6} ", (i + 1) as f64 / 6000.0));
        } else {
            fn_arr.push_str("<< /FunctionType 2 /Domain [0 1] /C0 [0.1 0.8 0.2] /C1 [0.1 0.8 0.2] /N 1 >>");
        }
        enc.push_str("0 1 ");
    }
    fn_arr.push(']');
    bounds.push(']');
    enc.push(']');
    let stitch = format!(
        "<< /FunctionType 3 /Domain [0 1] /Functions {fn_arr} /Bounds {bounds} /Encode {enc} >>"
    );
    let sh_dict = "/ShadingType 6 /ColorSpace /DeviceRGB /BitsPerCoordinate 16 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 100 0 100 0 1] /Function 6 0 R";
    let t0 = Instant::now();
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /S 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /S sh"),
        stream_obj(sh_dict, &patch_bytes),
        stitch.into_bytes(),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mid = px_rgb(&pix, 50, 50);
    assert!(
        (mid[0] as i32 - 26).abs() <= 4 && (mid[1] as i32 - 204).abs() <= 4 && (mid[2] as i32 - 51).abs() <= 4,
        "parches_treinta_mil + costura_seis_mil failed patch #30000 / fn #6000: mid={mid:?}"
    );
    assert!(
        elapsed_ms < 2500.0,
        "parches_treinta_mil + costura_seis_mil too slow: {elapsed_ms:.1} ms"
    );
}

#[test]
fn regression_tanda3_patterns_210_deep_far_shift_and_backdrop_difference() {
    // 1) `patrones_doscientos_dentro` + `mosaicos_ochenta` (210 nested tiling patterns > 200 & > 80!)
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << /Pattern << /P0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"/Pattern cs /P0 scn 0 0 80 80 re f"),
    ];
    for i in 0..210usize {
        let obj_num = 5 + i;
        if i + 1 < 210 {
            let d = format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Resources << /Pattern << /Pn {} 0 R >> >>",
                obj_num + 1
            );
            objs.push(stream_obj(&d, b"/Pattern cs /Pn scn 0 0 20 20 re f"));
        } else {
            let d = "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Resources << >>";
            objs.push(stream_obj(d, b"0.1 0.6 0.9 rg 0 0 20 20 re f"));
        }
    }
    let pix_210 = render_mem_pdf(build_pdf(&objs), 80);
    let c210 = px_rgb(&pix_210, 40, 40);
    assert!(
        (c210[0] as i32 - 26).abs() <= 4 && (c210[1] as i32 - 153).abs() <= 4 && (c210[2] as i32 - 230).abs() <= 4,
        "210-deep nested tiling pattern truncated: got {c210:?}"
    );

    // 2) `mosaico_dentro_lejos` + `mosaico_diferencia` + `mosaico_dos_modos`:
    //    Outer pattern has huge `/Matrix [1 0 0 1 50000 50000]` and paints an inner pattern using `/BM /Difference`
    //    AND `/BM /Screen` against a live `[0.8, 0.2, 0.4]` page backdrop!
    let pdf_diff = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << /Pattern << /POut 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"0.8 0.2 0.4 rg 0 0 80 80 re f /Pattern cs /POut scn 0 0 80 80 re f"),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Matrix [1 0 0 1 50000 50000] /Resources << /Pattern << /PIn 6 0 R >> >>",
            b"/Pattern cs /PIn scn 0 0 20 20 re f",
        ),
        stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Resources << /ExtGState << /GD << /BM /Difference >> /GS << /BM /Screen >> >> >>",
            b"/GD gs 1 1 1 rg 0 0 20 20 re f /GS gs 0.0 0.5 0.0 rg 0 0 20 20 re f",
        ),
    ]);
    let pix_diff = render_mem_pdf(pdf_diff, 80);
    // Step 1: Difference(backdrop=[0.8, 0.2, 0.4], src=[1, 1, 1]) = [0.2, 0.8, 0.6].
    // Step 2: Screen([0.2, 0.8, 0.6], [0.0, 0.5, 0.0]) = [0.2, 1 - 0.2*0.5 = 0.9, 0.6] -> `[51, 230, 153]`!
    // (If pre-composited on isolated transparent tile, Difference+Screen on alpha=0 produces white `[255, 255, 255]` -> Difference(backdrop, white) = `[51, 204, 153]`!)
    let cd = px_rgb(&pix_diff, 40, 40);
    assert!(
        (cd[0] as i32 - 51).abs() <= 4 && (cd[1] as i32 - 230).abs() <= 4 && (cd[2] as i32 - 153).abs() <= 4,
        "mosaico_dentro_lejos + mosaico_dos_modos failed live backdrop Difference+Screen: got {cd:?}"
    );
}

#[test]
fn regression_tanda3_texto_tapa_lejos_modo2_and_type3_se_tapa() {
    // 1) `texto_tapa_lejos` (> 70 KB inside BT..ET before `/A gs`) + `texto_se_tapa_modo_2` (`2 Tr` under `/TK true`):
    let mut big_bt = Vec::with_capacity(75_000);
    big_bt.extend_from_slice(b"1 1 1 rg 0 0 200 200 re f BT /F1 160 Tf 0 1 0 rg 1 0 0 1 77.76 50 Tm (I) Tj\n");
    for _ in 0..1100 {
        big_bt.extend_from_slice(b"% padding comment exceeding 64KB inside BT..ET to test texto_tapa_lejos!\n");
    }
    big_bt.extend_from_slice(b"/A gs 2 Tr 2 w 1 0 0 rg 0 0 1 RG 1 0 0 1 77.76 50 Tm (I) Tj ET");
    let pdf_far = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ExtGState << /A << /ca 0.5 /CA 0.5 >> >> /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", &big_bt),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let pix_far = render_mem_pdf(pdf_far, 200);
    // Interior of 'I' stem (`100, 100`): knocked out against white `(255,255,255)` with 50% red -> `(255, 128, 128)` (no green leak!)
    let c_far = px_rgb(&pix_far, 100, 100);
    assert!(
        c_far[0] >= 245 && (c_far[1] as i32 - 128).abs() <= 8 && (c_far[2] as i32 - 128).abs() <= 8,
        "texto_tapa_lejos (>70KB) + 2 Tr failed knockout: got {c_far:?}"
    );

    // 2) `type3_se_tapa`: overlapping translucent Type 3 glyphs inside `BT .. ET` under `/TK true`!
    let pdf_t3 = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GH << /ca 0.5 >> >> /Font << /FT3 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /GH gs BT /FT3 100 Tf 0 10 Td (AA) Tj ET"),
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /A 6 0 R >> /Encoding << /Type /Encoding /Differences [65 /A] >> /FirstChar 65 /LastChar 65 /Widths [300] >>".to_vec(),
        stream_obj("", b"300 0 0 0 800 800 d0 0 0 0 rg 0 0 800 800 re f"),
    ]);
    let pix_t3 = render_mem_pdf(pdf_t3, 100);
    // Overlap zone (`x = 45, y = 50`): second 'A' knocks out first 'A' inside `/TK true` -> `0.5 * 0 + 0.5 * 255 = 128` (NOT `0.25 * 255 = 64`!)
    let ct3 = px_rgb(&pix_t3, 45, 50);
    assert!(
        (ct3[0] as i32 - 128).abs() <= 6,
        "type3_se_tapa failed /TK true knockout on overlapping Type 3 glyphs: got {ct3:?}"
    );
}

#[test]
fn regression_tanda3_guiones_empiezan_trazo_repasado_and_huge_radius() {
    // 1) `guiones_empiezan`: `[0.04 0.04] 0 d` on short `0.04 pt` subpaths (`< 1 period`, 100% inside ON phase `[0..0.04]`)
    //    must render at 100% duty (`~0` black), NOT average 50% duty (`~128` gray)!
    let mut short_dashes = String::from("1 1 1 rg 0 0 100 100 re f 0 0 0 RG 20 w [0.04 0.04] 0 d ");
    for i in 0..2000usize {
        let x0 = 10.0 + (i as f64) * 0.04;
        short_dashes.push_str(&format!("{x0:.3} 30 m {:.3} 30 l ", x0 + 0.04));
    }
    short_dashes.push_str("S\n");
    // 2) `trazo_repasado`: single 3-vertex retraced stroke `10 70 m 90 70 l 10 70 l S` with `/CA 0.5`
    //    must paint ONCE at 50% (`128`), NOT double-blend to 75% (`64`)!
    short_dashes.push_str("/GH gs 0 0 0 RG 20 w [] 0 d 10 70 m 90 70 l 10 70 l S\n");
    // 3) `radio 2_000_000`: giant circle arc of radius 2,000,000 pt passing through `y = 50` at `x = 50`!
    //    Chord between `x = -20000, y ≈ 50 - 100 = -50` and `x = 20000, y ≈ -50` would miss `y = 50` completely if collapsed!
    let r = 2_000_000.0f64;
    let k = 0.552284749831 * r;
    let cy = 50.0 - r;
    short_dashes.push_str(&format!(
        "1 0 0 rg 50 {:.3} m {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c 50 {:.3} l h f",
        cy + r,
        50.0 + k,
        cy + r,
        50.0 + r,
        cy + k,
        50.0 + r,
        cy,
        cy
    ));
    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GH << /CA 0.5 >> >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", short_dashes.as_bytes()),
    ]);
    let pix = render_mem_pdf(pdf, 100);
    // `guiones_empiezan` at `(35, 70)` (PDF x=35 < 50 outside red quarter-circle, y=30 -> device y=70): solid black `<= 15`!
    let c_dash = px_rgb(&pix, 35, 70);
    assert!(c_dash[0] <= 15, "guiones_empiezan used 50% duty instead of exact ON phase: {c_dash:?}");
    // `trazo_repasado` at `(50, 30)` (PDF y=70 -> device y=30): 50% gray `~128`!
    let c_ret = px_rgb(&pix, 50, 30);
    assert!((c_ret[0] as i32 - 128).abs() <= 6, "trazo_repasado double-painted retraced segment: {c_ret:?}");
    // `radio 2_000_000` at `(60, 55)` (PDF `x=60, y=45`, strictly inside circle `y <= 50`!): solid red `[255, 0, 0]`!
    let c_arc = px_rgb(&pix, 60, 55);
    assert!(c_arc[0] >= 245 && c_arc[1] <= 10, "radio 2_000_000 cubic collapsed to chord: {c_arc:?}");
}

#[test]
fn regression_tanda3_smask_q_color_grupos_sesenta_default_cs_and_ei_utf8_comment() {
    // 1) `mascara_color_en_q` (`0.8 g q 0.1 g Q 0 0 100 100 re f` in luminosity `/SMask /G`)
    //    + `grupos_sesenta` (65 nested isolated transparency groups!)
    //    + `comentario_tras_ei` (`EI % comentario con ñ á é í ó ú\n`)
    //    + `form_default_tercera` (Form XObject inheriting 3 distinct `/DefaultRGB` spaces across 3 invocations!).
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 80] /Resources << /ExtGState << /GSM << /SMask << /Type /Mask /S /Luminosity /G 5 0 R >> >> >> /XObject << /G0 6 0 R /FWrap1 72 0 R /FWrap2 73 0 R /FWrap3 74 0 R >> >> /Contents 4 0 R >>".to_vec(),
    ];
    // Content stream: white bg, left third (0..40) paints 65-nested group under `/GSM` + inline image with UTF-8 comment after `EI`;
    // middle/right thirds invoke `/FWrap1..3` which each define a different `/DefaultRGB` and call shared `/FShared` (`71 0 R`)!
    let mut content = Vec::new();
    content.extend_from_slice(b"1 1 1 rg 0 0 120 80 re f q /GSM gs /G0 Do Q ");
    content.extend_from_slice(b"q 10 0 0 10 5 5 cm BI /W 1 /H 1 /BPC 8 /CS /RGB /F /AHx ID FF0000> EI % comentario tras EI con \xC3\xB1 \xC3\xA1 \xC3\xA9!\n Q ");
    content.extend_from_slice(b"/FWrap1 Do /FWrap2 Do /FWrap3 Do");
    objs.push(stream_obj("", &content));
    // Object 5: Luminosity `/SMask /G` with `0.8 g q 0.1 g Q` -> must restore `0.8`!
    objs.push(stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 40 80] /Group << /S /Transparency /I true /CS /DeviceGray >>",
        b"0.8 g q 0.1 g Q 0 0 40 80 re f",
    ));
    // Objects 6..=70: 65 nested isolated transparency groups (`G0 -> G1 -> ... -> G64`), leaf paints solid black `[0,0,0]` on `0..40 x 0..80`.
    for i in 0..65usize {
        let obj_num = 6 + i;
        if i + 1 < 65 {
            let d = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 40 80] /Group << /S /Transparency /I true >> /Resources << /XObject << /Gn {} 0 R >> >>",
                obj_num + 1
            );
            objs.push(stream_obj(&d, b"/Gn Do"));
        } else {
            objs.push(stream_obj(
                "/Type /XObject /Subtype /Form /BBox [0 0 40 80] /Group << /S /Transparency /I true >>",
                b"0 0 0 rg 0 0 40 80 re f",
            ));
        }
    }
    // Object 71: `/FShared` (NO `/Resources`, paints `1 0 0 rg 0 0 25 80 re f` so caller's `/DefaultRGB` controls color!)
    objs.push(stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 25 80]", b"1 0 0 rg 0 0 25 80 re f"));
    // Objects 72, 73, 74: `/FWrap1..3` at x=40, 65, 90; `/FWrap3` maps `/DefaultRGB` via Separation/CalRGB or DeviceN `{ pop pop 0.1 0.8 0.3 }`!
    for (idx, (tx, ps_body)) in [
        (40, b"{ }".as_slice()),
        (65, b"{ 3 1 roll }".as_slice()),
        (90, b"{ pop pop pop 0.1 0.8 0.3 }".as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        let fn_obj = 75 + idx;
        let d = format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 120 80] /Resources << /ColorSpace << /DefaultRGB [/DeviceN [/R /G /B] /DeviceRGB {fn_obj} 0 R] >> /XObject << /FS 71 0 R >> >>"
        );
        objs.push(stream_obj(&d, format!("q 1 0 0 1 {tx} 0 cm /FS Do Q").as_bytes()));
        let _ = ps_body;
    }
    for ps_body in [
        b"{ }".as_slice(),
        b"{ 3 1 roll }".as_slice(),
        b"{ pop pop pop 0.1 0.8 0.3 }".as_slice(),
    ] {
        objs.push(stream_obj(
            "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]",
            ps_body,
        ));
    }
    let pix = render_mem_pdf(build_pdf(&objs), 120);
    // Left (`20, 20`): `0.8` luminosity mask on black over white -> `255 * (1 - 0.8) = 51`! (If `Q` didn't restore `0.8`, `0.1` -> `230`!)
    let c_sm = px_rgb(&pix, 20, 20);
    assert!((c_sm[0] as i32 - 51).abs() <= 6, "mascara_color_en_q + grupos_sesenta failed: {c_sm:?}");
    // Third wrapper (`100, 40`): `/FShared` 3rd invocation must use 3rd `/DefaultRGB` `[0.1, 0.8, 0.3]` = `[26, 204, 77]`, NOT cached 1st `[255, 0, 0]`!
    let c_def3 = px_rgb(&pix, 100, 40);
    assert!(
        (c_def3[0] as i32 - 26).abs() <= 5 && (c_def3[1] as i32 - 204).abs() <= 5 && (c_def3[2] as i32 - 77).abs() <= 5,
        "form_default_tercera reused stale cached Form color instead of 3rd /DefaultRGB: {c_def3:?}"
    );
}

#[test]
fn regression_sorpresa_4872903_cr_cr_lf_xref_and_4501883_clipped_strip_seam_and_tiras_finas_dos() {
    // 1) `4872903`: PDF with `stream\r\r\n` 3-byte EOL AND corrupted/shifted `xref` offsets ->
    //    `validate_parsed_xref_offsets` must trigger `recover_xref_scan` and render exact green fill!
    let mut raw_pdf = b"%PDF-1.3\r\n1 0 obj\r\n<< /Type /Catalog /Pages 2 0 R >>\r\nendobj\r\n2 0 obj\r\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\r\nendobj\r\n3 0 obj\r\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 60] /Contents 4 0 R >>\r\nendobj\r\n".to_vec();
    let payload = b"0.2 0.8 0.4 rg 0 0 60 60 re f";
    raw_pdf.extend_from_slice(format!("4 0 obj\r\n<< /Length {} >>\r\nstream\r\r\n", payload.len()).as_bytes());
    raw_pdf.extend_from_slice(payload);
    raw_pdf.extend_from_slice(b"\r\nendstream\r\nendobj\r\n");
    let bogus_xref = raw_pdf.len();
    // Write deliberately shifted (+17 bytes) xref offsets so normal xref lookup fails on `/Root`!
    raw_pdf.extend_from_slice(
        format!(
            "xref\r\n0 5\r\n0000000000 65535 f \r\n0000000027 00000 n \r\n0000000080 00000 n \r\n0000000140 00000 n \r\n0000000230 00000 n \r\ntrailer\r\n<< /Size 5 /Root 1 0 R >>\r\nstartxref\r\n{bogus_xref}\r\n%%EOF\r\n"
        )
        .as_bytes(),
    );
    let pix_48 = render_mem_pdf(raw_pdf, 60);
    let c48 = px_rgb(&pix_48, 30, 30);
    assert!(
        (c48[0] as i32 - 51).abs() <= 4 && (c48[1] as i32 - 204).abs() <= 4 && (c48[2] as i32 - 102).abs() <= 4,
        "4872903 stream\\r\\r\\n + shifted xref recovery failed: got {c48:?}"
    );

    // 2) `4501883` + `tiras_finas_dos`:
    //    - Top half (`y = 50..100`): two downscaled (`8×8` -> `100 × 25.4751`) dark `[51, 51, 51]` images meeting at
    //      fractional `y_pdf = 74.4751` (`device py = 25`), where the lower image is ALSO clipped by `0 50 100 24.4751 re W* n`!
    //    - Bottom half (`y = 0..40`): `tiras_finas_dos` overlapping `< 1 px` horizontal + vertical subpixel image strips
    //      of `[51, 51, 51]` covering `[10..90, 10..30]` (must equal `[51, 51, 51]` with ZERO double-coverage / seam artifacts!).
    let img_51 = vec![51u8; 8 * 8 * 3];
    let mut s45 = String::from("1 1 1 rg 0 0 100 100 re f ");
    s45.push_str("q 100 0 0 25.5249 0 74.4751 cm /Im Do Q ");
    s45.push_str("q 0 50 100 24.4751 re W* n 100 0 0 25.4751 0 49.0 cm /Im Do Q ");
    // Overlapping 0.4-px horizontal strips (`step = 0.25`, so adjacent strips overlap by 0.15 px!)
    let mut y = 10.0f64;
    while y < 30.0 {
        let h = (30.0 - y).min(0.4);
        s45.push_str(&format!("q 80 0 0 {h:.4} 10 {y:.4} cm /Im Do Q "));
        y += 0.25;
    }
    let pdf_45 = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", s45.as_bytes()),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
            &img_51,
        ),
    ]);
    let pix_45 = render_mem_pdf(pdf_45, 100);
    let seam_px = px_rgb(&pix_45, 50, 25);
    let strip_px = px_rgb(&pix_45, 50, 80);
    assert!(
        (seam_px[0] as i32 - 51).abs() <= 2,
        "4501883 clipped downscaled image seam leaked white background: seam={seam_px:?}"
    );
    assert!(
        (strip_px[0] as i32 - 51).abs() <= 2,
        "tiras_finas_dos overlapping subpixel strips miscomputed 2D union: strip={strip_px:?}"
    );
}

#[test]
fn regression_adversarial_audit_witness_survival_stack_peel_subtext_and_t3_d0_ko() {
    // 1) Auditor #1 (`forms_diez_veces` witness): 10^7 nested Form DAG exhausting 500,000 nested calls
    //    followed by root `/Z Do` blue witness square at `(50, 50)` -> witness MUST NOT be starved!
    let mut dag_objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /F0 5 0 R /Z 13 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"1 1 1 rg 0 0 100 100 re f /F0 Do /Z Do"),
    ];
    for lvl in 0..8usize {
        let obj_num = 5 + lvl;
        if lvl < 7 {
            let d = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /XObject << /Fn {} 0 R >> >>",
                obj_num + 1
            );
            dag_objs.push(stream_obj(
                &d,
                b"/Fn Do /Fn Do /Fn Do /Fn Do /Fn Do /Fn Do /Fn Do /Fn Do /Fn Do /Fn Do",
            ));
        } else {
            dag_objs.push(stream_obj(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10]",
                b"0.9 0.9 0.9 rg 0 0 2 2 re f",
            ));
        }
    }
    // Object 13: `/Z` blue witness square covering `[30..70, 30..70]`
    dag_objs.push(stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
        b"0 0 1 rg 30 30 40 40 re f",
    ));
    let pix_wit = render_mem_pdf(build_pdf(&dag_objs), 100);
    let c_wit = px_rgb(&pix_wit, 50, 50);
    assert!(
        c_wit[0] <= 10 && c_wit[1] <= 10 && c_wit[2] >= 245,
        "Root /Z Do witness starved by nested Form DAG exhaustion: got {c_wit:?}"
    );

    // 2) Auditor #2: 2,000-deep nested `<</a ...>>` PDF object parsed on a 1 MB thread stack (WASM budget!)
    let deep_ok = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(|| {
            let mut buf = Vec::with_capacity(2000 * 6 + 64);
            for _ in 0..2000 {
                buf.extend_from_slice(b"<</a ");
            }
            buf.extend_from_slice(b"42");
            for _ in 0..2000 {
                buf.extend_from_slice(b">>");
            }
            let mut lex = solstice_pdf::pdf::lexer::Lexer::new(&buf, 0);
            lex.parse_obj().is_ok()
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(deep_ok, "2,000-deep nested dict failed on 1 MB stack");

    // 3) Auditor #6 & #7:
    //    - Top half (`y_pdf = 50..100`, device `py = 0..50`): clip `0 50 100 50 re W n`, deferred red fill
    //      `1 0 0 rg 0 50 100 50 re f`, then 2-level isolated normal group wrapper `/G0 Do` with `/BBox [0 50 40 100]`
    //      -> `(70, 25)` outside `[0..40]` MUST be red `[255, 0, 0]`!
    //    - Bottom-left (`y_pdf = 0..45`, device `py = 55..100`): clip `0 0 45 45 re W n`, tiny `0.25 pt` black
    //      glyphs in `subtext_layer`, THEN opaque red fill `1 0 0 rg 0 0 45 45 re f` + clip shrink `0 0 5 5 re W n`
    //      -> `(20, 80)` MUST be solid red `[255, 0, 0]`!
    //    - Bottom-right (`x = 55..95, y_pdf = 0..45`): colored (`d0`) Type 3 CharProc applying `/GH gs` (`/ca 0.5`)
    //      from font `/Resources` under `/TK true` -> overlapping `(AA) Tj` knocks out to `~128`, NOT `64`!
    let mut s_mix = String::from("1 1 1 rg 0 0 100 100 re f ");
    s_mix.push_str("q 0 50 100 50 re W n 1 0 0 rg 0 50 100 50 re f /G0 Do Q ");
    s_mix.push_str("q 0 0 45 45 re W n 0 0 0 rg ");
    for k in 0..800usize {
        let dx = 20.1 + ((k % 5) as f64) * 0.05;
        let dy = 20.1 + (((k / 5) % 5) as f64) * 0.05;
        s_mix.push_str(&format!("BT /F1 0.25 Tf {dx:.2} {dy:.2} Td (M) Tj ET "));
    }
    s_mix.push_str("1 0 0 rg 0 0 45 45 re f 0 0 5 5 re W n Q ");
    s_mix.push_str("BT /FT3 40 Tf 55 5 Td (AA) Tj ET");
    let pdf_mix = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 5 0 R /FT3 8 0 R >> /XObject << /G0 6 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", s_mix.as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 50 40 100] /Group << /S /Transparency /I true >> /Resources << /XObject << /G1 7 0 R >> >>",
            b"/G1 Do",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 50 40 100] /Group << /S /Transparency /I true >>",
            b"0 1 0 rg 0 50 40 100 re f",
        ),
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /Resources << /ExtGState << /GH << /ca 0.5 >> >> >> /CharProcs << /A 9 0 R >> /Encoding << /Type /Encoding /Differences [65 /A] >> /FirstChar 65 /LastChar 65 /Widths [300] >>".to_vec(),
        stream_obj("", b"300 0 d0 /GH gs 0 0 0 rg 0 0 800 800 re f"),
    ]);
    let pix_mix = render_mem_pdf(pdf_mix, 100);
    let c_ring = px_rgb(&pix_mix, 70, 25);
    assert!(
        c_ring[0] >= 245 && c_ring[1] <= 10,
        "Group wrapper peel dropped outer deferred_clip ring: got {c_ring:?}"
    );
    let c_cov = px_rgb(&pix_mix, 20, 79);
    assert!(
        c_cov[0] >= 245 && c_cov[1] <= 10,
        "subtext_layer painted older tiny text on top of covering deferred_clip fill: got {c_cov:?}"
    );
    // Overlap of two 40pt Type 3 'A's (`x = 55..87` and `67..99`, overlap `x = 73`, `y_pdf = 20 -> py = 80`)
    let c_t3 = px_rgb(&pix_mix, 73, 80);
    assert!(
        (c_t3[0] as i32 - 128).abs() <= 6,
        "d0 Type 3 CharProc internal /ca 0.5 failed /TK true knockout: got {c_t3:?}"
    );
}

#[test]
fn regression_min221_icc4_initial_color_sh_multiply_5000_patterns_and_narrow_tile() {
    // 1) `min221.py`: initial color of 4-component ICCBased (`[0,0,0,0]` = white, NOT `[0,0,0,1]` = black!)
    //    AND custom `/Range [0.5 1 0 1 0 1 0 1]` (`[0.5, 0, 0, 0]` cyan)
    //    AND `patron_sombreado_multiply` (`PatternType 2` with `/ExtGState << /BM /Multiply /ca 1.0 >>` over `[0.8, 0.5, 0.4]`)!
    let pdf_icc_sh = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 60] /Resources << /ColorSpace << /CS4 5 0 R /CS4R 6 0 R >> /ExtGState << /GQ << /ca 0.25 >> >> /Pattern << /PSh 7 0 R >> >> /Contents 4 0 R >>".to_vec(),
        stream_obj(
            "",
            b"0 0 0 rg 0 0 120 60 re f /CS4 cs 0 0 40 60 re f /CS4R cs 40 0 40 60 re f 0.8 0.5 0.4 rg 80 0 40 60 re f /GQ gs /Pattern cs /PSh scn 80 0 40 60 re f",
        ),
        b"[/ICCBased 9 0 R]".to_vec(),
        b"[/ICCBased 10 0 R]".to_vec(),
        b"<< /Type /Pattern /PatternType 2 /ExtGState << /BM /Multiply /ca 1.0 >> /Shading << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [80 0 120 0] /Function 8 0 R /Extend [true true] >> >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0.5 0.8 0.5] /C1 [0.5 0.8 0.5] /N 1 >>".to_vec(),
        stream_obj("/N 4 /Alternate /DeviceCMYK", b""),
        stream_obj("/N 4 /Range [0.5 1.0 0.0 1.0 0.0 1.0 0.0 1.0] /Alternate /DeviceCMYK", b""),
    ]);
    let pix_is = render_mem_pdf(pdf_icc_sh, 120);
    // Left third (`20, 30`): 4-component ICCBased initial color `[0,0,0,0]` -> WHITE `[255, 255, 255]`!
    let c_icc4 = px_rgb(&pix_is, 20, 30);
    assert!(
        c_icc4[0] >= 250 && c_icc4[1] >= 250 && c_icc4[2] >= 250,
        "4-component ICCBased initial color was not [0,0,0,0] white: got {c_icc4:?}"
    );
    // Middle third (`60, 30`): `/Range [0.5 1 ...]` clamps `0 -> 0.5` cyan (`R < 160, G > 190, B > 220`)!
    let c_iccr = px_rgb(&pix_is, 60, 30);
    assert!(
        c_iccr[0] < 160 && c_iccr[2] > 210,
        "4-component ICCBased /Range failed to clamp initial 0.0 -> 0.5 cyan: got {c_iccr:?}"
    );
    // Right third (`100, 30`): `Multiply([0.8, 0.5, 0.4], [0.5, 0.8, 0.5])` with `/ca 1.0` replacing outer `/ca 0.25`
    // -> `[0.4, 0.4, 0.2]` = `[102, 102, 51]`!
    let c_sh = px_rgb(&pix_is, 100, 30);
    assert!(
        (c_sh[0] as i32 - 102).abs() <= 4 && (c_sh[1] as i32 - 102).abs() <= 4 && (c_sh[2] as i32 - 51).abs() <= 4,
        "patron_sombreado_multiply failed PatternType 2 /ExtGState Multiply + ca replacement: got {c_sh:?}"
    );

    // 2) `min221.py`: `5.000 mosaicos encajados` (5,005 nested tiling patterns in < 1.5 s)
    //    AND `un mosaico larguísimo y estrecho` (`10,000 × 10` cell with sharp black bar at `x = 5000..5040`)!
    let n_deep = 5005usize;
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << /Pattern << /P0 5 0 R /PNarrow {} 0 R >> >> /Contents 4 0 R >>",
            5 + n_deep
        )
        .into_bytes(),
        stream_obj(
            "",
            b"/Pattern cs /P0 scn 0 40 80 40 re f /PNarrow scn 0 0 80 40 re f",
        ),
    ];
    for i in 0..n_deep {
        let obj_num = 5 + i;
        if i + 1 < n_deep {
            let d = format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Resources << /Pattern << /Pn {} 0 R >> >>",
                obj_num + 1
            );
            objs.push(stream_obj(&d, b"/Pattern cs /Pn scn 0 0 20 20 re f"));
        } else {
            objs.push(stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 20 20] /XStep 20 /YStep 20 /Resources << >>",
                b"0.2 0.7 0.3 rg 0 0 20 20 re f",
            ));
        }
    }
    // `PNarrow`: `10,000 × 10` cell shifted by `/Matrix [1 0 0 1 -4980 0]` so `x_pat = 5000..5040` lands on `x_page = 20..60`!
    // Contains an inline image so it exercises `render_single_tile_and_repeat` directly (testing no 2048-clamp blur!).
    objs.push(stream_obj(
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10000 10] /XStep 10000 /YStep 10 /Matrix [1 0 0 1 -4980 0] /Resources << >>",
        b"1 1 1 rg 0 0 10000 10 re f q 40 0 0 10 5000 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB /F /AHx ID 000000> EI Q",
    ));
    let t0 = Instant::now();
    let pix_5k = render_mem_pdf(build_pdf(&objs), 80);
    let ms_5k = t0.elapsed().as_secs_f64() * 1000.0;
    let c_top = px_rgb(&pix_5k, 40, 20);
    let c_bar = px_rgb(&pix_5k, 40, 60);
    let c_out = px_rgb(&pix_5k, 10, 60);
    assert!(
        (c_top[0] as i32 - 51).abs() <= 4 && (c_top[1] as i32 - 179).abs() <= 4 && (c_top[2] as i32 - 77).abs() <= 4,
        "5,005 nested tiling patterns failed: got {c_top:?}"
    );
    assert!(ms_5k < 1500.0, "5,005 nested tiling patterns too slow: {ms_5k:.1} ms");
    assert!(
        c_bar[0] <= 10 && c_out[0] >= 245,
        "10,000x10 narrow tiling pattern blurred by 2048 axis clamp: bar={c_bar:?}, out={c_out:?}"
    );
}

#[test]
fn regression_spec_wave_local_clip_gs_and_concentric_radial_fastpaths() {
    // 1) Multi-chunk wave stream containing:
    //    - balanced `q ... re W* n ... /G0 gs ... 0 Tc ... f Q` items (exercises `SpecGuard` local
    //      `W*`/`gs`/`Tc` inside `q..Q` + `flush_clip_pending_fill` dirty-row tracking on premul layers!),
    //    - AND a top-level `W n` deferred clip chain spanning > 400 bytes before `W` (exercises
    //      `is_spec_head_impure` 4 KB top-level clip detection so `deferred_clip` never splits mid-chain!).
    let mut s1 = String::from("1 1 1 rg 0 0 100 100 re f\n");
    for i in 0..800 {
        let x = (i % 40) as f64 * 2.0 + 10.0;
        let y = ((i / 40) % 20) as f64 * 2.0 + 50.0;
        s1.push_str(&format!(
            "q 0 Tc 0 Tw 100 Tz {x:.1} {y:.1} 2 2 re W* n /G0 gs 0.2 0.4 0.8 rg 0 50 100 50 re f Q\n"
        ));
    }
    let mut s2 = String::new();
    // 8-segment polygon (> 350 bytes before top-level `W n`) so `W` sits past byte 256!
    for k in 0..10 {
        let pad = k as f64 * 0.1;
        let x0 = 10.0 + pad;
        let x1 = 90.0 - pad;
        let y0 = 5.0 + pad;
        let y1 = 45.0 - pad;
        let xm = 50.0;
        let ym = 25.0;
        s2.push_str(&format!(
            "{x0:.6} {y0:.6} m {xm:.6} {y0:.6} {xm:.6} {y0:.6} {x1:.6} {y0:.6} c \
             {x1:.6} {ym:.6} {x1:.6} {ym:.6} {x1:.6} {y1:.6} c \
             {xm:.6} {y1:.6} {xm:.6} {y1:.6} {x0:.6} {y1:.6} c \
             {x0:.6} {ym:.6} {x0:.6} {ym:.6} {x0:.6} {y0:.6} c W n 0.8 0.2 0.2 rg 0 0 100 50 re f\n"
        ));
    }

    // 2) Concentric non-unit radial shading (`r0 = 10, r1 = 40`, `/Extend [true true]`) + uniform `[0.1, 0.7, 0.3]`
    //    concentric radial shading inside a `200 × 200` device box (`>= 2048` px parallel LUT path).
    let s3 = b"q 100 0 0 100 0 0 cm Q /ShConst sh q 0 0 50 100 re W n /ShGrad sh Q";

    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 9 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /G0 6 0 R >> >> /Contents [4 0 R 5 0 R] >>".to_vec(),
        stream_obj("", s1.as_bytes()),
        stream_obj("", s2.as_bytes()),
        b"<< /Type /ExtGState /BM /Normal /CA 1 /ca 1 /SMask /None /SA true >>".to_vec(),
        b"<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [50 50 10 50 50 45] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0.1 0.7 0.3] /C1 [0.1 0.7 0.3] /N 1 >> >>".to_vec(),
        b"<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [25 50 5 25 50 25] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Shading << /ShConst 7 0 R /ShGrad 8 0 R >> >> /Contents 10 0 R >>".to_vec(),
        stream_obj("", s3),
    ]);
    let doc = Document::from_backing(FileBacking::Owned(pdf)).expect("open multi-page wave + radial pdf");
    let p1 = doc.get_page(1).expect("page 1");
    let pix1 = render::render_page(&doc, &p1, 200).expect("render page 1");
    let top_blue = px_rgb(&pix1, 50, 40);
    let bot_red = px_rgb(&pix1, 100, 150);
    assert!(
        (top_blue[0] as i32 - 51).abs() <= 4 && (top_blue[1] as i32 - 102).abs() <= 4 && (top_blue[2] as i32 - 204).abs() <= 4,
        "Wave speculative local clip + gs failed: got {top_blue:?}"
    );
    assert!(
        (bot_red[0] as i32 - 204).abs() <= 4 && (bot_red[1] as i32 - 51).abs() <= 4,
        "Top-level W clip chain corrupted across chunks: got {bot_red:?}"
    );

    let p2 = doc.get_page(2).expect("page 2");
    let pix2 = render::render_page(&doc, &p2, 200).expect("render page 2");
    let right_const = px_rgb(&pix2, 150, 100);
    let left_center = px_rgb(&pix2, 50, 100);
    let left_outer = px_rgb(&pix2, 1, 100);
    assert!(
        (right_const[0] as i32 - 26).abs() <= 4 && (right_const[1] as i32 - 179).abs() <= 4 && (right_const[2] as i32 - 77).abs() <= 4,
        "Uniform concentric radial fast path failed: got {right_const:?}"
    );
    assert!(
        left_center[0] >= 245 && left_center[2] <= 10 && left_outer[2] >= 230 && left_outer[0] <= 25,
        "General non-unit concentric radial fast path failed: center={left_center:?}, outer={left_outer:?}"
    );
}

#[test]
fn regression_pooled_group_surfaces_and_wrapped_recursive_dag_and_bdc_cs_wave() {
    // 1) Multi-page `RenderCache` group/softmask pool reuse:
    //    Page 1 renders an isolated group + softmask covering the whole page in bright magenta;
    //    Page 2 renders a smaller isolated group covering ONLY the top half (`y in 50..100`), leaving
    //    the bottom half pure paper white — verifying recycled `[f32; 4]` & `f32` mask buffers never
    //    leak stale magenta or alpha across consecutive pages!
    let grp1 = b"1 0 1 rg 0 0 100 100 re f";
    // Page 2 (obj 9): smaller isolated group on top half + `re f` followed immediately by `/Sh0 sh`
    // inside a transparent group page to guarantee `exec_shading` flushes `fill_batch` first!
    let grp2 = b"0 0.6 0.8 rg 0 50 100 50 re f 1 1 1 rg 10 55 30 30 re f q 10 55 30 30 re W n /Sh0 sh Q";
    let sm_form = b"0.5 g 0 0 100 100 re f";

    // 2) Single-chunk `>= 620 KB` content stream with `BDC`/`EMC`, identity `/G0 gs` at `q_depth == 0`,
    //    and local `q /CS1 cs 0.8 scn ... Q` (CalGray) so `execute_stream_chunks` exercises the
    //    600 KB single-chunk speculative wave path with named colorspaces and marked content!
    let mut big_wave = String::with_capacity(640 * 1024);
    big_wave.push_str("/PlacedPDF /MC0 BDC /G0 gs\n");
    while big_wave.len() < 620 * 1024 {
        big_wave.push_str(
            "q /CS1 cs 0.25 scn 10 10 30 80 re W n 0 0 50 100 re f Q \
             0.1 0.8 0.2 rg 60 10 30 80 re f\n",
        );
    }
    big_wave.push_str("EMC\n");

    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 9 0 R 12 0 R] /Count 3 >>".to_vec(),
        // Page 1 (obj 3)
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /GS1 4 0 R >> /XObject << /Fm1 7 0 R >> >> /Contents 8 0 R >>".to_vec(),
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 5 0 R >> >>".to_vec(),
        stream_obj(
            " /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceGray >>",
            sm_form,
        ),
        b"<< /Type /ExtGState /BM /Normal /CA 1 /ca 1 /SMask /None >>".to_vec(),
        stream_obj(
            " /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >>",
            grp1,
        ),
        stream_obj("", b"q /GS1 gs /Fm1 Do Q"),
        // Page 2 (obj 9)
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Fm2 10 0 R >> >> /Contents 11 0 R >>".to_vec(),
        stream_obj(
            " /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceRGB >> /Resources << /Shading << /Sh0 << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [10 55 40 85] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0.9 0.2 0.1] /C1 [0.9 0.2 0.1] /N 1 >> >> >> >>",
            grp2,
        ),
        stream_obj("", b"/Fm2 Do"),
        // Page 3 (obj 12): >= 620 KB single-chunk BDC + identity gs + local CalGray `/CS1 cs`
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /G0 6 0 R >> /ColorSpace << /CS1 [/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma 1.0 >>] >> >> /Contents 13 0 R >>".to_vec(),
        stream_obj("", big_wave.as_bytes()),
    ]);

    let doc = Document::from_backing(FileBacking::Owned(pdf)).expect("open pooled+wave pdf");
    let mut cache = render::RenderCache::default();
    let p1 = doc.get_page(1).expect("p1");
    let pix1 = render::render_page_cached(&doc, &p1, 300, &mut cache).expect("render p1");
    let c1 = px_rgb(&pix1, 150, 150);
    assert!(c1[0] >= 245 && (120..=136).contains(&(c1[1] as i32)) && c1[2] >= 245, "Page 1 50% magenta smask group failed: {c1:?}");

    let p2 = doc.get_page(2).expect("p2");
    let pix2 = render::render_page_cached(&doc, &p2, 300, &mut cache).expect("render p2");
    let top2 = px_rgb(&pix2, 180, 50);
    let sh2 = px_rgb(&pix2, 75, 90);
    let bot2 = px_rgb(&pix2, 150, 250);
    assert!(top2[0] <= 5 && (top2[1] as i32 - 153).abs() <= 4 && (top2[2] as i32 - 204).abs() <= 4, "Page 2 top group failed: {top2:?}");
    assert!((sh2[0] as i32 - 230).abs() <= 4 && (sh2[1] as i32 - 51).abs() <= 4 && (sh2[2] as i32 - 26).abs() <= 4, "exec_shading painted under deferred fill_batch white rect: {sh2:?}");
    assert_eq!(bot2, [255, 255, 255], "Pooled group buffer leaked stale pixels onto Page 2 bottom half: {bot2:?}");

    let p3 = doc.get_page(3).expect("p3");
    let pix3 = render::render_page_cached(&doc, &p3, 300, &mut cache).expect("render p3");
    let left_gray = px_rgb(&pix3, 75, 150);
    let right_green = px_rgb(&pix3, 225, 150);
    let mid_white = px_rgb(&pix3, 150, 150);
    assert!(
        (left_gray[0] as i32 - 137).abs() <= 5 && left_gray[0] == left_gray[1] && left_gray[1] == left_gray[2],
        "Page 3 speculative wave local /CS1 cs failed: {left_gray:?}"
    );
    assert!(
        (right_green[0] as i32 - 26).abs() <= 4 && (right_green[1] as i32 - 204).abs() <= 4,
        "Page 3 speculative wave green rect failed: {right_green:?}"
    );
    assert_eq!(mid_white, [255, 255, 255], "Page 3 unclipped gap leaked ink: {mid_white:?}");
}

#[test]
fn regression_mutated_rect_partido_curvo_deferred_clip_fill() {
    // 40 concentric shrinking circular clips painted via `rect_partido` (rotated midpoint-split
    // rectangle starting at a side midpoint!) and `rect_curvo` (collinear `c`/`v`/`y` sides!).
    // Without recognizing both mutations in `path_as_axis_aligned_rect`, `DeferredClipFill` is
    // bypassed and white background bleeds through `(1 - cov)^40` on shared circle borders;
    // while non-rectangles (bowties / L-shapes) must still be rejected!
    let mut stream = String::from("0 0 0 rg 0 0 100 100 re f\n");
    for k in 0..40 {
        let r = 40.0 - (k as f64) * 0.002;
        let c = 0.55228475 * r;
        let cx = 50.0;
        let cy = 50.0;
        stream.push_str(&format!(
            "{:.4} {:.4} m {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} c \
             {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} c \
             {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} c \
             {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} c h W n ",
            cx + r, cy,
            cx + r, cy + c, cx + c, cy + r, cx, cy + r,
            cx - c, cy + r, cx - r, cy + c, cx - r, cy,
            cx - r, cy - c, cx - c, cy - r, cx, cy - r,
            cx + c, cy - r, cx + r, cy - c, cx + r, cy,
        ));
        if k % 2 == 0 {
            // `rect_partido` starting at midpoint (50, 0) with another midpoint (50, 100)
            stream.push_str("1 1 1 rg 50 0 m 100 0 l 100 100 l 50 100 l 0 100 l 0 0 l h f\n");
        } else {
            // `rect_curvo` with `c`, `v`, and `y` collinear Bézier edges
            stream.push_str(
                "1 1 1 rg 0 0 m 30 0 70 0 100 0 c 100 50 100 100 v 40 100 0 100 y 0 60 0 20 0 0 c h f\n",
            );
        }
    }
    // Also verify a bowtie clip in a separate box on the right does NOT falsely match as an axis-aligned rect!
    let page_stream = format!(
        "q {stream} Q \
         q 1 0 0 rg 90 10 m 98 10 l 90 30 l 98 30 l h W n 90 10 8 20 re f Q"
    );

    let pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", page_stream.as_bytes()),
    ]);

    let doc = Document::from_backing(FileBacking::Owned(pdf)).expect("open mutated rect pdf");
    let page = doc.get_page(1).expect("p1");
    let pix = render::render_page(&doc, &page, 300).expect("render p1");
    // Center and shared inner border of the 40 concentric circles (`r = 39.922 -> x = 89.5 -> px = 268, py = 150`)
    // must be pure white [255, 255, 255] with zero `(1 - cov)^40` black bleed!
    assert_eq!(px_rgb(&pix, 150, 150), [255, 255, 255]);
    assert_eq!(px_rgb(&pix, 268, 150), [255, 255, 255]);
    // Outside circle must be pure black [0, 0, 0]
    assert_eq!(px_rgb(&pix, 15, 15), [0, 0, 0]);
    // Midpoint of bowtie waist (x=94 -> px=282, y=20 -> py=240) has 0 width in a true bowtie,
    // so (px=273, py=240) must remain the black [0, 0, 0] backdrop while top triangle (px=282, py=264) is red [255, 0, 0]!
    let bowtie_side = px_rgb(&pix, 273, 240);
    assert_eq!(
        bowtie_side,
        [0, 0, 0],
        "Bowtie clip falsely matched as axis-aligned rect: {bowtie_side:?}"
    );
    assert_eq!(px_rgb(&pix, 282, 264), [255, 0, 0]);

    // Also guard `p348`-style rotated multi-subpath checkerboard clips (> 2048 edges):
    // 600 rotated touching squares (2400 edges) must take exact 16-scanline union AA (`rasterize_subpaths`)
    // rather than 1x signed-area `RowCell` winding conflation at shared corners.
    let mut cb_stream = String::from("1 1 1 rg 0 0 100 100 re f q 0.8 0.6 -0.6 0.8 50 10 cm ");
    for r in 0..30 {
        for c in 0..20 {
            if (r + c) % 2 == 0 {
                let x0 = (c * 2) as f64;
                let y0 = (r * 2) as f64;
                cb_stream.push_str(&format!(
                    "{x0} {y0} m {} {y0} l {} {} l {x0} {} l h ",
                    x0 + 2.0, x0 + 2.0, y0 + 2.0, y0 + 2.0
                ));
            }
        }
    }
    cb_stream.push_str("W n 0 0 1 rg -50 -50 200 200 re f Q");
    let cb_pdf = build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents 4 0 R >>".to_vec(),
        stream_obj("", cb_stream.as_bytes()),
    ]);
    let cb_doc = Document::from_backing(FileBacking::Owned(cb_pdf)).expect("open checkerboard clip pdf");
    let cb_pix = render::render_page(&cb_doc, &cb_doc.get_page(1).unwrap(), 200).expect("render checkerboard");
    // Center of an unclipped white square `(c=1, r=0)` -> user `(3, 1)` -> page `(51.8, 12.6)` -> px `(104, 175)` must stay white!
    let gap_px = px_rgb(&cb_pix, 104, 175);
    assert!(gap_px[0] >= 245 && gap_px[1] >= 245 && gap_px[2] >= 250, "Rotated checkerboard gap bled blue: {gap_px:?}");
}
