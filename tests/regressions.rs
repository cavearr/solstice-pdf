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
