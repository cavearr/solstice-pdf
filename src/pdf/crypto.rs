// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};
use crate::pdf::object::PdfObj;

/// PDF Standard Security Handler (ISO 32000 §7.6):
/// Supports RC4-40/128 (/V 1..2, /R 2..3) and AES-128 CBC (/V 4, /R 4, /CFM /AESV2 or /V2).
/// Pure Rust, zero dependencies.

const PADDING: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
    0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CryptMethod {
    None,
    Rc4,
    Aes128,
}

#[derive(Debug, Clone)]
pub struct SecurityHandler {
    pub file_key: Vec<u8>,
    pub stream_method: CryptMethod,
    pub string_method: CryptMethod,
    pub encrypt_obj_num: Option<u32>,
}

impl SecurityHandler {
    pub fn from_encrypt_dict(
        enc: &PdfObj,
        file_id_0: &[u8],
        encrypt_obj_num: Option<u32>,
    ) -> Result<Self> {
        let v = enc.dict_get(b"V").and_then(|o| o.as_i64()).unwrap_or(0);
        let r = enc.dict_get(b"R").and_then(|o| o.as_i64()).unwrap_or(2);
        let key_bits = enc
            .dict_get(b"Length")
            .and_then(|o| o.as_i64())
            .unwrap_or(if v == 1 { 40 } else { 128 });
        let key_len = ((key_bits / 8).clamp(5, 16)) as usize;

        let o_entry = enc
            .dict_get(b"O")
            .and_then(|o| o.as_str())
            .ok_or_else(|| PdfError::Crypto("missing /O in /Encrypt".into()))?;
        let p_val = enc
            .dict_get(b"P")
            .and_then(|o| o.as_i64())
            .ok_or_else(|| PdfError::Crypto("missing /P in /Encrypt".into()))?
            as i32;
        let encrypt_metadata = enc
            .dict_get(b"EncryptMetadata")
            .and_then(|o| o.as_bool())
            .unwrap_or(true);

        // Compute file encryption key with empty user password (ISO 32000 Algorithm 2)
        let mut h = Md5::new();
        h.update(&PADDING); // empty password padded to 32 bytes
        h.update(o_entry);
        h.update(&p_val.to_le_bytes());
        h.update(file_id_0);
        if r >= 4 && !encrypt_metadata {
            h.update(&[0xff, 0xff, 0xff, 0xff]);
        }
        let mut digest = h.finalize();
        if r >= 3 {
            for _ in 0..50 {
                let mut h2 = Md5::new();
                h2.update(&digest[..key_len]);
                digest = h2.finalize();
            }
        }
        let file_key = digest[..key_len].to_vec();

        // Determine methods for streams and strings
        let (stream_method, string_method) = if v == 4 {
            let resolve_cf = |cf_name: &[u8]| -> CryptMethod {
                if cf_name == b"Identity" {
                    return CryptMethod::None;
                }
                let cfm = enc
                    .dict_get(b"CF")
                    .and_then(|cf| cf.dict_get(cf_name))
                    .and_then(|entry| entry.dict_get(b"CFM"))
                    .and_then(|o| o.as_name());
                match cfm {
                    Some(b"AESV2") => CryptMethod::Aes128,
                    Some(b"V2") => CryptMethod::Rc4,
                    Some(b"None") => CryptMethod::None,
                    _ => CryptMethod::Rc4,
                }
            };
            let stmf = enc
                .dict_get(b"StmF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            let strf = enc
                .dict_get(b"StrF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            (resolve_cf(stmf), resolve_cf(strf))
        } else if v == 1 || v == 2 {
            (CryptMethod::Rc4, CryptMethod::Rc4)
        } else {
            return Err(PdfError::Crypto(format!("unsupported /Encrypt /V {v}")));
        };

        Ok(Self {
            file_key,
            stream_method,
            string_method,
            encrypt_obj_num,
        })
    }

    fn derive_obj_key(&self, obj_num: u32, gen_num: u16, is_aes: bool) -> Vec<u8> {
        let mut h = Md5::new();
        h.update(&self.file_key);
        h.update(&[
            (obj_num & 0xff) as u8,
            ((obj_num >> 8) & 0xff) as u8,
            ((obj_num >> 16) & 0xff) as u8,
            (gen_num & 0xff) as u8,
            ((gen_num >> 8) & 0xff) as u8,
        ]);
        if is_aes {
            h.update(b"sAlT");
        }
        let d = h.finalize();
        let len = (self.file_key.len() + 5).min(16);
        d[..len].to_vec()
    }

    pub fn decrypt_bytes(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
        method: CryptMethod,
    ) -> Vec<u8> {
        if self.encrypt_obj_num == Some(obj_num) || data.is_empty() {
            return data.to_vec();
        }
        match method {
            CryptMethod::None => data.to_vec(),
            CryptMethod::Rc4 => {
                let key = self.derive_obj_key(obj_num, gen_num, false);
                rc4_apply(&key, data)
            }
            CryptMethod::Aes128 => {
                let key = self.derive_obj_key(obj_num, gen_num, true);
                aes128_cbc_decrypt(&key, data)
            }
        }
    }

    pub fn decrypt_obj(&self, obj: &mut PdfObj, obj_num: u32, gen_num: u16) {
        if self.encrypt_obj_num == Some(obj_num) || self.string_method == CryptMethod::None {
            return;
        }
        match obj {
            PdfObj::Str(s) => {
                *s = self.decrypt_bytes(s, obj_num, gen_num, self.string_method);
            }
            PdfObj::Array(arr) => {
                for item in arr.iter_mut() {
                    self.decrypt_obj(item, obj_num, gen_num);
                }
            }
            PdfObj::Dict(entries) => {
                for (_, v) in entries.iter_mut() {
                    self.decrypt_obj(v, obj_num, gen_num);
                }
            }
            PdfObj::Stream(st) => {
                for (_, v) in st.dict.iter_mut() {
                    self.decrypt_obj(v, obj_num, gen_num);
                }
            }
            _ => {}
        }
    }
}

// -----------------------------------------------------------------------------
// Pure-Rust MD5 (RFC 1321)
// -----------------------------------------------------------------------------

struct Md5 {
    state: [u32; 4],
    count: u64,
    buf: [u8; 64],
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            count: 0,
            buf: [0u8; 64],
        }
    }

    fn update(&mut self, input: &[u8]) {
        let mut idx = (self.count % 64) as usize;
        self.count += input.len() as u64;
        let mut pos = 0;
        if idx > 0 {
            let take = (64 - idx).min(input.len());
            self.buf[idx..idx + take].copy_from_slice(&input[..take]);
            idx += take;
            pos += take;
            if idx == 64 {
                let block = self.buf;
                self.compress(&block);
            }
        }
        while pos + 64 <= input.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[pos..pos + 64]);
            self.compress(&block);
            pos += 64;
        }
        if pos < input.len() {
            let rem = input.len() - pos;
            self.buf[..rem].copy_from_slice(&input[pos..]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.count * 8;
        let idx = (self.count % 64) as usize;
        let pad_len = if idx < 56 { 56 - idx } else { 120 - idx };
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        self.update(&pad[..pad_len]);
        self.update(&bit_len.to_le_bytes());

        let mut out = [0u8; 16];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20,
            5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
            0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
            0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
            0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
            0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
            0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
            0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
            0xeb86d391,
        ];

        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }

        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

// -----------------------------------------------------------------------------
// Pure-Rust RC4
// -----------------------------------------------------------------------------

fn rc4_apply(key: &[u8], data: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    let mut s = [0u8; 256];
    for i in 0..256 {
        s[i] = i as u8;
    }
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0u8;
    let mut j = 0u8;
    for &b in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        let k = s[s[i as usize].wrapping_add(s[j as usize]) as usize];
        out.push(b ^ k);
    }
    out
}

// -----------------------------------------------------------------------------
// Pure-Rust AES-128 CBC Decrypt (FIPS 197)
// -----------------------------------------------------------------------------

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

#[inline]
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

fn aes128_expand_key(key: &[u8]) -> [[u8; 16]; 11] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
    let mut w = [0u8; 176];
    let klen = key.len().min(16);
    w[..klen].copy_from_slice(&key[..klen]);
    for i in 4..44 {
        let mut t = [w[(i - 1) * 4], w[(i - 1) * 4 + 1], w[(i - 1) * 4 + 2], w[(i - 1) * 4 + 3]];
        if i % 4 == 0 {
            t.rotate_left(1);
            for b in &mut t {
                *b = SBOX[*b as usize];
            }
            t[0] ^= RCON[i / 4 - 1];
        }
        for j in 0..4 {
            w[i * 4 + j] = w[(i - 4) * 4 + j] ^ t[j];
        }
    }
    let mut rk = [[0u8; 16]; 11];
    for r in 0..11 {
        rk[r].copy_from_slice(&w[r * 16..(r + 1) * 16]);
    }
    rk
}

fn aes128_decrypt_block(rk: &[[u8; 16]; 11], input: &[u8; 16]) -> [u8; 16] {
    let mut s = *input;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    for round in (0..10).rev() {
        // InvShiftRows (column-major: index = col*4 + row)
        let t = s;
        // row 1 shift right by 1
        s[1] = t[13];
        s[5] = t[1];
        s[9] = t[5];
        s[13] = t[9];
        // row 2 shift right by 2
        s[2] = t[10];
        s[6] = t[14];
        s[10] = t[2];
        s[14] = t[6];
        // row 3 shift right by 3 (= left by 1)
        s[3] = t[7];
        s[7] = t[11];
        s[11] = t[15];
        s[15] = t[3];

        // InvSubBytes
        for b in &mut s {
            *b = INV_SBOX[*b as usize];
        }

        // AddRoundKey
        for i in 0..16 {
            s[i] ^= rk[round][i];
        }

        // InvMixColumns (except round 0)
        if round > 0 {
            for col in 0..4 {
                let i = col * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                s[i] = gmul(a0, 14) ^ gmul(a1, 11) ^ gmul(a2, 13) ^ gmul(a3, 9);
                s[i + 1] = gmul(a0, 9) ^ gmul(a1, 14) ^ gmul(a2, 11) ^ gmul(a3, 13);
                s[i + 2] = gmul(a0, 13) ^ gmul(a1, 9) ^ gmul(a2, 14) ^ gmul(a3, 11);
                s[i + 3] = gmul(a0, 11) ^ gmul(a1, 13) ^ gmul(a2, 9) ^ gmul(a3, 14);
            }
        }
    }
    s
}

fn aes128_cbc_decrypt(key: &[u8], data: &[u8]) -> Vec<u8> {
    if data.len() < 32 {
        return Vec::new();
    }
    let rk = aes128_expand_key(key);
    let mut prev = [0u8; 16];
    prev.copy_from_slice(&data[..16]);
    let ct = &data[16..];
    let nblocks = ct.len() / 16;
    let mut out = Vec::with_capacity(nblocks * 16);
    for b in 0..nblocks {
        let mut blk = [0u8; 16];
        blk.copy_from_slice(&ct[b * 16..(b + 1) * 16]);
        let dec = aes128_decrypt_block(&rk, &blk);
        for i in 0..16 {
            out.push(dec[i] ^ prev[i]);
        }
        prev = blk;
    }
    // Strip PKCS#7 padding if valid
    if let Some(&pad) = out.last() {
        let p = pad as usize;
        if p >= 1 && p <= 16 && p <= out.len() && out[out.len() - p..].iter().all(|&x| x == pad) {
            out.truncate(out.len() - p);
        }
    }
    out
}
