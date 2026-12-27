// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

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
    Aes256,
}

#[derive(Debug, Clone)]
pub struct SecurityHandler {
    pub file_key: Vec<u8>,
    pub stream_method: CryptMethod,
    pub string_method: CryptMethod,
    pub encrypt_obj_num: Option<u32>,
    /// Named crypt filters from `/Encrypt /CF` (for explicit per-stream `/Filter /Crypt`, `A2-MEDIO-22`).
    pub cf_methods: HashMap<Vec<u8>, CryptMethod>,
}

impl SecurityHandler {
    pub fn from_encrypt_dict(
        enc: &PdfObj,
        file_id_0: &[u8],
        encrypt_obj_num: Option<u32>,
    ) -> Result<Self> {
        let v = enc.dict_get(b"V").and_then(|o| o.as_i64()).unwrap_or(0);
        let r = enc.dict_get(b"R").and_then(|o| o.as_i64()).unwrap_or(2);

        // ISO 32000-2 §7.6.4.3.3 Algorithm 2.A: AES-256 (/V 5, /R 5 or /R 6)
        // Authenticate empty password against /U (user) first, then /O (owner) if /U doesn't match.
        if v == 5 {
            let u_entry = enc
                .dict_get(b"U")
                .and_then(|o| o.as_str())
                .ok_or_else(|| PdfError::Crypto("missing /U in /V 5 /Encrypt".into()))?;
            let ue_entry = enc
                .dict_get(b"UE")
                .and_then(|o| o.as_str())
                .ok_or_else(|| PdfError::Crypto("missing /UE in /V 5 /Encrypt".into()))?;
            if u_entry.len() < 48 || ue_entry.len() < 32 {
                return Err(PdfError::Crypto("truncated /U or /UE in /V 5".into()));
            }
            let hash_v5 = |salt: &[u8], u_data: &[u8]| -> [u8; 32] {
                if r == 5 {
                    let mut buf = Vec::with_capacity(salt.len() + u_data.len());
                    buf.extend_from_slice(salt);
                    buf.extend_from_slice(u_data);
                    sha256(&buf)
                } else {
                    hash_r6_algo_2b(b"", salt, u_data)
                }
            };
            let user_ok = hash_v5(&u_entry[32..40], b"") == u_entry[..32];
            let file_key = if user_ok {
                let intermediate_key = hash_v5(&u_entry[40..48], b"");
                aes256_cbc_decrypt_no_pad(&intermediate_key, &[0u8; 16], &ue_entry[..32])
            } else if let (Some(o_entry), Some(oe_entry)) = (
                enc.dict_get(b"O").and_then(|o| o.as_str()),
                enc.dict_get(b"OE").and_then(|o| o.as_str()),
            ) {
                if o_entry.len() >= 48
                    && oe_entry.len() >= 32
                    && hash_v5(&o_entry[32..40], &u_entry[..48]) == o_entry[..32]
                {
                    let intermediate_key = hash_v5(&o_entry[40..48], &u_entry[..48]);
                    aes256_cbc_decrypt_no_pad(&intermediate_key, &[0u8; 16], &oe_entry[..32])
                } else {
                    let intermediate_key = hash_v5(&u_entry[40..48], b"");
                    aes256_cbc_decrypt_no_pad(&intermediate_key, &[0u8; 16], &ue_entry[..32])
                }
            } else {
                let intermediate_key = hash_v5(&u_entry[40..48], b"");
                aes256_cbc_decrypt_no_pad(&intermediate_key, &[0u8; 16], &ue_entry[..32])
            };
            let mut cf_methods = HashMap::new();
            cf_methods.insert(b"Identity".to_vec(), CryptMethod::None);
            if let Some(cf_entries) = enc.dict_get(b"CF").and_then(|o| o.as_dict()) {
                for (name, entry) in cf_entries {
                    let m = match entry.dict_get(b"CFM").and_then(|o| o.as_name()) {
                        Some(b"AESV3") => CryptMethod::Aes256,
                        Some(b"AESV2") => CryptMethod::Aes128,
                        Some(b"V2") => CryptMethod::Rc4,
                        Some(b"None") => CryptMethod::None,
                        _ => CryptMethod::Aes256,
                    };
                    cf_methods.insert(name.clone(), m);
                }
            }
            // ISO 32000-2 Table 20 (`A2-MEDIO-22`): default `/StmF` and `/StrF` is `/Identity`!
            let stmf = enc
                .dict_get(b"StmF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            let strf = enc
                .dict_get(b"StrF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            return Ok(Self {
                file_key,
                stream_method: cf_methods.get(stmf).copied().unwrap_or(CryptMethod::None),
                string_method: cf_methods.get(strf).copied().unwrap_or(CryptMethod::None),
                encrypt_obj_num,
                cf_methods,
            });
        }

        // ISO 32000-1 Table 20 (`A2-MEDIO-23`): default `/Length` for `/V 1` and `/V 2` is 40 bits!
        let key_bits = enc
            .dict_get(b"Length")
            .and_then(|o| o.as_i64())
            .unwrap_or(if v <= 2 { 40 } else { 128 });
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

        let mut cf_methods = HashMap::new();
        cf_methods.insert(b"Identity".to_vec(), CryptMethod::None);
        if let Some(cf_entries) = enc.dict_get(b"CF").and_then(|o| o.as_dict()) {
            for (name, entry) in cf_entries {
                let m = match entry.dict_get(b"CFM").and_then(|o| o.as_name()) {
                    Some(b"AESV3") => CryptMethod::Aes256,
                    Some(b"AESV2") => CryptMethod::Aes128,
                    Some(b"V2") => CryptMethod::Rc4,
                    Some(b"None") => CryptMethod::None,
                    _ => CryptMethod::Rc4,
                };
                cf_methods.insert(name.clone(), m);
            }
        }

        // Determine methods for streams and strings
        let (stream_method, string_method) = if v == 4 {
            let stmf = enc
                .dict_get(b"StmF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            let strf = enc
                .dict_get(b"StrF")
                .and_then(|o| o.as_name())
                .unwrap_or(b"Identity");
            (
                cf_methods.get(stmf).copied().unwrap_or(CryptMethod::None),
                cf_methods.get(strf).copied().unwrap_or(CryptMethod::None),
            )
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
            cf_methods,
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
            CryptMethod::Aes256 => aes256_cbc_decrypt(&self.file_key, data),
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

// -----------------------------------------------------------------------------
// Pure-Rust AES-128-CBC Encrypt, AES-256-CBC Decrypt, and SHA-256/384/512
// (ISO 32000-2 §7.6.4.3.3 Algorithm 2.A / 2.B for PDF /Encrypt /V 5, R=5 & R=6)
// -----------------------------------------------------------------------------

fn aes128_encrypt_block(rk: &[[u8; 16]; 11], input: &[u8; 16]) -> [u8; 16] {
    let mut s = *input;
    for i in 0..16 {
        s[i] ^= rk[0][i];
    }
    for round in 1..=10 {
        for b in &mut s {
            *b = SBOX[*b as usize];
        }
        let t = s;
        s[1] = t[5]; s[5] = t[9]; s[9] = t[13]; s[13] = t[1];
        s[2] = t[10]; s[6] = t[14]; s[10] = t[2]; s[14] = t[6];
        s[3] = t[15]; s[7] = t[3]; s[11] = t[7]; s[15] = t[11];
        if round < 10 {
            for col in 0..4 {
                let i = col * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                s[i] = gmul(a0, 2) ^ gmul(a1, 3) ^ a2 ^ a3;
                s[i + 1] = a0 ^ gmul(a1, 2) ^ gmul(a2, 3) ^ a3;
                s[i + 2] = a0 ^ a1 ^ gmul(a2, 2) ^ gmul(a3, 3);
                s[i + 3] = gmul(a0, 3) ^ a1 ^ a2 ^ gmul(a3, 2);
            }
        }
        for i in 0..16 {
            s[i] ^= rk[round][i];
        }
    }
    s
}

fn aes128_cbc_encrypt_no_pad(key: &[u8], iv: &[u8], data: &[u8]) -> Vec<u8> {
    let rk = aes128_expand_key(key);
    let mut prev = [0u8; 16];
    prev.copy_from_slice(&iv[..16]);
    let nblocks = data.len() / 16;
    let mut out = Vec::with_capacity(nblocks * 16);
    for b in 0..nblocks {
        let mut blk = [0u8; 16];
        for i in 0..16 {
            blk[i] = data[b * 16 + i] ^ prev[i];
        }
        let enc = aes128_encrypt_block(&rk, &blk);
        out.extend_from_slice(&enc);
        prev = enc;
    }
    out
}

fn aes256_expand_key(key: &[u8]) -> [[u8; 16]; 15] {
    const RCON: [u8; 7] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40];
    let mut w = [0u8; 240];
    let klen = key.len().min(32);
    w[..klen].copy_from_slice(&key[..klen]);
    for i in 8..60 {
        let mut t = [
            w[(i - 1) * 4],
            w[(i - 1) * 4 + 1],
            w[(i - 1) * 4 + 2],
            w[(i - 1) * 4 + 3],
        ];
        if i % 8 == 0 {
            t.rotate_left(1);
            for b in &mut t {
                *b = SBOX[*b as usize];
            }
            t[0] ^= RCON[i / 8 - 1];
        } else if i % 8 == 4 {
            for b in &mut t {
                *b = SBOX[*b as usize];
            }
        }
        for j in 0..4 {
            w[i * 4 + j] = w[(i - 8) * 4 + j] ^ t[j];
        }
    }
    let mut rk = [[0u8; 16]; 15];
    for r in 0..15 {
        rk[r].copy_from_slice(&w[r * 16..(r + 1) * 16]);
    }
    rk
}

fn aes256_decrypt_block(rk: &[[u8; 16]; 15], input: &[u8; 16]) -> [u8; 16] {
    let mut s = *input;
    for i in 0..16 {
        s[i] ^= rk[14][i];
    }
    for round in (0..14).rev() {
        let t = s;
        s[1] = t[13]; s[5] = t[1]; s[9] = t[5]; s[13] = t[9];
        s[2] = t[10]; s[6] = t[14]; s[10] = t[2]; s[14] = t[6];
        s[3] = t[7]; s[7] = t[11]; s[11] = t[15]; s[15] = t[3];
        for b in &mut s {
            *b = INV_SBOX[*b as usize];
        }
        for i in 0..16 {
            s[i] ^= rk[round][i];
        }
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

fn aes256_cbc_decrypt_no_pad(key: &[u8], iv: &[u8; 16], ct: &[u8]) -> Vec<u8> {
    let rk = aes256_expand_key(key);
    let mut prev = *iv;
    let nblocks = ct.len() / 16;
    let mut out = Vec::with_capacity(nblocks * 16);
    for b in 0..nblocks {
        let mut blk = [0u8; 16];
        blk.copy_from_slice(&ct[b * 16..(b + 1) * 16]);
        let dec = aes256_decrypt_block(&rk, &blk);
        for i in 0..16 {
            out.push(dec[i] ^ prev[i]);
        }
        prev = blk;
    }
    out
}

fn aes256_cbc_decrypt(key: &[u8], data: &[u8]) -> Vec<u8> {
    if data.len() < 32 {
        return Vec::new();
    }
    let mut iv = [0u8; 16];
    iv.copy_from_slice(&data[..16]);
    let mut out = aes256_cbc_decrypt_no_pad(key, &iv, &data[16..]);
    if let Some(&pad) = out.last() {
        let p = pad as usize;
        if p >= 1 && p <= 16 && p <= out.len() && out[out.len() - p..].iter().all(|&x| x == pad) {
            out.truncate(out.len() - p);
        }
    }
    out
}

fn sha256(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (msg.len() as u64) * 8;
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, &v) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn sha512_core(msg: &[u8], init: [u64; 8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
        0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
        0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
        0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
        0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
        0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
        0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
        0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
        0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
        0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
        0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
        0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
        0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
        0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
    ];
    let mut h = init;
    let bit_len = (msg.len() as u128) * 8;
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while (padded.len() % 128) != 112 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                chunk[i * 8], chunk[i * 8 + 1], chunk[i * 8 + 2], chunk[i * 8 + 3],
                chunk[i * 8 + 4], chunk[i * 8 + 5], chunk[i * 8 + 6], chunk[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 64];
    for (i, &v) in h.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn sha384(msg: &[u8]) -> [u8; 48] {
    let full = sha512_core(
        msg,
        [
            0xcbbb9d5dc1059ed8, 0x629a292a367cd507, 0x9159015a3070dd17, 0x152fecd8f70e5939,
            0x67332667ffc00b31, 0x8eb44a8768581511, 0xdb0c2e0d64f98fa7, 0x47b5481dbefa4fa4,
        ],
    );
    let mut out = [0u8; 48];
    out.copy_from_slice(&full[..48]);
    out
}

fn sha512(msg: &[u8]) -> [u8; 64] {
    sha512_core(
        msg,
        [
            0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
            0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
        ],
    )
}

/// ISO 32000-2 §7.6.4.3.4 Algorithm 2.B key derivation hash for PDF R=6 (AES-256).
fn hash_r6_algo_2b(password: &[u8], salt: &[u8], u_data: &[u8]) -> [u8; 32] {
    let mut init = Vec::with_capacity(password.len() + salt.len() + u_data.len());
    init.extend_from_slice(password);
    init.extend_from_slice(salt);
    init.extend_from_slice(u_data);
    let mut k = sha256(&init).to_vec();

    let mut round = 0usize;
    loop {
        let mut k1 = Vec::with_capacity(64 * (password.len() + k.len() + u_data.len()));
        for _ in 0..64 {
            k1.extend_from_slice(password);
            k1.extend_from_slice(&k);
            k1.extend_from_slice(u_data);
        }
        let e = aes128_cbc_encrypt_no_pad(&k[..16], &k[16..32], &k1);
        let rem = e[..16].iter().map(|&b| b as u32).sum::<u32>() % 3;
        k = match rem {
            0 => sha256(&e).to_vec(),
            1 => sha384(&e).to_vec(),
            _ => sha512(&e).to_vec(),
        };
        round += 1;
        let last = *e.last().unwrap_or(&0) as usize;
        // ISO 32000-2 §7.6.4.3.4 Algorithm 2.B: stop after round >= 64 when E[last] <= round - 32.
        if round >= 64 && last <= round - 32 {
            break;
        }
        if round >= 512 {
            break;
        }
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&k[..32]);
    out
}
