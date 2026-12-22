// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};

/// LZWDecode (ISO 32000 §7.4.4), MSB-first, supporting EarlyChange 0 or 1.
pub fn decode_lzw(input: &[u8], early_change: bool, max_out: usize) -> Result<Vec<u8>> {
    const CLEAR_CODE: u16 = 256;
    const EOD_CODE: u16 = 257;
    const MAX_TABLE: usize = 4096;

    // Prefix + suffix table (zero per-entry heap allocation)
    let mut prefix = vec![0u16; MAX_TABLE];
    let mut suffix = vec![0u8; MAX_TABLE];
    let mut first_byte = vec![0u8; MAX_TABLE];
    for i in 0..256u16 {
        suffix[i as usize] = i as u8;
        first_byte[i as usize] = i as u8;
    }

    let mut next_code: usize = 258;
    let mut code_bits: u32 = 9;
    let mut prev_code: Option<u16> = None;

    let mut bit_buf: u64 = 0;
    let mut bits_in: u32 = 0;
    let mut pos: usize = 0;

    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(max_out).min(1 << 20));
    let mut stack = Vec::with_capacity(4096);

    let read_code = |pos: &mut usize, bit_buf: &mut u64, bits_in: &mut u32, n: u32| -> Option<u16> {
        while *bits_in < n && *pos < input.len() {
            *bit_buf = (*bit_buf << 8) | (input[*pos] as u64);
            *bits_in += 8;
            *pos += 1;
        }
        if *bits_in < n {
            return None;
        }
        *bits_in -= n;
        let mask = (1u64 << n) - 1;
        Some(((*bit_buf >> *bits_in) & mask) as u16)
    };

    let early = if early_change { 1usize } else { 0usize };

    while let Some(code) = read_code(&mut pos, &mut bit_buf, &mut bits_in, code_bits) {
        if code == EOD_CODE {
            break;
        }
        if code == CLEAR_CODE {
            next_code = 258;
            code_bits = 9;
            prev_code = None;
            continue;
        }

        let code_u = code as usize;
        if code_u > next_code || code_u >= MAX_TABLE {
            return Err(PdfError::Syntax("lzw: invalid code".into()));
        }

        stack.clear();
        let entry_first: u8;
        if code_u == next_code {
            let pc = prev_code.ok_or_else(|| PdfError::Syntax("lzw: kwkwk without prev".into()))?;
            let fb = first_byte[pc as usize];
            entry_first = fb;
            stack.push(fb);
            let mut cur = pc as usize;
            while cur >= 258 {
                stack.push(suffix[cur]);
                cur = prefix[cur] as usize;
                if stack.len() > MAX_TABLE {
                    return Err(PdfError::Syntax("lzw: cycle in table".into()));
                }
            }
            stack.push(cur as u8);
        } else {
            entry_first = first_byte[code_u];
            let mut cur = code_u;
            while cur >= 258 {
                stack.push(suffix[cur]);
                cur = prefix[cur] as usize;
                if stack.len() > MAX_TABLE {
                    return Err(PdfError::Syntax("lzw: cycle in table".into()));
                }
            }
            stack.push(cur as u8);
        }

        if out.len().saturating_add(stack.len()) > max_out {
            return Err(PdfError::Limit("lzw: output limit exceeded".into()));
        }
        for &b in stack.iter().rev() {
            out.push(b);
        }

        if let Some(pc) = prev_code {
            if next_code < MAX_TABLE {
                prefix[next_code] = pc;
                suffix[next_code] = entry_first;
                first_byte[next_code] = first_byte[pc as usize];
                next_code += 1;
                if next_code + early >= (1usize << code_bits) && code_bits < 12 {
                    code_bits += 1;
                }
            }
        }
        prev_code = Some(code);
    }

    Ok(out)
}
