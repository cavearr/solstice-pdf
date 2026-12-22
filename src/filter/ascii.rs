// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};

/// ASCIIHexDecode (ISO 32000 §7.4.2).
pub fn decode_ascii_hex(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 2).min(max_out));
    let mut hi: Option<u8> = None;
    for &b in input {
        if b == b'>' {
            break;
        }
        let nib = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00 => continue,
            _ => continue,
        };
        if let Some(h) = hi.take() {
            if out.len() >= max_out {
                return Err(PdfError::Limit("asciihex: output limit exceeded".into()));
            }
            out.push((h << 4) | nib);
        } else {
            hi = Some(nib);
        }
    }
    if let Some(h) = hi {
        if out.len() < max_out {
            out.push(h << 4);
        }
    }
    Ok(out)
}

/// ASCII85Decode (ISO 32000 §7.4.3).
pub fn decode_ascii85(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len().min(max_out));
    let mut group = [0u32; 5];
    let mut count = 0usize;
    let mut i = 0usize;

    while i < input.len() {
        let b = input[i];
        i += 1;
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
            continue;
        }
        if b == b'~' {
            // Expect '>' EOD marker
            break;
        }
        if b == b'z' && count == 0 {
            if out.len().saturating_add(4) > max_out {
                return Err(PdfError::Limit("ascii85: output limit exceeded".into()));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            return Err(PdfError::Syntax("ascii85: invalid character".into()));
        }
        group[count] = (b - b'!') as u32;
        count += 1;
        if count == 5 {
            let mut val = 0u64;
            for &g in &group {
                val = val * 85 + g as u64;
            }
            if val > u32::MAX as u64 {
                return Err(PdfError::Syntax("ascii85: 32-bit overflow".into()));
            }
            if out.len().saturating_add(4) > max_out {
                return Err(PdfError::Limit("ascii85: output limit exceeded".into()));
            }
            out.extend_from_slice(&(val as u32).to_be_bytes());
            count = 0;
        }
    }

    if count >= 2 {
        for j in count..5 {
            group[j] = 84; // pad with 'u'
        }
        let mut val = 0u64;
        for &g in &group {
            val = val * 85 + g as u64;
        }
        if val > u32::MAX as u64 {
            return Err(PdfError::Syntax("ascii85: tail overflow".into()));
        }
        let bytes = (val as u32).to_be_bytes();
        let take = count - 1;
        if out.len().saturating_add(take) > max_out {
            return Err(PdfError::Limit("ascii85: output limit exceeded".into()));
        }
        out.extend_from_slice(&bytes[..take]);
    }
    Ok(out)
}

/// RunLengthDecode (ISO 32000 §7.4.5).
pub fn decode_rle(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len().min(max_out));
    let mut i = 0usize;
    while i < input.len() {
        let len = input[i];
        i += 1;
        if len == 128 {
            break; // EOD
        } else if len < 128 {
            let count = len as usize + 1;
            if i + count > input.len() {
                let avail = input.len() - i;
                if out.len().saturating_add(avail) > max_out {
                    return Err(PdfError::Limit("rle: output limit exceeded".into()));
                }
                out.extend_from_slice(&input[i..]);
                break;
            }
            if out.len().saturating_add(count) > max_out {
                return Err(PdfError::Limit("rle: output limit exceeded".into()));
            }
            out.extend_from_slice(&input[i..i + count]);
            i += count;
        } else {
            let count = 257usize - len as usize;
            if i >= input.len() {
                break;
            }
            let b = input[i];
            i += 1;
            if out.len().saturating_add(count) > max_out {
                return Err(PdfError::Limit("rle: output limit exceeded".into()));
            }
            out.resize(out.len() + count, b);
        }
    }
    Ok(out)
}
