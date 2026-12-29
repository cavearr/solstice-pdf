// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod ascii;
pub mod ccitt;
pub mod flate;
pub mod jbig2;
pub mod jpeg;
pub mod jpx;
pub mod lzw;

use crate::error::{PdfError, Result};
use crate::pdf::object::PdfObj;

/// Default maximum decoded stream size (512 MB; overridden higher/streaming for known huge images).
pub const DEFAULT_MAX_STREAM_OUT: usize = 512 * 1024 * 1024;

pub fn decode_filters(
    raw: &[u8],
    filter_obj: Option<&PdfObj>,
    parms_obj: Option<&PdfObj>,
    max_out: usize,
) -> Result<Vec<u8>> {
    let Some(fobj) = filter_obj else {
        return Ok(raw.to_vec());
    };

    let filters: Vec<&[u8]> = match fobj {
        PdfObj::Name(n) => vec![n.as_slice()],
        PdfObj::Array(arr) => arr.iter().filter_map(|o| o.as_name()).collect(),
        PdfObj::Null => return Ok(raw.to_vec()),
        _ => return Err(PdfError::Syntax("invalid /Filter object".into())),
    };

    if filters.is_empty() {
        return Ok(raw.to_vec());
    }
    if filters.len() > 8 {
        return Err(PdfError::Limit("filter chain exceeds maximum depth of 8".into()));
    }

    let parms_list: Vec<Option<&PdfObj>> = match parms_obj {
        Some(PdfObj::Array(arr)) => arr.iter().map(Some).collect(),
        Some(d @ PdfObj::Dict(_)) => vec![Some(d)],
        _ => vec![None; filters.len()],
    };

    // Cap intermediate stages of multi-filter pipelines at 256 MB so consecutive decompression
    // stages cannot hold multiple multi-GB buffers (`poc_contents_dos_filtros`), while honoring
    // the caller's `max_out` on the final stage (e.g., `[/ASCII85Decode /FlateDecode]` on large pages).
    let mut buf: Vec<u8> = Vec::new();
    for (idx, &fname) in filters.iter().enumerate() {
        let prev = std::mem::take(&mut buf);
        let inp: &[u8] = if idx == 0 { raw } else { &prev };
        let parms = parms_list.get(idx).copied().flatten();
        let stage_max = if idx + 1 < filters.len() {
            max_out.min(256 * 1024 * 1024)
        } else {
            max_out
        };
        buf = decode_one(inp, fname, parms, stage_max)?;
    }
    Ok(buf)
}

fn decode_one(
    input: &[u8],
    name: &[u8],
    parms: Option<&PdfObj>,
    max_out: usize,
) -> Result<Vec<u8>> {
    match name {
        b"FlateDecode" | b"Fl" => {
            #[cfg(feature = "trace")]
            let _trace_inf = crate::trace::Phase::new("flate: inflate");
            let decoded = flate::inflate_zlib(input, max_out)?;
            #[cfg(feature = "trace")]
            drop(_trace_inf);
            #[cfg(feature = "trace")]
            let _trace_pred = crate::trace::Phase::new("flate: predictor");
            apply_parms_predictor(decoded, parms, max_out)
        }
        b"ASCIIHexDecode" | b"AHx" => ascii::decode_ascii_hex(input, max_out),
        b"ASCII85Decode" | b"A85" => ascii::decode_ascii85(input, max_out),
        b"RunLengthDecode" | b"RL" => ascii::decode_rle(input, max_out),
        b"LZWDecode" | b"LZW" => {
            let early = parms
                .and_then(|p| p.dict_get(b"EarlyChange"))
                .and_then(|o| o.as_i64())
                .map(|v| v != 0)
                .unwrap_or(true);
            let decoded = lzw::decode_lzw(input, early, max_out)?;
            apply_parms_predictor(decoded, parms, max_out)
        }
        b"CCITTFaxDecode" | b"CCF" => {
            let k = parms
                .and_then(|p| p.dict_get(b"K"))
                .and_then(|o| o.as_i64())
                .unwrap_or(0);
            let columns = parms
                .and_then(|p| p.dict_get(b"Columns"))
                .and_then(|o| o.as_i64())
                .unwrap_or(1728)
                .max(0) as usize;
            let rows = parms
                .and_then(|p| p.dict_get(b"Rows"))
                .and_then(|o| o.as_i64())
                .unwrap_or(0)
                .max(0) as usize;
            let black_is_1 = parms
                .and_then(|p| p.dict_get(b"BlackIs1"))
                .and_then(|o| o.as_bool())
                .unwrap_or(false);
            let encoded_byte_align = parms
                .and_then(|p| p.dict_get(b"EncodedByteAlign"))
                .and_then(|o| o.as_bool())
                .unwrap_or(false);
            let end_of_line = parms
                .and_then(|p| p.dict_get(b"EndOfLine"))
                .and_then(|o| o.as_bool())
                .unwrap_or(false);
            let end_of_block = parms
                .and_then(|p| p.dict_get(b"EndOfBlock"))
                .and_then(|o| o.as_bool())
                .unwrap_or(true);
            ccitt::decode_ccitt(
                input,
                ccitt::CcittParams {
                    k,
                    columns,
                    rows,
                    black_is_1,
                    encoded_byte_align,
                    end_of_line,
                    end_of_block,
                },
                max_out,
            )
        }
        b"DCTDecode" | b"DCT" => {
            let color_transform = parms
                .and_then(|p| p.dict_get(b"ColorTransform"))
                .and_then(|o| o.as_i64());
            jpeg::decode_jpeg_with_parms(input, color_transform, max_out)
        }
        b"JBIG2Decode" => {
            let globals = parms
                .and_then(|p| p.dict_get(b"__JBIG2GlobalsBytes"))
                .and_then(|o| o.as_str());
            jbig2::decode_jbig2(input, globals, max_out)
        }
        b"JPXDecode" => jpx::decode_jpx(input, max_out),
        b"Crypt" => {
            let cf_name = parms
                .and_then(|p| p.dict_get(b"Name"))
                .and_then(|o| o.as_name());
            if cf_name.is_none() || cf_name == Some(b"Identity") || cf_name == Some(b"StdCF") {
                if input.len() > max_out {
                    return Err(PdfError::Limit("crypt filter output exceeds limit".into()));
                }
                Ok(input.to_vec())
            } else {
                Err(PdfError::Unsupported(format!(
                    "filter /Crypt with unknown handler /{}",
                    String::from_utf8_lossy(cf_name.unwrap_or(b""))
                )))
            }
        }
        _ => Err(PdfError::Unsupported(format!(
            "filter /{}",
            String::from_utf8_lossy(name)
        ))),
    }
}

fn apply_parms_predictor(data: Vec<u8>, parms: Option<&PdfObj>, max_out: usize) -> Result<Vec<u8>> {
    let Some(p) = parms else {
        return Ok(data);
    };
    let predictor = p
        .dict_get(b"Predictor")
        .and_then(|o| o.as_i64())
        .unwrap_or(1);
    if predictor <= 1 {
        return Ok(data);
    }
    let colors = p
        .dict_get(b"Colors")
        .and_then(|o| o.as_i64())
        .unwrap_or(1)
        .clamp(1, 64) as usize;
    let bpc = p
        .dict_get(b"BitsPerComponent")
        .and_then(|o| o.as_i64())
        .unwrap_or(8)
        .clamp(1, 16) as usize;
    let columns = p
        .dict_get(b"Columns")
        .and_then(|o| o.as_i64())
        .unwrap_or(1)
        .clamp(1, 10_000_000) as usize;
    let bits_per_pixel = colors
        .checked_mul(bpc)
        .ok_or_else(|| PdfError::Limit("predictor overflow".into()))?;
    let row_bits = columns
        .checked_mul(bits_per_pixel)
        .ok_or_else(|| PdfError::Limit("predictor row overflow".into()))?;
    let row_bytes = (row_bits + 7) / 8;
    if row_bytes > max_out {
        return Err(PdfError::Limit("predictor row exceeds output limit".into()));
    }
    flate::apply_predictor(data, predictor, colors, bpc, columns)
}
