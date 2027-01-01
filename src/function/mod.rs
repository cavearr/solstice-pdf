// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod metal;
pub mod ps4_compiler;

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{PdfError, Result};
use crate::pdf::doc::Document;
use crate::pdf::lexer::{is_whitespace, parse_f64_pdf};
use crate::pdf::object::PdfObj;

/// Total clamp that never panics when `a > b` or `x` is `NaN` (protects against inverted
/// `/Domain`, `/Range`, `/Lab` intervals while preserving `(a, b)` for interpolation!).
#[inline(always)]
pub fn clamp_unordered(x: f64, a: f64, b: f64) -> f64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if x.is_nan() {
        lo
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// PDF Functions (ISO 32000 §7.10): Type 0 (Sampled), Type 2 (Exponential),
/// Type 3 (Stitching), Type 4 (PostScript Calculator).
/// Heavy payloads are `Arc`-wrapped so DAG sharing (`Stitching`) and `GraphicsState::clone` are O(1).

#[derive(Debug, Clone)]
pub enum PdfFunction {
    Identity,
    Sampled {
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        size: Vec<usize>,
        bps: usize,
        order: u8,
        encode: Vec<(f64, f64)>,
        decode: Vec<(f64, f64)>,
        samples: Arc<[u8]>,
    },
    Exponential {
        domain: (f64, f64),
        range: Option<Vec<(f64, f64)>>,
        c0: Vec<f64>,
        c1: Vec<f64>,
        n: f64,
    },
    Stitching {
        domain: (f64, f64),
        range: Option<Vec<(f64, f64)>>,
        functions: Arc<[PdfFunction]>,
        bounds: Vec<f64>,
        bounds_sorted: bool,
        encode: Vec<(f64, f64)>,
    },
    PostScript {
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        ops: Arc<[PsOp]>,
    },
}

#[derive(Debug, Clone)]
pub enum PsOp {
    Push(f64),
    PushBool(bool),
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
    /// Jump forward to `target` if top-of-stack is false (0.0).
    JumpIfFalse(usize),
    /// Unconditional jump forward to `target`.
    Jump(usize),
}

impl PdfFunction {
    /// Expected number of inputs (`Domain.len() / 2`), or `None` for `Identity`.
    pub fn input_dim(&self) -> Option<usize> {
        match self {
            PdfFunction::Identity => None,
            PdfFunction::Sampled { domain, .. } => Some(domain.len()),
            PdfFunction::Exponential { .. } | PdfFunction::Stitching { .. } => Some(1),
            PdfFunction::PostScript { domain, .. } => Some(domain.len()),
        }
    }

    pub fn from_obj(doc: &Document, obj: &PdfObj) -> Result<Self> {
        let cache_num = match obj {
            PdfObj::Ref(n, _) => Some(*n),
            PdfObj::Stream(st) if st.obj_num != 0 => Some(st.obj_num),
            _ => None,
        };
        if let Some(n) = cache_num {
            if let Some(hit) = doc.get_cached_function(n) {
                return Ok(hit);
            }
        }
        let mut visiting = Vec::new();
        let mut memo: HashMap<u32, PdfFunction> = HashMap::new();
        let mut budget = 65_536usize;
        let mut byte_budget = 256 * 1024 * 1024usize;
        let start_budget = byte_budget;
        let res = Self::from_obj_depth(
            doc,
            obj,
            0,
            &mut visiting,
            &mut memo,
            &mut budget,
            &mut byte_budget,
        )?;
        if let Some(n) = cache_num {
            let used_bytes = start_budget.saturating_sub(byte_budget).max(128);
            doc.put_cached_function(n, res.clone(), used_bytes);
        }
        Ok(res)
    }

    fn from_obj_depth(
        doc: &Document,
        obj: &PdfObj,
        depth: usize,
        visiting: &mut Vec<u32>,
        memo: &mut HashMap<u32, PdfFunction>,
        budget: &mut usize,
        byte_budget: &mut usize,
    ) -> Result<Self> {
        if depth > 128 || *budget == 0 {
            return Err(PdfError::Limit("function nesting or complexity limit exceeded".into()));
        }
        *budget -= 1;
        let ref_num = match obj {
            PdfObj::Ref(n, _) => Some(*n),
            _ => None,
        };
        if let Some(n) = ref_num {
            if visiting.contains(&n) {
                return Err(PdfError::Limit("cyclic function reference".into()));
            }
            // Memoize shared DAG nodes (`Arc`-backed O(1) clone prevents `O(2^N)` OOM!)
            if let Some(cached) = memo.get(&n) {
                return Ok(cached.clone());
            }
            visiting.push(n);
        }
        let res = Self::from_obj_inner(doc, obj, depth, visiting, memo, budget, byte_budget);
        if let Some(n) = ref_num {
            visiting.pop();
            if let Ok(ref f) = res {
                if memo.len() < 65_536 {
                    memo.insert(n, f.clone());
                }
            }
        }
        res
    }

    fn from_obj_inner(
        doc: &Document,
        obj: &PdfObj,
        depth: usize,
        visiting: &mut Vec<u32>,
        memo: &mut HashMap<u32, PdfFunction>,
        budget: &mut usize,
        byte_budget: &mut usize,
    ) -> Result<Self> {
        let resolved = doc.resolve(obj)?;
        if let Some(name) = resolved.as_name() {
            if name == b"Identity" {
                return Ok(PdfFunction::Identity);
            }
        }
        let ftype = resolved
            .dict_get(b"FunctionType")
            .and_then(|o| doc.resolve(o).ok())
            .and_then(|o| o.as_i64())
            .ok_or_else(|| PdfError::Syntax("missing /FunctionType".into()))?;
        let domain = read_pairs(doc, &resolved, b"Domain")?;
        let range_opt = if resolved.dict_get(b"Range").is_some() {
            Some(read_pairs(doc, &resolved, b"Range")?)
        } else {
            None
        };

        match ftype {
            0 => {
                let st = resolved
                    .as_stream()
                    .ok_or_else(|| PdfError::Syntax("Type 0 function must be a stream".into()))?;
                let range = range_opt.unwrap_or_default();
                let size_arr = resolved
                    .dict_get(b"Size")
                    .and_then(|o| doc.resolve(o).ok())
                    .and_then(|o| o.as_array().map(|a| a.to_vec()))
                    .unwrap_or_default();
                let size: Vec<usize> = size_arr
                    .iter()
                    .map(|o| doc.resolve(o).ok().and_then(|r| r.as_i64()).unwrap_or(1).clamp(1, 16_777_216) as usize)
                    .collect();
                let bps = resolved
                    .dict_get(b"BitsPerSample")
                    .and_then(|o| doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())
                    .unwrap_or(8)
                    .clamp(1, 32) as usize;
                let order = resolved
                    .dict_get(b"Order")
                    .and_then(|o| doc.resolve(o).ok())
                    .and_then(|o| o.as_i64())
                    .unwrap_or(1)
                    .clamp(1, 3) as u8;
                let encode = if resolved.dict_get(b"Encode").is_some() {
                    read_pairs(doc, &resolved, b"Encode")?
                } else {
                    size.iter().map(|&s| (0.0, (s.saturating_sub(1)) as f64)).collect()
                };
                let decode = if resolved.dict_get(b"Decode").is_some() {
                    read_pairs(doc, &resolved, b"Decode")?
                } else {
                    range.clone()
                };
                let cap = (*byte_budget).min(32 * 1024 * 1024);
                let samples = doc.decode_stream(st, cap)?;
                *byte_budget = byte_budget.saturating_sub(samples.len());
                Ok(PdfFunction::Sampled {
                    domain,
                    range,
                    size,
                    bps,
                    order,
                    encode,
                    decode,
                    samples: Arc::from(samples),
                })
            }
            2 => {
                let c0 = read_f64_vec(doc, &resolved, b"C0").unwrap_or_else(|| vec![0.0]);
                let c1 = read_f64_vec(doc, &resolved, b"C1").unwrap_or_else(|| vec![1.0]);
                let n = resolved
                    .dict_get(b"N")
                    .and_then(|o| doc.resolve_f64(o))
                    .unwrap_or(1.0);
                let dom = domain.first().copied().unwrap_or((0.0, 1.0));
                Ok(PdfFunction::Exponential {
                    domain: dom,
                    range: range_opt,
                    c0,
                    c1,
                    n,
                })
            }
            3 => {
                let funcs_obj = resolved
                    .dict_get(b"Functions")
                    .ok_or_else(|| PdfError::Syntax("Type 3 missing /Functions".into()))?;
                let funcs_res = doc.resolve(funcs_obj)?;
                let arr = funcs_res
                    .as_array()
                    .ok_or_else(|| PdfError::Syntax("Type 3 /Functions not array".into()))?;
                let mut functions = Vec::with_capacity(arr.len().min(*budget));
                for f in arr {
                    functions.push(Self::from_obj_depth(doc, f, depth + 1, visiting, memo, budget, byte_budget)?);
                }
                let bounds = read_f64_vec(doc, &resolved, b"Bounds").unwrap_or_default();
                let bounds_sorted = bounds.windows(2).all(|w| w[0] <= w[1]);
                let encode = read_pairs(doc, &resolved, b"Encode")?;
                let dom = domain.first().copied().unwrap_or((0.0, 1.0));
                Ok(PdfFunction::Stitching {
                    domain: dom,
                    range: range_opt,
                    functions: Arc::from(functions),
                    bounds,
                    bounds_sorted,
                    encode,
                })
            }
            4 => {
                let st = resolved
                    .as_stream()
                    .ok_or_else(|| PdfError::Syntax("Type 4 function must be a stream".into()))?;
                let cap = (*byte_budget).min(64 * 1024 * 1024);
                let raw = doc.decode_stream(st, cap)?;
                *byte_budget = byte_budget.saturating_sub(raw.len());
                let ops = parse_ps4(&raw)?;
                let range = range_opt.unwrap_or_default();
                Ok(PdfFunction::PostScript { domain, range, ops: Arc::from(ops) })
            }
            _ => Err(PdfError::Unsupported(format!("FunctionType {ftype}"))),
        }
    }

    pub fn num_outputs(&self) -> usize {
        match self {
            PdfFunction::Identity => 1,
            PdfFunction::Sampled { range, .. } => range.len(),
            PdfFunction::Exponential { c0, .. } => c0.len(),
            PdfFunction::Stitching {
                range, functions, ..
            } => range
                .as_ref()
                .map(|r| r.len())
                .or_else(|| functions.first().map(|f| f.num_outputs()))
                .unwrap_or(1),
            PdfFunction::PostScript { range, .. } => range.len(),
        }
    }

    pub fn eval(&self, input: &[f64], out: &mut [f64]) -> usize {
        match self {
            PdfFunction::Identity => {
                let n = input.len().min(out.len());
                out[..n].copy_from_slice(&input[..n]);
                n
            }
            PdfFunction::Exponential {
                domain,
                range,
                c0,
                c1,
                n,
            } => {
                let x = clamp_unordered(input.first().copied().unwrap_or(0.0), domain.0, domain.1);
                let xn = x.powf(*n);
                let m = c0.len().min(c1.len()).min(out.len());
                for i in 0..m {
                    let mut v = c0[i] + xn * (c1[i] - c0[i]);
                    if !v.is_finite() {
                        // `A3-ALTO-11`: sanitize NaN/Inf (e.g. negative x with fractional N and no /Range)
                        v = 0.0;
                    }
                    if let Some(r) = range {
                        if let Some(&(lo, hi)) = r.get(i) {
                            v = clamp_unordered(v, lo, hi);
                        }
                    }
                    out[i] = v;
                }
                m
            }
            PdfFunction::Stitching {
                domain,
                range,
                functions,
                bounds,
                bounds_sorted,
                encode,
            } => {
                if functions.is_empty() {
                    return 0;
                }
                // `A3-ALTO-11` (ISO 32000-1 §7.10.4): Stitching requires `Domain_0 <= Domain_1`;
                // for inverted `/Domain [d0 d1]` (`d0 > d1`), match MuPDF/Poppler clamp `min(x, d1).max(d0) = d0`
                // without panicking, and select sub-interval in O(log N) (`costura_seis_mil`!).
                let raw_x = input.first().copied().unwrap_or(0.0);
                let x = if raw_x.is_nan() {
                    domain.0
                } else if domain.0 > domain.1 {
                    domain.0
                } else {
                    raw_x.clamp(domain.0, domain.1)
                };
                let idx = if *bounds_sorted {
                    if x == domain.0 && bounds.first() == Some(&domain.0) {
                        0usize
                    } else {
                        bounds.partition_point(|&b| b <= x)
                    }
                } else {
                    let mut i = 0usize;
                    while i < bounds.len()
                        && x >= bounds[i]
                        && !(i == 0 && x == domain.0 && bounds[0] == domain.0)
                    {
                        i += 1;
                    }
                    i
                };
                let idx = idx.min(functions.len() - 1);
                let sub_lo = if idx == 0 { domain.0 } else { bounds[idx - 1] };
                let sub_hi = if idx < bounds.len() {
                    bounds[idx]
                } else {
                    domain.1
                };
                let (e0, e1) = encode.get(idx).copied().unwrap_or((0.0, 1.0));
                let t = if (sub_hi - sub_lo).abs() > 1e-12 {
                    e0 + (x - sub_lo) * (e1 - e0) / (sub_hi - sub_lo)
                } else {
                    e0
                };
                let m = functions[idx].eval(&[t], out);
                if let Some(r) = range {
                    for i in 0..m {
                        if let Some(&(lo, hi)) = r.get(i) {
                            out[i] = clamp_unordered(out[i], lo, hi);
                        }
                    }
                }
                m
            }
            PdfFunction::Sampled {
                domain,
                range,
                size,
                bps,
                order,
                encode,
                decode,
                samples,
            } => {
                let m = domain.len();
                let n = range.len().min(out.len());
                if m == 0 || n == 0 || size.len() < m {
                    return 0;
                }
                let max_sample = if *bps >= 32 {
                    u32::MAX as f64
                } else {
                    ((1u64 << *bps) - 1) as f64
                };
                // `A3-MEDIO-06`: ISO 32000-1 Table 39 `/Order 3` cubic Catmull-Rom interpolation for 1D tables
                if *order == 3 && m == 1 && size[0] >= 4 {
                    let s_i = size[0];
                    let (d0, d1) = domain[0];
                    let x = clamp_unordered(input.first().copied().unwrap_or(0.0), d0, d1);
                    let (e0, e1) = encode.first().copied().unwrap_or((0.0, (s_i - 1) as f64));
                    let e = if (d1 - d0).abs() > 1e-12 {
                        e0 + (x - d0) * (e1 - e0) / (d1 - d0)
                    } else {
                        e0
                    };
                    let coord = e.clamp(0.0, (s_i - 1) as f64);
                    let i1 = (coord.floor() as usize).min(s_i - 2);
                    let i0 = i1.saturating_sub(1);
                    let i2 = (i1 + 1).min(s_i - 1);
                    let i3 = (i1 + 2).min(s_i - 1);
                    let t = coord - i1 as f64;
                    let t2 = t * t;
                    let t3 = t2 * t;
                    for j in 0..n {
                        let (dec0, dec1) = decode.get(j).copied().unwrap_or((0.0, 1.0));
                        let sample_val = |idx: usize| -> f64 {
                            let raw = read_sample_bits(samples, idx.saturating_mul(n) + j, *bps);
                            dec0 + (raw as f64) * (dec1 - dec0) / max_sample
                        };
                        let p0 = sample_val(i0);
                        let p1 = sample_val(i1);
                        let p2 = sample_val(i2);
                        let p3 = sample_val(i3);
                        let val = 0.5
                            * ((2.0 * p1)
                                + (-p0 + p2) * t
                                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                        out[j] = clamp_unordered(val, range[j].0, range[j].1);
                    }
                    return n;
                }
                // Compute base sample index and collect ONLY active axes where `size[i] > 1 && i0 != i1`.
                // Avoids 2^m exponential blowup on high-dimensional tables with degenerate `size[i] == 1` axes!
                let mut base_idx = 0usize;
                let mut stride = 1usize;
                let mut active_strides = [0usize; 12];
                let mut active_fracs = [0.0f64; 12];
                let mut active_cnt = 0usize;

                for i in 0..m {
                    let s_i = size[i].max(1);
                    let (d0, d1) = domain[i];
                    let x = clamp_unordered(input.get(i).copied().unwrap_or(0.0), d0, d1);
                    let (e0, e1) = encode.get(i).copied().unwrap_or((0.0, (s_i - 1) as f64));
                    let e = if (d1 - d0).abs() > 1e-12 {
                        e0 + (x - d0) * (e1 - e0) / (d1 - d0)
                    } else {
                        e0
                    };
                    let coord = e.clamp(0.0, (s_i - 1) as f64);
                    let i0 = (coord.floor() as usize).min(s_i - 1);
                    let i1 = (i0 + 1).min(s_i - 1);
                    let frac = coord - i0 as f64;

                    if i0 != i1 && frac > 0.0 {
                        if active_cnt < 12 {
                            base_idx = base_idx.saturating_add(i0.saturating_mul(stride));
                            active_strides[active_cnt] = stride;
                            active_fracs[active_cnt] = frac;
                            active_cnt += 1;
                        } else {
                            // Nearest-neighbor fallback beyond 12 active simultaneous axes
                            let ci = if frac >= 0.5 { i1 } else { i0 };
                            base_idx = base_idx.saturating_add(ci.saturating_mul(stride));
                        }
                    } else {
                        base_idx = base_idx.saturating_add(i0.saturating_mul(stride));
                    }
                    stride = stride.saturating_mul(s_i);
                }

                // `max_sample` already computed above
                for j in 0..n {
                    out[j] = 0.0;
                }
                let corners = 1usize << active_cnt;
                for mask in 0..corners {
                    let mut weight = 1.0;
                    let mut flat_idx = base_idx;
                    for a in 0..active_cnt {
                        if (mask & (1 << a)) != 0 {
                            weight *= active_fracs[a];
                            flat_idx = flat_idx.saturating_add(active_strides[a]);
                        } else {
                            weight *= 1.0 - active_fracs[a];
                        }
                    }
                    if weight == 0.0 {
                        continue;
                    }
                    for j in 0..n {
                        let raw = read_sample_bits(samples, flat_idx.saturating_mul(n) + j, *bps);
                        let (dec0, dec1) = decode.get(j).copied().unwrap_or((0.0, 1.0));
                        let val = dec0 + (raw as f64) * (dec1 - dec0) / max_sample;
                        out[j] += weight * val;
                    }
                }
                for j in 0..n {
                    out[j] = clamp_unordered(out[j], range[j].0, range[j].1);
                }
                n
            }
            PdfFunction::PostScript { domain, range, ops } => {
                let mut stack = [0.0f64; 1024];
                let mut sp = 0usize;
                for (i, &(d0, d1)) in domain.iter().enumerate() {
                    let x = clamp_unordered(input.get(i).copied().unwrap_or(0.0), d0, d1);
                    if sp < stack.len() {
                        stack[sp] = x;
                        sp += 1;
                    }
                }
                eval_ps4_ops(ops, &mut stack, &mut sp);
                let n = range.len().min(out.len());
                // ISO 32000-1 §7.10.5: PostScript Type 4 outputs are popped from the top of the stack
                // (`out[n-1]` is top-of-stack, `out[0]` is deepest; stack underflow yields `0.0`).
                for i in (0..n).rev() {
                    let v = if sp > 0 {
                        sp -= 1;
                        stack[sp]
                    } else {
                        0.0
                    };
                    let v = if v.is_finite() { v } else { 0.0 };
                    out[i] = clamp_unordered(v, range[i].0, range[i].1);
                }
                n
            }
        }
    }
}

fn read_sample_bits(data: &[u8], idx: usize, bps: usize) -> u32 {
    let bit_off = idx.saturating_mul(bps);
    let byte_off = bit_off >> 3;
    let bit_in_byte = bit_off & 7;
    if bps == 8 {
        return data.get(byte_off).copied().unwrap_or(0) as u32;
    }
    let mut acc = 0u64;
    for i in 0..5 {
        acc = (acc << 8) | (data.get(byte_off + i).copied().unwrap_or(0) as u64);
    }
    let shift = 40 - bit_in_byte - bps;
    let mask = if bps >= 32 { u64::MAX } else { (1u64 << bps) - 1 };
    ((acc >> shift) & mask) as u32
}

fn read_pairs(doc: &Document, dict: &PdfObj, key: &[u8]) -> Result<Vec<(f64, f64)>> {
    let raw = dict
        .dict_get(key)
        .ok_or_else(|| PdfError::Syntax(format!("missing /{}", String::from_utf8_lossy(key))))?;
    let res = doc.resolve(raw)?;
    let arr = res
        .as_array()
        .ok_or_else(|| PdfError::Syntax("expected array".into()))?;
    let mut out = Vec::with_capacity(arr.len() / 2);
    let mut i = 0;
    while i + 1 < arr.len() {
        let a = doc.resolve_f64(&arr[i]).unwrap_or(0.0);
        let b = doc.resolve_f64(&arr[i + 1]).unwrap_or(1.0);
        out.push((a, b));
        i += 2;
    }
    Ok(out)
}

fn read_f64_vec(doc: &Document, dict: &PdfObj, key: &[u8]) -> Option<Vec<f64>> {
    let raw = dict.dict_get(key)?;
    let res = doc.resolve(raw).ok()?;
    let arr = res.as_array()?;
    Some(arr.iter().map(|o| doc.resolve_f64(o).unwrap_or(0.0)).collect())
}

// -----------------------------------------------------------------------------
// PostScript Type 4 parser & safe stack interpreter
// -----------------------------------------------------------------------------

enum PsTok<'a> {
    LBrace,
    RBrace,
    Word(&'a [u8]),
}

fn tokenize_ps4(data: &[u8]) -> Vec<PsTok<'_>> {
    let mut toks = Vec::new();
    let mut i = 0;
    let len = data.len();
    while i < len {
        let b = data[i];
        if is_whitespace(b) {
            i += 1;
        } else if b == b'%' {
            i += 1;
            while i < len && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
        } else if b == b'{' {
            toks.push(PsTok::LBrace);
            i += 1;
        } else if b == b'}' {
            toks.push(PsTok::RBrace);
            i += 1;
        } else {
            let start = i;
            while i < len && !is_whitespace(data[i]) && !matches!(data[i], b'{' | b'}' | b'%') {
                i += 1;
            }
            toks.push(PsTok::Word(&data[start..i]));
        }
    }
    toks
}

enum PsAst<'a> {
    Proc(Vec<PsAst<'a>>),
    Word(&'a [u8]),
}

fn parse_ps4(data: &[u8]) -> Result<Vec<PsOp>> {
    let toks = tokenize_ps4(data);
    let mut pos = 0usize;
    let ast = parse_ps_block(&toks, &mut pos, 0)?;
    // Unwrap outer `{ ... }`
    // `A3-BAJO-01`: tolerate PS4 streams that omit outer `{ ... }` braces
    let body = if ast.len() == 1 {
        match ast.into_iter().next() {
            Some(PsAst::Proc(v)) => v,
            Some(other) => vec![other],
            None => Vec::new(),
        }
    } else {
        ast
    };
    let mut ops = Vec::new();
    compile_ps_ast(&body, &mut ops)?;
    Ok(ops)
}

fn parse_ps_block<'a>(
    toks: &[PsTok<'a>],
    pos: &mut usize,
    depth: usize,
) -> Result<Vec<PsAst<'a>>> {
    if depth > 256 {
        return Err(PdfError::Limit("PS4 nesting too deep".into()));
    }
    let mut items = Vec::new();
    while *pos < toks.len() {
        match toks[*pos] {
            PsTok::LBrace => {
                *pos += 1;
                let sub = parse_ps_block(toks, pos, depth + 1)?;
                items.push(PsAst::Proc(sub));
            }
            PsTok::RBrace => {
                *pos += 1;
                break;
            }
            PsTok::Word(w) => {
                *pos += 1;
                items.push(PsAst::Word(w));
            }
        }
    }
    Ok(items)
}

fn compile_ps_ast(nodes: &[PsAst<'_>], out: &mut Vec<PsOp>) -> Result<()> {
    let mut proc_stack: Vec<&[PsAst<'_>]> = Vec::new();
    for node in nodes {
        match node {
            PsAst::Proc(p) => {
                if proc_stack.len() > 8 {
                    return Err(PdfError::Syntax("PS4 too many pending procedures".into()));
                }
                proc_stack.push(p.as_slice());
            }
            PsAst::Word(w) => match *w {
                b"if" => {
                    let body = proc_stack
                        .pop()
                        .ok_or_else(|| PdfError::Syntax("PS4 'if' without proc".into()))?;
                    let j_idx = out.len();
                    out.push(PsOp::JumpIfFalse(0));
                    compile_ps_ast(body, out)?;
                    let target = out.len();
                    out[j_idx] = PsOp::JumpIfFalse(target);
                }
                b"ifelse" => {
                    let else_body = proc_stack
                        .pop()
                        .ok_or_else(|| PdfError::Syntax("PS4 'ifelse' missing else".into()))?;
                    let then_body = proc_stack
                        .pop()
                        .ok_or_else(|| PdfError::Syntax("PS4 'ifelse' missing then".into()))?;
                    let jf_idx = out.len();
                    out.push(PsOp::JumpIfFalse(0));
                    compile_ps_ast(then_body, out)?;
                    let j_idx = out.len();
                    out.push(PsOp::Jump(0));
                    let else_start = out.len();
                    out[jf_idx] = PsOp::JumpIfFalse(else_start);
                    compile_ps_ast(else_body, out)?;
                    let end = out.len();
                    out[j_idx] = PsOp::Jump(end);
                }
                b"true" => out.push(PsOp::PushBool(true)),
                b"false" => out.push(PsOp::PushBool(false)),
                b"abs" => out.push(PsOp::Abs),
                b"add" => out.push(PsOp::Add),
                b"atan" => out.push(PsOp::Atan),
                b"ceiling" => out.push(PsOp::Ceiling),
                b"cos" => out.push(PsOp::Cos),
                b"cvi" => out.push(PsOp::Cvi),
                b"cvr" => out.push(PsOp::Cvr),
                b"div" => out.push(PsOp::Div),
                b"exp" => out.push(PsOp::Exp),
                b"floor" => out.push(PsOp::Floor),
                b"idiv" => out.push(PsOp::Idiv),
                b"ln" => out.push(PsOp::Ln),
                b"log" => out.push(PsOp::Log),
                b"mod" => out.push(PsOp::Mod),
                b"mul" => out.push(PsOp::Mul),
                b"neg" => out.push(PsOp::Neg),
                b"round" => out.push(PsOp::Round),
                b"sin" => out.push(PsOp::Sin),
                b"sqrt" => out.push(PsOp::Sqrt),
                b"sub" => out.push(PsOp::Sub),
                b"truncate" => out.push(PsOp::Truncate),
                b"and" => out.push(PsOp::And),
                b"bitshift" => out.push(PsOp::Bitshift),
                b"eq" => out.push(PsOp::Eq),
                b"ge" => out.push(PsOp::Ge),
                b"gt" => out.push(PsOp::Gt),
                b"le" => out.push(PsOp::Le),
                b"lt" => out.push(PsOp::Lt),
                b"ne" => out.push(PsOp::Ne),
                b"not" => out.push(PsOp::Not),
                b"or" => out.push(PsOp::Or),
                b"xor" => out.push(PsOp::Xor),
                b"copy" => out.push(PsOp::Copy),
                b"dup" => out.push(PsOp::Dup),
                b"exch" => out.push(PsOp::Exch),
                b"index" => out.push(PsOp::Index),
                b"pop" => out.push(PsOp::Pop),
                b"roll" => out.push(PsOp::Roll),
                other => {
                    if let Some(v) = parse_f64_pdf(other) {
                        out.push(PsOp::Push(v));
                    } else {
                        return Err(PdfError::Syntax(format!(
                            "PS4 unknown op '{}'",
                            String::from_utf8_lossy(other)
                        )));
                    }
                }
            },
        }
    }
    Ok(())
}

fn eval_ps4_ops(ops: &[PsOp], stack: &mut [f64; 1024], sp: &mut usize) {
    let mut is_bool = [false; 1024];
    let mut pc = 0usize;
    let len = ops.len();
    let max_sp = stack.len();
    let deg_to_rad = std::f64::consts::PI / 180.0;
    let rad_to_deg = 180.0 / std::f64::consts::PI;

    while pc < len {
        match ops[pc] {
            PsOp::Push(v) => {
                if *sp < max_sp {
                    stack[*sp] = v;
                    is_bool[*sp] = false;
                    *sp += 1;
                }
            }
            PsOp::PushBool(b) => {
                if *sp < max_sp {
                    stack[*sp] = if b { 1.0 } else { 0.0 };
                    is_bool[*sp] = true;
                    *sp += 1;
                }
            }
            PsOp::Jump(t) => {
                pc = t;
                continue;
            }
            PsOp::JumpIfFalse(t) => {
                if *sp > 0 {
                    *sp -= 1;
                    if stack[*sp] == 0.0 {
                        pc = t;
                        continue;
                    }
                }
            }
            PsOp::Abs if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].abs();
                is_bool[*sp - 1] = false;
            }
            PsOp::Add if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] += stack[*sp];
                is_bool[*sp - 1] = false;
            }
            PsOp::Sub if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] -= stack[*sp];
                is_bool[*sp - 1] = false;
            }
            PsOp::Mul if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] *= stack[*sp];
                is_bool[*sp - 1] = false;
            }
            PsOp::Div if *sp >= 2 => {
                *sp -= 1;
                let d = stack[*sp];
                stack[*sp - 1] = if d != 0.0 { stack[*sp - 1] / d } else { 0.0 };
                is_bool[*sp - 1] = false;
            }
            PsOp::Idiv if *sp >= 2 => {
                *sp -= 1;
                let a = stack[*sp - 1].trunc() as i64;
                let b = stack[*sp].trunc() as i64;
                stack[*sp - 1] = if b != 0 { a.wrapping_div(b) as f64 } else { 0.0 };
                is_bool[*sp - 1] = false;
            }
            PsOp::Mod if *sp >= 2 => {
                *sp -= 1;
                let a = stack[*sp - 1].trunc() as i64;
                let b = stack[*sp].trunc() as i64;
                stack[*sp - 1] = if b != 0 { a.wrapping_rem(b) as f64 } else { 0.0 };
                is_bool[*sp - 1] = false;
            }
            PsOp::Neg if *sp >= 1 => {
                stack[*sp - 1] = -stack[*sp - 1];
                is_bool[*sp - 1] = false;
            }
            PsOp::Ceiling if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].ceil();
                is_bool[*sp - 1] = false;
            }
            PsOp::Floor if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].floor();
                is_bool[*sp - 1] = false;
            }
            PsOp::Round if *sp >= 1 => {
                stack[*sp - 1] = (stack[*sp - 1] + 0.5).floor();
                is_bool[*sp - 1] = false;
            }
            PsOp::Truncate | PsOp::Cvi if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].trunc();
                is_bool[*sp - 1] = false;
            }
            PsOp::Cvr if *sp >= 1 => {
                is_bool[*sp - 1] = false;
            }
            PsOp::Sqrt if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].max(0.0).sqrt();
                is_bool[*sp - 1] = false;
            }
            PsOp::Exp if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = stack[*sp - 1].powf(stack[*sp]);
                is_bool[*sp - 1] = false;
            }
            PsOp::Ln if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].ln();
                is_bool[*sp - 1] = false;
            }
            PsOp::Log if *sp >= 1 => {
                stack[*sp - 1] = stack[*sp - 1].log10();
                is_bool[*sp - 1] = false;
            }
            PsOp::Sin if *sp >= 1 => {
                stack[*sp - 1] = (stack[*sp - 1] * deg_to_rad).sin();
                is_bool[*sp - 1] = false;
            }
            PsOp::Cos if *sp >= 1 => {
                stack[*sp - 1] = (stack[*sp - 1] * deg_to_rad).cos();
                is_bool[*sp - 1] = false;
            }
            PsOp::Atan if *sp >= 2 => {
                *sp -= 1;
                let num = stack[*sp - 1];
                let den = stack[*sp];
                let mut a = num.atan2(den) * rad_to_deg;
                if a < 0.0 {
                    a += 360.0;
                }
                stack[*sp - 1] = a;
                is_bool[*sp - 1] = false;
            }
            PsOp::Eq if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] == stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Ne if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] != stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Gt if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] > stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Ge if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] >= stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Lt if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] < stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Le if *sp >= 2 => {
                *sp -= 1;
                stack[*sp - 1] = if stack[*sp - 1] <= stack[*sp] { 1.0 } else { 0.0 };
                is_bool[*sp - 1] = true;
            }
            PsOp::Not if *sp >= 1 => {
                // `A3-ALTO-10` (ISO 32000-1 Table 42): boolean `not` is logical; integer `not` is bitwise `!n`.
                if is_bool[*sp - 1] {
                    stack[*sp - 1] = if stack[*sp - 1] == 0.0 { 1.0 } else { 0.0 };
                } else {
                    let v = stack[*sp - 1].trunc() as i64;
                    stack[*sp - 1] = (!v) as f64;
                }
            }
            PsOp::And if *sp >= 2 => {
                *sp -= 1;
                if is_bool[*sp - 1] && is_bool[*sp] {
                    stack[*sp - 1] = if stack[*sp - 1] != 0.0 && stack[*sp] != 0.0 { 1.0 } else { 0.0 };
                    is_bool[*sp - 1] = true;
                } else {
                    let a = stack[*sp - 1].trunc() as i64;
                    let b = stack[*sp].trunc() as i64;
                    stack[*sp - 1] = (a & b) as f64;
                    is_bool[*sp - 1] = false;
                }
            }
            PsOp::Or if *sp >= 2 => {
                *sp -= 1;
                if is_bool[*sp - 1] && is_bool[*sp] {
                    stack[*sp - 1] = if stack[*sp - 1] != 0.0 || stack[*sp] != 0.0 { 1.0 } else { 0.0 };
                    is_bool[*sp - 1] = true;
                } else {
                    let a = stack[*sp - 1].trunc() as i64;
                    let b = stack[*sp].trunc() as i64;
                    stack[*sp - 1] = (a | b) as f64;
                    is_bool[*sp - 1] = false;
                }
            }
            PsOp::Xor if *sp >= 2 => {
                *sp -= 1;
                if is_bool[*sp - 1] && is_bool[*sp] {
                    let a = stack[*sp - 1] != 0.0;
                    let b = stack[*sp] != 0.0;
                    stack[*sp - 1] = if a ^ b { 1.0 } else { 0.0 };
                    is_bool[*sp - 1] = true;
                } else {
                    let a = stack[*sp - 1].trunc() as i64;
                    let b = stack[*sp].trunc() as i64;
                    stack[*sp - 1] = (a ^ b) as f64;
                    is_bool[*sp - 1] = false;
                }
            }
            PsOp::Bitshift if *sp >= 2 => {
                *sp -= 1;
                let a = stack[*sp - 1] as i32;
                let s = stack[*sp] as i32;
                let res = if s >= 0 && s < 32 {
                    a.wrapping_shl(s as u32)
                } else if s < 0 && s > -32 {
                    ((a as u32) >> ((-s) as u32)) as i32
                } else {
                    0
                };
                stack[*sp - 1] = res as f64;
                is_bool[*sp - 1] = false;
            }
            PsOp::Pop if *sp >= 1 => *sp -= 1,
            PsOp::Dup if *sp >= 1 && *sp < max_sp => {
                stack[*sp] = stack[*sp - 1];
                is_bool[*sp] = is_bool[*sp - 1];
                *sp += 1;
            }
            PsOp::Exch if *sp >= 2 => {
                stack.swap(*sp - 1, *sp - 2);
                is_bool.swap(*sp - 1, *sp - 2);
            }
            PsOp::Index if *sp >= 1 => {
                *sp -= 1;
                let n = stack[*sp] as i64;
                if n >= 0 && (n as usize) < *sp && *sp < max_sp {
                    let src = *sp - 1 - n as usize;
                    stack[*sp] = stack[src];
                    is_bool[*sp] = is_bool[src];
                    *sp += 1;
                }
            }
            PsOp::Copy if *sp >= 1 => {
                *sp -= 1;
                let n = stack[*sp] as i64;
                if n > 0 && (n as usize) <= *sp && *sp + (n as usize) <= max_sp {
                    let nu = n as usize;
                    let start = *sp - nu;
                    for i in 0..nu {
                        stack[*sp + i] = stack[start + i];
                        is_bool[*sp + i] = is_bool[start + i];
                    }
                    *sp += nu;
                }
            }
            PsOp::Roll if *sp >= 2 => {
                *sp -= 2;
                let n = stack[*sp] as i64;
                let j = stack[*sp + 1] as i64;
                if n > 1 && (n as usize) <= *sp {
                    let nu = n as usize;
                    let shift = ((j % n) + n) as usize % nu;
                    if shift > 0 {
                        let base = *sp - nu;
                        stack[base..*sp].rotate_right(shift);
                        is_bool[base..*sp].rotate_right(shift);
                    }
                }
            }
            _ => {}
        }
        pc += 1;
    }
}
