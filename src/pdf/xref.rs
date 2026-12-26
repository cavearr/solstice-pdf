// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, HashSet};

use crate::error::{PdfError, Result};
use crate::filter;
use crate::pdf::lexer::{parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj};

const DENSE_LIMIT: usize = 12_000_000;
const MAX_XREF_ENTRIES_PER_SECTION: usize = 12_000_000;
const MAX_XREF_CHAIN: usize = 128;

#[derive(Debug, Clone, Copy, Default)]
pub enum XRefEntry {
    #[default]
    Free,
    InUse {
        offset: u64,
        gen_num: u16,
    },
    Compressed {
        objstm: u32,
        index: u32,
    },
}

pub struct XRefTable {
    dense: Vec<XRefEntry>,
    sparse: HashMap<u32, XRefEntry>,
    pub trailer: Vec<(Vec<u8>, PdfObj)>,
    recovered_by_scan: bool,
}

impl XRefTable {
    fn new() -> Self {
        Self {
            dense: Vec::new(),
            sparse: HashMap::new(),
            trailer: Vec::new(),
            recovered_by_scan: false,
        }
    }

    #[inline]
    pub fn dense_len(&self) -> usize {
        self.dense.len()
    }

    #[inline]
    pub fn get(&self, obj_num: u32) -> XRefEntry {
        let idx = obj_num as usize;
        if idx < self.dense.len() {
            self.dense[idx]
        } else {
            self.sparse.get(&obj_num).copied().unwrap_or(XRefEntry::Free)
        }
    }

    /// Collect all unique ObjStm object numbers referenced by compressed entries in this XRef table.
    pub fn unique_objstms(&self) -> Vec<u32> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for e in &self.dense {
            if let XRefEntry::Compressed { objstm, .. } = *e {
                if seen.insert(objstm) {
                    out.push(objstm);
                }
            }
        }
        for e in self.sparse.values() {
            if let XRefEntry::Compressed { objstm, .. } = *e {
                if seen.insert(objstm) {
                    out.push(objstm);
                }
            }
        }
        out
    }

    /// Insert an entry only if not already present (newer xref sections take precedence over /Prev).
    #[inline]
    fn insert_if_absent(&mut self, obj_num: u32, entry: XRefEntry) {
        let idx = obj_num as usize;
        if idx < DENSE_LIMIT {
            if idx >= self.dense.len() {
                // Grow cleanly without risking huge allocations on bogus huge IDs unless reasonable
                let new_len = idx + 1;
                if self.dense.try_reserve(new_len - self.dense.len()).is_err() {
                    self.sparse.entry(obj_num).or_insert(entry);
                    return;
                }
                self.dense.resize(new_len, XRefEntry::Free);
            }
            if matches!(self.dense[idx], XRefEntry::Free) {
                self.dense[idx] = entry;
            }
        } else if self.sparse.len() < 500_000 {
            self.sparse.entry(obj_num).or_insert(entry);
        }
    }

    /// Merge missing keys from an older trailer dictionary into `self.trailer`.
    fn merge_trailer(&mut self, dict: &[(Vec<u8>, PdfObj)]) {
        if self.trailer.len() + dict.len() > 32 {
            let mut existing: HashSet<Vec<u8>> =
                self.trailer.iter().map(|(k, _)| k.clone()).collect();
            for (k, v) in dict {
                if existing.insert(k.clone()) {
                    self.trailer.push((k.clone(), v.clone()));
                }
            }
        } else {
            for (k, v) in dict {
                if dict_get(&self.trailer, k).is_none() {
                    self.trailer.push((k.clone(), v.clone()));
                }
            }
        }
    }

    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut table = Self::new();
        if let Some(start_offset) = find_startxref(data) {
            let mut visited = HashSet::new();
            let mut queue = vec![start_offset];
            let mut steps = 0usize;

            while let Some(off) = queue.pop() {
                if steps >= MAX_XREF_CHAIN {
                    break;
                }
                if off >= data.len() || !visited.insert(off) {
                    continue;
                }
                steps += 1;
                match parse_xref_at(data, off, &mut table) {
                    Ok((prev, xrefstm)) => {
                        if let Some(p) = prev {
                            if !visited.contains(&p) {
                                queue.push(p);
                            }
                        }
                        if let Some(xs) = xrefstm {
                            if !visited.contains(&xs) {
                                queue.push(xs);
                            }
                        }
                    }
                    Err(_) => {
                        // Fall through to recovery scan if primary xref failed
                        if table.trailer.is_empty() {
                            break;
                        }
                    }
                }
            }
        }

        if table.trailer.is_empty() || dict_get(&table.trailer, b"Root").is_none() {
            // Fallback linear scan for damaged/fuzzed PDFs
            recover_xref_scan(data, &mut table);
        }

        if dict_get(&table.trailer, b"Root").is_none() {
            return Err(PdfError::Syntax("missing /Root in trailer".into()));
        }

        Ok(table)
    }
}

fn find_startxref(data: &[u8]) -> Option<usize> {
    let search_len = data.len().min(65536);
    let tail = &data[data.len() - search_len..];
    let needle = b"startxref";
    if tail.len() < needle.len() {
        return None;
    }
    for i in (0..=tail.len() - needle.len()).rev() {
        if &tail[i..i + needle.len()] == needle {
            let mut lex = Lexer::new(tail, i + needle.len());
            lex.skip_ws_and_comments();
            let w = lex.read_word();
            if let Some(off) = parse_i64_strict(w) {
                if off >= 0 && (off as usize) < data.len() {
                    return Some(off as usize);
                }
            }
        }
    }
    None
}

fn parse_xref_at(
    data: &[u8],
    offset: usize,
    table: &mut XRefTable,
) -> Result<(Option<usize>, Option<usize>)> {
    let mut lex = Lexer::new(data, offset);
    lex.skip_ws_and_comments();
    let start = lex.pos;
    let kw = lex.read_word();

    if kw == b"xref" {
        parse_classic_xref(&mut lex, table)
    } else {
        lex.pos = start;
        parse_xref_stream(&mut lex, table)
    }
}

fn parse_classic_xref(
    lex: &mut Lexer<'_>,
    table: &mut XRefTable,
) -> Result<(Option<usize>, Option<usize>)> {
    let mut any_bad_offsets = false;
    loop {
        lex.skip_ws_and_comments();
        let saved = lex.pos;
        let w1 = lex.read_word();
        if w1.is_empty() || w1 == b"trailer" {
            break;
        }
        let Some(first) = parse_i64_strict(w1) else {
            lex.pos = saved;
            break;
        };
        lex.skip_ws_and_comments();
        let w2 = lex.read_word();
        let Some(count) = parse_i64_strict(w2) else {
            return Err(PdfError::Syntax("invalid xref subsection count".into()));
        };
        // Reject negative start/count or signed overflow (hostile: xref_negativa, indice_desborde)
        if first < 0 || count < 0 {
            return Err(PdfError::Syntax("negative xref subsection".into()));
        }
        let end = first
            .checked_add(count)
            .ok_or_else(|| PdfError::Limit("xref subsection overflow".into()))?;
        if count as usize > MAX_XREF_ENTRIES_PER_SECTION || end > u32::MAX as i64 {
            return Err(PdfError::Limit("xref subsection too large".into()));
        }

        // Pre-size dense vector if safe
        let end_u = end as usize;
        if end_u <= DENSE_LIMIT && end_u > table.dense.len() {
            let _ = table.dense.try_reserve(end_u - table.dense.len());
            table.dense.resize(end_u, XRefEntry::Free);
        }

        let mut base_first = first as u32;
        for i in 0..(count as u32) {
            lex.skip_ws_and_comments();
            let wo = lex.read_word();
            lex.skip_ws_and_comments();
            let wg = lex.read_word();
            lex.skip_ws_and_comments();
            let wf = lex.read_word();
            let Some(off) = parse_i64_strict(wo) else {
                return Err(PdfError::Syntax("bad xref offset".into()));
            };
            let Some(gen_n) = parse_i64_strict(wg) else {
                return Err(PdfError::Syntax("bad xref gen".into()));
            };
            // Real-world PDF repair (e.g. `issue7229`): broken producers write `1 N` instead of `0 N`
            // even though entry 0 is literally `0000000000 65535 f` (object 0's free head).
            if i == 0 && base_first == 1 && off == 0 && gen_n == 65535 && wf == b"f" {
                base_first = 0;
            }
            let obj_num = base_first + i;
            if wf == b"n" {
                if off > 0 && (off as usize) < lex.data.len() {
                    table.insert_if_absent(
                        obj_num,
                        XRefEntry::InUse {
                            offset: off as u64,
                            gen_num: gen_n.clamp(0, u16::MAX as i64) as u16,
                        },
                    );
                } else if off > 0 {
                    any_bad_offsets = true;
                }
            }
        }
    }
    if any_bad_offsets && !table.recovered_by_scan {
        table.recovered_by_scan = true;
        recover_xref_scan(lex.data, table);
    }

    lex.skip_ws_and_comments();
    let trailer_obj = lex.parse_obj()?;
    let dict = trailer_obj
        .as_dict()
        .ok_or_else(|| PdfError::Syntax("trailer is not a dict".into()))?;
    table.merge_trailer(dict);

    let prev = dict_get(dict, b"Prev")
        .and_then(|o| o.as_i64())
        .filter(|&v| v >= 0 && (v as usize) < lex.data.len())
        .map(|v| v as usize);
    let xrefstm = dict_get(dict, b"XRefStm")
        .and_then(|o| o.as_i64())
        .filter(|&v| v >= 0 && (v as usize) < lex.data.len())
        .map(|v| v as usize);

    Ok((prev, xrefstm))
}

fn read_be_uint(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | (b as u64);
    }
    v
}

fn parse_xref_stream(
    lex: &mut Lexer<'_>,
    table: &mut XRefTable,
) -> Result<(Option<usize>, Option<usize>)> {
    let (_, _, obj) = lex.parse_indirect_obj(|_, _| None)?;
    let st = obj
        .as_stream()
        .ok_or_else(|| PdfError::Syntax("expected xref stream".into()))?;
    let dict = &st.dict;

    if dict_get(dict, b"Type").and_then(|o| o.as_name()) != Some(b"XRef") {
        return Err(PdfError::Syntax("xref stream missing /Type /XRef".into()));
    }

    let size = dict_get(dict, b"Size")
        .and_then(|o| o.as_i64())
        .unwrap_or(0);
    if size < 0 {
        return Err(PdfError::Syntax("negative /Size in xref stream".into()));
    }

    let w_arr = dict_get(dict, b"W")
        .and_then(|o| o.as_array())
        .ok_or_else(|| PdfError::Syntax("missing /W in xref stream".into()))?;
    if w_arr.len() != 3 {
        return Err(PdfError::Syntax("/W must have 3 elements".into()));
    }
    let w0 = w_arr[0].as_i64().unwrap_or(-1);
    let w1 = w_arr[1].as_i64().unwrap_or(-1);
    let w2 = w_arr[2].as_i64().unwrap_or(-1);
    if !(0..=8).contains(&w0) || !(0..=8).contains(&w1) || !(0..=8).contains(&w2) {
        return Err(PdfError::Syntax("invalid /W field widths".into()));
    }
    let (w0, w1, w2) = (w0 as usize, w1 as usize, w2 as usize);
    let row_len = w0 + w1 + w2;
    if row_len == 0 {
        return Err(PdfError::Syntax("zero /W row width".into()));
    }

    // Build /Index pairs with strict overflow checks (hostile: indice_desborde, indice_signo)
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    if let Some(idx_arr) = dict_get(dict, b"Index").and_then(|o| o.as_array()) {
        if idx_arr.len() % 2 != 0 {
            return Err(PdfError::Syntax("odd /Index array length".into()));
        }
        let mut total_entries = 0usize;
        let mut i = 0;
        while i + 1 < idx_arr.len() {
            let first = idx_arr[i]
                .as_i64()
                .ok_or_else(|| PdfError::Syntax("bad /Index first".into()))?;
            let cnt = idx_arr[i + 1]
                .as_i64()
                .ok_or_else(|| PdfError::Syntax("bad /Index count".into()))?;
            if first < 0 || cnt < 0 {
                return Err(PdfError::Syntax("negative /Index entry".into()));
            }
            let end = first
                .checked_add(cnt)
                .ok_or_else(|| PdfError::Limit("/Index sum overflow".into()))?;
            if end > u32::MAX as i64 {
                return Err(PdfError::Limit("/Index exceeds u32".into()));
            }
            total_entries = total_entries
                .checked_add(cnt as usize)
                .ok_or_else(|| PdfError::Limit("/Index total overflow".into()))?;
            if total_entries > MAX_XREF_ENTRIES_PER_SECTION {
                return Err(PdfError::Limit("/Index too many entries".into()));
            }
            pairs.push((first as u32, cnt as u32));
            i += 2;
        }
    } else {
        if size as usize > MAX_XREF_ENTRIES_PER_SECTION {
            return Err(PdfError::Limit("xref stream /Size too large".into()));
        }
        pairs.push((0, size as u32));
    }

    let raw = &lex.data[st.data_offset..st.data_offset + st.data_len];
    let decoded = filter::decode_filters(
        raw,
        dict_get(dict, b"Filter"),
        dict_get(dict, b"DecodeParms"),
        128 * 1024 * 1024,
    )?;

    // Pre-size dense vector up to max object number in this xref stream (capped at DENSE_LIMIT)
    let max_end = pairs
        .iter()
        .map(|&(f, c)| (f as usize).saturating_add(c as usize))
        .max()
        .unwrap_or(0)
        .min(DENSE_LIMIT);
    if max_end > table.dense.len() {
        if table.dense.try_reserve(max_end - table.dense.len()).is_ok() {
            table.dense.resize(max_end, XRefEntry::Free);
        }
    }

    let mut pos = 0usize;
    for (first, cnt) in pairs {
        for j in 0..cnt {
            if pos + row_len > decoded.len() {
                break;
            }
            let ftype = if w0 == 0 {
                1u64
            } else {
                read_be_uint(&decoded[pos..pos + w0])
            };
            let f1 = if w1 == 0 {
                0u64
            } else {
                read_be_uint(&decoded[pos + w0..pos + w0 + w1])
            };
            let f2 = if w2 == 0 {
                0u64
            } else {
                read_be_uint(&decoded[pos + w0 + w1..pos + row_len])
            };
            pos += row_len;

            let obj_num = first + j;
            match ftype {
                0 => {} // free
                1 => {
                    if (f1 as usize) < lex.data.len() {
                        table.insert_if_absent(
                            obj_num,
                            XRefEntry::InUse {
                                offset: f1,
                                gen_num: f2.min(u16::MAX as u64) as u16,
                            },
                        );
                    }
                }
                2 => {
                    if f1 <= u32::MAX as u64 && f2 <= u32::MAX as u64 {
                        table.insert_if_absent(
                            obj_num,
                            XRefEntry::Compressed {
                                objstm: f1 as u32,
                                index: f2 as u32,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
    }

    table.merge_trailer(dict);

    let prev = dict_get(dict, b"Prev")
        .and_then(|o| o.as_i64())
        .filter(|&v| v >= 0 && (v as usize) < lex.data.len())
        .map(|v| v as usize);
    Ok((prev, None))
}

/// Fallback linear scan for damaged/fuzzed files (bounded to small/medium files).
fn recover_xref_scan(data: &[u8], table: &mut XRefTable) {
    if data.len() > 64 * 1024 * 1024 {
        return;
    }
    let mut i = 0usize;
    while i < data.len() {
        // Look for line start or whitespace followed by `N G obj`
        if data[i].is_ascii_digit()
            && (i == 0 || matches!(data[i - 1], b'\n' | b'\r' | b' ' | b'\t'))
        {
            let mut lex = Lexer::new(data, i);
            let w1 = lex.read_word();
            lex.skip_ws_and_comments();
            let w2 = lex.read_word();
            lex.skip_ws_and_comments();
            let w3 = lex.read_word();
            if w3 == b"obj" {
                if let (Some(n), Some(g)) = (parse_i64_strict(w1), parse_i64_strict(w2)) {
                    if n >= 0 && n <= u32::MAX as i64 && g >= 0 && g <= u16::MAX as i64 {
                        table.insert_if_absent(
                            n as u32,
                            XRefEntry::InUse {
                                offset: i as u64,
                                gen_num: g as u16,
                            },
                        );
                        // Also check if this object is the /Catalog (only while /Root is missing,
                        // and strictly bounded to a 16 KB window so unclosed dicts never scan O(N^2) to EOF!)
                        let saved = lex.pos;
                        if dict_get(&table.trailer, b"Root").is_none() {
                            let win_end = (saved + 16_384).min(data.len());
                            let mut sub_lex = Lexer::new(&data[..win_end], saved);
                            if let Ok(obj) = sub_lex.parse_obj() {
                                if obj.dict_get(b"Type").and_then(|o| o.as_name()) == Some(b"Catalog") {
                                    table
                                        .trailer
                                        .push((b"Root".to_vec(), PdfObj::Ref(n as u32, g as u16)));
                                }
                            }
                        }
                        i = saved.max(i + 1);
                        continue;
                    }
                }
            }
        }
        // Advance to next newline
        while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
            i += 1;
        }
        while i < data.len() && (data[i] == b'\n' || data[i] == b'\r') {
            i += 1;
        }
    }
}
