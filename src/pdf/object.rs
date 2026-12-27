// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

/// PDF object representation (ISO 32000 §7.3).
/// Streams store a byte range into the underlying `FileBacking` rather than copying raw bytes,
/// allowing multi-gigabyte PDFs to be opened in O(1) time and memory.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

/// PDF dictionary with automatic O(1) hash index for wide dictionaries (`> 32` entries),
/// preserving PDF "last duplicate key wins" semantics and zero extra allocation for small dicts.
#[derive(Debug, Clone)]
pub struct PdfDict {
    pub entries: Vec<(Vec<u8>, PdfObj)>,
    index: Option<Box<HashMap<Vec<u8>, usize>>>,
}

impl PdfDict {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            index: None,
        }
    }

    pub fn new(entries: Vec<(Vec<u8>, PdfObj)>) -> Self {
        let index = if entries.len() > 32 {
            let mut map = HashMap::with_capacity(entries.len());
            for (i, (k, _)) in entries.iter().enumerate() {
                map.insert(k.clone(), i);
            }
            Some(Box::new(map))
        } else {
            None
        };
        Self { entries, index }
    }

    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&PdfObj> {
        if let Some(ref idx) = self.index {
            return idx.get(key).map(|&i| &self.entries[i].1);
        }
        for (k, v) in self.entries.iter().rev() {
            if k.as_slice() == key {
                return Some(v);
            }
        }
        None
    }

    pub fn push(&mut self, key: Vec<u8>, val: PdfObj) {
        let pos = self.entries.len();
        if let Some(ref mut idx) = self.index {
            idx.insert(key.clone(), pos);
        }
        self.entries.push((key, val));
        if self.index.is_none() && self.entries.len() > 32 {
            let mut map = HashMap::with_capacity(self.entries.len());
            for (i, (k, _)) in self.entries.iter().enumerate() {
                map.insert(k.clone(), i);
            }
            self.index = Some(Box::new(map));
        }
    }

    #[inline]
    pub fn into_vec(self) -> Vec<(Vec<u8>, PdfObj)> {
        self.entries
    }
}

impl Deref for PdfDict {
    type Target = [(Vec<u8>, PdfObj)];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl DerefMut for PdfDict {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries
    }
}

impl IntoIterator for PdfDict {
    type Item = (Vec<u8>, PdfObj);
    type IntoIter = std::vec::IntoIter<(Vec<u8>, PdfObj)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

#[derive(Debug, Clone)]
pub struct PdfStream {
    pub dict: Vec<(Vec<u8>, PdfObj)>,
    pub data_offset: usize,
    pub data_len: usize,
    pub obj_num: u32,
    pub gen_num: u16,
}

#[derive(Debug, Clone)]
pub enum PdfObj {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Name(Vec<u8>),
    Str(Vec<u8>),
    Array(Vec<PdfObj>),
    Dict(PdfDict),
    Stream(PdfStream),
    Ref(u32, u16),
}

impl PdfObj {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, PdfObj::Null)
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            PdfObj::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            PdfObj::Int(i) => Some(*i),
            PdfObj::Real(r) if r.is_finite() && *r >= (i64::MIN as f64) && *r <= (i64::MAX as f64) => {
                Some(*r as i64)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            PdfObj::Int(i) => Some(*i as f64),
            PdfObj::Real(r) if r.is_finite() => Some(*r),
            _ => None,
        }
    }

    #[inline]
    pub fn as_name(&self) -> Option<&[u8]> {
        match self {
            PdfObj::Name(n) => Some(n.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&[u8]> {
        match self {
            PdfObj::Str(s) => Some(s.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&[PdfObj]> {
        match self {
            PdfObj::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_dict(&self) -> Option<&[(Vec<u8>, PdfObj)]> {
        match self {
            PdfObj::Dict(d) => Some(&d.entries),
            PdfObj::Stream(s) => Some(s.dict.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_stream(&self) -> Option<&PdfStream> {
        match self {
            PdfObj::Stream(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    pub fn as_ref(&self) -> Option<(u32, u16)> {
        match self {
            PdfObj::Ref(n, g) => Some((*n, *g)),
            _ => None,
        }
    }

    #[inline]
    pub fn dict_get(&self, key: &[u8]) -> Option<&PdfObj> {
        match self {
            PdfObj::Dict(d) => d.get(key),
            PdfObj::Stream(s) => dict_get(&s.dict, key),
            _ => None,
        }
    }
}

pub fn dict_get<'a>(dict: &'a [(Vec<u8>, PdfObj)], key: &[u8]) -> Option<&'a PdfObj> {
    for (k, v) in dict.iter().rev() {
        if k.as_slice() == key {
            return Some(v);
        }
    }
    None
}
