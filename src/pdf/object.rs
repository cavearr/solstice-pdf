// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

/// PDF object representation (ISO 32000 §7.3).
/// Streams store a byte range into the underlying `FileBacking` rather than copying raw bytes,
/// allowing multi-gigabyte PDFs to be opened in O(1) time and memory.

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
    Dict(Vec<(Vec<u8>, PdfObj)>),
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
            PdfObj::Dict(d) => Some(d.as_slice()),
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
        let entries = self.as_dict()?;
        // In PDF, if a dictionary repeats a key, last or first can occur; scan in reverse so
        // later overrides win, or scan forward? ISO says duplicates are undefined; reverse is common.
        for (k, v) in entries.iter().rev() {
            if k.as_slice() == key {
                return Some(v);
            }
        }
        None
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
