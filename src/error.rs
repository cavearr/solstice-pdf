// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

#[derive(Debug)]
pub enum PdfError {
    Io(std::io::Error),
    Syntax(String),
    Limit(String),
    Unsupported(String),
    Crypto(String),
    PageOutOfRange(usize, usize),
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PdfError::Io(e) => write!(f, "io error: {e}"),
            PdfError::Syntax(s) => write!(f, "syntax error: {s}"),
            PdfError::Limit(s) => write!(f, "limit exceeded: {s}"),
            PdfError::Unsupported(s) => write!(f, "unsupported: {s}"),
            PdfError::Crypto(s) => write!(f, "crypto error: {s}"),
            PdfError::PageOutOfRange(p, n) => write!(f, "page {p} out of range (total {n})"),
        }
    }
}

impl std::error::Error for PdfError {}

impl From<std::io::Error> for PdfError {
    fn from(e: std::io::Error) -> Self {
        PdfError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, PdfError>;
