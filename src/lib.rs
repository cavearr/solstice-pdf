// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod color;
pub mod error;
pub mod filter;
pub mod font;
pub mod function;
pub mod mmap;
pub mod pdf;
pub mod pool;
pub mod render;
#[cfg(feature = "trace")]
pub mod trace;

pub const ENGINE_NAME: &str = "Solstice";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Rendered RGB8 image buffer.
pub struct Pixmap {
    pub width: usize,
    pub height: usize,
    /// Packed RGB8 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl Pixmap {
    pub fn new_white(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height).saturating_mul(3);
        Self {
            width,
            height,
            rgb: vec![255u8; len],
        }
    }

    pub fn write_ppm(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
        write!(f, "P6\n{} {}\n255\n", self.width, self.height)?;
        f.write_all(&self.rgb)?;
        f.flush()
    }
}

/// Fit page dimensions `(w, h)` into `max_side` pixels (matches `comun.h: encajar`).
#[inline]
pub fn fit_pixels(w: f64, h: f64, max_side: usize) -> (usize, usize) {
    let w = if w.is_finite() && w > 0.0 { w } else { 612.0 };
    let h = if h.is_finite() && h > 0.0 { h } else { 792.0 };
    let side = max_side.max(1) as f64;
    let (wpx, hpx) = if w >= h {
        (max_side.max(1), (side * h / w + 0.5) as usize)
    } else {
        ((side * w / h + 0.5) as usize, max_side.max(1))
    };
    (wpx.max(1), hpx.max(1))
}
