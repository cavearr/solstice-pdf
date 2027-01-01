// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

/// ISO 32000 §11.3–§11.6 Transparency, Blend Modes, Isolated/Non-Isolated/Knockout Groups & Soft Masks.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    /// Resolve a standard PDF blend mode name (ISO 32000-1 §11.3.5 Table 136).
    /// Returns `None` for unrecognized names so `/BM` arrays can scan for the first supported mode.
    pub fn from_name_opt(name: &[u8]) -> Option<Self> {
        match name {
            b"Normal" | b"Compatible" => Some(BlendMode::Normal),
            b"Multiply" => Some(BlendMode::Multiply),
            b"Screen" => Some(BlendMode::Screen),
            b"Overlay" => Some(BlendMode::Overlay),
            b"Darken" => Some(BlendMode::Darken),
            b"Lighten" => Some(BlendMode::Lighten),
            b"ColorDodge" => Some(BlendMode::ColorDodge),
            b"ColorBurn" => Some(BlendMode::ColorBurn),
            b"HardLight" => Some(BlendMode::HardLight),
            b"SoftLight" => Some(BlendMode::SoftLight),
            b"Difference" => Some(BlendMode::Difference),
            b"Exclusion" => Some(BlendMode::Exclusion),
            b"Hue" => Some(BlendMode::Hue),
            b"Saturation" => Some(BlendMode::Saturation),
            b"Color" => Some(BlendMode::Color),
            b"Luminosity" => Some(BlendMode::Luminosity),
            _ => None,
        }
    }

    pub fn from_name(name: &[u8]) -> Self {
        Self::from_name_opt(name).unwrap_or(BlendMode::Normal)
    }
}

#[inline(always)]
fn blend_channel(mode: BlendMode, b: f32, s: f32) -> f32 {
    match mode {
        BlendMode::Normal => s,
        BlendMode::Multiply => b * s,
        BlendMode::Screen => b + s - b * s,
        BlendMode::Overlay => {
            if b <= 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        BlendMode::Darken => b.min(s),
        BlendMode::Lighten => b.max(s),
        BlendMode::ColorDodge => {
            if b == 0.0 {
                0.0
            } else if s >= 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if b >= 1.0 {
                1.0
            } else if s <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }
        BlendMode::HardLight => {
            if s <= 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        BlendMode::SoftLight => {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 {
                    ((16.0 * b - 12.0) * b + 4.0) * b
                } else {
                    b.sqrt()
                };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }
        BlendMode::Difference => (b - s).abs(),
        BlendMode::Exclusion => b + s - 2.0 * b * s,
        _ => s,
    }
}

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let d = l - n;
        if d > 1e-6 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * l) / d;
            }
        }
    }
    if x > 1.0 {
        let d = x - l;
        if d > 1e-6 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * (1.0 - l)) / d;
            }
        }
    }
    c
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

/// ISO 32000-1 §11.3.5 `SetSat(C, s)`: scales the middle component proportionally
/// between the minimum (set to 0) and maximum (set to `s`) channels.
#[inline]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let (r, g, b) = (c[0], c[1], c[2]);
    let (i_min, i_mid, i_max) = if r <= g {
        if g <= b {
            (0, 1, 2)
        } else if r <= b {
            (0, 2, 1)
        } else {
            (2, 0, 1)
        }
    } else if r <= b {
        (1, 0, 2)
    } else if g <= b {
        (1, 2, 0)
    } else {
        (2, 1, 0)
    };
    let span = c[i_max] - c[i_min];
    if span <= 0.0 {
        return [0.0; 3];
    }
    let mut result = [0.0f32; 3];
    result[i_mid] = (c[i_mid] - c[i_min]) * s / span;
    result[i_max] = s;
    result
}

#[inline]
pub fn blend_rgb(mode: BlendMode, b: [f32; 3], s: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Normal => s,
        BlendMode::Hue => set_lum(set_sat(s, sat(b)), lum(b)),
        BlendMode::Saturation => set_lum(set_sat(b, sat(s)), lum(b)),
        BlendMode::Color => set_lum(s, lum(b)),
        BlendMode::Luminosity => set_lum(b, lum(s)),
        _ => [
            blend_channel(mode, b[0], s[0]),
            blend_channel(mode, b[1], s[1]),
            blend_channel(mode, b[2], s[2]),
        ],
    }
}

/// Soft mask buffer (one `f32` alpha in `0..=1` per pixel), tightly cropped to the
/// `/G` Form XObject's device bounding box to avoid full-page allocations at 4000px!
#[derive(Clone)]
pub struct SoftMask {
    pub width: usize,
    pub height: usize,
    pub origin_x: usize,
    pub origin_y: usize,
    pub crop_w: usize,
    pub crop_h: usize,
    pub outside_val: f32,
    /// When `Some(v)`, every pixel inside `[origin_x..origin_x+crop_w, origin_y..origin_y+crop_h)`
    /// has constant mask value `v` (`alpha` is empty — zero full-page raster/alloc for uniform masks!).
    pub uniform_inside: Option<f32>,
    /// Non-zero when `/G` rendering was deferred until the first painted object's bounding box is known.
    pub lazy_id: u32,
    pub alpha: Vec<f32>,
}

impl SoftMask {
    #[inline(always)]
    pub fn sample(&self, px: usize, py: usize) -> f32 {
        if px >= self.origin_x
            && px < self.origin_x + self.crop_w
            && py >= self.origin_y
            && py < self.origin_y + self.crop_h
        {
            if let Some(v) = self.uniform_inside {
                v
            } else {
                self.alpha[(py - self.origin_y) * self.crop_w + (px - self.origin_x)]
            }
        } else {
            self.outside_val
        }
    }

    #[inline(always)]
    pub fn sample_idx(&self, idx: usize) -> f32 {
        if self.origin_x == 0
            && self.origin_y == 0
            && self.crop_w == self.width
            && self.crop_h == self.height
        {
            if let Some(v) = self.uniform_inside {
                v
            } else {
                self.alpha[idx]
            }
        } else if self.width == 0 {
            self.outside_val
        } else {
            let py = idx / self.width;
            let px = idx - py * self.width;
            self.sample(px, py)
        }
    }
}

impl Drop for SoftMask {
    fn drop(&mut self) {
        if self.alpha.capacity() >= crate::render::raster::COVERAGE_POOL_MIN {
            crate::render::raster::recycle_coverage_buffer(std::mem::take(&mut self.alpha));
        }
    }
}

/// Process-wide pool of reusable `[f32; 4]` group, soft-mask, pattern, and parallel-wave buffers.
/// Eliminates kernel `mach_vm_allocate` / zero-fill page-fault storms and `mach_vm_deallocate`
/// TLB shootdowns across consecutive transparency groups and multi-page interactive sessions.
static GROUP_PIXEL_POOL: std::sync::Mutex<Vec<Vec<[f32; 4]>>> = std::sync::Mutex::new(Vec::new());
pub(crate) const F32X4_POOL_MIN: usize = 4 * 1024;
const F32X4_POOL_MAX_SINGLE: usize = 17_000_000;
#[cfg(target_arch = "wasm32")]
const F32X4_POOL_MAX_LEN: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const F32X4_POOL_MAX_LEN: usize = 16;
#[cfg(target_arch = "wasm32")]
const F32X4_POOL_MAX_TOTAL: usize = 4 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const F32X4_POOL_MAX_TOTAL: usize = 18 * 1024 * 1024;

/// Obtain a `Vec<[f32; 4]>` of length `len` with unspecified contents (caller overwrites all `0..len`).
pub(crate) fn take_f32x4_buffer(len: usize) -> Vec<[f32; 4]> {
    if (F32X4_POOL_MIN..=F32X4_POOL_MAX_SINGLE).contains(&len) {
        let mut pool = GROUP_PIXEL_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<usize> = None;
        for (i, b) in pool.iter().enumerate() {
            if b.capacity() >= len
                && b.capacity() <= len.saturating_mul(4)
                && best.map_or(true, |j| b.capacity() < pool[j].capacity())
            {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            let mut v = pool.swap_remove(i);
            drop(pool);
            unsafe {
                v.set_len(len);
            }
            return v;
        }
    }
    let mut v = Vec::with_capacity(len);
    unsafe {
        v.set_len(len);
    }
    v
}

/// Obtain a `Vec<[f32; 4]>` of length `len` initialized to `val` across all `0..len` elements.
pub(crate) fn take_filled_f32x4_buffer(len: usize, val: [f32; 4]) -> Vec<[f32; 4]> {
    let mut buf = take_f32x4_buffer(len);
    if len >= 65_536 && crate::pool::available_threads() >= 2 {
        let nt = crate::pool::available_threads();
        let chunk = ((len + nt - 1) / nt).max(8_192);
        let nb = (len + chunk - 1) / chunk;
        let dst_ptr = buf.as_mut_ptr() as usize;
        crate::pool::parallel_for(nb, |tid| {
            let p0 = tid * chunk;
            let p1 = (p0 + chunk).min(len);
            if p0 < p1 {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut [f32; 4]).add(p0), p1 - p0)
                };
                sl.fill(val);
            }
        });
    } else {
        buf.fill(val);
    }
    buf
}

/// Return a `Vec<[f32; 4]>` buffer to `GROUP_PIXEL_POOL` for reuse.
pub(crate) fn recycle_f32x4_buffer(mut v: Vec<[f32; 4]>) {
    let cap = v.capacity();
    if !(F32X4_POOL_MIN..=F32X4_POOL_MAX_SINGLE).contains(&cap) {
        return;
    }
    unsafe {
        v.set_len(0);
    }
    let mut pool = GROUP_PIXEL_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let held: usize = pool.iter().map(|b| b.capacity()).sum();
    if pool.len() < F32X4_POOL_MAX_LEN && held + cap <= F32X4_POOL_MAX_TOTAL {
        pool.push(v);
    }
}

pub(crate) fn clear_f32x4_pool() {
    let mut pool = GROUP_PIXEL_POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.clear();
    pool.shrink_to_fit();
}

/// Floating-point RGBA surface supporting PDF 1.4 isolated, non-isolated, and knockout transparency groups.
pub struct Surface {
    pub width: usize,
    pub height: usize,
    /// Straight-alpha `[r, g, b, a]` per pixel (empty while in Direct RGB8 fast-canvas mode).
    pub pixels: Vec<[f32; 4]>,
    /// Direct opaque RGB8 fast-canvas (`width * height * 3` bytes, 5.3× smaller than `[f32; 4]`,
    /// zero-copy `to_pixmap()`!). Automatically promotes to `pixels` (`f32`) if non-Normal blend,
    /// soft mask, knockout, or non-isolated transparency is used.
    pub rgb8: Option<Vec<u8>>,
    /// Initial backdrop snapshot for non-isolated and/or knockout groups.
    pub initial_backdrop: Option<Vec<[f32; 4]>>,
    /// Accumulated group shape `f_g` (for knockout & non-isolated backdrop removal).
    pub group_shape: Option<Vec<f32>>,
    /// Accumulated group alpha `alpha_g` (for non-isolated backdrop removal).
    pub group_alpha: Option<Vec<f32>>,
    pub isolated: bool,
    pub knockout: bool,
    /// Deferred uniform background fill (avoids double-writing when page starts with a full-page rect!).
    pub pending_bg: Option<[f32; 4]>,
    /// When `true`, `pixels` stores premultiplied `[r*a, g*a, b*a, a]` (zero floating-point divisions!).
    pub premul: bool,
    /// Inclusive-exclusive range of rows `[dirty_y0..dirty_y1)` touched in `pixels` (for fast dirty-band clear & composite!).
    pub dirty_y0: usize,
    pub dirty_y1: usize,
}

impl Drop for Surface {
    fn drop(&mut self) {
        if self.pixels.capacity() >= F32X4_POOL_MIN {
            recycle_f32x4_buffer(std::mem::take(&mut self.pixels));
        }
        if let Some(b0) = self.initial_backdrop.take() {
            if b0.capacity() >= F32X4_POOL_MIN {
                recycle_f32x4_buffer(b0);
            }
        }
        if let Some(ga) = self.group_alpha.take() {
            if ga.capacity() >= crate::render::raster::COVERAGE_POOL_MIN {
                crate::render::raster::recycle_coverage_buffer(ga);
            }
        }
        if let Some(gs) = self.group_shape.take() {
            if gs.capacity() >= crate::render::raster::COVERAGE_POOL_MIN {
                crate::render::raster::recycle_coverage_buffer(gs);
            }
        }
    }
}

/// Fast Porter-Duff SrcOver pixel blend onto `[f32; 4]` (zero divisions when `premul == true`!).
#[inline(always)]
pub fn blend_f32_pixel(p: &mut [f32; 4], rgb: [f32; 3], a_s: f32, premul: bool) {
    if a_s <= 0.0 || !a_s.is_finite() {
        return;
    }
    if a_s >= 0.99999 {
        *p = [rgb[0], rgb[1], rgb[2], 1.0];
    } else if premul {
        let k = 1.0 - a_s;
        p[0] = p[0] * k + rgb[0] * a_s;
        p[1] = p[1] * k + rgb[1] * a_s;
        p[2] = p[2] * k + rgb[2] * a_s;
        p[3] = p[3] * k + a_s;
    } else {
        let a_b = p[3];
        let a_r = a_b + a_s - a_b * a_s;
        let inv = 1.0 / a_r;
        let kb = a_b * (1.0 - a_s);
        p[0] = (kb * p[0] + a_s * rgb[0]) * inv;
        p[1] = (kb * p[1] + a_s * rgb[1]) * inv;
        p[2] = (kb * p[2] + a_s * rgb[2]) * inv;
        p[3] = a_r;
    }
}

/// Fast fill of a packed RGB8 byte slice with `[r, g, b]` using a 24-byte tiled pattern (or `fill` if gray).
#[inline]
pub fn fill_rgb8_slice(buf: &mut [u8], r: u8, g: u8, b: u8) {
    if r == g && g == b {
        buf.fill(r);
        return;
    }
    let pat: [u8; 24] = [
        r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b,
    ];
    let mut chunks = buf.chunks_exact_mut(24);
    for c in &mut chunks {
        c.copy_from_slice(&pat);
    }
    for px in chunks.into_remainder().chunks_exact_mut(3) {
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
}

/// Fast opaque-destination alpha blend of `[sr, sg, sb]` with `a_s in (0..=1)` onto `dst: &mut [u8; 3]`.
#[inline(always)]
pub fn blend_rgb8_pixel(dst: &mut [u8], sr: f32, sg: f32, sb: f32, a_s: f32) {
    if a_s >= 0.99999 {
        dst[0] = (sr * 255.0 + 0.5) as u8;
        dst[1] = (sg * 255.0 + 0.5) as u8;
        dst[2] = (sb * 255.0 + 0.5) as u8;
    } else {
        let inv = 1.0 - a_s;
        let a255 = a_s * 255.0;
        dst[0] = (dst[0] as f32 * inv + sr * a255 + 0.5) as u8;
        dst[1] = (dst[1] as f32 * inv + sg * a255 + 0.5) as u8;
        dst[2] = (dst[2] as f32 * inv + sb * a255 + 0.5) as u8;
    }
}

impl Surface {
    pub fn new_opaque_white(width: usize, height: usize) -> Self {
        Self::new_opaque_white_rgb8(width, height)
    }

    /// Create a Direct Opaque RGB8 fast-canvas (`3 bytes/px`, zero-copy `to_pixmap()`, deferred bg fill!).
    pub fn new_opaque_white_rgb8(width: usize, height: usize) -> Self {
        Self::new_opaque_white_rgb8_reused(width, height, Vec::new())
    }

    /// Reuse an existing RGB8 page buffer across consecutive pages (zero `mmap`/page-fault overhead!).
    /// Defers the white fill via `pending_bg` so full-page background rects skip double-filling 34 MB
    /// and `ensure_bg()` fills in parallel across all CPU cores!
    pub fn new_opaque_white_rgb8_reused(width: usize, height: usize, mut rgb8: Vec<u8>) -> Self {
        let byte_len = width.saturating_mul(height).saturating_mul(3);
        rgb8.clear();
        rgb8.reserve(byte_len);
        unsafe {
            rgb8.set_len(byte_len);
        }
        Self {
            width,
            height,
            pixels: Vec::new(),
            rgb8: Some(rgb8),
            initial_backdrop: None,
            group_shape: None,
            group_alpha: None,
            isolated: true,
            knockout: false,
            pending_bg: Some([1.0, 1.0, 1.0, 1.0]),
            premul: false,
            dirty_y0: 0,
            dirty_y1: height,
        }
    }

    /// Create a transparent isolated `f32` page group surface (ISO 32000-1 §11.4.7) that starts
    /// with alpha = 0 so paper white never participates in non-Normal blend modes (`fusion_papel`),
    /// and composites over white paper in `to_pixmap()`.
    pub fn new_transparent_f32_reused(
        width: usize,
        height: usize,
        mut pixels: Vec<[f32; 4]>,
    ) -> Self {
        let n = width.saturating_mul(height);
        if pixels.capacity() < n {
            if pixels.capacity() >= F32X4_POOL_MIN {
                recycle_f32x4_buffer(pixels);
            }
            pixels = take_f32x4_buffer(n);
        } else {
            unsafe {
                pixels.set_len(n);
            }
        }
        Self {
            width,
            height,
            pixels,
            rgb8: None,
            initial_backdrop: None,
            group_shape: None,
            group_alpha: None,
            isolated: true,
            knockout: false,
            pending_bg: Some([0.0, 0.0, 0.0, 0.0]),
            premul: false,
            dirty_y0: 0,
            dirty_y1: height,
        }
    }

    #[inline(always)]
    pub fn mark_dirty_rows(&mut self, y0: usize, y1: usize) {
        if y0 < self.dirty_y0 {
            self.dirty_y0 = y0;
        }
        if y1 > self.dirty_y1 {
            self.dirty_y1 = y1;
        }
    }

    pub fn new_opaque_white_with_buf(width: usize, height: usize, mut pixels: Vec<[f32; 4]>) -> Self {
        let n = width.saturating_mul(height);
        pixels.clear();
        pixels.resize(n, [1.0, 1.0, 1.0, 1.0]);
        Self {
            width,
            height,
            pixels,
            rgb8: None,
            initial_backdrop: None,
            group_shape: None,
            group_alpha: None,
            isolated: true,
            knockout: false,
            pending_bg: None,
            premul: false,
            dirty_y0: 0,
            dirty_y1: height,
        }
    }

    /// Materialize any deferred uniform background fill into the active pixel buffer (`rgb8` or `pixels`).
    #[inline(always)]
    pub fn ensure_bg(&mut self) {
        let Some(bg) = self.pending_bg.take() else {
            return;
        };
        #[cfg(feature = "trace")]
        let _trace_bg = crate::trace::Phase::new("canvas: background fill");
        if let Some(ref mut rgb) = self.rgb8 {
            let r = (bg[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (bg[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (bg[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let n_px = self.width * self.height;
            if n_px >= 65_536 {
                let n_threads = crate::pool::num_threads();
                let px_per = (n_px + n_threads - 1) / n_threads;
                let n_chunks = (n_px + px_per - 1) / px_per;
                let base_ptr = rgb.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_chunks, |tid| {
                    let start_px = tid * px_per;
                    let cnt_px = (n_px - start_px).min(px_per);
                    unsafe {
                        let s = std::slice::from_raw_parts_mut(
                            (base_ptr as *mut u8).add(start_px * 3),
                            cnt_px * 3,
                        );
                        fill_rgb8_slice(s, r, g, b);
                    }
                });
            } else {
                fill_rgb8_slice(rgb, r, g, b);
            }
            return;
        }
        let n = self.pixels.len();
        if n >= 65_536 {
            let n_threads = crate::pool::num_threads();
            let chunk_len = (n + n_threads - 1) / n_threads;
            let n_chunks = (n + chunk_len - 1) / chunk_len;
            let base_ptr = self.pixels.as_mut_ptr() as usize;
            crate::pool::parallel_for(n_chunks, |tid| {
                let start = tid * chunk_len;
                let cnt = (n - start).min(chunk_len);
                unsafe {
                    let s = std::slice::from_raw_parts_mut(
                        (base_ptr as *mut [f32; 4]).add(start),
                        cnt,
                    );
                    s.fill(bg);
                }
            });
        } else {
            self.pixels.fill(bg);
        }
    }

    /// Promote Direct RGB8 fast-canvas into full `[f32; 4]` RGBA mode (no-op if already `f32`).
    #[inline]
    pub fn promote_to_f32(&mut self) {
        let Some(rgb) = self.rgb8.take() else {
            self.ensure_bg();
            return;
        };
        let n = self.width * self.height;
        if self.pixels.capacity() >= F32X4_POOL_MIN {
            recycle_f32x4_buffer(std::mem::take(&mut self.pixels));
        }
        self.pixels = take_f32x4_buffer(n);
        if let Some(bg) = self.pending_bg.take() {
            if n >= 65_536 {
                let n_threads = crate::pool::num_threads();
                let chunk_len = (n + n_threads - 1) / n_threads;
                let n_chunks = (n + chunk_len - 1) / chunk_len;
                let base_ptr = self.pixels.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_chunks, |tid| {
                    let start = tid * chunk_len;
                    let cnt = (n - start).min(chunk_len);
                    unsafe {
                        let s = std::slice::from_raw_parts_mut(
                            (base_ptr as *mut [f32; 4]).add(start),
                            cnt,
                        );
                        s.fill(bg);
                    }
                });
            } else {
                self.pixels.fill(bg);
            }
            return;
        }
        const INV255: f32 = 1.0 / 255.0;
        if n >= 65_536 {
            let n_threads = crate::pool::num_threads();
            let px_per = (n + n_threads - 1) / n_threads;
            let n_chunks = (n + px_per - 1) / px_per;
            let dst_ptr = self.pixels.as_mut_ptr() as usize;
            let src_ref = rgb.as_slice();
            crate::pool::parallel_for(n_chunks, |tid| {
                let start = tid * px_per;
                let cnt = (n - start).min(px_per);
                let src = &src_ref[start * 3..(start + cnt) * 3];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut [f32; 4]).add(start), cnt)
                };
                for (d, s) in dst.iter_mut().zip(src.chunks_exact(3)) {
                    *d = [
                        s[0] as f32 * INV255,
                        s[1] as f32 * INV255,
                        s[2] as f32 * INV255,
                        1.0,
                    ];
                }
            });
        } else {
            for (d, s) in self.pixels.iter_mut().zip(rgb.chunks_exact(3)) {
                *d = [
                    s[0] as f32 * INV255,
                    s[1] as f32 * INV255,
                    s[2] as f32 * INV255,
                    1.0,
                ];
            }
        }
    }

    pub fn new_group(parent: &Surface, isolated: bool, knockout: bool) -> Self {
        Self::new_group_cropped(parent, isolated, knockout, 0, 0, parent.width, parent.height)
    }

    /// Allocate a tightly cropped transparency group surface covering only `[x0..x0+gw, y0..y0+gh)`!
    /// Uses zero-copy backdrop elision (`initial_backdrop = None` when `!knockout`, reading `b0`
    /// directly from the frozen parent in `composite_group_cropped`), zero `group_shape`, and
    /// multi-core parallel backdrop initialization directly from `parent.rgb8` without promoting
    /// the parent canvas to 192 MB `f32`!
    pub fn new_group_cropped(
        parent: &Surface,
        isolated: bool,
        knockout: bool,
        x0: usize,
        y0: usize,
        gw: usize,
        gh: usize,
    ) -> Self {
        let n = gw * gh;
        let pixels = if isolated {
            take_filled_f32x4_buffer(n, [0.0, 0.0, 0.0, 0.0])
        } else if parent.knockout {
            // ISO 32000-1 §11.4.6: A nested non-isolated group inside a knockout parent group
            // MUST inherit the parent knockout group's INITIAL backdrop `C_0` (NOT `parent.pixels`,
            // which already contains earlier sibling elements that this nested group knocks out!).
            if let Some(ref b0) = parent.initial_backdrop {
                let mut buf = take_f32x4_buffer(n);
                let pw = parent.width;
                let src_sl = b0.as_slice();
                for dy in 0..gh {
                    let src_off = (y0 + dy) * pw + x0;
                    buf[dy * gw..(dy + 1) * gw].copy_from_slice(&src_sl[src_off..src_off + gw]);
                }
                buf
            } else {
                take_filled_f32x4_buffer(n, [0.0, 0.0, 0.0, 0.0])
            }
        } else if let Some(bg) = parent.pending_bg {
            take_filled_f32x4_buffer(n, bg)
        } else if let Some(ref src_rgb8) = parent.rgb8 {
            const INV255: f32 = 1.0 / 255.0;
            let mut buf = take_f32x4_buffer(n);
            let pw = parent.width;
            let src_sl = src_rgb8.as_slice();
            let dst_ptr = buf.as_mut_ptr() as usize;
            let do_rows = |dy0: usize, dy1: usize| {
                for dy in dy0..dy1 {
                    let s_off = ((y0 + dy) * pw + x0) * 3;
                    let src_row = &src_sl[s_off..s_off + gw * 3];
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut [f32; 4]).add(dy * gw),
                            gw,
                        )
                    };
                    for (px, out) in src_row.chunks_exact(3).zip(dst_row.iter_mut()) {
                        *out = [
                            px[0] as f32 * INV255,
                            px[1] as f32 * INV255,
                            px[2] as f32 * INV255,
                            1.0,
                        ];
                    }
                }
            };
            if n >= 65_536 && gh >= 16 && crate::pool::available_threads() >= 2 {
                let nt = crate::pool::available_threads().min(gh);
                let rpb = (gh + nt - 1) / nt;
                let nb = (gh + rpb - 1) / rpb;
                crate::pool::parallel_for(nb, |tid| {
                    let dy0 = tid * rpb;
                    let dy1 = (dy0 + rpb).min(gh);
                    do_rows(dy0, dy1);
                });
            } else {
                do_rows(0, gh);
            }
            buf
        } else {
            let mut buf = take_f32x4_buffer(n);
            let pw = parent.width;
            let src_sl = parent.pixels.as_slice();
            let dst_ptr = buf.as_mut_ptr() as usize;
            let do_rows = |dy0: usize, dy1: usize| {
                for dy in dy0..dy1 {
                    let src_off = (y0 + dy) * pw + x0;
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut [f32; 4]).add(dy * gw),
                            gw,
                        )
                    };
                    dst_row.copy_from_slice(&src_sl[src_off..src_off + gw]);
                }
            };
            if n >= 65_536 && gh >= 16 && crate::pool::available_threads() >= 2 {
                let nt = crate::pool::available_threads().min(gh);
                let rpb = (gh + nt - 1) / nt;
                let nb = (gh + rpb - 1) / rpb;
                crate::pool::parallel_for(nb, |tid| {
                    let dy0 = tid * rpb;
                    let dy1 = (dy0 + rpb).min(gh);
                    do_rows(dy0, dy1);
                });
            } else {
                do_rows(0, gh);
            }
            buf
        };
        // Knockout groups AND non-isolated children of knockout groups need an explicit
        // `initial_backdrop` copy (the latter removes the parent's initial backdrop `C_0`,
        // not `parent.pixels`!). Non-knockout children of non-knockout parents read `b0`
        // directly from the frozen parent in `composite_group_cropped`!
        let initial_backdrop = if (knockout || parent.knockout) && !isolated {
            let mut b0 = take_f32x4_buffer(n);
            b0.copy_from_slice(&pixels);
            Some(b0)
        } else {
            None
        };
        let group_shape = if parent.knockout || parent.group_shape.is_some() {
            let mut gs = crate::render::raster::take_coverage_buffer(n);
            gs.fill(0.0);
            Some(gs)
        } else {
            None
        };
        let group_alpha = if !isolated {
            let mut buf = crate::render::raster::take_coverage_buffer(n);
            if n >= 65_536 && gh >= 16 && crate::pool::available_threads() >= 2 {
                let nt = crate::pool::available_threads().min(gh);
                let rpb = (gh + nt - 1) / nt;
                let nb = (gh + rpb - 1) / rpb;
                let dst_ptr = buf.as_mut_ptr() as usize;
                crate::pool::parallel_for(nb, |tid| {
                    let dy0 = tid * rpb;
                    let dy1 = (dy0 + rpb).min(gh);
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut f32).add(dy0 * gw),
                            (dy1 - dy0) * gw,
                        )
                    };
                    sl.fill(0.0);
                });
            } else {
                buf.fill(0.0);
            }
            Some(buf)
        } else {
            None
        };
        Self {
            width: gw,
            height: gh,
            pixels,
            rgb8: None,
            initial_backdrop,
            group_shape,
            group_alpha,
            isolated,
            knockout,
            pending_bg: None,
            premul: false,
            dirty_y0: 0,
            dirty_y1: gh,
        }
    }

    /// Composite a single object pixel `(src_rgb, src_shape, src_opacity)` at index `idx`.
    /// Follows ISO 32000 §11.3.4 / §11.4.6 (including knockout groups!).
    #[inline(always)]
    pub fn composite_pixel(
        &mut self,
        idx: usize,
        src_rgb: [f32; 3],
        shape: f32,
        opacity: f32,
        mode: BlendMode,
        smask: Option<&SoftMask>,
    ) {
        let mut f_s = shape.clamp(0.0, 1.0);
        if f_s <= 0.0 {
            return;
        }
        let mut q_s = opacity.clamp(0.0, 1.0);
        if let Some(sm) = smask {
            q_s *= sm.sample_idx(idx);
        }
        let a_s = f_s * q_s;
        if a_s <= 0.0 && !self.knockout {
            return;
        }

        // Fast direct RGB8 path for opaque isolated normal-blend root canvas!
        if self.rgb8.is_some() {
            if mode == BlendMode::Normal && !self.knockout && self.isolated {
                self.ensure_bg();
                if let Some(ref mut rgb) = self.rgb8 {
                    let off = idx * 3;
                    blend_rgb8_pixel(&mut rgb[off..off + 3], src_rgb[0], src_rgb[1], src_rgb[2], a_s);
                }
                return;
            }
            self.promote_to_f32();
        }

        if self.knockout {
            // ISO 32000 §11.4.6 Knockout Group compositing:
            // Blend object against the group's INITIAL backdrop C_0, then replace previous
            // group content weighted by f_s!
            let b0 = self
                .initial_backdrop
                .as_ref()
                .map(|v| v[idx])
                .unwrap_or([0.0, 0.0, 0.0, 0.0]);
            let prev = self.pixels[idx];
            let blended = blend_rgb(mode, [b0[0], b0[1], b0[2]], src_rgb);
            // Source color blended with initial backdrop:
            // C_t = (1 - a_0) * C_s + a_0 * B(C_0, C_s)
            let a_0 = b0[3];
            let c_t = [
                (1.0 - a_0) * src_rgb[0] + a_0 * blended[0],
                (1.0 - a_0) * src_rgb[1] + a_0 * blended[1],
                (1.0 - a_0) * src_rgb[2] + a_0 * blended[2],
            ];
            // Combine object with initial backdrop using object opacity q_s (producing temporary backdrop+obj):
            // a_t = a_0 + q_s - a_0 * q_s
            let a_t = a_0 + q_s - a_0 * q_s;
            let p_t = [
                (1.0 - q_s) * a_0 * b0[0] + q_s * c_t[0],
                (1.0 - q_s) * a_0 * b0[1] + q_s * c_t[1],
                (1.0 - q_s) * a_0 * b0[2] + q_s * c_t[2],
            ];
            // Now interpolate between previous group state and (b0 + obj) by shape f_s:
            let a_r = (1.0 - f_s) * prev[3] + f_s * a_t;
            if a_r > 1e-6 {
                let pr = [
                    (1.0 - f_s) * prev[3] * prev[0] + f_s * p_t[0],
                    (1.0 - f_s) * prev[3] * prev[1] + f_s * p_t[1],
                    (1.0 - f_s) * prev[3] * prev[2] + f_s * p_t[2],
                ];
                self.pixels[idx] = [
                    (pr[0] / a_r).clamp(0.0, 1.0),
                    (pr[1] / a_r).clamp(0.0, 1.0),
                    (pr[2] / a_r).clamp(0.0, 1.0),
                    a_r.clamp(0.0, 1.0),
                ];
            } else {
                self.pixels[idx] = [0.0, 0.0, 0.0, 0.0];
            }
            if let Some(gs) = self.group_shape.as_mut() {
                gs[idx] = gs[idx] + f_s - gs[idx] * f_s;
            }
            if let Some(ga) = self.group_alpha.as_mut() {
                ga[idx] = (1.0 - f_s) * ga[idx] + f_s * q_s;
            }
            return;
        }

        // Standard (non-knockout) PDF compositing
        if self.premul && mode == BlendMode::Normal {
            let y = idx / self.width;
            self.mark_dirty_rows(y, y + 1);
            blend_f32_pixel(&mut self.pixels[idx], src_rgb, a_s, true);
            if let Some(gs) = self.group_shape.as_mut() {
                f_s = f_s.clamp(0.0, 1.0);
                gs[idx] = gs[idx] + f_s - gs[idx] * f_s;
            }
            if let Some(ga) = self.group_alpha.as_mut() {
                ga[idx] = ga[idx] + a_s - ga[idx] * a_s;
            }
            return;
        }
        self.dirty_y0 = 0;
        self.dirty_y1 = self.height;
        let dst = self.pixels[idx];
        let a_b = dst[3];
        let a_r = a_b + a_s - a_b * a_s;
        if a_r <= 1e-7 {
            return;
        }
        let blended = if mode == BlendMode::Normal || a_b <= 1e-7 {
            src_rgb
        } else {
            blend_rgb(mode, [dst[0], dst[1], dst[2]], src_rgb)
        };
        let inv_ar = 1.0 / a_r;
        let k_b = (1.0 - a_s) * a_b;
        let k_s_plain = (1.0 - a_b) * a_s;
        let k_s_blend = a_b * a_s;
        self.pixels[idx] = [
            ((k_b * dst[0] + k_s_plain * src_rgb[0] + k_s_blend * blended[0]) * inv_ar)
                .clamp(0.0, 1.0),
            ((k_b * dst[1] + k_s_plain * src_rgb[1] + k_s_blend * blended[1]) * inv_ar)
                .clamp(0.0, 1.0),
            ((k_b * dst[2] + k_s_plain * src_rgb[2] + k_s_blend * blended[2]) * inv_ar)
                .clamp(0.0, 1.0),
            a_r.clamp(0.0, 1.0),
        ];

        if let Some(gs) = self.group_shape.as_mut() {
            f_s = f_s.clamp(0.0, 1.0);
            gs[idx] = gs[idx] + f_s - gs[idx] * f_s;
        }
        if let Some(ga) = self.group_alpha.as_mut() {
            ga[idx] = ga[idx] + a_s - ga[idx] * a_s;
        }
    }

    /// Composite a completed child group surface back onto `self` (ISO 32000 §11.4.4–§11.4.5).
    pub fn composite_group(
        &mut self,
        child: &Surface,
        group_opacity: f32,
        mode: BlendMode,
        smask: Option<&SoftMask>,
    ) {
        self.composite_group_cropped(child, 0, 0, group_opacity, mode, smask);
    }

    /// Composite a cropped child group surface anchored at `(ox, oy)` back onto `self`.
    /// Uses multi-core parallel band compositing for large groups (e.g. 4000px InDesign pages)
    /// and a zero-promotion Direct RGB8 path for opaque isolated `Normal`/`Multiply` groups!
    pub fn composite_group_cropped(
        &mut self,
        child: &Surface,
        ox: usize,
        oy: usize,
        group_opacity: f32,
        mode: BlendMode,
        smask: Option<&SoftMask>,
    ) {
        let cw = child.width;
        let ch = child.height;
        if cw == 0 || ch == 0 {
            return;
        }
        let pw = self.width;
        let q_g = group_opacity.clamp(0.0, 1.0);

        // Zero-promotion Direct RGB8 fast-path (parallelized across cores!):
        // When parent is opaque Direct RGB8 (`isolated && !knockout`), compose BOTH isolated AND
        // non-isolated child groups with ANY BlendMode directly onto `self.rgb8` without ever
        // promoting the 16M-pixel `@4000` parent canvas to 192 MB `f32`!
        if self.rgb8.is_some() && self.isolated && !self.knockout {
            self.ensure_bg();
            if let Some(ref mut dst_rgb8) = self.rgb8 {
                let child_px = child.pixels.as_slice();
                let child_iso = child.isolated;
                let cga_opt = child.group_alpha.as_deref();
                let is_normal = mode == BlendMode::Normal;
                let is_mul = mode == BlendMode::Multiply;
                let area = cw.saturating_mul(ch);
                let do_band = |dy0: usize, dy1: usize, dst_ptr: usize| {
                    const INV255: f32 = 1.0 / 255.0;
                    if child_iso {
                        if is_normal && smask.is_none() {
                            for dy in dy0..dy1 {
                                let crow = dy * cw;
                                let prow = (oy + dy) * pw + ox;
                                let c_slice = &child_px[crow..crow + cw];
                                let dst_row = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_ptr as *mut u8).add(prow * 3),
                                        cw * 3,
                                    )
                                };
                                for (dx, &cp) in c_slice.iter().enumerate() {
                                    if cp[3] <= 0.0 {
                                        continue;
                                    }
                                    let a_s = cp[3].clamp(0.0, 1.0) * q_g;
                                    if a_s <= 1e-6 {
                                        continue;
                                    }
                                    let o = dx * 3;
                                    if a_s >= 0.99999 {
                                        dst_row[o] = (cp[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        dst_row[o + 1] = (cp[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        dst_row[o + 2] = (cp[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    } else {
                                        blend_rgb8_pixel(&mut dst_row[o..o + 3], cp[0], cp[1], cp[2], a_s);
                                    }
                                }
                            }
                        } else {
                            for dy in dy0..dy1 {
                                let crow = dy * cw;
                                let prow = (oy + dy) * pw + ox;
                                for dx in 0..cw {
                                    let cp = child_px[crow + dx];
                                    if cp[3] <= 0.0 {
                                        continue;
                                    }
                                    let pidx = prow + dx;
                                    let mut a_s = cp[3].clamp(0.0, 1.0) * q_g;
                                    if let Some(sm) = smask {
                                        a_s *= sm.sample_idx(pidx);
                                    }
                                    if a_s <= 1e-6 {
                                        continue;
                                    }
                                    let off = pidx * 3;
                                    let p = unsafe {
                                        std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(off), 3)
                                    };
                                    if is_normal {
                                        blend_rgb8_pixel(p, cp[0], cp[1], cp[2], a_s);
                                    } else if is_mul {
                                        let dr = p[0] as f32 * INV255;
                                        let dg = p[1] as f32 * INV255;
                                        let db = p[2] as f32 * INV255;
                                        let inv = 1.0 - a_s;
                                        p[0] = ((dr * (inv + a_s * cp[0])).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        p[1] = ((dg * (inv + a_s * cp[1])).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        p[2] = ((db * (inv + a_s * cp[2])).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    } else {
                                        let dr = p[0] as f32 * INV255;
                                        let dg = p[1] as f32 * INV255;
                                        let db = p[2] as f32 * INV255;
                                        let b = blend_rgb(mode, [dr, dg, db], [cp[0], cp[1], cp[2]]);
                                        let inv = 1.0 - a_s;
                                        p[0] = ((dr * inv + b[0] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        p[1] = ((dg * inv + b[1] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                        p[2] = ((db * inv + b[2] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    }
                                }
                            }
                        }
                    } else if let Some(cga_buf) = cga_opt {
                        for dy in dy0..dy1 {
                            let crow = dy * cw;
                            let prow = (oy + dy) * pw + ox;
                            for dx in 0..cw {
                                let cidx = crow + dx;
                                let a_g = cga_buf[cidx];
                                if a_g <= 1e-6 {
                                    continue;
                                }
                                let pidx = prow + dx;
                                let mut a_s = a_g.clamp(0.0, 1.0) * q_g;
                                if let Some(sm) = smask {
                                    a_s *= sm.sample_idx(pidx);
                                }
                                if a_s <= 1e-6 {
                                    continue;
                                }
                                let off = pidx * 3;
                                let p = unsafe {
                                    std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(off), 3)
                                };
                                let dr = p[0] as f32 * INV255;
                                let dg = p[1] as f32 * INV255;
                                let db = p[2] as f32 * INV255;
                                let cn = child_px[cidx];
                                // ISO 32000-1 §11.4.5 backdrop removal with opaque parent (a_0 = 1.0)
                                let factor = (1.0 / a_g) - 1.0;
                                let cgr = (cn[0] + (cn[0] - dr) * factor).clamp(0.0, 1.0);
                                let cgg = (cn[1] + (cn[1] - dg) * factor).clamp(0.0, 1.0);
                                let cgb = (cn[2] + (cn[2] - db) * factor).clamp(0.0, 1.0);
                                let inv = 1.0 - a_s;
                                if is_normal {
                                    p[0] = ((cgr * a_s + dr * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[1] = ((cgg * a_s + dg * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[2] = ((cgb * a_s + db * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                } else if is_mul {
                                    p[0] = ((dr * (inv + a_s * cgr)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[1] = ((dg * (inv + a_s * cgg)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[2] = ((db * (inv + a_s * cgb)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                } else {
                                    let b = blend_rgb(mode, [dr, dg, db], [cgr, cgg, cgb]);
                                    p[0] = ((dr * inv + b[0] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[1] = ((dg * inv + b[1] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    p[2] = ((db * inv + b[2] * a_s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                }
                            }
                        }
                    }
                };
                let dst_ptr = dst_rgb8.as_mut_ptr() as usize;
                // Serial and parallel RGB8 bands share `do_band`, so a lower area gate keeps
                // the same pixels. 1811795 page 17 composites six ~45k groups onto RGB8.
                if area >= 16_384 && ch >= 16 && crate::pool::available_threads() >= 2 {
                    let nt = crate::pool::available_threads().min(ch);
                    let rpb = (ch + nt - 1) / nt;
                    let nb = (ch + rpb - 1) / rpb;
                    crate::pool::parallel_for(nb, |tid| {
                        let dy0 = tid * rpb;
                        let dy1 = (dy0 + rpb).min(ch);
                        do_band(dy0, dy1, dst_ptr);
                    });
                } else {
                    do_band(0, ch, dst_ptr);
                }
                return;
            }
        }

        // Parallel `f32` compositing path for large non-knockout groups (both isolated and non-isolated!)
        if !self.knockout
            && cw.saturating_mul(ch) >= 65_536
            && ch >= 16
            && crate::pool::available_threads() >= 2
        {
            self.promote_to_f32();
            if self.premul && mode == BlendMode::Normal {
                self.mark_dirty_rows(oy, oy + ch);
            } else {
                self.dirty_y0 = 0;
                self.dirty_y1 = self.height;
            }
            let premul = self.premul;
            let dst_ptr = self.pixels.as_mut_ptr() as usize;
            let gs_ptr = self.group_shape.as_mut().map_or(0usize, |v| v.as_mut_ptr() as usize);
            let ga_ptr = self.group_alpha.as_mut().map_or(0usize, |v| v.as_mut_ptr() as usize);
            let child_px = child.pixels.as_slice();
            let child_iso = child.isolated;
            let b0_opt = child.initial_backdrop.as_deref();
            let cgs_opt = child.group_shape.as_deref();
            let cga_opt = child.group_alpha.as_deref();
            let nt = crate::pool::available_threads().min(ch);
            let rpb = (ch + nt - 1) / nt;
            let nb = (ch + rpb - 1) / rpb;

            crate::pool::parallel_for(nb, |tid| {
                let dy0 = tid * rpb;
                let dy1 = (dy0 + rpb).min(ch);
                for dy in dy0..dy1 {
                    let crow = dy * cw;
                    let prow = (oy + dy) * pw + ox;
                    for dx in 0..cw {
                        let cidx = crow + dx;
                        let pidx = prow + dx;
                        let d = unsafe { &mut *(dst_ptr as *mut [f32; 4]).add(pidx) };
                        let (src_rgb, f_s, q_child) = if child_iso {
                            let cp = child_px[cidx];
                            let a_c = cp[3].clamp(0.0, 1.0);
                            if let Some(cgs) = cgs_opt {
                                let f_g = cgs[cidx].max(a_c).clamp(0.0, 1.0);
                                if f_g <= 1e-6 {
                                    continue;
                                }
                                ([cp[0], cp[1], cp[2]], f_g, (a_c / f_g).clamp(0.0, 1.0))
                            } else {
                                if a_c <= 0.0 {
                                    continue;
                                }
                                ([cp[0], cp[1], cp[2]], a_c, 1.0)
                            }
                        } else {
                            let Some(cga_buf) = cga_opt else { continue; };
                            let a_g = cga_buf[cidx];
                            let f_g = match cgs_opt {
                                Some(cgs) => cgs[cidx].max(a_g).clamp(0.0, 1.0),
                                None => a_g.clamp(0.0, 1.0),
                            };
                            if f_g <= 1e-6 {
                                continue;
                            }
                            let cg = if a_g > 1e-6 {
                                let cn = child_px[cidx];
                                let b0 = match b0_opt {
                                    Some(b0_buf) => b0_buf[cidx],
                                    None => *d,
                                };
                                let a_0 = b0[3];
                                let factor = (a_0 / a_g) - a_0;
                                [
                                    (cn[0] + (cn[0] - b0[0]) * factor).clamp(0.0, 1.0),
                                    (cn[1] + (cn[1] - b0[1]) * factor).clamp(0.0, 1.0),
                                    (cn[2] + (cn[2] - b0[2]) * factor).clamp(0.0, 1.0),
                                ]
                            } else {
                                [0.0, 0.0, 0.0]
                            };
                            let qc = if cgs_opt.is_some() {
                                (a_g / f_g).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            (cg, f_g, qc)
                        };
                        let mut q_s = q_child * q_g;
                        if let Some(sm) = smask {
                            q_s *= sm.sample_idx(pidx);
                        }
                        let a_s = f_s * q_s;
                        if a_s <= 0.0 && gs_ptr == 0 {
                            continue;
                        }
                        if a_s > 0.0 {
                            if premul && mode == BlendMode::Normal {
                                blend_f32_pixel(d, src_rgb, a_s, true);
                            } else {
                                let dst = *d;
                                let a_b = dst[3];
                                let a_r = a_b + a_s - a_b * a_s;
                                if a_r > 1e-7 {
                                    let blended = if mode == BlendMode::Normal || a_b <= 1e-7 {
                                        src_rgb
                                    } else {
                                        blend_rgb(mode, [dst[0], dst[1], dst[2]], src_rgb)
                                    };
                                    let inv_ar = 1.0 / a_r;
                                    let k_b = (1.0 - a_s) * a_b;
                                    let k_s_plain = (1.0 - a_b) * a_s;
                                    let k_s_blend = a_b * a_s;
                                    *d = [
                                        ((k_b * dst[0] + k_s_plain * src_rgb[0] + k_s_blend * blended[0]) * inv_ar)
                                            .clamp(0.0, 1.0),
                                        ((k_b * dst[1] + k_s_plain * src_rgb[1] + k_s_blend * blended[1]) * inv_ar)
                                            .clamp(0.0, 1.0),
                                        ((k_b * dst[2] + k_s_plain * src_rgb[2] + k_s_blend * blended[2]) * inv_ar)
                                            .clamp(0.0, 1.0),
                                        a_r.clamp(0.0, 1.0),
                                    ];
                                }
                            }
                        }
                        if gs_ptr != 0 {
                            let gs = unsafe { &mut *(gs_ptr as *mut f32).add(pidx) };
                            *gs = *gs + f_s - *gs * f_s;
                        }
                        if ga_ptr != 0 && a_s > 0.0 {
                            let ga = unsafe { &mut *(ga_ptr as *mut f32).add(pidx) };
                            *ga = *ga + a_s - *ga * a_s;
                        }
                    }
                }
            });
            return;
        }

        if child.isolated {
            let cgs_opt = child.group_shape.as_deref();
            for dy in 0..ch {
                let crow = dy * cw;
                let prow = (oy + dy) * pw + ox;
                for dx in 0..cw {
                    let cidx = crow + dx;
                    let cp = child.pixels[cidx];
                    if self.knockout || self.group_shape.is_some() {
                        if let Some(cgs) = cgs_opt {
                            let f_g = cgs[cidx].max(cp[3]).clamp(0.0, 1.0);
                            if f_g <= 1e-6 {
                                continue;
                            }
                            let q_child = (cp[3] / f_g).clamp(0.0, 1.0);
                            self.composite_pixel(
                                prow + dx,
                                [cp[0], cp[1], cp[2]],
                                f_g,
                                q_child * group_opacity,
                                mode,
                                smask,
                            );
                            continue;
                        }
                    }
                    if cp[3] > 0.0 {
                        self.composite_pixel(
                            prow + dx,
                            [cp[0], cp[1], cp[2]],
                            cp[3],
                            group_opacity,
                            mode,
                            smask,
                        );
                    }
                }
            }
        } else {
            let Some(ga_buf) = child.group_alpha.as_ref() else {
                return;
            };
            let b0_opt = child.initial_backdrop.as_deref();
            let cgs_opt = child.group_shape.as_deref();
            if b0_opt.is_none() {
                self.promote_to_f32();
            }
            for dy in 0..ch {
                let crow = dy * cw;
                let prow = (oy + dy) * pw + ox;
                for dx in 0..cw {
                    let cidx = crow + dx;
                    let a_g = ga_buf[cidx];
                    let pidx = prow + dx;
                    if self.knockout || self.group_shape.is_some() {
                        if let Some(cgs) = cgs_opt {
                            let f_g = cgs[cidx].max(a_g).clamp(0.0, 1.0);
                            if f_g <= 1e-6 {
                                continue;
                            }
                            let q_child = (a_g / f_g).clamp(0.0, 1.0);
                            let cg = if a_g > 1e-6 {
                                let cn = child.pixels[cidx];
                                let b0 = match b0_opt {
                                    Some(b0_buf) => b0_buf[cidx],
                                    None => self.pixels[pidx],
                                };
                                let a_0 = b0[3];
                                let factor = (a_0 / a_g) - a_0;
                                [
                                    (cn[0] + (cn[0] - b0[0]) * factor).clamp(0.0, 1.0),
                                    (cn[1] + (cn[1] - b0[1]) * factor).clamp(0.0, 1.0),
                                    (cn[2] + (cn[2] - b0[2]) * factor).clamp(0.0, 1.0),
                                ]
                            } else {
                                [0.0, 0.0, 0.0]
                            };
                            self.composite_pixel(pidx, cg, f_g, q_child * group_opacity, mode, smask);
                            continue;
                        }
                    }
                    if a_g <= 1e-6 {
                        continue;
                    }
                    let cn = child.pixels[cidx];
                    let b0 = match b0_opt {
                        Some(b0_buf) => b0_buf[cidx],
                        None => self.pixels[pidx],
                    };
                    let a_0 = b0[3];
                    let factor = (a_0 / a_g) - a_0;
                    let cg = [
                        (cn[0] + (cn[0] - b0[0]) * factor).clamp(0.0, 1.0),
                        (cn[1] + (cn[1] - b0[1]) * factor).clamp(0.0, 1.0),
                        (cn[2] + (cn[2] - b0[2]) * factor).clamp(0.0, 1.0),
                    ];
                    self.composite_pixel(pidx, cg, a_g, group_opacity, mode, smask);
                }
            }
        }
    }

    /// Convert to packed RGB8 `Pixmap` (ZERO-COPY 0.00ms when in Direct RGB8 fast-canvas mode!).
    pub fn to_pixmap(&mut self) -> crate::Pixmap {
        self.ensure_bg();
        if let Some(rgb) = self.rgb8.take() {
            return crate::Pixmap {
                width: self.width,
                height: self.height,
                rgb,
            };
        }
        let n = self.width * self.height;
        let mut rgb = Vec::with_capacity(n * 3);
        unsafe {
            rgb.set_len(n * 3);
        }
        if n >= 262_144 {
            let n_threads = crate::pool::num_threads();
            let px_per = (n + n_threads - 1) / n_threads;
            let n_chunks = (n + px_per - 1) / px_per;
            let src_all = &self.pixels;
            let dst_ptr = rgb.as_mut_ptr() as usize;
            crate::pool::parallel_for(n_chunks, |tid| {
                let start = tid * px_per;
                let cnt = (n - start).min(px_per);
                let src_chunk = &src_all[start..start + cnt];
                let dst_chunk = unsafe {
                    std::slice::from_raw_parts_mut(
                        (dst_ptr as *mut u8).add(start * 3),
                        cnt * 3,
                    )
                };
                for (p, out) in src_chunk.iter().zip(dst_chunk.chunks_exact_mut(3)) {
                    let a = p[3].clamp(0.0, 1.0);
                    let inv_a = 1.0 - a;
                    let r = (p[0] * a + inv_a).clamp(0.0, 1.0);
                    let g = (p[1] * a + inv_a).clamp(0.0, 1.0);
                    let b = (p[2] * a + inv_a).clamp(0.0, 1.0);
                    out[0] = (r * 255.0 + 0.5) as u8;
                    out[1] = (g * 255.0 + 0.5) as u8;
                    out[2] = (b * 255.0 + 0.5) as u8;
                }
            });
        } else {
            for (p, out) in self.pixels.iter().zip(rgb.chunks_exact_mut(3)) {
                let a = p[3].clamp(0.0, 1.0);
                let inv_a = 1.0 - a;
                let r = (p[0] * a + inv_a).clamp(0.0, 1.0);
                let g = (p[1] * a + inv_a).clamp(0.0, 1.0);
                let b = (p[2] * a + inv_a).clamp(0.0, 1.0);
                out[0] = (r * 255.0 + 0.5) as u8;
                out[1] = (g * 255.0 + 0.5) as u8;
                out[2] = (b * 255.0 + 0.5) as u8;
            }
        }
        crate::Pixmap {
            width: self.width,
            height: self.height,
            rgb,
        }
    }
}
