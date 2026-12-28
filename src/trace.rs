// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Development-only timing counters (`--features trace`).

use std::sync::atomic::{AtomicU64, Ordering};

static BLIT_NS: AtomicU64 = AtomicU64::new(0);

pub fn add_blit_ms(ms: f64) {
    BLIT_NS.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
}

pub fn blit_ms() -> f64 {
    BLIT_NS.load(Ordering::Relaxed) as f64 / 1e6
}

static IMG_NS: AtomicU64 = AtomicU64::new(0);
static IMG_N: AtomicU64 = AtomicU64::new(0);

pub fn add_image_ms(ms: f64) {
    IMG_NS.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
    IMG_N.fetch_add(1, Ordering::Relaxed);
}

/// `(images drawn, total image ms, blit ms)` since the last call.
pub fn take_image_totals() -> (u64, f64, f64) {
    (
        IMG_N.swap(0, Ordering::Relaxed),
        IMG_NS.swap(0, Ordering::Relaxed) as f64 / 1e6,
        BLIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6,
    )
}

pub fn verbose() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SOLSTICE_TRACE").map(|v| v == "2").unwrap_or(false))
}

static FLUSH_N: AtomicU64 = AtomicU64::new(0);
static FLUSH_ITEMS: AtomicU64 = AtomicU64::new(0);
static FLUSH_GLYPHS: AtomicU64 = AtomicU64::new(0);
static FLUSH_NS: AtomicU64 = AtomicU64::new(0);
static FLUSH_SMALL: AtomicU64 = AtomicU64::new(0);

/// Times one `flush_fill_batch` call (dropped at its end).
pub struct FlushGuard(std::time::Instant);

impl FlushGuard {
    pub fn new(items: usize, cold_glyphs: usize) -> Self {
        FLUSH_N.fetch_add(1, Ordering::Relaxed);
        FLUSH_ITEMS.fetch_add(items as u64, Ordering::Relaxed);
        FLUSH_GLYPHS.fetch_add(cold_glyphs as u64, Ordering::Relaxed);
        if items < 24 {
            FLUSH_SMALL.fetch_add(1, Ordering::Relaxed);
        }
        Self(std::time::Instant::now())
    }
}

impl Drop for FlushGuard {
    fn drop(&mut self) {
        FLUSH_NS.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// `(flushes, small flushes (< 24 items), items, cold glyphs, ms)` since the last call.
pub fn take_flush_totals() -> (u64, u64, u64, u64, f64) {
    (
        FLUSH_N.swap(0, Ordering::Relaxed),
        FLUSH_SMALL.swap(0, Ordering::Relaxed),
        FLUSH_ITEMS.swap(0, Ordering::Relaxed),
        FLUSH_GLYPHS.swap(0, Ordering::Relaxed),
        FLUSH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6,
    )
}

static PHASES: std::sync::Mutex<Vec<(&'static str, f64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Adds wall-clock time to a named phase (kept in first-seen order).
pub fn add_phase(name: &'static str, ms: f64) {
    let mut p = PHASES.lock().unwrap();
    if let Some(e) = p.iter_mut().find(|e| e.0 == name) {
        e.1 += ms;
        e.2 += 1;
    } else {
        p.push((name, ms, 1));
    }
}

/// Times a named phase until dropped.
pub struct Phase(&'static str, std::time::Instant);

impl Phase {
    pub fn new(name: &'static str) -> Self {
        Self(name, std::time::Instant::now())
    }
}

impl Drop for Phase {
    fn drop(&mut self) {
        add_phase(self.0, self.1.elapsed().as_secs_f64() * 1000.0);
    }
}

/// `(phase, total ms, calls)` since the last call.
pub fn take_phases() -> Vec<(&'static str, f64, u64)> {
    std::mem::take(&mut *PHASES.lock().unwrap())
}
