// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compact, zero-dependency, strictly step-bounded TrueType bytecode interpreter
//! activated for "tricky" CJK TrueType fonts (e.g. DynaComware `DFKaiShu`, `PMingLiU`,
//! `MingLiU`, `HuaTian`, `DFGirl`) whose compound glyphs rely on `fpgm`/`prep`/`glyf`
//! instructions (`CALL`, `SHP`, `SHC`, `MSIRP`, `IP`, `IUP`, `MDRP`, `MIRP`, etc.)
//! to position and scale sub-stroke components into readable ideographs.

use std::collections::HashMap;

const MAX_STACK: usize = 4096;
const MAX_CALL_DEPTH: usize = 32;
const MAX_OPS_INIT: usize = 200_000;
const MAX_OPS_GLYPH: usize = 60_000;
const MAX_POINTS: usize = 4096;

/// Touch flags stored in `Zone::tags` (matching TrueType / FreeType conventions).
const TAG_ON_CURVE: u8 = 0x01;
const TAG_TOUCH_X: u8 = 0x08;
const TAG_TOUCH_Y: u8 = 0x10;

/// Fixed 2.14 unit vector (`16384 = 1.0`).
#[derive(Clone, Copy, Debug)]
struct Vec2 {
    x: i32,
    y: i32,
}

impl Vec2 {
    const X_AXIS: Self = Self { x: 0x4000, y: 0 };
    const Y_AXIS: Self = Self { x: 0, y: 0x4000 };

    fn from_delta(dx: i32, dy: i32, perp: bool) -> Self {
        let (vx, vy) = if perp { (-dy, dx) } else { (dx, dy) };
        let len = ((vx as f64) * (vx as f64) + (vy as f64) * (vy as f64)).sqrt();
        if len < 1e-9 {
            return Self::X_AXIS;
        }
        Self {
            x: ((vx as f64) * 16384.0 / len).round() as i32,
            y: ((vy as f64) * 16384.0 / len).round() as i32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundMode {
    ToGrid,
    ToHalfGrid,
    ToDoubleGrid,
    DownToGrid,
    UpToGrid,
    Off,
    Super { period: i32, phase: i32, threshold: i32 },
}

#[derive(Clone, Debug)]
struct GraphicsState {
    pv: Vec2,
    fv: Vec2,
    dpv: Vec2,
    rp0: usize,
    rp1: usize,
    rp2: usize,
    zp0: usize,
    zp1: usize,
    zp2: usize,
    loop_count: i32,
    round: RoundMode,
    min_dist: i32,
    cvt_cut_in: i32,
    single_width_cut_in: i32,
    single_width_val: i32,
    auto_flip: bool,
    delta_base: i32,
    delta_shift: i32,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            pv: Vec2::X_AXIS,
            fv: Vec2::X_AXIS,
            dpv: Vec2::X_AXIS,
            rp0: 0,
            rp1: 0,
            rp2: 0,
            zp0: 1,
            zp1: 1,
            zp2: 1,
            loop_count: 1,
            round: RoundMode::ToGrid,
            min_dist: 64,
            cvt_cut_in: 68, // 17/16 px in 26.6
            single_width_cut_in: 0,
            single_width_val: 0,
            auto_flip: true,
            delta_base: 9,
            delta_shift: 3,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HintZone {
    pub orig_x: Vec<i32>,
    pub orig_y: Vec<i32>,
    pub cur_x: Vec<i32>,
    pub cur_y: Vec<i32>,
    pub tags: Vec<u8>,
    pub end_pts: Vec<usize>,
}

impl HintZone {
    fn new_twilight(n: usize) -> Self {
        let cap = n.clamp(4, MAX_POINTS);
        Self {
            orig_x: vec![0; cap],
            orig_y: vec![0; cap],
            cur_x: vec![0; cap],
            cur_y: vec![0; cap],
            tags: vec![0; cap],
            end_pts: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.cur_x.len()
    }
}

/// Pre-executed `fpgm` + `prep` state for a tricky TrueType font (built once per font).
#[derive(Clone)]
pub struct TrickyHintProgram {
    pub ppem: i32,
    pub upem: i32,
    fdefs: HashMap<i32, Vec<u8>>,
    init_cvt: Vec<i32>,
    init_storage: Vec<i32>,
    init_gs: GraphicsState,
    max_twilight: usize,
}

impl TrickyHintProgram {
    /// Detect whether a TrueType font is a "tricky" CJK font requiring bytecode execution
    /// (DynaComware `DYNA` vendor or known FreeType tricky family names with `fpgm`+`prep`).
    pub fn is_tricky_font(
        data: &[u8],
        tables: &HashMap<[u8; 4], (usize, usize)>,
    ) -> bool {
        if !tables.contains_key(b"fpgm")
            || !tables.contains_key(b"prep")
            || !tables.contains_key(b"glyf")
        {
            return false;
        }
        // Check OS/2 achVendID (offset 58..62)
        if let Some(&(off, len)) = tables.get(b"OS/2") {
            if len >= 62 && off + 62 <= data.len() {
                let vend = &data[off + 58..off + 62];
                if vend == b"DYNA" {
                    return true;
                }
            }
        }
        // Check `name` table strings for classic tricky CJK font family names (FreeType table)
        if let Some(&(noff, nlen)) = tables.get(b"name") {
            let end = noff.saturating_add(nlen).min(data.len());
            if noff + 6 <= end {
                let count = u16::from_be_bytes([data[noff + 2], data[noff + 3]]) as usize;
                let str_off = noff + u16::from_be_bytes([data[noff + 4], data[noff + 5]]) as usize;
                for i in 0..count.min(128) {
                    let rec = noff + 6 + i * 12;
                    if rec + 12 > end {
                        break;
                    }
                    let plat = u16::from_be_bytes([data[rec], data[rec + 1]]);
                    let name_id = u16::from_be_bytes([data[rec + 6], data[rec + 7]]);
                    if name_id != 1 && name_id != 4 && name_id != 6 {
                        continue;
                    }
                    let slen = u16::from_be_bytes([data[rec + 8], data[rec + 9]]) as usize;
                    let soff = str_off + u16::from_be_bytes([data[rec + 10], data[rec + 11]]) as usize;
                    if soff + slen > end || slen > 256 {
                        continue;
                    }
                    let raw = &data[soff..soff + slen];
                    let s = if plat == 3 || plat == 0 {
                        let mut out = String::with_capacity(slen / 2);
                        for ch in raw.chunks_exact(2) {
                            let c = u16::from_be_bytes([ch[0], ch[1]]);
                            if c < 128 {
                                out.push((c as u8) as char);
                            }
                        }
                        out
                    } else {
                        String::from_utf8_lossy(raw).into_owned()
                    };
                    let low = s.to_ascii_lowercase();
                    if low.contains("dfkai")
                        || low.contains("mingliu")
                        || low.contains("huatian")
                        || low.contains("dfgirl")
                        || low.contains("dlf")
                        || low.contains("ar pl ")
                        || low.contains("hksun")
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Parse `fpgm`, `prep`, `cvt `, `maxp` and run one-time initialization at `ppem = upem`.
    pub fn compile(
        data: &[u8],
        tables: &HashMap<[u8; 4], (usize, usize)>,
        upem: i32,
    ) -> Option<Self> {
        let upem = upem.max(64);
        // Run at `ppem = upem` so `1 FUnit = 64` in 26.6 fixed-point (exact 1:1 scaling, zero rounding bias!).
        let ppem = upem;
        let (max_twilight, max_storage) = if let Some(&(off, len)) = tables.get(b"maxp") {
            if len >= 20 && off + 20 <= data.len() {
                let tw = u16::from_be_bytes([data[off + 16], data[off + 17]]) as usize;
                let st = u16::from_be_bytes([data[off + 18], data[off + 19]]) as usize;
                (tw.min(MAX_POINTS), st.clamp(64, 4096))
            } else {
                (16, 512)
            }
        } else {
            (16, 512)
        };

        let mut cvt = Vec::new();
        if let Some(&(off, len)) = tables.get(b"cvt ") {
            let end = off.saturating_add(len).min(data.len());
            let cnt = (end.saturating_sub(off)) / 2;
            cvt.reserve(cnt.min(4096));
            for i in 0..cnt.min(4096) {
                let v = i16::from_be_bytes([data[off + i * 2], data[off + i * 2 + 1]]) as i32;
                // FUnits -> 26.6 at ppem == upem is exact `v * 64`
                cvt.push(v.saturating_mul(64));
            }
        }

        let mut fdefs: HashMap<i32, Vec<u8>> = HashMap::new();
        let mut storage = vec![0i32; max_storage];
        let mut gs = GraphicsState::default();

        // 1. Execute `fpgm` to populate `fdefs`
        if let Some(&(off, len)) = tables.get(b"fpgm") {
            let end = off.saturating_add(len).min(data.len());
            if off < end {
                let mut vm = HintVm {
                    ppem,
                    upem,
                    fdefs: &mut fdefs,
                    cvt: &mut cvt,
                    storage: &mut storage,
                    gs: &mut gs,
                    zones: [HintZone::new_twilight(max_twilight), HintZone::default()],
                    stack: Vec::with_capacity(256),
                    ops_left: MAX_OPS_INIT,
                    call_depth: 0,
                };
                vm.exec(&data[off..end]);
            }
        }

        // 2. Execute `prep` to initialize `cvt`, `storage`, and default `GraphicsState`
        if let Some(&(off, len)) = tables.get(b"prep") {
            let end = off.saturating_add(len).min(data.len());
            if off < end {
                let mut vm = HintVm {
                    ppem,
                    upem,
                    fdefs: &mut fdefs,
                    cvt: &mut cvt,
                    storage: &mut storage,
                    gs: &mut gs,
                    zones: [HintZone::new_twilight(max_twilight), HintZone::default()],
                    stack: Vec::with_capacity(256),
                    ops_left: MAX_OPS_INIT,
                    call_depth: 0,
                };
                vm.exec(&data[off..end]);
            }
        }

        Some(Self {
            ppem,
            upem,
            fdefs,
            init_cvt: cvt,
            init_storage: storage,
            init_gs: gs,
            max_twilight,
        })
    }

    /// Execute glyph instructions on `zone` (which must include 4 phantom points at the end).
    pub fn run_glyph(&self, zone: &mut HintZone, instructions: &[u8]) {
        if instructions.is_empty() || zone.len() < 4 {
            return;
        }
        let mut fdefs = self.fdefs.clone();
        let mut cvt = self.init_cvt.clone();
        let mut storage = self.init_storage.clone();
        let mut gs = self.init_gs.clone();
        // Reset per-glyph transient state per TrueType spec
        gs.pv = Vec2::X_AXIS;
        gs.fv = Vec2::X_AXIS;
        gs.dpv = Vec2::X_AXIS;
        gs.rp0 = 0;
        gs.rp1 = 0;
        gs.rp2 = 0;
        gs.zp0 = 1;
        gs.zp1 = 1;
        gs.zp2 = 1;
        gs.loop_count = 1;

        let glyph_zone = std::mem::take(zone);
        let mut vm = HintVm {
            ppem: self.ppem,
            upem: self.upem,
            fdefs: &mut fdefs,
            cvt: &mut cvt,
            storage: &mut storage,
            gs: &mut gs,
            zones: [HintZone::new_twilight(self.max_twilight), glyph_zone],
            stack: Vec::with_capacity(256),
            ops_left: MAX_OPS_GLYPH,
            call_depth: 0,
        };
        vm.exec(instructions);
        *zone = std::mem::take(&mut vm.zones[1]);
    }
}

struct HintVm<'a> {
    ppem: i32,
    upem: i32,
    fdefs: &'a mut HashMap<i32, Vec<u8>>,
    cvt: &'a mut Vec<i32>,
    storage: &'a mut Vec<i32>,
    gs: &'a mut GraphicsState,
    zones: [HintZone; 2],
    stack: Vec<i32>,
    ops_left: usize,
    call_depth: usize,
}

impl<'a> HintVm<'a> {
    #[inline]
    fn push(&mut self, v: i32) {
        if self.stack.len() < MAX_STACK {
            self.stack.push(v);
        }
    }

    #[inline]
    fn pop(&mut self) -> i32 {
        self.stack.pop().unwrap_or(0)
    }

    #[inline]
    fn scale_funits(&self, funits: i32) -> i32 {
        // At ppem == upem, 1 FUnit = 64 in 26.6 fixed-point
        if self.ppem == self.upem {
            funits.saturating_mul(64)
        } else {
            (((funits as i64) * (self.ppem as i64) * 64 + (self.upem as i64 / 2))
                / (self.upem as i64)) as i32
        }
    }

    #[inline]
    fn project(v: Vec2, dx: i32, dy: i32) -> i32 {
        // (dx * v.x + dy * v.y) / 16384 with rounding
        let prod = (dx as i64) * (v.x as i64) + (dy as i64) * (v.y as i64);
        if prod >= 0 {
            ((prod + 8192) >> 14) as i32
        } else {
            -((-prod + 8192) >> 14) as i32
        }
    }

    fn move_point(&mut self, z_idx: usize, pt: usize, dist: i32) {
        let z = &mut self.zones[z_idx & 1];
        if pt >= z.len() {
            return;
        }
        let fv = self.gs.fv;
        let pv = self.gs.pv;
        if fv.x != 0 {
            z.tags[pt] |= TAG_TOUCH_X;
        }
        if fv.y != 0 {
            z.tags[pt] |= TAG_TOUCH_Y;
        }
        if dist == 0 {
            return;
        }
        // Fast exact axis cases (99% of CJK tricky strokes!)
        if fv.x == 0x4000 && fv.y == 0 && pv.x == 0x4000 && pv.y == 0 {
            z.cur_x[pt] = z.cur_x[pt].saturating_add(dist);
            return;
        }
        if fv.x == 0 && fv.y == 0x4000 && pv.x == 0 && pv.y == 0x4000 {
            z.cur_y[pt] = z.cur_y[pt].saturating_add(dist);
            return;
        }
        let dot = (fv.x as i64) * (pv.x as i64) + (fv.y as i64) * (pv.y as i64);
        if dot.abs() < 0x100_0000 {
            // Nearly perpendicular -> clamp per TrueType spec (dot = 1/16 -> 0x1000000 in 2.28)
            return;
        }
        // delta along fv such that projection onto pv equals `dist`:
        // scale = dist * (16384 * 16384) / dot
        let dx = ((dist as i64) * (fv.x as i64) * 16384 / dot) as i32;
        let dy = ((dist as i64) * (fv.y as i64) * 16384 / dot) as i32;
        z.cur_x[pt] = z.cur_x[pt].saturating_add(dx);
        z.cur_y[pt] = z.cur_y[pt].saturating_add(dy);
    }

    fn round_val(&self, v: i32) -> i32 {
        match self.gs.round {
            RoundMode::Off => v,
            RoundMode::ToGrid => {
                if v >= 0 {
                    (v + 32) & !63
                } else {
                    -((-v + 32) & !63)
                }
            }
            RoundMode::ToHalfGrid => {
                if v >= 0 {
                    (v & !63) + 32
                } else {
                    -(((-v) & !63) + 32)
                }
            }
            RoundMode::ToDoubleGrid => {
                if v >= 0 {
                    (v + 16) & !31
                } else {
                    -((-v + 16) & !31)
                }
            }
            RoundMode::DownToGrid => {
                if v >= 0 {
                    v & !63
                } else {
                    -((-v) & !63)
                }
            }
            RoundMode::UpToGrid => {
                if v >= 0 {
                    (v + 63) & !63
                } else {
                    -((-v + 63) & !63)
                }
            }
            RoundMode::Super {
                period,
                phase,
                threshold,
            } => {
                if period <= 0 {
                    return v;
                }
                let sign = if v < 0 { -1 } else { 1 };
                let av = v.abs();
                let mut r = av - phase + threshold;
                r = if r >= 0 {
                    (r / period) * period + phase
                } else {
                    phase
                };
                if r < 0 {
                    r = phase;
                }
                sign * r
            }
        }
    }

    fn set_super_round(&mut self, selector: i32, grid_period: i32) {
        let period = match (selector >> 6) & 3 {
            0 => grid_period / 2,
            1 => grid_period,
            2 => grid_period * 2,
            _ => grid_period,
        };
        let phase = match (selector >> 4) & 3 {
            0 => 0,
            1 => period / 4,
            2 => period / 2,
            _ => (period * 3) / 4,
        };
        let th_bits = selector & 0xF;
        let threshold = if th_bits == 0 {
            period - 1
        } else {
            ((th_bits - 4) * period) / 8
        };
        self.gs.round = RoundMode::Super {
            period: period.max(1),
            phase,
            threshold,
        };
    }

    #[inline]
    fn get_pt_cur(&self, z: usize, pt: usize) -> (i32, i32) {
        let zone = &self.zones[z & 1];
        if pt < zone.len() {
            (zone.cur_x[pt], zone.cur_y[pt])
        } else {
            (0, 0)
        }
    }

    #[inline]
    fn get_pt_orig(&self, z: usize, pt: usize) -> (i32, i32) {
        let zone = &self.zones[z & 1];
        if pt < zone.len() {
            (zone.orig_x[pt], zone.orig_y[pt])
        } else {
            (0, 0)
        }
    }

    fn skip_op(code: &[u8], ip: usize) -> usize {
        if ip >= code.len() {
            return code.len();
        }
        let op = code[ip];
        let next = ip + 1;
        match op {
            0x40 => {
                if next < code.len() {
                    (next + 1 + code[next] as usize).min(code.len())
                } else {
                    code.len()
                }
            }
            0x41 => {
                if next < code.len() {
                    (next + 1 + 2 * (code[next] as usize)).min(code.len())
                } else {
                    code.len()
                }
            }
            0xB0..=0xB7 => (next + (op - 0xB0 + 1) as usize).min(code.len()),
            0xB8..=0xBF => (next + 2 * ((op - 0xB8 + 1) as usize)).min(code.len()),
            _ => next,
        }
    }

    fn find_else_or_eif(code: &[u8], mut ip: usize, stop_at_else: bool) -> usize {
        let mut depth = 0usize;
        while ip < code.len() {
            let op = code[ip];
            if op == 0x58 {
                depth += 1;
            } else if op == 0x59 {
                if depth == 0 {
                    return ip + 1;
                }
                depth -= 1;
            } else if op == 0x1B && depth == 0 && stop_at_else {
                return ip + 1;
            }
            ip = Self::skip_op(code, ip);
        }
        code.len()
    }

    fn exec(&mut self, code: &[u8]) {
        if self.call_depth >= MAX_CALL_DEPTH {
            return;
        }
        self.call_depth += 1;
        let mut ip = 0usize;
        let len = code.len();

        while ip < len && self.ops_left > 0 {
            self.ops_left -= 1;
            let op = code[ip];
            ip += 1;

            match op {
                // --- Vector setup ---
                0x00 => {
                    // SVTCA[0] (Y)
                    self.gs.pv = Vec2::Y_AXIS;
                    self.gs.fv = Vec2::Y_AXIS;
                    self.gs.dpv = Vec2::Y_AXIS;
                }
                0x01 => {
                    // SVTCA[1] (X)
                    self.gs.pv = Vec2::X_AXIS;
                    self.gs.fv = Vec2::X_AXIS;
                    self.gs.dpv = Vec2::X_AXIS;
                }
                0x02 => {
                    self.gs.pv = Vec2::Y_AXIS;
                    self.gs.dpv = Vec2::Y_AXIS;
                }
                0x03 => {
                    self.gs.pv = Vec2::X_AXIS;
                    self.gs.dpv = Vec2::X_AXIS;
                }
                0x04 => self.gs.fv = Vec2::Y_AXIS,
                0x05 => self.gs.fv = Vec2::X_AXIS,
                0x06 | 0x07 => {
                    // SPVTL[0/1]: vector from p2 to p1
                    let p1 = self.pop() as usize;
                    let p2 = self.pop() as usize;
                    let (x1, y1) = self.get_pt_cur(self.gs.zp2, p1);
                    let (x2, y2) = self.get_pt_cur(self.gs.zp1, p2);
                    let v = Vec2::from_delta(x1 - x2, y1 - y2, (op & 1) != 0);
                    self.gs.pv = v;
                    self.gs.dpv = v;
                }
                0x08 | 0x09 => {
                    // SFVTL[0/1]: vector from p2 to p1
                    let p1 = self.pop() as usize;
                    let p2 = self.pop() as usize;
                    let (x1, y1) = self.get_pt_cur(self.gs.zp2, p1);
                    let (x2, y2) = self.get_pt_cur(self.gs.zp1, p2);
                    self.gs.fv = Vec2::from_delta(x1 - x2, y1 - y2, (op & 1) != 0);
                }
                0x0A => {
                    // SPVFS
                    let y = self.pop() as i16 as i32;
                    let x = self.pop() as i16 as i32;
                    let v = Vec2 { x, y };
                    self.gs.pv = v;
                    self.gs.dpv = v;
                }
                0x0B => {
                    // SFVFS
                    let y = self.pop() as i16 as i32;
                    let x = self.pop() as i16 as i32;
                    self.gs.fv = Vec2 { x, y };
                }
                0x0C => {
                    // GPV
                    let v = self.gs.pv;
                    self.push(v.x);
                    self.push(v.y);
                }
                0x0D => {
                    // GFV
                    let v = self.gs.fv;
                    self.push(v.x);
                    self.push(v.y);
                }
                0x0E => {
                    // SFVTPV
                    self.gs.fv = self.gs.pv;
                }
                0x0F => {
                    // ISECT
                    let b1 = self.pop() as usize;
                    let b0 = self.pop() as usize;
                    let a1 = self.pop() as usize;
                    let a0 = self.pop() as usize;
                    let pt = self.pop() as usize;
                    let (ax0, ay0) = self.get_pt_cur(self.gs.zp1, a0);
                    let (ax1, ay1) = self.get_pt_cur(self.gs.zp1, a1);
                    let (bx0, by0) = self.get_pt_cur(self.gs.zp0, b0);
                    let (bx1, by1) = self.get_pt_cur(self.gs.zp0, b1);
                    let dax = (ax1 - ax0) as i64;
                    let day = (ay1 - ay0) as i64;
                    let dbx = (bx1 - bx0) as i64;
                    let dby = (by1 - by0) as i64;
                    let det = dax * dby - day * dbx;
                    let (nx, ny) = if det.abs() > 0 {
                        let rx = (bx0 - ax0) as i64;
                        let ry = (by0 - ay0) as i64;
                        let num = rx * dby - ry * dbx;
                        let ix = ax0 + ((num * dax) / det) as i32;
                        let iy = ay0 + ((num * day) / det) as i32;
                        (ix, iy)
                    } else {
                        ((ax0 + ax1 + bx0 + bx1) / 4, (ay0 + ay1 + by0 + by1) / 4)
                    };
                    let z = &mut self.zones[self.gs.zp2 & 1];
                    if pt < z.len() {
                        z.cur_x[pt] = nx;
                        z.cur_y[pt] = ny;
                        z.tags[pt] |= TAG_TOUCH_X | TAG_TOUCH_Y;
                    }
                }
                // --- Reference points & zones ---
                0x10 => self.gs.rp0 = self.pop() as usize,
                0x11 => self.gs.rp1 = self.pop() as usize,
                0x12 => self.gs.rp2 = self.pop() as usize,
                0x13 => self.gs.zp0 = (self.pop() as usize) & 1,
                0x14 => self.gs.zp1 = (self.pop() as usize) & 1,
                0x15 => self.gs.zp2 = (self.pop() as usize) & 1,
                0x16 => {
                    let z = (self.pop() as usize) & 1;
                    self.gs.zp0 = z;
                    self.gs.zp1 = z;
                    self.gs.zp2 = z;
                }
                0x17 => self.gs.loop_count = self.pop().max(0),
                0x18 => self.gs.round = RoundMode::ToGrid,
                0x19 => self.gs.round = RoundMode::ToHalfGrid,
                0x1A => self.gs.min_dist = self.pop(),
                0x1B => {
                    // ELSE reached from true branch -> skip to EIF
                    ip = Self::find_else_or_eif(code, ip, false);
                }
                0x1C => {
                    // JMPR
                    let off = self.pop();
                    let next = (ip as isize - 1) + off as isize;
                    if next < 0 || next as usize > len {
                        break;
                    }
                    ip = next as usize;
                }
                0x1D => self.gs.cvt_cut_in = self.pop(),
                0x1E => self.gs.single_width_cut_in = self.pop(),
                0x1F => {
                    let v = self.pop();
                    self.gs.single_width_val = self.scale_funits(v);
                }

                // --- Stack ops ---
                0x20 => {
                    let v = *self.stack.last().unwrap_or(&0);
                    self.push(v);
                }
                0x21 => {
                    let _ = self.pop();
                }
                0x22 => self.stack.clear(),
                0x23 => {
                    let n = self.stack.len();
                    if n >= 2 {
                        self.stack.swap(n - 1, n - 2);
                    }
                }
                0x24 => self.push(self.stack.len() as i32),
                0x25 => {
                    // CINDEX (1-based from top)
                    let k = self.pop() as usize;
                    let v = if k > 0 && k <= self.stack.len() {
                        self.stack[self.stack.len() - k]
                    } else {
                        0
                    };
                    self.push(v);
                }
                0x26 => {
                    // MINDEX
                    let k = self.pop() as usize;
                    if k > 0 && k <= self.stack.len() {
                        let idx = self.stack.len() - k;
                        let v = self.stack.remove(idx);
                        self.push(v);
                    }
                }
                0x27 => {
                    // ALIGNPTS
                    let p2 = self.pop() as usize;
                    let p1 = self.pop() as usize;
                    let (x1, y1) = self.get_pt_cur(self.gs.zp1, p1);
                    let (x2, y2) = self.get_pt_cur(self.gs.zp0, p2);
                    let d = Self::project(self.gs.pv, x2 - x1, y2 - y1) / 2;
                    let z1 = self.gs.zp1;
                    let z0 = self.gs.zp0;
                    self.move_point(z1, p1, d);
                    self.move_point(z0, p2, -d);
                }
                0x29 => {
                    // UTP
                    let pt = self.pop() as usize;
                    let z = &mut self.zones[self.gs.zp0 & 1];
                    if pt < z.len() {
                        if self.gs.fv.x != 0 {
                            z.tags[pt] &= !TAG_TOUCH_X;
                        }
                        if self.gs.fv.y != 0 {
                            z.tags[pt] &= !TAG_TOUCH_Y;
                        }
                    }
                }
                0x2A => {
                    // LOOPCALL
                    let f = self.pop();
                    let count = self.pop().clamp(0, 4096);
                    if let Some(body) = self.fdefs.get(&f).cloned() {
                        for _ in 0..count {
                            if self.ops_left == 0 {
                                break;
                            }
                            self.ops_left = self.ops_left.saturating_sub(1);
                            self.exec(&body);
                        }
                    }
                }
                0x2B => {
                    // CALL
                    let f = self.pop();
                    if self.ops_left > 0 {
                        self.ops_left = self.ops_left.saturating_sub(1);
                        if let Some(body) = self.fdefs.get(&f).cloned() {
                            self.exec(&body);
                        }
                    }
                }
                0x2C => {
                    // FDEF
                    let f = self.pop();
                    let start = ip;
                    while ip < len && code[ip] != 0x2D {
                        ip = Self::skip_op(code, ip);
                    }
                    let body = code[start..ip].to_vec();
                    if ip < len && code[ip] == 0x2D {
                        ip += 1;
                    }
                    if self.fdefs.len() < 2048 {
                        self.fdefs.insert(f, body);
                    }
                }
                0x2D => {
                    // ENDF
                    break;
                }
                0x2E | 0x2F => {
                    // MDAP[0/1]
                    let pt = self.pop() as usize;
                    let (cx, cy) = self.get_pt_cur(self.gs.zp0, pt);
                    let dist = if (op & 1) != 0 {
                        let p = Self::project(self.gs.pv, cx, cy);
                        self.round_val(p) - p
                    } else {
                        0
                    };
                    let z0 = self.gs.zp0;
                    self.move_point(z0, pt, dist);
                    self.gs.rp0 = pt;
                    self.gs.rp1 = pt;
                }
                0x30 | 0x31 => {
                    // IUP[0=Y, 1=X]
                    self.exec_iup((op & 1) != 0);
                }
                0x32 | 0x33 => {
                    // SHP[0=rp2/zp1, 1=rp1/zp0]
                    let (ref_z, ref_p) = if (op & 1) != 0 {
                        (self.gs.zp0, self.gs.rp1)
                    } else {
                        (self.gs.zp1, self.gs.rp2)
                    };
                    let (cx, cy) = self.get_pt_cur(ref_z, ref_p);
                    let (ox, oy) = self.get_pt_orig(ref_z, ref_p);
                    let delta = Self::project(self.gs.pv, cx - ox, cy - oy);
                    let cnt = self.gs.loop_count.clamp(0, 4096);
                    self.gs.loop_count = 1;
                    let z2 = self.gs.zp2;
                    for _ in 0..cnt {
                        let pt = self.pop() as usize;
                        self.move_point(z2, pt, delta);
                    }
                }
                0x34 | 0x35 => {
                    // SHC[0=rp2/zp1, 1=rp1/zp0]
                    let contour = self.pop() as usize;
                    let (ref_z, ref_p) = if (op & 1) != 0 {
                        (self.gs.zp0, self.gs.rp1)
                    } else {
                        (self.gs.zp1, self.gs.rp2)
                    };
                    let (cx, cy) = self.get_pt_cur(ref_z, ref_p);
                    let (ox, oy) = self.get_pt_orig(ref_z, ref_p);
                    let delta = Self::project(self.gs.pv, cx - ox, cy - oy);
                    let z2 = self.gs.zp2;
                    let range = if z2 == 0 {
                        Some((0, self.zones[0].len()))
                    } else if contour < self.zones[1].end_pts.len() {
                        let start = if contour == 0 {
                            0
                        } else {
                            self.zones[1].end_pts[contour - 1] + 1
                        };
                        let end = (self.zones[1].end_pts[contour] + 1)
                            .min(self.zones[1].len().saturating_sub(4));
                        Some((start, end))
                    } else {
                        None
                    };
                    if let Some((start, end)) = range {
                        for pt in start..end {
                            if z2 == ref_z && pt == ref_p {
                                continue;
                            }
                            self.move_point(z2, pt, delta);
                        }
                    }
                }
                0x36 | 0x37 => {
                    // SHZ[0/1]
                    let zone_id = (self.pop() as usize) & 1;
                    let (ref_z, ref_p) = if (op & 1) != 0 {
                        (self.gs.zp0, self.gs.rp1)
                    } else {
                        (self.gs.zp1, self.gs.rp2)
                    };
                    let (cx, cy) = self.get_pt_cur(ref_z, ref_p);
                    let (ox, oy) = self.get_pt_orig(ref_z, ref_p);
                    let delta = Self::project(self.gs.pv, cx - ox, cy - oy);
                    let end = if zone_id == 1 {
                        self.zones[1].len().saturating_sub(4)
                    } else {
                        self.zones[0].len()
                    };
                    for pt in 0..end {
                        if zone_id == ref_z && pt == ref_p {
                            continue;
                        }
                        self.move_point(zone_id, pt, delta);
                    }
                }
                0x38 => {
                    // SHPIX
                    let dist = self.pop();
                    let cnt = self.gs.loop_count.clamp(0, 4096);
                    self.gs.loop_count = 1;
                    let z2 = self.gs.zp2;
                    for _ in 0..cnt {
                        let pt = self.pop() as usize;
                        self.move_point(z2, pt, dist);
                    }
                }
                0x39 => {
                    // IP
                    let cnt = self.gs.loop_count.clamp(0, 4096);
                    self.gs.loop_count = 1;
                    let (ox1, oy1) = self.get_pt_orig(self.gs.zp0, self.gs.rp1);
                    let (cx1, cy1) = self.get_pt_cur(self.gs.zp0, self.gs.rp1);
                    let (ox2, oy2) = self.get_pt_orig(self.gs.zp1, self.gs.rp2);
                    let (cx2, cy2) = self.get_pt_cur(self.gs.zp1, self.gs.rp2);
                    let orig_r1 = Self::project(self.gs.dpv, ox1, oy1);
                    let orig_r2 = Self::project(self.gs.dpv, ox2, oy2);
                    let cur_r1 = Self::project(self.gs.pv, cx1, cy1);
                    let cur_r2 = Self::project(self.gs.pv, cx2, cy2);
                    let orig_range = orig_r2 - orig_r1;
                    let cur_range = cur_r2 - cur_r1;
                    let z2 = self.gs.zp2;
                    for _ in 0..cnt {
                        let pt = self.pop() as usize;
                        let (opx, opy) = self.get_pt_orig(z2, pt);
                        let (cpx, cpy) = self.get_pt_cur(z2, pt);
                        let orig_p = Self::project(self.gs.dpv, opx, opy);
                        let cur_p = Self::project(self.gs.pv, cpx, cpy);
                        let target = if orig_range == 0 {
                            cur_r1 + (orig_p - orig_r1)
                        } else {
                            cur_r1
                                + (((orig_p - orig_r1) as i64) * (cur_range as i64)
                                    / (orig_range as i64)) as i32
                        };
                        self.move_point(z2, pt, target - cur_p);
                    }
                }
                0x3A | 0x3B => {
                    // MSIRP[0/1]
                    let dist = self.pop();
                    let pt = self.pop() as usize;
                    let (rx, ry) = self.get_pt_cur(self.gs.zp0, self.gs.rp0);
                    let (px, py) = self.get_pt_cur(self.gs.zp1, pt);
                    let cur_d = Self::project(self.gs.pv, px - rx, py - ry);
                    let z1 = self.gs.zp1;
                    self.move_point(z1, pt, dist - cur_d);
                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = pt;
                    if (op & 1) != 0 {
                        self.gs.rp0 = pt;
                    }
                }
                0x3C => {
                    // ALIGNRP
                    let cnt = self.gs.loop_count.clamp(0, 4096);
                    self.gs.loop_count = 1;
                    let (rx, ry) = self.get_pt_cur(self.gs.zp0, self.gs.rp0);
                    let z1 = self.gs.zp1;
                    for _ in 0..cnt {
                        let pt = self.pop() as usize;
                        let (px, py) = self.get_pt_cur(z1, pt);
                        let cur_d = Self::project(self.gs.pv, px - rx, py - ry);
                        self.move_point(z1, pt, -cur_d);
                    }
                }
                0x3D => self.gs.round = RoundMode::ToDoubleGrid,
                0x3E | 0x3F => {
                    // MIAP[0/1]
                    let cvt_idx = self.pop() as usize;
                    let pt = self.pop() as usize;
                    let mut cv = self.cvt.get(cvt_idx).copied().unwrap_or(0);
                    let (px, py) = self.get_pt_cur(self.gs.zp0, pt);
                    let cur = Self::project(self.gs.pv, px, py);
                    if self.gs.zp0 == 0 {
                        // Twilight zone: initialize orig & cur to cv along fv
                        let z = &mut self.zones[0];
                        if pt < z.len() {
                            let fx = ((cv as i64) * (self.gs.fv.x as i64) >> 14) as i32;
                            let fy = ((cv as i64) * (self.gs.fv.y as i64) >> 14) as i32;
                            z.orig_x[pt] = fx;
                            z.orig_y[pt] = fy;
                            z.cur_x[pt] = fx;
                            z.cur_y[pt] = fy;
                        }
                    }
                    if (op & 1) != 0 {
                        if (cv - cur).abs() > self.gs.cvt_cut_in {
                            cv = cur;
                        }
                        cv = self.round_val(cv);
                    }
                    let z0 = self.gs.zp0;
                    self.move_point(z0, pt, cv - cur);
                    self.gs.rp0 = pt;
                    self.gs.rp1 = pt;
                }
                // --- Push instructions ---
                0x40 => {
                    // NPUSHB
                    if ip < len {
                        let n = code[ip] as usize;
                        ip += 1;
                        for _ in 0..n {
                            if ip >= len {
                                break;
                            }
                            self.push(code[ip] as i32);
                            ip += 1;
                        }
                    }
                }
                0x41 => {
                    // NPUSHW
                    if ip < len {
                        let n = code[ip] as usize;
                        ip += 1;
                        for _ in 0..n {
                            if ip + 1 >= len {
                                break;
                            }
                            let v = i16::from_be_bytes([code[ip], code[ip + 1]]) as i32;
                            self.push(v);
                            ip += 2;
                        }
                    }
                }
                0x42 => {
                    // WS
                    let val = self.pop();
                    let idx = self.pop() as usize;
                    if idx < self.storage.len() {
                        self.storage[idx] = val;
                    }
                }
                0x43 => {
                    // RS
                    let idx = self.pop() as usize;
                    let v = self.storage.get(idx).copied().unwrap_or(0);
                    self.push(v);
                }
                0x44 => {
                    // WCVTP
                    let val = self.pop();
                    let idx = self.pop() as usize;
                    if idx < self.cvt.len() {
                        self.cvt[idx] = val;
                    }
                }
                0x45 => {
                    // RCVT
                    let idx = self.pop() as usize;
                    let v = self.cvt.get(idx).copied().unwrap_or(0);
                    self.push(v);
                }
                0x46 | 0x47 => {
                    // GC[0=cur, 1=orig]
                    let pt = self.pop() as usize;
                    let v = if (op & 1) == 0 {
                        let (x, y) = self.get_pt_cur(self.gs.zp2, pt);
                        Self::project(self.gs.pv, x, y)
                    } else {
                        let (x, y) = self.get_pt_orig(self.gs.zp2, pt);
                        Self::project(self.gs.dpv, x, y)
                    };
                    self.push(v);
                }
                0x48 => {
                    // SCFS
                    let val = self.pop();
                    let pt = self.pop() as usize;
                    let (px, py) = self.get_pt_cur(self.gs.zp2, pt);
                    let cur = Self::project(self.gs.pv, px, py);
                    let z2 = self.gs.zp2;
                    self.move_point(z2, pt, val - cur);
                    if z2 == 0 {
                        let z = &mut self.zones[0];
                        if pt < z.len() {
                            z.orig_x[pt] = z.cur_x[pt];
                            z.orig_y[pt] = z.cur_y[pt];
                        }
                    }
                }
                0x49 | 0x4A => {
                    // MD[0=cur, 1=orig]
                    let p2 = self.pop() as usize;
                    let p1 = self.pop() as usize;
                    let d = if (op & 1) == 0 {
                        let (x1, y1) = self.get_pt_cur(self.gs.zp1, p1);
                        let (x2, y2) = self.get_pt_cur(self.gs.zp0, p2);
                        Self::project(self.gs.pv, x1 - x2, y1 - y2)
                    } else {
                        let (x1, y1) = self.get_pt_orig(self.gs.zp1, p1);
                        let (x2, y2) = self.get_pt_orig(self.gs.zp0, p2);
                        Self::project(self.gs.dpv, x1 - x2, y1 - y2)
                    };
                    self.push(d);
                }
                0x4B => self.push(self.ppem), // MPPEM
                0x4C => self.push(self.ppem), // MPS
                0x4D => self.gs.auto_flip = true,
                0x4E => self.gs.auto_flip = false,
                0x4F => {} // DEBUG

                // --- Logic & comparison ---
                0x50 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a < b) as i32);
                }
                0x51 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a <= b) as i32);
                }
                0x52 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a > b) as i32);
                }
                0x53 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a >= b) as i32);
                }
                0x54 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a == b) as i32);
                }
                0x55 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a != b) as i32);
                }
                0x56 => {
                    let v = self.pop();
                    let a = self.round_val(v);
                    self.push((((a >> 6) & 1) != 0) as i32);
                }
                0x57 => {
                    let v = self.pop();
                    let a = self.round_val(v);
                    self.push((((a >> 6) & 1) == 0) as i32);
                }
                0x58 => {
                    // IF
                    let cond = self.pop();
                    if cond == 0 {
                        ip = Self::find_else_or_eif(code, ip, true);
                    }
                }
                0x59 => {} // EIF
                0x5A => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a != 0 && b != 0) as i32);
                }
                0x5B => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push((a != 0 || b != 0) as i32);
                }
                0x5C => {
                    let a = self.pop();
                    self.push((a == 0) as i32);
                }
                0x5D => {
                    // DELTAP1
                    self.exec_deltap(0);
                }
                0x5E => self.gs.delta_base = self.pop(),
                0x5F => self.gs.delta_shift = self.pop().clamp(0, 6),

                // --- Arithmetic ---
                0x60 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a.wrapping_add(b));
                }
                0x61 => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a.wrapping_sub(b));
                }
                0x62 => {
                    // DIV (26.6 / 26.6 -> 26.6)
                    let b = self.pop();
                    let a = self.pop();
                    let res = if b == 0 {
                        0
                    } else {
                        (((a as i64) << 6) / (b as i64)) as i32
                    };
                    self.push(res);
                }
                0x63 => {
                    // MUL (26.6 * 26.6 -> 26.6)
                    let b = self.pop();
                    let a = self.pop();
                    let prod = (a as i64) * (b as i64);
                    let res = if prod >= 0 {
                        ((prod + 32) >> 6) as i32
                    } else {
                        -((-prod + 32) >> 6) as i32
                    };
                    self.push(res);
                }
                0x64 => {
                    let a = self.pop();
                    self.push(a.saturating_abs());
                }
                0x65 => {
                    let a = self.pop();
                    self.push(a.wrapping_neg());
                }
                0x66 => {
                    // FLOOR
                    let a = self.pop();
                    self.push(a & !63);
                }
                0x67 => {
                    // CEILING
                    let a = self.pop();
                    self.push((a + 63) & !63);
                }
                0x68..=0x6B => {
                    // ROUND[0..3]
                    let a = self.pop();
                    self.push(self.round_val(a));
                }
                0x6C..=0x6F => {
                    // NROUND[0..3] (identity)
                    let a = self.pop();
                    self.push(a);
                }
                0x70 => {
                    // WCVTF
                    let funits = self.pop();
                    let idx = self.pop() as usize;
                    if idx < self.cvt.len() {
                        self.cvt[idx] = self.scale_funits(funits);
                    }
                }
                0x71 => self.exec_deltap(16), // DELTAP2
                0x72 => self.exec_deltap(32), // DELTAP3
                0x73 => self.exec_deltac(0),  // DELTAC1
                0x74 => self.exec_deltac(16), // DELTAC2
                0x75 => self.exec_deltac(32), // DELTAC3
                0x76 => {
                    let sel = self.pop();
                    self.set_super_round(sel, 64);
                }
                0x77 => {
                    let sel = self.pop();
                    self.set_super_round(sel, 91); // sqrt(2) * 64
                }
                0x78 => {
                    // JROT
                    let cond = self.pop();
                    let off = self.pop();
                    if cond != 0 {
                        let next = (ip as isize - 1) + off as isize;
                        if next < 0 || next as usize > len {
                            break;
                        }
                        ip = next as usize;
                    }
                }
                0x79 => {
                    // JROF
                    let cond = self.pop();
                    let off = self.pop();
                    if cond == 0 {
                        let next = (ip as isize - 1) + off as isize;
                        if next < 0 || next as usize > len {
                            break;
                        }
                        ip = next as usize;
                    }
                }
                0x7A => self.gs.round = RoundMode::Off,
                0x7C => self.gs.round = RoundMode::UpToGrid,
                0x7D => self.gs.round = RoundMode::DownToGrid,
                0x7E => {
                    let _ = self.pop(); // SANGW (obsolete)
                }
                0x7F => {} // AA (obsolete)
                0x80 => {
                    // FLIPPT
                    let cnt = self.gs.loop_count.clamp(0, 4096);
                    self.gs.loop_count = 1;
                    let z0 = self.gs.zp0 & 1;
                    for _ in 0..cnt {
                        let pt = self.pop() as usize;
                        let z = &mut self.zones[z0];
                        if pt < z.len() {
                            z.tags[pt] ^= TAG_ON_CURVE;
                        }
                    }
                }
                0x81 | 0x82 => {
                    // FLIPRGON / FLIPRGOFF
                    let hi = self.pop() as usize;
                    let lo = self.pop() as usize;
                    let z = &mut self.zones[self.gs.zp0 & 1];
                    if !z.tags.is_empty() {
                        let end = hi.min(z.tags.len() - 1);
                        if lo <= end {
                            for pt in lo..=end {
                                if op == 0x81 {
                                    z.tags[pt] |= TAG_ON_CURVE;
                                } else {
                                    z.tags[pt] &= !TAG_ON_CURVE;
                                }
                            }
                        }
                    }
                }
                0x85 => {
                    let _ = self.pop(); // SCANCTRL
                }
                0x86 | 0x87 => {
                    // SDPVTL[0/1]: vector from p2 to p1
                    let p1 = self.pop() as usize;
                    let p2 = self.pop() as usize;
                    let (ox1, oy1) = self.get_pt_orig(self.gs.zp2, p1);
                    let (ox2, oy2) = self.get_pt_orig(self.gs.zp1, p2);
                    let (cx1, cy1) = self.get_pt_cur(self.gs.zp2, p1);
                    let (cx2, cy2) = self.get_pt_cur(self.gs.zp1, p2);
                    self.gs.dpv = Vec2::from_delta(ox1 - ox2, oy1 - oy2, (op & 1) != 0);
                    self.gs.pv = Vec2::from_delta(cx1 - cx2, cy1 - cy2, (op & 1) != 0);
                }
                0x88 => {
                    // GETINFO
                    let sel = self.pop();
                    let mut res = 0i32;
                    if (sel & 1) != 0 {
                        res |= 35; // version 35 (FreeType classic)
                    }
                    self.push(res);
                }
                0x89 => {
                    // IDEF -> skip until ENDF
                    let _ = self.pop();
                    while ip < len && code[ip] != 0x2D {
                        ip = Self::skip_op(code, ip);
                    }
                    if ip < len {
                        ip += 1;
                    }
                }
                0x8A => {
                    // ROLL (top 3: a b c -> b c a)
                    let n = self.stack.len();
                    if n >= 3 {
                        let a = self.stack[n - 3];
                        self.stack[n - 3] = self.stack[n - 2];
                        self.stack[n - 2] = self.stack[n - 1];
                        self.stack[n - 1] = a;
                    }
                }
                0x8B => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a.max(b));
                }
                0x8C => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a.min(b));
                }
                0x8D => {
                    let _ = self.pop(); // SCANTYPE
                }
                0x8E => {
                    let _ = self.pop(); // INSTCTRL
                    let _ = self.pop();
                }

                // --- PUSHB[0..7] & PUSHW[0..7] ---
                0xB0..=0xB7 => {
                    let n = (op - 0xB0 + 1) as usize;
                    for _ in 0..n {
                        if ip >= len {
                            break;
                        }
                        self.push(code[ip] as i32);
                        ip += 1;
                    }
                }
                0xB8..=0xBF => {
                    let n = (op - 0xB8 + 1) as usize;
                    for _ in 0..n {
                        if ip + 1 >= len {
                            break;
                        }
                        let v = i16::from_be_bytes([code[ip], code[ip + 1]]) as i32;
                        self.push(v);
                        ip += 2;
                    }
                }

                // --- MDRP[0..31] ---
                0xC0..=0xDF => {
                    let pt = self.pop() as usize;
                    let set_rp0 = (op & 0x10) != 0;
                    let keep_min = (op & 0x08) != 0;
                    let do_round = (op & 0x04) != 0;
                    let (orx, ory) = self.get_pt_orig(self.gs.zp0, self.gs.rp0);
                    let (opx, opy) = self.get_pt_orig(self.gs.zp1, pt);
                    let mut orig_d = Self::project(self.gs.dpv, opx - orx, opy - ory);
                    if (orig_d.abs() - self.gs.single_width_val).abs() < self.gs.single_width_cut_in {
                        orig_d = if orig_d >= 0 {
                            self.gs.single_width_val
                        } else {
                            -self.gs.single_width_val
                        };
                    }
                    let mut target_d = if do_round {
                        self.round_val(orig_d)
                    } else {
                        orig_d
                    };
                    if keep_min {
                        if orig_d >= 0 && target_d < self.gs.min_dist {
                            target_d = self.gs.min_dist;
                        } else if orig_d < 0 && target_d > -self.gs.min_dist {
                            target_d = -self.gs.min_dist;
                        }
                    }
                    let (crx, cry) = self.get_pt_cur(self.gs.zp0, self.gs.rp0);
                    let (cpx, cpy) = self.get_pt_cur(self.gs.zp1, pt);
                    let cur_d = Self::project(self.gs.pv, cpx - crx, cpy - cry);
                    let z1 = self.gs.zp1;
                    self.move_point(z1, pt, target_d - cur_d);
                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = pt;
                    if set_rp0 {
                        self.gs.rp0 = pt;
                    }
                }

                // --- MIRP[0..31] ---
                0xE0..=0xFF => {
                    let cvt_idx = self.pop() as usize;
                    let pt = self.pop() as usize;
                    let set_rp0 = (op & 0x10) != 0;
                    let keep_min = (op & 0x08) != 0;
                    let do_round = (op & 0x04) != 0;
                    let mut cv = self.cvt.get(cvt_idx).copied().unwrap_or(0);
                    if (cv - self.gs.single_width_val).abs() < self.gs.single_width_cut_in {
                        cv = if cv >= 0 {
                            self.gs.single_width_val
                        } else {
                            -self.gs.single_width_val
                        };
                    }
                    let (orx, ory) = self.get_pt_orig(self.gs.zp0, self.gs.rp0);
                    let (opx, opy) = self.get_pt_orig(self.gs.zp1, pt);
                    let orig_d = Self::project(self.gs.dpv, opx - orx, opy - ory);
                    if self.gs.auto_flip && ((orig_d ^ cv) < 0) {
                        cv = -cv;
                    }
                    let mut target_d = if do_round {
                        if self.gs.zp0 == self.gs.zp1 && (cv - orig_d).abs() > self.gs.cvt_cut_in {
                            cv = orig_d;
                        }
                        self.round_val(cv)
                    } else {
                        cv
                    };
                    if keep_min {
                        if orig_d >= 0 && target_d < self.gs.min_dist {
                            target_d = self.gs.min_dist;
                        } else if orig_d < 0 && target_d > -self.gs.min_dist {
                            target_d = -self.gs.min_dist;
                        }
                    }
                    let (crx, cry) = self.get_pt_cur(self.gs.zp0, self.gs.rp0);
                    let (cpx, cpy) = self.get_pt_cur(self.gs.zp1, pt);
                    let cur_d = Self::project(self.gs.pv, cpx - crx, cpy - cry);
                    let z1 = self.gs.zp1;
                    self.move_point(z1, pt, target_d - cur_d);
                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = pt;
                    if set_rp0 {
                        self.gs.rp0 = pt;
                    }
                }

                _ => {}
            }
        }
        self.call_depth -= 1;
    }

    fn exec_deltap(&mut self, base_off: i32) {
        let n = self.pop().clamp(0, 1024);
        let z0 = self.gs.zp0;
        let step = 64 >> self.gs.delta_shift;
        for _ in 0..n {
            let pt = self.pop() as usize;
            let arg = self.pop();
            let rel_ppem = ((arg >> 4) & 0xF) + base_off + self.gs.delta_base;
            if rel_ppem == self.ppem {
                let mag = arg & 0xF;
                let steps = if mag < 8 { mag - 8 } else { mag - 7 };
                self.move_point(z0, pt, steps * step);
            }
        }
    }

    fn exec_deltac(&mut self, base_off: i32) {
        let n = self.pop().clamp(0, 1024);
        let step = 64 >> self.gs.delta_shift;
        for _ in 0..n {
            let idx = self.pop() as usize;
            let arg = self.pop();
            let rel_ppem = ((arg >> 4) & 0xF) + base_off + self.gs.delta_base;
            if rel_ppem == self.ppem && idx < self.cvt.len() {
                let mag = arg & 0xF;
                let steps = if mag < 8 { mag - 8 } else { mag - 7 };
                self.cvt[idx] = self.cvt[idx].saturating_add(steps * step);
            }
        }
    }

    /// TrueType `IUP[0=Y, 1=X]`: interpolate untouched contour points between adjacent touched points.
    fn exec_iup(&mut self, is_x: bool) {
        let z = &mut self.zones[1];
        let n_glyph = z.len().saturating_sub(4);
        let touch_bit = if is_x { TAG_TOUCH_X } else { TAG_TOUCH_Y };
        let (orig, cur) = if is_x {
            (&z.orig_x, &mut z.cur_x)
        } else {
            (&z.orig_y, &mut z.cur_y)
        };

        let mut start = 0usize;
        for &end_raw in &z.end_pts {
            let end = end_raw.min(n_glyph.saturating_sub(1));
            if end < start || start >= n_glyph {
                start = end_raw + 1;
                continue;
            }
            let cnt = end - start + 1;
            let mut touched: Vec<usize> = Vec::new();
            for p in start..=end {
                if (z.tags[p] & touch_bit) != 0 {
                    touched.push(p);
                }
            }
            if touched.is_empty() {
                start = end + 1;
                continue;
            }
            if touched.len() == 1 {
                let t = touched[0];
                let delta = cur[t] - orig[t];
                for p in start..=end {
                    if p != t {
                        cur[p] = orig[p].saturating_add(delta);
                    }
                }
                start = end + 1;
                continue;
            }
            // Interpolate each untouched span between consecutive touched points (wrapping around contour)
            let nt = touched.len();
            for k in 0..nt {
                let t1 = touched[k];
                let t2 = touched[(k + 1) % nt];
                let o1 = orig[t1];
                let o2 = orig[t2];
                let c1 = cur[t1];
                let c2 = cur[t2];
                let (lo_o, hi_o, lo_c, hi_c) = if o1 <= o2 {
                    (o1, o2, c1, c2)
                } else {
                    (o2, o1, c2, c1)
                };
                let d_lo = lo_c - lo_o;
                let d_hi = hi_c - hi_o;
                let o_span = hi_o - lo_o;
                let c_span = hi_c - lo_c;

                let mut idx = t1;
                loop {
                    idx = if idx == end { start } else { idx + 1 };
                    if idx == t2 {
                        break;
                    }
                    let op = orig[idx];
                    cur[idx] = if op <= lo_o {
                        op.saturating_add(d_lo)
                    } else if op >= hi_o {
                        op.saturating_add(d_hi)
                    } else if o_span > 0 {
                        lo_c + (((op - lo_o) as i64) * (c_span as i64) / (o_span as i64)) as i32
                    } else {
                        op.saturating_add(d_lo)
                    };
                }
            }
            let _ = cnt;
            start = end + 1;
        }
    }
}
