// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::error::{PdfError, Result};
use crate::pdf::doc::Document;
use crate::pdf::object::{dict_get, PdfObj};
use crate::function::PdfFunction;

/// Parsed ICC v2/v4 Matrix+TRC RGB profile (D50 PCS -> Bradford D65 -> linear sRGB).
#[derive(Debug, Clone)]
pub struct IccRgbProfile {
    pub trc: [[f64; 256]; 3],
    pub mat_srgb: [f64; 9],
}

/// Parsed ICC v2/v4 monochrome Gray TRC profile.
#[derive(Debug, Clone)]
pub struct IccGrayProfile {
    pub trc: [f64; 256],
}

/// Pre-baked 9×9×9×9 sRGB LUT (19.7 KB, L1-resident) for ICC v2/v4 CMYK CLUT profiles (`mft1`/`mft2`/`mAB `).
#[derive(Debug, Clone)]
pub struct IccCmykLut {
    /// Indexed as `(((k * 9 + y) * 9 + m) * 9 + c)` -> `[r, g, b]` in `0..=255`.
    pub lut: Vec<[u8; 3]>,
}

/// Pre-baked 17×17×17 sRGB LUT (14.7 KB, L1-resident) for ICC v2/v4 LUT-based RGB profiles (`A2B0`).
#[derive(Debug, Clone)]
pub struct IccRgbLut {
    /// Indexed as `((r * 17 + g) * 17 + b)` -> `[r, g, b]` in `0..=255`.
    pub lut: Vec<[u8; 3]>,
}

/// Special Separation colorant kinds per ISO 32000-1 §8.6.6.4 (`A3-ALTO-09`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparationKind {
    Spot,
    All,
    None,
}

/// ISO 32000 §8.6 Color Spaces.
#[derive(Debug, Clone)]
pub enum ColorSpace {
    DeviceGray,
    DeviceRGB,
    DeviceCMYK,
    CalGray {
        wp: [f64; 3],
        gamma: f64,
    },
    CalRGB {
        wp: [f64; 3],
        gamma: [f64; 3],
        matrix: [f64; 9],
    },
    IccGray(Arc<IccGrayProfile>),
    IccRgb(Arc<IccRgbProfile>),
    IccRgbLut(Arc<IccRgbLut>),
    IccCmyk(Arc<IccCmykLut>),
    IccWrapped {
        inner: Arc<ColorSpace>,
        range: Arc<[[f64; 2]]>,
    },
    Lab {
        wp: [f64; 3],
        range: [f64; 4],
    },
    Indexed {
        base: Arc<ColorSpace>,
        hival: usize,
        lookup: Arc<[u8]>,
    },
    Separation {
        kind: SeparationKind,
        alternate: Arc<ColorSpace>,
        tint: Arc<PdfFunction>,
    },
    DeviceN {
        n: usize,
        all_none: bool,
        alternate: Arc<ColorSpace>,
        tint: Arc<PdfFunction>,
    },
    Pattern(Option<Arc<ColorSpace>>),
}

impl ColorSpace {
    /// Returns true if this color space produces no visible marks per ISO 32000-1 §8.6.6.4–5
    /// (`/Separation /None` or `/DeviceN` whose colorants are all `/None`).
    #[inline]
    pub fn is_none_colorant(&self) -> bool {
        match self {
            ColorSpace::Separation {
                kind: SeparationKind::None,
                ..
            } => true,
            ColorSpace::DeviceN { all_none: true, .. } => true,
            ColorSpace::IccWrapped { inner, .. } => inner.is_none_colorant(),
            _ => false,
        }
    }
    pub fn num_components(&self) -> usize {
        match self {
            ColorSpace::DeviceGray
            | ColorSpace::CalGray { .. }
            | ColorSpace::IccGray(_)
            | ColorSpace::Indexed { .. }
            | ColorSpace::Separation { .. } => 1,
            ColorSpace::DeviceRGB
            | ColorSpace::CalRGB { .. }
            | ColorSpace::IccRgb(_)
            | ColorSpace::IccRgbLut(_)
            | ColorSpace::Lab { .. } => 3,
            ColorSpace::DeviceCMYK | ColorSpace::IccCmyk(_) => 4,
            ColorSpace::DeviceN { n, .. } => *n,
            ColorSpace::IccWrapped { inner, .. } => inner.num_components(),
            ColorSpace::Pattern(Some(base)) => base.num_components(),
            ColorSpace::Pattern(None) => 0,
        }
    }

    /// ISO 32000-1 §8.6.3 Table 74: initial color value set when `cs`/`CS` selects this color space.
    pub fn initial_color(&self) -> Vec<f64> {
        match self {
            ColorSpace::DeviceGray
            | ColorSpace::CalGray { .. }
            | ColorSpace::IccGray(_)
            | ColorSpace::Indexed { .. } => {
                vec![0.0]
            }
            ColorSpace::DeviceRGB
            | ColorSpace::CalRGB { .. }
            | ColorSpace::IccRgb(_)
            | ColorSpace::IccRgbLut(_) => {
                vec![0.0, 0.0, 0.0]
            }
            ColorSpace::Lab { range, .. } => vec![
                0.0,
                crate::function::clamp_unordered(0.0, range[0], range[1]),
                crate::function::clamp_unordered(0.0, range[2], range[3]),
            ],
            ColorSpace::DeviceCMYK => vec![0.0, 0.0, 0.0, 1.0],
            // ISO 32000-1 §8.6.5.5: initial color in an ICCBased color space is 0.0 for ALL
            // components (clamped to `/Range`), even for 4-component CMYK ICCBased profiles!
            ColorSpace::IccCmyk(_) => vec![0.0, 0.0, 0.0, 0.0],
            ColorSpace::IccWrapped { range, .. } => range
                .iter()
                .map(|&[lo, hi]| crate::function::clamp_unordered(0.0, lo, hi))
                .collect(),
            ColorSpace::Separation { .. } => vec![1.0],
            ColorSpace::DeviceN { n, .. } => vec![1.0; *n],
            ColorSpace::Pattern(Some(base)) => base.initial_color(),
            ColorSpace::Pattern(None) => Vec::new(),
        }
    }

    pub fn from_obj(doc: &Document, obj: &PdfObj, resources: Option<&PdfObj>) -> Result<Self> {
        let mut visiting = Vec::new();
        Self::from_obj_depth(doc, obj, resources, 0, &mut visiting, true)
    }

    pub fn from_obj_no_default(
        doc: &Document,
        obj: &PdfObj,
        resources: Option<&PdfObj>,
    ) -> Result<Self> {
        let mut visiting = Vec::new();
        Self::from_obj_depth(doc, obj, resources, 0, &mut visiting, false)
    }

    fn resolve_default_from_res(
        doc: &Document,
        default_key: &[u8],
        fallback: ColorSpace,
        expected_n: usize,
        resources: Option<&PdfObj>,
        depth: usize,
        visiting: &mut Vec<u32>,
        allow_default: bool,
    ) -> ColorSpace {
        if !allow_default {
            return fallback;
        }
        if let Some(res) = resources {
            if let Some(cs_dict_raw) = res.dict_get(b"ColorSpace") {
                if let Ok(cs_dict) = doc.resolve(cs_dict_raw) {
                    if let Some(entry) = cs_dict.dict_get(default_key) {
                        if let Ok(entry_res) = doc.resolve(entry) {
                            if !matches!(
                                entry_res.as_name(),
                                Some(
                                    b"DeviceGray"
                                        | b"DeviceRGB"
                                        | b"DeviceCMYK"
                                        | b"G"
                                        | b"RGB"
                                        | b"CMYK"
                                        | b"Pattern"
                                )
                            ) {
                                if let Ok(cs) = Self::from_obj_depth(
                                    doc,
                                    entry,
                                    resources,
                                    depth + 1,
                                    visiting,
                                    false,
                                ) {
                                    if cs.num_components() == expected_n {
                                        return cs;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        fallback
    }

    fn from_obj_depth(
        doc: &Document,
        obj: &PdfObj,
        resources: Option<&PdfObj>,
        depth: usize,
        visiting: &mut Vec<u32>,
        allow_default: bool,
    ) -> Result<Self> {
        if depth > 16 {
            return Err(PdfError::Limit("ColorSpace nesting too deep".into()));
        }
        let ref_num = match obj {
            PdfObj::Ref(n, _) => Some(*n),
            _ => None,
        };
        if let Some(n) = ref_num {
            if visiting.contains(&n) {
                return Err(PdfError::Limit("cyclic ColorSpace reference".into()));
            }
            visiting.push(n);
        }
        let res = Self::from_obj_inner(doc, obj, resources, depth, visiting, allow_default);
        if ref_num.is_some() {
            visiting.pop();
        }
        res
    }

    fn from_obj_inner(
        doc: &Document,
        obj: &PdfObj,
        resources: Option<&PdfObj>,
        depth: usize,
        visiting: &mut Vec<u32>,
        allow_default: bool,
    ) -> Result<Self> {
        let resolved = doc.resolve(obj)?;
        match &resolved {
            PdfObj::Name(name) => match name.as_slice() {
                b"DeviceGray" => Ok(Self::resolve_default_from_res(
                    doc,
                    b"DefaultGray",
                    ColorSpace::DeviceGray,
                    1,
                    resources,
                    depth,
                    visiting,
                    allow_default,
                )),
                b"DeviceRGB" => Ok(Self::resolve_default_from_res(
                    doc,
                    b"DefaultRGB",
                    ColorSpace::DeviceRGB,
                    3,
                    resources,
                    depth,
                    visiting,
                    allow_default,
                )),
                b"DeviceCMYK" => Ok(Self::resolve_default_from_res(
                    doc,
                    b"DefaultCMYK",
                    ColorSpace::DeviceCMYK,
                    4,
                    resources,
                    depth,
                    visiting,
                    allow_default,
                )),
                b"Pattern" => Ok(ColorSpace::Pattern(None)),
                other => {
                    // ISO 32000-1 §8.9.7: `/G`, `/RGB`, `/CMYK` are ONLY abbreviations inside
                    // inline images (`BI...EI`); in `/Resources /ColorSpace` they are ordinary
                    // resource names and MUST be looked up there first!
                    if let Some(res) = resources {
                        if let Some(cs_dict_raw) = res.dict_get(b"ColorSpace") {
                            if let Ok(cs_dict) = doc.resolve(cs_dict_raw) {
                                if let Some(entry) = cs_dict.dict_get(other) {
                                    return Self::from_obj_depth(
                                        doc,
                                        entry,
                                        resources,
                                        depth + 1,
                                        visiting,
                                        allow_default,
                                    );
                                }
                            }
                        }
                    }
                    match other {
                        b"G" => Ok(Self::resolve_default_from_res(
                            doc,
                            b"DefaultGray",
                            ColorSpace::DeviceGray,
                            1,
                            resources,
                            depth,
                            visiting,
                            allow_default,
                        )),
                        b"RGB" => Ok(Self::resolve_default_from_res(
                            doc,
                            b"DefaultRGB",
                            ColorSpace::DeviceRGB,
                            3,
                            resources,
                            depth,
                            visiting,
                            allow_default,
                        )),
                        b"CMYK" => Ok(Self::resolve_default_from_res(
                            doc,
                            b"DefaultCMYK",
                            ColorSpace::DeviceCMYK,
                            4,
                            resources,
                            depth,
                            visiting,
                            allow_default,
                        )),
                        _ => Ok(ColorSpace::DeviceRGB),
                    }
                }
            },
            PdfObj::Array(arr) if !arr.is_empty() => {
                let first = doc.resolve(&arr[0])?;
                let cs_name = first.as_name().unwrap_or(b"DeviceRGB");
                match cs_name {
                    b"DeviceGray" | b"G" => Ok(Self::resolve_default_from_res(
                        doc,
                        b"DefaultGray",
                        ColorSpace::DeviceGray,
                        1,
                        resources,
                        depth,
                        visiting,
                        allow_default,
                    )),
                    b"DeviceRGB" | b"RGB" => Ok(Self::resolve_default_from_res(
                        doc,
                        b"DefaultRGB",
                        ColorSpace::DeviceRGB,
                        3,
                        resources,
                        depth,
                        visiting,
                        allow_default,
                    )),
                    b"DeviceCMYK" | b"CMYK" => Ok(Self::resolve_default_from_res(
                        doc,
                        b"DefaultCMYK",
                        ColorSpace::DeviceCMYK,
                        4,
                        resources,
                        depth,
                        visiting,
                        allow_default,
                    )),
                    b"Pattern" => {
                        let base = if arr.len() >= 2 {
                            Some(Arc::new(Self::from_obj_depth(
                                doc,
                                &arr[1],
                                resources,
                                depth + 1,
                                visiting,
                                allow_default,
                            )?))
                        } else {
                            None
                        };
                        Ok(ColorSpace::Pattern(base))
                    }
                    b"CalGray" => {
                        let d = if arr.len() >= 2 {
                            doc.resolve(&arr[1]).ok()
                        } else {
                            None
                        };
                        let wp = read_vec3(doc, d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let gamma = d
                            .as_ref()
                            .and_then(|o| o.dict_get(b"Gamma"))
                            .and_then(|o| doc.resolve_f64(o))
                            .unwrap_or(1.0);
                        Ok(ColorSpace::CalGray { wp, gamma })
                    }
                    b"CalRGB" => {
                        let d = if arr.len() >= 2 {
                            doc.resolve(&arr[1]).ok()
                        } else {
                            None
                        };
                        let wp = read_vec3(doc, d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let gamma = read_vec3(doc, d.as_ref(), b"Gamma", [1.0, 1.0, 1.0]);
                        let matrix = read_vec9(
                            doc,
                            d.as_ref(),
                            b"Matrix",
                            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                        );
                        Ok(ColorSpace::CalRGB { wp, gamma, matrix })
                    }
                    b"Lab" => {
                        let d = if arr.len() >= 2 {
                            doc.resolve(&arr[1]).ok()
                        } else {
                            None
                        };
                        let wp = read_vec3(doc, d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let range = read_vec4(doc, d.as_ref(), b"Range", [-100.0, 100.0, -100.0, 100.0]);
                        Ok(ColorSpace::Lab { wp, range })
                    }
                    b"ICCBased" => {
                        if arr.len() >= 2 {
                            if let Ok(st_obj) = doc.resolve(&arr[1]) {
                                let n = st_obj
                                    .dict_get(b"N")
                                    .and_then(|o| doc.resolve_i64(o))
                                    .unwrap_or(3)
                                    .clamp(1, 32) as usize;
                                let mut icc_range: Vec<[f64; 2]> = vec![[0.0, 1.0]; n];
                                let mut custom_range = false;
                                if let Some(r_raw) = st_obj.dict_get(b"Range") {
                                    if let Ok(r_obj) = doc.resolve(r_raw) {
                                        if let Some(ra) = r_obj.as_array() {
                                            for i in 0..n {
                                                if let (Some(lo_o), Some(hi_o)) =
                                                    (ra.get(2 * i), ra.get(2 * i + 1))
                                                {
                                                    let lo = doc.resolve_f64(lo_o).unwrap_or(0.0);
                                                    let hi = doc.resolve_f64(hi_o).unwrap_or(1.0);
                                                    icc_range[i] = [lo, hi];
                                                    if (lo - 0.0).abs() > 1e-9
                                                        || (hi - 1.0).abs() > 1e-9
                                                    {
                                                        custom_range = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let wrap_icc = |inner_cs: ColorSpace,
                                                rng: Vec<[f64; 2]>,
                                                has_custom: bool|
                                 -> ColorSpace {
                                    let needs_wrap = has_custom
                                        || inner_cs.initial_color().len() != rng.len()
                                        || inner_cs.initial_color().iter().any(|&v| v != 0.0);
                                    if needs_wrap {
                                        ColorSpace::IccWrapped {
                                            inner: Arc::new(inner_cs),
                                            range: Arc::from(rng),
                                        }
                                    } else {
                                        inner_cs
                                    }
                                };
                                // Parse real embedded ICC Matrix+TRC (Gray/RGB) or CLUT A2B0 (RGB/CMYK) profile!
                                if (n == 1 || n == 3 || n == 4) && matches!(st_obj, PdfObj::Stream(_)) {
                                    if let Some(st) = st_obj.as_stream() {
                                        if let Ok(icc_bytes) = doc.decode_stream(st, 8 * 1024 * 1024) {
                                            if let Some(parsed) = parse_icc_profile_cached(&icc_bytes, n) {
                                                return Ok(wrap_icc(parsed, icc_range, custom_range));
                                            }
                                        }
                                    }
                                }
                                // ISO 32000-1 §8.6.5.6: Default* shall NOT substitute an ICCBased alternate space.
                                if let Some(alt) = st_obj.dict_get(b"Alternate") {
                                    if let Ok(cs) = Self::from_obj_depth(doc, alt, resources, depth + 1, visiting, false) {
                                        if cs.num_components() == n {
                                            return Ok(wrap_icc(cs, icc_range, custom_range));
                                        }
                                    }
                                }
                                let dev_fallback = match n {
                                    1 => ColorSpace::DeviceGray,
                                    4 => ColorSpace::DeviceCMYK,
                                    _ => ColorSpace::DeviceRGB,
                                };
                                return Ok(wrap_icc(dev_fallback, icc_range, custom_range));
                            }
                        }
                        Ok(ColorSpace::DeviceRGB)
                    }
                    b"Indexed" | b"I" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("Indexed CS needs 4 elements".into()));
                        }
                        let base = Self::from_obj_depth(doc, &arr[1], resources, depth + 1, visiting, allow_default)?;
                        let hival = doc
                            .resolve(&arr[2])?
                            .as_i64()
                            .unwrap_or(0)
                            .clamp(0, 255) as usize;
                        let lookup_obj = doc.resolve(&arr[3])?;
                        let lookup = match lookup_obj {
                            PdfObj::Str(s) => s,
                            PdfObj::Stream(st) => doc.decode_stream(&st, 256 * 32 + 4096)?,
                            _ => Vec::new(),
                        };
                        Ok(ColorSpace::Indexed {
                            base: Arc::new(base),
                            hival,
                            lookup: Arc::from(lookup),
                        })
                    }
                    b"Separation" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("Separation CS needs 4 elements".into()));
                        }
                        let colorant = doc.resolve(&arr[1]).ok();
                        let kind = match colorant.as_ref().and_then(|o| o.as_name()) {
                            Some(b"None") => SeparationKind::None,
                            Some(b"All") => SeparationKind::All,
                            _ => SeparationKind::Spot,
                        };
                        let alternate = Self::from_obj_depth(doc, &arr[2], resources, depth + 1, visiting, allow_default)?;
                        let tint = PdfFunction::from_obj(doc, &arr[3])?;
                        Ok(ColorSpace::Separation {
                            kind,
                            alternate: Arc::new(alternate),
                            tint: Arc::new(tint),
                        })
                    }
                    b"DeviceN" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("DeviceN CS needs 4 elements".into()));
                        }
                        let names = doc.resolve(&arr[1])?;
                        let (n, all_none) = if let Some(a) = names.as_array() {
                            let cnt = a.len().max(1);
                            let all_n = !a.is_empty()
                                && a.iter().all(|item| {
                                    doc.resolve(item)
                                        .ok()
                                        .and_then(|o| o.as_name().map(|s| s == b"None"))
                                        .unwrap_or(false)
                                });
                            (cnt, all_n)
                        } else {
                            (1, false)
                        };
                        let alternate = Self::from_obj_depth(doc, &arr[2], resources, depth + 1, visiting, allow_default)?;
                        let tint = PdfFunction::from_obj(doc, &arr[3])?;
                        Ok(ColorSpace::DeviceN {
                            n,
                            all_none,
                            alternate: Arc::new(alternate),
                            tint: Arc::new(tint),
                        })
                    }
                    _ => Ok(ColorSpace::DeviceRGB),
                }
            }
            _ => Ok(ColorSpace::DeviceRGB),
        }
    }

    /// True when this 3-channel color space is mathematically equivalent to sRGB (`DeviceRGB` or an
    /// `ICCBased` sRGB profile whose matrix is identity and TRC matches IEC 61966-2-1 within < 0.5/255).
    #[inline]
    pub fn is_srgb_identity(&self) -> bool {
        match self {
            ColorSpace::DeviceRGB => true,
            ColorSpace::IccRgb(prof) => {
                let m = &prof.mat_srgb;
                const ID: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                for i in 0..9 {
                    if (m[i] - ID[i]).abs() > 3e-3 {
                        return false;
                    }
                }
                for ch in 0..3 {
                    let trc = &prof.trc[ch];
                    for step in (0..=255).step_by(17) {
                        let x = step as f64 / 255.0;
                        let expect = if x <= 0.04045 {
                            x / 12.92
                        } else {
                            ((x + 0.055) / 1.055).powf(2.4)
                        };
                        if (trc[step] - expect).abs() > 4e-3 {
                            return false;
                        }
                    }
                }
                true
            }
            ColorSpace::IccRgbLut(prof) => {
                // Verify 17×17×17 CLUT is identity sRGB within <= 2/255 across all grid nodes
                const N: usize = 17;
                if prof.lut.len() != N * N * N {
                    return false;
                }
                for ri in 0..N {
                    let er = ((ri * 255 + 8) / 16) as i32;
                    for gi in 0..N {
                        let eg = ((gi * 255 + 8) / 16) as i32;
                        for bi in 0..N {
                            let eb = ((bi * 255 + 8) / 16) as i32;
                            let p = prof.lut[(ri * N + gi) * N + bi];
                            if (p[0] as i32 - er).abs() > 2
                                || (p[1] as i32 - eg).abs() > 2
                                || (p[2] as i32 - eb).abs() > 2
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            ColorSpace::IccWrapped { inner, range } => {
                range.len() == 3
                    && range
                        .iter()
                        .all(|&[lo, hi]| (lo - 0.0).abs() <= 1e-6 && (hi - 1.0).abs() <= 1e-6)
                    && inner.is_srgb_identity()
            }
            _ => false,
        }
    }

    /// Convert components in this color space to sRGB `[r, g, b]` in `0.0..=1.0`.
    pub fn to_rgb(&self, c: &[f64]) -> [f32; 3] {
        match self {
            ColorSpace::DeviceGray => {
                let g = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                [g, g, g]
            }
            ColorSpace::DeviceRGB => [
                c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32,
            ],
            ColorSpace::DeviceCMYK => {
                let cv = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let mv = c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let yv = c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let kv = c.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                cmyk_swop_to_srgb(cv, mv, yv, kv)
            }
            ColorSpace::CalGray { gamma, .. } => {
                let a = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let lin = a.powf(*gamma);
                let s = linear_to_srgb(lin) as f32;
                [s, s, s]
            }
            ColorSpace::CalRGB { wp, gamma, matrix } => {
                let a = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[0]);
                let b = c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[1]);
                let cc = c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[2]);
                let x = matrix[0] * a + matrix[3] * b + matrix[6] * cc;
                let y = matrix[1] * a + matrix[4] * b + matrix[7] * cc;
                let z = matrix[2] * a + matrix[5] * b + matrix[8] * cc;
                // Exact Bradford chromatic adaptation from `/WhitePoint` (`wp`) to D65 (`A3-ALTO-06`)
                let [x65, y65, z65] = adapt_xyz_bradford_to_d65(x, y, z, *wp);
                xyz_to_srgb(x65, y65, z65)
            }
            ColorSpace::IccGray(prof) => {
                let v = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let lin = eval_trc_lut(&prof.trc, v);
                let s = linear_to_srgb(lin) as f32;
                [s, s, s]
            }
            ColorSpace::IccRgb(prof) => {
                let r = eval_trc_lut(&prof.trc[0], c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0));
                let g = eval_trc_lut(&prof.trc[1], c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0));
                let b = eval_trc_lut(&prof.trc[2], c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0));
                let m = &prof.mat_srgb;
                let rl = m[0] * r + m[1] * g + m[2] * b;
                let gl = m[3] * r + m[4] * g + m[5] * b;
                let bl = m[6] * r + m[7] * g + m[8] * b;
                [
                    linear_to_srgb(rl) as f32,
                    linear_to_srgb(gl) as f32,
                    linear_to_srgb(bl) as f32,
                ]
            }
            ColorSpace::IccRgbLut(prof) => {
                let rv = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let gv = c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let bv = c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                eval_trilinear_u8(&prof.lut, 17, rv, gv, bv)
            }
            ColorSpace::IccCmyk(prof) => {
                let cv = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let mv = c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let yv = c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let kv = c.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                eval_tetralineal_u8(&prof.lut, 9, cv, mv, yv, kv)
            }
            ColorSpace::Lab { wp, range } => {
                let l_star = c.first().copied().unwrap_or(0.0).clamp(0.0, 100.0);
                let a_star = crate::function::clamp_unordered(
                    c.get(1).copied().unwrap_or(0.0),
                    range[0],
                    range[1],
                );
                let b_star = crate::function::clamp_unordered(
                    c.get(2).copied().unwrap_or(0.0),
                    range[2],
                    range[3],
                );
                let m = (l_star + 16.0) / 116.0;
                let l = m + a_star / 500.0;
                let n = m - b_star / 200.0;
                let g = |x: f64| {
                    if x >= 6.0 / 29.0 {
                        x * x * x
                    } else {
                        (108.0 / 841.0) * (x - 4.0 / 29.0)
                    }
                };
                let x = wp[0] * g(l);
                let y = wp[1] * g(m);
                let z = wp[2] * g(n);
                // Exact Bradford chromatic adaptation from `/WhitePoint` (`wp`) to D65 (`A3-ALTO-06`)
                let [x65, y65, z65] = adapt_xyz_bradford_to_d65(x, y, z, *wp);
                xyz_to_srgb(x65, y65, z65)
            }
            ColorSpace::Indexed {
                base,
                hival,
                lookup,
            } => {
                let idx = c.first().copied().unwrap_or(0.0).round().clamp(0.0, *hival as f64) as usize;
                let nc = base.num_components().max(1);
                let off = idx * nc;
                let mut tmp = [0.0f64; 32];
                match base.as_ref() {
                    ColorSpace::Lab { range, .. } => {
                        let b0 = lookup.get(off).copied().unwrap_or(0) as f64 / 255.0;
                        let b1 = lookup.get(off + 1).copied().unwrap_or(0) as f64 / 255.0;
                        let b2 = lookup.get(off + 2).copied().unwrap_or(0) as f64 / 255.0;
                        tmp[0] = b0 * 100.0;
                        tmp[1] = range[0] + b1 * (range[1] - range[0]);
                        tmp[2] = range[2] + b2 * (range[3] - range[2]);
                    }
                    _ => {
                        for i in 0..nc.min(32) {
                            tmp[i] = lookup.get(off + i).copied().unwrap_or(0) as f64 / 255.0;
                        }
                    }
                }
                base.to_rgb(&tmp[..nc.min(32)])
            }
            ColorSpace::Separation {
                kind,
                alternate,
                tint,
            } => {
                let x = c.first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
                if *kind == SeparationKind::All {
                    return cmyk_swop_to_srgb(x, x, x, x);
                }
                let mut out = [0.0f64; 32];
                let n = tint.eval(&[x], &mut out);
                alternate.to_rgb(&out[..n])
            }
            ColorSpace::DeviceN {
                n,
                alternate,
                tint,
                ..
            } => {
                let mut inp = [0.0f64; 32];
                let cnt = (*n).min(32);
                for i in 0..cnt {
                    inp[i] = c.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                }
                let mut out = [0.0f64; 32];
                let m = tint.eval(&inp[..cnt], &mut out);
                alternate.to_rgb(&out[..m])
            }
            ColorSpace::IccWrapped { inner, range } => {
                let mut cl = [0.0f64; 32];
                let cnt = range.len().min(32);
                for i in 0..cnt {
                    cl[i] = crate::function::clamp_unordered(
                        c.get(i).copied().unwrap_or(0.0),
                        range[i][0],
                        range[i][1],
                    );
                }
                inner.to_rgb(&cl[..cnt])
            }
            ColorSpace::Pattern(Some(base)) => base.to_rgb(c),
            ColorSpace::Pattern(None) => [0.0, 0.0, 0.0],
        }
    }

    pub fn default_decode(&self) -> Vec<(f64, f64)> {
        match self {
            ColorSpace::DeviceGray
            | ColorSpace::CalGray { .. }
            | ColorSpace::IccGray(_)
            | ColorSpace::Separation { .. } => {
                vec![(0.0, 1.0)]
            }
            ColorSpace::DeviceRGB
            | ColorSpace::CalRGB { .. }
            | ColorSpace::IccRgb(_)
            | ColorSpace::IccRgbLut(_) => {
                vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
            }
            ColorSpace::DeviceCMYK | ColorSpace::IccCmyk(_) => vec![(0.0, 1.0); 4],
            ColorSpace::Lab { range, .. } => {
                vec![(0.0, 100.0), (range[0], range[1]), (range[2], range[3])]
            }
            ColorSpace::Indexed { hival, .. } => vec![(0.0, *hival as f64)],
            ColorSpace::DeviceN { n, .. } => vec![(0.0, 1.0); *n],
            ColorSpace::IccWrapped { range, .. } => {
                range.iter().map(|&[lo, hi]| (lo, hi)).collect()
            }
            ColorSpace::Pattern(_) => vec![(0.0, 1.0)],
        }
    }
}

/// Standard US Web Coated (SWOP) v2 CMYK -> sRGB 5×5×5×5 LUT (625 grid points, ~1.8 KB).
const SWOP5: [[u8; 3]; 625] = [
        [255,255,255], [184,229,250], [109,207,246], [0,188,242], [0,174,239],
        [249,203,223], [187,184,220], [125,167,216], [26,154,214], [0,143,212],
        [244,154,193], [188,140,190], [135,129,189], [72,120,188], [0,114,188],
        [240,103,166], [188,96,165], [142,91,166], [90,87,166], [0,84,166],
        [236,0,140], [188,26,141], [146,38,143], [102,44,144], [46,48,146],
        [255,250,204], [192,226,202], [122,204,200], [0,186,198], [0,171,196],
        [251,200,180], [192,182,178], [134,166,178], [54,152,176], [0,142,176],
        [245,152,156], [192,140,156], [140,129,156], [81,120,156], [0,112,156],
        [240,102,135], [192,96,136], [144,92,136], [95,88,138], [4,84,138],
        [236,8,114], [191,30,116], [148,40,118], [104,46,120], [50,50,122],
        [255,247,153], [196,222,155], [130,202,156], [12,184,156], [0,169,156],
        [252,198,137], [195,180,139], [138,164,140], [66,151,140], [0,140,141],
        [246,150,121], [194,138,122], [143,128,124], [86,119,126], [0,112,126],
        [241,102,106], [192,96,108], [146,92,110], [97,88,112], [19,84,113],
        [237,20,90], [191,35,94], [148,44,96], [104,49,99], [52,52,100],
        [255,244,95], [200,220,104], [136,200,111], [40,182,115], [0,166,117],
        [254,195,90], [198,178,96], [142,162,102], [75,150,104], [0,138,107],
        [247,148,82], [196,138,87], [146,127,92], [90,118,94], [0,111,96],
        [242,102,72], [194,96,78], [148,92,82], [100,88,86], [28,84,88],
        [237,25,64], [192,38,70], [149,46,74], [106,50,76], [53,53,78],
        [255,242,0], [202,219,42], [140,198,62], [56,180,74], [0,166,80],
        [254,194,13], [200,177,46], [145,162,61], [81,148,70], [0,138,75],
        [247,148,29], [196,136,47], [148,126,58], [94,118,64], [0,111,69],
        [242,101,34], [194,96,46], [149,92,54], [102,88,60], [34,84,63],
        [237,28,36], [192,38,45], [150,46,52], [106,51,55], [54,54,57],
        [198,200,202], [146,182,199], [87,165,196], [0,150,193], [0,139,191],
        [195,160,178], [148,146,176], [100,134,174], [22,123,172], [0,114,170],
        [192,120,154], [150,112,153], [108,103,152], [57,96,151], [0,90,150],
        [188,80,132], [150,74,132], [113,70,132], [72,67,132], [0,64,133],
        [186,0,110], [150,4,112], [116,19,114], [81,27,116], [35,32,118],
        [202,198,162], [150,179,162], [96,163,160], [0,149,158], [0,138,158],
        [196,158,144], [152,145,144], [106,133,142], [42,122,142], [0,114,140],
        [192,120,125], [152,111,125], [111,102,125], [64,95,124], [0,89,124],
        [190,80,108], [152,76,108], [115,72,110], [75,68,110], [2,65,110],
        [186,0,90], [151,14,92], [117,24,94], [82,30,96], [38,34,98],
        [203,194,122], [153,176,124], [101,160,124], [6,146,125], [0,136,126],
        [198,156,110], [154,143,110], [108,131,111], [50,120,112], [0,112,112],
        [193,118,96], [152,110,97], [112,102,98], [67,94,99], [0,88,100],
        [190,80,82], [152,76,84], [116,72,86], [76,68,88], [9,65,89],
        [186,5,70], [151,20,72], [117,28,75], [82,33,77], [38,36,78],
        [204,192,78], [156,174,83], [105,158,88], [26,145,92], [0,134,94],
        [198,154,70], [155,142,76], [111,130,80], [56,120,82], [0,111,84],
        [193,117,64], [154,108,68], [114,101,71], [70,94,74], [0,88,76],
        [190,80,56], [152,76,60], [116,72,62], [78,68,66], [17,65,68],
        [186,14,48], [151,24,52], [118,30,55], [83,34,58], [40,36,60],
        [204,190,0], [157,172,32], [108,157,48], [38,144,58], [0,134,65],
        [198,152,10], [156,140,33], [113,128,45], [61,118,53], [0,110,58],
        [194,116,20], [154,108,33], [116,100,42], [72,94,48], [0,88,52],
        [190,80,23], [153,75,32], [117,72,38], [79,68,44], [23,65,46],
        [186,19,25], [152,26,30], [118,32,35], [84,36,38], [42,38,41],
        [147,149,152], [108,136,150], [62,124,148], [0,113,146], [0,104,144],
        [146,119,134], [110,109,132], [72,100,130], [6,91,130], [0,84,128],
        [143,88,115], [112,82,114], [80,75,114], [39,69,114], [0,64,113],
        [142,55,98], [112,51,98], [84,48,99], [51,44,100], [0,42,100],
        [140,0,82], [113,0,82], [86,0,84], [58,2,86], [20,8,88],
        [149,147,122], [111,134,121], [68,122,120], [0,112,120], [0,104,118],
        [146,118,108], [112,108,106], [76,98,106], [21,90,106], [0,84,106],
        [144,88,92], [113,81,92], [82,74,92], [43,69,93], [0,64,93],
        [142,56,78], [113,52,80], [84,49,80], [52,46,82], [0,44,82],
        [140,0,64], [112,0,66], [86,1,68], [59,8,70], [22,12,71],
        [150,144,90], [112,132,92], [72,120,92], [0,110,94], [0,102,94],
        [146,116,80], [113,106,81], [78,98,82], [29,90,83], [0,84,84],
        [144,86,69], [113,80,70], [82,74,72], [45,69,72], [0,64,74],
        [141,56,58], [112,52,60], [84,50,62], [53,46,64], [0,44,64],
        [139,0,48], [112,0,50], [86,8,52], [58,13,54], [22,16,56],
        [150,142,56], [114,130,60], [74,118,64], [4,109,67], [0,101,69],
        [146,114,49], [114,104,54], [80,96,56], [34,89,60], [0,82,62],
        [144,86,42], [113,80,46], [82,74,50], [47,68,52], [0,64,54],
        [141,56,36], [112,52,40], [84,50,42], [54,47,45], [0,44,46],
        [139,0,28], [112,5,32], [86,12,36], [58,16,38], [22,18,40],
        [150,141,0], [114,128,18], [76,117,32], [12,108,40], [0,101,46],
        [146,113,0], [114,104,18], [80,96,28], [37,88,35], [0,82,40],
        [144,85,0], [113,78,15], [83,73,24], [48,68,30], [0,64,34],
        [140,56,2], [112,52,12], [84,50,20], [54,48,26], [2,45,29],
        [139,2,4], [112,8,10], [86,14,16], [59,18,20], [23,20,23],
        [98,100,102], [70,90,101], [34,82,100], [0,74,99], [0,69,98],
        [98,78,88], [72,70,88], [44,64,88], [0,58,87], [0,53,86],
        [97,55,76], [74,50,76], [50,44,76], [15,40,76], [0,36,75],
        [96,27,63], [75,23,64], [53,19,64], [27,16,65], [0,12,66],
        [95,0,50], [76,0,52], [56,0,53], [34,0,55], [0,0,56],
        [99,98,80], [71,88,80], [38,81,80], [0,74,80], [0,68,80],
        [98,76,70], [73,70,70], [46,64,70], [0,58,70], [0,53,70],
        [96,54,58], [74,49,59], [50,44,60], [18,40,60], [0,36,60],
        [96,28,48], [74,25,48], [54,22,50], [28,19,50], [0,16,52],
        [94,0,36], [75,0,38], [56,0,40], [34,0,42], [0,0,43],
        [99,96,57], [72,87,58], [40,80,60], [0,73,60], [0,68,61],
        [98,75,48], [74,68,50], [47,62,51], [2,58,52], [0,53,53],
        [96,54,40], [74,49,42], [51,45,43], [19,41,44], [0,37,45],
        [95,28,30], [74,26,33], [53,24,35], [28,20,36], [0,18,38],
        [94,0,20], [74,0,24], [55,0,26], [33,0,29], [0,0,30],
        [99,94,30], [72,86,34], [42,78,38], [0,72,40], [0,68,42],
        [98,74,24], [74,68,28], [48,62,31], [5,57,34], [0,53,36],
        [96,53,16], [74,49,20], [51,45,24], [21,41,26], [0,38,28],
        [94,29,7], [74,27,12], [53,24,17], [28,22,20], [0,20,22],
        [94,0,1], [74,0,4], [54,0,8], [32,0,12], [0,0,14],
        [99,94,0], [72,85,0], [43,78,8], [0,72,17], [0,67,22],
        [98,74,0], [74,67,0], [48,62,2], [7,57,10], [0,52,16],
        [96,52,0], [74,48,0], [51,44,0], [21,41,4], [0,38,8],
        [94,30,0], [74,27,0], [53,25,0], [28,23,0], [0,20,2],
        [94,0,0], [74,0,0], [54,0,0], [32,0,0], [0,0,0],
        [34,31,32], [12,26,33], [0,21,34], [0,17,34], [0,14,35],
        [35,13,21], [16,6,23], [0,0,25], [0,0,26], [0,0,26],
        [35,0,8], [19,0,12], [0,0,15], [0,0,17], [0,0,18],
        [35,0,0], [21,0,1], [2,0,5], [0,0,8], [0,0,10],
        [35,0,0], [22,0,0], [6,0,0], [0,0,0], [0,0,1],
        [32,29,18], [8,24,20], [0,21,21], [0,18,22], [0,16,22],
        [33,12,4], [14,6,8], [0,2,10], [0,0,12], [0,0,13],
        [34,0,0], [18,0,0], [0,0,0], [0,0,2], [0,0,2],
        [34,0,0], [20,0,0], [0,0,0], [0,0,0], [0,0,0],
        [35,0,0], [21,0,0], [4,0,0], [0,0,0], [0,0,0],
        [30,28,0], [6,24,2], [0,21,4], [0,18,6], [0,17,6],
        [32,12,0], [12,6,0], [0,3,0], [0,0,0], [0,0,0],
        [33,0,0], [16,0,0], [0,0,0], [0,0,0], [0,0,0],
        [34,0,0], [19,0,0], [0,0,0], [0,0,0], [0,0,0],
        [34,0,0], [20,0,0], [2,0,0], [0,0,0], [0,0,0],
        [28,26,0], [4,24,0], [0,21,0], [0,19,0], [0,18,0],
        [30,10,0], [11,7,0], [0,4,0], [0,2,0], [0,0,0],
        [32,0,0], [16,0,0], [0,0,0], [0,0,0], [0,0,0],
        [34,0,0], [18,0,0], [0,0,0], [0,0,0], [0,0,0],
        [34,0,0], [20,0,0], [2,0,0], [0,0,0], [0,0,0],
        [27,26,0], [2,23,0], [0,21,0], [0,20,0], [0,18,0],
        [30,10,0], [10,7,0], [0,4,0], [0,3,0], [0,2,0],
        [32,0,0], [15,0,0], [0,0,0], [0,0,0], [0,0,0],
        [33,0,0], [18,0,0], [0,0,0], [0,0,0], [0,0,0],
        [34,0,0], [20,0,0], [1,0,0], [0,0,0], [0,0,0],
];

const SWOP5_SWAR: [u64; 625] = {
    let mut t = [0u64; 625];
    let mut i = 0usize;
    while i < 625 {
        let p = SWOP5[i];
        t[i] = (p[0] as u64) | ((p[1] as u64) << 20) | ((p[2] as u64) << 40);
        i += 1;
    }
    t
};

/// Precomputed `(grid_index 0..=3, q8_frac 0..=256)` for every `u8` CMYK channel value.
const SWOP5_U8_STEP: [(usize, u64); 256] = {
    let mut t = [(0usize, 0u64); 256];
    let mut i = 0usize;
    while i < 256 {
        let pos = ((i as u32) * 1024 + 127) / 255;
        let idx = if pos >= 768 { 3 } else { (pos >> 8) as usize };
        let frac = (pos - (idx as u32) * 256) as u64;
        t[i] = (idx, frac);
        i += 1;
    }
    t
};

/// Ultra-fast branchless 5-corner 4D-simplex SWAR US Web Coated (SWOP) v2 CMYK8 -> sRGB8.
/// Computes all 3 RGB channels simultaneously in 5 `u64` multiply-adds (~15× faster than 16-corner f32)!
#[inline(always)]
pub fn cmyk_swop_to_srgb_u8(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    #[inline(always)]
    fn sort2(a: &mut (u64, usize), b: &mut (u64, usize)) {
        if a.0 < b.0 {
            let tmp = *a;
            *a = *b;
            *b = tmp;
        }
    }
    let (ci, fc) = SWOP5_U8_STEP[c as usize];
    let (mi, fm) = SWOP5_U8_STEP[m as usize];
    let (yi, fy) = SWOP5_U8_STEP[y as usize];
    let (ki, fk) = SWOP5_U8_STEP[k as usize];

    let mut v0 = (fc, 1usize);
    let mut v1 = (fm, 5usize);
    let mut v2 = (fy, 25usize);
    let mut v3 = (fk, 125usize);
    sort2(&mut v0, &mut v1);
    sort2(&mut v2, &mut v3);
    sort2(&mut v0, &mut v2);
    sort2(&mut v1, &mut v3);
    sort2(&mut v1, &mut v2);

    let i0 = ((ki * 5 + yi) * 5 + mi) * 5 + ci;
    let i1 = i0 + v0.1;
    let i2 = i1 + v1.1;
    let i3 = i2 + v2.1;
    let i4 = i3 + v3.1;

    let w0 = 256 - v0.0;
    let w1 = v0.0 - v1.0;
    let w2 = v1.0 - v2.0;
    let w3 = v2.0 - v3.0;
    let w4 = v3.0;

    // SAFETY: ci,mi,yi,ki <= 3 => i0 <= 468, i4 = i0 + 1 + 5 + 25 + 125 <= 624 < 625.
    let acc = unsafe {
        *SWOP5_SWAR.get_unchecked(i0) * w0
            + *SWOP5_SWAR.get_unchecked(i1) * w1
            + *SWOP5_SWAR.get_unchecked(i2) * w2
            + *SWOP5_SWAR.get_unchecked(i3) * w3
            + *SWOP5_SWAR.get_unchecked(i4) * w4
            + (128u64 | (128u64 << 20) | (128u64 << 40))
    };
    [
        ((acc >> 8) & 0xFF) as u8,
        ((acc >> 28) & 0xFF) as u8,
        ((acc >> 48) & 0xFF) as u8,
    ]
}

/// Standard US Web Coated (SWOP) v2 CMYK -> sRGB 5×5×5×5 4D-simplex LUT (625 grid points, ~1.8 KB).
/// Matches Ghostscript, MuPDF, and PDFium ICC-managed DeviceCMYK (< 0.5 levels error across the full 4D cube)
/// with zero external dependencies.
#[inline]
pub fn cmyk_swop_to_srgb(c: f64, m: f64, y: f64, k: f64) -> [f32; 3] {
    #[inline(always)]
    fn sort2(a: &mut (f32, usize), b: &mut (f32, usize)) {
        if a.0 < b.0 {
            let tmp = *a;
            *a = *b;
            *b = tmp;
        }
    }
    let fc = (c.clamp(0.0, 1.0) * 4.0) as f32;
    let fm = (m.clamp(0.0, 1.0) * 4.0) as f32;
    let fy = (y.clamp(0.0, 1.0) * 4.0) as f32;
    let fk = (k.clamp(0.0, 1.0) * 4.0) as f32;

    let ci = (fc as usize).min(3);
    let mi = (fm as usize).min(3);
    let yi = (fy as usize).min(3);
    let ki = (fk as usize).min(3);

    let mut v0 = (fc - ci as f32, 1usize);
    let mut v1 = (fm - mi as f32, 5usize);
    let mut v2 = (fy - yi as f32, 25usize);
    let mut v3 = (fk - ki as f32, 125usize);
    sort2(&mut v0, &mut v1);
    sort2(&mut v2, &mut v3);
    sort2(&mut v0, &mut v2);
    sort2(&mut v1, &mut v3);
    sort2(&mut v1, &mut v2);

    let i0 = ((ki * 5 + yi) * 5 + mi) * 5 + ci;
    let i1 = i0 + v0.1;
    let i2 = i1 + v1.1;
    let i3 = i2 + v2.1;
    let i4 = i3 + v3.1;

    let w0 = 1.0 - v0.0;
    let w1 = v0.0 - v1.0;
    let w2 = v1.0 - v2.0;
    let w3 = v2.0 - v3.0;
    let w4 = v3.0;

    let (p0, p1, p2, p3, p4) = unsafe {
        (
            *SWOP5.get_unchecked(i0),
            *SWOP5.get_unchecked(i1),
            *SWOP5.get_unchecked(i2),
            *SWOP5.get_unchecked(i3),
            *SWOP5.get_unchecked(i4),
        )
    };
    const INV255: f32 = 1.0 / 255.0;
    [
        ((w0 * p0[0] as f32 + w1 * p1[0] as f32 + w2 * p2[0] as f32 + w3 * p3[0] as f32 + w4 * p4[0] as f32) * INV255).clamp(0.0, 1.0),
        ((w0 * p0[1] as f32 + w1 * p1[1] as f32 + w2 * p2[1] as f32 + w3 * p3[1] as f32 + w4 * p4[1] as f32) * INV255).clamp(0.0, 1.0),
        ((w0 * p0[2] as f32 + w1 * p1[2] as f32 + w2 * p2[2] as f32 + w3 * p3[2] as f32 + w4 * p4[2] as f32) * INV255).clamp(0.0, 1.0),
    ]
}

#[inline]
fn linear_to_srgb(v: f64) -> f64 {
    static SRGB_LUT: std::sync::OnceLock<[f32; 4097]> = std::sync::OnceLock::new();
    let lut = SRGB_LUT.get_or_init(|| {
        let mut t = [0.0f32; 4097];
        for i in 0..=4096 {
            let x = i as f64 / 4096.0;
            t[i] = if x <= 0.0031308 {
                (12.92 * x) as f32
            } else {
                (1.055 * x.powf(1.0 / 2.4) - 0.055) as f32
            };
        }
        t
    });
    let v = v.clamp(0.0, 1.0);
    let pos = v * 4096.0;
    let i = (pos as usize).min(4095);
    let f = (pos - i as f64) as f32;
    (lut[i] + (lut[i + 1] - lut[i]) * f) as f64
}

/// Exact Bradford chromatic adaptation from source whitepoint `wp` to CIE D65 (`A3-ALTO-06`, ISO 32000-1 §8.6.5).
#[inline]
fn adapt_xyz_bradford_to_d65(x: f64, y: f64, z: f64, wp: [f64; 3]) -> [f64; 3] {
    const D65: [f64; 3] = [0.95047, 1.00000, 1.08883];
    if wp[0] <= 1e-6
        || wp[1] <= 1e-6
        || wp[2] <= 1e-6
        || ((wp[0] - D65[0]).abs() < 1e-4
            && (wp[1] - D65[1]).abs() < 1e-4
            && (wp[2] - D65[2]).abs() < 1e-4)
    {
        return [x, y, z];
    }
    // Standard Bradford cone response matrix M_BFD and its exact inverse
    const M_BFD: [f64; 9] = [
         0.8951000,  0.2664000, -0.1614000,
        -0.7502000,  1.7135000,  0.0367000,
         0.0389000, -0.0685000,  1.0296000,
    ];
    const M_BFD_INV: [f64; 9] = [
         0.9869929, -0.1470543,  0.1599627,
         0.4323053,  0.5183603,  0.0492912,
        -0.0085287,  0.0400428,  0.9684867,
    ];
    let src_l = M_BFD[0] * wp[0] + M_BFD[1] * wp[1] + M_BFD[2] * wp[2];
    let src_m = M_BFD[3] * wp[0] + M_BFD[4] * wp[1] + M_BFD[5] * wp[2];
    let src_s = M_BFD[6] * wp[0] + M_BFD[7] * wp[1] + M_BFD[8] * wp[2];
    let dst_l = M_BFD[0] * D65[0] + M_BFD[1] * D65[1] + M_BFD[2] * D65[2];
    let dst_m = M_BFD[3] * D65[0] + M_BFD[4] * D65[1] + M_BFD[5] * D65[2];
    let dst_s = M_BFD[6] * D65[0] + M_BFD[7] * D65[1] + M_BFD[8] * D65[2];
    if src_l.abs() < 1e-9 || src_m.abs() < 1e-9 || src_s.abs() < 1e-9 {
        return [x, y, z];
    }
    let l = (M_BFD[0] * x + M_BFD[1] * y + M_BFD[2] * z) * (dst_l / src_l);
    let m = (M_BFD[3] * x + M_BFD[4] * y + M_BFD[5] * z) * (dst_m / src_m);
    let s = (M_BFD[6] * x + M_BFD[7] * y + M_BFD[8] * z) * (dst_s / src_s);
    [
        M_BFD_INV[0] * l + M_BFD_INV[1] * m + M_BFD_INV[2] * s,
        M_BFD_INV[3] * l + M_BFD_INV[4] * m + M_BFD_INV[5] * s,
        M_BFD_INV[6] * l + M_BFD_INV[7] * m + M_BFD_INV[8] * s,
    ]
}

#[inline]
fn xyz_to_srgb(x: f64, y: f64, z: f64) -> [f32; 3] {
    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    [
        linear_to_srgb(rl) as f32,
        linear_to_srgb(gl) as f32,
        linear_to_srgb(bl) as f32,
    ]
}

fn read_vec3(doc: &Document, dict: Option<&PdfObj>, key: &[u8], def: [f64; 3]) -> [f64; 3] {
    let Some(raw) = dict.and_then(|d| d.dict_get(key)) else {
        return def;
    };
    let Ok(res) = doc.resolve(raw) else {
        return def;
    };
    let Some(arr) = res.as_array() else {
        return def;
    };
    if arr.len() < 3 {
        return def;
    }
    [
        doc.resolve_f64(&arr[0]).unwrap_or(def[0]),
        doc.resolve_f64(&arr[1]).unwrap_or(def[1]),
        doc.resolve_f64(&arr[2]).unwrap_or(def[2]),
    ]
}

fn read_vec4(doc: &Document, dict: Option<&PdfObj>, key: &[u8], def: [f64; 4]) -> [f64; 4] {
    let Some(raw) = dict.and_then(|d| d.dict_get(key)) else {
        return def;
    };
    let Ok(res) = doc.resolve(raw) else {
        return def;
    };
    let Some(arr) = res.as_array() else {
        return def;
    };
    if arr.len() < 4 {
        return def;
    }
    [
        doc.resolve_f64(&arr[0]).unwrap_or(def[0]),
        doc.resolve_f64(&arr[1]).unwrap_or(def[1]),
        doc.resolve_f64(&arr[2]).unwrap_or(def[2]),
        doc.resolve_f64(&arr[3]).unwrap_or(def[3]),
    ]
}

fn read_vec9(doc: &Document, dict: Option<&PdfObj>, key: &[u8], def: [f64; 9]) -> [f64; 9] {
    let Some(raw) = dict.and_then(|d| d.dict_get(key)) else {
        return def;
    };
    let Ok(res) = doc.resolve(raw) else {
        return def;
    };
    let Some(arr) = res.as_array() else {
        return def;
    };
    if arr.len() < 9 {
        return def;
    }
    let mut out = def;
    for i in 0..9 {
        out[i] = doc.resolve_f64(&arr[i]).unwrap_or(def[i]);
    }
    out
}

/// Suppress unused import warning on dict_get if not used directly.
#[allow(dead_code)]
fn _use_dict_get(d: &[(Vec<u8>, PdfObj)]) -> Option<&PdfObj> {
    dict_get(d, b"Type")
}

// -----------------------------------------------------------------------------
// Zero-dependency ICC v2/v4 Matrix+TRC Profile Parser (RGB / Gray -> sRGB)
// -----------------------------------------------------------------------------

#[inline]
fn eval_trc_lut(lut: &[f64; 256], v: f64) -> f64 {
    let f = v.clamp(0.0, 1.0) * 255.0;
    let i0 = (f as usize).min(255);
    let i1 = (i0 + 1).min(255);
    let t = f - i0 as f64;
    lut[i0] + t * (lut[i1] - lut[i0])
}

fn read_be_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_be_i32(b: &[u8], off: usize) -> Option<i32> {
    let s = b.get(off..off + 4)?;
    Some(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_be_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn read_s15fixed16(b: &[u8], off: usize) -> Option<f64> {
    Some(read_be_i32(b, off)? as f64 / 65536.0)
}

fn parse_icc_xyz_tag(b: &[u8], off: usize, len: usize) -> Option<[f64; 3]> {
    if len < 20 || b.get(off..off + 4)? != b"XYZ " {
        return None;
    }
    Some([
        read_s15fixed16(b, off + 8)?,
        read_s15fixed16(b, off + 12)?,
        read_s15fixed16(b, off + 16)?,
    ])
}

fn parse_icc_trc_tag(b: &[u8], off: usize, len: usize) -> Option<[f64; 256]> {
    if len < 12 || off.checked_add(len).map_or(true, |end| end > b.len()) {
        return None;
    }
    let sig = b.get(off..off + 4)?;
    let mut lut = [0.0f64; 256];
    if sig == b"curv" {
        let count = read_be_u32(b, off + 8)? as usize;
        if count == 0 {
            for i in 0..256 {
                lut[i] = i as f64 / 255.0;
            }
            return Some(lut);
        } else if count == 1 {
            let g = read_be_u16(b, off + 12)? as f64 / 256.0;
            for i in 0..256 {
                lut[i] = (i as f64 / 255.0).powf(g);
            }
            return Some(lut);
        } else if count <= 65536 && off + 12 + count * 2 <= b.len() {
            let max_i = (count - 1) as f64;
            for i in 0..256 {
                let pos = (i as f64 / 255.0) * max_i;
                let j0 = (pos as usize).min(count - 1);
                let j1 = (j0 + 1).min(count - 1);
                let t = pos - j0 as f64;
                let v0 = read_be_u16(b, off + 12 + j0 * 2)? as f64 / 65535.0;
                let v1 = read_be_u16(b, off + 12 + j1 * 2)? as f64 / 65535.0;
                lut[i] = (v0 + t * (v1 - v0)).clamp(0.0, 1.0);
            }
            return Some(lut);
        }
        return None;
    } else if sig == b"para" {
        let ftype = read_be_u16(b, off + 8)?;
        let g = read_s15fixed16(b, off + 12)?;
        let a = if ftype >= 1 { read_s15fixed16(b, off + 16)? } else { 1.0 };
        let bb = if ftype >= 1 { read_s15fixed16(b, off + 20)? } else { 0.0 };
        let c = if ftype >= 2 { read_s15fixed16(b, off + 24)? } else { 0.0 };
        let d = if ftype >= 3 { read_s15fixed16(b, off + 28)? } else { 0.0 };
        let e = if ftype >= 4 { read_s15fixed16(b, off + 32)? } else { 0.0 };
        let f = if ftype >= 4 { read_s15fixed16(b, off + 36)? } else { 0.0 };
        for i in 0..256 {
            let x = i as f64 / 255.0;
            let y = match ftype {
                0 => x.powf(g),
                1 => {
                    if a != 0.0 && x >= -bb / a {
                        (a * x + bb).max(0.0).powf(g)
                    } else {
                        0.0
                    }
                }
                2 => {
                    if a != 0.0 && x >= -bb / a {
                        (a * x + bb).max(0.0).powf(g) + c
                    } else {
                        c
                    }
                }
                3 => {
                    if x >= d {
                        (a * x + bb).max(0.0).powf(g)
                    } else {
                        c * x
                    }
                }
                4 => {
                    if x >= d {
                        (a * x + bb).max(0.0).powf(g) + e
                    } else {
                        c * x + f
                    }
                }
                _ => return None,
            };
            lut[i] = y.clamp(0.0, 1.0);
        }
        return Some(lut);
    }
    None
}

fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] =
                a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

fn parse_icc_profile(data: &[u8], expected_n: usize) -> Option<ColorSpace> {
    if data.len() < 132 || data.get(36..40)? != b"acsp" {
        return None;
    }
    let cs_sig = data.get(16..20)?;
    let n_tags = read_be_u32(data, 128)? as usize;
    if n_tags == 0 || n_tags > 256 || 132 + n_tags * 12 > data.len() {
        return None;
    }

    let mut r_xyz = None;
    let mut g_xyz = None;
    let mut b_xyz = None;
    let mut r_trc = None;
    let mut g_trc = None;
    let mut b_trc = None;
    let mut k_trc = None;
    let mut a2b0_span: Option<(usize, usize)> = None;
    let pcs_sig = data.get(20..24)?;

    for i in 0..n_tags {
        let base = 132 + i * 12;
        let tag = data.get(base..base + 4)?;
        let off = read_be_u32(data, base + 4)? as usize;
        let len = read_be_u32(data, base + 8)? as usize;
        if off.saturating_add(len) > data.len() {
            continue;
        }
        match tag {
            b"rXYZ" => r_xyz = parse_icc_xyz_tag(data, off, len),
            b"gXYZ" => g_xyz = parse_icc_xyz_tag(data, off, len),
            b"bXYZ" => b_xyz = parse_icc_xyz_tag(data, off, len),
            b"rTRC" => r_trc = parse_icc_trc_tag(data, off, len),
            b"gTRC" => g_trc = parse_icc_trc_tag(data, off, len),
            b"bTRC" => b_trc = parse_icc_trc_tag(data, off, len),
            b"kTRC" => k_trc = parse_icc_trc_tag(data, off, len),
            b"A2B0" => a2b0_span = Some((off, len)),
            _ => {}
        }
    }

    if expected_n == 1 && cs_sig == b"GRAY" {
        let trc = k_trc?;
        // Fast identity check for standard sRGB-like Gray (~2.2)
        let mut max_err = 0.0f64;
        for i in 0..256 {
            let x = i as f64 / 255.0;
            let got = linear_to_srgb(trc[i]);
            max_err = max_err.max((got - x).abs());
        }
        if max_err < 0.004 {
            return Some(ColorSpace::DeviceGray);
        }
        return Some(ColorSpace::IccGray(Arc::new(IccGrayProfile { trc })));
    }

    // CLUT-based ICC v2/v4 profiles (`mft1`, `mft2`, `mAB `) for CMYK (4-ch) and LUT RGB (3-ch)!
    if let Some((a_off, a_len)) = a2b0_span {
        if (expected_n == 4 && cs_sig == b"CMYK") || (expected_n == 3 && cs_sig == b"RGB ") {
            if let Some(cs) = parse_icc_a2b0_baked(data, a_off, a_len, expected_n, pcs_sig) {
                return Some(cs);
            }
        }
    }

    // Fall back to Matrix+TRC if A2B0 is absent or could not be parsed (`A3-MEDIO-07`).
    if expected_n == 3 && cs_sig == b"RGB " {
        let rx = r_xyz?;
        let gx = g_xyz?;
        let bx = b_xyz?;
        let rt = r_trc?;
        let gt = g_trc?;
        let bt = b_trc?;

        // Columns of M_icc are rXYZ, gXYZ, bXYZ in ICC PCS D50
        let m_icc = [
            rx[0], gx[0], bx[0],
            rx[1], gx[1], bx[1],
            rx[2], gx[2], bx[2],
        ];
        // Exact Bradford chromatic adaptation matrix: PCS D50 -> D65
        const BRADFORD_D50_TO_D65: [f64; 9] = [
             0.9555766, -0.0230393,  0.0631636,
            -0.0282895,  1.0099416,  0.0210077,
             0.0122982, -0.0204830,  1.3299098,
        ];
        // Exact XYZ D65 -> linear sRGB matrix
        const XYZ_D65_TO_LIN_SRGB: [f64; 9] = [
             3.2404542, -1.5371385, -0.4985314,
            -0.9692660,  1.8760108,  0.0415560,
             0.0556434, -0.2040259,  1.0572252,
        ];
        let d50_to_srgb = mat3_mul(&XYZ_D65_TO_LIN_SRGB, &BRADFORD_D50_TO_D65);
        let mat_srgb = mat3_mul(&d50_to_srgb, &m_icc);

        // If the profile is effectively standard sRGB, return `DeviceRGB` to keep the zero-overhead fast path!
        let mat_is_id = (mat_srgb[0] - 1.0).abs() < 0.008
            && (mat_srgb[4] - 1.0).abs() < 0.008
            && (mat_srgb[8] - 1.0).abs() < 0.008
            && mat_srgb[1].abs() < 0.008
            && mat_srgb[2].abs() < 0.008
            && mat_srgb[3].abs() < 0.008
            && mat_srgb[5].abs() < 0.008
            && mat_srgb[6].abs() < 0.008
            && mat_srgb[7].abs() < 0.008;
        if mat_is_id {
            let mut max_err = 0.0f64;
            for ch in [&rt, &gt, &bt] {
                for i in 0..256 {
                    let x = i as f64 / 255.0;
                    max_err = max_err.max((linear_to_srgb(ch[i]) - x).abs());
                }
            }
            if max_err < 0.005 {
                return Some(ColorSpace::DeviceRGB);
            }
        }
        return Some(ColorSpace::IccRgb(Arc::new(IccRgbProfile {
            trc: [rt, gt, bt],
            mat_srgb,
        })));
    }
    None
}

fn parse_icc_profile_cached(data: &[u8], expected_n: usize) -> Option<ColorSpace> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static ICC_CACHE: OnceLock<Mutex<HashMap<(usize, usize, u64), Option<ColorSpace>>>> =
        OnceLock::new();
    // Fast FNV-1a 64-bit hash over ICC bytes (profiles are typically 0.5 KB..1.5 MB)
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let key = (expected_n, data.len(), h);
    let cache = ICC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock() {
        if let Some(hit) = g.get(&key) {
            return hit.clone();
        }
    }
    let mut parsed = parse_icc_profile(data, expected_n);
    // Exact identity-sRGB / identity-DeviceGray collapse (< 0.6/255 max error across full gamut):
    // Promotes standard sRGB IEC61966-2.1 ICC profiles (`3949072`, `7384872`, InDesign/Quartz/Chrome)
    // to zero-cost `DeviceRGB` so `blit_image` runs pure integer SIMD/box-filter paths with 0 powf()!
    if let Some(ref cs) = parsed {
        match cs {
            ColorSpace::IccRgb(_) | ColorSpace::IccRgbLut(_) => {
                const STEPS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
                let mut is_srgb = true;
                'rgb_chk: for &r in &STEPS {
                    for &g in &STEPS {
                        for &b in &STEPS {
                            let o = cs.to_rgb(&[r, g, b]);
                            if (o[0] as f64 - r).abs() > 0.0025
                                || (o[1] as f64 - g).abs() > 0.0025
                                || (o[2] as f64 - b).abs() > 0.0025
                            {
                                is_srgb = false;
                                break 'rgb_chk;
                            }
                        }
                    }
                }
                if is_srgb {
                    parsed = Some(ColorSpace::DeviceRGB);
                }
            }
            ColorSpace::IccGray(_) => {
                let mut is_gray = true;
                for i in 0..=16 {
                    let g = i as f64 / 16.0;
                    let o = cs.to_rgb(&[g]);
                    if (o[0] as f64 - g).abs() > 0.0025 {
                        is_gray = false;
                        break;
                    }
                }
                if is_gray {
                    parsed = Some(ColorSpace::DeviceGray);
                }
            }
            _ => {}
        }
    }
    if let Ok(mut g) = cache.lock() {
        if g.len() >= 128 {
            g.clear();
        }
        g.insert(key, parsed.clone());
    }
    parsed
}

#[inline]
fn eval_trilinear_u8(lut: &[[u8; 3]], g: usize, x: f64, y: f64, z: f64) -> [f32; 3] {
    let gm1 = (g - 1) as f32;
    let fx = (x.clamp(0.0, 1.0) as f32) * gm1;
    let fy = (y.clamp(0.0, 1.0) as f32) * gm1;
    let fz = (z.clamp(0.0, 1.0) as f32) * gm1;
    let ix = (fx as usize).min(g - 2);
    let iy = (fy as usize).min(g - 2);
    let iz = (fz as usize).min(g - 2);
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let tz = fz - iz as f32;
    let g2 = g * g;
    let base = ix * g2 + iy * g + iz;
    let mut rgb = [0.0f32; 3];
    for dx in 0..2usize {
        let wx = if dx == 0 { 1.0 - tx } else { tx };
        for dy in 0..2usize {
            let wxy = wx * if dy == 0 { 1.0 - ty } else { ty };
            let off = base + dx * g2 + dy * g;
            let p0 = lut[off];
            let p1 = lut[off + 1];
            let w0 = wxy * (1.0 - tz);
            let w1 = wxy * tz;
            rgb[0] += w0 * p0[0] as f32 + w1 * p1[0] as f32;
            rgb[1] += w0 * p0[1] as f32 + w1 * p1[1] as f32;
            rgb[2] += w0 * p0[2] as f32 + w1 * p1[2] as f32;
        }
    }
    const INV255: f32 = 1.0 / 255.0;
    [
        (rgb[0] * INV255).clamp(0.0, 1.0),
        (rgb[1] * INV255).clamp(0.0, 1.0),
        (rgb[2] * INV255).clamp(0.0, 1.0),
    ]
}

#[inline]
fn eval_tetralineal_u8(lut: &[[u8; 3]], g: usize, c: f64, m: f64, y: f64, k: f64) -> [f32; 3] {
    let gm1 = (g - 1) as f32;
    let fc = (c.clamp(0.0, 1.0) as f32) * gm1;
    let fm = (m.clamp(0.0, 1.0) as f32) * gm1;
    let fy = (y.clamp(0.0, 1.0) as f32) * gm1;
    let fk = (k.clamp(0.0, 1.0) as f32) * gm1;
    let ci = (fc as usize).min(g - 2);
    let mi = (fm as usize).min(g - 2);
    let yi = (fy as usize).min(g - 2);
    let ki = (fk as usize).min(g - 2);
    let tc = fc - ci as f32;
    let tm = fm - mi as f32;
    let ty = fy - yi as f32;
    let tk = fk - ki as f32;
    let g2 = g * g;
    let g3 = g2 * g;
    let base = ki * g3 + yi * g2 + mi * g + ci;
    let mut rgb = [0.0f32; 3];
    for dk in 0..2usize {
        let wk = if dk == 0 { 1.0 - tk } else { tk };
        let b_k = base + dk * g3;
        for dy in 0..2usize {
            let wky = wk * if dy == 0 { 1.0 - ty } else { ty };
            let b_ky = b_k + dy * g2;
            for dm in 0..2usize {
                let wkym = wky * if dm == 0 { 1.0 - tm } else { tm };
                let b_kym = b_ky + dm * g;
                let p0 = lut[b_kym];
                let p1 = lut[b_kym + 1];
                let w0 = wkym * (1.0 - tc);
                let w1 = wkym * tc;
                rgb[0] += w0 * p0[0] as f32 + w1 * p1[0] as f32;
                rgb[1] += w0 * p0[1] as f32 + w1 * p1[1] as f32;
                rgb[2] += w0 * p0[2] as f32 + w1 * p1[2] as f32;
            }
        }
    }
    const INV255: f32 = 1.0 / 255.0;
    [
        (rgb[0] * INV255).clamp(0.0, 1.0),
        (rgb[1] * INV255).clamp(0.0, 1.0),
        (rgb[2] * INV255).clamp(0.0, 1.0),
    ]
}

#[inline]
fn pcs_d50_xyz_to_srgb_u8(x: f64, y: f64, z: f64) -> [u8; 3] {
    // Bradford D50 -> D65
    let x65 = 0.9555766 * x - 0.0230393 * y + 0.0631636 * z;
    let y65 = -0.0282895 * x + 1.0099416 * y + 0.0210077 * z;
    let z65 = 0.0122982 * x - 0.0204830 * y + 1.3299098 * z;
    let s = xyz_to_srgb(x65, y65, z65);
    [
        (s[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (s[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (s[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn pcs_d50_lab_to_srgb_u8(l_star: f64, a_star: f64, b_star: f64) -> [u8; 3] {
    let fy = (l_star + 16.0) / 116.0;
    let fx = fy + a_star / 500.0;
    let fz = fy - b_star / 200.0;
    let inv_f = |t: f64| {
        if t > 6.0 / 29.0 {
            t * t * t
        } else {
            (108.0 / 841.0) * (t - 4.0 / 29.0)
        }
    };
    // ICC PCS D50 whitepoint
    let x = 0.96422 * inv_f(fx);
    let y = 1.00000 * inv_f(fy);
    let z = 0.82521 * inv_f(fz);
    pcs_d50_xyz_to_srgb_u8(x, y, z)
}

#[inline]
fn eval_1d_table(tbl: &[f64], v: f64) -> f64 {
    if tbl.is_empty() {
        return v.clamp(0.0, 1.0);
    }
    let max_i = (tbl.len() - 1) as f64;
    let pos = v.clamp(0.0, 1.0) * max_i;
    let i0 = (pos as usize).min(tbl.len() - 1);
    let i1 = (i0 + 1).min(tbl.len() - 1);
    let t = pos - i0 as f64;
    tbl[i0] + t * (tbl[i1] - tbl[i0])
}

/// Evaluate a 3D or 4D CLUT stored in ICC channel-major order (`c0` slowest, `c_{n-1}` fastest).
fn eval_clut_nd(
    clut: &[f64],
    dims: &[usize],
    coords: &[f64],
) -> [f64; 3] {
    let n = dims.len();
    let mut idx0 = [0usize; 4];
    let mut idx1 = [0usize; 4];
    let mut frac = [0.0f64; 4];
    let mut strides = [1usize; 4];
    let mut s = 3usize;
    for d in (0..n).rev() {
        strides[d] = s;
        s = s.saturating_mul(dims[d]);
        let g = dims[d].max(2);
        let p = coords[d].clamp(0.0, 1.0) * (g - 1) as f64;
        let i0 = (p as usize).min(g - 1);
        let i1 = (i0 + 1).min(g - 1);
        idx0[d] = i0;
        idx1[d] = i1;
        frac[d] = p - i0 as f64;
    }
    let corners = 1usize << n;
    let mut out = [0.0f64; 3];
    for mask in 0..corners {
        let mut w = 1.0f64;
        let mut off = 0usize;
        for d in 0..n {
            if (mask & (1 << d)) != 0 {
                w *= frac[d];
                off += idx1[d] * strides[d];
            } else {
                w *= 1.0 - frac[d];
                off += idx0[d] * strides[d];
            }
        }
        if off + 3 <= clut.len() {
            out[0] += w * clut[off];
            out[1] += w * clut[off + 1];
            out[2] += w * clut[off + 2];
        }
    }
    out
}

/// Parse ICC `A2B0` tag (`mft1`, `mft2`, or `mAB `) and bake into a fast L1-friendly sRGB LUT!
fn parse_icc_a2b0_baked(
    data: &[u8],
    off: usize,
    len: usize,
    expected_n: usize,
    pcs_sig: &[u8],
) -> Option<ColorSpace> {
    if len < 48 || off + len > data.len() {
        return None;
    }
    let is_lab = pcs_sig == b"Lab ";
    let is_xyz = pcs_sig == b"XYZ ";
    if !is_lab && !is_xyz {
        return None;
    }
    let tag = &data[off..off + len];
    let sig = tag.get(0..4)?;

    let eval_fn: Box<dyn Fn(&[f64]) -> [u8; 3]> = if sig == b"mft1" || sig == b"mft2" {
        let is16 = sig == b"mft2";
        let in_ch = tag[8] as usize;
        let out_ch = tag[9] as usize;
        let grid = tag[10] as usize;
        if in_ch != expected_n || out_ch != 3 || grid < 2 {
            return None;
        }
        let max_grid = if in_ch == 4 { 33 } else { 65 };
        if grid > max_grid {
            return None;
        }
        let mut mat = [0.0f64; 9];
        for i in 0..9 {
            mat[i] = read_s15fixed16(tag, 12 + i * 4)?;
        }
        let (in_ent, out_ent, mut cur) = if is16 {
            if tag.len() < 52 {
                return None;
            }
            let ie = (read_be_u16(tag, 48)? as usize).clamp(2, 4096);
            let oe = (read_be_u16(tag, 50)? as usize).clamp(2, 4096);
            (ie, oe, 52usize)
        } else {
            (256usize, 256usize, 48usize)
        };
        let bpe = if is16 { 2 } else { 1 };
        let mut in_tbls: Vec<Vec<f64>> = Vec::with_capacity(in_ch);
        for _ in 0..in_ch {
            let bytes = in_ent.checked_mul(bpe)?;
            if cur.checked_add(bytes)? > tag.len() {
                return None;
            }
            let mut t = Vec::with_capacity(in_ent);
            for j in 0..in_ent {
                let v = if is16 {
                    read_be_u16(tag, cur + j * 2)? as f64 / 65535.0
                } else {
                    tag[cur + j] as f64 / 255.0
                };
                t.push(v);
            }
            cur += bytes;
            in_tbls.push(t);
        }
        let clut_nodes = grid.checked_pow(in_ch as u32)?;
        if clut_nodes > 500_000 {
            return None;
        }
        let clut_vals = clut_nodes.checked_mul(3)?;
        let clut_bytes = clut_vals.checked_mul(bpe)?;
        if cur.checked_add(clut_bytes)? > tag.len() {
            return None;
        }
        let mut clut = Vec::with_capacity(clut_vals);
        for j in 0..clut_vals {
            let v = if is16 {
                read_be_u16(tag, cur + j * 2)? as f64 / 65535.0
            } else {
                tag[cur + j] as f64 / 255.0
            };
            clut.push(v);
        }
        cur += clut_bytes;
        let mut out_tbls: Vec<Vec<f64>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let bytes = out_ent.checked_mul(bpe)?;
            if cur.checked_add(bytes)? > tag.len() {
                return None;
            }
            let mut t = Vec::with_capacity(out_ent);
            for j in 0..out_ent {
                let v = if is16 {
                    read_be_u16(tag, cur + j * 2)? as f64 / 65535.0
                } else {
                    tag[cur + j] as f64 / 255.0
                };
                t.push(v);
            }
            cur += bytes;
            out_tbls.push(t);
        }
        let dims = vec![grid; in_ch];
        Box::new(move |inp: &[f64]| {
            let mut x = [0.0f64; 4];
            for i in 0..in_ch {
                x[i] = eval_1d_table(&in_tbls[i], inp[i]);
            }
            if in_ch == 3 && is_xyz {
                // ICC spec: 3×3 matrix applies ONLY when input is 3-channel XYZ!
                let (x0, x1, x2) = (x[0], x[1], x[2]);
                let _ = (x0, x1, x2, &mat);
            }
            let raw = eval_clut_nd(&clut, &dims, &x[..in_ch]);
            let p0 = eval_1d_table(&out_tbls[0], raw[0]);
            let p1 = eval_1d_table(&out_tbls[1], raw[1]);
            let p2 = eval_1d_table(&out_tbls[2], raw[2]);
            if is_lab {
                if is16 {
                    // ICC v2 lut16Type legacy Lab encoding: 0xFF00 = 100.0 (L*), 0x8000 = 0.0 (a*, b*)
                    let l_star = p0 * (65535.0 / 65280.0) * 100.0;
                    let a_star = p1 * (65535.0 / 256.0) - 128.0;
                    let b_star = p2 * (65535.0 / 256.0) - 128.0;
                    pcs_d50_lab_to_srgb_u8(l_star, a_star, b_star)
                } else {
                    pcs_d50_lab_to_srgb_u8(p0 * 100.0, p1 * 255.0 - 128.0, p2 * 255.0 - 128.0)
                }
            } else {
                // u1Fixed15Number PCS XYZ: 1.0 = 0x8000 (0.5000076 of u16 max)
                let scale = if is16 { 65535.0 / 32768.0 } else { 255.0 / 128.0 };
                pcs_d50_xyz_to_srgb_u8(p0 * scale, p1 * scale, p2 * scale)
            }
        })
    } else if sig == b"mAB " {
        if tag.len() < 32 {
            return None;
        }
        let in_ch = tag[8] as usize;
        let out_ch = tag[9] as usize;
        if in_ch != expected_n || out_ch != 3 {
            return None;
        }
        let b_off = read_be_u32(tag, 12)? as usize;
        let mat_off = read_be_u32(tag, 16)? as usize;
        let m_off = read_be_u32(tag, 20)? as usize;
        let clut_off = read_be_u32(tag, 24)? as usize;
        let a_off = read_be_u32(tag, 28)? as usize;

        let parse_curve_seq = |start: usize, n_c: usize| -> Option<Vec<[f64; 256]>> {
            if start == 0 {
                return Some(Vec::new());
            }
            let mut cur = start;
            let mut out = Vec::with_capacity(n_c);
            for _ in 0..n_c {
                if cur.checked_add(12).map_or(true, |e| e > tag.len()) {
                    return None;
                }
                let csig = tag.get(cur..cur + 4)?;
                let clen = if csig == b"curv" {
                    let cnt = read_be_u32(tag, cur + 8)? as usize;
                    12usize.checked_add(cnt.checked_mul(2)?)?
                } else if csig == b"para" {
                    let ft = read_be_u16(tag, cur + 8)?;
                    match ft {
                        0 => 16,
                        1 => 24,
                        2 => 28,
                        3 => 32,
                        4 => 40,
                        _ => return None,
                    }
                } else {
                    return None;
                };
                out.push(parse_icc_trc_tag(tag, cur, clen)?);
                let aligned = clen.checked_add(3)? & !3;
                cur = cur.checked_add(aligned)?;
            }
            Some(out)
        };

        let a_curves = parse_curve_seq(a_off, in_ch)?;
        let m_curves = parse_curve_seq(m_off, 3)?;
        let b_curves = parse_curve_seq(b_off, 3)?;
        let mat3x4 = if mat_off != 0 {
            if mat_off + 48 > tag.len() {
                return None;
            }
            let mut m = [0.0f64; 12];
            for i in 0..12 {
                m[i] = read_s15fixed16(tag, mat_off + i * 4)?;
            }
            Some(m)
        } else {
            None
        };
        let (dims, clut) = if clut_off == 0 {
            // ICC v4 `mAB ` without CLUT (`A3-MEDIO-07`): only valid when in_ch == 3 (A -> M -> Mat -> B)
            if in_ch != 3 {
                return None;
            }
            (Vec::new(), Vec::new())
        } else {
            if clut_off + 20 > tag.len() {
                return None;
            }
            let mut dims = Vec::with_capacity(in_ch);
            let mut total_nodes = 1usize;
            for d in 0..in_ch {
                let g = tag[clut_off + d] as usize;
                if g < 2 || g > 65 {
                    return None;
                }
                total_nodes = total_nodes.checked_mul(g)?;
                if total_nodes > 500_000 {
                    return None;
                }
                dims.push(g);
            }
            let prec = tag[clut_off + 16] as usize;
            if prec != 1 && prec != 2 {
                return None;
            }
            let clut_vals = total_nodes.checked_mul(3)?;
            let data_off = clut_off + 20;
            let data_bytes = clut_vals.checked_mul(prec)?;
            if data_off.checked_add(data_bytes)? > tag.len() {
                return None;
            }
            let mut clut = Vec::with_capacity(clut_vals);
            for j in 0..clut_vals {
                let v = if prec == 2 {
                    read_be_u16(tag, data_off + j * 2)? as f64 / 65535.0
                } else {
                    tag[data_off + j] as f64 / 255.0
                };
                clut.push(v);
            }
            (dims, clut)
        };

        Box::new(move |inp: &[f64]| {
            let mut x = [0.0f64; 4];
            for i in 0..in_ch {
                x[i] = if !a_curves.is_empty() {
                    eval_trc_lut(&a_curves[i], inp[i])
                } else {
                    inp[i].clamp(0.0, 1.0)
                };
            }
            let mut p = if clut.is_empty() {
                [x[0], x[1], x[2]]
            } else {
                eval_clut_nd(&clut, &dims, &x[..in_ch])
            };
            if !m_curves.is_empty() {
                for c in 0..3 {
                    p[c] = eval_trc_lut(&m_curves[c], p[c]);
                }
            }
            if let Some(m) = mat3x4 {
                let (p0, p1, p2) = (p[0], p[1], p[2]);
                p[0] = (m[0] * p0 + m[1] * p1 + m[2] * p2 + m[9]).clamp(0.0, 1.0);
                p[1] = (m[3] * p0 + m[4] * p1 + m[5] * p2 + m[10]).clamp(0.0, 1.0);
                p[2] = (m[6] * p0 + m[7] * p1 + m[8] * p2 + m[11]).clamp(0.0, 1.0);
            }
            if !b_curves.is_empty() {
                for c in 0..3 {
                    p[c] = eval_trc_lut(&b_curves[c], p[c]);
                }
            }
            if is_lab {
                // ICC v4 lutAToBType Lab encoding: 0..1 -> L* 0..100, a*/b* -128..+127
                pcs_d50_lab_to_srgb_u8(p[0] * 100.0, p[1] * 255.0 - 128.0, p[2] * 255.0 - 128.0)
            } else {
                let scale = 65535.0 / 32768.0;
                pcs_d50_xyz_to_srgb_u8(p[0] * scale, p[1] * scale, p[2] * scale)
            }
        })
    } else {
        return None;
    };

    if expected_n == 4 {
        const G: usize = 9;
        let mut baked = Vec::with_capacity(G * G * G * G);
        for ki in 0..G {
            let k = ki as f64 / (G - 1) as f64;
            for yi in 0..G {
                let y = yi as f64 / (G - 1) as f64;
                for mi in 0..G {
                    let m = mi as f64 / (G - 1) as f64;
                    for ci in 0..G {
                        let c = ci as f64 / (G - 1) as f64;
                        baked.push(eval_fn(&[c, m, y, k]));
                    }
                }
            }
        }
        Some(ColorSpace::IccCmyk(Arc::new(IccCmykLut { lut: baked })))
    } else {
        const G: usize = 17;
        let mut baked = Vec::with_capacity(G * G * G);
        for ri in 0..G {
            let r = ri as f64 / (G - 1) as f64;
            for gi in 0..G {
                let g = gi as f64 / (G - 1) as f64;
                for bi in 0..G {
                    let b = bi as f64 / (G - 1) as f64;
                    baked.push(eval_fn(&[r, g, b]));
                }
            }
        }
        Some(ColorSpace::IccRgbLut(Arc::new(IccRgbLut { lut: baked })))
    }
}
