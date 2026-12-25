// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{PdfError, Result};
use crate::pdf::doc::Document;
use crate::pdf::object::{dict_get, PdfObj};
use crate::function::PdfFunction;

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
    Lab {
        wp: [f64; 3],
        range: [f64; 4],
    },
    Indexed {
        base: Box<ColorSpace>,
        hival: usize,
        lookup: Vec<u8>,
    },
    Separation {
        alternate: Box<ColorSpace>,
        tint: PdfFunction,
    },
    DeviceN {
        n: usize,
        alternate: Box<ColorSpace>,
        tint: PdfFunction,
    },
    Pattern(Option<Box<ColorSpace>>),
}

impl ColorSpace {
    pub fn num_components(&self) -> usize {
        match self {
            ColorSpace::DeviceGray | ColorSpace::CalGray { .. } | ColorSpace::Indexed { .. } | ColorSpace::Separation { .. } => 1,
            ColorSpace::DeviceRGB | ColorSpace::CalRGB { .. } | ColorSpace::Lab { .. } => 3,
            ColorSpace::DeviceCMYK => 4,
            ColorSpace::DeviceN { n, .. } => *n,
            ColorSpace::Pattern(Some(base)) => base.num_components(),
            ColorSpace::Pattern(None) => 0,
        }
    }

    /// ISO 32000-1 §8.6.3 Table 74: initial color value set when `cs`/`CS` selects this color space.
    pub fn initial_color(&self) -> Vec<f64> {
        match self {
            ColorSpace::DeviceGray | ColorSpace::CalGray { .. } | ColorSpace::Indexed { .. } => {
                vec![0.0]
            }
            ColorSpace::DeviceRGB | ColorSpace::CalRGB { .. } => vec![0.0, 0.0, 0.0],
            ColorSpace::Lab { range, .. } => vec![
                0.0,
                0.0f64.clamp(range[0], range[1]),
                0.0f64.clamp(range[2], range[3]),
            ],
            ColorSpace::DeviceCMYK => vec![0.0, 0.0, 0.0, 1.0],
            ColorSpace::Separation { .. } => vec![1.0],
            ColorSpace::DeviceN { n, .. } => vec![1.0; *n],
            ColorSpace::Pattern(Some(base)) => base.initial_color(),
            ColorSpace::Pattern(None) => Vec::new(),
        }
    }

    pub fn from_obj(doc: &Document, obj: &PdfObj, resources: Option<&PdfObj>) -> Result<Self> {
        let mut visiting = Vec::new();
        Self::from_obj_depth(doc, obj, resources, 0, &mut visiting)
    }

    fn from_obj_depth(
        doc: &Document,
        obj: &PdfObj,
        resources: Option<&PdfObj>,
        depth: usize,
        visiting: &mut Vec<u32>,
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
        let res = Self::from_obj_inner(doc, obj, resources, depth, visiting);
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
    ) -> Result<Self> {
        let resolved = doc.resolve(obj)?;
        match &resolved {
            PdfObj::Name(name) => match name.as_slice() {
                b"DeviceGray" | b"G" => Ok(ColorSpace::DeviceGray),
                b"DeviceRGB" | b"RGB" => Ok(ColorSpace::DeviceRGB),
                b"DeviceCMYK" | b"CMYK" => Ok(ColorSpace::DeviceCMYK),
                b"Pattern" => Ok(ColorSpace::Pattern(None)),
                other => {
                    // Look up in page/form /Resources /ColorSpace
                    if let Some(res) = resources {
                        if let Some(cs_dict_raw) = res.dict_get(b"ColorSpace") {
                            if let Ok(cs_dict) = doc.resolve(cs_dict_raw) {
                                if let Some(entry) = cs_dict.dict_get(other) {
                                    return Self::from_obj_depth(doc, entry, resources, depth + 1, visiting);
                                }
                            }
                        }
                    }
                    Ok(ColorSpace::DeviceRGB)
                }
            },
            PdfObj::Array(arr) if !arr.is_empty() => {
                let first = doc.resolve(&arr[0])?;
                let cs_name = first.as_name().unwrap_or(b"DeviceRGB");
                match cs_name {
                    b"DeviceGray" | b"G" => Ok(ColorSpace::DeviceGray),
                    b"DeviceRGB" | b"RGB" => Ok(ColorSpace::DeviceRGB),
                    b"DeviceCMYK" | b"CMYK" => Ok(ColorSpace::DeviceCMYK),
                    b"Pattern" => {
                        let base = if arr.len() >= 2 {
                            Some(Box::new(Self::from_obj_depth(
                                doc,
                                &arr[1],
                                resources,
                                depth + 1,
                                visiting,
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
                        let wp = read_vec3(d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let gamma = d
                            .as_ref()
                            .and_then(|o| o.dict_get(b"Gamma"))
                            .and_then(|o| o.as_f64())
                            .unwrap_or(1.0);
                        Ok(ColorSpace::CalGray { wp, gamma })
                    }
                    b"CalRGB" => {
                        let d = if arr.len() >= 2 {
                            doc.resolve(&arr[1]).ok()
                        } else {
                            None
                        };
                        let wp = read_vec3(d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let gamma = read_vec3(d.as_ref(), b"Gamma", [1.0, 1.0, 1.0]);
                        let matrix = read_vec9(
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
                        let wp = read_vec3(d.as_ref(), b"WhitePoint", [0.9505, 1.0, 1.0890]);
                        let range = read_vec4(d.as_ref(), b"Range", [-100.0, 100.0, -100.0, 100.0]);
                        Ok(ColorSpace::Lab { wp, range })
                    }
                    b"ICCBased" => {
                        if arr.len() >= 2 {
                            if let Ok(st_obj) = doc.resolve(&arr[1]) {
                                if let Some(alt) = st_obj.dict_get(b"Alternate") {
                                    if let Ok(cs) = Self::from_obj_depth(doc, alt, resources, depth + 1, visiting) {
                                        return Ok(cs);
                                    }
                                }
                                let n = st_obj
                                    .dict_get(b"N")
                                    .and_then(|o| o.as_i64())
                                    .unwrap_or(3);
                                return Ok(match n {
                                    1 => ColorSpace::DeviceGray,
                                    4 => ColorSpace::DeviceCMYK,
                                    _ => ColorSpace::DeviceRGB,
                                });
                            }
                        }
                        Ok(ColorSpace::DeviceRGB)
                    }
                    b"Indexed" | b"I" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("Indexed CS needs 4 elements".into()));
                        }
                        let base = Self::from_obj_depth(doc, &arr[1], resources, depth + 1, visiting)?;
                        let hival = doc
                            .resolve(&arr[2])?
                            .as_i64()
                            .unwrap_or(0)
                            .clamp(0, 255) as usize;
                        let lookup_obj = doc.resolve(&arr[3])?;
                        let lookup = match lookup_obj {
                            PdfObj::Str(s) => s,
                            PdfObj::Stream(st) => doc.decode_stream(&st, 256 * 16)?,
                            _ => Vec::new(),
                        };
                        Ok(ColorSpace::Indexed {
                            base: Box::new(base),
                            hival,
                            lookup,
                        })
                    }
                    b"Separation" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("Separation CS needs 4 elements".into()));
                        }
                        let alternate = Self::from_obj_depth(doc, &arr[2], resources, depth + 1, visiting)?;
                        let tint = PdfFunction::from_obj(doc, &arr[3])?;
                        Ok(ColorSpace::Separation {
                            alternate: Box::new(alternate),
                            tint,
                        })
                    }
                    b"DeviceN" => {
                        if arr.len() < 4 {
                            return Err(PdfError::Syntax("DeviceN CS needs 4 elements".into()));
                        }
                        let names = doc.resolve(&arr[1])?;
                        let n = names.as_array().map(|a| a.len()).unwrap_or(1).max(1);
                        let alternate = Self::from_obj_depth(doc, &arr[2], resources, depth + 1, visiting)?;
                        let tint = PdfFunction::from_obj(doc, &arr[3])?;
                        Ok(ColorSpace::DeviceN {
                            n,
                            alternate: Box::new(alternate),
                            tint,
                        })
                    }
                    _ => Ok(ColorSpace::DeviceRGB),
                }
            }
            _ => Ok(ColorSpace::DeviceRGB),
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
            ColorSpace::CalRGB { gamma, matrix, .. } => {
                let a = c.first().copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[0]);
                let b = c.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[1]);
                let cc = c.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0).powf(gamma[2]);
                let x = matrix[0] * a + matrix[3] * b + matrix[6] * cc;
                let y = matrix[1] * a + matrix[4] * b + matrix[7] * cc;
                let z = matrix[2] * a + matrix[5] * b + matrix[8] * cc;
                xyz_to_srgb(x, y, z)
            }
            ColorSpace::Lab { wp, range } => {
                let l_star = c.first().copied().unwrap_or(0.0).clamp(0.0, 100.0);
                let a_star = c.get(1).copied().unwrap_or(0.0).clamp(range[0], range[1]);
                let b_star = c.get(2).copied().unwrap_or(0.0).clamp(range[2], range[3]);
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
                // Normalize relative to D65 whitepoint so neutral a*=b*=0 stays exact neutral gray
                let x = wp[0] * g(l);
                let y = wp[1] * g(m);
                let z = wp[2] * g(n);
                // Simple Bradford/von Kries whitepoint scaling to D65 (0.95047, 1.0, 1.08883)
                let x65 = if wp[0] > 0.0 { x * (0.95047 / wp[0]) } else { x };
                let y65 = if wp[1] > 0.0 { y * (1.00000 / wp[1]) } else { y };
                let z65 = if wp[2] > 0.0 { z * (1.08883 / wp[2]) } else { z };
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
                let mut tmp = [0.0f64; 8];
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
                        for i in 0..nc.min(8) {
                            tmp[i] = lookup.get(off + i).copied().unwrap_or(0) as f64 / 255.0;
                        }
                    }
                }
                base.to_rgb(&tmp[..nc.min(8)])
            }
            ColorSpace::Separation { alternate, tint } => {
                let x = c.first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
                let mut out = [0.0f64; 32];
                let n = tint.eval(&[x], &mut out);
                alternate.to_rgb(&out[..n])
            }
            ColorSpace::DeviceN { n, alternate, tint } => {
                let mut inp = [0.0f64; 32];
                let cnt = (*n).min(32);
                for i in 0..cnt {
                    inp[i] = c.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                }
                let mut out = [0.0f64; 32];
                let m = tint.eval(&inp[..cnt], &mut out);
                alternate.to_rgb(&out[..m])
            }
            ColorSpace::Pattern(Some(base)) => base.to_rgb(c),
            ColorSpace::Pattern(None) => [0.0, 0.0, 0.0],
        }
    }

    pub fn default_decode(&self) -> Vec<(f64, f64)> {
        match self {
            ColorSpace::DeviceGray | ColorSpace::CalGray { .. } | ColorSpace::Separation { .. } => {
                vec![(0.0, 1.0)]
            }
            ColorSpace::DeviceRGB | ColorSpace::CalRGB { .. } => {
                vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
            }
            ColorSpace::DeviceCMYK => vec![(0.0, 1.0); 4],
            ColorSpace::Lab { range, .. } => {
                vec![(0.0, 100.0), (range[0], range[1]), (range[2], range[3])]
            }
            ColorSpace::Indexed { hival, .. } => vec![(0.0, *hival as f64)],
            ColorSpace::DeviceN { n, .. } => vec![(0.0, 1.0); *n],
            ColorSpace::Pattern(_) => vec![(0.0, 1.0)],
        }
    }
}

/// Standard US Web Coated (SWOP) v2 CMYK -> sRGB 16-corner quadrilinear interpolation.
/// Matches MuPDF, Poppler, PDFium, and PDFKit ICC-managed DeviceCMYK without an external ICC engine.
#[inline]
pub fn cmyk_swop_to_srgb(c: f64, m: f64, y: f64, k: f64) -> [f32; 3] {
    // 16 vertices indexed by (k<<3)|(y<<2)|(m<<1)|c, normalized to [0.0, 1.0].
    const LUT: [[f64; 3]; 16] = [
        [255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0], // 0000 White
        [0.0 / 255.0, 173.0 / 255.0, 239.0 / 255.0],   // 0001 C
        [236.0 / 255.0, 0.0 / 255.0, 140.0 / 255.0],   // 0010 M
        [46.0 / 255.0, 49.0 / 255.0, 146.0 / 255.0],   // 0011 CM
        [255.0 / 255.0, 242.0 / 255.0, 0.0 / 255.0],   // 0100 Y
        [0.0 / 255.0, 166.0 / 255.0, 80.0 / 255.0],    // 0101 CY
        [237.0 / 255.0, 28.0 / 255.0, 36.0 / 255.0],   // 0110 MY
        [54.0 / 255.0, 54.0 / 255.0, 57.0 / 255.0],    // 0111 CMY
        [35.0 / 255.0, 31.0 / 255.0, 32.0 / 255.0],    // 1000 K
        [0.0 / 255.0, 15.0 / 255.0, 36.0 / 255.0],     // 1001 CK
        [36.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],      // 1010 MK
        [0.0 / 255.0, 0.0 / 255.0, 2.0 / 255.0],       // 1011 CMK
        [28.0 / 255.0, 26.0 / 255.0, 0.0 / 255.0],     // 1100 YK
        [0.0 / 255.0, 19.0 / 255.0, 0.0 / 255.0],      // 1101 CYK
        [34.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],      // 1110 MYK
        [0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0],       // 1111 CMYK
    ];
    let c0 = 1.0 - c;
    let m0 = 1.0 - m;
    let y0 = 1.0 - y;
    let k0 = 1.0 - k;

    let mut rgb = [0.0f64; 3];
    for idx in 0..16 {
        let wc = if (idx & 1) != 0 { c } else { c0 };
        let wm = if (idx & 2) != 0 { m } else { m0 };
        let wy = if (idx & 4) != 0 { y } else { y0 };
        let wk = if (idx & 8) != 0 { k } else { k0 };
        let w = wc * wm * wy * wk;
        rgb[0] += w * LUT[idx][0];
        rgb[1] += w * LUT[idx][1];
        rgb[2] += w * LUT[idx][2];
    }
    [
        rgb[0].clamp(0.0, 1.0) as f32,
        rgb[1].clamp(0.0, 1.0) as f32,
        rgb[2].clamp(0.0, 1.0) as f32,
    ]
}

#[inline]
fn linear_to_srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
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

fn read_vec3(dict: Option<&PdfObj>, key: &[u8], def: [f64; 3]) -> [f64; 3] {
    let Some(arr) = dict.and_then(|d| d.dict_get(key)).and_then(|o| o.as_array()) else {
        return def;
    };
    if arr.len() < 3 {
        return def;
    }
    [
        arr[0].as_f64().unwrap_or(def[0]),
        arr[1].as_f64().unwrap_or(def[1]),
        arr[2].as_f64().unwrap_or(def[2]),
    ]
}

fn read_vec4(dict: Option<&PdfObj>, key: &[u8], def: [f64; 4]) -> [f64; 4] {
    let Some(arr) = dict.and_then(|d| d.dict_get(key)).and_then(|o| o.as_array()) else {
        return def;
    };
    if arr.len() < 4 {
        return def;
    }
    [
        arr[0].as_f64().unwrap_or(def[0]),
        arr[1].as_f64().unwrap_or(def[1]),
        arr[2].as_f64().unwrap_or(def[2]),
        arr[3].as_f64().unwrap_or(def[3]),
    ]
}

fn read_vec9(dict: Option<&PdfObj>, key: &[u8], def: [f64; 9]) -> [f64; 9] {
    let Some(arr) = dict.and_then(|d| d.dict_get(key)).and_then(|o| o.as_array()) else {
        return def;
    };
    if arr.len() < 9 {
        return def;
    }
    let mut out = def;
    for i in 0..9 {
        out[i] = arr[i].as_f64().unwrap_or(def[i]);
    }
    out
}

/// Suppress unused import warning on dict_get if not used directly.
#[allow(dead_code)]
fn _use_dict_get(d: &[(Vec<u8>, PdfObj)]) -> Option<&PdfObj> {
    dict_get(d, b"Type")
}
