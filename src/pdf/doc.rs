// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

use crate::error::{PdfError, Result};
use crate::filter;
use crate::mmap::FileBacking;
use crate::pdf::crypto::{CryptMethod, SecurityHandler};
use crate::pdf::lexer::{parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfObj, PdfStream};
use crate::pdf::xref::{XRefEntry, XRefTable};

const MAX_RESOLVE_DEPTH: usize = 64;
const MAX_PAGE_TREE_STEPS: usize = 2_500_000;

struct ObjStmCache {
    /// Decoded byte buffer of the object stream.
    data: Vec<u8>,
    /// `(obj_num, offset_in_data)` pairs parsed from the ObjStm header.
    offsets: Vec<(u32, usize)>,
}

#[derive(Debug, Clone)]
pub struct PageInfo {
    pub obj_num: u32,
    pub dict: PdfObj,
    pub media_box: [f64; 4],
    pub crop_box: [f64; 4],
    pub rotate: i32,
    pub user_unit: f64,
    pub resources: PdfObj,
}

pub struct Document {
    pub backing: FileBacking,
    pub xref: XRefTable,
    pub security: Option<SecurityHandler>,
    pub root_ref: (u32, u16),
    pub pages_ref: (u32, u16),
    pub page_count: usize,
    /// Set of OCG object numbers that are OFF by default (from /Root /OCProperties /D).
    pub ocg_off: HashSet<u32>,
    pub ocg_default_on: bool,
    pub ocg_on: HashSet<u32>,
    objstm_cache: RwLock<HashMap<u32, Arc<ObjStmCache>>>,
    obj_cache: RwLock<HashMap<u32, Arc<PdfObj>>>,
}

impl Document {
    pub fn open(path: &Path) -> Result<Self> {
        let backing = FileBacking::open(path)?;
        Self::from_backing(backing)
    }

    pub fn from_backing(backing: FileBacking) -> Result<Self> {
        let data = backing.as_slice();
        if data.is_empty() {
            return Err(PdfError::Syntax("empty PDF file".into()));
        }
        let xref = XRefTable::parse(data)?;

        // Check /Encrypt in trailer
        let mut doc = Self {
            backing,
            xref,
            security: None,
            root_ref: (0, 0),
            pages_ref: (0, 0),
            page_count: 0,
            ocg_off: HashSet::new(),
            ocg_default_on: true,
            ocg_on: HashSet::new(),
            objstm_cache: RwLock::new(HashMap::new()),
            obj_cache: RwLock::new(HashMap::new()),
        };

        // Initialize security handler if /Encrypt is present
        let encrypt_entry = dict_get(&doc.xref.trailer, b"Encrypt").cloned();
        if let Some(enc_ref_or_dict) = encrypt_entry {
            if !enc_ref_or_dict.is_null() {
                let enc_obj_num = enc_ref_or_dict.as_ref().map(|(n, _)| n);
                let enc_dict = doc.resolve(&enc_ref_or_dict)?;
                let file_id_0 = match dict_get(&doc.xref.trailer, b"ID").cloned() {
                    Some(id_obj) => {
                        let resolved = doc.resolve(&id_obj)?;
                        resolved
                            .as_array()
                            .and_then(|a| a.first())
                            .and_then(|o| o.as_str())
                            .map(|s| s.to_vec())
                            .unwrap_or_default()
                    }
                    None => Vec::new(),
                };
                let sec = SecurityHandler::from_encrypt_dict(&enc_dict, &file_id_0, enc_obj_num)?;
                doc.security = Some(sec);
                // Clear any objects cached before decryption was initialized
                doc.obj_cache.write().unwrap().clear();
            }
        }

        // Resolve /Root -> /Pages -> /Count
        let root_val = dict_get(&doc.xref.trailer, b"Root")
            .cloned()
            .ok_or_else(|| PdfError::Syntax("missing /Root".into()))?;
        let root_ref = root_val.as_ref().unwrap_or((0, 0));
        let root = doc.resolve(&root_val)?;

        // Parse /OCProperties (for OCG / OCMD conformance)
        if let Some(ocp_val) = root.dict_get(b"OCProperties").cloned() {
            if let Ok(ocp) = doc.resolve(&ocp_val) {
                if let Some(d_val) = ocp.dict_get(b"D").cloned() {
                    if let Ok(d_dict) = doc.resolve(&d_val) {
                        if let Some(bs) = d_dict.dict_get(b"BaseState").and_then(|o| o.as_name()) {
                            doc.ocg_default_on = bs != b"OFF";
                        }
                        if let Some(off_val) = d_dict.dict_get(b"OFF").cloned() {
                            if let Ok(off_arr) = doc.resolve(&off_val) {
                                if let Some(arr) = off_arr.as_array() {
                                    for item in arr {
                                        if let Some((n, _)) = item.as_ref() {
                                            doc.ocg_off.insert(n);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(on_val) = d_dict.dict_get(b"ON").cloned() {
                            if let Ok(on_arr) = doc.resolve(&on_val) {
                                if let Some(arr) = on_arr.as_array() {
                                    for item in arr {
                                        if let Some((n, _)) = item.as_ref() {
                                            doc.ocg_on.insert(n);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let pages_val = root
            .dict_get(b"Pages")
            .cloned()
            .ok_or_else(|| PdfError::Syntax("missing /Pages in catalog".into()))?;
        let pages_ref = pages_val.as_ref().unwrap_or((0, 0));
        let pages_dict = doc.resolve(&pages_val)?;
        let mut count = pages_dict
            .dict_get(b"Count")
            .and_then(|o| o.as_i64())
            .unwrap_or(0);
        // Some real-world PDFs declare `/Count 0` (or omit `/Count`) despite having valid `/Kids` pages:
        // fall back to counting actual `/Page` leaves iteratively (cycle-safe and bounded).
        if count <= 0 {
            let mut stack: Vec<PdfObj> = vec![pages_dict.clone()];
            let mut seen_nodes: HashSet<u32> = HashSet::new();
            if pages_ref.0 != 0 {
                seen_nodes.insert(pages_ref.0);
            }
            let mut leaves = 0i64;
            let mut steps = 0usize;
            while let Some(node) = stack.pop() {
                steps += 1;
                if steps > 100_000 {
                    break;
                }
                if node.dict_get(b"Type").and_then(|o| o.as_name()) == Some(b"Page") {
                    leaves += 1;
                    continue;
                }
                if let Some(kids_raw) = node.dict_get(b"Kids") {
                    if let Ok(kids_res) = doc.resolve(kids_raw) {
                        if let Some(arr) = kids_res.as_array() {
                            for kid in arr {
                                if let Some((kn, _)) = kid.as_ref() {
                                    if !seen_nodes.insert(kn) {
                                        continue;
                                    }
                                }
                                if let Ok(kd) = doc.resolve(kid) {
                                    stack.push(kd);
                                }
                            }
                        }
                    }
                }
            }
            if leaves > 0 {
                count = leaves;
            }
        }
        if count <= 0 || count > 10_000_000 {
            return Err(PdfError::Syntax(format!("invalid /Count {count}")));
        }

        doc.root_ref = root_ref;
        doc.pages_ref = pages_ref;
        doc.page_count = count as usize;

        Ok(doc)
    }

    #[inline]
    pub fn is_ocg_visible(&self, obj_num: u32) -> bool {
        if self.ocg_off.contains(&obj_num) {
            return false;
        }
        if self.ocg_on.contains(&obj_num) {
            return true;
        }
        self.ocg_default_on
    }

    /// Evaluate whether an OCG or OCMD dictionary (or indirect reference to one) is visible.
    pub fn is_oc_visible(&self, obj: &PdfObj) -> bool {
        if let Some((n, _)) = obj.as_ref() {
            let Ok(resolved) = self.get_object(n) else {
                return true;
            };
            let typ = resolved.dict_get(b"Type").and_then(|o| o.as_name());
            if typ == Some(b"OCMD") {
                return self.eval_ocmd(&resolved);
            }
            return self.is_ocg_visible(n);
        }
        if obj.dict_get(b"Type").and_then(|o| o.as_name()) == Some(b"OCMD") {
            return self.eval_ocmd(obj);
        }
        true
    }

    fn eval_ocmd(&self, dict: &PdfObj) -> bool {
        let policy = dict
            .dict_get(b"P")
            .and_then(|o| o.as_name())
            .unwrap_or(b"AnyOn");
        let Some(ocgs_raw) = dict.dict_get(b"OCGs") else {
            return true;
        };
        let mut states = Vec::new();
        match ocgs_raw {
            PdfObj::Ref(n, _) => {
                if let Ok(r) = self.get_object(*n) {
                    if let Some(arr) = r.as_array() {
                        for it in arr {
                            if let Some((gn, _)) = it.as_ref() {
                                states.push(self.is_ocg_visible(gn));
                            }
                        }
                    } else {
                        states.push(self.is_ocg_visible(*n));
                    }
                }
            }
            PdfObj::Array(arr) => {
                for it in arr {
                    if let Some((gn, _)) = it.as_ref() {
                        states.push(self.is_ocg_visible(gn));
                    }
                }
            }
            _ => return true,
        }
        if states.is_empty() {
            return true;
        }
        match policy {
            b"AllOn" => states.iter().all(|&v| v),
            b"AnyOn" => states.iter().any(|&v| v),
            b"AllOff" => states.iter().all(|&v| !v),
            b"AnyOff" => states.iter().any(|&v| !v),
            _ => true,
        }
    }

    pub fn resolve(&self, obj: &PdfObj) -> Result<PdfObj> {
        self.resolve_inner(obj, 0, &mut HashSet::new())
    }

    fn resolve_inner(
        &self,
        obj: &PdfObj,
        depth: usize,
        seen: &mut HashSet<u32>,
    ) -> Result<PdfObj> {
        if depth > MAX_RESOLVE_DEPTH {
            return Err(PdfError::Limit("indirect reference depth exceeded".into()));
        }
        match obj {
            PdfObj::Ref(n, _) => {
                if !seen.insert(*n) {
                    return Err(PdfError::Syntax("circular indirect reference".into()));
                }
                let got = self.get_object_inner(*n, seen)?;
                match &*got {
                    PdfObj::Ref(_, _) => self.resolve_inner(&got, depth + 1, seen),
                    _ => Ok((*got).clone()),
                }
            }
            other => Ok(other.clone()),
        }
    }

    pub fn get_object(&self, obj_num: u32) -> Result<Arc<PdfObj>> {
        self.get_object_inner(obj_num, &mut HashSet::new())
    }

    fn get_object_inner(&self, obj_num: u32, seen: &mut HashSet<u32>) -> Result<Arc<PdfObj>> {
        if seen.len() >= MAX_RESOLVE_DEPTH {
            return Err(PdfError::Limit("indirect object resolution depth exceeded".into()));
        }
        if let Some(cached) = self.obj_cache.read().unwrap().get(&obj_num) {
            return Ok(Arc::clone(cached));
        }

        let entry = self.xref.get(obj_num);
        let obj = match entry {
            XRefEntry::Free => PdfObj::Null,
            XRefEntry::InUse { offset, gen_num: _ } => {
                let off = offset as usize;
                let data = self.backing.as_slice();
                if off >= data.len() {
                    return Err(PdfError::Syntax("object offset out of bounds".into()));
                }
                let mut lex = Lexer::new(data, off);
                let (parsed_num, parsed_gen, mut o) = lex.parse_indirect_obj(|rn, _rg| {
                    if rn == obj_num || seen.contains(&rn) || seen.len() >= MAX_RESOLVE_DEPTH {
                        return None;
                    }
                    let mut sub_seen = seen.clone();
                    sub_seen.insert(obj_num);
                    self.get_object_inner(rn, &mut sub_seen)
                        .ok()
                        .and_then(|obj| obj.as_i64())
                })?;
                if let Some(sec) = &self.security {
                    sec.decrypt_obj(&mut o, parsed_num, parsed_gen);
                }
                o
            }
            XRefEntry::Compressed { objstm, index } => {
                let stm = self.load_objstm(objstm, seen)?;
                let idx = index as usize;
                let off_in_stm = if idx < stm.offsets.len() && stm.offsets[idx].0 == obj_num {
                    stm.offsets[idx].1
                } else {
                    stm.offsets
                        .iter()
                        .find(|&&(n, _)| n == obj_num)
                        .map(|&(_, o)| o)
                        .ok_or_else(|| PdfError::Syntax("object not found in ObjStm".into()))?
                };
                if off_in_stm >= stm.data.len() {
                    return Err(PdfError::Syntax("ObjStm object offset out of bounds".into()));
                }
                let mut lex = Lexer::new(&stm.data, off_in_stm);
                lex.parse_obj()?
            }
        };

        let arc = Arc::new(obj);
        // Keep object cache bounded for huge documents with millions of objects
        {
            let mut cache = self.obj_cache.write().unwrap();
            if cache.len() > 65536 {
                cache.clear();
            }
            cache.insert(obj_num, Arc::clone(&arc));
        }
        Ok(arc)
    }

    fn load_objstm(&self, objstm_num: u32, seen: &mut HashSet<u32>) -> Result<Arc<ObjStmCache>> {
        if let Some(cached) = self.objstm_cache.read().unwrap().get(&objstm_num) {
            return Ok(Arc::clone(cached));
        }
        if !seen.insert(objstm_num) {
            return Err(PdfError::Syntax("circular ObjStm reference".into()));
        }
        let entry = self.xref.get(objstm_num);
        let XRefEntry::InUse { offset, .. } = entry else {
            return Err(PdfError::Syntax("ObjStm not direct in-use object".into()));
        };
        let off = offset as usize;
        let data = self.backing.as_slice();
        if off >= data.len() {
            return Err(PdfError::Syntax("ObjStm offset out of bounds".into()));
        }
        let mut lex = Lexer::new(data, off);
        let (_, _, obj) = lex.parse_indirect_obj(|rn, _| {
            if rn == objstm_num || seen.contains(&rn) || seen.len() >= MAX_RESOLVE_DEPTH {
                return None;
            }
            let mut sub_seen = seen.clone();
            self.get_object_inner(rn, &mut sub_seen)
                .ok()
                .and_then(|o| o.as_i64())
        })?;
        let st = obj
            .as_stream()
            .ok_or_else(|| PdfError::Syntax("ObjStm is not a stream".into()))?;
        let n_objs = dict_get(&st.dict, b"N")
            .and_then(|o| o.as_i64())
            .unwrap_or(0)
            .clamp(0, 1_000_000) as usize;
        let first = dict_get(&st.dict, b"First")
            .and_then(|o| o.as_i64())
            .unwrap_or(0)
            .max(0) as usize;

        let decoded = self.decode_stream(st, 64 * 1024 * 1024)?;
        if first > decoded.len() {
            return Err(PdfError::Syntax("ObjStm /First past end".into()));
        }

        let mut hlex = Lexer::new(&decoded[..first], 0);
        let mut offsets = Vec::with_capacity(n_objs.min(65536));
        for _ in 0..n_objs {
            hlex.skip_ws_and_comments();
            let wn = hlex.read_word();
            hlex.skip_ws_and_comments();
            let wo = hlex.read_word();
            let (Some(onum), Some(rel)) = (parse_i64_strict(wn), parse_i64_strict(wo)) else {
                break;
            };
            if onum >= 0 && onum <= u32::MAX as i64 && rel >= 0 {
                if let Some(abs_off) = first.checked_add(rel as usize) {
                    offsets.push((onum as u32, abs_off));
                }
            }
        }

        let arc = Arc::new(ObjStmCache {
            data: decoded,
            offsets,
        });
        {
            let mut cache = self.objstm_cache.write().unwrap();
            if cache.len() > 8192 {
                cache.clear();
            }
            cache.insert(objstm_num, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Pre-decompress all ObjStms referenced by XRef in parallel across CPU cores
    /// (called automatically when walking a deep compressed page tree like `infinito`!).
    fn preload_objstms_parallel(&self) {
        if self.security.is_some() {
            return;
        }
        let ids: Vec<u32> = {
            let cache = self.objstm_cache.read().unwrap();
            self.xref
                .unique_objstms()
                .into_iter()
                .filter(|id| !cache.contains_key(id))
                .take(4096)
                .collect()
        };
        if ids.len() < 8 {
            return;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = ids;
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
        let data = self.backing.as_slice();
        let n_threads = crate::pool::available_threads().min(ids.len());
        let chunk_sz = (ids.len() + n_threads - 1) / n_threads;

        let mut results: Vec<Vec<(u32, Arc<ObjStmCache>)>> = vec![Vec::new(); n_threads];
        std::thread::scope(|scope| {
            for (tid, out_vec) in results.iter_mut().enumerate() {
                let start = tid * chunk_sz;
                let end = (start + chunk_sz).min(ids.len());
                if start >= end {
                    continue;
                }
                let slice = &ids[start..end];
                let xref = &self.xref;
                scope.spawn(move || {
                    for &objstm_num in slice {
                        let XRefEntry::InUse { offset, .. } = xref.get(objstm_num) else {
                            continue;
                        };
                        let off = offset as usize;
                        if off >= data.len() {
                            continue;
                        }
                        let mut lex = Lexer::new(data, off);
                        let Ok((_, _, obj)) = lex.parse_indirect_obj(|_, _| None) else {
                            continue;
                        };
                        let Some(st) = obj.as_stream() else {
                            continue;
                        };
                        let n_objs = dict_get(&st.dict, b"N")
                            .and_then(|o| o.as_i64())
                            .unwrap_or(0)
                            .clamp(0, 1_000_000) as usize;
                        let first = dict_get(&st.dict, b"First")
                            .and_then(|o| o.as_i64())
                            .unwrap_or(0)
                            .max(0) as usize;
                        let raw_s = &data[st.data_offset.min(data.len())
                            ..st.data_offset.saturating_add(st.data_len).min(data.len())];
                        let Ok(decoded) = filter::decode_filters(
                            raw_s,
                            dict_get(&st.dict, b"Filter"),
                            dict_get(&st.dict, b"DecodeParms"),
                            64 * 1024 * 1024,
                        ) else {
                            continue;
                        };
                        if first > decoded.len() {
                            continue;
                        }
                        let mut hlex = Lexer::new(&decoded[..first], 0);
                        let mut offsets = Vec::with_capacity(n_objs.min(65536));
                        for _ in 0..n_objs {
                            hlex.skip_ws_and_comments();
                            let wn = hlex.read_word();
                            hlex.skip_ws_and_comments();
                            let wo = hlex.read_word();
                            let (Some(onum), Some(rel)) =
                                (parse_i64_strict(wn), parse_i64_strict(wo))
                            else {
                                break;
                            };
                            if onum >= 0 && onum <= u32::MAX as i64 && rel >= 0 {
                                if let Some(abs_off) = first.checked_add(rel as usize) {
                                    offsets.push((onum as u32, abs_off));
                                }
                            }
                        }
                        out_vec.push((
                            objstm_num,
                            Arc::new(ObjStmCache {
                                data: decoded,
                                offsets,
                            }),
                        ));
                    }
                });
            }
        });

        let mut cache = self.objstm_cache.write().unwrap();
        for vec in results {
            for (k, v) in vec {
                cache.insert(k, v);
            }
        }
        }
    }

    /// Return raw (possibly encrypted) stream slice directly from the file backing (zero-copy).
    #[inline]
    pub fn stream_raw_bytes(&self, st: &PdfStream) -> &[u8] {
        let data = self.backing.as_slice();
        let start = st.data_offset.min(data.len());
        let end = start.saturating_add(st.data_len).min(data.len());
        &data[start..end]
    }

    /// Decrypt and decode a PDF stream with explicit output cap.
    pub fn decode_stream(&self, st: &PdfStream, max_out: usize) -> Result<Vec<u8>> {
        let raw = self.stream_raw_bytes(st);
        let decrypted_owned;
        let payload: &[u8] = if let Some(sec) = &self.security {
            if sec.stream_method != CryptMethod::None && sec.encrypt_obj_num != Some(st.obj_num) {
                decrypted_owned =
                    sec.decrypt_bytes(raw, st.obj_num, st.gen_num, sec.stream_method);
                &decrypted_owned
            } else {
                raw
            }
        } else {
            raw
        };

        let filter_obj = match dict_get(&st.dict, b"Filter") {
            Some(f) => Some(self.resolve(f)?),
            None => None,
        };
        let parms_obj = match dict_get(&st.dict, b"DecodeParms") {
            Some(p) => Some(self.resolve(p)?),
            None => None,
        };

        filter::decode_filters(payload, filter_obj.as_ref(), parms_obj.as_ref(), max_out)
    }

    /// Iterative page tree lookup (1-indexed page number `page_1based`).
    /// Immune to cycles (`arbol_ciclo`) and arbitrarily deep trees (`arbol_hondo`, `infinito`).
    pub fn get_page(&self, page_1based: usize) -> Result<PageInfo> {
        if page_1based == 0 || page_1based > self.page_count {
            return Err(PdfError::PageOutOfRange(page_1based, self.page_count));
        }
        let target_idx = page_1based - 1;
        let mut remaining = target_idx;

        let mut cur_num = self.pages_ref.0;
        let mut cur_obj = self.get_object(cur_num)?;

        let mut inherited_media: Option<[f64; 4]> = None;
        let mut inherited_crop: Option<[f64; 4]> = None;
        let mut inherited_rotate: i32 = 0;
        let mut inherited_resources: Option<PdfObj> = None;

        let mut visited = HashSet::new();
        visited.insert(cur_num);

        for step in 0..MAX_PAGE_TREE_STEPS {
            if step == 128 {
                self.preload_objstms_parallel();
            }
            if let Some(mb) = self.read_box(&cur_obj, b"MediaBox") {
                inherited_media = Some(mb);
            }
            if let Some(cb) = self.read_box(&cur_obj, b"CropBox") {
                inherited_crop = Some(cb);
            }
            if let Some(rot) = cur_obj.dict_get(b"Rotate").and_then(|o| o.as_i64()) {
                inherited_rotate = (((rot % 360) + 360) % 360) as i32;
            }
            if let Some(res) = cur_obj.dict_get(b"Resources") {
                inherited_resources = Some(res.clone());
            }

            let typ = cur_obj.dict_get(b"Type").and_then(|o| o.as_name());
            if typ == Some(b"Page") {
                let raw_media = inherited_media.unwrap_or([0.0, 0.0, 612.0, 792.0]);
                let media_box = if (raw_media[2] - raw_media[0]).abs() < 1e-6
                    || (raw_media[3] - raw_media[1]).abs() < 1e-6
                {
                    [0.0, 0.0, 612.0, 792.0]
                } else {
                    raw_media
                };
                let crop_box = match inherited_crop {
                    Some(cb) => {
                        let inter = intersect_boxes(media_box, cb);
                        if (inter[2] - inter[0]).abs() < 1e-6
                            || (inter[3] - inter[1]).abs() < 1e-6
                        {
                            media_box
                        } else {
                            inter
                        }
                    }
                    None => media_box,
                };
                let user_unit = cur_obj
                    .dict_get(b"UserUnit")
                    .and_then(|o| o.as_f64())
                    .filter(|&u| u > 0.0)
                    .unwrap_or(1.0);
                let resources = match inherited_resources {
                    Some(r) => self.resolve(&r).unwrap_or(PdfObj::Dict(Vec::new())),
                    None => PdfObj::Dict(Vec::new()),
                };
                return Ok(PageInfo {
                    obj_num: cur_num,
                    dict: (*cur_obj).clone(),
                    media_box,
                    crop_box,
                    rotate: inherited_rotate,
                    user_unit,
                    resources,
                });
            }

            // Must be /Pages node: descend into /Kids
            let kids_raw = cur_obj
                .dict_get(b"Kids")
                .ok_or_else(|| PdfError::Syntax("Pages node missing /Kids".into()))?;
            let kids_resolved = self.resolve(kids_raw)?;
            let kids = kids_resolved
                .as_array()
                .ok_or_else(|| PdfError::Syntax("/Kids is not an array".into()))?;

            let mut descended = false;
            for kid in kids {
                let Some((kid_num, _)) = kid.as_ref() else {
                    continue;
                };
                if !visited.insert(kid_num) {
                    return Err(PdfError::Syntax("cycle in page tree".into()));
                }
                let kid_obj = self.get_object(kid_num)?;
                let kid_type = kid_obj.dict_get(b"Type").and_then(|o| o.as_name());
                let kid_count: usize = if kid_type == Some(b"Page") {
                    1
                } else {
                    kid_obj
                        .dict_get(b"Count")
                        .and_then(|o| o.as_i64())
                        .unwrap_or(0)
                        .max(0) as usize
                };

                if remaining < kid_count {
                    cur_num = kid_num;
                    cur_obj = kid_obj;
                    descended = true;
                    break;
                } else {
                    remaining -= kid_count;
                }
            }

            if !descended {
                return Err(PdfError::Syntax("page not found in page tree".into()));
            }
        }

        Err(PdfError::Limit("page tree traversal step limit exceeded".into()))
    }

    /// Read all content streams of a page into a single buffer (separated by spaces so tokens
    /// across stream boundaries never fuse, immune to `contenidos_pegados` and `contenidos_miles`).
    /// Return page content stream parts without copying giant streams (> 16 MB) when each preceding
    /// part terminates cleanly on whitespace after a top-level operator (saves 541 MB copy on `abismo`!).
    pub fn read_page_content_parts(&self, page: &PageInfo, max_total: usize) -> Result<Vec<Vec<u8>>> {
        let Some(contents_raw) = page.dict.dict_get(b"Contents") else {
            return Ok(Vec::new());
        };
        let contents = self.resolve(contents_raw)?;
        match contents {
            PdfObj::Stream(st) => {
                let data = self.decode_stream(&st, max_total)?;
                if data.is_empty() {
                    Ok(Vec::new())
                } else {
                    Ok(vec![data])
                }
            }
            PdfObj::Array(arr) => {
                let mut parts: Vec<Vec<u8>> = Vec::with_capacity(arr.len());
                let mut total_len = 0usize;
                for item in arr {
                    let resolved = self.resolve(&item)?;
                    if let PdfObj::Stream(st) = resolved {
                        let rem = max_total.saturating_sub(total_len);
                        if rem == 0 {
                            return Err(PdfError::Limit("page contents size limit exceeded".into()));
                        }
                        let chunk = self.decode_stream(&st, rem)?;
                        if !chunk.is_empty() {
                            total_len += chunk.len();
                            parts.push(chunk);
                        }
                    }
                }
                if parts.len() <= 1 {
                    return Ok(parts);
                }
                // Check if we can safely execute parts sequentially without copying a giant >= 16 MB stream:
                // safe iff every non-final part ends with whitespace after an operator (`h`, `re`, `f`, `S`, `ET`, `Q`, `n`).
                let has_giant = parts.iter().any(|p| p.len() >= 16 * 1024 * 1024);
                let clean_splits = has_giant
                    && parts[..parts.len() - 1].iter().all(|p| {
                        let trimmed = p.trim_ascii_end();
                        trimmed.ends_with(b" h")
                            || trimmed.ends_with(b"\nh")
                            || trimmed.ends_with(b" re")
                            || trimmed.ends_with(b"\nre")
                            || trimmed.ends_with(b" f")
                            || trimmed.ends_with(b"\nf")
                            || trimmed.ends_with(b" S")
                            || trimmed.ends_with(b"\nS")
                            || trimmed.ends_with(b" ET")
                            || trimmed.ends_with(b"\nET")
                            || trimmed.ends_with(b" Q")
                            || trimmed.ends_with(b"\nQ")
                    });
                if clean_splits {
                    return Ok(parts);
                }
                // Otherwise concatenate cleanly into a single buffer
                let cat_len = total_len + parts.len() - 1;
                let mut out = Vec::with_capacity(cat_len);
                for (i, p) in parts.into_iter().enumerate() {
                    if i > 0 {
                        out.push(b'\n');
                    }
                    out.extend_from_slice(&p);
                }
                Ok(vec![out])
            }
            _ => Ok(Vec::new()),
        }
    }

    pub fn read_page_contents(&self, page: &PageInfo, max_total: usize) -> Result<Vec<u8>> {
        let Some(contents_raw) = page.dict.dict_get(b"Contents") else {
            return Ok(Vec::new());
        };
        let contents = self.resolve(contents_raw)?;
        match contents {
            PdfObj::Stream(st) => self.decode_stream(&st, max_total),
            PdfObj::Array(arr) => {
                if arr.len() == 1 {
                    let item = self.resolve(&arr[0])?;
                    if let PdfObj::Stream(st) = item {
                        return self.decode_stream(&st, max_total);
                    }
                    return Ok(Vec::new());
                }
                let mut parts: Vec<Vec<u8>> = Vec::with_capacity(arr.len());
                let mut total_len = 0usize;
                for item in arr {
                    let resolved = self.resolve(&item)?;
                    if let PdfObj::Stream(st) = resolved {
                        let rem = max_total.saturating_sub(total_len);
                        if rem == 0 {
                            return Err(PdfError::Limit("page contents size limit exceeded".into()));
                        }
                        let chunk = self.decode_stream(&st, rem)?;
                        if !chunk.is_empty() {
                            if !parts.is_empty() {
                                total_len += 1;
                            }
                            total_len += chunk.len();
                            parts.push(chunk);
                        }
                    }
                }
                if parts.is_empty() {
                    return Ok(Vec::new());
                }
                if parts.len() == 1 {
                    return Ok(parts.pop().unwrap());
                }
                // Single pre-sized parallel copy instead of repeated doubling reallocs on 541 MB (`abismo`!)
                let mut out = Vec::with_capacity(total_len);
                unsafe {
                    out.set_len(total_len);
                }
                let mut offs = Vec::with_capacity(parts.len());
                let mut cur = 0usize;
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out[cur] = b'\n';
                        cur += 1;
                    }
                    offs.push(cur);
                    cur += p.len();
                }
                if total_len >= 4 * 1024 * 1024 {
                    let out_ptr = out.as_mut_ptr() as usize;
                    crate::pool::parallel_for(parts.len(), |i| {
                        let src = parts[i].as_slice();
                        let off = offs[i];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                (out_ptr as *mut u8).add(off),
                                src.len(),
                            );
                        }
                    });
                } else {
                    for (p, &off) in parts.iter().zip(offs.iter()) {
                        out[off..off + p.len()].copy_from_slice(p);
                    }
                }
                Ok(out)
            }
            _ => Ok(Vec::new()),
        }
    }

    pub fn resolve_f64(&self, obj: &PdfObj) -> Option<f64> {
        match obj {
            PdfObj::Ref(_, _) => self.resolve(obj).ok()?.as_f64(),
            other => other.as_f64(),
        }
    }

    fn read_box(&self, obj: &PdfObj, key: &[u8]) -> Option<[f64; 4]> {
        let raw = obj.dict_get(key)?;
        let resolved = self.resolve(raw).ok()?;
        let arr = resolved.as_array()?;
        if arr.len() < 4 {
            return None;
        }
        let x0 = self.resolve_f64(&arr[0])?;
        let y0 = self.resolve_f64(&arr[1])?;
        let x1 = self.resolve_f64(&arr[2])?;
        let y1 = self.resolve_f64(&arr[3])?;
        Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
    }
}

fn intersect_boxes(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x1 > x0 && y1 > y0 {
        [x0, y0, x1, y1]
    } else {
        a
    }
}
