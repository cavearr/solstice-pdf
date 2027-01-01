// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::error::{PdfError, Result};
use crate::filter;
use crate::mmap::FileBacking;
use crate::pdf::crypto::{CryptMethod, SecurityHandler};
use crate::pdf::lexer::{parse_i64_strict, Lexer};
use crate::pdf::object::{dict_get, PdfDict, PdfObj, PdfStream};
use crate::pdf::xref::{XRefEntry, XRefTable};

const MAX_RESOLVE_DEPTH: usize = 1024;
const MAX_PAGE_TREE_STEPS: usize = 2_500_000;
const MAX_OBJSTM_CACHE_BYTES: usize = 512 * 1024 * 1024;
const MAX_OBJ_CACHE_BYTES: usize = 256 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_PRELOAD_OBJSTM_BYTES: usize = 512 * 1024 * 1024;

fn estimate_obj_bytes(obj: &PdfObj, depth: usize) -> usize {
    if depth >= 12 {
        return 32;
    }
    match obj {
        PdfObj::Null | PdfObj::Bool(_) | PdfObj::Int(_) | PdfObj::Real(_) | PdfObj::Ref(_, _) => 24,
        PdfObj::Name(v) | PdfObj::Str(v) => 32 + v.len(),
        PdfObj::Array(arr) => {
            let mut sum = 32usize;
            for item in arr.iter().take(1024) {
                sum = sum.saturating_add(estimate_obj_bytes(item, depth + 1));
            }
            if arr.len() > 1024 {
                sum = sum.saturating_add((arr.len() - 1024).saturating_mul(32));
            }
            sum
        }
        PdfObj::Dict(entries) => {
            let mut sum = 32usize;
            for (k, v) in entries.iter().take(1024) {
                sum = sum
                    .saturating_add(32 + k.len())
                    .saturating_add(estimate_obj_bytes(v, depth + 1));
            }
            if entries.len() > 1024 {
                sum = sum.saturating_add((entries.len() - 1024).saturating_mul(64));
            }
            sum
        }
        PdfObj::Stream(st) => {
            let mut sum = 64usize;
            for (k, v) in st.dict.iter().take(256) {
                sum = sum
                    .saturating_add(32 + k.len())
                    .saturating_add(estimate_obj_bytes(v, depth + 1));
            }
            sum
        }
    }
}

struct ObjStmCache {
    /// Decoded byte buffer of the object stream.
    data: Vec<u8>,
    /// `(obj_num, offset_in_data)` pairs parsed from the ObjStm header.
    offsets: Vec<(u32, usize)>,
    /// Estimated heap bytes of this ObjStm entry.
    est_bytes: usize,
    /// Monotonic access tick for true LRU partial eviction (never wipes hot `/Pages` spine!).
    last_used: AtomicU64,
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

/// Zero-copy borrowed-or-shared resolved PDF object (0 heap allocations for inline dicts/arrays
/// and O(1) `Arc::clone` for indirect references!).
pub enum ResolvedObj<'a> {
    Borrowed(&'a PdfObj),
    Shared(Arc<PdfObj>),
}

impl std::ops::Deref for ResolvedObj<'_> {
    type Target = PdfObj;
    #[inline(always)]
    fn deref(&self) -> &PdfObj {
        match self {
            ResolvedObj::Borrowed(r) => r,
            ResolvedObj::Shared(a) => a,
        }
    }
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
    objstm_cache_bytes: AtomicUsize,
    objstm_clock: AtomicU64,
    obj_cache: RwLock<HashMap<u32, Arc<PdfObj>>>,
    obj_cache_bytes: AtomicUsize,
    /// Negative cache of object numbers that failed parsing/limits (prevents O(N) re-parse DoS).
    failed_objs: RwLock<HashSet<u32>>,
    /// Cached OCG/OCMD visibility evaluations by object number (prevents O(N × M) OCMD loops).
    oc_visible_cache: RwLock<HashMap<u32, bool>>,
    /// Cached parsed `PdfFunction`s by indirect object number (`Arc`-backed O(1) clone).
    fn_cache: RwLock<HashMap<u32, crate::function::PdfFunction>>,
    fn_cache_bytes: AtomicUsize,
    /// Lazy recovered XRef table built on-demand if a late `InUse` entry has a shifted/corrupt offset.
    fallback_xref: RwLock<Option<XRefTable>>,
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
            objstm_cache_bytes: AtomicUsize::new(0),
            objstm_clock: AtomicU64::new(1),
            obj_cache: RwLock::new(HashMap::new()),
            obj_cache_bytes: AtomicUsize::new(0),
            failed_objs: RwLock::new(HashSet::new()),
            oc_visible_cache: RwLock::new(HashMap::new()),
            fn_cache: RwLock::new(HashMap::new()),
            fn_cache_bytes: AtomicUsize::new(0),
            fallback_xref: RwLock::new(None),
        };

        // Initialize security handler if /Encrypt is present
        let encrypt_entry = dict_get(&doc.xref.trailer, b"Encrypt").cloned();
        if let Some(enc_ref_or_dict) = encrypt_entry {
            if !enc_ref_or_dict.is_null() {
                let enc_obj_num = enc_ref_or_dict.as_ref().map(|(n, _)| n);
                // Ignore syntactically corrupted `/Encrypt` objects (e.g. `E< /CF ...` in
                // `PDFBOX-4352-0.pdf`) so the document still opens like PDFium/MuPDF/PDFKit/Poppler,
                // while enforcing `SecurityHandler::from_encrypt_dict` on valid `/Encrypt` dicts!
                if let Ok(enc_dict) = doc.resolve(&enc_ref_or_dict) {
                    if enc_dict.as_dict().is_some() {
                        let file_id_0 = match dict_get(&doc.xref.trailer, b"ID").cloned() {
                            Some(id_obj) => doc
                                .resolve(&id_obj)
                                .ok()
                                .and_then(|resolved| {
                                    resolved
                                        .as_array()
                                        .and_then(|a| a.first())
                                        .and_then(|o| o.as_str())
                                        .map(|s| s.to_vec())
                                })
                                .unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let enc_dict = doc.resolve_encrypt_dict(&enc_dict);
                        let sec =
                            SecurityHandler::from_encrypt_dict(&enc_dict, &file_id_0, enc_obj_num)?;
                        doc.security = Some(sec);
                        // Clear any objects cached before decryption was initialized
                        doc.obj_cache.write().unwrap().clear();
                        doc.obj_cache_bytes.store(0, Ordering::Relaxed);
                    }
                }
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
            .and_then(|o| doc.resolve_i64(o))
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
        let is_ocmd_dict = |d: &PdfObj| -> bool {
            let typ_is_ocmd = d
                .dict_get(b"Type")
                .and_then(|o| self.resolve(o).ok())
                .map_or(false, |ro| ro.as_name() == Some(b"OCMD"));
            typ_is_ocmd || d.dict_get(b"VE").is_some() || d.dict_get(b"OCGs").is_some()
        };
        if let Some((n, _)) = obj.as_ref() {
            if let Some(&cached) = self.oc_visible_cache.read().unwrap().get(&n) {
                return cached;
            }
            let Ok(resolved) = self.get_object(n) else {
                return true;
            };
            let vis = if is_ocmd_dict(&resolved) {
                self.eval_ocmd(&resolved)
            } else {
                self.is_ocg_visible(n)
            };
            let mut cache = self.oc_visible_cache.write().unwrap();
            if cache.len() < 65_536 {
                cache.insert(n, vis);
            }
            return vis;
        }
        if is_ocmd_dict(obj) {
            return self.eval_ocmd(obj);
        }
        true
    }

    #[inline]
    pub fn get_cached_function(&self, obj_num: u32) -> Option<crate::function::PdfFunction> {
        self.fn_cache.read().unwrap().get(&obj_num).cloned()
    }

    pub fn put_cached_function(&self, obj_num: u32, func: crate::function::PdfFunction, bytes: usize) {
        const MAX_FN_CACHE_BYTES: usize = 96 * 1024 * 1024;
        if bytes > MAX_FN_CACHE_BYTES {
            return;
        }
        let mut cache = self.fn_cache.write().unwrap();
        let cur = self.fn_cache_bytes.load(Ordering::Relaxed);
        if cache.len() >= 1024 || cur.saturating_add(bytes) > MAX_FN_CACHE_BYTES {
            cache.clear();
            self.fn_cache_bytes.store(0, Ordering::Relaxed);
        }
        if cache.insert(obj_num, func).is_none() {
            self.fn_cache_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Zero-copy indirect resolution: borrows inline objects directly (0 bytes copied!) and
    /// returns `Arc<PdfObj>` for indirect references (O(1), 0 deep clones of huge `/Resources` dicts!).
    pub fn resolve_arc<'a>(&self, obj: &'a PdfObj) -> Result<ResolvedObj<'a>> {
        if !matches!(obj, PdfObj::Ref(_, _)) {
            return Ok(ResolvedObj::Borrowed(obj));
        }
        let mut cur_arc: Option<Arc<PdfObj>> = None;
        let mut seen = HashSet::new();
        for _ in 0..=MAX_RESOLVE_DEPTH {
            let cur_ref: &PdfObj = match &cur_arc {
                Some(a) => a,
                None => obj,
            };
            if let PdfObj::Ref(n, _) = *cur_ref {
                if !seen.insert(n) {
                    return Err(PdfError::Syntax("circular indirect reference".into()));
                }
                cur_arc = Some(self.get_object_inner(n, &mut seen)?);
            } else {
                return Ok(ResolvedObj::Shared(cur_arc.unwrap()));
            }
        }
        Err(PdfError::Limit("indirect reference depth exceeded".into()))
    }

    fn eval_ocmd(&self, dict: &PdfObj) -> bool {
        // ISO 32000-1 §8.11.2.2 Table 97: if `/VE` (Visibility Expression) is present,
        // it takes precedence over `/OCGs` and `/P`.
        if let Some(ve_raw) = dict.dict_get(b"VE") {
            let mut memo: HashMap<u32, bool> = HashMap::new();
            let mut budget: usize = 65_536;
            if let Some(vis) = self.eval_ve(ve_raw, 0, &mut memo, &mut budget) {
                return vis;
            }
        }
        let policy_obj = dict
            .dict_get(b"P")
            .and_then(|o| self.resolve(o).ok());
        let policy = policy_obj
            .as_ref()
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

    /// Evaluate an ISO 32000-1 §8.11.2.2 Table 97 `/VE` (Visibility Expression) array:
    /// `[/And ...]`, `[/Or ...]`, `[/Not expr]`, with indirect OCG refs or nested `/VE` arrays.
    /// Iterative `/Not` unwinding handles arbitrarily deep unary negation chains (`ocmd_not_65`/`66`+)
    /// in O(1) stack frames while preserving node budget and indirect-object memoization (`ve_ramas`).
    fn eval_ve(
        &self,
        obj: &PdfObj,
        depth: usize,
        memo: &mut HashMap<u32, bool>,
        budget: &mut usize,
    ) -> Option<bool> {
        const MAX_VE_DEPTH: usize = if cfg!(target_arch = "wasm32") { 256 } else { 1024 };
        if depth > MAX_VE_DEPTH || *budget == 0 {
            return None;
        }
        let mut invert = false;
        let mut owned_holder: Option<Arc<PdfObj>>;
        let mut cur: &PdfObj = obj;
        let mut not_refs: Vec<(u32, bool)> = Vec::new();
        let mut seen_not: HashSet<u32> = HashSet::new();

        loop {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;

            if let Some((n, _)) = cur.as_ref() {
                if let Some(&cached) = memo.get(&n) {
                    let res = cached ^ invert;
                    for (rn, inv_at_ref) in not_refs {
                        memo.insert(rn, res ^ inv_at_ref);
                    }
                    return Some(res);
                }
                if !seen_not.insert(n) {
                    return None;
                }
                let Ok(resolved) = self.get_object(n) else {
                    let res = true ^ invert;
                    for (rn, inv_at_ref) in not_refs {
                        memo.insert(rn, res ^ inv_at_ref);
                    }
                    return Some(res);
                };
                if let Some(arr) = resolved.as_array() {
                    let is_not = arr
                        .first()
                        .and_then(|o| self.resolve(o).ok())
                        .map_or(false, |ro| ro.as_name() == Some(b"Not"));
                    if is_not {
                        not_refs.push((n, invert));
                        invert = !invert;
                        if arr.len() >= 2 {
                            owned_holder = Some(resolved);
                            cur = &owned_holder.as_ref().unwrap().as_array().unwrap()[1];
                            continue;
                        } else {
                            let res = true ^ invert;
                            for (rn, inv_at_ref) in not_refs {
                                memo.insert(rn, res ^ inv_at_ref);
                            }
                            return Some(res);
                        }
                    }
                    let inner = self.eval_ve_array(&resolved, depth, memo, budget)?;
                    memo.insert(n, inner);
                    let res = inner ^ invert;
                    for (rn, inv_at_ref) in not_refs {
                        memo.insert(rn, res ^ inv_at_ref);
                    }
                    return Some(res);
                } else {
                    let inner = self.is_ocg_visible(n);
                    memo.insert(n, inner);
                    let res = inner ^ invert;
                    for (rn, inv_at_ref) in not_refs {
                        memo.insert(rn, res ^ inv_at_ref);
                    }
                    return Some(res);
                }
            }

            if let Some(arr) = cur.as_array() {
                let is_not = arr
                    .first()
                    .and_then(|o| self.resolve(o).ok())
                    .map_or(false, |ro| ro.as_name() == Some(b"Not"));
                if is_not {
                    invert = !invert;
                    if let Some(next_arg) = arr.get(1) {
                        cur = next_arg;
                        continue;
                    } else {
                        let res = true ^ invert;
                        for (rn, inv_at_ref) in not_refs {
                            memo.insert(rn, res ^ inv_at_ref);
                        }
                        return Some(res);
                    }
                }
                let inner = self.eval_ve_array(cur, depth, memo, budget)?;
                let res = inner ^ invert;
                for (rn, inv_at_ref) in not_refs {
                    memo.insert(rn, res ^ inv_at_ref);
                }
                return Some(res);
            }

            return None;
        }
    }

    fn eval_ve_array(
        &self,
        arr_obj: &PdfObj,
        depth: usize,
        memo: &mut HashMap<u32, bool>,
        budget: &mut usize,
    ) -> Option<bool> {
        let arr = arr_obj.as_array()?;
        let op_obj = self.resolve(arr.first()?).ok()?;
        let op = op_obj.as_name()?;
        match op {
            b"Not" => {
                if let Some(arg) = arr.get(1) {
                    self.eval_ve(arg, depth + 1, memo, budget).map(|v| !v)
                } else {
                    Some(true)
                }
            }
            b"And" => {
                for item in &arr[1..] {
                    if *budget == 0 {
                        return Some(true);
                    }
                    if let Some(v) = self.eval_ve(item, depth + 1, memo, budget) {
                        if !v {
                            return Some(false);
                        }
                    }
                }
                Some(true)
            }
            b"Or" => {
                for item in &arr[1..] {
                    if *budget == 0 {
                        return Some(true);
                    }
                    if let Some(v) = self.eval_ve(item, depth + 1, memo, budget) {
                        if v {
                            return Some(true);
                        }
                    }
                }
                Some(false)
            }
            _ => None,
        }
    }

    pub fn resolve(&self, obj: &PdfObj) -> Result<PdfObj> {
        let PdfObj::Ref(mut cur_n, _) = *obj else {
            return Ok(obj.clone());
        };
        let mut seen = HashSet::new();
        let mut depth = 0usize;
        loop {
            if depth > MAX_RESOLVE_DEPTH {
                return Err(PdfError::Limit("indirect reference depth exceeded".into()));
            }
            if !seen.insert(cur_n) {
                return Err(PdfError::Syntax("circular indirect reference".into()));
            }
            let got = self.get_object_inner(cur_n, &mut seen)?;
            match &*got {
                PdfObj::Ref(next_n, _) => {
                    cur_n = *next_n;
                    depth += 1;
                }
                other => return Ok(other.clone()),
            }
        }
    }

    pub fn get_object(&self, obj_num: u32) -> Result<Arc<PdfObj>> {
        self.get_object_inner(obj_num, &mut HashSet::new())
    }

    fn lookup_xref_entry(&self, obj_num: u32) -> XRefEntry {
        if let Some(ref fb) = *self.fallback_xref.read().unwrap() {
            let e = fb.get(obj_num);
            if !matches!(e, XRefEntry::Free | XRefEntry::Unset) {
                return e;
            }
        }
        self.xref.get(obj_num)
    }

    fn ensure_fallback_xref(&self) -> bool {
        if self.xref.recovered_by_scan {
            return false;
        }
        if self.fallback_xref.read().unwrap().is_some() {
            return false;
        }
        let mut guard = self.fallback_xref.write().unwrap();
        if guard.is_some() {
            return true;
        }
        let mut fb = XRefTable::new();
        crate::pdf::xref::recover_xref_scan(self.backing.as_slice(), &mut fb);
        *guard = Some(fb);
        self.failed_objs.write().unwrap().clear();
        true
    }

    fn parse_entry_obj(
        &self,
        obj_num: u32,
        entry: XRefEntry,
        seen: &mut HashSet<u32>,
    ) -> Result<PdfObj> {
        match entry {
            XRefEntry::Free | XRefEntry::Unset => Ok(PdfObj::Null),
            XRefEntry::InUse { offset, gen_num: _ } => {
                let off = offset as usize;
                let data = self.backing.as_slice();
                if off >= data.len() {
                    Err(PdfError::Syntax("object offset out of bounds".into()))
                } else {
                    let mut lex = Lexer::new(data, off);
                    lex.parse_indirect_obj(|rn, _rg| {
                        // Indirect stream `/Length` resolves to an integer (cap chain to <= 32 hops).
                        if rn == obj_num || seen.contains(&rn) || seen.len() >= 32 {
                            return None;
                        }
                        let mut sub_seen = seen.clone();
                        sub_seen.insert(obj_num);
                        self.get_object_inner(rn, &mut sub_seen)
                            .ok()
                            .and_then(|obj| self.resolve(&obj).ok())
                            .and_then(|obj| obj.as_i64())
                    })
                    .and_then(|(parsed_num, parsed_gen, mut o)| {
                        if parsed_num != obj_num {
                            return Err(PdfError::Syntax("mismatched indirect object number".into()));
                        }
                        if let Some(sec) = &self.security {
                            sec.decrypt_obj(&mut o, parsed_num, parsed_gen);
                        }
                        Ok(o)
                    })
                }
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
                lex.parse_obj()
            }
        }
    }

    fn get_object_inner(&self, obj_num: u32, seen: &mut HashSet<u32>) -> Result<Arc<PdfObj>> {
        if seen.len() >= MAX_RESOLVE_DEPTH {
            return Err(PdfError::Limit("indirect object resolution depth exceeded".into()));
        }
        if let Some(cached) = self.obj_cache.read().unwrap().get(&obj_num) {
            return Ok(Arc::clone(cached));
        }
        if self.failed_objs.read().unwrap().contains(&obj_num) {
            return Err(PdfError::Syntax("cached invalid object".into()));
        }

        let entry = self.lookup_xref_entry(obj_num);
        let mut parsed_res = self.parse_entry_obj(obj_num, entry, seen);
        if (parsed_res.is_err() || matches!(entry, XRefEntry::Free | XRefEntry::Unset))
            && !self.xref.recovered_by_scan
            && self.fallback_xref.read().unwrap().is_none()
        {
            if parsed_res.is_err() && self.ensure_fallback_xref() {
                let retry_entry = self.lookup_xref_entry(obj_num);
                parsed_res = self.parse_entry_obj(obj_num, retry_entry, seen);
            }
        }
        let obj = match parsed_res {
            Ok(o) => o,
            Err(e) => {
                let mut failed = self.failed_objs.write().unwrap();
                if failed.len() < 65_536 {
                    failed.insert(obj_num);
                }
                return Err(e);
            }
        };

        let arc = Arc::new(obj);
        // Keep object cache bounded by BOTH entry count and estimated heap bytes!
        let est_bytes = estimate_obj_bytes(&arc, 0);
        if est_bytes <= MAX_OBJ_CACHE_BYTES / 4 {
            let mut cache = self.obj_cache.write().unwrap();
            let cur_bytes = self.obj_cache_bytes.load(Ordering::Relaxed);
            if cache.len() > 131_072 || cur_bytes.saturating_add(est_bytes) > MAX_OBJ_CACHE_BYTES {
                cache.clear();
                self.obj_cache_bytes.store(0, Ordering::Relaxed);
            }
            if cache.insert(obj_num, Arc::clone(&arc)).is_none() {
                self.obj_cache_bytes.fetch_add(est_bytes, Ordering::Relaxed);
            }
        }
        Ok(arc)
    }

    fn load_objstm(&self, objstm_num: u32, seen: &mut HashSet<u32>) -> Result<Arc<ObjStmCache>> {
        if let Some(cached) = self.objstm_cache.read().unwrap().get(&objstm_num) {
            let tick = self.objstm_clock.fetch_add(1, Ordering::Relaxed);
            cached.last_used.store(tick, Ordering::Relaxed);
            return Ok(Arc::clone(cached));
        }
        if !seen.insert(objstm_num) {
            return Err(PdfError::Syntax("circular ObjStm reference".into()));
        }
        let mut entry = self.lookup_xref_entry(objstm_num);
        if !matches!(entry, XRefEntry::InUse { .. }) && self.ensure_fallback_xref() {
            entry = self.lookup_xref_entry(objstm_num);
        }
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
        let resolve_objstm_i64 = |obj_opt: Option<&PdfObj>| -> Option<i64> {
            let o = obj_opt?;
            if let Some(i) = o.as_i64() {
                return Some(i);
            }
            if let Some((rn, _)) = o.as_ref() {
                if rn != objstm_num && !seen.contains(&rn) && seen.len() < MAX_RESOLVE_DEPTH {
                    let mut sub_seen = seen.clone();
                    return self
                        .get_object_inner(rn, &mut sub_seen)
                        .ok()
                        .and_then(|ro| ro.as_i64());
                }
            }
            None
        };
        let n_objs = resolve_objstm_i64(dict_get(&st.dict, b"N"))
            .unwrap_or(0)
            .clamp(0, 1_000_000) as usize;
        let first = resolve_objstm_i64(dict_get(&st.dict, b"First"))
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

        let stm_bytes = decoded.len().saturating_add(offsets.len().saturating_mul(16));
        let tick = self.objstm_clock.fetch_add(1, Ordering::Relaxed);
        let arc = Arc::new(ObjStmCache {
            data: decoded,
            offsets,
            est_bytes: stm_bytes,
            last_used: AtomicU64::new(tick),
        });
        if stm_bytes <= MAX_OBJSTM_CACHE_BYTES {
            let mut cache = self.objstm_cache.write().unwrap();
            let cur_bytes = self.objstm_cache_bytes.load(Ordering::Relaxed);
            if cache.len() >= 65_536 || cur_bytes.saturating_add(stm_bytes) > MAX_OBJSTM_CACHE_BYTES
            {
                // True LRU partial eviction (~25% oldest entries or enough to make room),
                // preserving hot `/Pages` tree spine ObjStms so deep random page seeks never thrash!
                let mut entries: Vec<(u32, u64, usize)> = cache
                    .iter()
                    .map(|(&k, v)| (k, v.last_used.load(Ordering::Relaxed), v.est_bytes))
                    .collect();
                entries.sort_unstable_by_key(|e| e.1);
                let target_bytes = (MAX_OBJSTM_CACHE_BYTES * 3 / 4).saturating_sub(stm_bytes);
                let target_len = 49_152usize;
                let mut bytes_now = cur_bytes;
                for (k, _, sz) in entries {
                    if cache.len() <= target_len && bytes_now <= target_bytes {
                        break;
                    }
                    if cache.remove(&k).is_some() {
                        bytes_now = bytes_now.saturating_sub(sz);
                    }
                }
                self.objstm_cache_bytes.store(bytes_now, Ordering::Relaxed);
            }
            if cache.insert(objstm_num, Arc::clone(&arc)).is_none() {
                self.objstm_cache_bytes.fetch_add(stm_bytes, Ordering::Relaxed);
            }
        }
        Ok(arc)
    }

    /// Resolve indirect `/CF`, `/StdCF` (and any other named crypt filters), `/StmF`, `/StrF`,
    /// `/O`, `/U`, `/OE`, `/UE` inside `/Encrypt` so `SecurityHandler::from_encrypt_dict` works
    /// even when AES `/CF` dictionaries are stored as indirect objects (ISO 32000-1 §7.6.5).
    fn resolve_encrypt_dict(&self, enc: &PdfObj) -> PdfObj {
        let Some(entries) = enc.as_dict() else {
            return enc.clone();
        };
        let mut out = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            let resolved_v = if k == b"CF" {
                match self.resolve(v) {
                    Ok(PdfObj::Dict(cf_entries)) => {
                        let mut cf_out = Vec::with_capacity(cf_entries.len());
                        for (ck, cv) in cf_entries {
                            let resolved_cf = match self.resolve(&cv) {
                                Ok(PdfObj::Dict(sub_entries)) => {
                                    let mut sub_out = Vec::with_capacity(sub_entries.len());
                                    for (sk, sv) in sub_entries {
                                        let rsv = self.resolve(&sv).unwrap_or(sv);
                                        sub_out.push((sk, rsv));
                                    }
                                    PdfObj::Dict(PdfDict::new(sub_out))
                                }
                                Ok(other) => other,
                                Err(_) => cv,
                            };
                            cf_out.push((ck, resolved_cf));
                        }
                        PdfObj::Dict(PdfDict::new(cf_out))
                    }
                    Ok(other) => other,
                    Err(_) => v.clone(),
                }
            } else if matches!(v, PdfObj::Ref(_, _)) {
                self.resolve(v).unwrap_or_else(|_| v.clone())
            } else {
                v.clone()
            };
            out.push((k.clone(), resolved_v));
        }
        PdfObj::Dict(PdfDict::new(out))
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
        let preload_budget = AtomicUsize::new(0);

        let mut results: Vec<Vec<(u32, Arc<ObjStmCache>, usize)>> = vec![Vec::new(); n_threads];
        std::thread::scope(|scope| {
            for (tid, out_vec) in results.iter_mut().enumerate() {
                let start = tid * chunk_sz;
                let end = (start + chunk_sz).min(ids.len());
                if start >= end {
                    continue;
                }
                let slice = &ids[start..end];
                let xref = &self.xref;
                let budget_ref = &preload_budget;
                let _ = std::thread::Builder::new()
                    .name("solstice-obj".into())
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                    for &objstm_num in slice {
                        let used = budget_ref.load(Ordering::Relaxed);
                        if used >= MAX_PRELOAD_OBJSTM_BYTES {
                            break;
                        }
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
                        // If `/N` or `/First` is an indirect reference (`R2-ALTO-05`), defer to lazy `load_objstm`
                        if matches!(dict_get(&st.dict, b"N"), Some(PdfObj::Ref(_, _)))
                            || matches!(dict_get(&st.dict, b"First"), Some(PdfObj::Ref(_, _)))
                        {
                            continue;
                        }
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
                        let remaining = MAX_PRELOAD_OBJSTM_BYTES
                            .saturating_sub(budget_ref.load(Ordering::Relaxed))
                            .min(64 * 1024 * 1024);
                        if remaining == 0 {
                            break;
                        }
                        let Ok(decoded) = filter::decode_filters(
                            raw_s,
                            dict_get(&st.dict, b"Filter"),
                            dict_get(&st.dict, b"DecodeParms"),
                            remaining,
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
                        let stm_bytes = decoded.len().saturating_add(offsets.len().saturating_mul(16));
                        let prev = budget_ref.fetch_add(stm_bytes, Ordering::Relaxed);
                        if prev.saturating_add(stm_bytes) > MAX_PRELOAD_OBJSTM_BYTES {
                            break;
                        }
                        out_vec.push((
                            objstm_num,
                            Arc::new(ObjStmCache {
                                data: decoded,
                                offsets,
                                est_bytes: stm_bytes,
                                last_used: AtomicU64::new(1),
                            }),
                            stm_bytes,
                        ));
                    }
                });
            }
        });

        let mut cache = self.objstm_cache.write().unwrap();
        for vec in results {
            for (k, v, sz) in vec {
                let cur = self.objstm_cache_bytes.load(Ordering::Relaxed);
                if cache.len() >= 65_536 || cur.saturating_add(sz) > MAX_OBJSTM_CACHE_BYTES {
                    break;
                }
                if cache.insert(k, v).is_none() {
                    self.objstm_cache_bytes.fetch_add(sz, Ordering::Relaxed);
                }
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

    /// Determine the effective CryptMethod for `st`, honoring explicit `/Filter /Crypt` (`A2-MEDIO-22`).
    fn effective_stream_crypt_method(&self, st: &PdfStream, sec: &SecurityHandler) -> CryptMethod {
        if sec.encrypt_obj_num == Some(st.obj_num) {
            return CryptMethod::None;
        }
        // Check if first filter is `/Crypt` (with optional `/DecodeParms << /Name ... >>`)
        if let Some(f_raw) = dict_get(&st.dict, b"Filter") {
            if let Ok(f_obj) = self.resolve(f_raw) {
                let first_is_crypt = match &f_obj {
                    PdfObj::Name(n) => n == b"Crypt",
                    PdfObj::Array(a) => a
                        .first()
                        .and_then(|x| self.resolve(x).ok())
                        .and_then(|x| x.as_name().map(|n| n == b"Crypt"))
                        .unwrap_or(false),
                    _ => false,
                };
                if first_is_crypt {
                    let cf_name: Vec<u8> = dict_get(&st.dict, b"DecodeParms")
                        .and_then(|p| self.resolve(p).ok())
                        .and_then(|p| match p {
                            PdfObj::Dict(_) => Some(p),
                            PdfObj::Array(a) => a.first().and_then(|x| self.resolve(x).ok()),
                            _ => None,
                        })
                        .and_then(|d| d.dict_get(b"Name").cloned())
                        .and_then(|n| self.resolve(&n).ok())
                        .and_then(|n| n.as_name().map(|s| s.to_vec()))
                        .unwrap_or_else(|| b"Identity".to_vec());
                    return sec
                        .cf_methods
                        .get(&cf_name)
                        .copied()
                        .unwrap_or(CryptMethod::None);
                }
            }
        }
        sec.stream_method
    }

    /// Decrypt and decode a PDF stream with explicit output cap.
    pub fn stream_decrypted_bytes(&self, st: &PdfStream) -> Vec<u8> {
        let raw = self.stream_raw_bytes(st);
        if let Some(sec) = &self.security {
            let m = self.effective_stream_crypt_method(st, sec);
            if m != CryptMethod::None {
                return sec.decrypt_bytes(raw, st.obj_num, st.gen_num, m);
            }
        }
        raw.to_vec()
    }

    pub fn decode_stream(&self, st: &PdfStream, max_out: usize) -> Result<Vec<u8>> {
        let mut ancestors = [0u32; 8];
        self.decode_stream_inner(st, max_out, &mut ancestors, 0)
    }

    fn decode_stream_inner(
        &self,
        st: &PdfStream,
        max_out: usize,
        ancestors: &mut [u32; 8],
        depth: usize,
    ) -> Result<Vec<u8>> {
        if depth >= 4 {
            return Err(PdfError::Limit("stream decode recursion depth exceeded".into()));
        }
        if st.obj_num != 0 && ancestors[..depth].contains(&st.obj_num) {
            return Err(PdfError::Limit("cyclic stream decode reference".into()));
        }
        ancestors[depth] = st.obj_num;

        let raw = self.stream_raw_bytes(st);
        let decrypted_owned;
        let payload: &[u8] = if let Some(sec) = &self.security {
            let m = self.effective_stream_crypt_method(st, sec);
            if m != CryptMethod::None {
                decrypted_owned = sec.decrypt_bytes(raw, st.obj_num, st.gen_num, m);
                &decrypted_owned
            } else {
                raw
            }
        } else {
            raw
        };

        let filter_obj = match dict_get(&st.dict, b"Filter") {
            Some(f) => {
                let mut resolved = self.resolve(f)?;
                if let PdfObj::Array(ref mut arr) = resolved {
                    for item in arr.iter_mut() {
                        if matches!(item, PdfObj::Ref(_, _)) {
                            *item = self.resolve(item)?;
                        }
                    }
                }
                Some(resolved)
            }
            None => None,
        };
        let mut parms_obj = match dict_get(&st.dict, b"DecodeParms") {
            Some(p) => Some(self.resolve(p)?),
            None => None,
        };

        // Resolve indirect `/JBIG2Globals` stream inside `/DecodeParms` (dict or array of dicts)
        if let Some(ref mut po) = parms_obj {
            self.resolve_jbig2_globals_in_parms(po, ancestors, depth + 1, 0);
        }

        filter::decode_filters(payload, filter_obj.as_ref(), parms_obj.as_ref(), max_out)
    }

    fn resolve_jbig2_globals_in_parms(
        &self,
        po: &mut PdfObj,
        ancestors: &mut [u32; 8],
        stream_depth: usize,
        arr_depth: usize,
    ) {
        if stream_depth >= 4 || arr_depth >= 8 {
            return;
        }
        match po {
            PdfObj::Dict(dict) => {
                // Also resolve scalar indirect references inside `/DecodeParms` (`R2-ALTO-06`:
                // `/Predictor`, `/Colors`, `/BitsPerComponent`, `/Columns`, `/EarlyChange`, `/K`, `/Rows`, etc.)
                for (k, v) in dict.entries.iter_mut() {
                    if k.as_slice() != b"JBIG2Globals" && matches!(v, PdfObj::Ref(_, _)) {
                        if let Ok(rv) = self.resolve(v) {
                            *v = rv;
                        }
                    }
                }
                if let Some(glob_ref) = dict.get(b"JBIG2Globals").cloned() {
                    if let Ok(PdfObj::Stream(gst)) = self.resolve(&glob_ref) {
                        if let Ok(gbytes) =
                            self.decode_stream_inner(&gst, 64 * 1024 * 1024, ancestors, stream_depth)
                        {
                            dict.push(b"__JBIG2GlobalsBytes".to_vec(), PdfObj::Str(gbytes));
                        }
                    }
                }
            }
            PdfObj::Array(arr) => {
                for item in arr.iter_mut() {
                    if let Ok(mut resolved) = self.resolve(item) {
                        self.resolve_jbig2_globals_in_parms(
                            &mut resolved,
                            ancestors,
                            stream_depth,
                            arr_depth + 1,
                        );
                        *item = resolved;
                    }
                }
            }
            _ => {}
        }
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
        let cur_obj = self.get_object(cur_num)?;

        let mut inherited_media: Option<[f64; 4]> = None;
        let mut inherited_crop: Option<[f64; 4]> = None;
        let mut inherited_rotate: i32 = 0;
        let mut inherited_resources: Option<PdfObj> = None;

        let mut visited = HashSet::new();
        visited.insert(cur_num);

        // Zero-allocation raw-byte page-tree fast descent for deep trees (`step >= 64`, e.g. `infinito`'s 1M-node chain!).
        // Avoids allocating 1M heap `PdfObj`s & churning `obj_cache` while honoring inheritance, cycles, & arbitrary PDF syntax.
        let mut fast_mode = false;
        let mut objstm_snapshot: Option<HashMap<u32, Arc<ObjStmCache>>> = None;
        let mut visited_bits: Vec<u64> = Vec::new();
        let mut cur_loaded: Option<Arc<PdfObj>> = Some(cur_obj);

        for step in 0..MAX_PAGE_TREE_STEPS {
            if step == 64 && self.security.is_none() {
                self.preload_objstms_parallel();
                objstm_snapshot = Some(self.objstm_cache.read().unwrap().clone());
                visited_bits = vec![0u64; (self.xref.dense_len() + 63) / 64];
                for &v in &visited {
                    let u = v as usize;
                    if u < visited_bits.len() * 64 {
                        visited_bits[u >> 6] |= 1u64 << (u & 63);
                    }
                }
                fast_mode = true;
            }

            // Fast zero-alloc step when inside deep unencrypted page tree
            if fast_mode && cur_loaded.is_none() {
                if let Some(ref snap) = objstm_snapshot {
                    if let Some(node) = self.fast_peek_pages_node(cur_num, snap) {
                        if !node.is_page && !node.has_inherited && node.kids_len > 0 {
                            let mut descended = false;
                            for ki in 0..node.kids_len {
                                let kid_num = node.kids[ki];
                                // Fast bitset cycle check
                                let ku = kid_num as usize;
                                if ku < visited_bits.len() * 64 {
                                    let mask = 1u64 << (ku & 63);
                                    if (visited_bits[ku >> 6] & mask) != 0 {
                                        return Err(PdfError::Syntax("cycle in page tree".into()));
                                    }
                                    visited_bits[ku >> 6] |= mask;
                                } else if !visited.insert(kid_num) {
                                    return Err(PdfError::Syntax("cycle in page tree".into()));
                                }
                                if let Some(knode) = self.fast_peek_pages_node(kid_num, snap) {
                                    let kid_count = if knode.is_page {
                                        1usize
                                    } else {
                                        knode.count.unwrap_or(0)
                                    };
                                    if remaining < kid_count {
                                        cur_num = kid_num;
                                        // If kid is a leaf or has inherited attrs, materialize it on next step
                                        if knode.is_page || knode.has_inherited || knode.kids_len == 0 {
                                            cur_loaded = Some(self.get_object(kid_num)?);
                                        }
                                        descended = true;
                                        break;
                                    } else {
                                        remaining -= kid_count;
                                    }
                                } else {
                                    // Fallback to full PdfObj for this kid
                                    let kid_obj = self.get_object(kid_num)?;
                                    let kid_type = kid_obj.dict_get(b"Type").and_then(|o| o.as_name());
                                    let kid_count: usize = if kid_type == Some(b"Page") {
                                        1
                                    } else {
                                        let c = kid_obj
                                            .dict_get(b"Count")
                                            .and_then(|o| self.resolve_i64(o))
                                            .unwrap_or(0)
                                            .max(0) as usize;
                                        if c > 0 { c } else { self.count_pages_structural(&kid_obj, kid_num) }
                                    };
                                    if remaining < kid_count {
                                        cur_num = kid_num;
                                        cur_loaded = Some(kid_obj);
                                        descended = true;
                                        break;
                                    } else {
                                        remaining -= kid_count;
                                    }
                                }
                            }
                            if descended {
                                continue;
                            }
                            return Err(PdfError::Syntax("page not found in page tree".into()));
                        }
                    }
                }
                cur_loaded = Some(self.get_object(cur_num)?);
            }

            let Some(cur_obj) = cur_loaded.take() else {
                return Err(PdfError::Syntax("missing page tree node".into()));
            };
            if let Some(mb) = self.read_box(&cur_obj, b"MediaBox") {
                inherited_media = Some(mb);
            }
            if let Some(cb) = self.read_box(&cur_obj, b"CropBox") {
                inherited_crop = Some(cb);
            }
            if let Some(rot) = cur_obj.dict_get(b"Rotate").and_then(|o| self.resolve_i64(o)) {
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
                    .and_then(|o| self.resolve_f64(o))
                    .filter(|&u| u > 0.0)
                    .unwrap_or(1.0);
                let resources = match inherited_resources {
                    Some(r) => self.resolve(&r).unwrap_or_else(|_| PdfObj::Dict(PdfDict::empty())),
                    None => PdfObj::Dict(PdfDict::empty()),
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
                if fast_mode {
                    let ku = kid_num as usize;
                    if ku < visited_bits.len() * 64 {
                        let mask = 1u64 << (ku & 63);
                        if (visited_bits[ku >> 6] & mask) != 0 {
                            return Err(PdfError::Syntax("cycle in page tree".into()));
                        }
                        visited_bits[ku >> 6] |= mask;
                    } else if !visited.insert(kid_num) {
                        return Err(PdfError::Syntax("cycle in page tree".into()));
                    }
                } else if !visited.insert(kid_num) {
                    return Err(PdfError::Syntax("cycle in page tree".into()));
                }
                let kid_obj = self.get_object(kid_num)?;
                let kid_type = kid_obj.dict_get(b"Type").and_then(|o| o.as_name());
                let kid_count: usize = if kid_type == Some(b"Page") {
                    1
                } else {
                    let c = kid_obj
                        .dict_get(b"Count")
                        .and_then(|o| self.resolve_i64(o))
                        .unwrap_or(0)
                        .max(0) as usize;
                    if c > 0 { c } else { self.count_pages_structural(&kid_obj, kid_num) }
                };

                if remaining < kid_count {
                    cur_num = kid_num;
                    cur_loaded = if fast_mode && kid_type != Some(b"Page") {
                        None
                    } else {
                        Some(kid_obj)
                    };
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

    /// Structural cycle-safe fallback leaf counter when an intermediate `/Pages` node omits `/Count`
    /// or declares `/Count 0` (`R2-ALTO-01` & `A2-MEDIO-25`).
    fn count_pages_structural(&self, root: &PdfObj, root_num: u32) -> usize {
        let mut stack: Vec<PdfObj> = vec![root.clone()];
        let mut seen: HashSet<u32> = HashSet::new();
        if root_num != 0 {
            seen.insert(root_num);
        }
        let mut leaves = 0usize;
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
                if let Ok(PdfObj::Array(arr)) = self.resolve(kids_raw) {
                    for kid in arr {
                        if let Some((kn, _)) = kid.as_ref() {
                            if !seen.insert(kn) {
                                continue;
                            }
                            if let Ok(ko) = self.get_object(kn) {
                                stack.push((*ko).clone());
                            }
                        } else {
                            stack.push(kid);
                        }
                    }
                }
            }
        }
        leaves
    }

    /// Read all content streams of a page into a single buffer (separated by spaces so tokens
    /// across stream boundaries never fuse, immune to `contenidos_pegados` and `contenidos_miles`).
    /// Return page content stream parts without copying giant streams (> 16 MB) when each preceding
    /// part terminates cleanly on whitespace after a top-level operator (saves 541 MB copy on `abismo`!).
    /// Resolve `/Contents` into its ordered list of `PdfStream`s (without decompressing yet).
    /// Strips extraneous non-decoding keys from bloated stream dicts (`> 16` entries) to avoid
    /// multi-GB deep-copy amplification when `/Contents` repeats the same stream thousands of times.
    pub fn page_content_streams(&self, page: &PageInfo) -> Result<Vec<PdfStream>> {
        let Some(contents_raw) = page.dict.dict_get(b"Contents") else {
            return Ok(Vec::new());
        };
        let contents = self.resolve_arc(contents_raw)?;
        let slim_stream = |st: &PdfStream| -> PdfStream {
            if st.dict.len() <= 16 {
                return st.clone();
            }
            let mut slim = Vec::with_capacity(4);
            for key in [b"Filter".as_slice(), b"DecodeParms".as_slice(), b"Length".as_slice()] {
                if let Some(v) = dict_get(&st.dict, key) {
                    slim.push((key.to_vec(), v.clone()));
                }
            }
            PdfStream {
                dict: slim,
                data_offset: st.data_offset,
                data_len: st.data_len,
                obj_num: st.obj_num,
                gen_num: st.gen_num,
            }
        };
        match &*contents {
            PdfObj::Stream(st) => Ok(vec![slim_stream(st)]),
            PdfObj::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len().min(65_536));
                for item in arr {
                    if let Ok(resolved) = self.resolve_arc(item) {
                        if let Some(st) = resolved.as_stream() {
                            out.push(slim_stream(st));
                        }
                    }
                }
                Ok(out)
            }
            _ => Ok(Vec::new()),
        }
    }

    /// If `st` is an unencrypted plain `/FlateDecode` stream with >= 16 MB compressed bytes and no
    /// predictor, returns its raw compressed slice for bounded-RAM wave-pipelined decompression.
    /// Classify whether a stream's `/Filter` is plain `/FlateDecode` or an ASCII wrapper
    /// (`[/ASCII85Decode /FlateDecode]` / `[/ASCIIHexDecode /FlateDecode]`).
    fn flate_wrapper_kind(&self, st: &PdfStream) -> Option<u8> {
        // 0 = plain FlateDecode, 1 = [ASCII85Decode, FlateDecode], 2 = [ASCIIHexDecode, FlateDecode]
        let filter_obj = dict_get(&st.dict, b"Filter").and_then(|f| self.resolve(f).ok())?;
        match filter_obj {
            PdfObj::Name(n) if n == b"FlateDecode" || n == b"Fl" => Some(0),
            PdfObj::Array(a) => {
                let mut names: Vec<Vec<u8>> = Vec::with_capacity(a.len());
                for item in &a {
                    if let Ok(ro) = self.resolve_arc(item) {
                        if let Some(nm) = ro.as_name() {
                            names.push(nm.to_vec());
                        }
                    }
                }
                match names.as_slice() {
                    [f] if f == b"FlateDecode" || f == b"Fl" => Some(0),
                    [a0, f]
                        if (a0 == b"ASCII85Decode" || a0 == b"A85")
                            && (f == b"FlateDecode" || f == b"Fl") =>
                    {
                        Some(1)
                    }
                    [a0, f]
                        if (a0 == b"ASCIIHexDecode" || a0 == b"AHx")
                            && (f == b"FlateDecode" || f == b"Fl") =>
                    {
                        Some(2)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Return the zlib/Flate payload for a stream whose filter is `/FlateDecode` or
    /// `[/ASCII85Decode|/ASCIIHexDecode /FlateDecode]` (decrypting if needed).
    /// Borrows zero-copy for unencrypted plain `/FlateDecode`!
    pub fn stream_flate_payload<'a>(&'a self, st: &PdfStream) -> Option<Cow<'a, [u8]>> {
        let kind = self.flate_wrapper_kind(st)?;
        let encrypted = self.security.as_ref().map_or(false, |sec| {
            sec.stream_method != CryptMethod::None && sec.encrypt_obj_num != Some(st.obj_num)
        });
        let dec: Cow<'a, [u8]> = if encrypted {
            Cow::Owned(self.stream_decrypted_bytes(st))
        } else {
            Cow::Borrowed(self.stream_raw_bytes(st))
        };
        match kind {
            0 => Some(dec),
            1 => filter::ascii::decode_ascii85(&dec, 256 * 1024 * 1024)
                .ok()
                .map(Cow::Owned),
            2 => filter::ascii::decode_ascii_hex(&dec, 256 * 1024 * 1024)
                .ok()
                .map(Cow::Owned),
            _ => None,
        }
    }

    /// Return the zlib payload for a large (`/FlateDecode` or `[/ASCII85Decode /FlateDecode]`,
    /// no predictor, unencrypted) stream eligible for bounded-RAM pooled wave decompression!
    pub fn giant_flate_payload<'a>(&'a self, st: &PdfStream) -> Option<Cow<'a, [u8]>> {
        let encrypted = self.security.as_ref().map_or(false, |sec| {
            sec.stream_method != CryptMethod::None && sec.encrypt_obj_num != Some(st.obj_num)
        });
        if encrypted {
            return None;
        }
        let raw = self.stream_raw_bytes(st);
        if raw.len() < 1024 * 1024 {
            return None;
        }
        let kind = self.flate_wrapper_kind(st)?;
        let has_predictor = dict_get(&st.dict, b"DecodeParms")
            .and_then(|p| self.resolve(p).ok())
            .map(|po| match po {
                PdfObj::Dict(ref d) => {
                    dict_get(d, b"Predictor").and_then(|v| v.as_i64()).unwrap_or(1) > 1
                }
                PdfObj::Array(ref a) => a.iter().any(|it| {
                    self.resolve(it)
                        .ok()
                        .and_then(|o| o.dict_get(b"Predictor").and_then(|v| v.as_i64()))
                        .unwrap_or(1)
                        > 1
                }),
                _ => false,
            })
            .unwrap_or(false);
        if has_predictor {
            return None;
        }
        match kind {
            0 => Some(Cow::Borrowed(raw)),
            1 => filter::ascii::decode_ascii85(raw, 256 * 1024 * 1024)
                .ok()
                .map(Cow::Owned),
            2 => filter::ascii::decode_ascii_hex(raw, 256 * 1024 * 1024)
                .ok()
                .map(Cow::Owned),
            _ => None,
        }
    }

    /// Decode a stream directly into zero-copy chunks for giant `/FlateDecode` (or
    /// `[/ASCII85Decode|/ASCIIHexDecode /FlateDecode]`) streams, avoiding a contiguous
    /// multi-hundred-MB allocation + memcpy + double-free!
    pub fn decode_stream_chunks(&self, st: &PdfStream, max_out: usize) -> Result<Vec<Vec<u8>>> {
        let encrypted = self.security.as_ref().map_or(false, |sec| {
            sec.stream_method != CryptMethod::None && sec.encrypt_obj_num != Some(st.obj_num)
        });
        let raw = self.stream_raw_bytes(st);
        if !encrypted && raw.len() >= 262_144 {
            if let Some(kind) = self.flate_wrapper_kind(st) {
                let has_predictor = dict_get(&st.dict, b"DecodeParms")
                    .and_then(|p| self.resolve(p).ok())
                    .map(|po| match po {
                        PdfObj::Dict(ref d) => {
                            dict_get(d, b"Predictor").and_then(|v| v.as_i64()).unwrap_or(1) > 1
                        }
                        PdfObj::Array(ref a) => a.iter().any(|it| {
                            self.resolve(it)
                                .ok()
                                .and_then(|o| o.dict_get(b"Predictor").and_then(|v| v.as_i64()))
                                .unwrap_or(1)
                                > 1
                        }),
                        _ => false,
                    })
                    .unwrap_or(false);
                if !has_predictor {
                    let payload: Cow<'_, [u8]> = match kind {
                        0 => Cow::Borrowed(raw),
                        1 => Cow::Owned(filter::ascii::decode_ascii85(
                            raw,
                            max_out.min(256 * 1024 * 1024),
                        )?),
                        _ => Cow::Owned(filter::ascii::decode_ascii_hex(
                            raw,
                            max_out.min(256 * 1024 * 1024),
                        )?),
                    };
                    return filter::flate::inflate_zlib_chunks(&payload, max_out);
                }
            }
        }
        let v = self.decode_stream(st, max_out)?;
        Ok(if v.is_empty() { Vec::new() } else { vec![v] })
    }

    /// Return page content streams as zero-copy chunks when total size >= 4 MB,
    /// eliminating 515 MB contiguous copies on giant maps (`abismo`, `helipuerto`).
    pub fn read_page_content_chunks(&self, page: &PageInfo, max_total: usize) -> Result<Vec<Vec<u8>>> {
        let Some(contents_raw) = page.dict.dict_get(b"Contents") else {
            return Ok(Vec::new());
        };
        let contents = self.resolve(contents_raw)?;
        match contents {
            PdfObj::Stream(st) => match self.decode_stream_chunks(&st, max_total) {
                Ok(chunks) => Ok(chunks),
                Err(e @ PdfError::Limit(_)) => Err(e),
                Err(_) => Ok(Vec::new()),
            },
            PdfObj::Array(arr) => {
                const COALESCE_LIMIT: usize = 2 * 1024 * 1024;
                let mut all_chunks: Vec<Vec<u8>> = Vec::with_capacity(arr.len().min(64));
                let mut total_len = 0usize;
                for item in arr {
                    let resolved = self.resolve(&item)?;
                    if let PdfObj::Stream(st) = resolved {
                        let rem = max_total.saturating_sub(total_len);
                        if rem == 0 {
                            return Err(PdfError::Limit("page contents size limit exceeded".into()));
                        }
                        let mut cks = match self.decode_stream_chunks(&st, rem) {
                            Ok(c) => c,
                            Err(e @ PdfError::Limit(_)) => return Err(e),
                            Err(_) => continue,
                        };
                        if !cks.is_empty() {
                            for c in &cks {
                                total_len += c.len();
                            }
                            // Separate consecutive /Contents streams with `\n` so tokens never fuse (`contenidos_pegados`)
                            if let Some(last) = cks.last_mut() {
                                last.push(b'\n');
                                total_len += 1;
                            }
                            for ck in cks {
                                if let Some(prev) = all_chunks.last_mut() {
                                    if prev.len() + ck.len() <= COALESCE_LIMIT {
                                        prev.extend_from_slice(&ck);
                                        continue;
                                    }
                                }
                                all_chunks.push(ck);
                            }
                        }
                    }
                }
                if all_chunks.len() <= 1 {
                    return Ok(all_chunks);
                }
                // Small/normal pages: merge into 1 contiguous buffer (zero overhead on `pergamino` & real PDFs)
                if total_len < 4 * 1024 * 1024 {
                    let mut out = Vec::with_capacity(total_len);
                    for c in all_chunks {
                        out.extend_from_slice(&c);
                    }
                    return Ok(vec![out]);
                }
                Ok(all_chunks)
            }
            _ => Ok(Vec::new()),
        }
    }

    pub fn read_page_content_parts(&self, page: &PageInfo, max_total: usize) -> Result<Vec<Vec<u8>>> {
        let Some(contents_raw) = page.dict.dict_get(b"Contents") else {
            return Ok(Vec::new());
        };
        let contents = self.resolve(contents_raw)?;
        match contents {
            PdfObj::Stream(st) => match self.decode_stream(&st, max_total) {
                Ok(data) if !data.is_empty() => Ok(vec![data]),
                Ok(_) => Ok(Vec::new()),
                Err(e @ PdfError::Limit(_)) => Err(e),
                Err(_) => Ok(Vec::new()),
            },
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
                        let chunk = match self.decode_stream(&st, rem) {
                            Ok(c) => c,
                            Err(e @ PdfError::Limit(_)) => return Err(e),
                            Err(_) => continue,
                        };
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
                    return Ok(parts.pop().unwrap_or_default());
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

    fn fast_peek_pages_node(
        &self,
        obj_num: u32,
        objstms: &HashMap<u32, Arc<ObjStmCache>>,
    ) -> Option<FastPageNode> {
        let slice: &[u8] = match self.xref.get(obj_num) {
            XRefEntry::Compressed { objstm, index } => {
                let stm = objstms.get(&objstm)?;
                let idx = index as usize;
                let off = if idx < stm.offsets.len() && stm.offsets[idx].0 == obj_num {
                    stm.offsets[idx].1
                } else {
                    stm.offsets.iter().find(|&&(n, _)| n == obj_num)?.1
                };
                if off >= stm.data.len() {
                    return None;
                }
                &stm.data[off..]
            }
            XRefEntry::InUse { offset, .. } => {
                let data = self.backing.as_slice();
                let off = offset as usize;
                if off >= data.len() {
                    return None;
                }
                // Advance past `N G obj`
                let sub = &data[off..data.len().min(off + 1024)];
                let p = sub.windows(3).position(|w| w == b"obj")?;
                &data[off + p + 3..]
            }
            XRefEntry::Free | XRefEntry::Unset => return None,
        };
        scan_pages_dict_raw(slice)
    }

    pub fn resolve_i64(&self, obj: &PdfObj) -> Option<i64> {
        match obj {
            PdfObj::Ref(_, _) => self.resolve_arc(obj).ok()?.as_i64(),
            other => other.as_i64(),
        }
    }

    pub fn resolve_f64(&self, obj: &PdfObj) -> Option<f64> {
        match obj {
            PdfObj::Ref(_, _) => self.resolve_arc(obj).ok()?.as_f64(),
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

struct FastPageNode {
    is_page: bool,
    has_inherited: bool,
    count: Option<usize>,
    kids: [u32; 8],
    kids_len: usize,
}

/// Ultra-fast zero-allocation scanner for `/Page` / `/Pages` dictionaries in deep page trees.
/// Returns `None` on any unusual syntax (indirect `/Kids`, nested dicts, >8 kids, comments)
/// so the caller cleanly falls back to the full `Lexer` / `PdfObj` parser.
#[inline]
fn scan_pages_dict_raw(data: &[u8]) -> Option<FastPageNode> {
    let mut i = 0usize;
    let len = data.len();
    while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
        i += 1;
    }
    if i + 2 > len || data[i] != b'<' || data[i + 1] != b'<' {
        return None;
    }
    i += 2;

    let mut node = FastPageNode {
        is_page: false,
        has_inherited: false,
        count: None,
        kids: [0; 8],
        kids_len: 0,
    };
    let mut saw_type = false;

    while i < len {
        while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
            i += 1;
        }
        if i >= len {
            return None;
        }
        if i + 1 < len && data[i] == b'>' && data[i + 1] == b'>' {
            return if saw_type { Some(node) } else { None };
        }
        if data[i] != b'/' {
            return None;
        }
        i += 1;
        let ks = i;
        while i < len && !matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00 | b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'%') {
            i += 1;
        }
        let mut key_buf = [0u8; 32];
        let key = decode_raw_name(&data[ks..i], &mut key_buf)?;
        while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
            i += 1;
        }
        if i >= len {
            return None;
        }
        match key {
            b"Type" => {
                if data[i] != b'/' {
                    return None;
                }
                i += 1;
                let vs = i;
                while i < len && !matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00 | b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'%') {
                    i += 1;
                }
                let mut val_buf = [0u8; 32];
                let val = decode_raw_name(&data[vs..i], &mut val_buf)?;
                if val == b"Page" {
                    node.is_page = true;
                    saw_type = true;
                } else if val == b"Pages" {
                    node.is_page = false;
                    saw_type = true;
                } else {
                    return None;
                }
            }
            b"Count" => {
                let mut v = 0usize;
                let mut any = false;
                while i < len && data[i].is_ascii_digit() {
                    v = v.saturating_mul(10).saturating_add((data[i] - b'0') as usize);
                    i += 1;
                    any = true;
                }
                if !any {
                    return None;
                }
                node.count = Some(v);
            }
            b"Kids" => {
                if data[i] != b'[' {
                    return None;
                }
                i += 1;
                loop {
                    while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
                        i += 1;
                    }
                    if i >= len {
                        return None;
                    }
                    if data[i] == b']' {
                        i += 1;
                        break;
                    }
                    // Parse `N G R`
                    let mut n = 0u32;
                    let mut any = false;
                    while i < len && data[i].is_ascii_digit() {
                        n = n.saturating_mul(10).saturating_add((data[i] - b'0') as u32);
                        i += 1;
                        any = true;
                    }
                    if !any {
                        return None;
                    }
                    while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
                        i += 1;
                    }
                    while i < len && data[i].is_ascii_digit() {
                        i += 1;
                    }
                    while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
                        i += 1;
                    }
                    if i >= len || data[i] != b'R' {
                        return None;
                    }
                    i += 1;
                    if node.kids_len >= node.kids.len() {
                        return None;
                    }
                    node.kids[node.kids_len] = n;
                    node.kids_len += 1;
                }
            }
            b"MediaBox" | b"CropBox" | b"Rotate" | b"Resources" => {
                // Rare node with inherited attributes: fall back to full PdfObj so all keys + /Count are read
                return None;
            }
            _ => {
                // Skip simple scalar / ref / array value; fall back on nested dicts or strings
                match data[i] {
                    b'[' => {
                        let mut d = 1i32;
                        i += 1;
                        while i < len && d > 0 {
                            match data[i] {
                                b'[' => d += 1,
                                b']' => d -= 1,
                                b'(' | b'<' | b'%' => return None,
                                _ => {}
                            }
                            i += 1;
                        }
                    }
                    b'/' => {
                        i += 1;
                        while i < len && !matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00 | b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'%') {
                            i += 1;
                        }
                    }
                    b'0'..=b'9' | b'+' | b'-' | b'.' => {
                        while i < len && (data[i].is_ascii_digit() || matches!(data[i], b'+' | b'-' | b'.')) {
                            i += 1;
                        }
                        // Check optional `G R` indirect ref
                        let save = i;
                        while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n') {
                            i += 1;
                        }
                        let mut g_any = false;
                        while i < len && data[i].is_ascii_digit() {
                            i += 1;
                            g_any = true;
                        }
                        while i < len && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n') {
                            i += 1;
                        }
                        if g_any && i < len && data[i] == b'R' {
                            i += 1;
                        } else {
                            i = save;
                        }
                    }
                    _ => return None,
                }
            }
        }
    }
    None
}

fn decode_raw_name<'a>(raw: &'a [u8], buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
    if !raw.contains(&b'#') {
        return Some(raw);
    }
    let hex = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out_len = 0usize;
    let mut j = 0usize;
    while j < raw.len() {
        if out_len >= buf.len() {
            return None;
        }
        if raw[j] == b'#' {
            if j + 2 >= raw.len() {
                return None;
            }
            let hi = hex(raw[j + 1])?;
            let lo = hex(raw[j + 2])?;
            buf[out_len] = (hi << 4) | lo;
            out_len += 1;
            j += 3;
        } else {
            buf[out_len] = raw[j];
            out_len += 1;
            j += 1;
        }
    }
    Some(&buf[..out_len])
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
