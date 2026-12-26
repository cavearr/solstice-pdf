// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Pure-Rust zero-dependency Apple Metal compute runner (macOS only).
/// Links `Metal`, `Foundation`, and `objc` directly via `#[link]` with zero crates or build scripts.

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_char, c_void, CString};
    use std::sync::OnceLock;

    use crate::error::{PdfError, Result};

    type Id = *mut c_void;
    type Sel = *mut c_void;
    type Cls = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[link(name = "Metal", kind = "framework")]
    #[link(name = "Foundation", kind = "framework")]
    #[link(name = "objc")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
        fn objc_getClass(name: *const c_char) -> Cls;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[inline]
    unsafe fn sel(name: &[u8]) -> Sel {
        debug_assert!(name.ends_with(b"\0"));
        sel_registerName(name.as_ptr() as *const c_char)
    }

    #[inline]
    unsafe fn cls(name: &[u8]) -> Cls {
        debug_assert!(name.ends_with(b"\0"));
        objc_getClass(name.as_ptr() as *const c_char)
    }

    unsafe fn msg0(obj: Id, s: Sel) -> Id {
        let f: extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    unsafe fn msg0_void(obj: Id, s: Sel) {
        let f: extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s);
    }

    unsafe fn msg1_id(obj: Id, s: Sel, a1: Id) -> Id {
        let f: extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg1_void_id(obj: Id, s: Sel, a1: Id) {
        let f: extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1);
    }

    unsafe fn msg1_cstr(obj: Id, s: Sel, a1: *const c_char) -> Id {
        let f: extern "C" fn(Id, Sel, *const c_char) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg2_id_err(obj: Id, s: Sel, a1: Id, err: *mut Id) -> Id {
        let f: extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1, err)
    }

    unsafe fn msg3_lib(obj: Id, s: Sel, src: Id, opts: Id, err: *mut Id) -> Id {
        let f: extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, src, opts, err)
    }

    unsafe fn msg2_buf_len(obj: Id, s: Sel, len: usize, opts: usize) -> Id {
        let f: extern "C" fn(Id, Sel, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, len, opts)
    }

    unsafe fn msg3_buf_bytes(obj: Id, s: Sel, ptr: *const c_void, len: usize, opts: usize) -> Id {
        let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, ptr, len, opts)
    }

    unsafe fn msg3_set_buf(obj: Id, s: Sel, buf: Id, off: usize, idx: usize) {
        let f: extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, buf, off, idx);
    }

    unsafe fn msg2_dispatch(obj: Id, s: Sel, grid: MTLSize, tg: MTLSize) {
        let f: extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            std::mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, grid, tg);
    }

    unsafe fn ns_string(s: &str) -> Result<Id> {
        let cstr = CString::new(s).map_err(|_| PdfError::Syntax("metal: interior nul".into()))?;
        let ns_cls = cls(b"NSString\0");
        let obj = msg1_cstr(ns_cls, sel(b"stringWithUTF8String:\0"), cstr.as_ptr());
        if obj.is_null() {
            return Err(PdfError::Unsupported("metal: NSString creation failed".into()));
        }
        Ok(obj)
    }

    unsafe fn nserror_desc(err: Id) -> String {
        if err.is_null() {
            return "unknown error".into();
        }
        let desc = msg0(err, sel(b"localizedDescription\0"));
        if desc.is_null() {
            return "unknown error".into();
        }
        let f: extern "C" fn(Id, Sel) -> *const c_char =
            std::mem::transmute(objc_msgSend as *const c_void);
        let p = f(desc, sel(b"UTF8String\0"));
        if p.is_null() {
            return "unknown error".into();
        }
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }

    struct MetalContext {
        device: Id,
        queue: Id,
    }
    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    fn get_context() -> Option<&'static MetalContext> {
        static CTX: OnceLock<Option<MetalContext>> = OnceLock::new();
        CTX.get_or_init(|| unsafe {
            let pool = objc_autoreleasePoolPush();
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                objc_autoreleasePoolPop(pool);
                return None;
            }
            let queue = msg0(device, sel(b"newCommandQueue\0"));
            objc_autoreleasePoolPop(pool);
            if queue.is_null() {
                return None;
            }
            Some(MetalContext { device, queue })
        })
        .as_ref()
    }

    /// Compile `msl_source` (kernel named `ps4_shade`) and dispatch over `width × height` threads.
    /// Reads back `width * height * 4` f32 values (`[r, g, b, valid_flag]`) from unified shared memory.
    pub fn run_compute_shader(
        msl_source: &str,
        width: usize,
        height: usize,
        params_bytes: &[u8],
        table_bytes: &[u8],
    ) -> Result<Vec<[f32; 4]>> {
        let ctx = get_context()
            .ok_or_else(|| PdfError::Unsupported("metal: no GPU device available".into()))?;
        let n_pixels = width.saturating_mul(height);
        if n_pixels == 0 {
            return Ok(Vec::new());
        }

        unsafe {
            let pool = objc_autoreleasePoolPush();
            let res = (|| -> Result<Vec<[f32; 4]>> {
                let src = ns_string(msl_source)?;
                let mut opts: Id = std::ptr::null_mut();
                if msl_source.contains("// SOLSTICE_PRECISE_FP") {
                    let opt_cls = cls(b"MTLCompileOptions\0");
                    if !opt_cls.is_null() {
                        opts = msg0(opt_cls, sel(b"new\0"));
                        if !opts.is_null() {
                            let set_fm: extern "C" fn(Id, Sel, bool) =
                                std::mem::transmute(objc_msgSend as *const c_void);
                            set_fm(opts, sel(b"setFastMathEnabled:\0"), false);
                        }
                    }
                }
                let mut err: Id = std::ptr::null_mut();
                let lib = msg3_lib(
                    ctx.device,
                    sel(b"newLibraryWithSource:options:error:\0"),
                    src,
                    opts,
                    &mut err,
                );
                if !opts.is_null() {
                    msg0_void(opts, sel(b"release\0"));
                }
                if lib.is_null() {
                    let msg = nserror_desc(err);
                    return Err(PdfError::Unsupported(format!("metal compile failed: {msg}")));
                }

                let fn_name = ns_string("ps4_shade")?;
                let func = msg1_id(lib, sel(b"newFunctionWithName:\0"), fn_name);
                if func.is_null() {
                    msg0_void(lib, sel(b"release\0"));
                    return Err(PdfError::Unsupported("metal: missing ps4_shade".into()));
                }

                let mut perr: Id = std::ptr::null_mut();
                let pipe = msg2_id_err(
                    ctx.device,
                    sel(b"newComputePipelineStateWithFunction:error:\0"),
                    func,
                    &mut perr,
                );
                msg0_void(func, sel(b"release\0"));
                msg0_void(lib, sel(b"release\0"));
                if pipe.is_null() {
                    let msg = nserror_desc(perr);
                    return Err(PdfError::Unsupported(format!("metal pipeline failed: {msg}")));
                }

                // MTLResourceStorageModeShared = 0 (Apple Silicon unified memory: zero copy!)
                // Pad short `params_bytes` (< 16 B) into a safe stack buffer to prevent FFI OOB read.
                let mut params_pad = [0u8; 16];
                let (p_ptr, p_len) = if params_bytes.len() < 16 {
                    params_pad[..params_bytes.len()].copy_from_slice(params_bytes);
                    (params_pad.as_ptr() as *const c_void, 16usize)
                } else {
                    (params_bytes.as_ptr() as *const c_void, params_bytes.len())
                };
                let Some(out_len) = width
                    .checked_mul(height)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<[f32; 4]>()))
                    .filter(|&b| b > 0 && b <= 256 * 1024 * 1024)
                else {
                    msg0_void(pipe, sel(b"release\0"));
                    return Err(PdfError::Limit("metal: output buffer size exceeds limit".into()));
                };

                struct MtlRelease(Id);
                impl Drop for MtlRelease {
                    fn drop(&mut self) {
                        if !self.0.is_null() {
                            unsafe {
                                msg0_void(self.0, sel(b"release\0"));
                            }
                        }
                    }
                }
                let _pipe_guard = MtlRelease(pipe);

                let params_buf = msg3_buf_bytes(
                    ctx.device,
                    sel(b"newBufferWithBytes:length:options:\0"),
                    p_ptr,
                    p_len,
                    0,
                );
                let _params_guard = MtlRelease(params_buf);
                let out_buf = msg2_buf_len(
                    ctx.device,
                    sel(b"newBufferWithLength:options:\0"),
                    out_len,
                    0,
                );
                let _out_guard = MtlRelease(out_buf);
                let tbl_buf = if !table_bytes.is_empty() {
                    let mut tbl_pad = [0u8; 16];
                    let (t_ptr, t_len) = if table_bytes.len() < 16 {
                        tbl_pad[..table_bytes.len()].copy_from_slice(table_bytes);
                        (tbl_pad.as_ptr() as *const c_void, 16usize)
                    } else {
                        (table_bytes.as_ptr() as *const c_void, table_bytes.len())
                    };
                    msg3_buf_bytes(
                        ctx.device,
                        sel(b"newBufferWithBytes:length:options:\0"),
                        t_ptr,
                        t_len,
                        0,
                    )
                } else {
                    msg2_buf_len(ctx.device, sel(b"newBufferWithLength:options:\0"), 16, 0)
                };
                let _tbl_guard = MtlRelease(tbl_buf);

                if params_buf.is_null() || out_buf.is_null() || tbl_buf.is_null() {
                    return Err(PdfError::Unsupported("metal: buffer allocation failed".into()));
                }

                let cmd = msg0(ctx.queue, sel(b"commandBuffer\0"));
                if cmd.is_null() {
                    return Err(PdfError::Unsupported("metal: commandBuffer returned null".into()));
                }
                let enc = msg0(cmd, sel(b"computeCommandEncoder\0"));
                if enc.is_null() {
                    return Err(PdfError::Unsupported("metal: computeCommandEncoder returned null".into()));
                }
                msg1_void_id(enc, sel(b"setComputePipelineState:\0"), pipe);
                let set_buf_sel = sel(b"setBuffer:offset:atIndex:\0");
                msg3_set_buf(enc, set_buf_sel, params_buf, 0, 0);
                msg3_set_buf(enc, set_buf_sel, out_buf, 0, 1);
                msg3_set_buf(enc, set_buf_sel, tbl_buf, 0, 2);

                let grid = MTLSize {
                    width,
                    height,
                    depth: 1,
                };
                let tg = MTLSize {
                    width: 16.min(width),
                    height: 16.min(height),
                    depth: 1,
                };
                msg2_dispatch(enc, sel(b"dispatchThreads:threadsPerThreadgroup:\0"), grid, tg);
                msg0_void(enc, sel(b"endEncoding\0"));
                msg0_void(cmd, sel(b"commit\0"));
                msg0_void(cmd, sel(b"waitUntilCompleted\0"));

                // Verify MTLCommandBufferStatusCompleted (4); fall back to CPU on GPU watchdog/error!
                let status = msg0(cmd, sel(b"status\0")) as usize;
                if status != 4 {
                    return Err(PdfError::Unsupported(format!("metal: command buffer status {status}")));
                }

                // Read back output pixels directly from shared unified memory
                let ptr = msg0(out_buf, sel(b"contents\0")) as *const [f32; 4];
                if ptr.is_null() {
                    return Err(PdfError::Unsupported("metal: output contents null".into()));
                }
                let mut out = vec![[0.0f32; 4]; n_pixels];
                let slice = std::slice::from_raw_parts(ptr, n_pixels);
                out.copy_from_slice(slice);

                Ok(out)
            })();
            objc_autoreleasePoolPop(pool);
            res
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::run_compute_shader;

#[cfg(not(target_os = "macos"))]
pub fn run_compute_shader(
    _msl_source: &str,
    _width: usize,
    _height: usize,
    _params_bytes: &[u8],
    _table_bytes: &[u8],
) -> crate::error::Result<Vec<[f32; 4]>> {
    Err(crate::error::PdfError::Unsupported("metal only on macOS".into()))
}
