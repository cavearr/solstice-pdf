// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use crate::error::Result;

/// Zero-copy read-only backing buffer for a PDF file.
/// Uses `mmap` on Unix for large files so gigabyte PDFs open in O(1) without copying.
pub enum FileBacking {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mapped {
        ptr: *const u8,
        len: usize,
    },
}

#[cfg(unix)]
unsafe impl Send for FileBacking {}
#[cfg(unix)]
unsafe impl Sync for FileBacking {}

#[cfg(unix)]
mod unix_mmap {
    use std::ffi::c_void;

    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

impl FileBacking {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(FileBacking::Owned(Vec::new()));
        }
        #[cfg(unix)]
        {
            if len >= 64 * 1024 {
                use std::os::unix::io::AsRawFd;
                let ptr = unsafe {
                    unix_mmap::mmap(
                        std::ptr::null_mut(),
                        len,
                        unix_mmap::PROT_READ,
                        unix_mmap::MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if ptr != unix_mmap::MAP_FAILED && !ptr.is_null() {
                    return Ok(FileBacking::Mapped {
                        ptr: ptr as *const u8,
                        len,
                    });
                }
            }
        }
        let data = std::fs::read(path)?;
        Ok(FileBacking::Owned(data))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            FileBacking::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            FileBacking::Mapped { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl Deref for FileBacking {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for FileBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let FileBacking::Mapped { ptr, len } = *self {
            if len > 0 && !ptr.is_null() {
                unsafe {
                    unix_mmap::munmap(ptr as *mut std::ffi::c_void, len);
                }
            }
        }
    }
}
