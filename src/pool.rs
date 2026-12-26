// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Lightweight zero-dependency persistent thread pool for low-latency (~2 µs) parallel fan-out!
/// Eliminates macOS `pthread_create` / `pthread_join` overhead (~500 µs per `std::thread::scope` call!).
struct Job {
    func: fn(*const (), usize),
    ctx: *const (),
    next_task: AtomicUsize,
    total_tasks: usize,
    remaining_workers: AtomicUsize,
}

unsafe impl Sync for Job {}

struct PoolInner {
    mu: Mutex<(u64, *const Job)>,
    cv_work: Condvar,
    cv_done: Condvar,
    n_threads: usize,
    busy: AtomicBool,
}

unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

static POOL: OnceLock<PoolInner> = OnceLock::new();

/// Number of worker threads available on this platform (`1` on `wasm32`).
#[inline]
pub fn available_threads() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(1)
    }
}

/// Run `f(tid, chunk)` over `slice.chunks_mut(chunk_len)` across threads on native targets
/// using the persistent thread pool (~2 µs latency, zero `pthread_create` overhead!),
/// or sequentially inline on `wasm32` / single-chunk workloads.
pub fn parallel_chunks_mut<T: Send, F>(slice: &mut [T], chunk_len: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let chunk_len = chunk_len.max(1);
    #[cfg(target_arch = "wasm32")]
    {
        for (tid, chunk) in slice.chunks_mut(chunk_len).enumerate() {
            f(tid, chunk);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let len = slice.len();
        if len <= chunk_len || std::mem::size_of::<T>() == 0 {
            for (tid, chunk) in slice.chunks_mut(chunk_len).enumerate() {
                f(tid, chunk);
            }
            return;
        }
        let n_chunks = (len + chunk_len - 1) / chunk_len;
        let base_ptr = slice.as_mut_ptr() as usize;
        parallel_for(n_chunks, |tid| {
            let start = tid * chunk_len;
            let cnt = (len - start).min(chunk_len);
            let chunk = unsafe {
                std::slice::from_raw_parts_mut((base_ptr as *mut T).add(start), cnt)
            };
            f(tid, chunk);
        });
    }
}

fn get_pool() -> &'static PoolInner {
    POOL.get_or_init(|| {
        let n_threads = available_threads();
        let pool = PoolInner {
            mu: Mutex::new((0, std::ptr::null())),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            n_threads,
            busy: AtomicBool::new(false),
        };
        pool
    })
}

static WORKERS_STARTED: OnceLock<()> = OnceLock::new();

fn ensure_workers() -> &'static PoolInner {
    let pool = get_pool();
    WORKERS_STARTED.get_or_init(|| {
        for _ in 1..pool.n_threads {
            let p: &'static PoolInner = pool;
            let _ = std::thread::Builder::new()
                .name("solstice-w".into())
                .spawn(move || worker_loop(p));
        }
    });
    pool
}

fn worker_loop(pool: &'static PoolInner) {
    let mut seen_gen = 0u64;
    loop {
        let job_ptr = {
            let mut g = pool.mu.lock().unwrap();
            while g.0 == seen_gen {
                g = pool.cv_work.wait(g).unwrap();
            }
            seen_gen = g.0;
            g.1
        };
        if !job_ptr.is_null() {
            let job = unsafe { &*job_ptr };
            run_tasks(job);
            if job.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = pool.mu.lock().unwrap();
                pool.cv_done.notify_one();
            }
        }
    }
}

#[inline]
fn run_tasks(job: &Job) {
    loop {
        let idx = job.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= job.total_tasks {
            break;
        }
        (job.func)(job.ctx, idx);
    }
}

#[inline]
pub fn num_threads() -> usize {
    get_pool().n_threads
}

/// Execute `f(task_idx)` for `task_idx in 0..count` across all worker threads with ~2 µs overhead!
/// Safely falls back to inline execution if called recursively from inside another `parallel_for`.
pub fn parallel_for<F>(count: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if count <= 1 {
        if count == 1 {
            f(0);
        }
        return;
    }
    let pool = ensure_workers();
    if pool.n_threads <= 1
        || pool
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        for i in 0..count {
            f(i);
        }
        return;
    }

    fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
        let f = unsafe { &*(ctx as *const F) };
        f(idx);
    }

    let n_workers = pool.n_threads - 1;
    let job = Job {
        func: trampoline::<F>,
        ctx: (&f as *const F) as *const (),
        next_task: AtomicUsize::new(0),
        total_tasks: count,
        remaining_workers: AtomicUsize::new(n_workers),
    };

    {
        let mut g = pool.mu.lock().unwrap();
        g.0 = g.0.wrapping_add(1);
        g.1 = &job as *const Job;
        pool.cv_work.notify_all();
    }

    // Calling thread also participates!
    run_tasks(&job);

    // Wait for workers to finish
    if job.remaining_workers.load(Ordering::Acquire) > 0 {
        let mut g = pool.mu.lock().unwrap();
        while job.remaining_workers.load(Ordering::Acquire) > 0 {
            g = pool.cv_done.wait(g).unwrap();
        }
        g.1 = std::ptr::null();
    } else {
        let mut g = pool.mu.lock().unwrap();
        g.1 = std::ptr::null();
    }

    pool.busy.store(false, Ordering::Release);
}
