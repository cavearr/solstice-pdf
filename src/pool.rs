// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Persistent zero-dependency thread pool with nested fork-join.
//!
//! Any number of jobs can be open at once. A job is a counted loop (`f(0) .. f(count - 1)`) owned by
//! the thread that opened it; the owner always takes part, and every worker with nothing to do joins
//! the most recently opened job that still has tasks to hand out. So a `parallel_for` called from
//! inside another one is spread over whatever cores are free at that moment instead of running
//! inline, and [`fork`] opens a job without waiting for it (a producer can keep working while the
//! pool consumes what it has produced so far).
//!
//! A thread only ever runs tasks of jobs it owns, or (workers) of one job at a time from the top of
//! its loop: tasks are never interleaved on one stack, so per-thread scratch stays coherent.

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct Job {
    func: fn(*const (), usize),
    ctx: *const (),
    next_task: AtomicUsize,
    total_tasks: usize,
    /// Workers currently inside this job (never the owner).
    helpers: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

unsafe impl Sync for Job {}

struct PoolInner {
    /// Open jobs, oldest first. A job is listed from `post` to `retire`; a worker may only start
    /// helping one while it is listed (decided under this lock), and its owner unlists it before
    /// waiting for the helpers already inside.
    jobs: Mutex<Vec<*const Job>>,
    cv_work: Condvar,
    cv_done: Condvar,
    n_threads: usize,
    spawned_workers: AtomicUsize,
    idle_workers: AtomicUsize,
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

/// Run `f(tid, chunk)` over `slice.chunks_mut(chunk_len)` across threads on native targets,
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
    POOL.get_or_init(|| PoolInner {
        jobs: Mutex::new(Vec::new()),
        cv_work: Condvar::new(),
        cv_done: Condvar::new(),
        n_threads: available_threads(),
        spawned_workers: AtomicUsize::new(0),
        idle_workers: AtomicUsize::new(0),
    })
}

static WORKERS_STARTED: OnceLock<()> = OnceLock::new();

fn ensure_workers() -> &'static PoolInner {
    let pool = get_pool();
    WORKERS_STARTED.get_or_init(|| {
        let mut spawned = 0usize;
        for _ in 1..pool.n_threads {
            let p: &'static PoolInner = pool;
            let spawned_ok = std::thread::Builder::new()
                .name("solstice-w".into())
                .stack_size(16 * 1024 * 1024)
                .spawn(move || worker_loop(p))
                .or_else(|_| {
                    std::thread::Builder::new()
                        .name("solstice-w".into())
                        .spawn(move || worker_loop(p))
                })
                .is_ok();
            if spawned_ok {
                spawned += 1;
            }
        }
        pool.spawned_workers.store(spawned, Ordering::Release);
    });
    pool
}

/// The most recently opened job that still has a task to hand out.
#[inline]
fn pick(jobs: &[*const Job]) -> Option<*const Job> {
    jobs.iter().rev().copied().find(|&j| {
        let job = unsafe { &*j };
        job.next_task.load(Ordering::Relaxed) < job.total_tasks
    })
}

fn worker_loop(pool: &'static PoolInner) {
    loop {
        let job_ptr = {
            let mut g = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = pick(&g) {
                    unsafe { (*j).helpers.fetch_add(1, Ordering::AcqRel) };
                    break j;
                }
                pool.idle_workers.fetch_add(1, Ordering::Relaxed);
                g = pool.cv_work.wait(g).unwrap_or_else(|e| e.into_inner());
                pool.idle_workers.fetch_sub(1, Ordering::Relaxed);
            }
        };
        let job = unsafe { &*job_ptr };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_tasks(job);
        }));
        if let Err(payload) = res {
            let mut pg = job.panic.lock().unwrap_or_else(|e| e.into_inner());
            if pg.is_none() {
                *pg = Some(payload);
            }
        }
        // Last touch of `job`: once the count drops to zero its owner may free it.
        if job.helpers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
            pool.cv_done.notify_all();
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

/// Starts the worker threads now instead of on the first parallel loop (an application does this
/// while it starts up, so no document pays for it).
pub fn start() {
    ensure_workers();
}

/// Workers with nothing to do right now (a hint: it can change at any moment).
#[inline]
pub fn idle_workers() -> usize {
    get_pool().idle_workers.load(Ordering::Relaxed)
}

/// Lists `job` and wakes as many idle workers as it can use.
fn post(pool: &'static PoolInner, job: &Job) {
    {
        let mut g = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
        g.push(job as *const Job);
    }
    let idle = pool.idle_workers.load(Ordering::Relaxed);
    if idle == 0 {
        return;
    }
    let wanted = job.total_tasks.saturating_sub(1);
    if wanted >= idle {
        pool.cv_work.notify_all();
    } else {
        for _ in 0..wanted {
            pool.cv_work.notify_one();
        }
    }
}

/// Unlists `job` and waits for the workers still inside it.
fn retire(pool: &'static PoolInner, job: &Job) {
    let mut g = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.iter().rposition(|&j| std::ptr::eq(j, job)) {
        g.remove(i);
    }
    while job.helpers.load(Ordering::Acquire) > 0 {
        g = pool.cv_done.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
    let f = unsafe { &*(ctx as *const F) };
    f(idx);
}

/// Execute `f(task_idx)` for `task_idx in 0..count` on the calling thread and on every worker that
/// is or becomes free meanwhile; returns when all of them have run. Can be called from inside
/// another `parallel_for`.
/// Panic-safe: the job is retired (no worker left inside) before the first panic, of the caller or
/// of a worker, is re-raised on the calling thread.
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
    if pool.spawned_workers.load(Ordering::Acquire) == 0 {
        for i in 0..count {
            f(i);
        }
        return;
    }
    let job = Job {
        func: trampoline::<F>,
        ctx: (&f as *const F) as *const (),
        next_task: AtomicUsize::new(0),
        total_tasks: count,
        helpers: AtomicUsize::new(0),
        panic: Mutex::new(None),
    };
    post(pool, &job);
    let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_tasks(&job);
    }));
    retire(pool, &job);
    if let Err(payload) = caller_res {
        std::panic::resume_unwind(payload);
    }
    let worker_panic = job.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(payload) = worker_panic {
        std::panic::resume_unwind(payload);
    }
}

/// A job opened with [`fork`]: free workers are already running it. Dropping it (or [`Fork::join`])
/// runs whatever is left on the calling thread and waits for the rest.
pub struct Fork<'a> {
    job: Box<Job>,
    posted: bool,
    _borrow: std::marker::PhantomData<&'a ()>,
}

impl Fork<'_> {
    /// Runs the tasks nobody has taken yet and waits until every task has finished.
    pub fn join(self) {}

    fn finish(&mut self) -> Option<Box<dyn Any + Send>> {
        let job: &Job = &self.job;
        let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_tasks(job);
        }));
        if self.posted {
            self.posted = false;
            retire(get_pool(), job);
        }
        match caller_res {
            Err(payload) => Some(payload),
            Ok(()) => job.panic.lock().unwrap_or_else(|e| e.into_inner()).take(),
        }
    }
}

impl Drop for Fork<'_> {
    fn drop(&mut self) {
        if let Some(payload) = self.finish() {
            if !std::thread::panicking() {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

/// Opens the job `f(0) .. f(count - 1)` and returns at once: free workers start on it while the
/// caller goes on with something else. The returned guard must be dropped (never leaked): that is
/// what guarantees no worker is still inside `f` when the borrow ends.
pub(crate) fn fork<'a, F>(count: usize, f: &'a F) -> Fork<'a>
where
    F: Fn(usize) + Sync,
{
    let job = Box::new(Job {
        func: trampoline::<F>,
        ctx: (f as *const F) as *const (),
        next_task: AtomicUsize::new(0),
        total_tasks: count,
        helpers: AtomicUsize::new(0),
        panic: Mutex::new(None),
    });
    let pool = ensure_workers();
    let posted = count > 0 && pool.spawned_workers.load(Ordering::Acquire) > 0;
    if posted {
        post(pool, &job);
    }
    Fork {
        job,
        posted,
        _borrow: std::marker::PhantomData,
    }
}
