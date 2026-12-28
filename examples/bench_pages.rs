// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Repeats the rendering of a list of pages so a sampling profiler can observe it.
//!
//!     cargo run --release --example bench_pages -- FILE.pdf SIDE_PX REPS [--reopen] PAGE [PAGE...]
//!
//! Every repetition starts from an empty `RenderCache` (first-visit cost of each page, as when
//! paging through a document once); with `--reopen` the document is reopened too.

use std::path::Path;
use std::time::Instant;

use solstice_pdf::pdf::doc::Document;
use solstice_pdf::render;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: bench_pages FILE.pdf SIDE_PX REPS [--reopen] PAGE [PAGE...]");
        std::process::exit(2);
    }
    let path = Path::new(&args[1]);
    let side: usize = args[2].parse().unwrap_or(1000);
    let reps: usize = args[3].parse().unwrap_or(10);
    let reopen = args.iter().any(|a| a == "--reopen");
    let pages: Vec<usize> = args[4..].iter().filter_map(|s| s.parse().ok()).collect();
    let mut doc = Document::open(path).expect("open");
    let mut per_page = vec![Vec::with_capacity(reps); pages.len()];
    let t0 = Instant::now();
    for _ in 0..reps {
        if reopen {
            doc = Document::open(path).expect("open");
        }
        let mut cache = render::RenderCache::default();
        for (i, &n) in pages.iter().enumerate() {
            let tp = Instant::now();
            if let Ok(page) = doc.get_page(n) {
                if let Ok(pix) = render::render_page_cached(&doc, &page, side, &mut cache) {
                    if pix.rgb.capacity() <= 64 * 1024 * 1024 {
                        cache.rgb8_buf = pix.rgb;
                    }
                }
            }
            per_page[i].push(tp.elapsed().as_secs_f64() * 1000.0);
            #[cfg(feature = "trace")]
            {
                let (n_img, img_ms, blit_ms) = solstice_pdf::trace::take_image_totals();
                eprintln!(
                    "[trace] page {:5}: {:7.2} ms  images {:3} -> {:7.2} ms (decode {:7.2}, blit {:7.2})  rest {:7.2}",
                    n,
                    per_page[i].last().unwrap(),
                    n_img,
                    img_ms,
                    img_ms - blit_ms,
                    blit_ms,
                    per_page[i].last().unwrap() - img_ms
                );
                let (nf, small, items, cold, ms) = solstice_pdf::trace::take_flush_totals();
                eprintln!(
                    "[trace]             fill batches: {nf} flushes ({small} with < 24 items), {items} items, {cold} cold glyphs, {ms:.2} ms"
                );
                for (name, ms, n) in solstice_pdf::trace::take_phases() {
                    eprintln!("[trace]             phase {name:<28} {ms:8.2} ms  ({n} calls)");
                }
            }
        }
    }
    let total = t0.elapsed().as_secs_f64() * 1000.0;
    for (i, &n) in pages.iter().enumerate() {
        let v = &mut per_page[i];
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("p{:<6} median {:8.2} ms  min {:8.2} ms", n, v[v.len() / 2], v[0]);
    }
    println!("total {:.1} ms over {} reps ({:.2} ms per rep)", total, reps, total / reps as f64);
}
