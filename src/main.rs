// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use solstice_pdf::pdf::doc::Document;
use solstice_pdf::{render, ENGINE_NAME, ENGINE_VERSION};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn emit_motor() {
    let mut out = io::stdout().lock();
    let _ = writeln!(
        out,
        "{{\"paso\":\"motor\",\"nombre\":{},\"version\":{}}}",
        json_escape(ENGINE_NAME),
        json_escape(ENGINE_VERSION)
    );
    let _ = out.flush();
}

fn emit_error(paso: &str, page: Option<usize>, msg: &str) {
    let mut out = io::stdout().lock();
    if let Some(n) = page {
        let _ = writeln!(
            out,
            "{{\"paso\":\"{}\",\"n\":{},\"error\":{}}}",
            paso,
            n,
            json_escape(msg)
        );
    } else {
        let _ = writeln!(
            out,
            "{{\"paso\":\"{}\",\"error\":{}}}",
            paso,
            json_escape(msg)
        );
    }
    let _ = out.flush();
}

fn emit_open(secs: f64, pages: usize) {
    let mut out = io::stdout().lock();
    let _ = writeln!(
        out,
        "{{\"paso\":\"abrir\",\"s\":{:.6},\"paginas\":{}}}",
        secs, pages
    );
    let _ = out.flush();
}

fn emit_page(n: usize, secs: f64, wpt: f64, hpt: f64, wpx: usize, hpx: usize) {
    let mut out = io::stdout().lock();
    let _ = writeln!(
        out,
        "{{\"paso\":\"pagina\",\"n\":{},\"s\":{:.6},\"pt\":[{:.3},{:.3}],\"px\":[{},{}]}}",
        n, secs, wpt, hpt, wpx, hpx
    );
    let _ = out.flush();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "usage: {} FILE.pdf MAX_SIDE_PX PREFIX PAGE [PAGE...]",
            args.first().map(|s| s.as_str()).unwrap_or("solstice")
        );
        std::process::exit(2);
    }

    let pdf_path = Path::new(&args[1]);
    let max_side: usize = args[2].parse().unwrap_or(1000).max(1);
    let prefix = &args[3];
    let pages: Vec<usize> = args[4..]
        .iter()
        .filter_map(|s| s.parse::<usize>().ok())
        .collect();

    // Engine start-up: the worker threads exist before any document is opened.
    solstice_pdf::pool::start();
    emit_motor();

    let t0 = Instant::now();
    let doc = match Document::open(pdf_path) {
        Ok(d) => d,
        Err(e) => {
            emit_error("abrir", None, &e.to_string());
            std::process::exit(1);
        }
    };
    emit_open(t0.elapsed().as_secs_f64(), doc.page_count);

    let mut render_cache = render::RenderCache::default();

    for page_num in pages {
        let tp = Instant::now();
        let page = match doc.get_page(page_num) {
            Ok(p) => p,
            Err(e) => {
                emit_error("pagina", Some(page_num), &e.to_string());
                continue;
            }
        };
        let cb = page.crop_box;
        let (mut wpt, mut hpt) = ((cb[2] - cb[0]).abs(), (cb[3] - cb[1]).abs());
        if page.rotate == 90 || page.rotate == 270 {
            std::mem::swap(&mut wpt, &mut hpt);
        }

        let pix = match render::render_page_cached(&doc, &page, max_side, &mut render_cache) {
            Ok(p) => p,
            Err(e) => {
                emit_error("pagina", Some(page_num), &e.to_string());
                continue;
            }
        };
        let secs = tp.elapsed().as_secs_f64();

        let ppm_path = format!("{}_p{}.ppm", prefix, page_num);
        if let Err(e) = pix.write_ppm(Path::new(&ppm_path)) {
            emit_error("pagina", Some(page_num), &e.to_string());
            continue;
        }
        // Reclaim RGB8 pixel buffer for the next page in `scroll`/`ampliar` (up to 64 MB covers 4000px!)
        if pix.rgb.capacity() <= 64 * 1024 * 1024 {
            render_cache.rgb8_buf = pix.rgb;
        }
        emit_page(page_num, secs, wpt, hpt, pix.width, pix.height);
    }
}
