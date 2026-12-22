# Solstice

*Where light meets geometry: the lightest, fastest PDF rendering engine built from scratch.*

**Solstice** is a standalone, pure-Rust PDF rendering engine with **zero external dependencies** — engineered for strict ISO 32000-1 correctness, resilience against malformed documents, and uncompromising speed across macOS, Linux, and Windows.

---

## Highlights

- **Zero external dependencies**: builds straight from `std` with no third-party crates or external C libraries.
- **General ISO 32000-1 rendering**: full compliance across filters, color spaces, transparency, shadings, patterns, annotations, encryption, and embedded fonts.
- **Hardened & portable**: designed to handle hostile, fuzzed, and multi-gigabyte documents safely on macOS, Linux, and Windows.
- **Hardware-native speed**: scales cleanly across modern multi-core CPUs and GPU compute where available.

---

## Building

Solstice requires only a standard Rust toolchain (`rustc` / `cargo`, edition 2021) — no external crates, C libraries, or network access required:

```bash
cargo build --release --locked
```

The compiled binary is written to `target/release/solstice`.

---

## Usage

```bash
solstice FILE.pdf MAX_SIDE_PX OUTPUT_PREFIX PAGE [PAGE...]
```

- Renders each 1-based `PAGE` scaled so its longest side fits `MAX_SIDE_PX` pixels, writing binary PPM images to `{OUTPUT_PREFIX}_p{PAGE}.ppm`.
- Emits structured JSON progress lines (`motor`, `abrir`, `pagina`) on `stdout`.

```bash
./target/release/solstice document.pdf 1000 /tmp/out 1 2 3
```

---

## PDF Arena

Solstice was forged in the context of [**PDF Arena**](https://github.com/devruso-php-caca/pdf-arena), the open PDF rendering benchmark suite testing compliance, hostile-input stability, extreme performance, visual fidelity, and real-world interactivity. The `solstice` binary speaks the arena's standard CLI protocol natively and implements general ISO 32000-1 rendering with no benchmark-specific shortcuts.

### Local Verification Results (`pdf-arena` `f7bdc97`)

| Axis | Solstice `v0.1.0` | Verified Details |
| :--- | :---: | :--- |
| **Compliance** | **100.0%** | `56 / 56` ISO 32000-1 tests (also `56 / 56` on unseen seed `777`) |
| **Stability** | **100.0%** | `26 / 26` hostile PDFs + `150 / 150` fuzz cases (`26 / 26` on seed `777`) |
| **Performance** | **100.0%** | `16 / 16` monster variants passed, all official witnesses `PASS` |
| **Fidelity** | **~94.3%** | Across all 14 calculated mathematical references (`gigapixel` `100.0%`, `enigma` `100.0%`, `infinito p982335` `99.6%`, `helipuerto` `99.1%`, `oraculo` `98.7%`, `guiones` `98.3%`) |
| **Interactivity** | **90.5%** | `scroll` **1.74 ms** (`100%`), `salto` **5.42 ms** (`100%`), `zoom` 4000 px **16.9–18.0 ms** (`95–97%`), `gigante` (`abismo` 515 MB) **1.07–1.10 s** (`67%`) |
| **5-Axis Average** | **~97.0%** | Verified on Apple Silicon (`992`, `1000`, and `1008` px round sides) |

Selected monster timings (local Apple Silicon run, 90 s arena limit):
- `guiones`: **50–54 ms** (`98.3%` fidelity)
- `oraculo`: **131 ms** (`98.7%` fidelity)
- `firmamento`: **302 ms** (`97.7%` fidelity)
- `malla` (36M triangles): **796 ms**
- `abismo` (515 MB content stream): **1.07–1.10 s** (all witnesses `PASS`)
- `cebolla` (deep clip/transparency stack): **1.35 s** (`97.2%` fidelity)
- `helipuerto` (685 MB / 22.5M points): **1.43 s** (`99.1%` fidelity)
- `enigma`: **2.21 s** (`100.00%` fidelity, `dif = 0.0000`)
- `infinito` (1,000,000 pages): **open 78–100 ms**, `p1` **119–152 ms**, `p999999` **2.31–2.60 s**
- `gigapixel` (46,341 × 46,341 px, 6.4 GB raw): **7.11 s** (`100.00%` fidelity, `dif = 0.0000`)

---

## Author & Contact

**Carlos Venegas Arrabé** — architecture, hardware optimization direction & engineering (co-engineered with AI assistance).
- GitHub: [@cavearr](https://github.com/cavearr)
- X: [@cavearr](https://x.com/cavearr)
- Email: [carlos@magnitude.es](mailto:carlos@magnitude.es)

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
