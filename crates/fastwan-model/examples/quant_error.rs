//! Weight error of each format over every DiT block linear, no GPU needed:
//! `cargo run --release -p fastwan-model --example quant_error -- TRANSFORMER_DIR [FORMAT…]`.
//! Prints SNR (dB, signal / error power) overall, FFN only and attention only,
//! the worst matrix, and the block-linear bytes the format would store.
use fastwan_core::config::WanConfig;
use fastwan_core::quant::{Q4, Q8, WeightQuant};
use fastwan_core::weights::{SafetensorsDir, WeightSource, wan_manifest};
use std::path::Path;

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("TRANSFORMER_DIR");
    let mut formats: Vec<WeightQuant> = args.map(|a| a.parse().expect("format")).collect();
    if formats.is_empty() {
        formats = [
            "int8",
            "int4-hqq-g64",
            "sim3-hqq-g64",
            "sim3-hqq-g32",
            "sim2-hqq-g64",
            "sim2-hqq-g32",
            "sim2-hqq-g16",
        ]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
    }
    let src = SafetensorsDir::open(Path::new(&dir)).expect("open");
    let cfg = WanConfig::fastwan_1_3b();
    let mut keys: Vec<(String, Vec<usize>)> = wan_manifest(&cfg)
        .into_iter()
        .filter(|(n, s)| n.starts_with("blocks.") && n.ends_with(".weight") && s.len() == 2)
        .collect();
    for l in 0..cfg.layers {
        let k = format!("blocks.{l}.to_gate_compress");
        if src.has_linear(&k) {
            keys.push((format!("{k}.weight"), vec![cfg.dim(), cfg.dim()]));
        }
    }
    let mats: Vec<(String, usize, usize, Vec<f32>)> = keys
        .iter()
        .map(|(n, s)| (n.clone(), s[0], s[1], src.get(n, s).expect("tensor")))
        .collect();
    println!("{} block matrices", mats.len());
    println!("| format | SNR all | FFN | attention+gate | worst matrix | block bytes |");
    println!("|---|---|---|---|---|---|");
    for f in formats {
        let (mut sig, mut err) = ([0f64; 2], [0f64; 2]);
        let (mut worst, mut bytes) = (f64::MAX, 0usize);
        for (name, r, c, w) in &mats {
            let key = name.strip_suffix(".weight").unwrap();
            let fmt = f.for_key(key);
            let (d, b) = match fmt {
                WeightQuant::Native => (w.clone(), r * c * 2),
                WeightQuant::Int8 => {
                    let q = Q8::quantize(w, *r, *c);
                    (q.dequantize(), q.bytes())
                }
                WeightQuant::Fp8 => {
                    // E4M3 codes and one f32 scale per row (the weight half
                    // of W8A8; activation rounding is not measured here).
                    let q = fastwan_core::quant::F8::quantize(w, *r, *c);
                    (q.dequantize(), r * c + 4 * r)
                }
                WeightQuant::Int4 { group, hqq, .. } => {
                    let q = Q4::quantize(w, *r, *c, group, hqq);
                    (q.dequantize(), q.bytes())
                }
                WeightQuant::Sim {
                    bits, group, hqq, ..
                } => {
                    let q = Q4::quantize_bits(w, *r, *c, group, hqq, bits);
                    // what a packed `bits`-bit store would take: codes + f16 scale/zero
                    (
                        q.dequantize(),
                        (r * c * bits as usize).div_ceil(8) + 4 * q.scales.len(),
                    )
                }
            };
            bytes += b;
            let s: f64 = w.iter().map(|&v| (v as f64).powi(2)).sum();
            let e: f64 = w
                .iter()
                .zip(&d)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum();
            worst = worst.min(10.0 * (s / e.max(1e-30)).log10());
            let i = usize::from(!key.contains(".ffn."));
            sig[i] += s;
            err[i] += e;
        }
        let db = |s: f64, e: f64| 10.0 * (s / e.max(1e-30)).log10();
        println!(
            "| {f} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} GB |",
            db(sig[0] + sig[1], err[0] + err[1]),
            db(sig[0], err[0]),
            db(sig[1], err[1]),
            worst,
            bytes as f64 / 1e9
        );
    }
}
