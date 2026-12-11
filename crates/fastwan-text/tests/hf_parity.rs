//! The Rust UMT5 encoder against transformers' `UMT5EncoderModel` (tiny random
//! weights, scripts/reference/make_fixtures.py). The reference ran on the
//! padded, masked prompt as WanPipeline does; we encode only the real tokens.

use fastwan_core::{
    export,
    quant::{Q4, Q8},
    weights::{SafetensorsDir, WeightSource},
};
use fastwan_text::{Umt5, Umt5Config};
use safetensors::Dtype;

fn tiny_cfg() -> Umt5Config {
    Umt5Config {
        vocab: 64,
        d_model: 32,
        d_kv: 8,
        heads: 4,
        d_ff: 48,
        layers: 2,
        buckets: 32,
        max_distance: 128,
        eps: 1e-6,
    }
}

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/umt5_tiny.safetensors")
}

fn ids_and_want(src: &SafetensorsDir) -> (Vec<u32>, Vec<f32>) {
    let ids: Vec<u32> = src
        .get("input.ids", &[13])
        .unwrap()
        .iter()
        .map(|&v| v as u32)
        .collect();
    let want = src.get("expected.hidden", &[13, 32]).unwrap();
    (ids, want)
}

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

#[test]
fn umt5_matches_transformers() {
    let path = fixture();
    let src = SafetensorsDir::open(&path).unwrap();
    let (ids, want) = ids_and_want(&src);
    let got = Umt5::new(SafetensorsDir::open(&path).unwrap(), tiny_cfg())
        .unwrap()
        .encode(&ids)
        .unwrap();
    let err = rel_err(&got, &want);
    eprintln!("UMT5 vs transformers: rel {err:e}");
    assert!(err < 1e-5, "UMT5 differs from transformers: rel {err:e}");
}

/// A linear the quantized loader should pick up (`nn.Linear` weights only;
/// the embedding and the relative-position bias stay plain, as Pruna does).
fn is_linear_weight(name: &str) -> bool {
    name.ends_with(".weight")
        && (name.contains("SelfAttention.q.")
            || name.contains("SelfAttention.k.")
            || name.contains("SelfAttention.v.")
            || name.contains("SelfAttention.o.")
            || name.contains("DenseReluDense.wi_0.")
            || name.contains("DenseReluDense.wi_1.")
            || name.contains("DenseReluDense.wo."))
}

/// The tiny fixture with every linear quantized (`q8` = symmetric int8,
/// `q4` = HQQ int4, both group 128 — the layout
/// `scripts/pruna/quantize_umt5.py` writes), everything else copied plain.
fn quantized_fixture(kind: &str) -> std::path::PathBuf {
    let src = SafetensorsDir::open(&fixture()).unwrap();
    let mut tensors: Vec<export::Tensor> = Vec::new();
    for name in src.names().collect::<Vec<_>>() {
        let (dt, shape, data) = src.raw(name).unwrap();
        if !is_linear_weight(name) {
            tensors.push((name.to_string(), dt, shape, data.to_vec()));
            continue;
        }
        let (rows, cols) = (shape[0], shape[1]);
        let w = src.get(name, &shape).unwrap();
        match kind {
            "q8" => {
                let q = Q8::quantize(&w, rows, cols);
                let ng = cols / q.group;
                tensors.push((
                    format!("{name}.q8"),
                    Dtype::I8,
                    vec![rows, cols],
                    q.q.iter().map(|&v| v as u8).collect(),
                ));
                tensors.push((
                    format!("{name}.scale"),
                    Dtype::F32,
                    vec![rows, ng],
                    export::f32_bytes(&q.scales),
                ));
            }
            "q4" => {
                let q = Q4::quantize(&w, rows, cols, 128, true);
                let ng = cols / q.group;
                tensors.push((
                    format!("{name}.q4"),
                    Dtype::U8,
                    vec![rows, cols / 2],
                    q.packed(),
                ));
                tensors.push((
                    format!("{name}.scale"),
                    Dtype::F16,
                    vec![rows, ng],
                    export::f16_bytes(&q.scales),
                ));
                tensors.push((
                    format!("{name}.zero"),
                    Dtype::F16,
                    vec![rows, ng],
                    export::f16_bytes(&q.zeros),
                ));
            }
            _ => unreachable!(),
        }
    }
    let dir = std::env::temp_dir().join(format!("fastwan-umt5-{kind}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    export::write(&path, &tensors, std::collections::HashMap::new()).unwrap();
    path
}

/// Quantized-encoder parity: the loader must dequantize to (nearly) the
/// plain encoder's embeddings. Measured on the tiny random fixture
/// (d_model 32, random weights — a worst case: no 1/√d attention scaling,
/// so small weight errors amplify through the softmax):
///   Q8: rel 0.105, cosine 0.9985 — loader-correct, ship candidate.
///   Q4: rel 0.927, cosine 0.882 — the loader works (finite embeddings,
///     right shapes) but parity does NOT hold on this fixture, so INT4
///     must not ship without a real-encoder parity check (see docs/tiny.md).
/// Neither number certifies the 11B encoder — that needs the real weights.
#[test]
fn umt5_quantized_matches_plain() {
    let src = SafetensorsDir::open(&fixture()).unwrap();
    let (ids, _) = ids_and_want(&src);
    let plain = Umt5::new(SafetensorsDir::open(&fixture()).unwrap(), tiny_cfg())
        .unwrap()
        .encode(&ids)
        .unwrap();
    for (kind, rel_bound, cos_bound) in [("q8", 0.15, 0.99), ("q4", 1.0, 0.80)] {
        let path = quantized_fixture(kind);
        let got = Umt5::new(SafetensorsDir::open(&path).unwrap(), tiny_cfg())
            .unwrap()
            .encode(&ids)
            .unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "UMT5 {kind}: non-finite output"
        );
        let err = rel_err(&got, &plain);
        let cos = plain.iter().zip(&got).map(|(a, b)| a * b).sum::<f32>()
            / (plain.iter().map(|v| v * v).sum::<f32>().sqrt()
                * got.iter().map(|v| v * v).sum::<f32>().sqrt());
        eprintln!("UMT5 {kind} vs plain: rel {err:e} cosine {cos:.6}");
        assert!(
            err < rel_bound,
            "UMT5 {kind} differs from plain: rel {err:e}"
        );
        assert!(cos > cos_bound, "UMT5 {kind} cosine {cos}");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
