//! The tiny profile: the smallest way to run the FastWan model, as a
//! packaging profile — not a new model.
//!
//! Same model as every other profile (`FastVideo/FastWan2.1-T2V-1.3B-Diffusers`,
//! 3 DMD steps, no CFG, TAEHV decoder), run in its smallest mode:
//!
//! * Q4 HQQ weights only (`int4-hqq-g64`, the full-DiT form — attention and
//!   FFN both 4-bit; the `-ffn` form leaves attention in int8 and is bigger).
//! * Dense path only. Causal / MemRoPE rollouts are rejected: the Dec 2–3
//!   testing found 4 confirmed causal failures, and causal needs a
//!   causally-trained checkpoint the dense DMD weights are not.
//! * Precomputed text embeddings only. No UMT5 is loaded in tiny mode —
//!   locally that is the whole point (the encoder is 5.7B params, ~11.4 GB
//!   bf16, ~12 GB RAM to run). Ad-hoc prompts are a *server* feature:
//!   `serve --profile tiny` keeps the resident UMT5 and encodes there.
//! * Tiny defaults `480×272, 33 frames` (2 s at 16 fps): the smallest size
//!   the repo already serves (the browser demo's `480×272` and the web
//!   example's 33 frames). Other sizes are allowed only if their budget
//!   still fits 2 GiB.
//!
//! Name collision, deliberate: `WanConfig::tiny()` / `TaeConfig::tiny()` are
//! the *test* graphs (2 layers, 4 channels). This profile is the real
//! 1.3B model in Q4 — it never maps to those test configs.

use crate::{
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    plan::{cross_kv_bytes, decode_peak_bytes, dit_activation_bytes},
    quant::WeightQuant,
    weights::{tae_manifest, wan_manifest},
};

/// Tiny defaults: 480×272, 33 frames (2 s at 16 fps).
pub const TINY_WIDTH: usize = 480;
pub const TINY_HEIGHT: usize = 272;
pub const TINY_FRAMES: usize = 33;

/// Theoretical VRAM floor for a tiny generation (2 GiB).
pub const TINY_VRAM_THEORETICAL_BYTES: u64 = 2 << 30;
/// Practical VRAM target: a 4 GiB card.
pub const TINY_VRAM_PRACTICAL_BYTES: u64 = 4 << 30;
/// System RAM a tiny client needs (weights are mmap'd; the rest is the
/// process, the browser/GPU driver and one decoded clip in RAM).
pub const TINY_SYSTEM_RAM_BYTES: u64 = 8 << 30;

/// The only weight format tiny accepts: full-DiT int4 HQQ, group 64.
pub fn tiny_quant() -> WeightQuant {
    WeightQuant::Int4 {
        group: 64,
        hqq: true,
        ffn_only: false,
    }
}

pub fn is_tiny_quant(q: WeightQuant) -> bool {
    q == tiny_quant()
}

/// Tiny defaults as a [`Geometry`] (validated against the real 1.3B config).
pub fn tiny_geometry() -> Geometry {
    Geometry {
        width: TINY_WIDTH,
        height: TINY_HEIGHT,
        frames: TINY_FRAMES,
    }
}

/// Stored bytes of the DiT in `quant`, from the manifest alone (no weights
/// on disk): block linears packed per `quant`, everything else f16.
/// `has_gate` adds the FastWan `to_gate_compress` linears, which
/// [`wan_manifest`] omits (they are only on VSA-distilled checkpoints).
pub fn dit_stored_bytes(cfg: &WanConfig, quant: WeightQuant, has_gate: bool) -> u64 {
    let mut names = wan_manifest(cfg);
    if has_gate {
        for l in 0..cfg.layers {
            names.push((
                format!("blocks.{l}.to_gate_compress.weight"),
                vec![cfg.dim(), cfg.dim()],
            ));
            names.push((format!("blocks.{l}.to_gate_compress.bias"), vec![cfg.dim()]));
        }
    }
    names
        .iter()
        .map(|(name, shape)| {
            let elems: u64 = shape.iter().product::<usize>() as u64;
            let fmt = name
                .strip_suffix(".weight")
                .map_or(WeightQuant::Native, |k| quant.for_key(k));
            match fmt {
                WeightQuant::Native | WeightQuant::Sim { .. } => elems * 2,
                WeightQuant::Int8 => elems + elems / crate::quant::Q8_GROUP as u64 * 4,
                // E4M3 codes and one f32 scale per output row.
                WeightQuant::Fp8 => elems + shape[0] as u64 * 4,
                WeightQuant::Int4 { group, .. } => elems / 2 + elems / group as u64 * 4,
            }
        })
        .sum()
}

/// Stored bytes of the TAEHV decoder (f16, from its manifest).
pub fn tae_stored_bytes(tae: &TaeConfig) -> u64 {
    tae_manifest(tae)
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>() as u64 * 2)
        .sum()
}

/// VRAM budget for one geometry, at `act_bytes` per activation element
/// (4 = f32 on CPU/WebGPU, 2 = bf16 on CUDA). Weight bytes are the exact
/// Q4 stored bytes, not the uniform `weight_bytes` [`crate::plan::plan`]
/// assumes — that is why this lives here instead of reusing `plan()`.
#[derive(Debug, Clone)]
pub struct TinyBudget {
    pub geometry: Geometry,
    pub act_bytes: u64,
    pub dit_q4_bytes: u64,
    pub tae_bytes: u64,
    pub cross_kv_bytes: u64,
    pub dit_activations_bytes: u64,
    pub decode_peak_bytes: u64,
    /// Peak of a full generation (denoise peak vs decode peak).
    pub generate_peak_bytes: u64,
    /// Peak of decode-only (TAEHV + one latent frame, no DiT, no UMT5).
    pub decode_only_peak_bytes: u64,
    pub fits_2gib: bool,
    pub fits_4gib: bool,
}

impl TinyBudget {
    pub fn mib(b: u64) -> f64 {
        b as f64 / (1u64 << 20) as f64
    }
}

impl std::fmt::Display for TinyBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "tiny {}×{}×{} (act {} B)",
            self.geometry.width, self.geometry.height, self.geometry.frames, self.act_bytes
        )?;
        writeln!(
            f,
            "DiT Q4            {:>9.1} MiB",
            Self::mib(self.dit_q4_bytes)
        )?;
        writeln!(
            f,
            "TAEHV f16         {:>9.1} MiB",
            Self::mib(self.tae_bytes)
        )?;
        writeln!(
            f,
            "cross-attn K/V    {:>9.1} MiB",
            Self::mib(self.cross_kv_bytes)
        )?;
        writeln!(
            f,
            "DiT activations   {:>9.1} MiB",
            Self::mib(self.dit_activations_bytes)
        )?;
        writeln!(
            f,
            "decode peak       {:>9.1} MiB (TAEHV chunk 1 latent frame)",
            Self::mib(self.decode_peak_bytes)
        )?;
        writeln!(
            f,
            "generate peak     {:>9.1} MiB  fits 2 GiB: {}  fits 4 GiB: {}",
            Self::mib(self.generate_peak_bytes),
            self.fits_2gib,
            self.fits_4gib
        )?;
        writeln!(
            f,
            "decode-only peak  {:>9.1} MiB",
            Self::mib(self.decode_only_peak_bytes)
        )
    }
}

/// Budget for `geometry` in tiny mode. `has_gate` = the checkpoint carries
/// `to_gate_compress` (FastWan VSA checkpoints do); `ffn_chunk` caps the FFN
/// token chunk (`usize::MAX` = all tokens at once).
pub fn budget_for(
    geometry: Geometry,
    act_bytes: u64,
    has_gate: bool,
    ffn_chunk: usize,
) -> TinyBudget {
    let cfg = WanConfig::fastwan_1_3b();
    let tae = TaeConfig::taew2_1();
    let dit_q4 = dit_stored_bytes(&cfg, tiny_quant(), has_gate);
    let tae_b = tae_stored_bytes(&tae);
    let s = geometry.tokens(&cfg) as u64;
    let latent = geometry.latent_len(&cfg) as u64;
    let chunk = (ffn_chunk as u64).min(s);
    let cross_kv = cross_kv_bytes(&cfg, act_bytes);
    let dit_acts = dit_activation_bytes(&cfg, s, latent, chunk, act_bytes);
    let decode_peak = decode_peak_bytes(&tae, &geometry, 1, act_bytes);
    let generate_peak = (dit_q4 + cross_kv + dit_acts).max(dit_q4 + tae_b + decode_peak);
    let decode_only_peak = tae_b + decode_peak;
    TinyBudget {
        geometry,
        act_bytes,
        dit_q4_bytes: dit_q4,
        tae_bytes: tae_b,
        cross_kv_bytes: cross_kv,
        dit_activations_bytes: dit_acts,
        decode_peak_bytes: decode_peak,
        generate_peak_bytes: generate_peak,
        decode_only_peak_bytes: decode_only_peak,
        fits_2gib: generate_peak <= TINY_VRAM_THEORETICAL_BYTES,
        fits_4gib: generate_peak <= TINY_VRAM_PRACTICAL_BYTES,
    }
}

/// Budget at the tiny defaults, f32 activations (CPU/WebGPU).
pub fn budget() -> TinyBudget {
    budget_for(tiny_geometry(), 4, true, usize::MAX)
}

/// What a caller is asking tiny mode to do, as plain facts (no filesystem
/// access, so this is unit-testable). The CLI/serve layers fill it in from
/// their flags and paths.
#[derive(Debug, Clone)]
pub struct TinyRequest {
    pub quant: WeightQuant,
    pub causal: bool,
    /// Explicit `--attention vsa` (auto/dense are fine: 33 frames is dense).
    pub vsa: bool,
    /// A UMT5 text encoder / tokenizer was supplied.
    pub text_encoder: bool,
    /// Precomputed embeddings were supplied.
    pub embeds: bool,
    /// An upscaler was requested.
    pub upscale: bool,
    pub geometry: Geometry,
    /// Activation bytes of the backend that will run it (4 / 2).
    pub act_bytes: u64,
}

/// Validate a tiny request. Returns the budget on success; every rejection
/// says what to do instead, and never silently falls back to a bigger mode.
pub fn validate(req: &TinyRequest) -> Result<TinyBudget, String> {
    if !is_tiny_quant(req.quant) {
        return Err(format!(
            "tiny needs --weights int4-hqq-g64, got {0} (make one with: fastwan quantize --transformer <dir> --weights int4-hqq-g64 --out <file>)",
            req.quant
        ));
    }
    if req.causal {
        return Err(
            "tiny is dense only: --causal is rejected (causal needs a causally-trained checkpoint; the dense DMD weights degenerate to noise)".into(),
        );
    }
    if req.vsa {
        return Err(
            "tiny is dense only: --attention vsa is rejected (33 frames is below the 81-frame VSA range, so dense is what auto would pick anyway)".into(),
        );
    }
    if req.text_encoder {
        return Err(
            "tiny loads no UMT5: drop --prompt / --text-encoder / --tokenizer and pass --embeds <prompt_embeds.safetensors> (encode once with: fastwan encode --model-dir <dir> --prompt ... --out-dir <gallery>). Ad-hoc prompts are a server feature: serve --profile tiny".into(),
        );
    }
    if !req.embeds {
        return Err(
            "tiny needs precomputed embeddings: pass --embeds <prompt_embeds.safetensors> (encode once with: fastwan encode --model-dir <dir> --prompt ... --out-dir <gallery>)".into(),
        );
    }
    if req.upscale {
        return Err("tiny has no upscaler: drop --upscale (decode at native size)".into());
    }
    let b = budget_for(req.geometry, req.act_bytes, true, usize::MAX);
    if !b.fits_2gib {
        return Err(format!(
            "tiny budget exceeded: {}×{}×{} peaks at {:.0} MiB, over the 2 GiB tiny budget (use --profile standard, or shrink to {}×{}×{})",
            req.geometry.width,
            req.geometry.height,
            req.geometry.frames,
            TinyBudget::mib(b.generate_peak_bytes),
            TINY_WIDTH,
            TINY_HEIGHT,
            TINY_FRAMES
        ));
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_quant_is_full_int4_hqq_g64() {
        assert_eq!(tiny_quant().to_string(), "int4-hqq-g64");
        assert!(is_tiny_quant("int4-hqq-g64".parse().unwrap()));
        assert!(!is_tiny_quant(WeightQuant::Native));
        assert!(!is_tiny_quant(WeightQuant::Int8));
        assert!(!is_tiny_quant(
            "int4-hqq-g64-ffn".parse::<WeightQuant>().unwrap()
        ));
        assert!(!is_tiny_quant(
            "int4-hqq-g128".parse::<WeightQuant>().unwrap()
        ));
    }

    #[test]
    fn dit_q4_is_about_0_8_gb_and_tae_about_20_mb() {
        let dit = dit_stored_bytes(&WanConfig::fastwan_1_3b(), tiny_quant(), true);
        // 0.84 GB base + ~0.04 GB gate linears; f16 is 2.84 GB.
        assert!((800_000_000..920_000_000).contains(&dit), "{dit}");
        let tae = tae_stored_bytes(&TaeConfig::taew2_1());
        assert!((19_000_000..21_000_000).contains(&tae), "{tae}");
    }

    fn req() -> TinyRequest {
        TinyRequest {
            quant: tiny_quant(),
            causal: false,
            vsa: false,
            text_encoder: false,
            embeds: true,
            upscale: false,
            geometry: tiny_geometry(),
            act_bytes: 4,
        }
    }

    #[test]
    fn tiny_defaults_fit_2gib_f32_and_decode_only_is_well_under_1gib() {
        let b = validate(&req()).unwrap();
        assert!(b.fits_2gib, "{b}");
        assert!(b.fits_4gib, "{b}");
        assert!(b.decode_only_peak_bytes < 1 << 30, "{b}");
        // Generation peak is ~1.4 GiB f32; decode-only ~0.28 GiB.
        assert!(
            (1300.0..1500.0).contains(&TinyBudget::mib(b.generate_peak_bytes)),
            "{b}"
        );
        assert!(
            (250.0..320.0).contains(&TinyBudget::mib(b.decode_only_peak_bytes)),
            "{b}"
        );
    }

    #[test]
    fn bf16_generation_is_smaller_than_f32() {
        let mut r = req();
        r.act_bytes = 2;
        let b = validate(&r).unwrap();
        assert!(b.generate_peak_bytes < validate(&req()).unwrap().generate_peak_bytes);
    }

    #[test]
    fn rejects_everything_tiny_forbids() {
        let mut r = req();
        r.quant = WeightQuant::Native;
        assert!(validate(&r).unwrap_err().contains("int4-hqq-g64"));
        let mut r = req();
        r.quant = WeightQuant::Int8;
        assert!(validate(&r).unwrap_err().contains("int4-hqq-g64"));
        let mut r = req();
        r.causal = true;
        assert!(validate(&r).unwrap_err().contains("dense only"));
        let mut r = req();
        r.vsa = true;
        assert!(validate(&r).unwrap_err().contains("dense only"));
        let mut r = req();
        r.text_encoder = true;
        let e = validate(&r).unwrap_err();
        assert!(
            e.contains("no UMT5") && e.contains("serve --profile tiny"),
            "{e}"
        );
        let mut r = req();
        r.embeds = false;
        assert!(validate(&r).unwrap_err().contains("--embeds"));
        let mut r = req();
        r.upscale = true;
        assert!(validate(&r).unwrap_err().contains("no upscaler"));
    }

    #[test]
    fn full_480p_is_refused_in_tiny() {
        let mut r = req();
        r.geometry = Geometry::FASTWAN_480P;
        let e = validate(&r).unwrap_err();
        assert!(e.contains("budget exceeded"), "{e}");
    }
}
