//! `fastwan serve`: a local engine plus the prompt-to-clip demo page.
//!
//! One engine thread owns the GPU backend, the resident DiT and TAEHV, and the
//! UMT5 encoder; it takes jobs one at a time from a queue. The HTTP thread
//! only reads the shared job table, so polling never waits on the GPU.
//!
//! ```text
//! GET  /                         the demo page (web/demo.html)
//! GET  /api/info                 backend, model, limits, ready / error
//! POST /api/generate             {prompt, width, height, frames, seed?, upscale?} → {id}
//! POST /api/generate-latents     same request, but the job's output is the
//!                                denoised latent (see `fastwan_core::latent`),
//!                                not decoded video — the tiny split's primary
//!                                output. Accepts `prompt` (ad-hoc: the server
//!                                encodes it with its resident UMT5) or, in
//!                                gallery mode, a gallery prompt.
//! GET  /api/jobs/<id>            status, per-stage timings, frames decoded so far
//! GET  /api/jobs/<id>/frames?from=N
//!                                binary: u32 LE width, height, first, count; then RGB8
//! GET  /api/jobs/<id>/latents    binary: one safetensors file (`latents`
//!                                `[16, T, H, W]` f32 + shape metadata)
//! ```
//!
//! Tiny profile (`serve --profile tiny`, see docs/tiny.md): Q4 DiT, dense
//! only, size caps (480×272, 33 frames), `tae_chunk` 1, the latents endpoint
//! as the primary output, UMT5 resident on the *server* (unquantized
//! bf16/fp16 by default; `--text-quant q8|q4` are unshipped — no
//! quantised encoder exists, see docs/tiny.md) behind an embedding cache.
//!
//! It binds 127.0.0.1 by default and sends no CORS headers, so other web
//! pages cannot queue jobs on your GPU. `--allow-origin <url>` opens the API
//! to exactly one origin (the hosted demo page) and to nothing else.

use anyhow::{Context, Result, anyhow};
use clap::ValueEnum;
use fastwan_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    rng::Rng,
    schedule::DmdSchedule,
    weights::{SafetensorsDir, Synthetic, missing, tae_manifest, wan_manifest},
};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use fastwan_model::{
    dit::WanDit,
    pipeline::{Event, Options, Pipeline},
    taehv::TaeHv,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

const PAGE: &str = include_str!("../../../web/demo.html");
const KEEP_JOBS: usize = 8;
const MAX_QUEUE: usize = 3;
/// Finished jobs' frames kept in memory at most (an 832×480 clip upscaled ×4
/// is 1.55 GB of RGB): the oldest are dropped first.
const KEEP_BYTES: usize = 4 << 30;

pub enum Weights {
    /// Tiny random model: exercises the engine and the page without a download.
    /// With a gallery, only its prompts are accepted (embeddings stay random):
    /// gallery mode's page without the model.
    Synthetic { gallery: Option<PathBuf> },
    Real {
        transformer: PathBuf,
        tae: PathBuf,
        text: TextSource,
    },
}

pub enum TextSource {
    /// The native UMT5-XXL on the CPU: any prompt.
    Umt5 {
        text_encoder: PathBuf,
        tokenizer: PathBuf,
    },
    /// Precomputed embeddings (`fastwan encode`): only the gallery's prompts,
    /// no text encoder in memory.
    Gallery(PathBuf),
}

/// UMT5 weight precision for the tiny server (`serve --profile tiny`).
/// The client tiny profile never loads UMT5 at all; this only selects
/// which `text_encoder_*` directory the *server* opens. `Fp16` is the
/// shipped default and the only precision with a real encoder behind
/// it. `Q8`/`Q4` are loader-only and UNSHIPPED: no quantised encoder
/// exists — Pruna 0.3.5 HQQ rejects encoder-only UMT5, and on the tiny
/// fixture `q4` did NOT hold parity (rel 0.927, cosine 0.882; `q8` was
/// rel 0.105, cosine 0.9985). See docs/tiny.md.
#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub enum TextQuant {
    /// As downloaded (bf16, ~11.4 GB on disk). Shipped default.
    Fp16,
    /// UNSHIPPED: would open `text_encoder_q8/` (~6.9 GB), if one existed.
    Q8,
    /// UNSHIPPED: would open `text_encoder_q4/` (~4.6 GB), if one existed.
    Q4,
}

impl TextQuant {
    pub fn dir_suffix(self) -> Option<&'static str> {
        match self {
            Self::Fp16 => None,
            Self::Q8 => Some("q8"),
            Self::Q4 => Some("q4"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

pub struct Settings {
    pub addr: String,
    pub weights: Weights,
    pub max_pixels: usize,
    pub max_frames: usize,
    pub tae_chunk: usize,
    /// One web origin (e.g. `https://fastwan.pages.dev`) allowed to call the
    /// API from the browser: CORS plus Chrome's private-network preflight,
    /// for that origin only. `None` = same-origin only (the default).
    pub allow_origin: Option<String>,
    pub attention: Option<fastwan_model::Attention>,
    pub quant: fastwan_core::quant::WeightQuant,
    /// `realesr-animevideov3.safetensors`: offer ×2 / ×4 upscaling.
    pub upscaler: Option<PathBuf>,
    /// Tiny profile: Q4 DiT, dense only, size caps, latents as the primary
    /// output, UMT5 resident on the server behind the embedding cache.
    pub tiny: bool,
    /// On-disk embedding cache (a gallery directory): prompts encoded once
    /// are reused from here on later requests, and fresh encodes are
    /// persisted here. Tiny only.
    pub embed_cache: Option<PathBuf>,
    /// UMT5 precision the tiny server opens (`text_encoder_q8/` etc).
    pub text_quant: TextQuant,
}

impl Settings {
    /// Upscale factors a request may ask for (the synthetic model's tiny
    /// upscaler is ×2).
    fn upscales(&self) -> Vec<usize> {
        match (&self.weights, &self.upscaler) {
            (Weights::Synthetic { .. }, _) => vec![2],
            (_, Some(_)) => vec![2, 4],
            _ => vec![],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Queued,
    Encoding,
    Preparing,
    Denoising,
    Decoding,
    Done,
    Failed,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Queued => "queued",
            Stage::Encoding => "encoding",
            Stage::Preparing => "preparing",
            Stage::Denoising => "denoising",
            Stage::Decoding => "decoding",
            Stage::Done => "done",
            Stage::Failed => "failed",
        }
    }
}

struct Job {
    id: u64,
    prompt: String,
    geometry: Geometry,
    seed: u64,
    stage: Stage,
    tokens: usize,
    encode_s: f64,
    prepare_s: f64,
    steps: Vec<f64>,
    total_steps: usize,
    decode_s: f64,
    started: Option<Instant>,
    total_s: f64,
    width: usize,
    height: usize,
    frames: usize,
    rgb: Vec<u8>,
    error: Option<String>,
    /// 0 = off, else the output scale; frames are stored upscaled.
    upscale: usize,
    upscale_s: f64,
    output: OutputKind,
    /// Latents jobs only: the denoised latent `[C, T, H, W]` f32.
    latents: Option<Vec<f32>>,
    latent_geometry: Option<Geometry>,
    /// Where the embeddings came from: "fresh" | "hit" | "gallery" |
    /// "synthetic" ("" until the job has been encoded).
    cache: String,
    cache_key: String,
}

impl Job {
    fn status(&self) -> Value {
        json!({
            "id": self.id, "prompt": self.prompt, "stage": self.stage.name(), "seed": self.seed,
            "width": self.geometry.width, "height": self.geometry.height, "total_frames": self.geometry.frames,
            "tokens": self.tokens, "encode_s": self.encode_s, "prepare_s": self.prepare_s,
            "steps": self.steps, "total_steps": self.total_steps, "decode_s": self.decode_s,
            "elapsed_s": self.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0),
            "total_s": self.total_s, "frames": self.frames, "error": self.error,
            "upscale": self.upscale, "upscale_s": self.upscale_s,
            "output": self.output.name(), "cache": self.cache, "cache_key": self.cache_key,
            "latent": self.latent_geometry.map(|g| {
                let (lt, lh, lw) = g.latent();
                json!({"channels": 16, "latent_frames": lt, "latent_h": lh, "latent_w": lw})
            }),
        })
    }
}

pub struct Shared {
    jobs: Mutex<Vec<Job>>,
    info: Mutex<Value>,
    next: Mutex<u64>,
}

impl Shared {
    fn with<R>(&self, id: u64, f: impl FnOnce(&mut Job) -> R) -> Option<R> {
        self.jobs
            .lock()
            .unwrap()
            .iter_mut()
            .find(|j| j.id == id)
            .map(f)
    }
}

/// What a job produces: decoded video (the default) or the denoised
/// latent for the decode-only client (`fastwan_core::latent`).
#[derive(Clone, Copy, PartialEq)]
enum OutputKind {
    Video,
    Latents,
}

impl OutputKind {
    fn name(self) -> &'static str {
        match self {
            Self::Video => "video",
            Self::Latents => "latents",
        }
    }
}

/// Where a job's embeddings came from, so a client can tell a cache hit
/// from a fresh encode.
#[derive(Clone, Copy, PartialEq)]
enum EmbedSource {
    /// UMT5 ran for this prompt.
    Fresh,
    /// Served from the in-memory / on-disk cache; UMT5 did not run.
    CacheHit,
    /// Precomputed gallery embeddings.
    Gallery,
    /// The synthetic model's random embeddings.
    Synthetic,
}

impl EmbedSource {
    fn name(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::CacheHit => "hit",
            Self::Gallery => "gallery",
            Self::Synthetic => "synthetic",
        }
    }
}

/// In-memory embedding cache: hash of the normalised prompt → the
/// prompt's real tokens only (tokens×4096 f32, ~0.8 MiB for 50 tokens).
/// LRU, 32 entries / 64 MiB — a repeat prompt never re-runs UMT5.
/// The on-disk side is a gallery directory (`Gallery::add` / `open`);
/// a cache-write failure never fails a request.
struct EmbedCache {
    map: HashMap<u64, (String, Vec<f32>)>,
    order: VecDeque<u64>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl EmbedCache {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_entries: 32,
            max_bytes: 64 << 20,
        }
    }

    /// The cache key: FNV-ish 64-bit hash of `clean_prompt` (HTML entities
    /// unescaped, whitespace collapsed), so "a  red  fox" and "a red fox"
    /// are the same prompt. Stable across restarts for the on-disk side.
    fn key(prompt: &str) -> u64 {
        let mut h = DefaultHasher::new();
        fastwan_text::clean_prompt(prompt).hash(&mut h);
        h.finish()
    }

    fn key_hex(prompt: &str) -> String {
        format!("{:016x}", Self::key(prompt))
    }

    /// A hit also refreshes the entry's LRU position.
    fn get(&mut self, prompt: &str) -> Option<Vec<f32>> {
        let k = Self::key(prompt);
        let v = self.map.get(&k)?.1.clone();
        self.order.retain(|&x| x != k);
        self.order.push_back(k);
        Some(v)
    }

    fn put(&mut self, prompt: &str, embeds: &[f32]) {
        let k = Self::key(prompt);
        if let Some((_, old)) = self.map.remove(&k) {
            self.bytes -= old.len() * 4;
            self.order.retain(|&x| x != k);
        }
        let n = embeds.len() * 4;
        while (self.map.len() >= self.max_entries || self.bytes + n > self.max_bytes)
            && !self.order.is_empty()
        {
            let old = self.order.pop_front().unwrap();
            if let Some((_, v)) = self.map.remove(&old) {
                self.bytes -= v.len() * 4;
            }
        }
        self.map
            .insert(k, (fastwan_text::clean_prompt(prompt), embeds.to_vec()));
        self.order.push_back(k);
        self.bytes += n;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// UMT5 behind the embedding cache: `encode` serves a hit without
/// touching the encoder, and persists a fresh encode to the cache
/// directory in gallery format (best-effort). The encoder itself is
/// loaded once and kept resident — never reloaded per request.
struct CachedEncoder {
    enc: fastwan_text::PromptEncoder,
    cache: EmbedCache,
    cache_dir: Option<PathBuf>,
}

impl CachedEncoder {
    /// `cache_dir`, when set, is pre-warmed from its existing gallery
    /// entries at startup (the 16 built-in prompts are pre-warmed offline
    /// with `fastwan encode --prompt-file web/gallery-prompts.txt
    /// --out-dir <cache-dir>`).
    fn new(enc: fastwan_text::PromptEncoder, cache_dir: Option<PathBuf>) -> Self {
        let mut c = Self {
            enc,
            cache: EmbedCache::new(),
            cache_dir: cache_dir.clone(),
        };
        if let Some(dir) = cache_dir {
            if let Ok(g) = crate::gallery::Gallery::open(&dir) {
                let wcfg = WanConfig::fastwan_1_3b();
                for e in &g.entries {
                    if let Ok(full) = g.embeds(e, &wcfg) {
                        let n = e.tokens * wcfg.text_dim;
                        if full.len() >= n {
                            c.cache.put(&e.prompt, &full[..n]);
                        }
                    }
                }
                if !g.entries.is_empty() {
                    eprintln!(
                        "embed cache: pre-warmed {} prompts from {}",
                        g.entries.len(),
                        dir.display()
                    );
                }
            }
        }
        c
    }

    /// Returns the full `[512, 4096]` zero-padded embeddings, the real
    /// token count, where they came from, and the cache key.
    fn encode(&mut self, prompt: &str) -> Result<(Vec<f32>, usize, EmbedSource, String)> {
        let norm = fastwan_text::clean_prompt(prompt);
        if norm.is_empty() {
            return Err(anyhow!("Write a prompt first."));
        }
        let key = EmbedCache::key_hex(&norm);
        if let Some(real) = self.cache.get(&norm) {
            let tokens = real.len() / WanConfig::fastwan_1_3b().text_dim;
            let mut full = vec![0f32; 512 * 4096];
            full[..real.len()].copy_from_slice(&real);
            return Ok((full, tokens, EmbedSource::CacheHit, key));
        }
        // Strict in the server: a >512-token prompt is an error, not a
        // silent truncation (the default `tokenize()` still truncates for
        // the CLI's `encode` path).
        let tokens = self.enc.token_count(prompt)?;
        if tokens > 512 {
            return Err(anyhow!(
                "This prompt is {tokens} tokens; UMT5 supports at most 512."
            ));
        }
        let t0 = Instant::now();
        let full = self.enc.encode(prompt)?;
        let dim = WanConfig::fastwan_1_3b().text_dim;
        self.cache.put(&norm, &full[..tokens * dim]);
        if let Some(dir) = &self.cache_dir {
            if let Err(e) = crate::gallery::Gallery::add(dir, &norm, tokens, &full, dim) {
                eprintln!("embed cache: could not persist {key}: {e:#}");
            }
        }
        eprintln!(
            "embed cache: miss {key} ({tokens} tokens, {:.2}s)",
            t0.elapsed().as_secs_f64()
        );
        Ok((full, tokens, EmbedSource::Fresh, key))
    }

    /// Tiny-mode startup warm-up: one short encode, discarded, so the
    /// first real request does not pay the first-call cost.
    fn warmup(&mut self) -> Result<f64> {
        let t0 = Instant::now();
        let _ = self.encode("a red fox in a meadow")?;
        Ok(t0.elapsed().as_secs_f64())
    }
}

/// What the engine needs from the prompt side.
enum Text {
    Synthetic {
        len: usize,
        dim: usize,
        only: Option<crate::gallery::Gallery>,
    },
    Umt5(Box<CachedEncoder>),
    Gallery(crate::gallery::Gallery, WanConfig),
}

impl Text {
    /// Full `[512, 4096]` zero-padded embeddings, the real token count,
    /// where they came from, and the cache key.
    fn encode(&mut self, prompt: &str) -> Result<(Vec<f32>, usize, EmbedSource, String)> {
        match self {
            Text::Synthetic { len, dim, only } => {
                if let Some(g) = only {
                    if g.find(prompt).is_none() {
                        return Err(anyhow!(
                            "This engine has no text encoder: pick one of its {} gallery prompts.",
                            g.entries.len()
                        ));
                    }
                }
                let seed = prompt.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
                });
                Ok((
                    Rng::new(seed).normal(*len * *dim),
                    prompt.split_whitespace().count(),
                    EmbedSource::Synthetic,
                    EmbedCache::key_hex(prompt),
                ))
            }
            Text::Umt5(enc) => enc.encode(prompt),
            Text::Gallery(g, cfg) => {
                let e = g.find(prompt).ok_or_else(|| {
                    anyhow!(
                        "This engine has no text encoder: pick one of its {} gallery prompts.",
                        g.entries.len()
                    )
                })?;
                Ok((
                    g.embeds(e, cfg)?,
                    e.tokens,
                    EmbedSource::Gallery,
                    EmbedCache::key_hex(prompt),
                ))
            }
        }
    }
}

/// Loads everything, then runs jobs forever. Runs on the engine thread.
pub fn engine<B: Backend>(
    be: B,
    s: &Settings,
    shared: Arc<Shared>,
    rx: mpsc::Receiver<u64>,
) -> Result<()> {
    let t0 = Instant::now();
    let stage = |what: &str| {
        eprintln!("engine: {what} ({:.1}s)", t0.elapsed().as_secs_f64());
        let mut info = shared.info.lock().unwrap();
        info["loading"] = json!(what);
        info["loading_s"] = json!(t0.elapsed().as_secs_f64());
    };
    stage(&format!("starting on {}", be.name()));
    let (pipe, mut text, model) = match &s.weights {
        Weights::Synthetic { gallery } => {
            // head_dim 32: small, but runs VSA on every backend.
            let (cfg, tcfg) = (WanConfig::tiny_vsa(), TaeConfig::tiny());
            let src = Synthetic { seed: 1 };
            let only = match gallery {
                Some(dir) => {
                    let g = crate::gallery::Gallery::open(dir)?;
                    shared.info.lock().unwrap()["gallery"] =
                        json!(g.entries.iter().map(|e| &e.prompt).collect::<Vec<_>>());
                    Some(g)
                }
                None => None,
            };
            let text = Text::Synthetic {
                len: cfg.text_len,
                dim: cfg.text_dim,
                only,
            };
            let pipe = Pipeline {
                dit: WanDit::load_with(&be, cfg, &src, s.quant)?,
                tae: TaeHv::load(&be, tcfg, &src)?,
                schedule: DmdSchedule::fastwan_1_3b(),
            };
            (
                pipe,
                text,
                "synthetic tiny model (random weights: output is noise)".to_string(),
            )
        }
        Weights::Real {
            transformer,
            tae,
            text,
        } => {
            let cfg = WanConfig::fastwan_1_3b();
            let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy())
                .unwrap_or_else(TaeConfig::taew2_1);
            if tcfg.latent_channels != cfg.out_channels {
                return Err(anyhow!(
                    "{} is not a Wan 2.1 decoder; use taew2_1.safetensors",
                    tae.display()
                ));
            }
            stage("checking the checkpoint");
            let w = SafetensorsDir::open(transformer)?;
            let miss = missing(&w, &wan_manifest(&cfg));
            if !miss.is_empty() {
                return Err(anyhow!(
                    "{} DiT tensors missing, e.g. {:?}",
                    miss.len(),
                    &miss[..miss.len().min(3)]
                ));
            }
            let tw = SafetensorsDir::open(tae)?;
            let miss = missing(&tw, &tae_manifest(&tcfg));
            if !miss.is_empty() {
                return Err(anyhow!(
                    "{} TAEHV tensors missing, e.g. {:?}",
                    miss.len(),
                    &miss[..miss.len().min(3)]
                ));
            }
            let text = match text {
                TextSource::Umt5 {
                    text_encoder,
                    tokenizer,
                } => {
                    stage("opening the text encoder");
                    let enc = fastwan_text::PromptEncoder::open(
                        tokenizer,
                        text_encoder,
                        fastwan_text::Umt5Config::xxl(),
                    )?;
                    Text::Umt5(Box::new(CachedEncoder::new(
                        enc,
                        if s.tiny { s.embed_cache.clone() } else { None },
                    )))
                }
                TextSource::Gallery(dir) => {
                    stage("reading the prompt gallery");
                    let g = crate::gallery::Gallery::open(dir)?;
                    shared.info.lock().unwrap()["gallery"] =
                        json!(g.entries.iter().map(|e| &e.prompt).collect::<Vec<_>>());
                    Text::Gallery(g, cfg.clone())
                }
            };
            let stored = ["ffn.net.0.proj", "attn1.to_q"]
                .iter()
                .find_map(|k| {
                    let k = format!("blocks.0.{k}.weight");
                    ["q4", "q8"]
                        .into_iter()
                        .find(|q| w.contains_raw(&format!("{k}.{q}")))
                })
                .map(|q| if q == "q4" { " · 4-bit" } else { " · int8" })
                .unwrap_or("");
            stage("loading the transformer onto the GPU (1.4B parameters)");
            let dit = WanDit::load_with(&be, cfg, &w, s.quant)?;
            stage("loading the TAEHV decoder");
            let tae = TaeHv::load(&be, tcfg, &tw)?;
            let pipe = Pipeline {
                dit,
                tae,
                schedule: DmdSchedule::fastwan_1_3b(),
            };
            let model = format!(
                "FastWan2.1-T2V-1.3B{stored} · DMD 3 steps · TAEHV{}",
                if matches!(text, Text::Gallery(..)) {
                    " · prompt gallery"
                } else {
                    ""
                }
            );
            (pipe, text, model)
        }
    };
    let mut up = match (&s.weights, &s.upscaler) {
        (Weights::Synthetic { .. }, _) => Some(fastwan_model::upscale::Upscaler::load(
            &be,
            fastwan_model::upscale::UpConfig::tiny(),
            &Synthetic { seed: 2 },
        )?),
        (_, Some(p)) => {
            stage("loading the upscaler");
            Some(crate::upscale::load(&be, p, 4)?)
        }
        _ => None,
    };
    stage("waiting for the GPU");
    be.sync();
    if s.tiny {
        // Tiny-mode warm-up: the first real request must not pay the
        // encoder's first-call cost (and a cold cache shows up in the log
        // now, not in a user's first request).
        if let Text::Umt5(enc) = &mut text {
            match enc.warmup() {
                Ok(secs) => {
                    eprintln!("engine: text warm-up encode {secs:.2}s");
                    let mut info = shared.info.lock().unwrap();
                    info["warmup_encode_s"] = json!(secs);
                }
                Err(e) => eprintln!("engine: text warm-up failed (continuing): {e:#}"),
            }
        }
    }
    {
        let mut info = shared.info.lock().unwrap();
        info["ready"] = json!(true);
        info["model"] = json!(model);
        info["backend"] = json!(be.name());
        info["upscale"] = json!(s.upscales());
        info["load_s"] = json!(t0.elapsed().as_secs_f64());
    }
    eprintln!(
        "engine ready on {} in {:.1}s",
        be.name(),
        t0.elapsed().as_secs_f64()
    );

    for id in rx {
        let Some((prompt, geometry, seed, upscale, output)) = shared.with(id, |j| {
            j.started = Some(Instant::now());
            j.stage = Stage::Encoding;
            (j.prompt.clone(), j.geometry, j.seed, j.upscale, j.output)
        }) else {
            continue;
        };
        if let (Some(u), true) = (up.as_mut(), upscale > 0) {
            u.set_output_scale(upscale)?;
        }
        let t = Instant::now();
        let mut run = || -> Result<()> {
            let (embeds, tokens, source, key) = text.encode(&prompt)?;
            shared.with(id, |j| {
                j.encode_s = t.elapsed().as_secs_f64();
                j.tokens = tokens;
                j.cache = source.name().to_string();
                j.cache_key = key;
                j.stage = Stage::Preparing;
            });
            let opt = Options {
                geometry,
                seed,
                ffn_chunk: usize::MAX,
                tae_chunk: s.tae_chunk,
                attention: s.attention,
            };
            if output == OutputKind::Latents {
                // Primary tiny output: denoise only, no TAEHV decode, no
                // upscale — the client decodes the latent with WebGPU.
                let mut timings = fastwan_model::Timings::default();
                let latent = pipe.denoise(&be, &embeds, &opt, &mut timings)?;
                shared.with(id, |j| {
                    j.prepare_s = timings.prompt_s;
                    j.steps = timings.steps_s;
                    j.total_steps = pipe.schedule.len();
                    j.latents = Some(latent);
                    j.latent_geometry = Some(geometry);
                });
                return Ok(());
            }
            pipe.generate_with(&be, &embeds, &opt, &mut |ev| match ev {
                Event::Prepared { secs } => {
                    shared.with(id, |j| {
                        j.prepare_s = secs;
                        j.total_steps = pipe.schedule.len();
                        j.stage = Stage::Denoising;
                    });
                }
                Event::Step { index, total, secs } => {
                    shared.with(id, |j| {
                        j.steps.push(secs);
                        if index + 1 == total {
                            j.stage = Stage::Decoding;
                        }
                    });
                }
                Event::Frames {
                    count,
                    width,
                    height,
                    rgb,
                    ..
                } => {
                    // Upscaled per decoded chunk, on the device, as it arrives.
                    let tu = Instant::now();
                    let upscaled = match (&up, upscale > 0) {
                        (Some(u), true) => {
                            let words: Vec<u32> = rgb
                                .chunks_exact(3)
                                .map(|p| p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16)
                                .collect();
                            let out = crate::upscale::frames(
                                &be,
                                u,
                                &be.upload_words(&words),
                                count,
                                height,
                                width,
                            );
                            Some((out, width * upscale, height * upscale))
                        }
                        _ => None,
                    };
                    let up_s = tu.elapsed().as_secs_f64();
                    shared.with(id, |j| {
                        match &upscaled {
                            Some((out, w, h)) => {
                                j.width = *w;
                                j.height = *h;
                                j.rgb.extend_from_slice(out);
                                j.upscale_s += up_s;
                            }
                            None => {
                                j.width = width;
                                j.height = height;
                                j.rgb.extend_from_slice(rgb);
                            }
                        }
                        j.frames += count;
                        j.decode_s = j.started.unwrap().elapsed().as_secs_f64()
                            - j.encode_s
                            - j.prepare_s
                            - j.steps.iter().sum::<f64>()
                            - j.upscale_s;
                    });
                }
            })?;
            Ok(())
        };
        let res = run();
        shared.with(id, |j| {
            j.total_s = t.elapsed().as_secs_f64();
            match res {
                Ok(()) => j.stage = Stage::Done,
                Err(e) => {
                    j.stage = Stage::Failed;
                    j.error = Some(format!("{e:#}"));
                }
            }
        });
    }
    Ok(())
}

fn hdr(k: &str, v: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(k, v).expect("valid header")
}

/// Send with the CORS headers for an allowed origin, if this request has one.
fn send<R: std::io::Read>(
    req: tiny_http::Request,
    resp: tiny_http::Response<R>,
    cors: &[tiny_http::Header],
) {
    let mut resp = resp;
    for h in cors {
        resp = resp.with_header(h.clone());
    }
    let _ = req.respond(resp);
}

fn respond_json(req: tiny_http::Request, code: u16, v: &Value, cors: &[tiny_http::Header]) {
    let r = tiny_http::Response::from_string(v.to_string())
        .with_status_code(code)
        .with_header(hdr("Content-Type", "application/json"));
    send(req, r, cors);
}

/// CORS headers when the request's `Origin` is the one allowed origin.
fn cors_for(req: &tiny_http::Request, allow: Option<&str>) -> Vec<tiny_http::Header> {
    let origin = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Origin"))
        .map(|h| h.value.as_str().to_string());
    match (origin, allow) {
        (Some(o), Some(a)) if o.trim_end_matches('/') == a.trim_end_matches('/') => vec![
            hdr("Access-Control-Allow-Origin", &o),
            hdr("Vary", "Origin"),
            hdr("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
            hdr("Access-Control-Allow-Headers", "Content-Type"),
            // Chrome's Private Network Access: a public https page calling 127.0.0.1.
            hdr("Access-Control-Allow-Private-Network", "true"),
            hdr("Access-Control-Max-Age", "600"),
        ],
        _ => Vec::new(),
    }
}

fn parse_request(body: &str, s: &Settings) -> Result<(String, Geometry, u64, usize), String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("body is not JSON: {e}"))?;
    let prompt = v["prompt"].as_str().unwrap_or("").trim().to_string();
    if prompt.is_empty() {
        return Err("Write a prompt first.".into());
    }
    if prompt.chars().count() > 2000 {
        return Err("Prompts are limited to 2000 characters.".into());
    }
    let num = |k: &str, d: u64| v[k].as_u64().unwrap_or(d) as usize;
    // A tiny server defaults a request that omits width/height/frames
    // to the tiny geometry (480×272×33), the same way `generate
    // --profile tiny` defaults the CLI shape: a bare {"prompt", "seed"}
    // request must not fail against the tiny pixel cap with the 832×480
    // default. Explicit sizes are still validated against the caps below.
    let tg = fastwan_core::tiny::tiny_geometry();
    let g = Geometry {
        width: num("width", if s.tiny { tg.width as u64 } else { 832 }),
        height: num("height", if s.tiny { tg.height as u64 } else { 480 }),
        frames: num("frames", if s.tiny { tg.frames as u64 } else { 81 }),
    };
    g.validate(&WanConfig::fastwan_1_3b())
        .map_err(|e| e.to_string())?;
    if g.width * g.height > s.max_pixels {
        return Err(format!(
            "{}×{} is above this engine's limit of {} pixels per frame.",
            g.width, g.height, s.max_pixels
        ));
    }
    if g.frames > s.max_frames {
        return Err(format!(
            "{} frames is above this engine's limit of {}.",
            g.frames, s.max_frames
        ));
    }
    let upscale = v["upscale"].as_u64().unwrap_or(0) as usize;
    if upscale != 0 && !s.upscales().contains(&upscale) {
        return Err(match s.upscales().as_slice() {
            [] => "This engine has no upscaler (start it with --upscaler).".to_string(),
            u => format!(
                "Upscale ×{upscale} is not offered here (only {}).",
                u.iter()
                    .map(|k| format!("×{k}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
    }
    let seed = v["seed"].as_u64().unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64 % 1_000_000_000)
            .unwrap_or(7)
    });
    Ok((prompt, g, seed, upscale))
}

/// The latents request is the video request without the upscaler: the
/// same prompt validation (trim, 2000 chars, geometry limits) and the
/// same seed default. A latents job never upscales.
fn parse_latents_request(body: &str, s: &Settings) -> Result<(String, Geometry, u64), String> {
    let (prompt, g, seed, upscale) = parse_request(body, s)?;
    if upscale != 0 {
        return Err("A latents job has no upscaler: drop `upscale` (decode the latent, then upscale the video).".into());
    }
    Ok((prompt, g, seed))
}

/// The CSRF guard shared by both POST endpoints: a cross-site form or
/// `text/plain` fetch skips the CORS preflight, so check the origin and
/// content type here.
fn check_json_origin(req: &tiny_http::Request, cors: &[tiny_http::Header]) -> Result<(), String> {
    let header = |k: &str| {
        req.headers()
            .iter()
            .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(k))
            .map(|h| h.value.as_str().to_string())
    };
    let json_body = header("Content-Type").is_some_and(|c| c.starts_with("application/json"));
    let origin_ok = match header("Origin") {
        None => true,
        Some(o) => {
            !cors.is_empty()
                // Same origin, direct (http) or behind a TLS proxy / tunnel.
                || header("Host").is_some_and(|h| {
                    o == format!("http://{h}") || o == format!("https://{h}")
                })
        }
    };
    if !json_body || !origin_ok {
        return Err(
            "Requests must be JSON and come from this engine's page or its --allow-origin site."
                .into(),
        );
    }
    Ok(())
}

/// Queue a job (shared by `/api/generate` and `/api/generate-latents`):
/// the queue limit, the id, the eviction of finished jobs whose frames
/// (or latents) are the memory. Returns the job id, or the queue-full
/// message.
fn enqueue(
    shared: &Shared,
    tx: &mpsc::Sender<u64>,
    prompt: String,
    geometry: Geometry,
    seed: u64,
    upscale: usize,
    output: OutputKind,
) -> Result<u64, String> {
    let mut jobs = shared.jobs.lock().unwrap();
    if jobs
        .iter()
        .filter(|j| matches!(j.stage, Stage::Queued))
        .count()
        >= MAX_QUEUE
    {
        return Err("Three clips are already waiting. Try again when one finishes.".into());
    }
    let id = {
        let mut n = shared.next.lock().unwrap();
        *n += 1;
        *n - 1
    };
    jobs.push(Job {
        id,
        prompt,
        geometry,
        seed,
        stage: Stage::Queued,
        tokens: 0,
        encode_s: 0.0,
        prepare_s: 0.0,
        steps: Vec::new(),
        total_steps: 3,
        decode_s: 0.0,
        started: None,
        total_s: 0.0,
        width: 0,
        height: 0,
        frames: 0,
        rgb: Vec::new(),
        error: None,
        upscale,
        upscale_s: 0.0,
        output,
        latents: None,
        latent_geometry: None,
        cache: String::new(),
        cache_key: String::new(),
    });
    // Drop the oldest finished jobs (their frames — or latents — are the
    // memory).
    while jobs.len() > KEEP_JOBS
        || jobs
            .iter()
            .map(|j| j.rgb.len() + j.latents.as_ref().map(|l| l.len() * 4).unwrap_or(0))
            .sum::<usize>()
            > KEEP_BYTES
    {
        match jobs
            .iter()
            .position(|j| matches!(j.stage, Stage::Done | Stage::Failed))
        {
            Some(i) => {
                jobs.remove(i);
            }
            None => break,
        }
    }
    drop(jobs);
    let _ = tx.send(id);
    Ok(id)
}

/// Serve until killed. `start_engine` builds the backend on the engine thread.
pub fn serve(
    s: Settings,
    start_engine: impl FnOnce(&Settings, Arc<Shared>, mpsc::Receiver<u64>) -> Result<()>
    + Send
    + 'static,
) -> Result<()> {
    let shared = Arc::new(Shared {
        jobs: Mutex::new(Vec::new()),
        info: Mutex::new(json!({
            "ready": false, "error": null, "backend": null, "model": null,
            "synthetic": matches!(s.weights, Weights::Synthetic { .. }), "gallery": null,
            "max_pixels": s.max_pixels, "max_frames": s.max_frames, "fps": 16,
            "profile": if s.tiny { "tiny" } else { "standard" },
            "latents": true, "embed_cache": s.embed_cache.is_some(),
            "text_quant": s.text_quant.as_str(),
        })),
        next: Mutex::new(1),
    });
    let (tx, rx) = mpsc::channel::<u64>();
    let server = tiny_http::Server::http(&s.addr).map_err(|e| anyhow!("bind {}: {e}", s.addr))?;
    eprintln!("fastwan demo: http://{}/", s.addr);
    let s = Arc::new(s);
    {
        let (shared, s) = (shared.clone(), s.clone());
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || {
                // A panic (GPU out of memory, a driver validation error, a
                // failed assertion) must reach the page: without this the
                // thread died silently and the page waited for ever.
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    start_engine(&s, shared.clone(), rx)
                }));
                let msg = match run {
                    Ok(Ok(())) => return,
                    Ok(Err(e)) => format!("{e:#}"),
                    Err(p) => format!(
                        "engine crashed: {}",
                        p.downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| p.downcast_ref::<&str>().copied())
                            .unwrap_or("panic")
                    ),
                };
                eprintln!("engine failed: {msg}");
                {
                    let mut info = shared.info.lock().unwrap();
                    info["ready"] = json!(false);
                    info["error"] = json!(msg.clone());
                }
                for j in shared.jobs.lock().unwrap().iter_mut() {
                    if !matches!(j.stage, Stage::Done | Stage::Failed) {
                        j.stage = Stage::Failed;
                        j.error = Some(msg.clone());
                    }
                }
            })
            .context("spawn engine")?;
    }

    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        let (path, query) = url.split_once('?').unwrap_or((&url, ""));
        let method = req.method().clone();
        let cors = cors_for(&req, s.allow_origin.as_deref());
        match (method, path) {
            (tiny_http::Method::Options, _) => {
                let code = if cors.is_empty() { 403 } else { 204 };
                send(req, tiny_http::Response::empty(code), &cors);
            }
            (tiny_http::Method::Get, "/") | (tiny_http::Method::Get, "/index.html") => {
                let h = tiny_http::Header::from_bytes("Content-Type", "text/html; charset=utf-8")
                    .unwrap();
                send(
                    req,
                    tiny_http::Response::from_string(PAGE.replacen(
                        r#"<meta name="fastwan-served" content="">"#,
                        r#"<meta name="fastwan-served" content="engine">"#,
                        1,
                    ))
                    .with_header(h),
                    &cors,
                );
            }
            (tiny_http::Method::Get, "/api/info") => {
                let mut info = shared.info.lock().unwrap().clone();
                let jobs = shared.jobs.lock().unwrap();
                info["queued"] = json!(jobs.iter().filter(|j| j.stage == Stage::Queued).count());
                drop(jobs);
                respond_json(req, 200, &info, &cors);
            }
            (tiny_http::Method::Post, "/api/generate") => {
                if let Err(e) = check_json_origin(&req, &cors) {
                    respond_json(req, 403, &json!({"error": e}), &cors);
                    continue;
                }
                let mut body = String::new();
                if req
                    .as_reader()
                    .take(64 * 1024)
                    .read_to_string(&mut body)
                    .is_err()
                {
                    respond_json(req, 400, &json!({"error": "unreadable body"}), &cors);
                    continue;
                }
                let info = shared.info.lock().unwrap().clone();
                if !info["ready"].as_bool().unwrap_or(false) {
                    let msg = info["error"]
                        .as_str()
                        .map(|e| format!("The engine failed to start: {e}"))
                        .unwrap_or_else(|| {
                            "The engine is still loading the model. Try again in a moment.".into()
                        });
                    respond_json(req, 503, &json!({"error": msg}), &cors);
                    continue;
                }
                // Gallery mode: refuse a prompt it cannot encode now, not
                // after it has waited in the queue.
                let parsed = parse_request(&body, &s).and_then(|r| {
                    let info = shared.info.lock().unwrap();
                    match info["gallery"].as_array() {
                        Some(g) if !g.iter().any(|p| {
                            p.as_str().is_some_and(|p| {
                                p.split_whitespace().eq(r.0.split_whitespace())
                            })
                        }) =>
                        {
                            Err(format!(
                                "This engine has no text encoder: pick one of its {} gallery prompts.",
                                g.len()
                            ))
                        }
                        _ => Ok(r),
                    }
                });
                match parsed {
                    Err(e) => respond_json(req, 400, &json!({"error": e}), &cors),
                    Ok((prompt, geometry, seed, upscale)) => {
                        match enqueue(&shared, &tx, prompt, geometry, seed, upscale, OutputKind::Video) {
                            Err(e) => respond_json(req, 429, &json!({"error": e}), &cors),
                            Ok(id) => respond_json(req, 200, &json!({"id": id, "seed": seed}), &cors),
                        }
                    }
                }
            }
            (tiny_http::Method::Post, "/api/generate-latents") => {
                // Primary tiny output: same guard, same readiness, same
                // gallery check as /api/generate — only the output differs
                // (latents, not decoded video).
                if let Err(e) = check_json_origin(&req, &cors) {
                    respond_json(req, 403, &json!({"error": e}), &cors);
                    continue;
                }
                let mut body = String::new();
                if req
                    .as_reader()
                    .take(64 * 1024)
                    .read_to_string(&mut body)
                    .is_err()
                {
                    respond_json(req, 400, &json!({"error": "unreadable body"}), &cors);
                    continue;
                }
                let info = shared.info.lock().unwrap().clone();
                if !info["ready"].as_bool().unwrap_or(false) {
                    let msg = info["error"]
                        .as_str()
                        .map(|e| format!("The engine failed to start: {e}"))
                        .unwrap_or_else(|| {
                            "The engine is still loading the model. Try again in a moment.".into()
                        });
                    respond_json(req, 503, &json!({"error": msg}), &cors);
                    continue;
                }
                let parsed = parse_latents_request(&body, &s).and_then(|r| {
                    let info = shared.info.lock().unwrap();
                    match info["gallery"].as_array() {
                        Some(g) if !g.iter().any(|p| {
                            p.as_str().is_some_and(|p| {
                                p.split_whitespace().eq(r.0.split_whitespace())
                            })
                        }) =>
                        {
                            Err(format!(
                                "This engine has no text encoder: pick one of its {} gallery prompts.",
                                g.len()
                            ))
                        }
                        _ => Ok(r),
                    }
                });
                match parsed {
                    Err(e) => respond_json(req, 400, &json!({"error": e}), &cors),
                    Ok((prompt, geometry, seed)) => {
                        match enqueue(&shared, &tx, prompt, geometry, seed, 0, OutputKind::Latents) {
                            Err(e) => respond_json(req, 429, &json!({"error": e}), &cors),
                            Ok(id) => respond_json(
                                req,
                                200,
                                &json!({"id": id, "seed": seed, "output": "latents"}),
                                &cors,
                            ),
                        }
                    }
                }
            }
            (tiny_http::Method::Get, p) if p.starts_with("/api/jobs/") => {
                let rest = &p["/api/jobs/".len()..];
                let (id_s, kind) = match rest.strip_suffix("/frames") {
                    Some(i) => (i, "frames"),
                    None => match rest.strip_suffix("/latents") {
                        Some(i) => (i, "latents"),
                        None => (rest, ""),
                    },
                };
                let Ok(id) = id_s.parse::<u64>() else {
                    respond_json(req, 404, &json!({"error": "no such job"}), &cors);
                    continue;
                };
                if kind == "latents" {
                    // One safetensors file, `fastwan_core::latent`: the
                    // decode-only client (fastwan-web `decodeLatents`, or
                    // `fastwan decode-latents`) reads exactly this.
                    let body = shared.with(id, |j| -> Result<Vec<u8>, String> {
                        match (&j.latents, j.latent_geometry) {
                            (Some(latent), Some(g)) => {
                                fastwan_core::latent::to_bytes(latent, &g, j.seed)
                                    .map_err(|e| e.to_string())
                            }
                            _ if j.output != OutputKind::Latents => Err(
                                "This job is a video job, not a latents job (POST /api/generate-latents for latents)."
                                    .into(),
                            ),
                            _ => Err("Latents are not ready yet (poll /api/jobs/<id> first).".into()),
                        }
                    });
                    match body {
                        Some(Ok(b)) => {
                            let h = tiny_http::Header::from_bytes(
                                "Content-Type",
                                "application/octet-stream",
                            )
                            .unwrap();
                            send(req, tiny_http::Response::from_data(b).with_header(h), &cors);
                        }
                        Some(Err(e)) => respond_json(req, 409, &json!({"error": e}), &cors),
                        None => respond_json(req, 404, &json!({"error": "no such job"}), &cors),
                    }
                    continue;
                }
                let frames = kind == "frames";
                if frames {
                    let from = query
                        .split('&')
                        .find_map(|kv| kv.strip_prefix("from="))
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0);
                    let body = shared.with(id, |j| {
                        let px = j.width * j.height * 3;
                        let first = from.min(j.frames);
                        let count = j.frames - first;
                        let mut out = Vec::with_capacity(16 + count * px);
                        for v in [j.width, j.height, first, count] {
                            out.extend_from_slice(&(v as u32).to_le_bytes());
                        }
                        out.extend_from_slice(&j.rgb[first * px..(first + count) * px]);
                        out
                    });
                    match body {
                        Some(b) => {
                            let h = tiny_http::Header::from_bytes(
                                "Content-Type",
                                "application/octet-stream",
                            )
                            .unwrap();
                            send(req, tiny_http::Response::from_data(b).with_header(h), &cors);
                        }
                        None => respond_json(req, 404, &json!({"error": "no such job"}), &cors),
                    }
                } else {
                    match shared.with(id, |j| j.status()) {
                        Some(v) => respond_json(req, 200, &v, &cors),
                        None => respond_json(req, 404, &json!({"error": "no such job"}), &cors),
                    }
                }
            }
            _ => respond_json(req, 404, &json!({"error": "not found"}), &cors),
        }
    }
    Ok(())
}

use std::io::Read as _;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn test_settings() -> Settings {
        Settings {
            addr: "127.0.0.1:0".into(),
            weights: Weights::Synthetic { gallery: None },
            max_pixels: 480 * 272,
            max_frames: 33,
            tae_chunk: 1,
            allow_origin: None,
            attention: None,
            quant: fastwan_core::quant::WeightQuant::Int4 {
                group: 64,
                hqq: true,
                ffn_only: false,
            },
            upscaler: None,
            tiny: true,
            embed_cache: None,
            text_quant: TextQuant::Q8,
        }
    }

    fn test_shared() -> Arc<Shared> {
        Arc::new(Shared {
            jobs: Mutex::new(Vec::new()),
            info: Mutex::new(json!({ "ready": true })),
            next: Mutex::new(1),
        })
    }

    #[test]
    fn embed_cache_key_normalises_whitespace() {
        assert_eq!(
            EmbedCache::key("a  red   fox"),
            EmbedCache::key("a red fox")
        );
        assert_eq!(
            EmbedCache::key_hex("a red fox"),
            EmbedCache::key_hex("a red fox ")
        );
    }

    #[test]
    fn embed_cache_hit_miss_and_lru() {
        let mut c = EmbedCache::new();
        c.max_entries = 2;
        c.put("one", &[1.0, 2.0]);
        c.put("two", &[3.0, 4.0]);
        assert_eq!(c.get("one"), Some(vec![1.0, 2.0]));
        assert_eq!(c.get("three"), None);
        // "one" was touched, so "two" is the oldest and is evicted next.
        c.put("three", &[5.0, 6.0]);
        assert_eq!(c.len(), 2);
        assert!(c.get("two").is_none());
        assert_eq!(c.get("one"), Some(vec![1.0, 2.0]));
        assert_eq!(c.get("three"), Some(vec![5.0, 6.0]));
    }

    #[test]
    fn embed_cache_byte_cap_evicts() {
        let mut c = EmbedCache::new();
        c.max_bytes = 16; // one 4-float entry
        c.put("one", &[1.0, 2.0, 3.0, 4.0]);
        c.put("two", &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(c.len(), 1);
        assert!(c.get("one").is_none());
    }

    #[test]
    fn parse_latents_valid() {
        let s = test_settings();
        let (prompt, g, seed) = parse_latents_request(
            r#"{"prompt": "a red fox", "width": 480, "height": 272, "frames": 33, "seed": 7}"#,
            &s,
        )
        .unwrap();
        assert_eq!(prompt, "a red fox");
        assert_eq!((g.width, g.height, g.frames), (480, 272, 33));
        assert_eq!(seed, 7);
    }

    #[test]
    fn parse_latents_bare_prompt_defaults_to_tiny_geometry() {
        // Regression: a bare {"prompt", "seed"} request hit the 832×480
        // default and was rejected by the tiny pixel cap on the GPU box.
        let s = test_settings();
        let (_prompt, g, seed) =
            parse_latents_request(r#"{"prompt": "a red fox", "seed": 7}"#, &s).unwrap();
        assert_eq!((g.width, g.height, g.frames), (480, 272, 33));
        assert_eq!(seed, 7);
    }

    #[test]
    fn parse_latents_rejects_empty_overlong_upscale_and_oversize() {
        let s = test_settings();
        assert!(parse_latents_request(r#"{"prompt": "   "}"#, &s).is_err());
        let long = "x".repeat(2001);
        assert!(parse_latents_request(&format!(r#"{{"prompt": "{long}"}}"#), &s).is_err());
        assert!(parse_latents_request(
            r#"{"prompt": "a red fox", "upscale": 2}"#,
            &s
        )
        .is_err());
        assert!(parse_latents_request(
            r#"{"prompt": "a red fox", "width": 832, "height": 480, "frames": 81}"#,
            &s
        )
        .is_err());
    }

    #[test]
    fn enqueue_latents_job_reports_output_and_latent_shape() {
        let shared = test_shared();
        let (tx, _rx) = mpsc::channel::<u64>();
        let g = Geometry {
            width: 480,
            height: 272,
            frames: 33,
        };
        let id = enqueue(&shared, &tx, "a red fox".into(), g, 7, 0, OutputKind::Latents).unwrap();
        let v = shared.with(id, |j| j.status()).unwrap();
        assert_eq!(v["output"], "latents");
        assert_eq!(v["cache"], "");
        assert!(v["latent"].is_null());
        // Once the engine stores the latent, the status carries its shape.
        shared.with(id, |j| {
            let (lt, lh, lw) = g.latent();
            j.latents = Some(vec![0.0; 16 * lt * lh * lw]);
            j.latent_geometry = Some(g);
            j.cache = "fresh".into();
            j.cache_key = "0123456789abcdef".into();
        });
        let v = shared.with(id, |j| j.status()).unwrap();
        assert_eq!(v["latent"]["channels"], 16);
        assert_eq!(v["latent"]["latent_frames"], 9);
        assert_eq!(v["latent"]["latent_h"], 34);
        assert_eq!(v["latent"]["latent_w"], 60);
        assert_eq!(v["cache"], "fresh");
    }

    #[test]
    fn enqueue_queue_limit() {
        let shared = test_shared();
        let (tx, _rx) = mpsc::channel::<u64>();
        let g = Geometry {
            width: 480,
            height: 272,
            frames: 33,
        };
        for _ in 0..3 {
            enqueue(&shared, &tx, "a red fox".into(), g, 7, 0, OutputKind::Video).unwrap();
        }
        assert!(enqueue(&shared, &tx, "a red fox".into(), g, 7, 0, OutputKind::Video).is_err());
    }

    /// The page decides "served by the engine" from this marker, which the
    /// GET / handler fills in; if the placeholder drifted, the engine's own
    /// page would offer browser mode and lose its engine.
    #[test]
    fn page_has_the_served_marker() {
        assert_eq!(
            super::PAGE
                .matches(r#"<meta name="fastwan-served" content="">"#)
                .count(),
            1
        );
    }
}
