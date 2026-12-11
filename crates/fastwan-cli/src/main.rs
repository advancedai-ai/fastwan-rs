//! `fastwan`: plan, check, bench and generate FastWan on CPU, WebGPU, CUDA or Metal.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use fastwan_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    plan::{Device, plan},
    schedule::DmdSchedule,
    weights::{SafetensorsDir, Synthetic, missing, tae_manifest, wan_manifest},
};
use fastwan_model::{
    Video,
    dit::WanDit,
    pipeline::{Options, Pipeline},
    taehv::TaeHv,
};
use std::path::{Path, PathBuf};

mod gallery;
mod serve;
mod upscale;
mod worker;

#[derive(Parser)]
#[command(
    name = "fastwan",
    version,
    about = "FastWan text-to-video on CPU, WebGPU, CUDA or Metal"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum BackendKind {
    /// Metal on macOS when built in and a device is present, else CUDA when
    /// built in and a device is present, else WebGPU (Vulkan/DX12/Metal: NVIDIA, AMD, Intel, Apple).
    Auto,
    Cpu,
    Wgpu,
    Cuda,
    /// Native Metal (Apple Silicon Macs only; needs `--features metal`).
    Metal,
}

/// Deployment profile. `standard` is the existing behaviour, unchanged.
/// `tiny` is the stripped 2 GiB profile (`fastwan_core::tiny`): Q4 HQQ
/// weights only, dense path only, precomputed embeddings only, tiny
/// defaults (480×272, 33 frames). It rejects anything that would break
/// the budget instead of silently running a bigger job.
#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
enum Profile {
    Standard,
    Tiny,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum AttnKind {
    /// VSA on a checkpoint that carries to_gate_compress (FastWan) at 81+ frames
    /// (shorter clips decay at the end under VSA), dense otherwise.
    Auto,
    Dense,
    Vsa,
}

#[derive(clap::Args, Clone, Copy)]
struct AttnArgs {
    #[arg(long, value_enum, default_value_t = AttnKind::Auto)]
    attention: AttnKind,
    /// Fraction of key tiles VSA skips (FastVideo's default 0.8).
    #[arg(long, default_value_t = fastwan_core::vsa::DEFAULT_SPARSITY)]
    vsa_sparsity: f64,
    /// DiT block weights on the device: `native` (bf16 / f16), `int8`
    /// (weight-only, per-128-column scales: half the memory), `int4…`,
    /// `fp8` (E4M3 weights and activations, W8A8: FP8 tensor-core GEMMs on
    /// CUDA sm_89+; the same arithmetic in bf16 / f32 elsewhere; opt-in) or
    /// `simB…` (a sub-4-bit quality experiment).
    /// No default here on purpose: `weights()` below resolves it, so
    /// `--profile tiny` implies Q4 HQQ g64 when `--weights` is absent,
    /// while an EXPLICITLY non-Q4 `--weights` is still loudly rejected.
    #[arg(long)]
    weights: Option<fastwan_core::quant::WeightQuant>,
}

impl AttnArgs {
    fn get(&self) -> Option<fastwan_model::Attention> {
        match self.attention {
            AttnKind::Auto => None,
            AttnKind::Dense => Some(fastwan_model::Attention::Dense),
            AttnKind::Vsa => Some(fastwan_model::Attention::Vsa {
                sparsity: self.vsa_sparsity,
            }),
        }
    }

    /// DiT block weights: `--weights` when given, else the tiny default
    /// (Q4 HQQ g64) under `--profile tiny`, else native.
    fn weights(&self, tiny: bool) -> fastwan_core::quant::WeightQuant {
        self.weights.unwrap_or(if tiny {
            fastwan_core::tiny::tiny_quant()
        } else {
            fastwan_core::quant::WeightQuant::Native
        })
    }
}

#[derive(clap::Args, Clone)]
struct Shape {
    #[arg(long, default_value_t = 832)]
    width: usize,
    #[arg(long, default_value_t = 480)]
    height: usize,
    #[arg(long, default_value_t = 81)]
    frames: usize,
}

impl Shape {
    fn geometry(&self) -> Result<Geometry> {
        let g = Geometry {
            width: self.width,
            height: self.height,
            frames: self.frames,
        };
        g.validate(&WanConfig::fastwan_1_3b())?;
        Ok(g)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Memory plan for a device, before allocating anything.
    Plan {
        #[command(flatten)]
        shape: Shape,
        /// Device memory budget.
        #[arg(long, default_value_t = 24.0)]
        vram_gib: f64,
        /// Largest buffer binding (WebGPU adapters cap this), MiB.
        #[arg(long)]
        max_binding_mib: Option<u64>,
        #[arg(long, value_enum, default_value_t = BackendKind::Cuda)]
        backend: BackendKind,
        /// `tiny` prints the tiny profile's exact Q4 budget instead.
        #[arg(long, value_enum, default_value_t = Profile::Standard)]
        profile: Profile,
    },
    /// Every op and the tiny model against the CPU reference.
    Check {
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
    },
    /// Time the DMD steps (and decode) with synthetic weights at a real geometry.
    Bench {
        #[command(flatten)]
        shape: Shape,
        #[command(flatten)]
        attn: AttnArgs,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// DiT layers to build (30 for the real model; fewer for a quick look).
        #[arg(long, default_value_t = 30)]
        layers: usize,
        #[arg(long, default_value_t = false)]
        decode: bool,
    },
    /// Run the local engine and the prompt-to-clip demo page.
    Serve {
        #[arg(long, default_value = "127.0.0.1:7860")]
        addr: String,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        #[command(flatten)]
        attn: AttnArgs,
        /// A FastVideo/FastWan2.1-T2V-1.3B-Diffusers download (transformer/,
        /// text_encoder/, tokenizer/); TAEHV is read from <dir>/taew2_1.safetensors
        /// unless --tae says otherwise.
        #[arg(long, required_unless_present = "synthetic")]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        tae: Option<PathBuf>,
        /// The DiT checkpoint to load instead of <model-dir>/transformer, e.g. a
        /// `fastwan quantize` file.
        #[arg(long)]
        transformer: Option<PathBuf>,
        /// Run without the text encoder: only these precomputed prompts
        /// (`fastwan encode`); <model-dir> then needs no text_encoder/.
        #[arg(long)]
        gallery: Option<PathBuf>,
        /// Tiny random model: test the engine and page without weights.
        #[arg(long, default_value_t = false)]
        synthetic: bool,
        /// Largest frame the page may ask for, in pixels (832×480 = 399360).
        #[arg(long, default_value_t = 832 * 480)]
        max_pixels: usize,
        #[arg(long, default_value_t = 81)]
        max_frames: usize,
        #[arg(long, default_value_t = 2)]
        tae_chunk: usize,
        /// Let one web origin call this engine from the browser, e.g.
        /// https://fastwan.pages.dev for the hosted demo page.
        #[arg(long)]
        allow_origin: Option<String>,
        /// Offer ×2 / ×4 upscaling with this Real-ESRGAN compact model
        /// (`realesr-animevideov3.safetensors`).
        #[arg(long)]
        upscaler: Option<PathBuf>,
        /// Tiny server profile: Q4 DiT, dense only, tiny size caps, the
        /// latents endpoint as the primary output. See docs/tiny.md.
        #[arg(long, value_enum, default_value_t = Profile::Standard)]
        profile: Profile,
        /// UMT5 precision for the tiny server: which `text_encoder_*`
        /// directory to open (`q8` = `text_encoder_q8/`, `q4` =
        /// `text_encoder_q4/`). Tiny defaults to `fp16` (unquantized);
        /// `q8`/`q4` are unshipped — no quantised encoder exists yet,
        /// see docs/tiny.md. Missing quantized weights are a loud error.
        #[arg(long, value_enum)]
        text_quant: Option<serve::TextQuant>,
        /// On-disk embedding cache (a gallery directory): prompts encoded
        /// once are reused from here on later requests, and fresh encodes
        /// are persisted here. Tiny only.
        #[arg(long)]
        embed_cache: Option<PathBuf>,
        /// Warm the text encoder at startup: page the UMT5 weights in and
        /// run a first encode, so the first real prompt is warm (~2 s)
        /// instead of cold (~60 s). Tiny warms by default; standard does
        /// not. No-op (with a log line) on gallery/synthetic engines.
        #[arg(long, default_value_t = false)]
        warm_encoder: bool,
        /// Prompts to pre-encode at startup (repeatable; implies
        /// --warm-encoder). Each lands in the embedding cache. A bad
        /// prompt is skipped with a warning, never a startup failure.
        #[arg(long = "warm-prompt")]
        warm_prompt: Vec<String>,
        /// Skip the startup encoder warm-up (tiny's default). Conflicts
        /// with --warm-encoder / --warm-prompt.
        #[arg(long, default_value_t = false, conflicts_with_all = ["warm_encoder", "warm_prompt"])]
        no_warm_encoder: bool,
    },
    /// Write a quantized copy of the DiT: block linears as int8 / 4-bit codes,
    /// everything else f16 (the browser download format; see
    /// `fastwan_core::export`). Load it with --transformer like the original.
    Quantize {
        /// The checkpoint's `transformer/` directory.
        #[arg(long)]
        transformer: PathBuf,
        /// native (all f16) | int8 | int4[-hqq][-gN][-ffn], e.g. int4-hqq-g64.
        #[arg(long)]
        weights: fastwan_core::quant::WeightQuant,
        #[arg(long)]
        out: PathBuf,
    },
    /// Encode prompts once with the native UMT5 and store their embeddings as
    /// a gallery, so `serve --gallery` / `generate --embeds` run without the
    /// 11 GB text encoder.
    Encode {
        /// A FastWan download with text_encoder/ and tokenizer/.
        #[arg(long)]
        model_dir: PathBuf,
        /// A prompt (repeat for several).
        #[arg(long = "prompt")]
        prompts: Vec<String>,
        /// A text file with one prompt per line (blank lines and `#` lines skipped).
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// The gallery directory (created; existing prompts are kept).
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Generate a clip from precomputed UMT5 prompt embeddings.
    Generate {
        #[command(flatten)]
        shape: Shape,
        #[command(flatten)]
        attn: AttnArgs,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// The checkpoint's `transformer/` directory (Diffusers safetensors).
        #[arg(long)]
        transformer: PathBuf,
        /// `taew2_1.safetensors`.
        #[arg(long)]
        tae: PathBuf,
        /// safetensors holding `prompt_embeds` `[L, 4096]` (scripts/encode_prompt.py).
        #[arg(long, required_unless_present = "prompt")]
        embeds: Option<PathBuf>,
        /// Encode this prompt with the native UMT5 (needs --text-encoder and --tokenizer;
        /// enforced in code, not by clap, so `--profile tiny` can reject
        /// --prompt with the tiny error instead of a missing-argument error).
        #[arg(long)]
        prompt: Option<String>,
        /// The checkpoint's `text_encoder/` directory.
        #[arg(long)]
        text_encoder: Option<PathBuf>,
        /// `tokenizer/tokenizer.json`.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Generate this many times (same seed) and report each; the first run
        /// includes shader / kernel compilation.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value = "out.y4m")]
        out: PathBuf,
        #[arg(long)]
        ffn_chunk: Option<usize>,
        #[arg(long, default_value_t = 2)]
        tae_chunk: usize,
        /// Upscale after decoding with Real-ESRGAN's compact video model
        /// (`realesr-animevideov3.safetensors`; scripts/upscale/convert_esrgan.py).
        /// Long videos (--causal) upscale each block as it is decoded.
        #[arg(long)]
        upscale: Option<PathBuf>,
        /// Upscale factor: 4, or 2 (the ×4 network, then a 2×2 box filter on
        /// the GPU; about the same cost, a quarter of the pixels).
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(2..=4))]
        upscale_x: u8,
        /// Causal rollout: 3-latent-frame blocks over a rolling K/V cache, any
        /// --frames, streamed to --out as each block decodes. Needs a
        /// causally-trained checkpoint as --transformer (NOT the dense FastVideo
        /// DMD weights: never trained for causal attention, the rollout
        /// degenerates to noise, then black, while returning 0). Window:
        /// gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt; memrope:
        /// xzxxntxdy/History-Forcing dmd/model.pt; convert either with
        /// `python3 -I scripts/convert_self_forcing.py <model.pt> <out.safetensors>`.
        #[arg(long, default_value_t = false)]
        causal: bool,
        /// Causal: latent frames the K/V cache holds (sink and block included).
        #[arg(long, default_value_t = 12)]
        cache_frames: usize,
        /// Causal: first latent frames kept in the cache for the whole video.
        #[arg(long, default_value_t = 3)]
        sink_frames: usize,
        /// Causal: what the full cache keeps. `memrope` is History Forcing's
        /// memory (its checkpoint: xzxxntxdy/History-Forcing dmd/model.pt,
        /// converted with scripts/convert_self_forcing.py): 2 EMA frames after
        /// the sink, unrotated keys rotated at their slot (block-relative RoPE).
        #[arg(long, value_enum, default_value_t = CausalMemory::Window)]
        memory: CausalMemory,
        /// A LoRA adapter on the block linears, kept as an unmerged branch:
        /// `file.safetensors[:strength]`, repeatable. Wan or Diffusers names
        /// (LongLive-Plug's `generator_lora_lightx2v.safetensors`, its CFG
        /// `adapter_model.safetensors:0.5`).
        #[arg(long = "adapter")]
        adapters: Vec<String>,
        /// The sampler: FastWan's DMD ladder, or LongLive-Plug's four Euler
        /// steps for its Wan2.1-T2V-14B few-step LoRA (shift 5, no CFG).
        #[arg(long, value_enum, default_value_t = ScheduleKind::Fastwan)]
        schedule: ScheduleKind,
        /// Tiny generation profile: Q4 HQQ, dense only, precomputed
        /// embeddings only, 480×272×33 by default. See docs/tiny.md.
        #[arg(long, value_enum, default_value_t = Profile::Standard)]
        profile: Profile,
    },
    /// Decode a latent file (`fastwan_core::latent`: the tiny server's
    /// `/api/jobs/<id>/latents` output) to video with the TAEHV decoder
    /// only — no DiT, no UMT5.
    DecodeLatents {
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// `taew2_1.safetensors`.
        #[arg(long)]
        tae: PathBuf,
        /// Latent file (safetensors, `latents` `[16, T, H, W]` f32).
        #[arg(long)]
        latents: PathBuf,
        #[arg(long, default_value = "out.y4m")]
        out: PathBuf,
        /// Latent frames per decode chunk (1 = smallest peak, the default).
        #[arg(long, default_value_t = 1)]
        tae_chunk: usize,
    },
    /// Check a tiny bundle before shipping it: lists exactly what ships
    /// (Q4 DiT, TAEHV, binary is not checked here, embeddings), verifies
    /// what must be excluded (UMT5 weights, FP16/Q8 DiT), and prints the
    /// tiny VRAM budget. Exits non-zero on any failure.
    TinyCheck {
        /// The DiT checkpoint: a `fastwan quantize --weights int4-hqq-g64`
        /// file, or a transformer directory (checked for stored Q4).
        #[arg(long)]
        transformer: PathBuf,
        /// `taew2_1.safetensors`.
        #[arg(long)]
        tae: PathBuf,
        /// One precomputed embeddings file (`prompt_embeds` safetensors).
        #[arg(long)]
        embeds: Option<PathBuf>,
        /// A gallery directory (`gallery.json` + per-prompt safetensors).
        #[arg(long)]
        gallery: Option<PathBuf>,
    },
    /// RunPod serverless worker: take jobs (`{"args": [...], "uploads": {...}}`),
    /// run `fastwan <args>` for each, PUT the named outputs, post the result.
    Worker {
        /// Run this one job (a JSON file: the job's input) without RunPod.
        #[arg(long)]
        test_input: Option<PathBuf>,
        /// Where each job gets its own working directory.
        #[arg(long, default_value = "/tmp/fastwan-jobs")]
        work_dir: PathBuf,
    },
}

/// `generate --schedule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum ScheduleKind {
    /// FastWan 2.1's 3-step DMD (1000 / 757 / 522, fresh noise between).
    Fastwan,
    /// LongLive-Plug's few-step LoRA on Wan2.1-T2V-14B: 1000 / 750 / 500 /
    /// 250 shifted 5 (σ 1 / 0.9375 / 0.833 / 0.625), Euler steps.
    LonglivePlug,
}

impl ScheduleKind {
    fn schedule(self) -> DmdSchedule {
        match self {
            ScheduleKind::Fastwan => DmdSchedule::fastwan_1_3b(),
            ScheduleKind::LonglivePlug => DmdSchedule::longlive_plug_wan(),
        }
    }
}

/// `generate --causal --memory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CausalMemory {
    /// Sink + rolling window (Self-Forcing, LongLive).
    Window,
    /// MemRoPE: sink + long / short EMA memory frames + recent window.
    Memrope,
}

/// Run `f` with the selected backend.
macro_rules! with_backend {
    ($kind:expr, |$be:ident| $body:expr) => {{
        let kind = resolve($kind);
        match kind {
            BackendKind::Auto => unreachable!(),
            BackendKind::Cpu => {
                let $be = fastwan_cpu::Cpu;
                $body
            }
            BackendKind::Wgpu => {
                let $be = fastwan_wgpu::Wgpu::new().map_err(|e| anyhow::anyhow!("{e}"))?;
                if $be.is_software() && !allow_software() {
                    bail!(
                        "WebGPU found only a software rasterizer ({}): the GPU's Vulkan/DX12/Metal driver did not load. \
                         Fix the driver, or set FASTWAN_ALLOW_SOFTWARE=1 to run on the CPU rasterizer anyway",
                        $be.adapter_info().name
                    );
                }
                $body
            }
            BackendKind::Cuda => {
                #[cfg(any(feature = "cuda", feature = "cuda-13"))]
                {
                    let $be = fastwan_cuda::Cuda::new(0).map_err(|e| anyhow::anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
                {
                    bail!("built without CUDA: cargo build --release --features cuda")
                }
            }
            BackendKind::Metal => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    let $be = fastwan_metal::Metal::new().map_err(|e| anyhow::anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                {
                    bail!("built without Metal: cargo build --release --features metal (macOS only)")
                }
            }
        }
    }};
}

/// Software WebGPU adapters are refused unless asked for; `check` always
/// allows them (it compares against the CPU reference, not a clock).
fn allow_software() -> bool {
    std::env::var("FASTWAN_ALLOW_SOFTWARE").is_ok_and(|v| v == "1")
        || ALLOW_SW.load(std::sync::atomic::Ordering::Relaxed)
}
static ALLOW_SW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn resolve(kind: BackendKind) -> BackendKind {
    if kind != BackendKind::Auto {
        return kind;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if fastwan_metal::Metal::available() {
        return BackendKind::Metal;
    }
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    if fastwan_cuda::Cuda::new(0).is_ok() {
        return BackendKind::Cuda;
    }
    BackendKind::Wgpu
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if matches!(cli.cmd, Cmd::Check { .. } | Cmd::Plan { .. }) {
        ALLOW_SW.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    match cli.cmd {
        Cmd::Plan {
            shape,
            vram_gib,
            max_binding_mib,
            backend,
            profile,
        } => {
            if profile == Profile::Tiny {
                // Exact Q4 bytes, not the uniform weight_bytes `plan()`
                // assumes: the number the tiny profile actually ships.
                let b = fastwan_core::tiny::budget();
                print!("{b}");
                let b16 = fastwan_core::tiny::budget_for(
                    fastwan_core::tiny::tiny_geometry(),
                    2,
                    true,
                    usize::MAX,
                );
                println!("--- bf16 activations (CUDA) ---");
                print!("{b16}");
                return Ok(());
            }
            let act = if backend == BackendKind::Cuda { 2 } else { 4 };
            let mut dev = Device::gib(vram_gib, 2, act);
            if let Some(m) = max_binding_mib {
                dev.max_binding_bytes = m << 20;
            }
            let p = plan(
                &WanConfig::fastwan_1_3b(),
                &TaeConfig::taew2_1(),
                &shape.geometry()?,
                &dev,
            );
            print!("{p}");
        }
        Cmd::Check { backend } => with_backend!(backend, |be| check(&be, resolve(backend))?),
        Cmd::Bench {
            attn,
            shape,
            backend,
            layers,
            decode,
        } => {
            with_backend!(backend, |be| bench(
                &be,
                &shape.geometry()?,
                layers,
                decode,
                attn.get(),
                attn.weights(false)
            )?)
        }
        Cmd::Serve {
            attn,
            addr,
            backend,
            model_dir,
            tae,
            transformer,
            gallery,
            synthetic,
            max_pixels,
            max_frames,
            tae_chunk,
            allow_origin,
            upscaler,
            profile,
            text_quant,
            embed_cache,
            warm_encoder,
            warm_prompt,
            no_warm_encoder,
        } => {
            let tiny = profile == Profile::Tiny;
            // Startup warm-up policy: --no-warm-encoder skips it outright;
            // --warm-encoder / --warm-prompt force it in both profiles
            // (an empty list means the default prompt); otherwise tiny
            // warms by default and standard does not.
            let warm = if no_warm_encoder {
                serve::Warm::Off
            } else if warm_encoder || !warm_prompt.is_empty() {
                serve::Warm::Prompts(warm_prompt)
            } else {
                serve::Warm::Auto
            };
            // --profile tiny implies Q4 when --weights is absent; an
            // explicit non-Q4 --weights is still rejected below.
            let w = attn.weights(tiny);
            if tiny {
                if w != fastwan_core::tiny::tiny_quant() {
                    bail!(
                        "serve --profile tiny needs --weights int4-hqq-g64, got {} (make one with: fastwan quantize --transformer <dir> --weights int4-hqq-g64 --out <file>)",
                        w
                    );
                }
                if matches!(attn.get(), Some(fastwan_model::Attention::Vsa { .. })) {
                    bail!("serve --profile tiny is dense only: --attention vsa is rejected");
                }
                if upscaler.is_some() {
                    bail!("serve --profile tiny has no upscaler: drop --upscaler");
                }
                if synthetic && gallery.is_none() && embed_cache.is_none() {
                    // Synthetic tiny is fine on its own; nothing to check.
                }
            }
            let weights = if synthetic {
                serve::Weights::Synthetic { gallery }
            } else {
                let d = model_dir.expect("clap requires --model-dir");
                // Tiny server text precision: q8/q4 would open the sibling
                // `text_encoder_q8/` / `text_encoder_q4/` directory;
                // fp16 opens `text_encoder/` as usual. A missing quantized
                // directory is a loud error here, not a silent FP16 fallback.
                // Shipped default is unquantized FP16 in both profiles:
                // no quantised UMT5 encoder exists (Pruna HQQ rejects
                // encoder-only UMT5; see docs/tiny.md). An explicit
                // --text-quant q8/q4 still fails loudly below if the
                // directory is missing — never a silent FP16 fallback.
                let tq = text_quant.unwrap_or(serve::TextQuant::Fp16);
                let text_encoder_dir = match (tiny, tq.dir_suffix()) {
                    (_, Some(suffix)) => {
                        let p = d.join(format!("text_encoder_{suffix}"));
                        if !p.is_dir() {
                            bail!(
                                "quantised text encoder not found: {} (q{} encoders are not shipped in this release — the Pruna HQQ route is dead, see docs/tiny.md; drop --text-quant for FP16, the shipped default)",
                                p.display(),
                                if tq == serve::TextQuant::Q8 { 8 } else { 4 }
                            );
                        }
                        p
                    }
                    _ => d.join("text_encoder"),
                };
                serve::Weights::Real {
                    transformer: transformer.unwrap_or_else(|| d.join("transformer")),
                    text: match gallery {
                        Some(g) => serve::TextSource::Gallery(g),
                        None => serve::TextSource::Umt5 {
                            text_encoder: text_encoder_dir,
                            tokenizer: d.join("tokenizer").join("tokenizer.json"),
                        },
                    },
                    tae: tae.unwrap_or_else(|| d.join("taew2_1.safetensors")),
                }
            };
            let settings = serve::Settings {
                addr,
                weights,
                max_pixels: if tiny {
                    max_pixels.min(fastwan_core::tiny::TINY_WIDTH * fastwan_core::tiny::TINY_HEIGHT)
                } else {
                    max_pixels
                },
                max_frames: if tiny {
                    max_frames.min(fastwan_core::tiny::TINY_FRAMES)
                } else {
                    max_frames
                },
                tae_chunk: if tiny { 1 } else { tae_chunk },
                allow_origin,
                attention: attn.get(),
                quant: w,
                upscaler,
                tiny,
                embed_cache,
                text_quant: text_quant.unwrap_or(serve::TextQuant::Fp16),
                warm,
            };
            serve::serve(settings, move |s, shared, rx| {
                with_backend!(backend, |be| serve::engine(be, s, shared, rx))
            })?;
        }
        Cmd::Encode {
            model_dir,
            mut prompts,
            prompt_file,
            out_dir,
        } => {
            if let Some(f) = prompt_file {
                let text =
                    std::fs::read_to_string(&f).with_context(|| format!("read {}", f.display()))?;
                prompts.extend(
                    text.lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty() && !l.starts_with('#'))
                        .map(str::to_string),
                );
            }
            if prompts.is_empty() {
                bail!("give --prompt (repeatable) or --prompt-file");
            }
            let t0 = std::time::Instant::now();
            let enc = fastwan_text::PromptEncoder::open(
                &model_dir.join("tokenizer").join("tokenizer.json"),
                &model_dir.join("text_encoder"),
                fastwan_text::Umt5Config::xxl(),
            )?;
            println!("umt5 opened in {:.1}s", t0.elapsed().as_secs_f64());
            let dim = WanConfig::fastwan_1_3b().text_dim;
            for p in &prompts {
                let t = std::time::Instant::now();
                let tokens = enc.tokenize(p)?.len();
                let e = enc.encode(p)?;
                let entry = gallery::Gallery::add(&out_dir, p, tokens, &e, dim)?;
                println!(
                    "{} ({tokens} tokens, {:.1}s): {p}",
                    entry.file,
                    t.elapsed().as_secs_f64()
                );
            }
            println!("gallery: {}", out_dir.join("gallery.json").display());
        }
        Cmd::Quantize {
            transformer,
            weights,
            out,
        } => {
            // `native` writes every tensor as f16 (the browser's f16 option).
            let t0 = std::time::Instant::now();
            let src = SafetensorsDir::open(&transformer)?;
            let cfg = src.wan_config().unwrap_or_else(WanConfig::fastwan_1_3b);
            let miss = missing(&src, &wan_manifest(&cfg));
            if !miss.is_empty() {
                bail!(
                    "{} tensors missing, e.g. {:?}",
                    miss.len(),
                    &miss[..miss.len().min(3)]
                );
            }
            let tensors = fastwan_core::export::quantize_dit(&src, &cfg, weights)?;
            let bytes: usize = tensors.iter().map(|t| t.3.len()).sum();
            fastwan_core::export::write(&out, &tensors, fastwan_core::export::metadata(weights))?;
            let src_bytes: u64 = if transformer.is_file() {
                std::fs::metadata(&transformer)?.len()
            } else {
                std::fs::read_dir(&transformer)?
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum()
            };
            println!(
                "{weights}: {} tensors, {:.3} GB (source {:.3} GB) -> {} in {:.1}s",
                tensors.len(),
                bytes as f64 / 1e9,
                src_bytes as f64 / 1e9,
                out.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Generate {
            attn,
            shape,
            backend,
            transformer,
            tae,
            embeds,
            prompt,
            text_encoder,
            tokenizer,
            runs,
            seed,
            out,
            ffn_chunk,
            tae_chunk,
            upscale,
            upscale_x,
            causal,
            cache_frames,
            sink_frames,
            memory,
            adapters,
            schedule,
            profile,
        } => {
            let tiny = profile == Profile::Tiny;
            // --profile tiny implies Q4 when --weights is absent; an
            // explicit non-Q4 --weights is still rejected by validate().
            let w = attn.weights(tiny);
            // Tiny defaults are the 480×272×33 the repo already serves; a
            // caller who passes the clap defaults (832×480×81) has not
            // asked for a size, so they get the tiny defaults, and any
            // other explicit size must still fit the 2 GiB budget.
            let g = if tiny && shape.width == 832 && shape.height == 480 && shape.frames == 81 {
                fastwan_core::tiny::tiny_geometry()
            } else {
                shape.geometry()?
            };
            if tiny {
                let req = fastwan_core::tiny::TinyRequest {
                    quant: w,
                    causal,
                    vsa: matches!(attn.get(), Some(fastwan_model::Attention::Vsa { .. })),
                    text_encoder: prompt.is_some() || text_encoder.is_some() || tokenizer.is_some(),
                    embeds: embeds.is_some(),
                    upscale: upscale.is_some(),
                    geometry: g,
                    act_bytes: if backend == BackendKind::Cuda { 2 } else { 4 },
                };
                let b = fastwan_core::tiny::validate(&req).map_err(anyhow::Error::msg)?;
                eprintln!("tiny profile:\n{b}");
            }
            if prompt.is_some() && (text_encoder.is_none() || tokenizer.is_none()) {
                bail!("--prompt needs --text-encoder <dir> and --tokenizer <tokenizer.json>");
            }
            let cfg = WanConfig::fastwan_1_3b();
            let e = match (prompt, embeds) {
                (Some(p), _) => {
                    let t0 = std::time::Instant::now();
                    let enc = fastwan_text::PromptEncoder::open(
                        tokenizer.as_deref().expect("clap requires --tokenizer"),
                        text_encoder
                            .as_deref()
                            .expect("clap requires --text-encoder"),
                        fastwan_text::Umt5Config::xxl(),
                    )?;
                    let n = enc.tokenize(&p)?.len();
                    let e = enc.encode(&p)?;
                    println!(
                        "umt5 (cpu) {n} tokens in {:.2}s",
                        t0.elapsed().as_secs_f64()
                    );
                    e
                }
                (None, Some(path)) => gallery::load_embeds(&path, &cfg)?,
                (None, None) => bail!("give --prompt or --embeds"),
            };
            if causal {
                if runs > 1 {
                    bail!("--causal does not take --runs");
                }
                if !adapters.is_empty() || schedule != ScheduleKind::Fastwan {
                    bail!("--causal runs its own checkpoint's schedule and takes no --adapter");
                }
                let mut ccfg = match memory {
                    CausalMemory::Window => fastwan_model::causal::CausalConfig::self_forcing(),
                    CausalMemory::Memrope => fastwan_model::causal::CausalConfig::history_forcing(),
                };
                ccfg.cache_frames(cache_frames, sink_frames);
                return with_backend!(backend, |be| generate_causal(
                    &be,
                    &g,
                    &transformer,
                    &tae,
                    &e,
                    seed,
                    &out,
                    ffn_chunk,
                    ccfg,
                    w,
                    upscale.as_deref().map(|p| (p, upscale_x as usize)),
                ));
            }
            with_backend!(backend, |be| generate(
                &be,
                &g,
                &transformer,
                &tae,
                &e,
                seed,
                &out,
                ffn_chunk,
                if tiny { 1 } else { tae_chunk },
                runs,
                attn.get(),
                w,
                upscale.as_deref().map(|p| (p, upscale_x as usize)),
                &adapters,
                schedule,
            )?)
        }
        Cmd::DecodeLatents {
            backend,
            tae,
            latents,
            out,
            tae_chunk,
        } => with_backend!(backend, |be| decode_latents(
            &be, &tae, &latents, &out, tae_chunk
        )?),
        Cmd::TinyCheck {
            transformer,
            tae,
            embeds,
            gallery,
        } => tiny_check(&transformer, &tae, embeds.as_deref(), gallery.as_deref())?,
        Cmd::Worker {
            test_input,
            work_dir,
        } => worker::run(test_input, work_dir)?,
    }
    Ok(())
}

fn check<B: Backend>(be: &B, kind: BackendKind) -> Result<()> {
    println!("{}", be.name());
    // bf16 activations on CUDA: ~3 significant digits per op.
    // f16 math on WebGPU: ~3 significant digits in the 16-term partial sums.
    let wgpu_f16 = kind == BackendKind::Wgpu && be.name().ends_with("+f16");
    let tol = if kind == BackendKind::Cuda {
        3e-2
    } else if wgpu_f16 {
        1e-2
    } else {
        2e-3
    };
    let res = fastwan_model::check::run_all(be, tol);
    let mut bad = 0;
    for r in &res {
        println!(
            "{:<48} rel {:.2e}  {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        bad += (!r.ok) as usize;
    }
    if bad > 0 {
        bail!("{bad} of {} checks failed (tolerance {tol:e})", res.len());
    }
    println!("all {} checks pass (tolerance {tol:e})", res.len());
    Ok(())
}

fn bench<B: Backend>(
    be: &B,
    g: &Geometry,
    layers: usize,
    decode: bool,
    attention: Option<fastwan_model::Attention>,
    quant: fastwan_core::quant::WeightQuant,
) -> Result<()> {
    let cfg = WanConfig {
        layers,
        ..WanConfig::fastwan_1_3b()
    };
    println!(
        "{}  |  {}x{}x{}  {} tokens  {} layers",
        be.name(),
        g.width,
        g.height,
        g.frames,
        g.tokens(&cfg),
        layers
    );
    let src = Synthetic { seed: 1 };
    let t0 = std::time::Instant::now();
    let pipe = Pipeline {
        dit: WanDit::load_with(be, cfg.clone(), &src, quant)?,
        tae: TaeHv::load(be, TaeConfig::taew2_1(), &src)?,
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    println!("load (synthetic) {:.2}s", t0.elapsed().as_secs_f64());
    let embeds = vec![0.0; cfg.text_len * cfg.text_dim];
    let opt = Options {
        geometry: *g,
        seed: 7,
        ffn_chunk: usize::MAX,
        tae_chunk: 2,
        attention,
    };
    let mut t = fastwan_model::Timings::default();
    be.profile_reset();
    let latent = pipe.denoise(be, &embeds, &opt, &mut t)?;
    if let Some(r) = be.profile_report() {
        print!("denoise {r}");
    }
    println!("prompt prep {:.3}s", t.prompt_s);
    for (i, s) in t.steps_s.iter().enumerate() {
        println!(
            "step {i} {:.3}s  ({:.1} ms/layer)",
            s,
            s * 1e3 / layers as f64
        );
    }
    println!(
        "denoise {:.3}s; scaled to 30 layers ≈ {:.2}s",
        t.denoise_s(),
        t.denoise_s() * 30.0 / layers as f64
    );
    if decode {
        be.profile_reset();
        let v = pipe.decode(be, &latent, g, opt.tae_chunk, &mut t);
        if let Some(r) = be.profile_report() {
            print!("decode {r}");
        }
        println!(
            "decode (TAEHV) {:.3}s -> {} frames {}x{}",
            t.decode_s, v.frames, v.width, v.height
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn generate<B: Backend>(
    be: &B,
    g: &Geometry,
    transformer: &Path,
    tae: &Path,
    e: &[f32],
    seed: u64,
    out: &Path,
    ffn_chunk: Option<usize>,
    tae_chunk: usize,
    runs: usize,
    attention: Option<fastwan_model::Attention>,
    quant: fastwan_core::quant::WeightQuant,
    upscale: Option<(&Path, usize)>,
    adapters: &[String],
    schedule: ScheduleKind,
) -> Result<()> {
    let wsrc = SafetensorsDir::open(transformer)?;
    let cfg = wsrc.wan_config().unwrap_or_else(WanConfig::fastwan_1_3b);
    if cfg != WanConfig::fastwan_1_3b() {
        println!(
            "DiT: {} layers, dim {}, {} heads, FFN {}",
            cfg.layers,
            cfg.dim(),
            cfg.heads,
            cfg.ffn_dim
        );
    }
    let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy()).unwrap_or_else(TaeConfig::taew2_1);
    if tcfg.latent_channels != cfg.out_channels {
        bail!(
            "{} decodes {}-channel latents; FastWan 2.1 makes {} (use taew2_1)",
            tae.display(),
            tcfg.latent_channels,
            cfg.out_channels
        );
    }
    println!("{}", be.name());
    let t0 = std::time::Instant::now();
    let miss = missing(&wsrc, &wan_manifest(&cfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            transformer.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let tsrc = SafetensorsDir::open(tae)?;
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let mut ads = Vec::new();
    for spec in adapters {
        let (path, strength) = fastwan_core::lora::parse_spec(spec)?;
        let a = fastwan_core::lora::Adapter::open(&path, strength)?;
        println!(
            "adapter {} (strength {strength}): {} modules",
            path.display(),
            a.modules().count()
        );
        ads.push(a);
    }
    let pipe = Pipeline {
        dit: WanDit::load_with_adapters(be, cfg.clone(), &wsrc, quant, ads)?,
        tae: TaeHv::load(be, tcfg, &tsrc)?,
        schedule: schedule.schedule(),
    };
    be.sync();
    if pipe.dit.lora_rank() > 0 {
        println!(
            "LoRA branches: rank {} summed over the block linears",
            pipe.dit.lora_rank()
        );
    }
    println!(
        "load {:.1}s; sampler {:?}: timesteps {:?}",
        t0.elapsed().as_secs_f64(),
        schedule,
        pipe.schedule.timesteps
    );
    let opt = Options {
        geometry: *g,
        seed,
        ffn_chunk: ffn_chunk.unwrap_or(usize::MAX),
        tae_chunk,
        attention,
    };
    let mut last = None;
    be.profile_reset();
    for run in 0..runs.max(1) {
        let t0 = std::time::Instant::now();
        let (video, t) = pipe.generate(be, e, &opt)?;
        println!(
            "run {run}: total {:.2}s  prompt {:.2}s  denoise {:.2}s ({:?})  decode {:.2}s",
            t0.elapsed().as_secs_f64(),
            t.prompt_s,
            t.denoise_s(),
            t.steps_s
                .iter()
                .map(|s| format!("{s:.2}"))
                .collect::<Vec<_>>(),
            t.decode_s
        );
        last = Some(video);
    }
    if let Some(r) = be.profile_report() {
        print!("all runs: {r}");
    }
    let mut video = last.expect("at least one run");
    if let Some((path, x)) = upscale {
        let up = upscale::load(be, path, x)?;
        let (h, w) = (video.height, video.width);
        be.profile_reset();
        let t0 = std::time::Instant::now();
        let words: Vec<u32> = video
            .rgb
            .chunks_exact(3)
            .map(|p| p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16)
            .collect();
        let rgb = upscale::frames(be, &up, &be.upload_words(&words), video.frames, h, w);
        let s = up.output_scale();
        println!(
            "upscale x{s} {:.2}s ({}x{} -> {}x{})",
            t0.elapsed().as_secs_f64(),
            w,
            h,
            w * s,
            h * s
        );
        if let Some(r) = be.profile_report() {
            print!("upscale: {r}");
        }
        video = Video {
            frames: video.frames,
            width: w * s,
            height: h * s,
            rgb,
        };
    }
    write_y4m(out, &video, 16)?;
    println!(
        "wrote {} ({} frames {}x{})",
        out.display(),
        video.frames,
        video.width,
        video.height
    );
    Ok(())
}

/// Causal generation: blocks are denoised one after another and each block's
/// latent frames are decoded by the streaming TAEHV as soon as it is done, so
/// frames reach --out while later blocks are still being generated.
#[allow(clippy::too_many_arguments)]
fn generate_causal<B: Backend>(
    be: &B,
    g: &Geometry,
    transformer: &Path,
    tae: &Path,
    e: &[f32],
    seed: u64,
    out: &Path,
    ffn_chunk: Option<usize>,
    ccfg: fastwan_model::causal::CausalConfig,
    quant: fastwan_core::quant::WeightQuant,
    upscale: Option<(&Path, usize)>,
) -> Result<()> {
    use fastwan_model::causal::CausalRollout;
    let cfg = WanConfig::fastwan_1_3b();
    let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy()).unwrap_or_else(TaeConfig::taew2_1);
    println!("{}", be.name());
    // The stock FastVideo download is a directory holding
    // `diffusion_pytorch_model.safetensors`: the dense DMD weights, never
    // trained for causal attention. A causal rollout on them degenerates
    // (noise, then black) while still returning 0, so say so loudly. This
    // stays a warning, not an error: a converted causal checkpoint can
    // legitimately live in a directory too, and a researcher may want the
    // degraded output on purpose.
    let dense_download = (transformer.is_dir()
        && transformer
            .join("diffusion_pytorch_model.safetensors")
            .exists())
        || transformer
            .file_name()
            .is_some_and(|n| n == "diffusion_pytorch_model.safetensors");
    if dense_download {
        eprintln!(
            "WARNING: --causal is running on the stock FastVideo dense DMD transformer \
            (diffusion_pytorch_model.safetensors). Those weights were never trained for \
            causal attention: the rollout degenerates to noise, then black, while still \
            returning 0. Use a causally-trained checkpoint instead -- convert \
            gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt (window) or \
            xzxxntxdy/History-Forcing dmd/model.pt (memrope) with \
            `python3 -I scripts/convert_self_forcing.py <model.pt> <out.safetensors>` \
            and pass the output as --transformer."
        );
    }
    let t0 = std::time::Instant::now();
    let wsrc = SafetensorsDir::open(transformer)?;
    let miss = missing(&wsrc, &wan_manifest(&cfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            transformer.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let tsrc = SafetensorsDir::open(tae)?;
    let dit = WanDit::load_with(be, cfg.clone(), &wsrc, quant)?;
    let taehv = TaeHv::load(be, tcfg, &tsrc)?;
    let up = upscale.map(|(p, x)| upscale::load(be, p, x)).transpose()?;
    be.sync();
    println!("load {:.1}s", t0.elapsed().as_secs_f64());
    let (lt, lh, lw) = g.latent();
    let bf = ccfg.block_frames;
    let blocks = lt.div_ceil(bf);
    println!(
        "causal: {blocks} blocks of {bf} latent frames, cache {} (sink {}, {:?}), timesteps {:?}",
        ccfg.cap_frames, ccfg.sink_frames, ccfg.memory, ccfg.timesteps
    );
    let t0 = std::time::Instant::now();
    let prompt = dit.prepare_prompt(be, e);
    let mut roll = CausalRollout::new(
        be,
        &dit,
        ccfg,
        (lh, lw),
        ffn_chunk.unwrap_or(usize::MAX),
        seed,
    )?;
    let mut st = taehv.state();
    let mut y4m: Option<Y4m> = None;
    let mut frames = 0;
    let mut first_frame = None;
    for b in 0..blocks {
        let tb = std::time::Instant::now();
        // The latent stays on the device: the decoder reads the block as is.
        let x = roll.next_block(be, &prompt)?;
        let chunk = taehv.launch_chunk_dev(be, &mut st, x, bf, lh, lw);
        let den = tb.elapsed().as_secs_f64();
        let packed = chunk.pack(be);
        let (n, h, w) = chunk.dims();
        let tu = std::time::Instant::now();
        // The decoded block goes into the upscaler on the device; only the
        // upscaled frames come back.
        let (rgb, h, w) = match &up {
            Some(up) => {
                let s = up.output_scale();
                (upscale::frames(be, up, &packed, n, h, w), h * s, w * s)
            }
            None => {
                let raw = be.download_rgba8(&packed);
                (
                    fastwan_core::backend::rgba_to_rgb(&raw[..n * h * w * 4]),
                    h,
                    w,
                )
            }
        };
        let up_s = if up.is_some() {
            tu.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let y = match y4m.as_mut() {
            Some(y) => y,
            None => y4m.insert(Y4m::create(out, w, h, 16)?),
        };
        y.frames(&rgb)?;
        frames += n;
        first_frame.get_or_insert(t0.elapsed().as_secs_f64());
        println!(
            "block {b}: denoise {den:.2}s  decode {:.2}s{}  {n} frames ({frames} total, {:.1} fps so far)",
            tb.elapsed().as_secs_f64() - den - up_s,
            if up.is_some() {
                format!("  upscale {up_s:.2}s")
            } else {
                String::new()
            },
            frames as f64 / t0.elapsed().as_secs_f64()
        );
    }
    let total = t0.elapsed().as_secs_f64();
    println!(
        "causal: {frames} frames in {total:.2}s ({:.1} fps, first frames at {:.2}s)",
        frames as f64 / total,
        first_frame.unwrap_or(0.0)
    );
    println!("wrote {}", out.display());
    Ok(())
}

/// A YUV4MPEG2 file written frame by frame (see [`write_y4m`]).
struct Y4m {
    f: std::io::BufWriter<std::fs::File>,
    px: usize,
}

impl Y4m {
    fn create(path: &Path, w: usize, h: usize, fps: u32) -> Result<Self> {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(
            f,
            "YUV4MPEG2 W{w} H{h} F{fps}:1 Ip A1:1 C444 XCOLORRANGE=FULL"
        )?;
        Ok(Self { f, px: w * h })
    }

    /// Append frames given as packed RGB.
    fn frames(&mut self, rgb: &[u8]) -> Result<()> {
        use std::io::Write;
        let px = self.px;
        let mut planes = vec![0u8; 3 * px];
        for fr in rgb.chunks_exact(3 * px) {
            for i in 0..px {
                let (r, g, b) = (fr[3 * i] as f32, fr[3 * i + 1] as f32, fr[3 * i + 2] as f32);
                planes[i] = (0.299 * r + 0.587 * g + 0.114 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                planes[px + i] = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                planes[2 * px + i] = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            self.f.write_all(b"FRAME\n")?;
            self.f.write_all(&planes)?;
        }
        self.f.flush()?;
        Ok(())
    }
}

/// YUV4MPEG2, 4:4:4, BT.601 full range: plays in mpv/ffplay, converts with
/// `ffmpeg -i out.y4m out.mp4`, and needs no dependency to write.
fn write_y4m(path: &Path, v: &Video, fps: u32) -> Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "YUV4MPEG2 W{} H{} F{fps}:1 Ip A1:1 C444 XCOLORRANGE=FULL",
        v.width, v.height
    )?;
    let px = v.width * v.height;
    let mut planes = vec![0u8; 3 * px];
    for fr in 0..v.frames {
        let rgb = &v.rgb[fr * px * 3..(fr + 1) * px * 3];
        for i in 0..px {
            let (r, g, b) = (
                rgb[3 * i] as f32,
                rgb[3 * i + 1] as f32,
                rgb[3 * i + 2] as f32,
            );
            planes[i] = (0.299 * r + 0.587 * g + 0.114 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            planes[px + i] = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            planes[2 * px + i] = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        f.write_all(b"FRAME\n")?;
        f.write_all(&planes)?;
    }
    Ok(())
}

/// Decode a latent file with the TAEHV decoder only (no DiT, no UMT5).
fn decode_latents<B: Backend>(
    be: &B,
    tae: &Path,
    latents: &Path,
    out: &Path,
    tae_chunk: usize,
) -> Result<()> {
    let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy()).unwrap_or_else(TaeConfig::taew2_1);
    let file = fastwan_core::latent::read_file(latents)?;
    if tcfg.latent_channels != WanConfig::fastwan_1_3b().in_channels {
        bail!(
            "{} decodes {}-channel latents; this latent file is {}-channel (use taew2_1)",
            tae.display(),
            tcfg.latent_channels,
            WanConfig::fastwan_1_3b().in_channels
        );
    }
    println!("{}", be.name());
    let t0 = std::time::Instant::now();
    let tsrc = SafetensorsDir::open(tae)?;
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} TAEHV tensors missing from {}, e.g. {:?}",
            miss.len(),
            tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let tae = TaeHv::load(be, tcfg, &tsrc)?;
    let mut t = fastwan_model::Timings::default();
    let video =
        Pipeline::<B>::decode_only(be, &tae, &file.latent, &file.geometry, tae_chunk, &mut t);
    println!(
        "decode (TAEHV) {:.3}s -> {} frames {}x{} (seed {})",
        t.decode_s, video.frames, video.width, video.height, file.seed
    );
    write_y4m(out, &video, 16)?;
    println!(
        "wrote {} ({} frames {}x{})",
        out.display(),
        video.frames,
        video.width,
        video.height
    );
    let _ = t0;
    Ok(())
}

/// The `__metadata__` map of one safetensors file, read from its header
/// only (the file can be ~1 GB; it is never loaded whole).
fn safetensors_metadata(path: &Path) -> Result<std::collections::HashMap<String, String>> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len) as usize;
    if n == 0 || n > 16 << 20 {
        bail!("{}: bad safetensors header length {n}", path.display());
    }
    let mut header = vec![0u8; n];
    f.read_exact(&mut header)?;
    let v: serde_json::Value = serde_json::from_slice(&header)
        .with_context(|| format!("{}: bad safetensors header", path.display()))?;
    Ok(v.get("__metadata__")
        .and_then(|m| m.as_object())
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default())
}

/// Total bytes of a file, or of a directory's `.safetensors` files.
fn bundle_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    std::fs::read_dir(path)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// Check a tiny bundle before shipping it. Prints the manifest and the
/// budget; any failure is a hard error (nothing is silently excluded).
fn tiny_check(
    transformer: &Path,
    tae: &Path,
    embeds: Option<&Path>,
    gallery: Option<&Path>,
) -> Result<()> {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // --- DiT: must be Q4 HQQ, must not be FP16 / Q8. ---
    let wsrc = SafetensorsDir::open(transformer)?;
    let miss = missing(&wsrc, &wan_manifest(&WanConfig::fastwan_1_3b()));
    if !miss.is_empty() {
        bail!(
            "{} DiT tensors missing from {}, e.g. {:?}",
            miss.len(),
            transformer.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let probe = "blocks.0.ffn.net.0.proj.weight";
    let stored_q4 = wsrc.contains_raw(&format!("{probe}.q4"));
    let stored_q8 = wsrc.contains_raw(&format!("{probe}.q8"));
    let plain = wsrc.contains_raw(&format!("{probe}.weight"));
    if stored_q8 || plain {
        bail!(
            "tiny DiT must be int4-hqq-g64, but {} stores it as {} (make one with: fastwan quantize --transformer <dir> --weights int4-hqq-g64 --out <file>)",
            transformer.display(),
            if stored_q8 { "int8" } else { "native/f16" }
        );
    }
    if !stored_q4 {
        bail!(
            "{} has no stored Q4 DiT weights (expected blocks.N.*.weight.q4)",
            transformer.display()
        );
    }
    if transformer.is_file() {
        match safetensors_metadata(transformer)?
            .get("fastwan.weights")
            .map(String::as_str)
        {
            Some("int4-hqq-g64") => {}
            Some(other) => bail!(
                "{} declares fastwan.weights = `{other}`, want `int4-hqq-g64`",
                transformer.display()
            ),
            None => bail!(
                "{} has no fastwan.weights metadata (not a `fastwan quantize` output)",
                transformer.display()
            ),
        }
    }
    // --- Excluded: UMT5 must not be in the bundle. ---
    if transformer.is_dir() {
        if transformer.join("text_encoder").exists()
            || transformer.join("text_encoder_q8").exists()
            || transformer.join("text_encoder_q4").exists()
        {
            bail!(
                "tiny bundle must not ship UMT5: {} contains a text_encoder directory",
                transformer.display()
            );
        }
        if wsrc.names().any(|n| n.contains("encoder.block.")) {
            bail!(
                "tiny bundle must not ship UMT5: {} contains encoder tensors",
                transformer.display()
            );
        }
    }
    // --- TAEHV. ---
    let tsrc = SafetensorsDir::open(tae)?;
    let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy()).unwrap_or_else(TaeConfig::taew2_1);
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} TAEHV tensors missing from {}, e.g. {:?}",
            miss.len(),
            tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    // --- Embeddings: one file, or a gallery. ---
    let (embed_bytes, embed_note);
    match (embeds, gallery) {
        (Some(p), None) => {
            let cfg = WanConfig::fastwan_1_3b();
            let e = crate::gallery::load_embeds(p, &cfg)?;
            embed_bytes = std::fs::metadata(p)?.len();
            embed_note = format!(
                "{} ({} tokens, {:.1} KiB)",
                p.display(),
                e.len() / cfg.text_dim,
                embed_bytes as f64 / 1024.0
            );
        }
        (None, Some(dir)) => {
            let g = crate::gallery::Gallery::open(dir)?;
            embed_bytes = bundle_bytes(dir);
            embed_note = format!(
                "{} ({} prompts, {:.1} MiB)",
                dir.display(),
                g.entries.len(),
                embed_bytes as f64 / (1u64 << 20) as f64
            );
        }
        (Some(_), Some(_)) => bail!("give --embeds or --gallery, not both"),
        (None, None) => {
            bail!("tiny needs precomputed embeddings: pass --embeds <file> or --gallery <dir>")
        }
    }
    let dit_bytes = bundle_bytes(transformer);
    let tae_bytes = bundle_bytes(tae);
    let total = dit_bytes + tae_bytes + embed_bytes;
    println!("tiny bundle (excludes the fastwan binary and any UMT5):");
    println!(
        "  DiT int4-hqq-g64  {}  {:.3} GiB",
        transformer.display(),
        gib(dit_bytes)
    );
    println!(
        "  TAEHV             {}  {:.1} MiB",
        tae.display(),
        tae_bytes as f64 / (1u64 << 20) as f64
    );
    println!("  embeddings        {embed_note}");
    println!("  total             {:.3} GiB", gib(total));
    println!();
    print!("{}", fastwan_core::tiny::budget());
    println!(
        "system RAM: 8 GiB; UMT5: not shipped (server encodes, or precompute with fastwan encode)"
    );
    Ok(())
}
