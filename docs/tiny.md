# Tiny profile — the stripped 2 GiB deployment

The tiny profile is packaging, not a new model: the real FastWan
2.1-T2V-1.3B (FastVideo/FastWan2.1-T2V-1.3B-Diffusers, 3 DMD steps
[1000, 757, 522], no CFG, TAEHV decoder) run in Q4 with precomputed
text embeddings. `WanConfig::tiny()` / `TaeConfig::tiny()` are *test*
graphs (2 layers, 4 channels) and are NOT the tiny profile — never map
one to the other.

## What fits

Tiny defaults: **480×272, 33 frames** (2 s at 16 fps) — the smallest
size the repo already serves. Latent shape 9×34×60, 293,760 elements =
1.18 MB f32 / 0.59 MB f16; a 5 s 480p clip's latents (832×480×81) are
8.4 MB f32.

| | Size |
|---|---|
| DiT Q4 HQQ group 64 (`int4-hqq-g64`) | ~0.88 GB on disk (f16 would be 2.84 GB; Q8 ~1.49 GB) |
| TAEHV (`taew2_1`, 9,844,611 params) | ~19.7 MB f16 |
| Full tiny generation, f32 activations (CPU/WebGPU) | peak **~1,449 MiB (1.41 GiB)** (DiT Q4 836 MiB + cross-K/V 180 MiB + DiT activations 433 MiB + decode peak 271 MiB) |
| Full tiny generation, bf16 activations (CUDA) | peak **~1,144 MiB** |
| Decode-only (TAEHV only, chunk 1) | **~290 MiB** f32 / ~154 MiB f16 at 480×272×33; 848 MiB f32 at 832×480×81 |
| System RAM (local tiny) | 8 GiB |
| Server (separate budget — NOT the 2 GiB client budget) | same ~1.4 GiB VRAM generation peak on the server GPU (practical 4 GB card) **plus** UMT5 resident on CPU: ~11.4 GB bf16 weights (mmap) and ~12 GB RAM to encode, so ~16 GB system RAM |

2 GiB is the theoretical floor (it fits with ~600 MiB headroom); 4 GiB
is the practical target. 832×480×81 full generation peaks above 2 GiB
and is refused in tiny mode. Decode-only is well under 1 GiB, so it is
the smallest browser-side option. Parallel all-frames decode would be
~17 GiB f32 at 832×480×81 — streaming (1 latent frame at a time) is
the required mode, and the decoder's `DecodeState` carries one saved
input frame per MemBlock across chunk boundaries, so chunked decode is
exact.

## Local tiny (no server)

Precomputed embeddings only — ad-hoc locally would require shipping
the 11B UMT5, which defeats the profile. Make embeddings once, where
RAM is plentiful (`fastwan encode` needs ~12 GB RAM):

```bash
fastwan encode --prompt-file web/gallery-prompts.txt --out-dir gallery/
fastwan generate --profile tiny --transformer dit-q4.safetensors \
    --tae taew2_1.safetensors --embeds gallery/01-a-red-fox.safetensors
# or: --gallery gallery/
```

Tiny rejects, loudly, instead of silently running a bigger job:
non-Q4 `--weights`, `--causal`, explicit `--attention vsa`, any
`--prompt` / `--text-encoder` / `--tokenizer`, `--upscale`, a missing
`--embeds`, and any geometry whose peak exceeds 2 GiB. Sizes other
than the default are allowed when the budget still fits.

## Packaging check

```bash
fastwan tiny-check --transformer dit-q4.safetensors --tae taew2_1.safetensors \
    --gallery gallery/
# prints what ships (Q4 DiT, TAEHV, embeddings) + total size + the budget;
# exits non-zero if the DiT is FP16/Q8, if UMT5 is in the bundle, if the
# TAEHV or embeddings are incomplete, or if the quantize metadata is missing.
fastwan plan --profile tiny --vram-gib 2   # exact Q4 budget (f32 + bf16)
```

## The split: server denoises, browser decodes

```
browser ── prompt ──▶ tiny server ── latents ──▶ browser (WebGPU TAEHV only)
                       (UMT5 + Q4 DiT)            (no DiT, no UMT5)
```

The latent file format is defined once, in `fastwan_core::latent`:
one safetensors file, tensor `latents` F32 `[16, T, H, W]`, metadata
`fastwan.latent="1"`, `fastwan.model`, `width`, `height`, `frames`,
`seed`. Both sides use it — the server's `GET /api/jobs/<id>/latents`,
the CLI's `fastwan decode-latents`, and the browser's
`eng.decodeLatents(latentBytes, width, height, frames, onEvent)`.

```bash
# Server (does the heavy work; keep --allow-origin for the browser page):
fastwan serve --profile tiny --model-dir <FastWan checkout> \
    --allow-origin https://fastwan.pages.dev --embed-cache cache/
# Decode-only, locally or in the browser:
fastwan decode-latents --tae taew2_1.safetensors --latents clip.safetensors --out out.y4m
```

### Server API (tiny)

- `GET /api/info` — the health endpoint. Adds `profile: "tiny"`,
  `latents: true`, `embed_cache: bool`, `text_quant: "q8"|"q4"|"fp16"`.
- `POST /api/generate-latents` — `{prompt, width?, height?, frames?,
  seed?}` → `{id, seed, output: "latents"}`. `prompt` is a raw string
  (ad-hoc: the server encodes it with its resident UMT5) or, in
  gallery mode, one of the gallery prompts. No `upscale` (decode the
  latent, then upscale the video). Tiny caps: 480×272, 33 frames.
- `GET /api/jobs/<id>` — status, now with `output`, `cache`
  (`"fresh"|"hit"|"gallery"|"synthetic"`), `cache_key` (hex), and
  `latent: {channels: 16, latent_frames, latent_h, latent_w}`.
- `GET /api/jobs/<id>/latents` — `application/octet-stream`, the latent
  file. 409 while the job is not done; 409 for a video job.
- `POST /api/generate` stays as the decoded-video fallback (same
  request shape, `upscale?` allowed). `--synthetic` and the
  `--allow-origin` CORS guard (plus the JSON/Origin CSRF guard on both
  POST endpoints) are unchanged.

### Ad-hoc vs precomputed — the split, stated plainly

- **Ad-hoc prompts = server only.** The browser/CLI sends prompt text;
  the server encodes it with its resident UMT5 (behind the cache) and
  returns latents. Server-side validation: trim, empty → error, >2000
  chars → error, >512 tokens → clear error (strict in the server; the
  CLI's default `tokenize()` still silently truncates).
- **Local tiny = precomputed only.** No UMT5 is loaded, ever.

## Text encoding speedups — what was done, what was not

1. **Embedding cache — implemented** (`serve.rs`, `EmbedCache` +
   `CachedEncoder`). Key = hash of the normalised prompt
   (`clean_prompt`: HTML entities unescaped, whitespace collapsed).
   In-memory LRU, 32 entries / 64 MiB, real-tokens-only storage
   (~0.8 MB for a 50-token prompt); optional on-disk cache in gallery
   format (`--embed-cache <dir>`, pre-warmed at startup — pre-warm the
   16 built-in prompts offline with `fastwan encode --prompt-file
   web/gallery-prompts.txt --out-dir <cache-dir>`). A repeat prompt
   never re-runs UMT5. Cache writes are best-effort and never fail a
   request. Status reports `cache` / `cache_key`.
2. **Resident encoder — verified already true.** `serve` loads
   `Text::Umt5` once before the job loop and encodes per request.
   Tiny mode adds a startup warm-up encode (one short prompt,
   discarded, timed in the log and in `/api/info` as
   `warmup_encode_s`).
3. **Truncate to actual token length — already implemented.**
   `Umt5::encode` takes only the real token ids; `PromptEncoder::encode`
   zero-pads the output to 512. Attention is O(n²), so short prompts
   are cheaper there — but `linear()` is weight-bound (weights are read
   once per encode from the mmap/page cache regardless of n), so
   truncation does not make a 50-token encode ~10× cheaper overall.
   The cache, not truncation, is the real win.
4. **Quantised encode — loader only, NO quantised encoder ships.**
   `fastwan-text` can load stored `.q8`/`.q4` UMT5 linears (`QW` in
   `umt5.rs`); embedding and relative-position bias stay plain. But
   no `text_encoder_q8/` / `text_encoder_q4/` exists: the Pruna HQQ
   route that was supposed to produce one is dead (see below), and
   `serve --profile tiny` defaults to unquantized FP16. The
   `--text-quant q8|q4` flags remain as loader options for a future
   direct-HQQ encoder and fail loudly if the directory is missing.
   See the Pruna section below.
5. **GPU encode — NOT wired.** UMT5 is hand-rolled rayon CPU code with
   no `Backend` trait; CUDA/WGPU backends implement `Backend` only for
   DiT/TAEHV ops. A GPU port is a large rewrite — a next step, not
   attempted here.
6. **Forbidden — and not done:** no smaller/different text encoder.
   Wan's DiT was trained on UMT5 embeddings; a dimension mismatch
   would break generation.

**Encode timings — measured on the GPU box (2026-12-06, RunPod PRO
6000, CPU encode):** cold encode of the 9-token fox prompt took
**59.8 s** (mostly weight page-in); a warm encode took **2.0 s**;
the server's startup warm-up encode absorbs the cold cost, and a
cache hit reports `encode_s` ~0.0003 s. Measure a fresh cold encode
with: `time fastwan encode --prompt <p> --text-encoder <dir>`.

## Text-encoder quantisation — SHIPPED: NONE (Pruna route is DEAD)

The shipped tiny server encodes with the **unquantized bf16/fp16
UMT5** resident on CPU (~11.4 GB on disk, ~12 GB RAM to encode,
server ~16 GB RAM total). No INT8/INT4 encoder ships.

`scripts/pruna/` is kept in the tree as **dead/experimental only —
do not run it**: `quantize_umt5.py` (Pruna smash, HQQ, INT8 first
then INT4), `parity_umt5.py` (tensor-level dequantisation check,
then embedding parity on a fixed prompt set, gate cosine >= 0.99),
`README.md`. GPU verification (2026-12-06, 5 attempts, ~$0.94)
proved the route dead in Pruna 0.3.5: `smash()` raises
`ValueError: Model is not compatible with hqq` — HQQ only accepts
causal LMs (and `hqq_diffusers` only diffusers UNet/transformer
models); a standalone encoder-only `UMT5EncoderModel` is neither.
No INT8 or INT4 encoder was ever produced, so there are **no
real-encoder parity numbers**. The next step is a direct-HQQ rewrite
(HQQ package, no Pruna); see `HQQ-REWRITE.md` in the work dir.

- Expected sizes if a quantised encoder is ever produced (computed
  from the config, unverified on a real encoder): bf16 11.4 GB;
  INT8 ~6.9 GB, INT4 ~4.6 GB (embedding stays bf16 in both, so
  neither is a clean halving).
- Format compat: HQQ INT4 maps cleanly onto fastwan Q4 (affine,
  code-space zero `-lo/scale`, group 128). HQQ INT8 does **not** map
  onto fastwan's symmetric Q8 (no zero point) — INT8 would be a
  parity reference only; the shippable file would be INT4, or an
  affine-Q8 loader variant would be needed later.
- Parity, Rust loader, tiny random fixture (a worst case — no
  1/√d attention scaling, so small weight errors amplify through
  softmax): **Q8 rel 0.105, cosine 0.9985** — loader-correct only.
  **Q4 rel 0.927, cosine 0.882** — loader works (finite output,
  right shapes) but parity does NOT hold on this fixture.
  **INT4 must not ship without a real-encoder parity check**
  (gate cosine >= 0.99 on every prompt). Generation quality is NOT
  claimed unchanged without a real generation check.
- Wiring: `serve --profile tiny` defaults to `--text-quant fp16`
  (unquantized). `--text-quant q8|q4` opens the sibling
  `text_encoder_q8/` / `text_encoder_q4/` directory and fails
  loudly if it is missing. Quantised encode, when it exists, sits
  behind the cache, not instead of it.

## Deliberately NOT built

Auth, billing, rate limiting, multi-tenant, deployment. The server
binds 127.0.0.1 by default with a single-origin CORS guard and no
auth — it is a local demo engine, not a hosted service. The RunPod
serverless worker (`worker.rs`) needs no change: tiny flags pass
through it and it runs `fastwan <args>` per job.

## What remains unverified

GPU verification (2026-12-06, ~$1.72) passed tiny generation
(480×272×33, 0.37 s, peak VRAM 1531/1917/1531 MiB — fits 2 GiB but
marginal, 4 GiB comfortable), server latents + CLI decode, and
`plan`/`tiny-check` on a real Q4 bundle. Still open: (1) PSNR /
visual comparison of the server-decoded clip vs the CLI clip
(framemd5 says 0/33 bitwise-identical, which proves only that the
paths are not bit-identical, not that they look different);
(2) browser `decodeLatents` in a real browser with a retrieved
latents file; (3) real-encoder INT8/INT4 parity — the Pruna route
is dead, a direct-HQQ rewrite is the next step. No auth / billing /
rate limiting / multi-tenant / deployment — deliberately not built.
