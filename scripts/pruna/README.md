# Pruna-quantised UMT5 for the tiny server — DEAD / DO NOT RUN

> **DEAD ROUTE (proven 2026-12-06, GPU verification, 5 attempts):**
> Pruna 0.3.5 `smash()` raises `ValueError: Model is not compatible
> with hqq` for the encoder-only UMT5 — HQQ only accepts causal LMs.
> No INT8/INT4 encoder was ever produced and there are no
> real-encoder parity numbers. These scripts are kept in the tree as
> dead/experimental reference only. The shipped tiny server uses the
> unquantized bf16/fp16 encoder (see docs/tiny.md). The next step is
> a direct-HQQ rewrite (HQQ package, no Pruna) — do not re-run these
> scripts expecting a different result.

The tiny *client* ships no UMT5 at all. The tiny *server* encodes prompts
with the resident native UMT5-XXL (5.7B params, ~11.4 GB bf16). These
scripts *would have* shrunk that encoder with Pruna's HQQ quantiser so the server's
text-encoder directory is ~6.9 GB (INT8) or ~4.6 GB (INT4) instead.

## Files

- `quantize_umt5.py` — Pruna smash (HQQ) + export into fastwan's stored
  layout (`.q4` + f16 scale/zero, embedding and relative bias left plain).
  INT8 is exported as a *parity reference* (dequantised bf16), not as a
  loadable file — HQQ INT8 is affine and fastwan Q8 is symmetric, so
  there is no lossless mapping. The shippable file is the INT4 export.
- `parity_umt5.py` — two-stage parity harness: (1) tensor-level
  dequantisation check using fastwan's own `(q - zero) * scale` formula
  (catches packing/group mistakes), (2) embedding parity on a fixed
  prompt set (cosine similarity / max abs diff, gate cosine >= 0.99).

## The real quantise run (not this VM)

This VM has no GPU and ~7 GB RAM; the FP16 weights alone are ~22 GB
(the task brief's figure) / ~11.4 GB bf16 (the repo's figure — the
difference is fp16 vs bf16 storage of the same 5.7B params). Do NOT run
here. Requirements for the real run:

| Need | Requirement |
|---|---|
| Machine | CUDA GPU box, >= 24 GB VRAM recommended (CPU-only is possible but hours slow and untested) |
| System RAM | >= 32 GB (the script refuses below this) |
| Disk | >= 60 GB free (22 GB source + ~7 GB INT8 + ~5 GB INT4 + headroom) |
| Weights | `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` — `text_encoder/` + `tokenizer/` only (the DiT is not needed here). Hugging Face download, ~11 GB bf16. |
| Software | Python 3.11+, `pip install pruna torch transformers safetensors accelerate` (Pruna pulls torch; use the CUDA build matching the box) |
| Cost | No GPU spend has been authorised for this task. A RunPod run is the expected route — price it at run time from the box above (a single-GPU 24 GB+ pod for a few hours); do not quote a number here that was not measured. |

## Run order — DO NOT RUN (dead route, see banner above)

```bash
# 1. INT8 first (safe step), on the GPU box:
python3 quantize_umt5.py --model-dir <FastWan2.1-T2V-1.3B-Diffusers> \
    --out <model-dir>/text_encoder_q8 --bits 8
# 2. Parity of the INT8 reference vs FP16:
python3 parity_umt5.py --fp16-dir <model-dir>/text_encoder \
    --quant-dir <model-dir>/text_encoder_q8 --out parity_int8.json
# 3. Only if INT8 parity passes (cosine >= 0.99 on every prompt):
python3 quantize_umt5.py --model-dir <FastWan2.1-T2V-1.3B-Diffusers> \
    --out <model-dir>/text_encoder_q4 --bits 4
python3 parity_umt5.py --fp16-dir <model-dir>/text_encoder \
    --quant-dir <model-dir>/text_encoder_q4 --out parity_int4.json
# 4. Serve it:
fastwan serve --profile tiny --model-dir <model-dir> --text-quant q4
#    (default in tiny mode is q8; fp16 is --text-quant fp16)
```

## Format compatibility (the critical check)

fastwan Q4 is `(q - zero) * scale` per group of 128 columns, codes
packed 2/byte low-nibble first, scale + zero as f16 — and its zero
point is a *code-space* zero (`-lo / scale`), HQQ's own convention
(`fastwan_core::quant::Q4::quantize` documents it). HQQ INT4 is affine
with the same convention, so it maps cleanly. HQQ INT8 does NOT map
onto fastwan's symmetric Q8 (no zero point) — hence the INT8 reference
export and the open question of an affine-Q8 loader variant if a
symmetric INT8 is ever wanted.

The Rust loader already accepts both layouts: `fastwan-text` loads
stored `.q8`/`.q4` linears (`QW` in `umt5.rs`); the embedding and
relative-position bias stay plain by design.

## Parity status

- Rust loader, tiny random fixture (worst case — no 1/sqrt(d) attention
  scaling, so small weight errors amplify): Q8 rel 0.105, cosine
  0.9985 (ship candidate); Q4 rel 0.927, cosine 0.882 (loader works,
  parity does NOT hold on this fixture). INT4 must not ship without a
  real-encoder parity check — that is what `parity_umt5.py` stage 2 is
  for. Generation quality is NOT claimed unchanged by any of this; a
  real generation check remains unverified.
- No timings were measured on this VM (no UMT5 weights, no GPU).
  Measure on the GPU box with: `time fastwan encode --prompt <p>
  --text-encoder <dir>` for a cold encode, and the server's
  `/api/jobs/<id>` status `encode_s` for cache hit vs miss.
