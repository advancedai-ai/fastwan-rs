#!/usr/bin/env python3
"""Parity harness for a quantised UMT5 encoder.

NOTE: the Pruna quantise step that was supposed to produce the quantised
encoder is DEAD (Pruna 0.3.5 rejects encoder-only UMT5). This harness
itself is still valid for a future direct-HQQ export — it checks weights,
not Pruna — but it has never run on a real quantised encoder.

Two stages, in order — the first catches format/packing mistakes before
any embedding is ever compared:

1. Tensor-level dequantisation check: load the exported quantised file
   (`text_encoder_q4/` from `quantize_umt5.py --bits 4`, or the INT8
   reference) and the FP16 original, dequantise each quantised linear
   with *fastwan's own formula* (`(q - zero) * scale`, codes unpacked
   low-nibble first), and report max abs / relative error per tensor.
   A packing or group-size mistake shows up here as an error orders of
   magnitude above the quantisation noise (~1e-2 relative for INT4).

2. Embedding parity: run the same fixed prompt set through the FP16
   encoder and through the quantised encoder (the quantised weights are
   dequantised to bf16 and loaded into a plain `UMT5EncoderModel` — this
   checks the *weights*, not fastwan's Rust loader; the Rust loader's
   parity is checked separately by `fastwan-text`'s
   `umt5_quantized_matches_plain` test) and report cosine similarity
   and max abs diff of the `[tokens, 4096]` outputs, per prompt and
   pooled. The repo's parity discipline for the tiny fixture was
   max|diff| ~1.5e-6 in FP16; a quantised encoder will be far above
   that, so the gate is cosine similarity, not absolute diff:
   INT8 ships at cosine >= 0.99 (the Rust loader measured 0.9985 on the
   tiny fixture); INT4 needs cosine >= 0.99 on the *real* encoder too,
   and must not ship on the tiny-fixture numbers alone (there: rel
   0.927, cosine 0.882 — loader-correct, parity NOT held).

Prompts are fixed and short on purpose: they cover the gallery's
shortest and longest prompts plus two adversarial ones (a 400-token
prompt, a prompt with HTML entities — `clean_prompt` unescapes them).

Needs the FP16 encoder and the quantised export on disk, a GPU, and
`transformers` + `torch` + `safetensors`. No weights are downloaded
here: pass the local directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = [
    "a red fox in a meadow",
    "a lone lighthouse on a stormy cliff at dusk, waves crashing below",
    "cat",
    "a bustling night market in Taipei, neon signs reflecting on wet pavement, steam rising from food stalls, crowds moving through narrow alleys",
    "a time-lapse of clouds over mountains " * 40,  # ~400 tokens
    "a café &amp; a dog &lt;3",  # HTML entities: clean_prompt unescapes
]


def load_safetensors_dir(d: Path) -> dict:
    from safetensors import safe_open

    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                out[k] = h.get_tensor(k)
    if not out:
        raise SystemExit(f"no safetensors files in {d}")
    return out


def dequantize_q4(state: dict, name: str):
    """fastwan's formula, applied in Python: `(q - zero) * scale`."""
    import torch

    q = state[f"{name}.q4"]
    scale = state[f"{name}.scale"].float()
    zero = state[f"{name}.zero"].float()
    rows, half_cols = q.shape
    cols = half_cols * 2
    packed = q.view(rows, half_cols)
    # Codes are packed 2/byte, low nibble first: even columns are the
    # low nibble of each byte, odd columns the high nibble.
    even = (packed & 0x0F).float()
    odd = ((packed >> 4) & 0x0F).float()
    codes = torch.stack([even, odd], dim=2).reshape(rows, cols)
    group = cols // scale.shape[1]
    s = scale.repeat_interleave(group, dim=1)
    z = zero.repeat_interleave(group, dim=1)
    return (codes - z) * s


def tensor_check(fp16: dict, quant: dict) -> dict:
    """Stage 1: per-tensor dequantisation error vs the FP16 original."""
    import torch

    rows = []
    for name in sorted(fp16):
        if not (name.endswith("weight") and fp16[name].dim() == 2):
            continue
        if "shared" in name or "relative_attention_bias" in name:
            continue
        if f"{name}.q4" in quant:
            dq = dequantize_q4(quant, name)
        elif name in quant:
            dq = quant[name].float()  # INT8 reference: already dequantised
        else:
            continue
        ref = fp16[name].float()
        err = (dq - ref).abs()
        rel = (err / ref.abs().clamp(min=1e-6)).max().item()
        rows.append({
            "tensor": name,
            "max_abs": round(err.max().item(), 6),
            "rel_max": round(rel, 4),
        })
    return rows


def embed_parity(fp16_dir: Path, quant_dir: Path, prompts: list[str], device: str) -> dict:
    """Stage 2: cosine similarity / max abs diff of encoder outputs."""
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel

    tok = AutoTokenizer.from_pretrained(str(fp16_dir.parent / "tokenizer"))
    ref = UMT5EncoderModel.from_pretrained(
        str(fp16_dir), torch_dtype=torch.bfloat16
    ).to(device).eval()
    quant_state = load_safetensors_dir(quant_dir)
    qmodel = UMT5EncoderModel.from_pretrained(
        str(fp16_dir), torch_dtype=torch.bfloat16
    ).to(device).eval()
    # Replace each linear with its dequantised quantised weight.
    with torch.no_grad():
        sd = qmodel.state_dict()
        for name in list(sd):
            if name.endswith("weight") and sd[name].dim() == 2 and "shared" not in name and "relative_attention_bias" not in name:
                if f"{name}.q4" in quant_state:
                    sd[name].copy_(dequantize_q4(quant_state, name).to(torch.bfloat16))
                elif name in quant_state:
                    sd[name].copy_(quant_state[name].to(torch.bfloat16))
        qmodel.load_state_dict(sd)

    out = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            a = ref(input_ids=ids).last_hidden_state.float()
            b = qmodel(input_ids=ids).last_hidden_state.float()
            cos = torch.nn.functional.cosine_similarity(
                a.flatten(), b.flatten(), dim=0
            ).item()
            out.append({
                "prompt": prompt[:60],
                "tokens": int(ids.shape[1]),
                "cosine": round(cos, 6),
                "max_abs_diff": round((a - b).abs().max().item(), 6),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fp16-dir", required=True, help="text_encoder/ (FP16/bf16 original)")
    ap.add_argument("--quant-dir", required=True, help="text_encoder_q8/ or text_encoder_q4/")
    ap.add_argument("--out", default="parity_umt5.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    fp16 = load_safetensors_dir(Path(args.fp16_dir))
    quant = load_safetensors_dir(Path(args.quant_dir))
    print("stage 1: tensor-level dequantisation check (fastwan formula) ...")
    rows = tensor_check(fp16, quant)
    worst = max(rows, key=lambda r: r["rel_max"])
    print(f"  {len(rows)} linears; worst rel_max {worst['rel_max']} "
          f"({worst['tensor']}, max_abs {worst['max_abs']})")
    if worst["rel_max"] > 0.2:
        print("  WARNING: rel error above 0.2 — suspect a packing/group "
              "mismatch, not quantisation noise. Do not proceed to stage 2.")
    print("stage 2: embedding parity on a fixed prompt set ...")
    embeds = embed_parity(Path(args.fp16_dir), Path(args.quant_dir), PROMPTS, args.device)
    worst_cos = min(embeds, key=lambda r: r["cosine"])
    for e in embeds:
        print(f"  cosine {e['cosine']:.6f}  max|diff| {e['max_abs_diff']:.6f}  "
              f"({e['tokens']} tokens)  {e['prompt']}")
    print(f"  worst cosine {worst_cos['cosine']:.6f} ({worst_cos['prompt']})")
    gate = 0.99
    print(f"  gate: cosine >= {gate} on every prompt: "
          f"{'PASS' if worst_cos['cosine'] >= gate else 'FAIL — do not ship'}")
    Path(args.out).write_text(json.dumps(
        {"tensor_check": rows, "embedding_parity": embeds}, indent=2
    ))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
