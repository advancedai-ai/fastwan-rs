#!/usr/bin/env python3
"""DEAD ROUTE — DO NOT RUN. Pruna 0.3.5 `smash()` rejects encoder-only
UMT5 (`ValueError: Model is not compatible with hqq`, proven 2026-12-06).
Kept as dead/experimental reference only; the shipped server uses the
unquantized encoder. See docs/tiny.md and scripts/pruna/README.md.

Quantise the UMT5-XXL text encoder with Pruna's HQQ quantiser and export
it into fastwan's stored layout, so `fastwan-text` can load it directly.

Target: the encoder of FastVideo/FastWan2.1-T2V-1.3B-Diffusers
(`text_encoder/`, UMT5-XXL, 5.7B params, ~11.4 GB bf16). Server-side only
— the client tiny profile ships no UMT5 at all.

Method: Pruna open-source (`pip install pruna`, NOT the Pruna video API
at api.pruna.ai), `SmashConfig` + `smash()` with the HQQ quantiser, the
same pattern Pruna documents for LLMs (`hqq_weight_bits` 4/8,
`hqq_compute_dtype` bfloat16). INT8 first, then INT4 only if INT8 parity
holds (see `parity_umt5.py`).

Why the export step exists: a smashed model is saved as safetensors but
is loadable only via Pruna's own loaders (`PrunaModel.from_pretrained`,
`AutoHQQHFModel`), and those are causal-LM oriented — UMT5 is an
encoder-only model. So this script smashes the raw encoder and exports
the quantised *weights* itself, into the layout `fastwan-text` already
reads:

  fastwan Q4 (per `fastwan_core::quant::Q4`): codes packed 2/byte,
  low-nibble first; per group (128 rows' worth of columns) one f16
  `scale` and one f16 `zero`; dequantise is `(q - zero) * scale`.
  HQQ is affine (scale + zero) at every bit-width, so HQQ INT4 maps
  cleanly onto it. Group size 128 is supported by the loader (it derives
  the group from the scale count).
  fastwan Q8 (per `fastwan_core::quant::Q8`): symmetric `q * s`, one f16
  scale per group of 128, NO zero point. HQQ INT8 is affine, so it does
  NOT map onto fastwan Q8 — the INT8 export below therefore writes the
  HQQ INT8 weights as fastwan Q4 instead (see `export_int4`), and the
  INT8 run is kept as a *parity reference* only. If a symmetric INT8 is
  wanted later, either add an affine-Q8 loader variant to fastwan-text
  or re-quantise with a symmetric quantiser.

  The embedding (1.05B params, 2.1 GB bf16) and the per-layer
  relative-position bias stay plain — HQQ quantises `nn.Linear` only,
  and `fastwan-text` loads those two as plain tensors by design.

Expected sizes (computed from the config, verify on the real run):
  bf16  11.4 GB
  INT8  ~6.9 GB total (linears 4.78 GB + embedding 2.10 GB)
  INT4  ~4.6 GB total (linears 2.46 GB + embedding 2.10 GB)

DO NOT run this on a machine without the resources in the pre-flight
check: it refuses to run without a CUDA GPU, <32 GB RAM, or the weights
present. The real run is a GPU-box job (see README.md in this directory
and docs/tiny.md); this VM has no GPU and must not be used for it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# --- pre-flight -----------------------------------------------------------

MIN_RAM_GB = 32
MIN_DISK_FREE_GB = 60  # 22 GB source + ~7 GB INT8 + ~5 GB INT4 + headroom


def _gb(n: int) -> float:
    return n / (1 << 30)


def preflight(model_dir: Path, out_dir: Path, bits: int) -> None:
    """Refuse to run unless the machine can actually do the job."""
    import shutil

    import torch

    if not torch.cuda.is_available():
        sys.exit(
            "pre-flight: no CUDA GPU found. Quantising 5.7B params on CPU "
            "is possible but hours slow and untested here — run this on a "
            "CUDA box (see README.md)."
        )
    _total, _used, free = shutil.disk_usage(out_dir if out_dir.exists() else out_dir.parent)
    if _gb(free) < MIN_DISK_FREE_GB:
        sys.exit(
            f"pre-flight: only {_gb(free):.1f} GB free where the output goes; "
            f"need >= {MIN_DISK_FREE_GB} GB."
        )
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
    if mem_gb < MIN_RAM_GB:
        sys.exit(f"pre-flight: {mem_gb:.1f} GB RAM; need >= {MIN_RAM_GB} GB.")
    enc = model_dir / "text_encoder"
    if not (enc / "model.safetensors.index.json").exists() and not list(
        enc.glob("model*.safetensors")
    ):
        sys.exit(
            f"pre-flight: no text_encoder weights in {enc}. "
            "Download FastVideo/FastWan2.1-T2V-1.3B-Diffusers first "
            "(text_encoder/ + tokenizer/ only; the DiT is not needed here)."
        )
    print(f"pre-flight OK: cuda={torch.cuda.get_device_name(0)}, "
          f"ram={mem_gb:.0f} GB, free disk={_gb(free):.0f} GB, bits={bits}")


# --- export ---------------------------------------------------------------

def _hqq_params(tensor, group_size: int, bits: int):
    """HQQ's own per-group scale/zero for one weight matrix, in torch —
    in fastwan's convention (`fastwan_core::quant::Q4`): codes are
    `round(w / scale + zero)`, dequantise is `(q - zero) * scale`, so
    `zero` is a *code-space* zero point (`-lo / scale`), not the
    value-space minimum. Scale and zero are stored as f16, exactly as
    fastwan's own `Q4::quantize` stores them.
    (The plain min/max zero point is used here, not HQQ's proximal
    refinement — that refinement only fits the zero better, it does not
    change the format; the parity harness catches any mismatch.)"""
    import torch

    w = tensor.float()
    rows, cols = w.shape
    assert cols % group_size == 0, f"{w.shape} not divisible by group {group_size}"
    g = w.view(rows, cols // group_size, group_size)
    lo = g.amin(dim=2, keepdim=True)
    hi = g.amax(dim=2, keepdim=True)
    qmax = (1 << bits) - 1
    scale = (hi - lo).clamp(min=1e-8) / qmax
    zero = -lo / scale  # code-space: q = round(w / scale + zero)
    q = ((g - lo) / scale).round().clamp(0, qmax)
    return q.to(torch.uint8), scale.squeeze(2), zero.squeeze(2)


def _pack_nibbles(q: "torch.Tensor") -> bytes:
    """Pack uint8 codes (0..15) two per byte, low nibble first — the
    fastwan Q4 layout (`fastwan_core::quant::Q4::dequantize`)."""
    import torch

    assert q.shape[-1] % 2 == 0
    lo = q[..., 0::2]
    hi = q[..., 1::2]
    return ((hi << 4) | lo).contiguous().to(torch.uint8).numpy().tobytes()


def export_int4(state: dict, out_dir: Path, group_size: int = 128) -> None:
    """Write the smashed encoder's linears as fastwan stored Q4.

    One file per tensor is NOT written: the output is a single
    safetensors file with, for each linear `<name>`:
      `<name>.q4`    uint8, packed codes, shape [rows, cols/2]
      `<name>.scale` f16, [rows, cols/group_size]
      `<name>.zero`  f16, [rows, cols/group_size]
    plus the embedding and relative-position bias as plain bf16 tensors
    under their original names.
    """
    import torch
    from safetensors.torch import save_file

    out: dict[str, torch.Tensor] = {}
    for name, t in sorted(state.items()):
        if name.endswith(("weight",)) and t.dim() == 2 and "shared" not in name and "relative_attention_bias" not in name:
            # Every 2-D weight of the encoder is a linear (q/k/v/o,
            # wi_0/wi_1/wo). The embedding is 2-D too but is a row-gather,
            # not a linear — it is named `shared.weight` and is excluded.
            q, scale, zero = _hqq_params(t, group_size, 4)
            out[f"{name}.q4"] = torch.frombuffer(
                bytearray(_pack_nibbles(q)), dtype=torch.uint8
            ).view(t.shape[0], t.shape[1] // 2)
            out[f"{name}.scale"] = scale.to(torch.float16)
            out[f"{name}.zero"] = zero.to(torch.float16)
        else:
            out[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in out.values())
    print(f"exported {len(out)} tensors, {_gb(total):.2f} GiB -> {out_dir}")


def export_int8_reference(state: dict, out_dir: Path, group_size: int = 128) -> None:
    """INT8 is the *parity reference*, not a fastwan loadable file: HQQ
    INT8 is affine and fastwan Q8 is symmetric, so there is no lossless
    mapping. This writes the dequantised (scale, zero applied) INT8
    weights as bf16, so `parity_umt5.py` can compare INT8-vs-FP16
    embeddings without a loader change. If INT8 parity holds, the
    shipped file is the INT4 export of the INT8-quantised weights (or a
    symmetric re-quantisation — see the module docstring)."""
    import torch
    from safetensors.torch import save_file

    out: dict[str, torch.Tensor] = {}
    for name, t in sorted(state.items()):
        if name.endswith("weight") and t.dim() == 2 and "shared" not in name and "relative_attention_bias" not in name:
            q, scale, zero = _hqq_params(t, group_size, 8)
            # Dequantised INT8 weight: q * scale + lo, where lo is the
            # value-space minimum. (In fastwan's code-space convention
            # lo = -zero * scale, so this is q * scale - zero * scale.)
            w = q.float() * scale.unsqueeze(2) - zero.unsqueeze(2) * scale.unsqueeze(2)
            out[name] = w.reshape(t.shape).to(torch.bfloat16)
        else:
            out[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in out.values())
    print(f"exported INT8 reference {len(out)} tensors, {_gb(total):.2f} GiB -> {out_dir}")


# --- smash ----------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True,
                    help="FastWan2.1-T2V-1.3B-Diffusers checkout (text_encoder/ + tokenizer/)")
    ap.add_argument("--out", required=True,
                    help="output directory: text_encoder_q8/ or text_encoder_q4/")
    ap.add_argument("--bits", type=int, choices=[4, 8], default=8,
                    help="8 first (safe), 4 only after INT8 parity holds")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--skip-preflight", action="store_true",
                    help="only for a machine you have already checked by hand")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out)
    if not args.skip_preflight:
        preflight(model_dir, out_dir, args.bits)

    import torch
    from pruna import SmashConfig, smash
    from transformers import UMT5EncoderModel

    print(f"loading encoder from {model_dir / 'text_encoder'} ...")
    model = UMT5EncoderModel.from_pretrained(
        str(model_dir / "text_encoder"), torch_dtype=torch.bfloat16
    ).cuda().eval()

    # Pruna's documented LLM pattern. UMT5 is encoder-only, so the
    # causal-LM loaders (`PrunaModel.from_pretrained`,
    # `AutoHQQHFModel`) are NOT used — the smashed model is exported
    # from its state dict below, never re-loaded through Pruna.
    cfg = SmashConfig()
    cfg["quantizer"] = "hqq"
    cfg["hqq_weight_bits"] = args.bits
    cfg["hqq_group_size"] = args.group_size
    cfg["hqq_compute_dtype"] = "torch.bfloat16"  # string, not torch.dtype:
    # Pruna 0.3.5 SmashConfig is ConfigSpace-backed; hqq_compute_dtype is
    # a Categorical of the STRINGS {"torch.bfloat16", "torch.float16"} and
    # rejects a torch.dtype object with IllegalValueError.
    # No hqq_backend setting: in Pruna 0.3.5 it is a ConfigSpace
    # Constant fixed to "torchao_int4" and ANY assignment raises
    # IllegalValueError (INT8's "torchao_int8" is not a legal value).
    cfg["save_fns"] = ["hqq", "save_before_apply"]
    cfg["load_fns"] = ["hqq"]
    (out_dir / "smash_config.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "smash_config.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, torch.dtype) else v) for k, v in cfg.items()},
        indent=2, default=str,
    ))
    print(f"smashing with HQQ {args.bits}-bit, group {args.group_size} ...")
    smashed = smash(model=model, smash_config=cfg)
    state = {k: v.detach().cpu() for k, v in smashed.state_dict().items()}

    if args.bits == 8:
        export_int8_reference(state, out_dir, args.group_size)
        print("INT8 is a parity reference only — it is NOT loadable by "
              "fastwan-text (affine vs symmetric Q8). Run parity_umt5.py "
              "next; if parity holds, re-run with --bits 4 for the "
              "shippable file, or add an affine-Q8 loader variant.")
    else:
        export_int4(state, out_dir, args.group_size)
        print(f"shippable: {out_dir} (serve with --text-quant q4, after the "
              "parity check in parity_umt5.py)")


if __name__ == "__main__":
    main()
