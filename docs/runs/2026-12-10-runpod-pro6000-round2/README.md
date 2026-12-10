# 2026-12-10: K/V packing as one 2-D copy, and a warp-per-row head_split (round 2)

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`),
run `opt-r2-20261210`, about 40 min of pod time. Card: **NVIDIA RTX PRO 6000
Blackwell Server Edition (sm_120), driver 595.112.07, 600 W, 2430 MHz max SM
clock, 97.9 GB**, the pod of round 1 (`../2026-12-10-runpod-pro6000-lazy-steps`).
"old" is round 1's binary (the PR heads of that round), "new" this round's
working tree. Commands: `cmd1.sh` … `cmd4.sh` (presigned links shown as
`@GET:…@`), helpers in `common.sh`.

What is tried, from round 1's profiles:

- **fastwan-rs / longlive-rs: the causal cache's per-head packing as one
  copy.** LongLive 2.0's denoise spent 537 ms in 51,940 device-to-device
  copies, LongLive 1.0 447 ms in 47,280: `causal.rs` packed the valid
  prefix of each layer's K/V cache (and MemRoPE's V, and the TriAttention
  path's K/V) head by head. The CUDA backend now implements `kv_store`
  (until now the trait default, a copy per head) as one `cuMemcpy2DAsync`
  per call (a row per head, source pitch `n·d`, destination pitch
  `stride·d`; heads = 1 or a pitch ≥ 2 GiB keeps the per-head copies), and
  those packing loops call `kv_store`. The other backends keep their own
  `kv_store`.
- **h3-rs: `fw_head_split_warp4`**, a head_split for `hd = 128` with each
  lane owning four channels (one 8-byte load and store, the RoPE partner
  by `__shfl_sync`, the RMS sum by xor shuffles), against `fw_head_split_warp`
  (`H3_CUDA_HEAD_SPLIT_V1=1`). V2's head_split was 1.22 s of a clip at
  0.76 ms per call (~1.0 TB/s of real traffic).

## Checks (`check --backend cuda`)

| repo | result |
|---|---|
| fastwan-rs | 70 / 70 at 3e-2 |
| longlive-rs | 211 / 211 |
| h3-rs | 208 / 208 with three new `head_split d128` cases (4.0e-3, 6.1e-3, 1.7e-3); 208 / 208 with `H3_CUDA_HEAD_SPLIT_V1=1` |

## Clips

| model | recipe | new | old | bytes |
|---|---|---|---|---|
| LongLive 1.0 | 477 frames 832×480, TAEHV | 23.08 / 23.14 s (20.7 / 20.6 fps) | 23.27 / 23.31 s (20.5 fps) | identical |
| LongLive 2.0 | 509 frames 1280×704, TAEHV | 39.42 / 39.40 s (12.9 fps) | 39.59 / 39.62 s | identical |
| LongLive 1.0 Infinity-RoPE | 477 frames | 23.64 s | 23.75 s | identical |
| fastwan-rs `--causal` (Self-Forcing 1.3B) | 237 frames 832×480, TAEHV | 11.37 / 11.35 s (20.8 / 20.9 fps) | 11.55 / 11.42 s | identical (and run to run) |
| FastH3 V2 (h3) | stored MXFP8, MXFP8 decoder, `--vsa-qk8 --pv8`, tables, `H3_CUDA_LT_NTH=0 H3_CUDA_MX_SPLIT_MIN=16384` | warp4: denoise 35.90 / 35.92 s | V1 kernel 35.98 / 35.99 s; old binary 35.98 / 36.02 s | identical (video and audio, all three) |

`H3_PROFILE=1`, V2 denoise head_split (1600 calls of the 1344×768 shape):
warp4 **0.748 ms / call** (1196 ms), V1 0.759 ms / call (1215 ms).

## Conclusions

- **K/V packing: kept.** Byte-identical everywhere, 0.4–0.8 % faster
  (0.1–0.2 s of a 23–40 s clip), with fewer launches. A modest gain, not
  the ~0.5 s the copy row suggested: that profile syncs after every op,
  which charges each small copy its launch latency.
- **head_split warp4: not kept.** 1.5 % on the kernel, 0.08 s of a 36 s
  denoise: the kernel already moves ~1 TB/s and the per-row work is not
  the limit. A gain here needs the QK norm and RoPE fused into the QKV
  GEMM's epilogue (no separate pass over Q / K), not a faster pass.
- The defaults on this card are GPU-bound in attention and GEMMs; glue
  kernels and copies are each ≤ 3 % of a clip.
