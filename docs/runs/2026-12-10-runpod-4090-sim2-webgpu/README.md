# 2-bit and 3-bit FastWan weights on WebGPU (simulated), RTX 4090

2026-12-10, RunPod RTX 4090 (450 W, driver 595.112.07), WebGPU on Vulkan
(the NVIDIA adapter, not llvmpipe), `fastwan generate --backend wgpu`,
832×480×81, VSA, 3 steps, seed 7, prompt embeddings from `fastwan encode`.
Weights from R2 with weights-rs (`weights plan -j 32`: 28.8 GB in 44-59 s;
a first pod stalled at 0.02 GB/s on one range and was replaced).

`--weights simB[-hqq][-gN][-ffn]` (`WeightQuant::Sim`) quantizes the block
linears to B bits with `Q4::quantize_bits` (int4's affine / HQQ grid with
2^B − 1 levels, f16 scale and zero per group), dequantizes, and uploads
native precision: the sample of a B-bit model, at native speed and memory,
on any backend. `-ffn` keeps attention in int8. Control: `sim4-hqq-g64`
against the real `int4-hqq-g64` kernel gives the same weight SNR and clips
40.0 / 32.2 / 31.4 dB Y apart (fox / market / cowboy; the kernels' f32
order differs), so the simulation is the format.

## Weight error (`examples/quant_error.rs`, 330 block matrices, SNR dB)

| format | all | FFN | attention+gate | worst matrix | block bytes |
|---|---|---|---|---|---|
| int8 | 43.6 | 43.3 | 43.8 | 41.7 | 1.51 GB |
| int4-hqq-g64 | 21.2 | 21.0 | 21.3 | 20.2 | 0.82 GB |
| sim4-hqq-g64 | 21.2 | 21.0 | 21.3 | 20.2 | 0.82 GB |
| sim3-hqq-g64 | 14.5 | 14.4 | 14.7 | 13.6 | 0.64 GB |
| sim3-hqq-g32 | 15.9 | 15.8 | 16.0 | 15.3 | 0.73 GB |
| sim2-hqq-g64 | 7.2 | 7.0 | 7.3 | 6.5 | 0.46 GB |
| sim2-hqq-g32 | 8.5 | 8.4 | 8.6 | 8.0 | 0.55 GB |
| sim2-hqq-g16 | 10.2 | 10.2 | 10.3 | 10.0 | 0.73 GB |
| sim2-hqq-g32-ffn | 11.5 | 8.4 | 43.8 | 8.2 | 0.97 GB |
| sim2-hqq-g16-ffn | 13.3 | 10.2 | 43.8 | 10.1 | 1.07 GB |

Each bit costs 6-7 dB. "Block bytes" is what a packed B-bit store would
take (codes + per-group f16 scale and zero); nothing packs below 4 bits yet.

## Clips

Grids: rows native, int4-hqq-g64, sim4-hqq-g64, sim3-hqq-g64,
sim2-hqq-g32, sim2-hqq-g16, sim2-hqq-g32-ffn; columns frames 0, 40, 80.

![fox](fox-grid.jpg) ![market](market-grid.jpg) ![cowboy](cowboy-grid.jpg)

- int4 (real and simulated): clean, another sample of the scene (Y PSNR
  against native 14.9 / 15.4 / 15.2 dB, the band int4 always had).
- 3-bit (g64): the prompt's subject and layout survive, but every clip is
  degraded: soft and smeared (fox), a dithered texture over faces and
  clothes (market), a plasticine 3-D look instead of flat cartoon colours
  (cowboy). Not usable as is.
- **2-bit: every variant is noise** (a regular texture over a colour wash),
  on all three prompts, including g16 and int8 attention with 2-bit FFNs.
  Round-to-nearest with HQQ's zero refinement does not reach 2 bits on this
  1.3 B model; that would take quantization-aware training or a
  codebook / incoherence method (QuIP#, AQLM), i.e. new weights, not a
  load-time format.
- Speed: identical by construction (the weights are native on the device):
  7.4 s per step, 22.2 s denoise, 1.3 s decode; int4's kernel 7.6 s per
  step.

Script: `run.sh` (one prompt over the formats; PSNR with ffmpeg).
