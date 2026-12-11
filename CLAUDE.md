# CLAUDE.md: fastwan-rs

State and invariants only; the reasoning is in `docs/design.md`.

- One op vocabulary (`fastwan_core::Backend`), four implementations. A new op
  means: CPU reference, WGSL kernel, CUDA kernel, Metal kernel, and a case in
  `fastwan-model/src/check.rs`, all in the same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `fastwan check --backend <b>` passes on that hardware. Both pass on an RTX
  4090: 480p step CUDA 1.35 s (VSA) / 2.48 s (dense); WebGPU 12.9 s (VSA),
  clip 42.7 s (`docs/runs/2026-11-03-vast-4090-webgpu-perf`; 6.67 s/step
  with the 2026-11-14 kernels). Neither has run
  on AMD. WebGPU speed varies by host Vulkan driver (152 vs 83 s/step on
  570.86 vs 595.99 with the old kernels): record the driver with every number.
- CUDA speed on an RTX PRO 6000 Server Edition (600 W), 832×480×81 VSA:
  step **0.54 s**, clip 2.21 s (denoise 1.61 s, decode 0.43 s); fastvideo-rs
  on that card class: denoise 1.92 s, decode 0.26 s
  (`docs/runs/2026-11-06-vast-pro6000-opt`). Kernels: tensor-core implicit
  GEMM conv (`fw_conv2d_mma`), radix-select VSA top-k, cuBLASLt bias/GELU
  epilogues (`FASTWAN_CUDA_NO_LT=1` to disable), cp.async-pipelined
  attention with `ldmatrix.trans` V. `FASTWAN_PROFILE=1` gives per-op times
  on CUDA. A 325 W-capped card is ~1.4× slower: record the power limit.
- The decode is pipelined: `TaeHv::launch_chunk` for chunk i+1 is queued
  before chunk i is converted on the host (`Chunk::rgb8`, parallel). Keep
  host work off the GPU's critical path; `--tae-chunk 2` beats 4.
- The MMA attention kernels are not memory-bound: skipping all K/V loads saves
  12% (VSA), skipping the MMAs 37%; the rest is softmax, barriers and latency
  (`docs/runs/2026-11-07-attention-probe-and-decode-pool`). `ldmatrix` K and
  `ex2.approx` were 2% slower; runtime probe branches cost 1.7%: keep
  diagnostics out of the hot kernel. TAEHV reuses buffers across chunks
  (`DecodeState::pool`): 583 → 40 allocations per decode.
- `FASTWAN_CUDA_ATTN_VARIANT` 0|1|2 selects the MMA attention kernels; v2
  (swizzled tiles, 3 blocks/SM) is the default on sm_120+ only: 2% faster
  step there (`docs/runs/2026-11-07-attention-variants`). Check v2 on another
  architecture before defaulting it there. `examples/ptx.rs` + ptxas gives
  registers / spills / smem without a GPU.
- Long videos: `generate --causal` runs a Self-Forcing checkpoint block by
  block (`causal.rs`: 3 latent frames per block, 4 steps, K/V ring cache of
  `--cache-frames` 12 with a `--sink-frames` 3 sink, dense attention). Weights:
  `scripts/convert_self_forcing.py` (torch-free) then `quantize --weights
  native`; public as `v1/self-forcing-1.3b-f16.safetensors` (Apache-2.0). The
  FastWan checkpoint is not causal: use it only for fixed 81-frame clips.
  Checked against strobe's PyTorch causal forward (`hf_parity`). RTX 4090
  CUDA 832×480: 12.9 fps whatever the length (0.84 s denoise + 0.10 s decode
  per 12 frames), first frames at 0.75 s; WebGPU 480×272 ~1.75 s/block
  (`docs/runs/2026-11-14-vast-4090-self-forcing-long`). Below ~320×192 the
  model gives noise (out of distribution, not a bug). A 60 s video drifts
  (a subject leaves and returns) but stays one scene.
- History Forcing's `dmd/model.pt` (same architecture; `xzxxntxdy/History-
  Forcing`, EMA, through `convert_self_forcing.py`; weights have **no stated
  licence**: evaluation only, not hosted) runs two ways. Window cache at its
  trained window, `--cache-frames 21 --sink-frames 3`: 60 s on an RTX 4090
  at Self-Forcing's speed at 21/3 (7.9 fps; 21 frames cost ~30% more than
  12), keeps the prompted subject and moves more, but over-saturates and
  shows light streaks (`docs/runs/2026-11-17-runpod-4090-history-forcing`).
  MemRoPE (`generate --causal --memory memrope`, `CausalConfig::
  history_forcing`, its demo config): the cache is `[sink 3 | long EMA |
  short EMA | recent 4 | block 3]` in slot order; keys are stored
  **unrotated** and `rope_heads` rotates the valid prefix at slot positions
  0.. every forward into the scratch (queries at the block's slots;
  `attention_kv` reads it, and V in place, where the backend is strided); a
  new block that does not fit averages the evicted recent frames over all
  their tokens (`kv_ema`) into the memory frames (α 0.01 / 0.1; the first
  eviction sets both) and the kept recent frames move up through the
  scratch (no self-copies on WebGPU). MemRoPE caches are f32 (`half_kv` is
  ignored). Checked against a transcription of MemRoPE's attention
  (`make_memrope_fixture.py`, `hf_parity` 3e-7). RTX 4090 (595.99), 12-frame
  cache: 63 s at 832×480 in 96 s (10.5 fps, ~3 % over the window cache),
  stable; the same weights on the 12-frame window cache break up mid-clip
  (`docs/runs/2026-11-17-vast-4090-history-forcing`). After the merge with
  main's cache ops the MemRoPE clip is byte-identical to the branch's, CUDA
  70 / 70, WebGPU 70 / 70 on that 4090
  (`docs/runs/2026-11-18-vast-4090-merge-check`). VSA check cases take
  bf16-representable inputs: CUDA's bf16 upload rounding flips top-k picks
  on near-ties of random scores (0.29 on a draw main's new cases produced).
- Wan2.1-T2V-14B (`WanConfig::wan21_14b`; `SafetensorsDir::wan_config`
  infers any Wan DiT's config from its shapes, so `generate` / `quantize`
  take it unflagged) with LongLive-Plug's few-step LoRA
  (`generate --schedule longlive-plug --adapter FILE[:STRENGTH]`, Apache-2.0):
  `DmdSchedule::longlive_plug_wan` is LightX2V's step-distill ladder from the
  adapter's `inference_config.json` (1000 / 750 / 500 / 250 shifted 5:
  σ 1 / 0.9375 / 0.833 / 0.625, timesteps σ·1000 fractional, Euler
  `x − (σ − σ_next)·v`, last step x0, no CFG; `DmdSchedule::renoise` false).
  Adapters (`fastwan_core::lora`: Wan or Diffusers names, PEFT / ComfyUI
  prefixes, per-module `.alpha`) stay **unmerged** branches on the block
  linears, never merged into the bf16 / f16 device weights: W x, then x·Aᵀ
  and ·Bᵀ in 2048-row chunks, `Backend::add_act` adding the delta before
  the FFN's GELU; fused QKV / KV get a block-diagonal B, stacked adapters
  concatenate ranks (the CFG LoRA at 0.5 stacks on the few-step one, as
  LongLive-Plug combines them for Wan). The checker holds the branches to
  the merged f32 weights on the CPU (1.4e-7). RTX PRO 6000 Server Edition
  (580.178.04): 832×480×81 in 24.9 s after load (4 × 5.65 s, the branch
  0.48 s of each), 33 GB; the same 4 steps without the adapter make a grey
  blur (`docs/runs/2026-11-19-vast-pro6000-wan14b-plug`).
- LightX2V: LightTAE (`lighttaew2_1[_v2]`) is TAEHV's network on raw VAE
  latents: `TaeConfig::lighttaew2_1` (chosen by file name) applies `z·std +
  mean` (Wan 2.1 VAE stats; a 1×1 diagonal conv on the device, so
  `launch_chunk_dev` gets it too) before TAEHV's clamp; it cannot be folded
  into the first conv (the clamp comes first). `convert_lightx2v_fp8.py`
  decodes `lightx2v/Self-Forcing-FP8` (E4M3 × per-row scale) to bf16
  exactly. LightTAE vs TAEHV on the same latents: 35.4 dB, same cost; the
  FP8 weights make another sample of the scene (21 dB vs bf16), like int4.
- K/V cache ops: `kv_store` (one dispatch per run of slots, all heads) and
  `attention_kv` (flash3 reads the cache in place with a head stride; no
  prefix packing), `alloc_kv(n, half)` for a 16-bit cache (f16 pairs via core
  `unpack2x16float`, no `shader-f16`; `CausalConfig::half_kv`). CUDA keeps its
  bf16 cache and the copy path (trait defaults, `kv_caps`).
- Browser long videos (`Engine.generateLong` / `stop`; Prompt Studio offers
  them for manifest variants with `"causal": true`). Desktop: 480×272 and
  640×352, f32 cache unless `?halfkv=1`. Phones (`"mobile": true` variants,
  public `sf4` = 4-bit Self-Forcing): 320×192 (cache 12) or 480×272 (cache
  9), 16-bit cache (`setHalfKv`, default on phones), 200 MB of frames. The
  loop is pipelined (block b queued before block b−1's frames are awaited,
  `Wgpu::readback_begin` / `Readback::wait`) and the latent never leaves the
  GPU (`TaeHv::launch_chunk_dev`). SwiftShader parity 99.93%, max 1 level,
  desktop and phone settings. Headless Chrome on one RTX 4090 host (Japan,
  615.71.09) stalled some blocks (8–42 s vs 1.6 s); two other 4090s (595.71
  and 615.71.09) ran flat with and without the buffer pool, so it looked host-
  specific, cause unknown (`docs/runs/2026-11-18-vast-4090-buffer-pool`).
  WebGPU buffers are recycled per device (`Recycler`: dropped storage buffers
  and uniforms go to a free list after the next submit, reused for the same
  size and usage, zero-filled with `clear_buffer`): 2,772 → 3 allocations per
  block, 17% faster on one host. Staging buffers are destroyed after the next
  submit (wgpu's web backend never frees a dropped buffer); `KeepAlive`
  submits an empty batch every 20 ms during readbacks.
- Attention: VSA (sparsity 0.8) is the default whenever every block has
  `to_gate_compress` (FastWan does) **and the clip has ≥ 21 latent frames
  (81 frames)**; `--attention dense` to compare. Shorter clips under VSA
  decay at the end into blocky noise (17–65 frames, CUDA and WebGPU) while
  dense stays clean, so auto picks dense there
  (`docs/runs/2026-11-14-vast-4090-short-clips-vsa`). The VSA
  CPU path is fastvideo-rs's host oracle; keep GPU kernels checked against it.
- No host wait in the step loop (fastvideo-rs's lazy step events and
  device-residency rule, its `docs/perf/h3-denoise-graphs.md` / ADR-0003):
  CUDA `upload` / `upload_table` / `write` go through a pinned ring
  (`UploadRing`, 128 MB, sources ≤ 32 MB; `FASTWAN_CUDA_NO_PIN=1` restores
  the pageable copy + stream sync each), and the DMD loop records an event
  per step (`Backend::mark`, `clock::StepClock`) instead of a sync, so the
  next step's host noise draw (~42 ms for 81 frames on a 4-core host) runs
  under the device's forward. `FASTWAN_STEP_SYNC=1` restores the sync per
  step. On an RTX PRO 6000 Server Edition (256-core host): byte-identical
  with and without both switches, and no faster (denoise 1.58 s either
  way): that host never made the GPU wait. CUDA `check` 70 / 70
  (`docs/runs/2026-12-10-runpod-pro6000-lazy-steps`). `causal.rs` packs
  cache prefixes with `kv_store` (all heads in one call; CUDA does it as
  one `cuMemcpy2DAsync`), never a copy per head: `--causal` 237 frames
  11.5 → 11.36 s, byte-identical (`docs/runs/2026-12-10-runpod-pro6000-round2`).
- Rentals: `scripts/vast/` (no SSH; R2 command channel). Arm a destroy timer
  at rent time, `timeout` every command, run the decisive work first.
  The boot pulls the weights with weights-rs's `weights plan -j 32` (its
  release binary, `FASTWAN_WEIGHTS_URL`, or `<run>/bin/weights`; curl per
  file when the CLI fails, skipping complete files).
- WebGPU refuses software adapters for bench/generate/serve
  (`FASTWAN_ALLOW_SOFTWARE=1` overrides): a missing driver dependency makes
  wgpu fall back to llvmpipe silently.
- CUDA kernels load as SASS: NVRTC compiles `kernels.cu` for the device's
  own SM (`sass_arch`, `compile_cubin`, `nvrtcGetCUBIN`), PTX for
  `compute_XY` only as a fallback (fastvideo-rs's `nvrtc_sass` rule: NVRTC
  13.4 PTX did not load on driver R595, CUDA_ERROR_UNSUPPORTED_PTX_VERSION).
  `cargo test -p fastwan-cuda` compiles cubins for sm_89 / sm_120 with
  libnvrtc alone.
- WGSL kernels and their CUDA twins share structure (`fw_<op>` in
  `kernels.cu`). Change both. `fw_` because `norm` collides with a CUDA builtin.
  The MSL kernels in `fastwan-metal/src/shaders/` mirror the WGSL ones 1:1
  (workgroup = threadgroup, `workgroupBarrier` = `threadgroup_barrier`); a
  WGSL change that alters indexing or epilogues needs the MSL twin updated
  too, and the gate is `fastwan check --backend metal` on a Mac
  (`docs/nomac-test.md`), not a Linux type-check.
- Shader change → `python3 web/build.py` (the test page inlines the shaders;
  `web_page_embeds_current_shaders` fails otherwise).
- WebGPU kernel defaults (2026-11-14, RTX 4090): `linear4` (128×128 GEMM, 8×8
  per thread, vec4 shared reads; bit-identical to linear3) + `flash3` (4
  threads per softmax row, vec4 panels). Chrome 10.9 → 5.75 s/step at
  832×480, native 10.7 → 6.67 s (`docs/runs/2026-11-14-vast-4090-webgpu-kernels`).
  `FASTWAN_WGPU_LINEAR` / `FASTWAN_WGPU_FLASH` natively, `?kernels=L,F` in the
  page, select others for A/B. Measure kernel changes in Chrome too: Dawn and
  naga compile the same WGSL very differently (flash2 was 1.7× slower
  natively, faster in Chrome).
- WGSL: never index a vector dynamically (`v[j]` in a loop), not even small
  vec4s: NVIDIA's Vulkan compiler moves them to local memory (flash2 → flash3:
  119 → 47 ms by unrolling only that). Never store one component of a shared
  vec4 (may compile to read-modify-write and race): store whole vec4s.
- WGSL: write per-thread register blocks as named vec4 accumulators, never
  arrays indexed in loops. NVIDIA's Vulkan compiler kept those arrays in local
  memory: unrolling made the GEMM 5.75× and flash attention 7.8× faster.
  `FASTWAN_PROFILE=1` gives per-kernel GPU time; check it after kernel work.
- WebGPU f16 math (`FASTWAN_WGPU_F16=1`, `?f16=1`; needs `shader-f16`) is
  opt-in. Current kernels: `linear4h` / `flash3h` (vec4<f16> tiles, 16-term
  f16 partial sums flushed into f32): 62/62 checks; RTX 4090 Chrome GEMMs
  1.11–1.24×, attention 1.62×, native step −7%
  (`docs/runs/2026-11-17-vast-4090-stalls-f16-phones`). AMD RDNA1 Mac
  (Chrome → Metal): attention 1.33×, cached attention 1.34×, but GEMMs
  0.90×, hence `FASTWAN_WGPU_F16=attn` / `?f16=attn` (f16 attention, f32
  GEMMs). Bench FLOP counts are f64: usize is 32 bits on wasm. The old `linear3h` /
  `flash_h` were 8.5% slower (`docs/runs/2026-11-03-vast-4090-f16`). Default
  it on only after a real-clip PSNR check and AMD / Apple numbers (Prompt
  Studio `?selftest=1` → Benchmark f32 vs f16).
- `--weights int8` (`fastwan_core::quant::Q8`: symmetric int8, one f32 scale
  per 128 input columns) applies to the block linears only. The CPU backend
  dequantizes and is the reference the kernels are checked against. On an RTX
  4090 it cuts peak VRAM by 1.3 GB (CUDA) / 1.5 GB (WebGPU) at equal speed,
  and moves the clip less than switching backends does: 34.6 dB vs a 33.5 dB
  bf16-vs-f32 baseline (`docs/runs/2026-11-03-vast-4090-int8`). Off by default.
- `--weights fp8` (opt-in, load-time only; `quant::F8` + `fq8_rows`): W8A8,
  E4M3 weights per output row and each token's activations per row at every
  block linear. CUDA sm_89+: `fw_fp8_quant_rows` → cuBLASLt E4M3 GEMM (f32
  accumulate, bf16 out) → `fw_fp8_epilogue` (scales, bias, GELU); older GPUs
  or `FASTWAN_CUDA_NO_FP8=1`: the same rounded values in bf16. E4M3 is coded
  in software on every backend (round to nearest even, saturate at 448) so
  codes match the CPU bit for bit. RTX 4090: clip denoise −5.6%, long video
  −7.8%, −1.0 to −1.3 GB, clip 21.6–27.4 dB vs native (int8 29.9), no
  artifacts. The GEMMs halve but the two extra activation passes eat most of
  it (`docs/runs/2026-11-24-vast-4090-fp8-option`). A per-tensor activation
  scale (fp8t, tried and removed) does not fuse them: cuBLASLt on sm_89 has
  no FP8 kernel with a device alpha vector, so it was slower than fp8
  (`docs/runs/2026-11-24-vast-4090-fp8-per-tensor`); only per-tensor weight
  scales too would fuse, untried. Not offered in the browser.
- int8 browser variants are public (`i8`, `si8` in the manifest: 1.56 / 1.49
  GB vs 2.98 / 2.84 GB f16): GPU memory −1.1 to −1.3 GB, quality like a
  backend switch, 13–14% slower in Chrome (`docs/runs/2026-11-24-vast-4090-int8-fp8-eval`).
- 4-bit (`--weights int4[-hqq][-gN][-ffn]`, `quant::Q4`): real kernels on all
  four backends. Every variant changes the sample for a seed (fox 21–23 dB vs
  int8's 34.6) without visible artifacts. Quantized checkpoints
  (`fastwan quantize`, format in `export.rs`, stored in R2 under
  `fv-weights/weights/fastwan21-1.3b-quant/`): int4-hqq-g64-ffn 1.18 GB,
  int4-hqq-g64 0.88 GB vs ~2.9 GB f16; CUDA peak 3.4 / 3.1 GB, WebGPU 5.4 /
  5.1 GB (`docs/runs/2026-11-03-vast-4090-q4-store`). A stored file decides
  its own format. `WeightQuant::for_key` is the one rule for which linears get
  which format; check gate / weight presence with `has_linear`, never
  `contains("….weight")` (a quantized file stores `.weight.q4`).
- WGSL: zero loop-local accumulators explicitly. Dawn (Chrome) on SwiftShader
  carried a `var` declared in a loop body across iterations, which broke
  multi-chunk flash attention while naga/wgpu passed. Run the bench page in
  Chrome as well as `cargo test` after shader changes.
- WGSL: no workgroup atomics. `vsa_coarse`'s top-k counted with
  `atomic<u32>` (store / add / load across barriers) and picked the wrong
  tiles for 74% of queries on an AMD RDNA1 Mac (Chrome → Metal) while Apple,
  NVIDIA and SwiftShader were exact: every 5 s clip was noise there. It is now
  a radix select (4-bit passes, byte counters packed per thread, two-level
  sums), with the picks written by all threads after a prefix scan and one
  exp per tile, and the query mean in workgroup memory. RTX 4090 (Vulkan),
  832×480, 12 heads: 3.25 ms/call vs 5.96 (atomic) and 9.38 (radix without
  the shared query mean); a 30-layer VSA step 7.54 → 7.39 s, coarse 3.5 →
  1.2% (`docs/runs/2026-11-17-vast-4090-vsa-coarse`). lavapipe ranked these
  wrongly: time kernels on a real GPU (`examples/vsa_bench.rs`,
  `FASTWAN_WGPU_SHADER_<kernel>=file.wgsl` swaps one without a rebuild). The browser self-test
  (`?selftest=1`: `check::ops_deferred` + VSA stage by stage against
  `vsa::coarse_reference`) finds such per-GPU failures; ask for its output.
- WGSL auto layouts drop unused bindings, so every declared binding must be
  statically used (see the guard lines at the end of `conv.wgsl` and
  `elementwise.wgsl`).
- Weight keys are the Diffusers / taehv positional names, checked against
  `weights::wan_manifest` / `tae_manifest`. A missing key is an error, never a
  default.
- No speed claim without a measurement on named hardware.
- The Wan DiT and UMT5 are tested against transformers / diffusers fixtures
  (`scripts/reference/make_fixtures.py`, tiny random weights, checked in). A
  change to either model must keep `hf_parity` green; regenerate fixtures
  only when the reference library changes, and say which version.
- `fastwan encode` + `fastwan serve --gallery <dir>`: precomputed prompt
  embeddings (f16, real tokens, `gallery.rs`), engine without the text
  encoder; only gallery prompts are accepted (400 otherwise). Gallery vs live
  encoder: 39.4 dB on a clip (`docs/runs/2026-11-04-vast-4090-gallery`).
- `fastwan serve` binds 127.0.0.1 and sends CORS headers only for the one
  `--allow-origin` site; `/api/generate` also rejects non-JSON bodies and
  foreign `Origin`s (a cross-site form POST skips the preflight). Keep both.
  `web/demo.html` is compiled into the binary (`include_str!`); rebuild after
  editing it.
- Site: https://fastwan.dev (also https://fastwan.pages.dev; Cloudflare Pages project `fastwan`, account
  "Maximal"), built by `web/build.py` into `web/site/` and deployed with
  `scripts/deploy-pages.sh`. Classic Pages, not Workers: no `--force` needed now.
- In-browser mode (`crates/fastwan-web`, wasm via `scripts/build-web.sh` →
  `web/pkg`, wasm-bindgen pinned `=0.2.127` to match wgpu 30): weights stream
  from the public bucket `fastwan-public/v1/` (`manifest.json`, served at
  `PUBLIC_WEIGHTS` in `web/demo.html` = `https://weights.fastwan.dev/v1`, the bucket's custom domain; fv-weights stays
  private; CORS is an origin allowlist, add new site domains to it), one block per Range request, so DiT files must be block-ordered
  (`export::write` keeps the given order; `quantize_dit` sorts head first, then
  `blocks.N`). Blocking `download` panics on wasm: use `download_async`; no
  `Instant` on wasm. In the browser wgpu's default error handler panics
  inside a JS callback, which left generate's promise pending forever (the
  "stuck after step 3" report): `Wgpu` records uncaptured errors and device
  loss (`fault()`), the web driver uses `try_download_async` and refuses a
  size whose largest buffer exceeds the binding cap before denoising, and the
  page fails the call on a wasm `RuntimeError`. Tiny-model parity vs the CPU (SwiftShader Chrome): f4/f16
  clips and the upscaler 99.9% byte-exact, max 1 level.
- Upscaler (`upscale.rs`, Real-ESRGAN `realesr-animevideov3`, BSD-3, ×4):
  convs on the backend with `ConvEpilogue::Prelu`, pixel-shuffle + nearest
  skip in `pack_rgba8` (below). ×2 is the same network then a 2×2 box filter
  in `pack_rgba8` (`PackShape::down`; `Upscaler::set_output_scale`): no fast
  ×2 model beat bicubic. `unpack_rgba8` feeds packed frames (a decoder's
  output, or uploaded RGBA) to `Upscaler::launch_words` on the device. Real
  weights match a numpy SRVGGNetCompact 100% (`scripts/upscale/parity.py`).
  CLI `generate --upscale <file> --upscale-x 2|4`, clips and `--causal` (per
  block); `serve --upscaler <file>`, `upscale: 2|4` per request. RTX 4090
  CUDA: 81 frames 832×480 ×4 in 2.99 s, ×2 1.39 s; long 832×480 ×2 8.2 fps
  (10.8 without). Browser: upscaled as it plays into a window of at most
  768 MB (96 MB on phones, ×2 only) from the playhead forward, any size and
  long videos; playback waits for each upscaled frame; frames per call adapt
  (one at first: a long submission trips the GPU watchdog). Chrome on a
  4090: 16-26 ms/frame (480×272), 43-53 ms (832×480), ~14.5 fps playback,
  long-video generation unchanged (`docs/runs/2026-11-18-vast-4090-upscale-everywhere`).
  CUDA `copy` takes f32-flagged (packed word) buffers too.
- `pack_rgba8` (+ `alloc_words` / `upload_words` / `download_rgba8`): TAEHV's
  and the upscaler's last step on the device, frames out as packed RGBA. A
  packed word is not a valid f32 in general: WGSL writes it through a u32
  view, CUDA through an f32-flagged buffer (activations are bf16), and the
  upscaler's residual is the exact 8-bit input (bf16 lost a level). Native
  win is small (decode 0.36 → 0.33 s, upscale 0.99 → 0.87 s, output
  identical); the browser loses its per-pixel loops
  (`docs/runs/2026-11-13-vast-4090-gpu-pack-browser`).
- In the browser on an RTX 4090 (Chrome, real GPU): 832×480×81 in 18.9 s
  (5.75 s/step; 35.7 s before the 2026-11-14 kernels), 480×272×81 in 5.2 s. Upscaled frames stay on
  the GPU and are drawn on a WebGPU canvas over the 2D one
  (`fastwan_wgpu::CanvasView`, wasm only): the low-res clip plays at once,
  first 1080p frame 0.5 s after the decode, all 81 in 1.4–1.7 s (was 2.4–2.6
  s with readback; `docs/runs/2026-11-13-vast-4090-browser-upscale-gpu`). In
  a browser dropping a buffer destroys it: drop the upscaler's intermediates
  only after a fence. Headless screenshots do not capture that WebGPU
  canvas: check what is shown by reading the frame back. Playwright's headless
  *shell* has no `navigator.gpu`: use the full Chromium build. Vast hosts
  differ in whether they expose Vulkan; `fastwan check --backend wgpu` must
  name NVIDIA, not llvmpipe. `fastwan serve` marks its page
  (`fastwan-served` meta); only that page hides browser mode.
- Phones (`MOBILE` in `web/demo.html`: iPhone / iPad / Android UA): the tab's
  memory limit covers GPU memory and iOS resets the tab when it is crossed
  (reported: reset during step 1 at the defaults, ~2 GB: 0.9 GB weights + 1 GB
  activations + decode). There: 4-bit only, 480×272 only, ≤ 33 frames, upscale
  ×2 only; the engine (`createEngine(…, mobile)`) runs the FFN in 1024-token
  chunks, decodes one latent frame at a time and submits every 8 dispatches.
  Not yet measured on a real phone. A `fastwan.run` breadcrumb in
  localStorage names the stage if the tab dies; the next visit shows it.
- Headless Chrome on SwiftShader needs `--use-vulkan=swiftshader
  --use-webgpu-adapter=swiftshader --use-angle=swiftshader`: with only the
  adapter flag, drawing on a WebGPU canvas loses the device ("Destroyed").
- Metal (`fastwan-metal`, `docs/metal.md`): native Metal on Apple Silicon,
  f32 activations, f16/Q8/Q4 weights dequantized in the linear kernel, flash
  attention for `d % 16 == 0 && d <= 128` with a plain BK=16 fallback, VSA
  ported (radix-select top-k, no atomics). `--backend metal` needs
  `--features metal` on macOS 13+; `auto` prefers it there when a device
  answers. v1 is a 64×64 tiled GEMM (no tensor cores, no MPS), no buffer
  recycling, MSL compiled at runtime on first use. Not yet verified on
  hardware: the gate is `fastwan check --backend metal` on a NoMac Mac
  (`docs/nomac-test.md`); the GitHub `macos` workflow runs the same check
  on a macos-15 runner as a real gate, no `continue-on-error`.
- Tests: `cargo test --workspace` (needs a Vulkan driver for the WebGPU suite:
  `mesa-vulkan-drivers`); NVRTC kernel compile needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`).
- Releases: semantic-release (`.releaserc.json`, tooling pinned in
  `package.json`) runs on every push to `main` (`release.yml`). Conventional
  Commits decide the version (`feat` minor, `fix` / `perf` / `revert` patch,
  `!` or a `BREAKING CHANGE:` footer minor while the major is 0, everything
  else releases nothing); the repo squash-merges, so the **PR title** is the
  commit and the `pr-title` check enforces the form. It tags `vX.Y.Z` and
  writes the notes into a draft GitHub release; the binaries are then built
  from the tag with the version stamped into the checkout
  (`scripts/release/stamp-version.sh`: Cargo.toml / Cargo.lock in git stay at
  0.1.0, nothing is pushed back to `main`, `fastwan --version` is the tag)
  and attached, and the draft is published only when every asset is there.
  Assets: `fastwan-<version>-x86_64-linux-cuda12.tar.gz` (`--features cuda`) and `…-cuda13.tar.gz` (`--features cuda-13`), both with the WebGPU and CPU backends, each with a `.sha256`. The browser build (`fastwan-web`) and the Pages site are not part of it. A failed build job is
  re-run from the Actions tab; a new push would release the next version and
  strand the draft. A repo with no `vX.Y.Z` tag makes the workflow stop
  rather than release 1.0.0: tag the current version once. Untested until
  the first release runs; the first one is the test.
