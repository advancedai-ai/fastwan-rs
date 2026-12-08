# Metal backend (`fastwan-metal`)

Native Metal on Apple Silicon Macs: `fastwan-metal` implements the same
`fastwan_core::Backend` op vocabulary directly on Apple's Metal API — **not**
wgpu-on-Metal. wgpu already runs on Metal through WebGPU and stays the
cross-platform fallback; this crate exists so a Mac can run the model on
Metal without the WebGPU layer, and so the kernels can be tuned for the
Apple GPU the way the CUDA ones are tuned for NVIDIA.

> **Status: not yet verified on hardware.** The crate type-checks for
> `aarch64-apple-darwin` and the MSL kernels were re-read against their WGSL
> sources and the CPU reference, but no Mac has run it yet. The designated
> hardware gate is `fastwan check --backend metal` on a NoMac cloud Mac —
> see [`docs/nomac-test.md`](nomac-test.md). Do not claim Metal works until
> that check passes.

## Build and run

macOS 13+ (Ventura) on Apple Silicon, Xcode command-line tools, Rust stable.

```bash
cargo build --release --features metal
./target/release/fastwan check --backend metal     # every op vs the CPU reference
./target/release/fastwan check --backend auto      # Metal is preferred on macOS when built in
./target/release/fastwan bench --layers 4 --backend metal
```

`--backend wgpu` stays the explicit escape hatch on a Mac. Without the
`metal` feature, or off macOS, `--backend metal` bails with the build
command above. `Metal::available()` (used by `auto`) is a cheap device
probe — it does not compile shaders.

## Design

- **f32 activations**, like wgpu and CPU. `check` tolerance is the f32
  tolerance (2e-3). No f16 math path yet.
- **Weights**: f16 pairs packed in u32, unpacked in MSL (`as_type<half2>`),
  f32 fallback where values do not fit f16 or the row length is odd. Q8
  (4 codes/word + per-group scales) and Q4 HQQ (8 codes/word + scale/zero
  pairs) are dequantized **in** the linear kernel — same contract as
  `Backend::weight_q8` / `weight_q4`; nothing is dequantized on the host.
- **Buffers**: `MTLDevice::system_default()` (clear error if none), one
  `MTLCommandQueue`, `StorageModeShared` buffers (unified memory — download
  and write are CPU copies, no staging), blit encoder for `copy`.
  Dispatches are recorded into one command buffer and committed every 64
  (mirrors wgpu's `BATCH=64`); `flush` + `waitUntilCompleted` on
  download / write / sync.
- **Kernels**: MSL in `crates/fastwan-metal/src/shaders/*.metal`, compiled
  eagerly in `Metal::new()` — **one `MTLLibrary` per pipeline key**
  (17 libraries), pipeline states cached in a HashMap like wgpu. One
  library per key is required, not stylistic: MSL compiles a library
  source as a single translation unit, and every shader file defines
  its own `struct P` and helpers, so concatenating them redefined `P`
  fifteen times (Dec 8 2026 NoMac run: 261 errors, `check` never ran).
  `crates/fastwan-metal/src/shaders.rs` assembles each key's source
  (shared helpers + one kernel body) and `check_source` guards it on
  Linux — see `cargo test -p fastwan-metal`. The WGSL logic is ported
  1:1 where possible (workgroup = threadgroup, `workgroupBarrier` =
  `threadgroup_barrier`, shared = threadgroup address space).
  Also: `half` is a reserved type name in MSL and cannot be a struct
  member or local variable — the 16-bit K/V flag is `half_kv` and the
  `head_dim / 2` locals are `half_d`.
- **Attention**: register-tiled flash kernel (dense + VSA fine stage) is
  primary when `d % 16 == 0 && d <= 128`; a plain BK=16 online-softmax
  kernel is the fallback. Both take `kstride` + `half_kv` params so
  `attention_kv` runs over strided / half K/V caches. `kv_caps` returns
  the flash capability for both, like wgpu.
- **VSA**: `vsa_pool` + `vsa_coarse` (radix-select top-k, ported
  mechanically, no atomics — the atomic version was wrong on some GPUs)
  + the flash fine stage over the selected top-k tiles. Implemented
  correctly; no silent fallback to dense. `vsa_prepare` asserts
  `nb <= 2048`.

## v1 limitations

- **Tiled GEMM, not tensor cores**: linear is a 64×64 tiled kernel with
  vec4 shared reads (in the spirit of `linear3.wgsl`); there is no
  Metal equivalent of the CUDA tensor-core kernels yet, and no
  Apple-MPS path. Expect it to trail CUDA on step time; measure before
  claiming otherwise.
- **No buffer recycling yet**: wgpu recycles dropped buffers
  (`Recycler`); Metal allocates a fresh `MTLBuffer` per `alloc` in v1.
  Follow-up: port the recycler.
- **MSL compiles at runtime** in `Metal::new()` (one
  `new_library_with_source` per pipeline key, 17 libraries). First
  `check` pays the compile; later runs reuse the in-process cache
  only — there is no on-disk pipeline cache yet.
- **No f16 math**: weights are stored f16, math is f32. A `linear4h` /
  `flash3h`-style f16 path is a follow-up, after a real-clip PSNR check.
- **macOS only**: off macOS the crate is a stub whose `new()` errors
  "Metal requires macOS", so the workspace still builds and checks
  everywhere.

## Verifying without a Mac

On Linux, `cargo check --workspace --features metal` covers the stub and
the CLI wiring. The real implementation type-checks for Darwin with:

```bash
rustup target add aarch64-apple-darwin
cargo check -p fastwan-metal --target aarch64-apple-darwin
cargo check -p fastwan-cli --features metal --target aarch64-apple-darwin
```

`cargo check --workspace --features metal --target aarch64-apple-darwin`
needs a Darwin C compiler for `ring` (a rustls dependency): this repo's
Linux CI cannot do it, but a `zig cc -target aarch64-macos-none` wrapper
as `CC_aarch64_apple_darwin` (stripping cc-rs's `--target=` / `-arch` /
`-mmacosx-version-min=` flags) makes the check pass on Linux. That proves
types, not kernels: MSL cannot be compiled without Xcode, and no Metal
device exists here. The NoMac run in `docs/nomac-test.md` is the gate.
