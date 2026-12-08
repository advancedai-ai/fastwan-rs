//! Native Metal backend (macOS only): one MSL kernel per [`Backend`] op.
//!
//! Dispatches are recorded into one command buffer and committed in batches
//! (64 dispatches, like the WebGPU backend); a host write or read flushes
//! first, so queue ordering always matches program order.

use fastwan_core::backend::{Act, Backend, ConvEpilogue, ConvShape, NormKind, PackShape};
use fastwan_core::vsa::VsaSpec;
use std::collections::HashMap;
use std::sync::Mutex;

use crate::InitError;

const COMMON: &str = include_str!("shaders/common.metal");
const LINEAR: &str = include_str!("shaders/linear.metal");
const CONV: &str = include_str!("shaders/conv.metal");
const ATTENTION: &str = include_str!("shaders/attention.metal");
const FLASH: &str = include_str!("shaders/flash.metal");
const NORM: &str = include_str!("shaders/norm.metal");
const HEADS: &str = include_str!("shaders/head_split.metal");
const ELEM: &str = include_str!("shaders/elementwise.metal");
const KV: &str = include_str!("shaders/kv.metal");
const PACK: &str = include_str!("shaders/pack.metal");
const UNPACK: &str = include_str!("shaders/unpack.metal");
const MEMORY: &str = include_str!("shaders/memory.metal");
const VSA_POOL: &str = include_str!("shaders/vsa_pool.metal");
const VSA_COARSE: &str = include_str!("shaders/vsa_coarse.metal");

/// Submit after this many recorded dispatches.
const BATCH: usize = 64;
/// Max threadgroups per dispatch dimension.
const MAX_DIM: u64 = 65535;
/// Threadgroup memory the flash kernel declares (Q|K panel, S tile, row
/// state, token tables).
const FLASH_SHARED: u64 = (2048 + 4160 + 5 * 64 + 2 * 64) * 4;

/// A flat device buffer of f32 words (`StorageModeShared`: CPU-visible).
pub struct MBuf {
    buf: metal::Buffer,
    len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WKind {
    F32,
    F16,
    Q8,
    Q4,
}

/// A `[rows, cols]` matrix in the backend's storage precision.
pub struct MWeight {
    buf: MBuf,
    rows: usize,
    cols: usize,
    kind: WKind,
    /// Q8: per-group scales; Q4: interleaved (scale, zero) pairs.
    scales: Option<MBuf>,
    group: usize,
}

/// VSA state for one token grid.
pub struct MVsa {
    slot: MBuf,
    bsz: MBuf,
    pooled: MBuf,
    coarse: MBuf,
    sel: MBuf,
    nb: usize,
    topk: usize,
    heads: usize,
    d: usize,
    seq: usize,
    scale: f32,
}

struct Pending {
    cb: Option<metal::CommandBuffer>,
    enc: Option<metal::ComputeCommandEncoder>,
    n: usize,
}

pub struct Metal {
    device: metal::Device,
    queue: metal::CommandQueue,
    library: metal::Library,
    pipelines: Mutex<HashMap<String, metal::ComputePipelineState>>,
    pending: Mutex<Pending>,
    dummy: MBuf,
    /// The register-tiled flash kernel fits this device's threadgroup memory.
    flash_ok: bool,
}

/// A GEMM shader reading f32 weights.
fn weight_src(src: &str, f16: bool) -> String {
    if f16 {
        src.replace("{W_TYPE}", "uint").replace(
            "{W_LOAD}",
            "half2 hh = as_type<half2>(w[i >> 1u]); return (i & 1u) == 0u ? float(hh.x) : float(hh.y);",
        )
    } else {
        src.replace("{W_TYPE}", "float")
            .replace("{W_LOAD}", "return w[i];")
    }
}

/// A GEMM shader reading int8 codes packed 4 per word, sign-extended and
/// scaled per group (`p.grp` columns per scale, binding 5).
fn q8_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "uint b = (w[i >> 2u] >> ((i & 3u) * 8u)) << 24u; return float(as_type<int>(b) >> 24) * wscale[i / p.grp];",
    )
}

/// The 4-bit twin: 8 codes per word, `(q - zero) * scale` per group with
/// (scale, zero) pairs at binding 5.
fn q4_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "uint c = (w[i >> 3u] >> ((i & 7u) * 4u)) & 15u; uint g = i / p.grp; return (float(c) - wscale[2u * g + 1u]) * wscale[2u * g];",
    )
}

/// One library source: the shared helpers plus every kernel, each entry
/// point named after its pipeline key (`kernel void FN(` -> the key).
fn library_source() -> String {
    let mut src = String::from(COMMON);
    let mut add = |key: &str, body: String| {
        src.push_str(&body.replace("kernel void FN(", &format!("kernel void {key}(")));
    };
    add("linear_f32", weight_src(LINEAR, false));
    add("linear_f16", weight_src(LINEAR, true));
    add("linear_q8", q8_src(LINEAR));
    add("linear_q4", q4_src(LINEAR));
    add("conv_f32", weight_src(CONV, false));
    add("conv_f16", weight_src(CONV, true));
    for (key, body) in [
        ("elementwise", ELEM),
        ("norm", NORM),
        ("head_split", HEADS),
        ("attention", ATTENTION),
        ("flash", FLASH),
        ("kv_store", KV),
        ("pack", PACK),
        ("unpack", UNPACK),
        ("memory", MEMORY),
        ("vsa_pool", VSA_POOL),
        ("vsa_coarse", VSA_COARSE),
    ] {
        add(key, body.to_string());
    }
    src
}

impl Metal {
    pub fn new() -> Result<Self, InitError> {
        let device = metal::Device::system_default().ok_or_else(|| {
            InitError("no Metal device: this Mac has no Metal-capable GPU".to_string())
        })?;
        let queue = device.new_command_queue();
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V2_4);
        let library = device
            .new_library_with_source(&library_source(), &opts)
            .map_err(|e| InitError(format!("Metal shader compile failed: {e}")))?;
        let dummy_buf = device.new_buffer(16, metal::MTLResourceOptions::StorageModeShared);
        let flash_ok = device.max_threadgroup_memory_length() >= FLASH_SHARED;
        Ok(Self {
            device,
            queue,
            library,
            pipelines: Mutex::new(HashMap::new()),
            pending: Mutex::new(Pending {
                cb: None,
                enc: None,
                n: 0,
            }),
            dummy: MBuf {
                buf: dummy_buf,
                len: 4,
            },
            flash_ok,
        })
    }

    /// The device's name, e.g. "Apple M4 Pro".
    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    /// Whether a Metal device exists on this machine (no shaders compiled).
    /// Used by the CLI's `Auto` backend resolution.
    pub fn available() -> bool {
        metal::Device::system_default().is_some()
    }

    /// The largest single buffer this device accepts (the memory planner
    /// splits the FFN and decoder to stay under it).
    pub fn max_binding(&self) -> u64 {
        self.device.max_buffer_length()
    }

    fn pipeline(&self, key: &str) -> metal::ComputePipelineState {
        let mut map = self.pipelines.lock().unwrap();
        if let Some(p) = map.get(key) {
            return p.clone();
        }
        let func = self
            .library
            .get_function(key, None)
            .unwrap_or_else(|e| panic!("Metal function {key} missing: {e}"));
        let p = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .unwrap_or_else(|e| panic!("Metal pipeline {key}: {e}"));
        map.insert(key.to_string(), p.clone());
        p
    }

    /// Record one dispatch. `params` is the uniform block as 32-bit words
    /// (padded to a multiple of 16 bytes, as `set_bytes` requires).
    fn dispatch(
        &self,
        key: &str,
        params: &[u32],
        bufs: &[&MBuf],
        groups: metal::MTLSize,
        threads: metal::MTLSize,
    ) {
        let pipe = self.pipeline(key);
        let mut words = params.to_vec();
        while !words.len().is_multiple_of(4) {
            words.push(0);
        }
        let mut pend = self.pending.lock().unwrap();
        if pend.cb.is_none() {
            pend.cb = Some(self.queue.new_command_buffer().to_owned());
        }
        if pend.enc.is_none() {
            let cb = pend.cb.as_ref().unwrap();
            pend.enc = Some(cb.new_compute_command_encoder().to_owned());
        }
        {
            let enc = pend.enc.as_ref().unwrap();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_bytes(
                0,
                (words.len() * 4) as u64,
                words.as_ptr() as *const std::ffi::c_void,
            );
            for (i, b) in bufs.iter().enumerate() {
                enc.set_buffer((i + 1) as u64, Some(&b.buf), 0);
            }
            enc.dispatch_thread_groups(groups, threads);
        }
        pend.n += 1;
        if pend.n >= BATCH {
            let enc = pend.enc.take().unwrap();
            enc.end_encoding();
            let cb = pend.cb.take().unwrap();
            pend.n = 0;
            drop(pend);
            cb.commit();
        }
    }

    /// Commit the pending command buffer and wait for it to finish.
    fn flush(&self) {
        let mut pend = self.pending.lock().unwrap();
        if let Some(enc) = pend.enc.take() {
            enc.end_encoding();
        }
        if let Some(cb) = pend.cb.take() {
            pend.n = 0;
            drop(pend);
            cb.commit();
            cb.wait_until_completed();
        }
    }

    fn new_buffer(&self, bytes: u64) -> metal::Buffer {
        self.device
            .new_buffer(bytes.max(16), metal::MTLResourceOptions::StorageModeShared)
    }

    fn alloc_buf(&self, len: usize) -> MBuf {
        let b = self.new_buffer((len.max(1) * 4) as u64);
        // Zero-fill, as a fresh buffer: Shared storage is CPU-visible.
        unsafe { std::ptr::write_bytes(b.contents(), 0, b.length() as usize) };
        MBuf { buf: b, len }
    }

    fn upload_words(&self, words: &[u32]) -> MBuf {
        let data = if words.is_empty() { &[0u32][..] } else { words };
        MBuf {
            buf: self.device.new_buffer_with_data(
                data.as_ptr() as *const std::ffi::c_void,
                (data.len() * 4) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            ),
            len: data.len(),
        }
    }

    fn download_bytes(&self, buf: &MBuf) -> Vec<u8> {
        self.flush();
        let ptr = buf.buf.contents() as *const u8;
        unsafe { std::slice::from_raw_parts(ptr, buf.len * 4).to_vec() }
    }

    /// `n` threadgroups as a (x, y) grid within the per-dimension limit.
    fn grid(n: usize) -> metal::MTLSize {
        let n = n.max(1) as u64;
        if n <= MAX_DIM {
            metal::MTLSize {
                width: n,
                height: 1,
                depth: 1,
            }
        } else {
            let y = n.div_ceil(MAX_DIM);
            metal::MTLSize {
                width: n.div_ceil(y),
                height: y,
                depth: 1,
            }
        }
    }

    fn threads256() -> metal::MTLSize {
        metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn elementwise(
        &self,
        op: u32,
        x: &MBuf,
        y: Option<&MBuf>,
        aux: Option<&MBuf>,
        n: usize,
        extra: [u32; 8],
        s: [f32; 2],
    ) {
        let mut p = vec![n as u32, op];
        p.extend_from_slice(&extra);
        p.push(s[0].to_bits());
        p.push(s[1].to_bits());
        self.dispatch(
            "elementwise",
            &p,
            &[x, y.unwrap_or(&self.dummy), aux.unwrap_or(&self.dummy)],
            Self::grid(n.div_ceil(256)),
            Self::threads256(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        h: &MBuf,
        a: Option<&MBuf>,
        rows: usize,
        dim: usize,
        mods: &MBuf,
        gate: Option<usize>,
        norm: NormKind<'_, MBuf>,
        eps: f32,
        out: &MBuf,
    ) {
        let (affine, scale, shift, w, b) = match norm {
            NormKind::Affine { w, b } => (1, 0, 0, w, b),
            NormKind::Mod { scale, shift } => {
                (0, scale as u32, shift as u32, &self.dummy, &self.dummy)
            }
        };
        let p = [
            rows as u32,
            dim as u32,
            a.is_some() as u32,
            gate.unwrap_or(0) as u32,
            gate.is_some() as u32,
            affine,
            scale,
            shift,
            eps.to_bits(),
        ];
        self.dispatch(
            "norm",
            &p,
            &[h, a.unwrap_or(&self.dummy), mods, w, b, out],
            Self::grid(rows),
            Self::threads256(),
        );
    }

    /// Flash kernel dispatch: mode 0 dense, mode 1 VSA fine stage.
    /// `kstride` is the K/V row stride, `half` reads K/V as f16 pairs.
    #[allow(clippy::too_many_arguments)]
    fn flash(
        &self,
        mode: u32,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        out: &MBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        scale: f32,
        vsa: Option<(&MVsa, &MBuf)>,
        kstride: usize,
        half: bool,
    ) {
        let (nb, topk) = vsa.map_or((0, 0), |(s, _)| (s.nb, s.topk));
        let p = [
            heads as u32,
            sq as u32,
            sk as u32,
            d as u32,
            (scale * std::f32::consts::LOG2_E).to_bits(),
            mode,
            nb as u32,
            topk as u32,
            kstride as u32,
            half as u32,
            0,
            0,
        ];
        let blocks = if mode == 0 { sq.div_ceil(64) } else { nb };
        let (slot, sel, coarse, gate) = match vsa {
            Some((s, g)) => (&s.slot, &s.sel, &s.coarse, g),
            None => (&self.dummy, &self.dummy, &self.dummy, &self.dummy),
        };
        // K/V are bound twice: as f32 (bindings 2/3) and as u32 pairs
        // (bindings 9/10, read only when `half`).
        self.dispatch(
            "flash",
            &p,
            &[q, k, v, out, slot, sel, coarse, gate, k, v],
            metal::MTLSize {
                width: blocks as u64,
                height: heads as u64,
                depth: 1,
            },
            Self::threads256(),
        );
    }

    fn kv_flash_ok(&self, d: usize) -> bool {
        self.flash_ok && d.is_multiple_of(16) && d <= 128
    }
}

impl Backend for Metal {
    type Buf = MBuf;
    type Vsa = MVsa;
    type Weight = MWeight;

    fn name(&self) -> String {
        format!("metal: {}", self.device.name())
    }

    fn alloc(&self, len: usize) -> MBuf {
        self.alloc_buf(len)
    }

    fn upload(&self, data: &[f32]) -> MBuf {
        let padded;
        let bytes: &[u8] = if data.is_empty() {
            padded = [0f32];
            bytemuck::cast_slice(&padded)
        } else {
            bytemuck::cast_slice(data)
        };
        MBuf {
            buf: self.device.new_buffer_with_data(
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len() as u64,
                metal::MTLResourceOptions::StorageModeShared,
            ),
            len: data.len(),
        }
    }

    fn write(&self, buf: &MBuf, data: &[f32]) {
        self.flush();
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.buf.contents() as *mut f32, data.len())
        };
    }

    fn download(&self, buf: &MBuf) -> Vec<f32> {
        self.flush();
        let ptr = buf.buf.contents() as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, buf.len).to_vec() }
    }

    fn download_rgba8(&self, buf: &MBuf) -> Vec<u8> {
        self.download_bytes(buf)
    }

    fn buf_len(&self, buf: &MBuf) -> usize {
        buf.len
    }

    fn copy(&self, src: &MBuf, so: usize, dst: &MBuf, d: usize, len: usize) {
        if len == 0 {
            return;
        }
        if std::ptr::eq(src.buf.contents(), dst.buf.contents()) {
            // Same buffer: a CPU memmove after the GPU has finished (Shared
            // storage is CPU-visible; a blit copy with overlapping ranges
            // is undefined).
            self.flush();
            unsafe {
                let p = dst.buf.contents() as *mut f32;
                std::ptr::copy(p.add(so), p.add(d), len);
            }
            return;
        }
        let mut pend = self.pending.lock().unwrap();
        if let Some(enc) = pend.enc.take() {
            enc.end_encoding();
        }
        let cb = pend
            .cb
            .get_or_insert_with(|| self.queue.new_command_buffer().to_owned());
        let blit = cb.new_blit_command_encoder();
        blit.copy_from_buffer(
            &src.buf,
            (so * 4) as u64,
            &dst.buf,
            (d * 4) as u64,
            (len * 4) as u64,
        );
        blit.end_encoding();
    }

    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> MWeight {
        assert_eq!(data.len(), rows * cols);
        let fits = data.iter().all(|v| v.abs() <= 65000.0);
        if cols.is_multiple_of(2) && fits {
            let packed: Vec<u32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| {
                    let lo = half::f16::from_f32(p[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(p[1]).to_bits() as u32;
                    lo | (hi << 16)
                })
                .collect();
            MWeight {
                buf: self.upload_words(&packed),
                rows,
                cols,
                kind: WKind::F16,
                scales: None,
                group: 0,
            }
        } else {
            MWeight {
                buf: self.upload(data),
                rows,
                cols,
                kind: WKind::F32,
                scales: None,
                group: 0,
            }
        }
    }

    fn weight_q8(&self, q: &fastwan_core::quant::Q8) -> MWeight {
        let packed: Vec<u32> =
            q.q.chunks(4)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u32, |a, (j, &v)| a | ((v as u8 as u32) << (8 * j)))
                })
                .collect();
        MWeight {
            buf: self.upload_words(&packed),
            rows: q.rows,
            cols: q.cols,
            kind: WKind::Q8,
            scales: Some(self.upload(&q.scales)),
            group: q.group,
        }
    }

    fn weight_q4(&self, q: &fastwan_core::quant::Q4) -> MWeight {
        let mut bytes = q.packed();
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sz: Vec<f32> = q
            .scales
            .iter()
            .zip(&q.zeros)
            .flat_map(|(&s, &z)| [s, z])
            .collect();
        MWeight {
            buf: self.upload_words(&words),
            rows: q.rows,
            cols: q.cols,
            kind: WKind::Q4,
            scales: Some(self.upload(&sz)),
            group: q.group,
        }
    }

    fn sync(&self) {
        self.flush();
    }

    fn linear(
        &self,
        x: &MBuf,
        x_row: usize,
        rows: usize,
        w: &MWeight,
        bias: Option<&MBuf>,
        act: Act,
        y: &MBuf,
        y_row: usize,
    ) {
        let key = match w.kind {
            WKind::F32 => "linear_f32",
            WKind::F16 => "linear_f16",
            WKind::Q8 => "linear_q8",
            WKind::Q4 => "linear_q4",
        };
        let p = [
            rows as u32,
            w.rows as u32,
            w.cols as u32,
            x_row as u32,
            y_row as u32,
            bias.is_some() as u32,
            (act == Act::GeluTanh) as u32,
            w.group as u32,
        ];
        let b = bias.unwrap_or(&self.dummy);
        let scales = w.scales.as_ref().unwrap_or(&self.dummy);
        self.dispatch(
            key,
            &p,
            &[x, &w.buf, b, y, scales],
            metal::MTLSize {
                width: w.rows.div_ceil(64) as u64,
                height: rows.div_ceil(64) as u64,
                depth: 1,
            },
            metal::MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        );
    }

    fn layer_norm(
        &self,
        x: &MBuf,
        rows: usize,
        dim: usize,
        norm: NormKind<'_, MBuf>,
        mods: &MBuf,
        eps: f32,
        out: &MBuf,
    ) {
        self.norm(x, None, rows, dim, mods, None, norm, eps, out);
    }

    fn residual_norm(
        &self,
        h: &MBuf,
        a: &MBuf,
        rows: usize,
        dim: usize,
        mods: &MBuf,
        gate: Option<usize>,
        norm: NormKind<'_, MBuf>,
        eps: f32,
        normed: &MBuf,
    ) {
        self.norm(h, Some(a), rows, dim, mods, gate, norm, eps, normed);
    }

    fn gate_residual(&self, h: &MBuf, a: &MBuf, rows: usize, dim: usize, mods: &MBuf, gate: usize) {
        self.elementwise(
            0,
            h,
            Some(a),
            Some(mods),
            rows * dim,
            [dim as u32, gate as u32, 0, 0, 0, 0, 0, 0],
            [0.0; 2],
        );
    }

    fn head_split(
        &self,
        src: &MBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        rms_w: Option<&MBuf>,
        rope: Option<(&MBuf, &MBuf)>,
        eps: f32,
        out: &MBuf,
    ) {
        let p = [
            rows as u32,
            stride as u32,
            col_off as u32,
            heads as u32,
            hd as u32,
            rms_w.is_some() as u32,
            rope.is_some() as u32,
            0,
            eps.to_bits(),
        ];
        let (c, s) = rope.unwrap_or((&self.dummy, &self.dummy));
        self.dispatch(
            "head_split",
            &p,
            &[src, rms_w.unwrap_or(&self.dummy), c, s, out],
            Self::grid(rows),
            Self::threads256(),
        );
    }

    fn kv_caps(&self, d: usize) -> (bool, bool) {
        let ok = self.kv_flash_ok(d);
        (ok, ok)
    }

    fn alloc_kv(&self, n: usize, half: bool) -> MBuf {
        if half {
            assert!(n.is_multiple_of(2), "a 16-bit K/V cache holds pairs");
            self.alloc(n / 2)
        } else {
            self.alloc(n)
        }
    }

    fn kv_store(
        &self,
        src: &MBuf,
        n: usize,
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &MBuf,
        dst_row: usize,
        stride: usize,
        half: bool,
    ) {
        if len == 0 {
            return;
        }
        assert!(!half || d.is_multiple_of(2), "16-bit K/V rows hold pairs");
        let items = heads * len * if half { d / 2 } else { d };
        self.dispatch(
            "kv_store",
            &[
                n as u32,
                from as u32,
                len as u32,
                heads as u32,
                d as u32,
                dst_row as u32,
                stride as u32,
                half as u32,
            ],
            &[src, dst],
            Self::grid(items.div_ceil(256)),
            Self::threads256(),
        );
    }

    fn attention_kv(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        half: bool,
        out: &MBuf,
    ) {
        if !self.kv_flash_ok(d) {
            assert!(
                stride == sk && !half,
                "attention_kv needs the flash kernel here (kv_caps)"
            );
            return self.attention(q, k, v, heads, sq, sk, d, out);
        }
        let scale = 1.0 / (d as f32).sqrt();
        self.flash(0, q, k, v, out, heads, sq, sk, d, scale, None, stride, half);
    }

    fn attention(
        &self,
        q: &MBuf,
        k: &MBuf,
        v: &MBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        out: &MBuf,
    ) {
        assert!(d <= 128, "attention kernel supports head_dim <= 128");
        if self.flash_ok && d.is_multiple_of(16) {
            return self.flash(
                0,
                q,
                k,
                v,
                out,
                heads,
                sq,
                sk,
                d,
                1.0 / (d as f32).sqrt(),
                None,
                sk,
                false,
            );
        }
        let p = [
            heads as u32,
            sq as u32,
            sk as u32,
            d as u32,
            (1.0 / (d as f32).sqrt()).to_bits(),
            sk as u32,
            0,
            0,
        ];
        assert!((heads as u64) <= MAX_DIM);
        self.dispatch(
            "attention",
            &p,
            &[q, k, v, out, k, v],
            metal::MTLSize {
                width: sq.div_ceil(64) as u64,
                height: heads as u64,
                depth: 1,
            },
            metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
    }

    fn vsa_supported(&self, head_dim: usize) -> bool {
        self.flash_ok && head_dim.is_multiple_of(16) && head_dim <= 128
    }

    fn vsa_prepare(&self, spec: &VsaSpec) -> MVsa {
        let (nb, h, d) = (spec.plan.num_tiles(), spec.heads, spec.head_dim);
        assert!(
            nb <= 2048,
            "VSA coarse stage holds at most 2048 tiles per threadgroup"
        );
        MVsa {
            slot: self.upload_words(&spec.plan.slot_src),
            bsz: self.upload_words(&spec.plan.block_sizes),
            pooled: self.alloc(3 * h * nb * d),
            coarse: self.alloc(h * nb * d),
            sel: self.upload_words(&vec![0u32; h * nb * spec.topk]),
            nb,
            topk: spec.topk,
            heads: h,
            d,
            seq: spec.plan.seq,
            scale: spec.scale,
        }
    }

    fn vsa_attention(&self, q: &MBuf, k: &MBuf, v: &MBuf, gate: &MBuf, s: &MVsa, out: &MBuf) {
        assert!(
            self.flash_ok && s.d.is_multiple_of(16) && s.d <= 128,
            "VSA needs the flash kernel (head_dim multiple of 16, <= 128)"
        );
        self.dispatch(
            "vsa_pool",
            &[s.heads as u32, s.seq as u32, s.d as u32, s.nb as u32],
            &[q, k, v, &s.slot, &s.bsz, &s.pooled],
            metal::MTLSize {
                width: s.nb as u64,
                height: s.heads as u64,
                depth: 1,
            },
            metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        let p = [
            s.heads as u32,
            s.d as u32,
            s.nb as u32,
            s.topk as u32,
            s.scale.to_bits(),
        ];
        self.dispatch(
            "vsa_coarse",
            &p,
            &[&s.pooled, &s.coarse, &s.sel],
            metal::MTLSize {
                width: s.nb as u64,
                height: s.heads as u64,
                depth: 1,
            },
            Self::threads256(),
        );
        self.flash(
            1,
            q,
            k,
            v,
            out,
            s.heads,
            s.seq,
            s.seq,
            s.d,
            s.scale,
            Some((s, gate)),
            s.seq,
            false,
        );
    }

    fn patchify(
        &self,
        latent: &MBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &MBuf,
    ) {
        let n = c * t * h * w;
        self.elementwise(
            3,
            out,
            Some(latent),
            None,
            n,
            [0, 0, 0, c as u32, t as u32, h as u32, w as u32, p as u32],
            [0.0; 2],
        );
    }

    fn unpatchify(&self, x: &MBuf, c: usize, t: usize, h: usize, w: usize, p: usize, out: &MBuf) {
        let n = c * t * h * w;
        self.elementwise(
            4,
            out,
            Some(x),
            None,
            n,
            [0, 0, 0, c as u32, t as u32, h as u32, w as u32, p as u32],
            [0.0; 2],
        );
    }

    fn dmd_step(&self, x: &MBuf, v: &MBuf, noise: Option<&MBuf>, st: f32, sn: f32, n: usize) {
        self.elementwise(
            1,
            x,
            Some(v),
            noise,
            n,
            [0, 0, noise.is_some() as u32, 0, 0, 0, 0, 0],
            [st, sn],
        );
    }

    fn rope_heads(
        &self,
        src: &MBuf,
        src_off: usize,
        src_stride: usize,
        dst: &MBuf,
        dst_off: usize,
        dst_stride: usize,
        heads: usize,
        rows: usize,
        hd: usize,
        rope: (&MBuf, &MBuf),
    ) {
        let p = [
            0,
            heads as u32,
            rows as u32,
            hd as u32,
            src_off as u32,
            src_stride as u32,
            dst_off as u32,
            dst_stride as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let n = heads * rows * hd / 2;
        self.dispatch(
            "memory",
            &p,
            &[src, rope.0, rope.1, dst],
            Self::grid(n.div_ceil(256)),
            Self::threads256(),
        );
    }

    fn kv_ema(
        &self,
        buf: &MBuf,
        heads: usize,
        head_stride: usize,
        hd: usize,
        src_row: usize,
        src_rows: usize,
        dst_row: usize,
        frame_rows: usize,
        alphas: [f32; 2],
    ) {
        assert!(
            src_row + src_rows <= dst_row || dst_row + 2 * frame_rows <= src_row,
            "kv_ema: source and memory rows overlap"
        );
        let p = [
            1,
            heads as u32,
            0,
            hd as u32,
            0,
            0,
            0,
            head_stride as u32,
            src_row as u32,
            src_rows as u32,
            dst_row as u32,
            frame_rows as u32,
            alphas[0].to_bits(),
            alphas[1].to_bits(),
            0,
            0,
        ];
        self.dispatch(
            "memory",
            &p,
            &[&self.dummy, &self.dummy, &self.dummy, buf],
            Self::grid(heads * hd.div_ceil(32)),
            Self::threads256(),
        );
    }

    fn conv2d(
        &self,
        a: &MBuf,
        b: Option<&MBuf>,
        s: &ConvShape,
        w: &MWeight,
        bias: Option<&MBuf>,
        ep: ConvEpilogue<'_, MBuf>,
        out: &MBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv weight shape");
        assert!(
            matches!(w.kind, WKind::F32 | WKind::F16),
            "conv weights are not quantized"
        );
        let key = match w.kind {
            WKind::F32 => "conv_f32",
            WKind::F16 => "conv_f16",
            _ => unreachable!(),
        };
        let (epc, res) = match ep {
            ConvEpilogue::None => (0, &self.dummy),
            ConvEpilogue::Relu => (1, &self.dummy),
            ConvEpilogue::AddRelu(r) => (2, r),
            ConvEpilogue::Prelu(r) => (3, r),
        };
        let p = [
            s.frames as u32,
            s.cin_a as u32,
            s.cin_b as u32,
            s.cout as u32,
            s.h as u32,
            s.w as u32,
            if s.upsample { 2 } else { 1 },
            s.k as u32,
            b.is_some() as u32,
            bias.is_some() as u32,
            epc,
        ];
        let (oh, ow) = s.out_hw();
        let mt = (s.frames * oh * ow).div_ceil(64);
        let (gy, gz) = if mt as u64 <= MAX_DIM {
            (mt as u64, 1)
        } else {
            let z = (mt as u64).div_ceil(MAX_DIM);
            ((mt as u64).div_ceil(z), z)
        };
        self.dispatch(
            key,
            &p,
            &[
                a,
                b.unwrap_or(&self.dummy),
                &w.buf,
                bias.unwrap_or(&self.dummy),
                res,
                out,
            ],
            metal::MTLSize {
                width: s.cout.div_ceil(64) as u64,
                height: gy,
                depth: gz,
            },
            metal::MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        );
    }

    fn pack_rgba8(&self, src: &MBuf, base: Option<&MBuf>, s: &PackShape, out: &MBuf) {
        let n = s.pixels();
        assert!(
            out.len >= n,
            "pack_rgba8: out holds {} words, needs {n}",
            out.len
        );
        let p = [
            n as u32,
            s.skip as u32,
            s.h as u32,
            s.w as u32,
            s.p as u32,
            base.is_some() as u32,
            s.down as u32,
            0,
        ];
        self.dispatch(
            "pack",
            &p,
            &[out, src, base.unwrap_or(&self.dummy)],
            Self::grid(n.div_ceil(256)),
            Self::threads256(),
        );
    }

    fn unpack_rgba8(&self, src: &MBuf, frames: usize, plane: usize, out: &MBuf) {
        let n = frames * 3 * plane;
        assert!(
            src.len >= frames * plane && out.len >= n,
            "unpack_rgba8: sizes"
        );
        self.dispatch(
            "unpack",
            &[n as u32, plane as u32, 0, 0],
            &[out, src],
            Self::grid(n.div_ceil(256)),
            Self::threads256(),
        );
    }

    fn tanh_clamp(&self, x: &MBuf, n: usize, s: f32) {
        self.elementwise(2, x, None, None, n, [0; 8], [s, 0.0]);
    }
}
