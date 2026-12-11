//! The non-macOS stub: the crate compiles everywhere, but `Metal::new()`
//! always fails — there is no Metal device off macOS. The `Backend`
//! methods are unreachable (no `Metal` can exist), so they panic rather
//! than silently doing nothing.

use crate::InitError;
use fastwan_core::backend::{Act, Backend, ConvEpilogue, ConvShape, NormKind, PackShape};
use fastwan_core::vsa::VsaSpec;

/// A device buffer: the length in f32 words (u32 words for word buffers).
pub struct MBuf {
    len: usize,
}

/// A `[rows, cols]` matrix in the backend's storage precision.
#[allow(dead_code)]
pub struct MWeight {
    rows: usize,
    cols: usize,
}

/// VSA state for one token grid.
#[allow(dead_code)]
pub struct MVsa {
    spec: VsaSpec,
}

pub struct Metal;

impl Metal {
    pub fn new() -> Result<Self, InitError> {
        Err(InitError(
            "Metal requires macOS (Apple Silicon): this build has no Metal device".to_string(),
        ))
    }

    /// Whether a Metal device exists on this machine: never, off macOS.
    pub fn available() -> bool {
        false
    }
}

impl Backend for Metal {
    type Buf = MBuf;
    type Vsa = MVsa;
    type Weight = MWeight;

    fn name(&self) -> String {
        unreachable!("Metal requires macOS")
    }
    fn alloc(&self, len: usize) -> MBuf {
        MBuf { len }
    }
    fn upload(&self, data: &[f32]) -> MBuf {
        MBuf { len: data.len() }
    }
    fn write(&self, _buf: &MBuf, _data: &[f32]) {
        unreachable!("Metal requires macOS")
    }
    fn download(&self, _buf: &MBuf) -> Vec<f32> {
        unreachable!("Metal requires macOS")
    }
    fn buf_len(&self, buf: &MBuf) -> usize {
        buf.len
    }
    fn copy(&self, _src: &MBuf, _so: usize, _dst: &MBuf, _d: usize, _len: usize) {
        unreachable!("Metal requires macOS")
    }
    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> MWeight {
        let _ = data;
        MWeight { rows, cols }
    }
    fn weight_q8(&self, q: &fastwan_core::quant::Q8) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn weight_q4(&self, q: &fastwan_core::quant::Q4) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn sync(&self) {}
    fn linear(
        &self,
        _: &MBuf,
        _: usize,
        _: usize,
        _: &MWeight,
        _: Option<&MBuf>,
        _: Act,
        _: &MBuf,
        _: usize,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn layer_norm(
        &self,
        _: &MBuf,
        _: usize,
        _: usize,
        _: NormKind<'_, MBuf>,
        _: &MBuf,
        _: f32,
        _: &MBuf,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn residual_norm(
        &self,
        _: &MBuf,
        _: &MBuf,
        _: usize,
        _: usize,
        _: &MBuf,
        _: Option<usize>,
        _: NormKind<'_, MBuf>,
        _: f32,
        _: &MBuf,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn weight_fp8(&self, q: &fastwan_core::quant::F8) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn add_act(&self, _: &MBuf, _: usize, _: &MBuf, _: usize, _: usize, _: Act) {
        unreachable!("Metal requires macOS")
    }
    fn gate_residual(&self, _: &MBuf, _: &MBuf, _: usize, _: usize, _: &MBuf, _: usize) {
        unreachable!("Metal requires macOS")
    }
    fn head_split(
        &self,
        _: &MBuf,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: Option<&MBuf>,
        _: Option<(&MBuf, &MBuf)>,
        _: f32,
        _: &MBuf,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn attention(
        &self,
        _: &MBuf,
        _: &MBuf,
        _: &MBuf,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: &MBuf,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn vsa_prepare(&self, spec: &VsaSpec) -> MVsa {
        MVsa { spec: spec.clone() }
    }
    fn vsa_attention(&self, _: &MBuf, _: &MBuf, _: &MBuf, _: &MBuf, _: &MVsa, _: &MBuf) {
        unreachable!("Metal requires macOS")
    }
    fn patchify(&self, _: &MBuf, _: usize, _: usize, _: usize, _: usize, _: usize, _: &MBuf) {
        unreachable!("Metal requires macOS")
    }
    fn unpatchify(&self, _: &MBuf, _: usize, _: usize, _: usize, _: usize, _: usize, _: &MBuf) {
        unreachable!("Metal requires macOS")
    }
    fn dmd_step(&self, _: &MBuf, _: &MBuf, _: Option<&MBuf>, _: f32, _: f32, _: usize) {
        unreachable!("Metal requires macOS")
    }
    fn rope_heads(
        &self,
        _: &MBuf,
        _: usize,
        _: usize,
        _: &MBuf,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: (&MBuf, &MBuf),
    ) {
        unreachable!("Metal requires macOS")
    }
    fn kv_ema(
        &self,
        _: &MBuf,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: [f32; 2],
    ) {
        unreachable!("Metal requires macOS")
    }
    fn conv2d(
        &self,
        _: &MBuf,
        _: Option<&MBuf>,
        _: &ConvShape,
        _: &MWeight,
        _: Option<&MBuf>,
        _: ConvEpilogue<'_, MBuf>,
        _: &MBuf,
    ) {
        unreachable!("Metal requires macOS")
    }
    fn tanh_clamp(&self, _: &MBuf, _: usize, _: f32) {
        unreachable!("Metal requires macOS")
    }
    fn pack_rgba8(&self, _: &MBuf, _: Option<&MBuf>, _: &PackShape, _: &MBuf) {
        unreachable!("Metal requires macOS")
    }
    fn unpack_rgba8(&self, _: &MBuf, _: usize, _: usize, _: &MBuf) {
        unreachable!("Metal requires macOS")
    }
}
