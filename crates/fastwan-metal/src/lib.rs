//! Native Metal backend (Apple Silicon): one MSL kernel per [`Backend`] op.
//!
//! Activations are f32; weights are f16 pairs packed in `u32` and unpacked
//! in the kernel (`as_type<half2>`), which halves weight memory and
//! bandwidth without depending on any shader-half feature. A weight whose
//! values do not fit f16 (or whose row length is odd) stays f32 — never
//! silently clipped. Q8 / Q4 weight-only quantized weights are dequantized
//! in the linear kernel, like the WebGPU backend.
//!
//! Dispatches are recorded into one command buffer and committed in batches;
//! a host write or read flushes first, so queue ordering always matches
//! program order. Buffers are `StorageModeShared` (unified memory), so a
//! download is a CPU copy out of the buffer's contents and a write is a CPU
//! copy in — no staging buffers.
//!
//! Non-macOS targets compile a stub whose `new()` reports that Metal
//! requires macOS, so the workspace still checks everywhere.

#[cfg(any(target_os = "macos", test))]
mod shaders;

#[cfg(target_os = "macos")]
mod imp;
#[cfg(target_os = "macos")]
pub use imp::{MBuf, MVsa, MWeight, Metal};

#[cfg(not(target_os = "macos"))]
mod stub;
#[cfg(not(target_os = "macos"))]
pub use stub::{MBuf, MVsa, MWeight, Metal};

/// Construction failure: no Metal device, or the MSL library did not compile.
#[derive(Debug)]
pub struct InitError(pub String);

impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for InitError {}
