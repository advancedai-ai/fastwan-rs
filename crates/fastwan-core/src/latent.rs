//! The latent file format — the one format the split tiny system uses.
//!
//! The server denoises (DiT, Q4, dense, 3 DMD steps) and returns *latents*;
//! the browser decodes them (TAEHV only, WebGPU). Both sides read and write
//! the same file, defined here once:
//!
//! ```text
//! a safetensors file with one tensor:
//!   latents  F32  [16, T, H, W]   (Wan 2.1 latent layout [C, T, H, W])
//! metadata:
//!   fastwan.latent = "1"
//!   fastwan.model  = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"
//!   width, height, frames, seed
//! ```
//!
//! This reuses the safetensors container the repo already uses for weights
//! and for `prompt_embeds` — no new container, no new dtype. A 5 s 480p
//! clip's latents are 21×16×60×104 f32 = 8.4 MB; the tiny defaults
//! (480×272×33) are 9×16×34×60 f32 = 1.2 MB. The shape in metadata must
//! match the tensor shape, so a truncated or mislabelled file fails here
//! instead of decoding garbage.

use crate::{Error, Result, config::WanConfig, export, geometry::Geometry};
use safetensors::Dtype;
use std::collections::HashMap;
use std::path::Path;

pub const LATENT_FORMAT: &str = "1";
pub const LATENT_TENSOR: &str = "latents";
pub const LATENT_MODEL: &str = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers";

/// A decoded latent file: `[C, T, H, W]` f32, `C` = 16 for Wan 2.1.
#[derive(Debug, Clone)]
pub struct LatentFile {
    pub geometry: Geometry,
    pub seed: u64,
    pub latent: Vec<f32>,
}

impl LatentFile {
    /// Latent `(T, H, W)` for this file's geometry.
    pub fn latent_shape(&self) -> (usize, usize, usize) {
        self.geometry.latent()
    }

    pub fn channels(&self) -> usize {
        WanConfig::fastwan_1_3b().in_channels
    }
}

fn metadata(g: &Geometry, seed: u64) -> HashMap<String, String> {
    HashMap::from([
        ("fastwan.latent".to_string(), LATENT_FORMAT.to_string()),
        ("fastwan.model".to_string(), LATENT_MODEL.to_string()),
        ("width".to_string(), g.width.to_string()),
        ("height".to_string(), g.height.to_string()),
        ("frames".to_string(), g.frames.to_string()),
        ("seed".to_string(), seed.to_string()),
    ])
}

/// Serialize a latent (host f32, `[C, T, H, W]`) to latent-file bytes.
pub fn to_bytes(latent: &[f32], g: &Geometry, seed: u64) -> Result<Vec<u8>> {
    let cfg = WanConfig::fastwan_1_3b();
    g.validate(&cfg)?;
    let (t, h, w) = g.latent();
    let want = cfg.in_channels * t * h * w;
    if latent.len() != want {
        return Err(Error::Weights(format!(
            "latent has {} elements, {g:?} needs {want}",
            latent.len()
        )));
    }
    export::to_bytes(
        &[(
            LATENT_TENSOR.to_string(),
            Dtype::F32,
            vec![cfg.in_channels, t, h, w],
            export::f32_bytes(latent),
        )],
        &metadata(g, seed),
    )
}

/// Write a latent file to `path`.
pub fn write_file(path: &Path, latent: &[f32], g: &Geometry, seed: u64) -> Result<()> {
    std::fs::write(path, to_bytes(latent, g, seed)?)?;
    Ok(())
}

fn parse_meta(meta: &HashMap<String, String>, key: &str) -> Result<usize> {
    meta.get(key)
        .ok_or_else(|| Error::Weights(format!("latent file: missing metadata `{key}`")))?
        .parse()
        .map_err(|_| Error::Weights(format!("latent file: bad metadata `{key}`")))
}

/// Parse latent-file bytes, validating metadata against the tensor shape.
pub fn from_bytes(bytes: &[u8]) -> Result<LatentFile> {
    let st = safetensors::SafeTensors::deserialize(bytes)
        .map_err(|e| Error::Weights(format!("latent file: {e}")))?;
    // `SafeTensors` exposes no metadata accessor, but `read_metadata`
    // returns the header's `Metadata`, whose `metadata()` is the
    // `__metadata__` map (`export::to_bytes` writes it).
    let (_, header) = safetensors::SafeTensors::read_metadata(bytes)
        .map_err(|e| Error::Weights(format!("latent file: {e}")))?;
    let meta: HashMap<String, String> = header
        .metadata()
        .as_ref()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    match meta.get("fastwan.latent").map(String::as_str) {
        Some(LATENT_FORMAT) => {}
        Some(other) => {
            return Err(Error::Weights(format!(
                "latent file: fastwan.latent = `{other}`, want `{LATENT_FORMAT}`"
            )));
        }
        None => {
            return Err(Error::Weights(
                "not a fastwan latent file (missing fastwan.latent metadata)".into(),
            ));
        }
    }
    let width = parse_meta(&meta, "width")?;
    let height = parse_meta(&meta, "height")?;
    let frames = parse_meta(&meta, "frames")?;
    let seed = parse_meta(&meta, "seed")? as u64;
    let g = Geometry {
        width,
        height,
        frames,
    };
    let cfg = WanConfig::fastwan_1_3b();
    g.validate(&cfg)?;
    let (t, h, w) = g.latent();
    let tensor = st
        .tensor(LATENT_TENSOR)
        .map_err(|_| Error::Weights(format!("latent file: no `{LATENT_TENSOR}` tensor")))?;
    if tensor.shape() != [cfg.in_channels, t, h, w] {
        return Err(Error::Weights(format!(
            "latent file: `{LATENT_TENSOR}` is {:?}, geometry {g:?} needs [{}, {t}, {h}, {w}]",
            tensor.shape(),
            cfg.in_channels
        )));
    }
    if tensor.dtype() != Dtype::F32 {
        return Err(Error::Weights(format!(
            "latent file: `{LATENT_TENSOR}` is {:?}, want F32",
            tensor.dtype()
        )));
    }
    let data = tensor.data();
    let latent = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(LatentFile {
        geometry: g,
        seed,
        latent,
    })
}

/// Read a latent file from `path`.
pub fn read_file(path: &Path) -> Result<LatentFile> {
    let bytes = std::fs::read(path)?;
    from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> Geometry {
        Geometry {
            width: 32,
            height: 32,
            frames: 5,
        }
    }

    #[test]
    fn round_trip_tiny_latent() {
        let g = geom();
        let latent: Vec<f32> = (0..16 * 2 * 4 * 4)
            .map(|i| i as f32 * 0.001 - 0.5)
            .collect();
        let bytes = to_bytes(&latent, &g, 7).unwrap();
        // 512 f32 = 2 KiB of data: the format is small by construction.
        assert!(bytes.len() < 4096, "{}", bytes.len());
        let back = from_bytes(&bytes).unwrap();
        assert_eq!((back.geometry, back.seed), (g, 7));
        assert_eq!(back.latent, latent);
        assert_eq!(back.latent_shape(), (2, 4, 4));
    }

    #[test]
    fn rejects_a_plain_safetensors_file() {
        let bytes = export::to_bytes(
            &[(
                "latents".to_string(),
                Dtype::F32,
                vec![16, 2, 4, 4],
                export::f32_bytes(&[0.0; 512]),
            )],
            &HashMap::new(),
        )
        .unwrap();
        assert!(
            from_bytes(&bytes)
                .unwrap_err()
                .to_string()
                .contains("fastwan.latent")
        );
    }

    #[test]
    fn rejects_a_shape_metadata_mismatch() {
        let g = geom();
        let latent = vec![0.0f32; 16 * 2 * 4 * 4];
        let mut meta = metadata(&g, 1);
        meta.insert("frames".to_string(), "9".to_string());
        let bytes = export::to_bytes(
            &[(
                LATENT_TENSOR.to_string(),
                Dtype::F32,
                vec![16, 2, 4, 4],
                export::f32_bytes(&latent),
            )],
            &meta,
        )
        .unwrap();
        assert!(from_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_the_wrong_element_count() {
        assert!(to_bytes(&[0.0; 10], &geom(), 0).is_err());
        assert!(to_bytes(&[0.0; 16 * 2 * 4 * 4], &Geometry::FASTWAN_480P, 0).is_err());
    }
}
