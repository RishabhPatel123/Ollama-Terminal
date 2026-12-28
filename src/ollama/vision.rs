use std::path::Path;

use anyhow::{bail, Context};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GenericImageView, ImageEncoder};
use sha2::{Digest, Sha256};

use crate::config::{VISION_DEFAULT_MAX_DIM, VISION_MAX_BYTES, VISION_MAX_DIM_CAP};
use crate::ollama::types::ShowResponse;

/// Result of client-side image preprocessing for Ollama vision models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedImage {
    /// Raw standard base64 string (NO `data:image/...;base64,` URI prefix).
    pub base64: String,
    /// Lowercase hex SHA-256 of `encoded_bytes`.
    pub sha256: String,
    /// Encoded MIME type (`"image/jpeg"` or `"image/png"`).
    pub mime_type: String,
    /// File extension without leading dot (`"jpg"` or `"png"`).
    pub ext: String,
    /// Final width in pixels.
    pub width: u32,
    /// Final height in pixels.
    pub height: u32,
    /// Final encoded byte length (`<= 1_572_864`).
    pub byte_size: usize,
    /// Encoded image bytes for content-addressed local attachment storage.
    pub encoded_bytes: Vec<u8>,
}

/// Gate vision usage strictly on `/api/show` `"vision"` capability.
pub fn ensure_vision_supported(show: &ShowResponse) -> anyhow::Result<()> {
    if show.supports_vision() {
        Ok(())
    } else {
        bail!("active model lacks 'vision' capability")
    }
}

/// Load an image file from disk and process it via [`process_image_bytes`].
pub fn process_image_file(path: &Path, max_dim: Option<u32>) -> anyhow::Result<ProcessedImage> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read image file '{}'", path.display()))?;
    process_image_bytes(&bytes, max_dim)
}

/// Decode PNG/JPEG/WebP bytes, resize preserving aspect ratio (`<= max_dim`, default 1280, cap 2048),
/// encode as JPEG q85 (or PNG if meaningful alpha transparency), re-encode/downscale until
/// `<= 1.5 MiB` (`1_572_864` bytes), compute SHA-256, and encode raw standard base64 (no `data:` prefix).
pub fn process_image_bytes(
    raw_bytes: &[u8],
    max_dim: Option<u32>,
) -> anyhow::Result<ProcessedImage> {
    if raw_bytes.is_empty() {
        bail!("cannot process empty image bytes");
    }

    let target_max_dim = max_dim
        .unwrap_or(VISION_DEFAULT_MAX_DIM)
        .clamp(1, VISION_MAX_DIM_CAP);

    let mut img = image::load_from_memory(raw_bytes)
        .context("failed to decode image (expected PNG, JPEG, or WebP)")?;

    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("image has zero dimensions ({orig_w}x{orig_h})");
    }

    if orig_w > target_max_dim || orig_h > target_max_dim {
        img = img.resize(target_max_dim, target_max_dim, FilterType::Lanczos3);
    }

    let use_png = has_meaningful_alpha(&img);
    let (encoded_bytes, mime_type, ext) = if use_png {
        encode_png_bounded(&mut img)?
    } else {
        encode_jpeg_bounded(&mut img)?
    };

    let (width, height) = img.dimensions();
    let byte_size = encoded_bytes.len();
    let sha256 = hex::encode(Sha256::digest(&encoded_bytes));
    let base64 = STANDARD.encode(&encoded_bytes);

    Ok(ProcessedImage {
        base64,
        sha256,
        mime_type: mime_type.to_string(),
        ext: ext.to_string(),
        width,
        height,
        byte_size,
        encoded_bytes,
    })
}

fn has_meaningful_alpha(img: &DynamicImage) -> bool {
    if !img.color().has_alpha() {
        return false;
    }
    img.to_rgba8().pixels().any(|px| px.0[3] < 255)
}

fn encode_jpeg(img: &DynamicImage, quality: u8) -> anyhow::Result<Vec<u8>> {
    let rgb = img.to_rgb8();
    let mut buf = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut buf, quality);
    encoder
        .write_image(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            ExtendedColorType::Rgb8,
        )
        .context("failed to encode JPEG image")?;
    Ok(buf)
}

fn encode_png(img: &DynamicImage) -> anyhow::Result<Vec<u8>> {
    let rgba = img.to_rgba8();
    let mut buf = Vec::new();
    let encoder =
        PngEncoder::new_with_quality(&mut buf, CompressionType::Best, PngFilterType::Adaptive);
    encoder
        .write_image(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            ExtendedColorType::Rgba8,
        )
        .context("failed to encode PNG image")?;
    Ok(buf)
}

fn encode_jpeg_bounded(img: &mut DynamicImage) -> anyhow::Result<(Vec<u8>, &'static str, &'static str)> {
    let buf_q85 = encode_jpeg(img, 85)?;
    if buf_q85.len() <= VISION_MAX_BYTES {
        return Ok((buf_q85, "image/jpeg", "jpg"));
    }

    let mut buf = encode_jpeg(img, 70)?;
    for _ in 0..8 {
        if buf.len() <= VISION_MAX_BYTES {
            return Ok((buf, "image/jpeg", "jpg"));
        }
        let (w, h) = img.dimensions();
        if w <= 64 && h <= 64 {
            break;
        }
        let next_w = ((w as u64 * 3) / 4).max(1) as u32;
        let next_h = ((h as u64 * 3) / 4).max(1) as u32;
        *img = img.resize(next_w, next_h, FilterType::Lanczos3);
        buf = encode_jpeg(img, 70)?;
    }

    if buf.len() <= VISION_MAX_BYTES {
        Ok((buf, "image/jpeg", "jpg"))
    } else {
        bail!(
            "encoded JPEG image ({} bytes) exceeds 1.5 MiB limit after downscaling",
            buf.len()
        )
    }
}

fn encode_png_bounded(img: &mut DynamicImage) -> anyhow::Result<(Vec<u8>, &'static str, &'static str)> {
    let mut buf = encode_png(img)?;
    for _ in 0..8 {
        if buf.len() <= VISION_MAX_BYTES {
            return Ok((buf, "image/png", "png"));
        }
        let (w, h) = img.dimensions();
        if w <= 64 && h <= 64 {
            break;
        }
        let next_w = ((w as u64 * 3) / 4).max(1) as u32;
        let next_h = ((h as u64 * 3) / 4).max(1) as u32;
        *img = img.resize(next_w, next_h, FilterType::Lanczos3);
        buf = encode_png(img)?;
    }

    if buf.len() <= VISION_MAX_BYTES {
        Ok((buf, "image/png", "png"))
    } else {
        bail!(
            "encoded PNG image ({} bytes) exceeds 1.5 MiB limit after downscaling",
            buf.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn preserves_alpha_as_png_and_opaque_as_jpeg() {
        let mut transparent = RgbaImage::new(64, 64);
        for px in transparent.pixels_mut() {
            *px = Rgba([20, 120, 220, 128]);
        }
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgba8(transparent)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode test png");

        let processed_alpha = process_image_bytes(&png_bytes, None).expect("process alpha png");
        assert_eq!(processed_alpha.mime_type, "image/png");
        assert_eq!(processed_alpha.ext, "png");
        assert!(!processed_alpha.base64.starts_with("data:"));

        let mut opaque = RgbaImage::new(64, 64);
        for px in opaque.pixels_mut() {
            *px = Rgba([20, 120, 220, 255]);
        }
        let mut opaque_bytes = Vec::new();
        DynamicImage::ImageRgba8(opaque)
            .write_to(
                &mut std::io::Cursor::new(&mut opaque_bytes),
                image::ImageFormat::Png,
            )
            .expect("encode opaque png");

        let processed_opaque =
            process_image_bytes(&opaque_bytes, None).expect("process opaque png");
        assert_eq!(processed_opaque.mime_type, "image/jpeg");
        assert_eq!(processed_opaque.ext, "jpg");
        assert!(!processed_opaque.base64.starts_with("data:"));
    }
}
