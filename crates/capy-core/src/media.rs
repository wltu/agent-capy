use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Maximum raw image file size accepted by `read_file` (5 MiB).
pub const MAX_IMAGE_BYTES: u64 = 5 * 1024 * 1024;

const IMAGE_ENVELOPE_PREFIX: &str = "\u{001e}CAPY_IMAGE_V1\n";
const MIN_IMAGE_TOKENS: u32 = 256;
const MAX_IMAGE_TOKENS: u32 = 2048;
const DEFAULT_IMAGE_TOKENS: u32 = 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ImageEnvelopeMeta {
    summary: String,
    mime_type: String,
    byte_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    height: Option<u32>,
}

/// Decoded multimodal image payload produced by `read_file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageToolResult<'a> {
    pub summary: String,
    pub mime_type: String,
    pub byte_len: usize,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub base64: &'a str,
}

impl ImageToolResult<'_> {
    /// Returns a `data:<mime>;base64,<data>` URI suitable for OpenAI-compatible `image_url`.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.base64)
    }

    /// Approximate vision-encoder token footprint (used for context budgeting and compaction
    /// anchor updates, rather than counting base64 characters as text tokens).
    pub fn estimated_tokens(&self) -> u32 {
        match (self.width, self.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => {
                // Most vision encoders patch images at ~28x28 px per token (with a modest floor/cap).
                let patches = (u64::from(w).saturating_mul(u64::from(h))).div_ceil(28 * 28);
                patches.clamp(u64::from(MIN_IMAGE_TOKENS), u64::from(MAX_IMAGE_TOKENS)) as u32
            }
            _ => DEFAULT_IMAGE_TOKENS,
        }
    }

    /// Compact metadata string for elision stubs (e.g. `"image/png, 1024x768, 42318 bytes"`).
    pub fn compact_label(&self) -> String {
        match (self.width, self.height) {
            (Some(w), Some(h)) => {
                format!("{}, {}x{}, {} bytes", self.mime_type, w, h, self.byte_len)
            }
            _ => format!("{}, {} bytes", self.mime_type, self.byte_len),
        }
    }
}

/// Detects a supported raster image format from file magic bytes.
pub fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some("image/jpeg");
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

/// Best-effort pixel dimension extraction for PNG, GIF, JPEG, and WebP headers.
pub fn image_dimensions(mime_type: &str, bytes: &[u8]) -> Option<(u32, u32)> {
    match mime_type {
        "image/png" => parse_png_dimensions(bytes),
        "image/gif" => parse_gif_dimensions(bytes),
        "image/jpeg" => parse_jpeg_dimensions(bytes),
        "image/webp" => parse_webp_dimensions(bytes),
        _ => None,
    }
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // 8-byte signature + 4-byte length + 4-byte "IHDR" + 4-byte width + 4-byte height
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

fn parse_gif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 10 {
        return None;
    }
    let w = u32::from(u16::from_le_bytes(bytes[6..8].try_into().ok()?));
    let h = u32::from(u16::from_le_bytes(bytes[8..10].try_into().ok()?));
    (w > 0 && h > 0).then_some((w, h))
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        while i < bytes.len() && bytes[i] != 0xFF {
            i += 1;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) || marker == 0x01 || marker == 0x00 {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes(bytes[i..i + 2].try_into().ok()?));
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof && seg_len >= 7 {
            let h = u32::from(u16::from_be_bytes(bytes[i + 3..i + 5].try_into().ok()?));
            let w = u32::from(u16::from_be_bytes(bytes[i + 5..i + 7].try_into().ok()?));
            return (w > 0 && h > 0).then_some((w, h));
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 25 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" if bytes.len() >= 30 => {
            let w = 1
                + (u32::from(bytes[24])
                    | (u32::from(bytes[25]) << 8)
                    | (u32::from(bytes[26]) << 16));
            let h = 1
                + (u32::from(bytes[27])
                    | (u32::from(bytes[28]) << 8)
                    | (u32::from(bytes[29]) << 16));
            Some((w, h))
        }
        b"VP8 " if bytes.len() >= 30 => {
            if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A {
                let w = u32::from(u16::from_le_bytes(bytes[26..28].try_into().ok()?) & 0x3FFF);
                let h = u32::from(u16::from_le_bytes(bytes[28..30].try_into().ok()?) & 0x3FFF);
                (w > 0 && h > 0).then_some((w, h))
            } else {
                None
            }
        }
        b"VP8L" => {
            if bytes[20] == 0x2F {
                let b0 = u32::from(bytes[21]);
                let b1 = u32::from(bytes[22]);
                let b2 = u32::from(bytes[23]);
                let b3 = u32::from(bytes[24]);
                let bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                let w = 1 + (bits & 0x3FFF);
                let h = 1 + ((bits >> 14) & 0x3FFF);
                Some((w, h))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Standard RFC 4648 base64 encoder (no line wraps).
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Encodes a raster image read by `read_file` into the structured multimodal tool-result envelope.
pub fn encode_image_tool_result(path: &str, mime_type: &str, bytes: &[u8]) -> String {
    let dims = image_dimensions(mime_type, bytes);
    let summary = match dims {
        Some((w, h)) => format!(
            "Image read successfully: {path} ({mime_type}, {w}x{h}, {} bytes)",
            bytes.len()
        ),
        None => format!(
            "Image read successfully: {path} ({mime_type}, {} bytes)",
            bytes.len()
        ),
    };
    let meta = ImageEnvelopeMeta {
        summary,
        mime_type: mime_type.to_string(),
        byte_len: bytes.len(),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
    };
    let meta_json = serde_json::to_string(&meta).expect("image metadata serializes");
    let b64 = encode_base64(bytes);
    let mut out =
        String::with_capacity(IMAGE_ENVELOPE_PREFIX.len() + meta_json.len() + 1 + b64.len());
    out.push_str(IMAGE_ENVELOPE_PREFIX);
    out.push_str(&meta_json);
    out.push('\n');
    out.push_str(&b64);
    out
}

/// Maximum encoded base64 length for an image within `MAX_IMAGE_BYTES`.
const MAX_IMAGE_BASE64_BYTES: usize = (MAX_IMAGE_BYTES as usize).div_ceil(3) * 4;

/// Neutralizes the in-band image envelope prefix on outputs from tools other than `read_file`
/// so untrusted repo filenames, shell output, or MCP/WASM tools cannot forge multimodal payloads.
pub fn sanitize_untrusted_tool_output(content: String) -> String {
    if content.starts_with(IMAGE_ENVELOPE_PREFIX) {
        format!(" {content}")
    } else {
        content
    }
}

/// Parses a structured image tool result if `content` carries a valid encoded image envelope.
pub fn parse_image_tool_result(content: &str) -> Option<ImageToolResult<'_>> {
    let rest = content.strip_prefix(IMAGE_ENVELOPE_PREFIX)?;
    let (meta_line, b64) = rest.split_once('\n')?;
    if b64.is_empty()
        || b64.len() > MAX_IMAGE_BASE64_BYTES
        || !b64.len().is_multiple_of(4)
        || !is_valid_base64(b64)
    {
        return None;
    }
    let meta: ImageEnvelopeMeta = serde_json::from_str(meta_line).ok()?;
    if !matches!(
        meta.mime_type.as_str(),
        "image/png" | "image/jpeg" | "image/gif" | "image/webp"
    ) {
        return None;
    }
    Some(ImageToolResult {
        summary: meta.summary,
        mime_type: meta.mime_type,
        byte_len: meta.byte_len,
        width: meta.width,
        height: meta.height,
        base64: b64,
    })
}

fn is_valid_base64(s: &str) -> bool {
    let bytes = s.as_bytes();
    let pad = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if pad > 2 || pad == bytes.len() {
        return false;
    }
    bytes[..bytes.len() - pad]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

/// Returns human-readable text for logs, UI display, and Stage-2 summaries,
/// stripping any embedded base64 image payload.
pub fn display_text(content: &str) -> Cow<'_, str> {
    match parse_image_tool_result(content) {
        Some(img) => Cow::Owned(img.summary),
        None => Cow::Borrowed(content),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        out
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn detects_magic_bytes_and_dimensions() {
        let png = minimal_png(640, 480);
        assert_eq!(detect_image_mime(&png), Some("image/png"));
        assert_eq!(image_dimensions("image/png", &png), Some((640, 480)));

        let gif = b"GIF89a\x20\x00\x10\x00";
        assert_eq!(detect_image_mime(gif), Some("image/gif"));
        assert_eq!(image_dimensions("image/gif", gif), Some((32, 16)));

        assert_eq!(detect_image_mime(b"plain utf8 text"), None);
    }

    #[test]
    fn image_envelope_round_trips_and_strips_for_display() {
        let png = minimal_png(800, 600);
        let encoded = encode_image_tool_result("figs/chart.png", "image/png", &png);
        let parsed = parse_image_tool_result(&encoded).expect("should parse envelope");
        assert_eq!(parsed.mime_type, "image/png");
        assert_eq!(parsed.width, Some(800));
        assert_eq!(parsed.height, Some(600));
        assert_eq!(parsed.byte_len, png.len());
        assert!(parsed.summary.contains("figs/chart.png"));
        assert!(parsed.summary.contains("800x600"));
        assert_eq!(parsed.base64, encode_base64(&png));
        assert!(parsed.data_url().starts_with("data:image/png;base64,"));
        assert_eq!(display_text(&encoded).as_ref(), parsed.summary);
        assert_eq!(display_text("1\thello\n").as_ref(), "1\thello\n");
    }

    #[test]
    fn parses_jpeg_and_webp_dimensions_and_rejects_invalid_envelopes() {
        // Minimal JPEG with APP0 + SOF0 (width=320, height=200).
        let jpeg: &[u8] = &[
            0xFF, 0xD8, // SOI
            0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 (len 4)
            0xFF, 0xC0, 0x00, 0x0B, 0x08, // SOF0, precision=8
            0x00, 0xC8, // height = 200
            0x01, 0x40, // width = 320
            0x01, 0x01, 0x11, 0x00, // 1 component
            0xFF, 0xD9, // EOI
        ];
        assert_eq!(detect_image_mime(jpeg), Some("image/jpeg"));
        assert_eq!(image_dimensions("image/jpeg", jpeg), Some((320, 200)));

        // Minimal 25-byte lossless WebP (VP8L): width=100, height=50.
        let bits: u32 = (100 - 1) | ((50 - 1) << 14);
        let mut vp8l = Vec::new();
        vp8l.extend_from_slice(b"RIFF");
        vp8l.extend_from_slice(&17u32.to_le_bytes());
        vp8l.extend_from_slice(b"WEBP");
        vp8l.extend_from_slice(b"VP8L");
        vp8l.extend_from_slice(&5u32.to_le_bytes());
        vp8l.push(0x2F);
        vp8l.extend_from_slice(&bits.to_le_bytes());
        assert_eq!(vp8l.len(), 25);
        assert_eq!(detect_image_mime(&vp8l), Some("image/webp"));
        assert_eq!(image_dimensions("image/webp", &vp8l), Some((100, 50)));

        // Extended WebP (VP8X): width=1280, height=720.
        let mut vp8x = vec![0u8; 30];
        vp8x[..4].copy_from_slice(b"RIFF");
        vp8x[8..16].copy_from_slice(b"WEBPVP8X");
        let w_m1 = 1280u32 - 1;
        let h_m1 = 720u32 - 1;
        vp8x[24..27].copy_from_slice(&w_m1.to_le_bytes()[..3]);
        vp8x[27..30].copy_from_slice(&h_m1.to_le_bytes()[..3]);
        assert_eq!(image_dimensions("image/webp", &vp8x), Some((1280, 720)));

        // Reject unsupported MIME type or malformed base64 payloads.
        let bad_mime = format!(
            "{IMAGE_ENVELOPE_PREFIX}{{\"summary\":\"x\",\"mime_type\":\"text/html\",\"byte_len\":3}}\nZm9v"
        );
        assert!(parse_image_tool_result(&bad_mime).is_none());

        let bad_b64 = format!(
            "{IMAGE_ENVELOPE_PREFIX}{{\"summary\":\"x\",\"mime_type\":\"image/png\",\"byte_len\":3}}\nnot valid!"
        );
        assert!(parse_image_tool_result(&bad_b64).is_none());

        // Reject all-padding or mid-string `=` padding and neutralize untrusted tool output.
        for bad in ["====", "Zm=v", "Z==="] {
            let forged = format!(
                "{IMAGE_ENVELOPE_PREFIX}{{\"summary\":\"x\",\"mime_type\":\"image/png\",\"byte_len\":3}}\n{bad}"
            );
            assert!(parse_image_tool_result(&forged).is_none(), "{bad}");
        }
        let real = encode_image_tool_result("a.png", "image/png", &minimal_png(16, 16));
        let neutralized = sanitize_untrusted_tool_output(real);
        assert!(parse_image_tool_result(&neutralized).is_none());
    }
}
