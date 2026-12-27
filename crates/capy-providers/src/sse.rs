use capy_core::provider::{ProviderError, StreamProgress};

const DEFAULT_MAX_SSE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    #[allow(dead_code)]
    pub event: Option<String>,
    pub data: String,
}

pub struct SseParser {
    buf: Vec<u8>,
    read_pos: usize,
    event_name: Option<String>,
    event_data: String,
    max_bytes: usize,
}

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseParser {
    pub fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_SSE_BYTES)
    }

    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            read_pos: 0,
            event_name: None,
            event_data: String::new(),
            max_bytes,
        }
    }

    pub fn push_bytes(
        &mut self,
        bytes: &[u8],
        progress: StreamProgress,
    ) -> Result<(), ProviderError> {
        let unread = self.buf.len().saturating_sub(self.read_pos);
        if unread.saturating_add(bytes.len()) > self.max_bytes {
            return Err(ProviderError::StreamApiError {
                provider: "SSE",
                kind: "buffer_limit".into(),
                message: format!("SSE line buffer exceeded limit of {} bytes", self.max_bytes),
                progress,
            });
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn compact(&mut self) {
        if self.read_pos == 0 {
            return;
        }
        if self.read_pos >= self.buf.len() {
            self.buf.clear();
            self.read_pos = 0;
        } else if self.read_pos >= 4096 && self.read_pos * 2 >= self.buf.len() {
            self.buf.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }

    // Buffers raw bytes until `\n` so TCP splits mid-line or mid-UTF-8 char never corrupt decoding.
    pub fn next_event(
        &mut self,
        progress: StreamProgress,
    ) -> Result<Option<SseEvent>, ProviderError> {
        while let Some(rel_nl) = self.buf[self.read_pos..].iter().position(|&b| b == b'\n') {
            let line_start = self.read_pos;
            let mut line_end = line_start + rel_nl;
            self.read_pos = line_end + 1;
            if line_end > line_start && self.buf[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = std::str::from_utf8(&self.buf[line_start..line_end])
                .map_err(|source| ProviderError::InvalidUtf8 { progress, source })?;
            if line.is_empty() {
                if !self.event_data.is_empty() {
                    let ev = SseEvent {
                        event: self.event_name.take(),
                        data: std::mem::take(&mut self.event_data),
                    };
                    self.compact();
                    return Ok(Some(ev));
                }
                self.event_name = None;
            } else if line.starts_with(':') {
                // SSE comment / keep-alive line.
            } else if let Some(rest) = line.strip_prefix("event:") {
                let name = rest.strip_prefix(' ').unwrap_or(rest).trim();
                self.event_name = (!name.is_empty()).then(|| name.to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.strip_prefix(' ').unwrap_or(rest);
                let add = payload.len() + usize::from(!self.event_data.is_empty());
                if self.event_data.len().saturating_add(add) > self.max_bytes {
                    return Err(ProviderError::StreamApiError {
                        provider: "SSE",
                        kind: "buffer_limit".into(),
                        message: format!(
                            "SSE event data exceeded limit of {} bytes",
                            self.max_bytes
                        ),
                        progress,
                    });
                }
                if !self.event_data.is_empty() {
                    self.event_data.push('\n');
                }
                self.event_data.push_str(payload);
            }
        }
        self.compact();
        Ok(None)
    }

    /// Flush a trailing event at EOF even when the server omitted the final blank line
    /// (e.g. Ollama terminating `data: [DONE]` with a single newline or no trailing newline).
    pub fn finish(&mut self, progress: StreamProgress) -> Result<Option<SseEvent>, ProviderError> {
        if self.read_pos < self.buf.len() {
            self.buf.push(b'\n');
            if let Some(ev) = self.next_event(progress)? {
                return Ok(Some(ev));
            }
        }
        if !self.event_data.is_empty() {
            return Ok(Some(SseEvent {
                event: self.event_name.take(),
                data: std::mem::take(&mut self.event_data),
            }));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_progress() -> StreamProgress {
        StreamProgress {
            text_bytes: 0,
            reasoning_bytes: 0,
            tool_calls: 0,
        }
    }

    #[test]
    fn parses_named_events_multiline_data_comments_and_crlf() {
        let mut p = SseParser::new();
        p.push_bytes(
            b": keepalive\r\nevent: content_block_delta\r\ndata: line1\r\ndata: line2\r\n\r\n",
            zero_progress(),
        )
        .unwrap();

        let ev = p.next_event(zero_progress()).unwrap().unwrap();
        assert_eq!(ev.event.as_deref(), Some("content_block_delta"));
        assert_eq!(ev.data, "line1\nline2");
        assert_eq!(p.next_event(zero_progress()).unwrap(), None);
    }

    #[test]
    fn handles_multibyte_utf8_split_across_chunks() {
        let raw = "event: msg\ndata: hi 🎉 café\n\n".as_bytes();
        let mut p = SseParser::new();
        let mut events = Vec::new();
        for chunk in raw.chunks(2) {
            p.push_bytes(chunk, zero_progress()).unwrap();
            while let Some(ev) = p.next_event(zero_progress()).unwrap() {
                events.push(ev);
            }
        }
        assert_eq!(
            events,
            vec![SseEvent {
                event: Some("msg".into()),
                data: "hi 🎉 café".into(),
            }]
        );
    }

    #[test]
    fn finish_flushes_trailing_event_without_blank_line() {
        let mut p = SseParser::new();
        p.push_bytes(b"data: [DONE]", zero_progress()).unwrap();
        assert_eq!(p.next_event(zero_progress()).unwrap(), None);
        let ev = p.finish(zero_progress()).unwrap().unwrap();
        assert_eq!(ev.data, "[DONE]");
    }

    #[test]
    fn rejects_invalid_utf8_mid_stream_and_at_eof() {
        let mut p = SseParser::new();
        p.push_bytes(b"data: \xff\xfe\n\n", zero_progress())
            .unwrap();
        assert!(matches!(
            p.next_event(zero_progress()),
            Err(ProviderError::InvalidUtf8 { .. })
        ));

        let mut p2 = SseParser::new();
        p2.push_bytes(b"data: \xf0\x9f", zero_progress()).unwrap();
        assert!(matches!(
            p2.finish(zero_progress()),
            Err(ProviderError::InvalidUtf8 { .. })
        ));
    }

    #[test]
    fn enforces_max_buffer_and_event_data_limits() {
        let mut p = SseParser::with_max_bytes(32);
        assert!(matches!(
            p.push_bytes(&[b'a'; 33], zero_progress()),
            Err(ProviderError::StreamApiError { .. })
        ));

        let mut p2 = SseParser::with_max_bytes(32);
        p2.push_bytes(b"data: 12345678901234567890\n", zero_progress())
            .unwrap();
        assert_eq!(p2.next_event(zero_progress()).unwrap(), None);
        p2.push_bytes(b"data: 12345678901234567890\n", zero_progress())
            .unwrap();
        assert!(matches!(
            p2.next_event(zero_progress()),
            Err(ProviderError::StreamApiError { .. })
        ));
    }
}
