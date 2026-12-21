use capy_core::provider::{ProviderError, StreamProgress};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    #[allow(dead_code)]
    pub event: Option<String>,
    pub data: String,
}

#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event_name: Option<String>,
    event_data: String,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    // Buffers raw bytes until `\n` so TCP splits mid-line or mid-UTF-8 char never corrupt decoding.
    pub fn next_event(
        &mut self,
        progress: StreamProgress,
    ) -> Result<Option<SseEvent>, ProviderError> {
        while let Some(nl) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw: Vec<u8> = self.buf.drain(..=nl).collect();
            while raw.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
                raw.pop();
            }
            let line = std::str::from_utf8(&raw)
                .map_err(|source| ProviderError::InvalidUtf8 { progress, source })?;
            if line.is_empty() {
                if !self.event_data.is_empty() {
                    return Ok(Some(SseEvent {
                        event: self.event_name.take(),
                        data: std::mem::take(&mut self.event_data),
                    }));
                }
                self.event_name = None;
            } else if line.starts_with(':') {
                // SSE comment / keep-alive line.
            } else if let Some(rest) = line.strip_prefix("event:") {
                let name = rest.strip_prefix(' ').unwrap_or(rest).trim();
                self.event_name = (!name.is_empty()).then(|| name.to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.strip_prefix(' ').unwrap_or(rest);
                if !self.event_data.is_empty() {
                    self.event_data.push('\n');
                }
                self.event_data.push_str(payload);
            }
        }
        Ok(None)
    }

    /// Flush a trailing event at EOF even when the server omitted the final blank line
    /// (e.g. Ollama terminating `data: [DONE]` with a single newline or no trailing newline).
    pub fn finish(&mut self, progress: StreamProgress) -> Result<Option<SseEvent>, ProviderError> {
        if !self.buf.is_empty() {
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
        );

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
            p.push_bytes(chunk);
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
        p.push_bytes(b"data: [DONE]");
        assert_eq!(p.next_event(zero_progress()).unwrap(), None);
        let ev = p.finish(zero_progress()).unwrap().unwrap();
        assert_eq!(ev.data, "[DONE]");
    }
}
