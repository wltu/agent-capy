use capy_core::provider::{ProviderError, StreamProgress};
pub use capy_core::sse::SseEvent;
use capy_core::sse::{SseError, SseParser as CoreSseParser};

pub struct SseParser(CoreSseParser);

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

fn map_sse_err(err: SseError, progress: StreamProgress) -> ProviderError {
    match err {
        SseError::BufferLimit { .. } => ProviderError::StreamApiError {
            provider: "SSE",
            kind: "buffer_limit".into(),
            message: err.to_string(),
            progress,
        },
        SseError::InvalidUtf8(source) => ProviderError::InvalidUtf8 { progress, source },
    }
}

impl SseParser {
    pub fn new() -> Self {
        Self(CoreSseParser::new())
    }

    #[cfg(test)]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self(CoreSseParser::with_max_bytes(max_bytes))
    }

    pub fn push_bytes(
        &mut self,
        bytes: &[u8],
        progress: StreamProgress,
    ) -> Result<(), ProviderError> {
        self.0
            .push_bytes(bytes)
            .map_err(|e| map_sse_err(e, progress))
    }

    pub fn next_event(
        &mut self,
        progress: StreamProgress,
    ) -> Result<Option<SseEvent>, ProviderError> {
        self.0.next_event().map_err(|e| map_sse_err(e, progress))
    }

    pub fn finish(&mut self, progress: StreamProgress) -> Result<Option<SseEvent>, ProviderError> {
        self.0.finish().map_err(|e| map_sse_err(e, progress))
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
