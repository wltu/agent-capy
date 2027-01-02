use std::fmt;

const DEFAULT_MAX_SSE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Debug)]
pub enum SseError {
    BufferLimit { limit: usize, kind: &'static str },
    InvalidUtf8(std::str::Utf8Error),
}

impl fmt::Display for SseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferLimit { limit, kind } => {
                write!(f, "SSE {kind} exceeded limit of {limit} bytes")
            }
            Self::InvalidUtf8(err) => write!(f, "SSE stream contained invalid UTF-8: {err}"),
        }
    }
}

impl std::error::Error for SseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidUtf8(err) => Some(err),
            Self::BufferLimit { .. } => None,
        }
    }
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

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), SseError> {
        let unread = self.buf.len().saturating_sub(self.read_pos);
        if unread.saturating_add(bytes.len()) > self.max_bytes {
            return Err(SseError::BufferLimit {
                limit: self.max_bytes,
                kind: "line buffer",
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
    pub fn next_event(&mut self) -> Result<Option<SseEvent>, SseError> {
        while let Some(rel_nl) = self.buf[self.read_pos..].iter().position(|&b| b == b'\n') {
            let line_start = self.read_pos;
            let mut line_end = line_start + rel_nl;
            self.read_pos = line_end + 1;
            if line_end > line_start && self.buf[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = std::str::from_utf8(&self.buf[line_start..line_end])
                .map_err(SseError::InvalidUtf8)?;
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
                    return Err(SseError::BufferLimit {
                        limit: self.max_bytes,
                        kind: "event data",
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
    pub fn finish(&mut self) -> Result<Option<SseEvent>, SseError> {
        if self.read_pos < self.buf.len() {
            self.buf.push(b'\n');
            if let Some(ev) = self.next_event()? {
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
