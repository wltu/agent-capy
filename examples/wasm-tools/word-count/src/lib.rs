use capy_wasm_sdk::{CapyTool, export_tool, log};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct WordCountInput {
    /// Repo-relative path to a UTF-8 file inside an allowed directory (e.g. "src/lib.rs").
    path: Option<String>,
    /// Inline text to count instead of reading a file.
    text: Option<String>,
}

#[derive(Default)]
struct WordCountTool;

impl CapyTool for WordCountTool {
    type Input = WordCountInput;

    fn name(&self) -> &'static str {
        "word-count"
    }

    fn description(&self) -> &'static str {
        "Count lines, words, and bytes in a file (via path) or inline text."
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn run(&self, input: Self::Input) -> Result<String, String> {
        let content = match (input.path, input.text) {
            (Some(path), None) => {
                log("info", &format!("word-count reading `{path}`"));
                std::fs::read_to_string(&path)
                    .map_err(|err| format!("failed to read `{path}`: {err}"))?
            }
            (None, Some(text)) => {
                log("info", "word-count counting inline text");
                text
            }
            (Some(_), Some(_)) => {
                return Err("provide only one of `path` or `text`, not both".into());
            }
            (None, None) => {
                return Err("provide either `path` or `text`".into());
            }
        };

        let lines = content.lines().count();
        let words = content.split_whitespace().count();
        let bytes = content.len();

        Ok(json!({
            "lines": lines,
            "words": words,
            "bytes": bytes,
        })
        .to_string())
    }
}

export_tool!(WordCountTool);
