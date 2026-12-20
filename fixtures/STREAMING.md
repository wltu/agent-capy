Captured Nov 11, 2026 from `qwen3.8-27b` on Ollama 0.40.13 (`ollama version is 0.40.13`).

- What does one SSE event look like on the wire? What starts a line, what separates events?

Each event is one line starting with `data: `, followed by a JSON chunk (`"object":"chat.completion.chunk"`). A blank line separates events, so the bytes are `data: {...}\n\n`. The last event is `data: [DONE]`, which is not JSON. Ollama ends the file with a single `\n` after it, with no blank line.

- Where does the text arrive? Which field of which object, and is it present in every chunk?

`choices[0].delta.content`. During reasoning it's present but empty (`"content":""`). It's missing in the final `finish_reason` chunk (`delta` is `{}`) and in the usage chunk (`choices` is `[]`).

- Where does the reasoning arrive, and what is content while reasoning is streaming?

`choices[0].delta.reasoning`, a few characters to a word per chunk, next to `content`. While reasoning streams, `content` is `""`. In the plain capture, 163 of the 169 events are reasoning.

- Which chunk carries role? All of them, or one?

Only the first chunk: `delta.role: "assistant"`, sent with the first reasoning piece. No other chunk has it.

- How does a tool call arrive in capture 2: whole in one chunk, or in pieces? Which fields are in the chunk (id, index, type, name, arguments)? Is arguments a string or an object?

Whole, in one chunk: `index: 0`, `id`, `type: "function"`, `function.name: "read_file"` and `function.arguments`. `arguments` is a JSON string (`"{\"path\":\"Cargo.toml\"}"`), not an object. `content` is `""` in that chunk. In capture 3, both calls arrived in the same chunk, as one `tool_calls` array with `index: 0` and `index: 1`.

- How does the stream end? What are the last three events, and what does each hold (finish_reason, usage, [DONE])?

1. A chunk with an empty `delta: {}` and `finish_reason` set: `"stop"` for text, `"tool_calls"` for a call.
2. A chunk with `"choices": []`, plus `usage` and a non-standard `timings` object.
3. `data: [DONE]`.

- What does usage look like, and what is special about the chunk that carries it? Then re-run capture 1 without stream_options and see whether usage appears at all.

`{"prompt_tokens":336,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens":44,"total_tokens":380}`. It comes in its own chunk, where `choices` is an empty array, so `choices[0]` doesn't exist there. Without `stream_options.include_usage` that chunk isn't sent at all: the stream goes straight from the `finish_reason` chunk to `[DONE]`.
