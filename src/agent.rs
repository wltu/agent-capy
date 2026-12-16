use crate::message::Message;
use crate::ollama;
use crate::tools;
use anyhow::Context;
use tokio::sync::{mpsc, oneshot};

#[derive(Debug)]
pub enum AgentEvent {
    TextDelta(String),
    ReasoningDelta(String),
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    ToolCallStarted {
        id: String,
        name: String,
        arguments: String,
    },
    ApprovalNeeded {
        #[allow(dead_code)]
        tool: String,
        preview: String,
        respond: oneshot::Sender<bool>,
    },
    ToolResult {
        #[allow(dead_code)]
        id: String,
        #[allow(dead_code)]
        name: String,
        content: String,
        #[allow(dead_code)]
        is_error: bool,
    },
    TurnDone,
}

// Settings for one run, fixed before it starts.
pub struct Config {
    pub url: String, // full chat completions URL
    pub model: String,
    pub max_turns: u32,
}

pub async fn run(
    client: &reqwest::Client,
    config: &Config,
    registry: &tools::Registry,
    mut history: Vec<Message>,
    events: mpsc::Sender<AgentEvent>,
) -> anyhow::Result<()> {
    let Config {
        url,
        model,
        max_turns,
    } = config;
    let specs = registry.specs();
    let mut tools_run = 0;
    for turn in 1..=*max_turns {
        // say what already happened: earlier commands' effects remain
        let reply = ollama::chat(client, url, model, &history, &specs)
            .await
            .with_context(|| match tools_run {
                0 => format!("model call failed on turn {turn}"),
                n => format!(
                    "model call failed on turn {turn}; {n} tool call(s) already ran \
                     and their effects remain"
                ),
            })?;
        if let Some(reasoning) = reply.reasoning {
            let trimmed = reasoning.trim();
            if !trimmed.is_empty()
                && !emit(&events, AgentEvent::ReasoningDelta(trimmed.to_string())).await
            {
                return Ok(());
            }
        }

        if let Some((prompt_tokens, completion_tokens)) = reply.usage
            && !emit(
                &events,
                AgentEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                },
            )
            .await
        {
            return Ok(());
        }

        // Cloned because the loop below still reads `reply`. Pushing after the
        // tool loop would avoid it; one small copy per turn isn't worth the reorder.
        history.push(Message::Assistant {
            text: reply.text.clone(),
            tool_calls: reply.tool_calls.clone(),
        });

        if reply.tool_calls.is_empty() {
            return match reply.text {
                Some(t) if !t.trim().is_empty() => {
                    if emit(&events, AgentEvent::TextDelta(t)).await {
                        let _ = emit(&events, AgentEvent::TurnDone).await;
                    }
                    Ok(())
                }
                _ => anyhow::bail!(
                    "the model ended without an answer (any reasoning it gave is shown above). \
                     Try rephrasing the task, or another --model."
                ),
            };
        }

        if let Some(text) = &reply.text
            && !text.trim().is_empty()
            && !emit(&events, AgentEvent::TextDelta(text.clone())).await
        {
            return Ok(());
        }

        for tool_call in &reply.tool_calls {
            if !emit(
                &events,
                AgentEvent::ToolCallStarted {
                    id: tool_call.id.clone(),
                    name: tool_call.name.clone(),
                    arguments: tool_call.arguments.clone(),
                },
            )
            .await
            {
                return Ok(());
            }
            // Every failure here is a result the model sees, never an end to the run.
            let result = match registry.get(&tool_call.name) {
                None => Err(anyhow::anyhow!(
                    "unknown tool {}: available tools {}",
                    tool_call.name,
                    registry.names().join(", "),
                )),
                Some(tool) => {
                    tools_run += 1;
                    // `?` in here leaves this block, not `run`
                    let outcome: anyhow::Result<Option<String>> = async {
                        let input = tools::parse_input(tool, &tool_call.arguments)?;
                        match tool.preview(&input)? {
                            None => tool.run(input).await.map(Some),
                            Some(text) => match request_approval(&events, tool.name(), &text).await
                            {
                                None => Ok(None),
                                Some(true) => tool.run(input).await.map(Some),
                                Some(false) => Ok(Some(declined(tool.name(), &text))),
                            },
                        }
                    }
                    .await;
                    match outcome {
                        Ok(None) => return Ok(()),
                        Ok(Some(output)) => Ok(output),
                        Err(e) => Err(e),
                    }
                }
            };

            let is_error = result.is_err();
            let content = result.unwrap_or_else(|e| format!("error: {e:#}"));
            if !emit(
                &events,
                AgentEvent::ToolResult {
                    id: tool_call.id.clone(),
                    name: tool_call.name.clone(),
                    content: content.clone(),
                    is_error,
                },
            )
            .await
            {
                return Ok(());
            }
            history.push(Message::ToolResult {
                call_id: tool_call.id.clone(),
                content,
            });
        }
    }
    anyhow::bail!(
        "stopped after {max_turns} turns without a final answer. \
         Rerun with a higher --max-turns, or give capy a smaller task."
    )
}

async fn emit(tx: &mpsc::Sender<AgentEvent>, event: AgentEvent) -> bool {
    tx.send(event).await.is_ok()
}

// Returns None if the event receiver closed before approval could be asked.
// A dropped oneshot responder defaults to deny (false).
async fn request_approval(
    tx: &mpsc::Sender<AgentEvent>,
    tool: &str,
    preview: &str,
) -> Option<bool> {
    let (respond, rx) = oneshot::channel();
    if !emit(
        tx,
        AgentEvent::ApprovalNeeded {
            tool: tool.to_string(),
            preview: preview.to_string(),
            respond,
        },
    )
    .await
    {
        return None;
    }
    Some(rx.await.unwrap_or(false))
}

fn declined(tool: &str, text: &str) -> String {
    format!(
        "The user declined this {tool} call: {text}\n\
         Do not run it again. Continue without it, or ask the user what to do instead."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        testutil::{fake_ollama, text_reply, tool_reply},
        tools::DEFAULT_TIMEOUT,
    };
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::{Value, json};
    use std::time::Duration;

    // A tool agent.rs has never seen, for the extensibility test.
    struct EchoTool;

    #[derive(Deserialize, JsonSchema)]
    struct EchoArgs {
        input: String,
    }

    impl tools::TypedTool for EchoTool {
        type Input = EchoArgs;

        fn run<'a>(&'a self, input: Self::Input) -> tools::ToolFuture<'a> {
            Box::pin(async move { Ok(input.input) })
        }

        fn preview(&self, _: &Self::Input) -> anyhow::Result<Option<String>> {
            Ok(None)
        }
    }

    impl EchoTool {
        pub fn boxed() -> Box<dyn tools::Tool> {
            Box::new(tools::Typed::new("echo", "Echo any string.", EchoTool))
        }
    }

    async fn run_with(
        replies: Vec<Value>,
        approve: impl Fn(&str) -> bool,
    ) -> (anyhow::Result<String>, Vec<Value>) {
        run_with_turns(replies, &default_registry(DEFAULT_TIMEOUT), approve, 10).await
    }

    async fn run_with_turns(
        replies: Vec<Value>,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> (anyhow::Result<String>, Vec<Value>) {
        let replies = replies.iter().map(|v| (200, v.to_string())).collect();
        run_raw(replies, registry, approve, max_turns).await
    }

    // Like run_with, but each reply is a raw (status, body), for failure cases.
    async fn run_raw(
        replies: Vec<(u16, String)>,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> (anyhow::Result<String>, Vec<Value>) {
        let (url, seen) = fake_ollama(replies).await;
        let out = run_at(&url, registry, approve, max_turns).await;
        let requests = seen.lock().unwrap().clone();
        (out, requests)
    }

    fn default_registry(timeout: Duration) -> tools::Registry {
        let mut registry = tools::Registry::new();
        registry.register(tools::ReadFileTool::boxed());
        registry.register(tools::BashTool::boxed(timeout));
        registry
    }

    async fn run_at(
        url: &str,
        registry: &tools::Registry,
        approve: impl Fn(&str) -> bool,
        max_turns: u32,
    ) -> anyhow::Result<String> {
        let config = Config {
            url: url.into(),
            model: "fake".into(),
            max_turns,
        };
        let history = vec![Message::User("task".into())];
        let client = reqwest::Client::new();
        let (tx, mut rx) = mpsc::channel(64);
        let (res, answer) =
            tokio::join!(run(&client, &config, registry, history, tx), async move {
                let mut text = String::new();
                while let Some(event) = rx.recv().await {
                    match event {
                        AgentEvent::TextDelta(chunk) => text.push_str(&chunk),
                        AgentEvent::ApprovalNeeded {
                            preview, respond, ..
                        } => {
                            let _ = respond.send(approve(&preview));
                        }
                        _ => {}
                    }
                }
                text
            });
        res.map(|()| answer)
    }

    // The full error chain, as main would print it.
    fn err_text(out: anyhow::Result<String>) -> String {
        format!("{:#}", out.expect_err("expected the run to fail"))
    }

    // The `messages` array of request `i`.
    fn messages(requests: &[Value], i: usize) -> &Vec<Value> {
        requests[i]["messages"].as_array().unwrap()
    }

    #[tokio::test]
    async fn plain_answer_takes_one_turn() {
        let (out, requests) = run_with(vec![text_reply("hi")], |_| true).await;
        assert_eq!(out.unwrap(), "hi");
        assert_eq!(requests.len(), 1);
    }

    #[tokio::test]
    async fn empty_reply_is_an_error_without_looping() {
        let (out, requests) = run_with(vec![text_reply("  ")], |_| true).await;
        let msg = err_text(out);
        assert!(msg.contains("without an answer"), "{msg}");
        assert_eq!(
            requests.len(),
            1,
            "called the model again after an empty answer"
        );
    }

    #[tokio::test]
    async fn http_errors_show_status_body_and_hint() {
        for (status, body, hint) in [
            (
                404,
                r#"{"error":"model \"fake\" not found"}"#,
                "ollama list",
            ),
            (
                400,
                r#"{"error":"fake does not support tools"}"#,
                "--dry-run",
            ),
            (500, r#"{"error":"out of memory"}"#, "server log"),
        ] {
            let (out, requests) = run_raw(
                vec![(status, body.into())],
                &default_registry(DEFAULT_TIMEOUT),
                |_| true,
                10,
            )
            .await;
            let msg = err_text(out);
            assert!(msg.contains(&status.to_string()), "{status}: {msg}");
            assert!(msg.contains("error"), "{status}: body missing: {msg}");
            assert!(msg.contains(hint), "{status}: {msg}");
            assert_eq!(requests.len(), 1, "{status}: retried");
        }
    }

    #[tokio::test]
    async fn unparseable_body_is_capped_and_sized() {
        let garbage = "x".repeat(10_000);
        let (out, _) = run_raw(
            vec![(200, garbage)],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            10,
        )
        .await;
        let msg = err_text(out);
        assert!(msg.contains("can't parse"), "{msg}");
        assert!(msg.contains("10000 bytes"), "{msg}");
        assert!(
            msg.len() < 1_000,
            "printed the whole body: {} bytes",
            msg.len()
        );
    }

    #[tokio::test]
    async fn unreachable_ollama_names_the_url() {
        // bind a free port, then close it, so nothing is listening there
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/chat/completions", listener.local_addr().unwrap());
        drop(listener);

        let msg = err_text(
            run_at(
                &url,
                &default_registry(tools::DEFAULT_TIMEOUT),
                |_| true,
                10,
            )
            .await,
        );
        assert!(msg.contains(&url), "{msg}");
    }

    #[tokio::test]
    async fn timed_out_command_is_an_error_result_and_the_run_continues() {
        let (url, seen) = fake_ollama(vec![
            (
                200,
                tool_reply(&[("c1", "bash", json!({ "command": "sleep 5" }))]).to_string(),
            ),
            (200, text_reply("gave up on sleep").to_string()),
        ])
        .await;
        let start = std::time::Instant::now();
        let out = run_at(
            &url,
            &default_registry(Duration::from_millis(200)),
            |_| true,
            10,
        )
        .await;
        assert!(start.elapsed() < Duration::from_secs(2), "waited for sleep");
        assert_eq!(out.unwrap(), "gave up on sleep");

        let requests = seen.lock().unwrap().clone();
        assert_eq!(requests.len(), 2, "no second request after the timeout");
        let result = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("a tool result")["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(result.starts_with("error:"), "{result}");
        assert!(
            result.contains("timed out") && result.contains("200ms"),
            "{result}"
        );
    }

    // The Gate 2 check as a test: a tool agent.rs has never seen works with one
    // `impl Tool` and one `register`, and no change to `agent::run`.
    #[tokio::test]
    async fn a_new_tool_needs_only_registering() {
        let mut registry = tools::Registry::new();
        registry.register(EchoTool::boxed());
        let (out, requests) = run_with_turns(
            vec![
                tool_reply(&[("c1", "echo", json!({ "input": "Hello World" }))]),
                text_reply("done"),
            ],
            &registry,
            |_| true,
            10,
        )
        .await;

        assert_eq!(out.unwrap(), "done");
        // the model was offered the tool...
        assert_eq!(requests[0]["tools"][0]["function"]["name"], "echo");
        // ...and its output came back on the next turn, paired with its call
        let tool_msg = messages(&requests, 1).last().unwrap();
        assert_eq!(tool_msg["role"], "tool");
        assert_eq!(tool_msg["tool_call_id"], "c1");
        assert_eq!(tool_msg["content"], "Hello World");
    }

    #[tokio::test]
    async fn mid_run_failure_says_what_already_ran() {
        let call = tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]);
        let (out, requests) = run_raw(
            vec![(200, call.to_string()), (500, "boom".into())],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            10,
        )
        .await;
        let msg = err_text(out);
        assert!(
            msg.contains("turn 2") && msg.contains("1 tool call"),
            "{msg}"
        );
        assert!(msg.contains("500"), "{msg}");
        assert_eq!(requests.len(), 2);
    }

    #[tokio::test]
    async fn tool_result_follows_its_call_then_answer() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[("c1", "read_file", json!({ "path": "Cargo.toml" }))]),
                text_reply("done"),
            ],
            |_| true,
        )
        .await;
        assert_eq!(out.unwrap(), "done");
        assert_eq!(requests.len(), 2);

        // second request: [user, assistant(call c1), tool(c1)]
        let m = messages(&requests, 1);
        assert_eq!(m.len(), 3, "{m:#?}");
        assert_eq!(m[1]["role"], "assistant");
        assert_eq!(m[1]["tool_calls"][0]["id"], "c1");
        assert_eq!(m[2]["role"], "tool");
        assert_eq!(m[2]["tool_call_id"], "c1");
        assert!(m[2]["content"].as_str().unwrap().contains("[package]"));
    }

    #[tokio::test]
    async fn every_call_gets_one_result_in_order() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[
                    ("c1", "read_file", json!({ "path": "Cargo.toml" })),
                    ("c2", "read_file", json!({ "path": "nope.txt" })),
                    ("c3", "bash", json!({ "command": "ls" })),
                ]),
                text_reply("done"),
            ],
            |_| false,
        )
        .await;
        assert_eq!(out.unwrap(), "done");

        let m = messages(&requests, 1);
        let results: Vec<&Value> = m.iter().filter(|x| x["role"] == "tool").collect();
        let ids: Vec<&str> = results
            .iter()
            .map(|r| r["tool_call_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["c1", "c2", "c3"]);

        let content: Vec<&str> = results
            .iter()
            .map(|r| r["content"].as_str().unwrap())
            .collect();
        // only a failed tool is marked; output and a decline are not
        assert!(!content[0].starts_with("error:"), "{}", content[0]);
        // failures reach the model as text instead of ending the run
        assert!(content[1].starts_with("error:"), "{}", content[1]);
        assert!(content[1].contains("nope.txt"), "{}", content[1]);
        assert!(!content[2].starts_with("error:"), "{}", content[2]);
        assert!(
            content[2].starts_with("The user declined this bash call: ls"),
            "{}",
            content[2]
        );
    }

    #[tokio::test]
    async fn stops_after_max_turns() {
        // the model asks for the same file forever
        let (out, requests) = run_with_turns(
            vec![tool_reply(&[(
                "c1",
                "read_file",
                json!({ "path": "Cargo.toml" }),
            )])],
            &default_registry(DEFAULT_TIMEOUT),
            |_| true,
            3,
        )
        .await;
        let msg = format!("{:#}", out.expect_err("expected an error after 3 turns"));
        assert!(msg.contains('3') && msg.contains("--max-turns"), "{msg}");
        assert_eq!(requests.len(), 3);
    }

    // Bad arguments to a registry tool are results the model can correct, not the end of the run.
    #[tokio::test]
    async fn bad_arguments_are_results_and_the_run_continues() {
        let not_json = json!({ "choices": [{ "message": { "role": "assistant", "content": "",
            "tool_calls": [{ "id": "c1", "type": "function",
                             "function": { "name": "read_file", "arguments": "{oops" } }] } }] });
        let (out, requests) = run_with(
            vec![
                not_json,
                tool_reply(&[("c2", "read_file", json!({ "path": 7 }))]),
                text_reply("done"),
            ],
            |_| true,
        )
        .await;
        assert_eq!(out.unwrap(), "done");
        let m = messages(&requests, 2);
        for (i, got) in [(2, "{oops"), (4, "7")] {
            let content = m[i]["content"].as_str().unwrap();
            assert!(
                content.starts_with("error: read_file expected"),
                "{content}"
            );
            assert!(
                content.contains("\"path\"") && content.contains(got),
                "{content}"
            );
        }
    }

    // Runs one `touch {path}` call through the agent with the given approver.
    // Returns the tool message the model saw and whether the file now exists.
    async fn touch_through_agent(name: &str, approve: impl Fn(&str) -> bool) -> (String, bool) {
        let path = format!("target/capy_{name}_{}", std::process::id());
        std::fs::remove_file(&path).ok(); // a leftover would fake the result
        let (out, requests) = run_with(
            vec![
                tool_reply(&[("c1", "bash", json!({ "command": format!("touch {path}") }))]),
                text_reply("ok"),
            ],
            approve,
        )
        .await;
        assert_eq!(out.unwrap(), "ok");
        let tool_msg = messages(&requests, 1)
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("a tool result")["content"]
            .as_str()
            .unwrap()
            .to_string();
        let exists = std::path::Path::new(&path).exists();
        std::fs::remove_file(&path).ok();
        (tool_msg, exists)
    }

    #[tokio::test]
    async fn declined_command_does_not_run() {
        // Fn closures can't mutate captures directly; RefCell allows it at runtime
        let asked = std::cell::RefCell::new(Vec::new());
        let (tool_msg, exists) = touch_through_agent("declined", |cmd| {
            asked.borrow_mut().push(cmd.to_string());
            false
        })
        .await;
        assert!(!exists, "declined command ran anyway");
        assert!(
            tool_msg.starts_with("The user declined this bash call: touch "),
            "{tool_msg}"
        );
        assert!(
            !tool_msg.contains("variant"),
            "Gate 1: no 'or a variant of it'"
        );
        // the user must be shown the command itself, not the JSON arguments
        let asked = asked.into_inner();
        assert_eq!(asked.len(), 1, "asked {asked:?}");
        assert!(
            asked[0].starts_with("touch target/capy_declined_"),
            "{asked:?}"
        );
    }

    // The checks the agent makes before running anything: each is a result, and none asks.
    #[tokio::test]
    async fn unknown_tool_and_blank_command_are_results_without_asking() {
        let (out, requests) = run_with(
            vec![
                tool_reply(&[
                    ("c1", "web_search", json!({})),
                    ("c2", "bash", json!({ "command": "  " })),
                ]),
                text_reply("ok"),
            ],
            |cmd| panic!("asked to approve {cmd:?}"),
        )
        .await;
        assert_eq!(out.unwrap(), "ok");
        let m = messages(&requests, 1);
        let unknown = m[2]["content"].as_str().unwrap();
        assert!(
            unknown.starts_with("error: unknown tool web_search: available tools read_file, bash"),
            "{unknown}"
        );
        let blank = m[3]["content"].as_str().unwrap();
        assert!(blank.contains("non-empty command"), "{blank}");
    }

    #[tokio::test]
    async fn approved_command_runs() {
        let (tool_msg, exists) = touch_through_agent("approved", |_| true).await;
        assert!(exists, "approved command didn't run");
        assert!(tool_msg.contains("exit status: 0"), "{tool_msg}");
    }
}
