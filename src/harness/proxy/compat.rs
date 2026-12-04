//! Two more wire formats for the same server, so that a harness set up for Ollama or for Anthropic's API works
//! without a change: Ollama's API (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`,
//! `/api/version`) and Anthropic's Messages API (`/v1/messages`, `/v1/messages/count_tokens`).
//!
//! A request is turned into the `ChatCompletionRequest` the GPU worker understands, and the worker's events are
//! written back in the client's format. Nothing here touches the model.
//!
//! Not there: images, structured output (`format`, `response_format`), embeddings, Ollama's model management
//! (`pull`, `create`, `delete`: answered with an error), forced tool choice.

use super::*;

/// The Ollama version this server answers with (clients check it before they use tools or thinking).
const OLLAMA_VERSION: &str = "0.32.0";

/// true: the request was one of this module's and has been answered.
pub(super) fn handle(
    req: &HttpRequest,
    stream: &mut TcpStream,
    shared: &Arc<SharedProxyInfo>,
    job_tx: &Sender<ProxyJob>,
    req_urgent: &Arc<AtomicBool>,
    default_effort: f32,
) -> bool {
    let cx = Cx {
        shared,
        job_tx,
        req_urgent,
        default_effort,
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET" | "HEAD", "/") => {
            let _ = write_http_response(stream, "200 OK", "text/plain; charset=utf-8", &[], b"Ollama is running");
        }
        ("GET" | "HEAD", "/api/version") => json_ok(stream, &format!("{{\"version\":{}}}", json_escape(OLLAMA_VERSION))),
        ("GET", "/api/tags") => json_ok(stream, &format!("{{\"models\":[{}]}}", ollama_model_json(shared, false))),
        ("GET", "/api/ps") => json_ok(stream, &format!("{{\"models\":[{}]}}", ollama_model_json(shared, true))),
        ("POST", "/api/show") => json_ok(stream, &ollama_show_json(shared)),
        ("POST", "/api/chat") => ollama_chat(req, stream, &cx, false),
        ("POST", "/api/generate") => ollama_chat(req, stream, &cx, true),
        ("POST" | "DELETE", "/api/pull" | "/api/push" | "/api/create" | "/api/copy" | "/api/delete" | "/api/embed" | "/api/embeddings") => {
            ollama_error(stream, "400 Bad Request", "this server runs one model (inkling-2-mini) and does not manage models or make embeddings");
        }
        ("POST", "/v1/messages") => anthropic_messages(req, stream, &cx),
        ("POST", "/v1/messages/count_tokens") => anthropic_count(req, stream, &cx),
        _ => return false,
    }
    true
}

struct Cx<'a> {
    shared: &'a Arc<SharedProxyInfo>,
    job_tx: &'a Sender<ProxyJob>,
    req_urgent: &'a Arc<AtomicBool>,
    default_effort: f32,
}

impl Cx<'_> {
    /// Hand a request to the GPU worker. None: the worker is gone.
    fn submit(&self, req: ChatCompletionRequest, count_only: bool) -> Option<mpsc::Receiver<ProxyStreamEvent>> {
        let (reply_tx, reply_rx) = mpsc::channel::<ProxyStreamEvent>();
        self.req_urgent.store(true, Ordering::Release);
        self.job_tx
            .send(ProxyJob {
                req,
                reply_tx,
                count_only,
            })
            .ok()?;
        Some(reply_rx)
    }
}

fn json_ok(stream: &mut TcpStream, body: &str) {
    let _ = write_http_response(stream, "200 OK", "application/json", &[], body.as_bytes());
}

fn send_line(stream: &mut TcpStream, line: &str) -> bool {
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

/// "2026-12-03T21:04:05.123456Z" (UTC) from the system clock.
fn rfc3339_now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let (secs, micros) = (d.as_secs() as i64, d.subsec_micros());
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{micros:06}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// The JSON text of tool-call arguments if it is a JSON object, `{}` otherwise (Ollama and Anthropic carry the
/// arguments as an object, not as a string).
fn args_object(args: &str) -> String {
    match parse_json(args.trim()) {
        Ok(v @ JsonValue::Object(_)) => json_value_to_string(&v),
        _ => "{}".to_string(),
    }
}

fn num_f32(v: Option<&JsonValue>) -> Option<f32> {
    match v {
        Some(JsonValue::Number(n)) if n.is_finite() => Some(*n as f32),
        _ => None,
    }
}

fn stop_list(v: Option<&JsonValue>) -> Vec<String> {
    match v {
        Some(JsonValue::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

// =============================================================================
// Ollama
// =============================================================================

fn ollama_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = format!("{{\"error\":{}}}", json_escape(msg));
    let _ = write_http_response(stream, status, "application/json", &[], body.as_bytes());
}

fn ollama_details_json() -> &'static str {
    "{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":\"inkling\",\"families\":[\"inkling\"],\"parameter_size\":\"26B\",\"quantization_level\":\"GGUF\"}"
}

fn ollama_model_json(shared: &SharedProxyInfo, running: bool) -> String {
    let name = format!("{MODEL_ID}:latest");
    let mut s = format!(
        "{{\"name\":{0},\"model\":{0},\"modified_at\":{1},\"size\":{2},\"digest\":\"{3:064x}\",\"details\":{4}",
        json_escape(&name),
        json_escape(&rfc3339_now()),
        shared.model_bytes,
        shared.model_bytes,
        ollama_details_json()
    );
    if running {
        s.push_str(&format!(
            ",\"expires_at\":\"2099-01-01T00:00:00Z\",\"size_vram\":{},\"context_length\":{}",
            shared.model_bytes, shared.max_ctx
        ));
    }
    s.push('}');
    s
}

fn ollama_show_json(shared: &SharedProxyInfo) -> String {
    format!(
        "{{\"modelfile\":\"# served by inkling-ikv\",\"parameters\":\"num_ctx {0}\",\"template\":\"\",\"details\":{1},\"model_info\":{{\"general.architecture\":\"inkling\",\"general.basename\":\"Inkling-2-Mini\",\"inkling.context_length\":{0}}},\"capabilities\":[\"completion\",\"tools\",\"thinking\"],\"modified_at\":{2}}}",
        shared.max_ctx,
        ollama_details_json(),
        json_escape(&rfc3339_now())
    )
}

struct OllamaReq {
    chat: ChatCompletionRequest,
    stream: bool,
    /// the client wants the model's thinking (`think` is not false)
    think: bool,
    /// nothing to generate: the client loads or unloads the model
    load_only: Option<&'static str>,
}

fn parse_ollama_messages(v: Option<&JsonValue>) -> Result<Vec<ChatMessage>, String> {
    let Some(JsonValue::Array(raw)) = v else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(raw.len());
    for (idx, item) in raw.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("messages[{idx}] missing 'role'"))?;
        out.push(ChatMessage {
            role,
            content: extract_message_content(item.get("content")),
            name: item
                .get("tool_name")
                .or_else(|| item.get("name"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            tool_call_id: item.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string()),
            tool_calls: parse_tool_calls(item.get("tool_calls")),
            reasoning: String::new(),
        });
    }
    Ok(out)
}

fn parse_ollama(body: &str, generate: bool, default_effort: f32) -> Result<OllamaReq, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON body: {e}"))?;
    let model = root.get("model").and_then(|v| v.as_str()).unwrap_or(MODEL_ID).to_string();
    let mut messages = if generate {
        let mut m = Vec::new();
        let text = |k: &str| root.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let (system, prompt) = (text("system"), text("prompt"));
        let plain = |role: &str, content: String| ChatMessage {
            role: role.to_string(),
            content,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: String::new(),
        };
        if !system.is_empty() {
            m.push(plain("system", system));
        }
        if !prompt.is_empty() {
            m.push(plain("user", prompt));
        }
        m
    } else {
        parse_ollama_messages(root.get("messages"))?
    };
    let keep_alive_zero = matches!(root.get("keep_alive"), Some(JsonValue::Number(n)) if *n == 0.0)
        || root.get("keep_alive").and_then(|v| v.as_str()) == Some("0");
    let load_only = if messages.iter().all(|m| m.role == "system") {
        messages.clear();
        Some(if keep_alive_zero { "unload" } else { "load" })
    } else {
        None
    };
    let opts = root.get("options");
    let opt = |k: &str| opts.and_then(|o| o.get(k));
    let (think, effort) = match root.get("think") {
        Some(JsonValue::Bool(false)) => (false, 0.0),
        Some(v @ JsonValue::String(_)) => (true, parse_effort_value(v).unwrap_or(default_effort)),
        _ => (true, default_effort.clamp(0.0, 1.0)),
    };
    let max_tokens = match opt("num_predict") {
        Some(JsonValue::Number(n)) if *n >= 1.0 => Some(*n as usize),
        _ => None,
    };
    Ok(OllamaReq {
        chat: ChatCompletionRequest {
            model,
            messages,
            max_tokens,
            temperature: num_f32(opt("temperature")).map(|t| t.max(0.0)),
            top_p: num_f32(opt("top_p")).map(|t| t.clamp(0.01, 1.0)),
            stream: false,
            effort,
            tools_declare_json: root.get("tools").and_then(convert_openai_tools_to_declare_json),
            stop: stop_list(opt("stop")),
            include_usage: false,
        },
        stream: root.get("stream").and_then(|v| v.as_bool()).unwrap_or(true),
        think,
        load_only,
    })
}

/// One line of an Ollama response. `generate`: the text is `response` (`/api/generate`), otherwise it is in
/// `message` (`/api/chat`). `tail`: fields after `done` (starting with a comma), or empty.
#[allow(clippy::too_many_arguments)]
fn ollama_line(model: &str, generate: bool, text: &str, thinking: &str, tool_calls: &[(String, String)], done: bool, tail: &str) -> String {
    let mut body = String::new();
    if generate {
        body.push_str(&format!("\"response\":{}", json_escape(text)));
        if !thinking.is_empty() {
            body.push_str(&format!(",\"thinking\":{}", json_escape(thinking)));
        }
    } else {
        body.push_str(&format!("\"message\":{{\"role\":\"assistant\",\"content\":{}", json_escape(text)));
        if !thinking.is_empty() {
            body.push_str(&format!(",\"thinking\":{}", json_escape(thinking)));
        }
        if !tool_calls.is_empty() {
            let tcs: Vec<String> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, (name, args))| {
                    format!(
                        "{{\"id\":\"call_{i}\",\"function\":{{\"index\":{i},\"name\":{},\"arguments\":{}}}}}",
                        json_escape(name.trim()),
                        args_object(args)
                    )
                })
                .collect();
            body.push_str(&format!(",\"tool_calls\":[{}]", tcs.join(",")));
        }
        body.push('}');
    }
    format!(
        "{{\"model\":{},\"created_at\":{},{body},\"done\":{done}{tail}}}\n",
        json_escape(model),
        json_escape(&rfc3339_now())
    )
}

fn ollama_chat(req: &HttpRequest, stream: &mut TcpStream, cx: &Cx, generate: bool) {
    let parsed = req.body_str().and_then(|b| parse_ollama(b, generate, cx.default_effort));
    let o = match parsed {
        Ok(o) => o,
        Err(e) => return ollama_error(stream, "400 Bad Request", &e),
    };
    let model = o.chat.model.clone();
    if let Some(reason) = o.load_only {
        let line = ollama_line(&model, generate, "", "", &[], true, &format!(",\"done_reason\":\"{reason}\""));
        let _ = write_http_response(stream, "200 OK", "application/json", &[], line.as_bytes());
        return;
    }
    let t0 = Instant::now();
    let Some(rx) = cx.submit(o.chat, false) else {
        return ollama_error(stream, "503 Service Unavailable", "inference worker unavailable");
    };
    let mut t_prompt = None;
    let mut headers_sent = false;
    let ns = |d: Duration| d.as_nanos() as u64;
    while let Ok(evt) = rx.recv() {
        match evt {
            ProxyStreamEvent::PromptReady { .. } => {
                t_prompt = Some(t0.elapsed());
                if o.stream {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                    if !send_line(stream, hdr) {
                        return;
                    }
                    headers_sent = true;
                }
            }
            ProxyStreamEvent::Delta { thinking, text } => {
                if !headers_sent {
                    continue;
                }
                let thinking = if o.think { thinking } else { String::new() };
                if text.is_empty() && thinking.is_empty() {
                    continue;
                }
                if !send_line(stream, &ollama_line(&model, generate, &text, &thinking, &[], false, "")) {
                    return;
                }
            }
            ProxyStreamEvent::Done {
                thinking,
                text,
                native_tool_calls,
                finish_reason,
                usage,
            } => {
                let total = t0.elapsed();
                let t_p = t_prompt.unwrap_or(total);
                let reason = if finish_reason == "length" { "length" } else { "stop" };
                let tail = format!(
                    ",\"done_reason\":\"{reason}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}",
                    ns(total),
                    usage.prompt_tokens,
                    ns(t_p),
                    usage.completion_tokens,
                    ns(total.saturating_sub(t_p))
                );
                if o.stream {
                    if !headers_sent {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n";
                        let _ = send_line(stream, hdr);
                    }
                    if !native_tool_calls.is_empty() {
                        let _ = send_line(stream, &ollama_line(&model, generate, "", "", &native_tool_calls, false, ""));
                    }
                    let _ = send_line(stream, &ollama_line(&model, generate, "", "", &[], true, &tail));
                } else {
                    let thinking = if o.think { thinking } else { String::new() };
                    let line = ollama_line(&model, generate, &text, &thinking, &native_tool_calls, true, &tail);
                    let _ = write_http_response(stream, "200 OK", "application/json", &[], line.as_bytes());
                }
                return;
            }
            ProxyStreamEvent::Error(e) => {
                if headers_sent {
                    let _ = send_line(stream, &format!("{{\"error\":{}}}\n", json_escape(&e)));
                } else {
                    ollama_error(stream, "500 Internal Server Error", &e);
                }
                return;
            }
        }
    }
}

// =============================================================================
// Anthropic Messages
// =============================================================================

fn anthropic_error(stream: &mut TcpStream, status: &str, kind: &str, msg: &str) {
    let body = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        json_escape(kind),
        json_escape(msg)
    );
    let _ = write_http_response(stream, status, "application/json", &[], body.as_bytes());
}

struct AnthropicReq {
    chat: ChatCompletionRequest,
    stream: bool,
    /// the client asked for thinking blocks
    thinking: bool,
}

/// The text of a content value: a string, or the `text` of its text blocks.
fn block_text(v: Option<&JsonValue>) -> String {
    match v {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter(|p| p.get("type").and_then(|t| t.as_str()).map_or(true, |t| t == "text"))
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect();
            texts.join("\n")
        }
        _ => String::new(),
    }
}

fn parse_anthropic(body: &str, default_effort: f32) -> Result<AnthropicReq, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON body: {e}"))?;
    let model = root.get("model").and_then(|v| v.as_str()).unwrap_or(MODEL_ID).to_string();
    let plain = |role: &str, content: String| ChatMessage {
        role: role.to_string(),
        content,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
        reasoning: String::new(),
    };
    let mut messages = Vec::new();
    let system = match root.get("system") {
        Some(JsonValue::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n\n"),
        other => block_text(other),
    };
    if !system.is_empty() {
        messages.push(plain("system", system));
    }
    let Some(JsonValue::Array(raw)) = root.get("messages") else {
        return Err("missing required 'messages' array".to_string());
    };
    for (idx, item) in raw.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("messages[{idx}] missing 'role'"))?;
        let blocks: Vec<&JsonValue> = match item.get("content") {
            Some(JsonValue::Array(parts)) => parts.iter().collect(),
            _ => Vec::new(),
        };
        if blocks.is_empty() {
            messages.push(plain(role, block_text(item.get("content"))));
            continue;
        }
        if role == "assistant" {
            // text blocks are the text; `tool_use` blocks are the tool calls; thinking is not put back
            let mut m = plain("assistant", String::new());
            for b in &blocks {
                match b.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                    "text" => m.content.push_str(b.get("text").and_then(|t| t.as_str()).unwrap_or("")),
                    "tool_use" => {
                        if let Some(name) = b.get("name").and_then(|t| t.as_str()) {
                            m.tool_calls.push(ToolCallRef {
                                id: b.get("id").and_then(|t| t.as_str()).unwrap_or("").to_string(),
                                name: name.to_string(),
                                arguments: b.get("input").map(json_value_to_string).unwrap_or_else(|| "{}".to_string()),
                            });
                        }
                    }
                    _ => {}
                }
            }
            messages.push(m);
            continue;
        }
        // a user turn (or a system message between the turns: a client may send the same one as a string in one
        // request and as blocks in the next): tool results become tool messages, the text between them messages
        // of this role, in their order
        let mut text = String::new();
        for b in &blocks {
            match b.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                "text" => {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(b.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                }
                "tool_result" => {
                    if !text.is_empty() {
                        messages.push(plain(role, std::mem::take(&mut text)));
                    }
                    let mut m = plain("tool", block_text(b.get("content")));
                    if b.get("is_error").and_then(|v| v.as_bool()) == Some(true) && !m.content.starts_with("Error") {
                        m.content = format!("Error: {}", m.content);
                    }
                    m.tool_call_id = b.get("tool_use_id").and_then(|t| t.as_str()).map(|s| s.to_string());
                    messages.push(m);
                }
                _ => {}
            }
        }
        if !text.is_empty() {
            messages.push(plain(role, text));
        }
    }
    if messages.iter().all(|m| m.role == "system") {
        return Err("'messages' must have a user message".to_string());
    }
    let tools_off = root.get("tool_choice").and_then(|c| c.get("type")).and_then(|t| t.as_str()) == Some("none");
    let tools_declare_json = if tools_off {
        None
    } else {
        root.get("tools").and_then(convert_openai_tools_to_declare_json)
    };
    let think_kind = root.get("thinking").and_then(|t| t.get("type")).and_then(|t| t.as_str()).unwrap_or("disabled");
    let thinking = think_kind == "enabled" || think_kind == "adaptive";
    let effort = root
        .get("output_config")
        .and_then(|c| c.get("effort"))
        .and_then(parse_effort_value)
        .unwrap_or(if think_kind == "enabled" { default_effort.max(0.5) } else { default_effort })
        .clamp(0.0, 1.0);
    Ok(AnthropicReq {
        chat: ChatCompletionRequest {
            model,
            messages,
            max_tokens: root.get("max_tokens").and_then(|v| v.as_usize()),
            temperature: num_f32(root.get("temperature")).map(|t| t.max(0.0)),
            top_p: num_f32(root.get("top_p")).map(|t| t.clamp(0.01, 1.0)),
            stream: false,
            effort,
            tools_declare_json,
            stop: stop_list(root.get("stop_sequences")),
            include_usage: false,
        },
        stream: root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
        thinking,
    })
}

fn anthropic_usage_json(u: &CompletionUsage) -> String {
    format!(
        "{{\"input_tokens\":{},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":{},\"output_tokens\":{}}}",
        u.prompt_tokens.saturating_sub(u.cached_tokens),
        u.cached_tokens,
        u.completion_tokens
    )
}

fn anthropic_stop_reason(finish: &str, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_use"
    } else if finish == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn sse_event(stream: &mut TcpStream, name: &str, data: &str) -> bool {
    send_line(stream, &format!("event: {name}\ndata: {data}\n\n"))
}

fn anthropic_messages(req: &HttpRequest, stream: &mut TcpStream, cx: &Cx) {
    let a = match req.body_str().and_then(|b| parse_anthropic(b, cx.default_effort)) {
        Ok(a) => a,
        Err(e) => return anthropic_error(stream, "400 Bad Request", "invalid_request_error", &e),
    };
    let model = a.chat.model.clone();
    let seq = cx.shared.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
    let msg_id = format!("msg_ikv_{}_{seq}", now_unix_secs());
    let Some(rx) = cx.submit(a.chat, false) else {
        return anthropic_error(stream, "503 Service Unavailable", "overloaded_error", "inference worker unavailable");
    };
    let tool_block = |i: usize, name: &str| {
        format!(
            "{{\"type\":\"tool_use\",\"id\":\"toolu_ikv_{seq}_{i}\",\"name\":{},\"input\":{{}}}}",
            json_escape(name.trim())
        )
    };

    if !a.stream {
        while let Ok(evt) = rx.recv() {
            match evt {
                ProxyStreamEvent::PromptReady { .. } | ProxyStreamEvent::Delta { .. } => {}
                ProxyStreamEvent::Done {
                    thinking,
                    text,
                    native_tool_calls,
                    finish_reason,
                    usage,
                } => {
                    let mut blocks = Vec::new();
                    if a.thinking && !thinking.is_empty() {
                        blocks.push(format!("{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"\"}}", json_escape(&thinking)));
                    }
                    if !text.is_empty() || native_tool_calls.is_empty() {
                        blocks.push(format!("{{\"type\":\"text\",\"text\":{}}}", json_escape(&text)));
                    }
                    for (i, (name, args)) in native_tool_calls.iter().enumerate() {
                        blocks.push(format!(
                            "{{\"type\":\"tool_use\",\"id\":\"toolu_ikv_{seq}_{i}\",\"name\":{},\"input\":{}}}",
                            json_escape(name.trim()),
                            args_object(args)
                        ));
                    }
                    let body = format!(
                        "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":\"{}\",\"stop_sequence\":null,\"usage\":{}}}",
                        json_escape(&msg_id),
                        json_escape(&model),
                        blocks.join(","),
                        anthropic_stop_reason(&finish_reason, !native_tool_calls.is_empty()),
                        anthropic_usage_json(&usage)
                    );
                    json_ok(stream, &body);
                    return;
                }
                ProxyStreamEvent::Error(e) => return anthropic_error(stream, "500 Internal Server Error", "api_error", &e),
            }
        }
        return;
    }

    // streaming: one content block at a time (thinking, text, then one per tool call)
    let mut started = false;
    let mut index = 0usize; // index of the open block, or of the next one
    let mut open: Option<&'static str> = None; // "thinking" | "text"
    let close = |stream: &mut TcpStream, open: &mut Option<&'static str>, index: &mut usize| -> bool {
        if let Some(kind) = open.take() {
            if kind == "thinking"
                && !sse_event(stream, "content_block_delta", &format!("{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"\"}}}}", *index))
            {
                return false;
            }
            let ok = sse_event(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *index));
            *index += 1;
            return ok;
        }
        true
    };
    while let Ok(evt) = rx.recv() {
        match evt {
            ProxyStreamEvent::PromptReady {
                ikv_hits,
                ikv_tokens_saved,
                prompt_tokens,
                cached_tokens,
            } => {
                if write_sse_headers(stream, ikv_hits, ikv_tokens_saved).is_err() {
                    return;
                }
                started = true;
                let u = CompletionUsage {
                    prompt_tokens,
                    cached_tokens,
                    ..Default::default()
                };
                let start = format!(
                    "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{}}}}}",
                    json_escape(&msg_id),
                    json_escape(&model),
                    anthropic_usage_json(&u)
                );
                if !sse_event(stream, "message_start", &start) || !sse_event(stream, "ping", "{\"type\":\"ping\"}") {
                    return;
                }
            }
            ProxyStreamEvent::Delta { thinking, text } => {
                if !started {
                    continue;
                }
                for (kind, piece) in [("thinking", thinking), ("text", text)] {
                    if piece.is_empty() || (kind == "thinking" && !a.thinking) {
                        continue;
                    }
                    if open != Some(kind) {
                        if !close(stream, &mut open, &mut index) {
                            return;
                        }
                        let block = if kind == "thinking" {
                            "{\"type\":\"thinking\",\"thinking\":\"\"}"
                        } else {
                            "{\"type\":\"text\",\"text\":\"\"}"
                        };
                        if !sse_event(stream, "content_block_start", &format!("{{\"type\":\"content_block_start\",\"index\":{index},\"content_block\":{block}}}")) {
                            return;
                        }
                        open = Some(kind);
                    }
                    let delta = if kind == "thinking" {
                        format!("{{\"type\":\"thinking_delta\",\"thinking\":{}}}", json_escape(&piece))
                    } else {
                        format!("{{\"type\":\"text_delta\",\"text\":{}}}", json_escape(&piece))
                    };
                    if !sse_event(stream, "content_block_delta", &format!("{{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{delta}}}")) {
                        return;
                    }
                }
            }
            ProxyStreamEvent::Done {
                native_tool_calls,
                finish_reason,
                usage,
                ..
            } => {
                if !started {
                    let _ = write_sse_headers(stream, usage.ikv_hits, usage.ikv_tokens_saved);
                }
                let _ = close(stream, &mut open, &mut index);
                for (i, (name, args)) in native_tool_calls.iter().enumerate() {
                    let _ = sse_event(stream, "content_block_start", &format!("{{\"type\":\"content_block_start\",\"index\":{index},\"content_block\":{}}}", tool_block(i, name)));
                    let _ = sse_event(
                        stream,
                        "content_block_delta",
                        &format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
                            json_escape(&args_object(args))
                        ),
                    );
                    let _ = sse_event(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{index}}}"));
                    index += 1;
                }
                let _ = sse_event(
                    stream,
                    "message_delta",
                    &format!(
                        "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\",\"stop_sequence\":null}},\"usage\":{}}}",
                        anthropic_stop_reason(&finish_reason, !native_tool_calls.is_empty()),
                        anthropic_usage_json(&usage)
                    ),
                );
                let _ = sse_event(stream, "message_stop", "{\"type\":\"message_stop\"}");
                return;
            }
            ProxyStreamEvent::Error(e) => {
                if started {
                    let _ = sse_event(
                        stream,
                        "error",
                        &format!("{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}", json_escape(&e)),
                    );
                } else {
                    anthropic_error(stream, "500 Internal Server Error", "api_error", &e);
                }
                return;
            }
        }
    }
}

fn anthropic_count(req: &HttpRequest, stream: &mut TcpStream, cx: &Cx) {
    let a = match req.body_str().and_then(|b| parse_anthropic(b, cx.default_effort)) {
        Ok(a) => a,
        Err(e) => return anthropic_error(stream, "400 Bad Request", "invalid_request_error", &e),
    };
    let Some(rx) = cx.submit(a.chat, true) else {
        return anthropic_error(stream, "503 Service Unavailable", "overloaded_error", "inference worker unavailable");
    };
    while let Ok(evt) = rx.recv() {
        match evt {
            ProxyStreamEvent::Done { usage, .. } => return json_ok(stream, &format!("{{\"input_tokens\":{}}}", usage.prompt_tokens)),
            ProxyStreamEvent::Error(e) => return anthropic_error(stream, "500 Internal Server Error", "api_error", &e),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rfc3339_shape() {
        let t = rfc3339_now();
        assert_eq!(t.len(), 27);
        assert!(t.ends_with('Z') && &t[4..5] == "-" && &t[10..11] == "T");
    }

    #[test]
    fn test_ollama_chat_request() {
        let body = r#"{"model":"inkling-2-mini:latest","messages":[
            {"role":"system","content":"s"},{"role":"user","content":"weather?"},
            {"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Lisbon"}}}]},
            {"role":"tool","tool_name":"get_weather","content":"17C"}],
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
            "think":false,"options":{"temperature":0,"num_predict":64,"stop":["\n\n"]}}"#;
        let o = parse_ollama(body, false, 0.1).unwrap();
        assert!(o.stream && !o.think && o.load_only.is_none());
        assert_eq!(o.chat.effort, 0.0);
        assert_eq!(o.chat.max_tokens, Some(64));
        assert_eq!(o.chat.stop, vec!["\n\n".to_string()]);
        assert_eq!(o.chat.messages[2].tool_calls[0].arguments, r#"{"city":"Lisbon"}"#);
        assert_eq!(o.chat.messages[3].name.as_deref(), Some("get_weather"));
        assert!(o.chat.tools_declare_json.unwrap().contains("\"name\":\"get_weather\""));
        // a request without messages loads the model
        let l = parse_ollama(r#"{"model":"m","messages":[]}"#, false, 0.1).unwrap();
        assert_eq!(l.load_only, Some("load"));
        let g = parse_ollama(r#"{"model":"m","prompt":"hi","system":"s","stream":false}"#, true, 0.1).unwrap();
        assert!(!g.stream && g.chat.messages.len() == 2 && g.chat.messages[1].content == "hi");
    }

    #[test]
    fn test_ollama_lines() {
        let l = ollama_line("m", false, "hi", "", &[("f".to_string(), r#"{"a":1}"#.to_string())], false, "");
        let v = parse_json(l.trim()).unwrap();
        assert_eq!(v.get("done").and_then(|d| d.as_bool()), Some(false));
        let tc = v.get("message").unwrap().get("tool_calls").unwrap();
        assert!(json_value_to_string(tc).contains(r#""arguments":{"a":1}"#));
        let g = ollama_line("m", true, "x", "t", &[], true, ",\"done_reason\":\"stop\"");
        let v = parse_json(g.trim()).unwrap();
        assert_eq!(v.get("response").and_then(|d| d.as_str()), Some("x"));
        assert_eq!(v.get("done_reason").and_then(|d| d.as_str()), Some("stop"));
    }

    #[test]
    fn test_anthropic_request() {
        let body = r#"{"model":"claude-x","max_tokens":512,"stream":true,
            "system":[{"type":"text","text":"A"},{"type":"text","text":"B","cache_control":{"type":"ephemeral"}}],
            "tools":[{"name":"Read","description":"read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
            "thinking":{"type":"enabled","budget_tokens":2000},"stop_sequences":["END"],
            "messages":[
              {"role":"user","content":"open it"},
              {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":"x"},{"type":"text","text":"ok"},{"type":"tool_use","id":"toolu_1","name":"Read","input":{"path":"a.rs"}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"fn main() {}"}]},{"type":"text","text":"and now?"}]}]}"#;
        let a = parse_anthropic(body, 0.1).unwrap();
        assert!(a.stream && a.thinking);
        let m = &a.chat.messages;
        assert_eq!(m.len(), 5);
        assert_eq!((m[0].role.as_str(), m[0].content.as_str()), ("system", "A\n\nB"));
        assert_eq!(m[2].content, "ok");
        assert_eq!(m[2].tool_calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!((m[3].role.as_str(), m[3].tool_call_id.as_deref()), ("tool", Some("toolu_1")));
        assert_eq!(m[3].content, "fn main() {}");
        assert_eq!((m[4].role.as_str(), m[4].content.as_str()), ("user", "and now?"));
        assert_eq!(a.chat.max_tokens, Some(512));
        assert_eq!(a.chat.stop, vec!["END".to_string()]);
        assert!(a.chat.effort >= 0.5);
        assert!(a.chat.tools_declare_json.as_deref().unwrap().contains("\"name\":\"Read\""));
        // the tool result is named by the function of its call when the prompt is framed
        let ops = build_framed_ops(&a.chat, &WorkspaceMatcher::empty());
        let text: String = ops
            .iter()
            .map(|op| match op {
                FramedOp::SpecialText(s) | FramedOp::RawText(s) => s.clone(),
                _ => String::new(),
            })
            .collect();
        assert!(text.contains("<|message_model|>Read<|content_invoke_tool_json|>{\"name\":\"Read\",\"args\":{\"path\":\"a.rs\"}}<|end_message|>"));
        assert!(text.contains("<|message_tool|>Read<|content_text|>fn main() {}<|end_message|>"));
    }

    #[test]
    fn test_anthropic_string_and_block_forms_agree() {
        let a = parse_anthropic(r#"{"messages":[{"role":"user","content":"q"},{"role":"system","content":"note"}]}"#, 0.1).unwrap();
        let b = parse_anthropic(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"q"}]},{"role":"system","content":[{"type":"text","text":"note"}]}]}"#, 0.1).unwrap();
        assert_eq!(a.chat.messages, b.chat.messages);
        assert_eq!(a.chat.messages[1].role, "system");
    }

    #[test]
    fn test_client_tool_call_forms() {
        assert_eq!(client_tool_call("f", r#"{"name":"f","args":{"b":2,"a":1}}"#), ("f".to_string(), r#"{"b":2,"a":1}"#.to_string()));
        assert_eq!(client_tool_call("", r#"{"name":"g","arguments":"{\"x\":1}"}"#), ("g".to_string(), r#"{"x":1}"#.to_string()));
        assert_eq!(client_tool_call("h", r#"{"path":"a"}"#), ("h".to_string(), r#"{"path":"a"}"#.to_string()));
        assert_eq!(native_tool_call_payload("f", r#"{"b":2,"a":1}"#), r#"{"name":"f","args":{"a":1,"b":2}}"#);
    }
}
