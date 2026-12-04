//! Opaque local OpenAI-compatible HTTP/1.1 proxy (`inkling-ikv serve`) with automatic
//! sub-millisecond `.ikv` cartridge matching & stitching.
//!
//! Architecture (zero new external crates — pure `std::net::TcpListener`):
//! - **HTTP worker threads** handle `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions`
//!   (both non-streaming JSON and `stream: true` Server-Sent Events `text/event-stream`).
//! - **CPU-side `WorkspaceMatcher`** indexes every verified-fresh file in `.shadow-ikv/` using
//!   O(1)-per-byte polynomial rolling hashes (16-byte anchors for whole files / `// === FILE:` blocks,
//!   64-byte anchors at 512-byte strides for contiguous `>= 2 KiB` slices), splitting arbitrary
//!   incoming `messages` into ordered `PromptSegment::{RawText, MountedIkv, IkvSlice}` with zero
//!   content loss and zero stale mounts.
//! - **Single-GPU actor thread** owns the sole `Engine` + `Tokenizer` + optional `Kv256kPool` so
//!   inference requests serialize 100% OOM-safely while idle time continues preemptible `.shadow-ikv/`
//!   compilation!

use crate::harness::shadow::{read_indexable_file, ShadowState, ShadowStore};
use crate::harness::telemetry::fmt_tok_compact;
use crate::harness::tools::{parse_json, JsonValue};
use crate::harness::worker::{
    format_effort, init_sparse_backend_slots, resolve_engine_ctx, sparse_max_pinned,
    sparse_prefill_with_dspark, SparseBackend, SpecRuntime, StreamDecoder, WorkerConfig,
};
use crate::ikv::{
    format_file_document, kv_bits_to_format, map_byte_span_to_tokens,
    pack_tokens_to_ikv_incremental_preemptible, stitch_ikv_into_kv256k, stitch_ikv_slice_dense,
    stitch_ikv_slice_kv256k, stitch_mounted_ikvs, MountedIkv, PackOutcome,
};
use inkling::dspark;
use inkling::engine::{Engine, E, EXT};
use inkling::kv256k::Kv256kSession;
use inkling::sampler::Sampler;
use inkling::tokenizer::Tokenizer;
use inkling::metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod compat;

pub const MODEL_ID: &str = "inkling-2-mini";
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const MIN_WHOLE_MATCH_BYTES: usize = 16;
pub const MIN_SLICE_MATCH_BYTES: usize = 2048;

const WHOLE_ANCHOR_LEN: usize = 16;
const SLICE_ANCHOR_LEN: usize = 64;
const SLICE_BLOCK_STRIDE: usize = 512;
const ROLL_BASE: u64 = 0x9E37_79B9_7F4A_7C15;
const IDLE_PACK_CHUNK_TOKS: usize = 256;

#[derive(Clone, Debug)]
pub struct ServeOpts {
    pub workdir: String,
    pub shadow_dir: Option<String>,
    pub host: String,
    pub port: u16,
    pub model: String,
    pub ctx: usize,
    pub ctx_set: bool,
    pub kv_bits: u32,
    pub pool_bits: u32,
    pub effort: f32,
    pub sparse: bool,
    pub top_k_pages: usize,
    pub no_ikv: bool,
    pub no_shadow: bool,
    pub dspark_path: Option<String>,
    pub spec_k: usize,
    pub turbo: String,
    pub ws_patch: Option<String>,
    pub n_pass: usize,
    pub loopcd: inkling::loopcd::LoopCdCfg,
    pub think_compress: f32,
    pub think_compress_dir: Option<String>,
    pub think_compress_coda: bool,
    pub think_exp_bias: f32,
    pub think_exp_bias_path: Option<String>,
}

// =============================================================================
// JSON Escaping & Minimal Serialization Helpers (Zero Dependencies)
// =============================================================================

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn json_value_to_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        JsonValue::Number(n) => {
            if n.is_finite() {
                if (*n - n.round()).abs() < 1e-12 && n.abs() < 9e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            } else {
                "0".to_string()
            }
        }
        JsonValue::String(s) => json_escape(s),
        JsonValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(json_value_to_string).collect();
            format!("[{}]", parts.join(","))
        }
        JsonValue::Object(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, val)| format!("{}:{}", json_escape(k), json_value_to_string(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// JSON with the keys of every object sorted and no spaces: what the model's chat template writes for the
/// tool declarations (`tojson(sort_keys=true, separators=(",", ":"))`).
pub fn json_value_to_sorted_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(json_value_to_sorted_string).collect();
            format!("[{}]", parts.join(","))
        }
        JsonValue::Object(entries) => {
            let mut es: Vec<(&String, &JsonValue)> = entries.iter().map(|(k, val)| (k, val)).collect();
            es.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = es
                .iter()
                .map(|(k, val)| format!("{}:{}", json_escape(k), json_value_to_sorted_string(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        other => json_value_to_string(other),
    }
}

/// The payload of a tool call as the model's chat template writes it into the context:
/// `{"name":"<function>","args":{...}}`, the arguments with their top-level keys sorted.
/// `arguments` is the JSON text of the arguments object as a client sends it.
pub fn native_tool_call_payload(name: &str, arguments: &str) -> String {
    let args = match parse_json(arguments.trim()) {
        Ok(JsonValue::Object(entries)) => {
            let mut es: Vec<(&String, &JsonValue)> = entries.iter().map(|(k, v)| (k, v)).collect();
            es.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = es
                .iter()
                .map(|(k, v)| format!("{}:{}", json_escape(k), json_value_to_string(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        _ => "{}".to_string(),
    };
    format!("{{\"name\":{},\"args\":{}}}", json_escape(name), args)
}

/// A tool call as the model wrote it (`<|message_model|>{hint}<|content_invoke_tool_json|>{payload}`) as a client
/// expects it: the function name and the JSON text of the arguments alone. The model wraps the arguments as
/// `{"name":"...","args":{...}}`; `arguments` in place of `args`, a JSON string in place of the object, and
/// bare arguments are accepted too.
pub fn client_tool_call(hint: &str, payload: &str) -> (String, String) {
    let mut trimmed = payload.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        trimmed = rest.trim();
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        trimmed = rest.trim();
    }
    if let Some(rest) = trimmed.strip_suffix("```") {
        trimmed = rest.trim();
    }
    let hint = hint.trim();
    let Ok(val) = parse_json(trimmed) else {
        return (hint.to_string(), if trimmed.is_empty() { "{}".to_string() } else { trimmed.to_string() });
    };
    let JsonValue::Object(entries) = &val else {
        return (hint.to_string(), json_value_to_string(&val));
    };
    let name_in = val
        .get("name")
        .or_else(|| val.get("tool"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let args = match val.get("args").or_else(|| val.get("arguments")) {
        Some(obj @ JsonValue::Object(_)) => json_value_to_string(obj),
        Some(JsonValue::String(inner)) => match parse_json(inner.trim()) {
            Ok(obj @ JsonValue::Object(_)) => json_value_to_string(&obj),
            _ => "{}".to_string(),
        },
        Some(JsonValue::Null) => "{}".to_string(),
        _ => {
            // bare arguments (with or without a name beside them)
            let rest: Vec<String> = entries
                .iter()
                .filter(|(k, _)| !(name_in.is_some() && (k.as_str() == "name" || k.as_str() == "tool")))
                .map(|(k, v)| format!("{}:{}", json_escape(k), json_value_to_string(v)))
                .collect();
            format!("{{{}}}", rest.join(","))
        }
    };
    let name = if hint.is_empty() { name_in.unwrap_or_default() } else { hint.to_string() };
    (name, args)
}

// =============================================================================
// OpenAI Chat Completion Request / Response Models & Serializers
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    /// tool calls of an assistant message, as the client sends them back
    pub tool_calls: Vec<ToolCallRef>,
    /// the thinking of an assistant message, if the client sends it back (`reasoning_content`)
    pub reasoning: String,
}

/// One tool call of an assistant message in the request: `arguments` is the JSON text of the arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallRef {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: bool,
    pub effort: f32,
    pub tools_declare_json: Option<String>,
    /// generation ends before the first of these strings in the answer text (`stop`)
    pub stop: Vec<String>,
    /// OpenAI `stream_options.include_usage`: a last chunk with the usage and no choices
    pub include_usage: bool,
}

/// OpenAI `tool_calls` of an assistant message: `[{"id", "type": "function", "function": {"name", "arguments"}}]`.
/// `arguments` is a JSON string there; an object (Ollama) is accepted too.
pub(crate) fn parse_tool_calls(v: Option<&JsonValue>) -> Vec<ToolCallRef> {
    let Some(JsonValue::Array(items)) = v else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let arguments = match func.get("arguments").or_else(|| func.get("input")) {
            Some(JsonValue::String(s)) => {
                if s.trim().is_empty() {
                    "{}".to_string()
                } else {
                    s.clone()
                }
            }
            Some(JsonValue::Null) | None => "{}".to_string(),
            Some(other) => json_value_to_string(other),
        };
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("call_{i}"));
        out.push(ToolCallRef {
            id,
            name: name.to_string(),
            arguments,
        });
    }
    out
}

fn extract_message_content(val: Option<&JsonValue>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    match v {
        JsonValue::String(s) => s.clone(),
        JsonValue::Null => String::new(),
        JsonValue::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(txt) = part.get("text").and_then(|t| t.as_str()) {
                    out.push_str(txt);
                } else if let Some(s) = part.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        other => json_value_to_string(other),
    }
}

/// A thinking effort as a number. The names are the ones of the model's chat template (its `effort_map`), with
/// the template's values; the template takes numbers from 0 to 0.99.
fn parse_effort_value(v: &JsonValue) -> Option<f32> {
    match v {
        JsonValue::Number(n) if n.is_finite() => Some((*n as f32).clamp(0.0, 0.99)),
        JsonValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Some(0.0),
            "minimal" => Some(0.1),
            "low" => Some(0.2),
            "medium" | "med" => Some(0.7),
            "high" => Some(0.9),
            "max" | "xhigh" => Some(0.99),
            other => other.parse::<f32>().ok().map(|f| f.clamp(0.0, 0.99)),
        },
        _ => None,
    }
}

/// Convert OpenAI `tools` array (`[{"type":"function","function":{"name":...}}]`) into Inkling's
/// flat `tool_declare` JSON payload (`[{"type":"function","name":...,"description":...,"parameters":...}]`).
fn convert_openai_tools_to_declare_json(tools_val: &JsonValue) -> Option<String> {
    let JsonValue::Array(items) = tools_val else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    let mut converted = Vec::with_capacity(items.len());
    for item in items {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let desc = func
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let params = func
            .get("parameters")
            .or_else(|| func.get("input_schema"))
            .filter(|v| matches!(v, JsonValue::Object(_)))
            .map(json_value_to_sorted_string)
            .unwrap_or_else(|| "{}".to_string());
        converted.push(format!(
            "{{\"description\":{},\"name\":{},\"parameters\":{},\"type\":\"function\"}}",
            json_escape(desc),
            json_escape(name),
            params
        ));
    }
    if converted.is_empty() {
        None
    } else {
        Some(format!("[{}]", converted.join(",")))
    }
}

pub fn parse_chat_completion_request(
    body: &str,
    default_effort: f32,
) -> Result<ChatCompletionRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON body: {e}"))?;
    let model = root
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| MODEL_ID.to_string());

    let msgs_val = root
        .get("messages")
        .ok_or_else(|| "missing required 'messages' array".to_string())?;
    let JsonValue::Array(raw_msgs) = msgs_val else {
        return Err("'messages' must be a JSON array".to_string());
    };
    if raw_msgs.is_empty() {
        return Err("'messages' array must be non-empty".to_string());
    }

    let mut messages = Vec::with_capacity(raw_msgs.len());
    for (idx, item) in raw_msgs.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("messages[{idx}] missing non-empty 'role'"))?;
        let content = extract_message_content(item.get("content"));
        // (an assistant's tool calls are put into the context in the model's own form: see build_framed_ops)
        let tool_calls = parse_tool_calls(item.get("tool_calls"));
        let reasoning = item
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        messages.push(ChatMessage {
            role,
            content,
            name,
            tool_call_id,
            tool_calls,
            reasoning,
        });
    }

    let max_tokens = root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(|v| v.as_usize());
    let temperature = root.get("temperature").and_then(|v| match v {
        JsonValue::Number(n) if n.is_finite() => Some((*n as f32).max(0.0)),
        _ => None,
    });
    let top_p = root.get("top_p").and_then(|v| match v {
        JsonValue::Number(n) if n.is_finite() => Some((*n as f32).clamp(0.01, 1.0)),
        _ => None,
    });
    let stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let effort = root
        .get("effort")
        .or_else(|| root.get("reasoning_effort"))
        .and_then(parse_effort_value)
        .unwrap_or_else(|| default_effort.clamp(0.0, 1.0));
    // `tool_choice: "none"`: the model is not told about the tools
    let tools_off = root.get("tool_choice").and_then(|v| v.as_str()) == Some("none");
    let tools_declare_json = if tools_off {
        None
    } else {
        root.get("tools")
            .and_then(convert_openai_tools_to_declare_json)
    };
    let stop = match root.get("stop") {
        Some(JsonValue::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    };
    let include_usage = root
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Ok(ChatCompletionRequest {
        model,
        messages,
        max_tokens,
        temperature,
        top_p,
        stream,
        effort,
        tools_declare_json,
        stop,
        include_usage,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ikv_hits: usize,
    pub ikv_tokens_saved: usize,
    pub prefilled_tokens: usize,
    /// prompt tokens that were still in the context from the previous request (not read again)
    pub cached_tokens: usize,
}

/// The usage object of both response forms.
pub fn format_usage_json(u: &CompletionUsage) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"ikv_hits\":{},\"ikv_tokens_saved\":{},\"prefilled_tokens\":{}}}",
        u.prompt_tokens,
        u.completion_tokens,
        u.prompt_tokens + u.completion_tokens,
        u.cached_tokens,
        u.ikv_hits,
        u.ikv_tokens_saved,
        u.prefilled_tokens
    )
}

/// The `tool_calls` array of a response: `(name, arguments)` pairs with ids made from the response id.
pub fn format_tool_calls_json(id: &str, calls: &[(String, String)], with_index: bool) -> String {
    let tcs: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(idx, (name, args))| {
            let args = if args.trim().is_empty() { "{}" } else { args.trim() };
            format!(
                "{{{}\"id\":\"call_{id}_{idx}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                if with_index { format!("\"index\":{idx},") } else { String::new() },
                json_escape(name.trim()),
                json_escape(args)
            )
        })
        .collect();
    format!("[{}]", tcs.join(","))
}

pub fn format_health_json(
    backend: &str,
    ctx: usize,
    shadow_fresh: usize,
    shadow_total: usize,
    ikv_hits_total: u64,
    ikv_tokens_saved: u64,
) -> String {
    format!(
        "{{\"status\":\"ok\",\"backend\":{},\"ctx\":{ctx},\"shadow_fresh\":{shadow_fresh},\"shadow_total\":{shadow_total},\"ikv_hits_total\":{ikv_hits_total},\"ikv_tokens_saved\":{ikv_tokens_saved}}}",
        json_escape(backend)
    )
}

pub fn format_models_json(created: u64) -> String {
    format!(
        "{{\"object\":\"list\",\"data\":[{}]}}",
        format_single_model_json(created)
    )
}

pub fn format_single_model_json(created: u64) -> String {
    format!(
        "{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"inkling-ikv\"}}",
        json_escape(MODEL_ID)
    )
}

pub fn format_error_json(message: &str, err_type: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{}}}}}",
        json_escape(message),
        json_escape(err_type)
    )
}

#[allow(clippy::too_many_arguments)]
pub fn format_chat_completion_json(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    thinking: &str,
    native_tool_calls: &[(String, String)],
    finish_reason: &str,
    usage: &CompletionUsage,
) -> String {
    let mut msg_fields = vec![
        "\"role\":\"assistant\"".to_string(),
        format!("\"content\":{}", json_escape(content)),
    ];
    if !thinking.is_empty() {
        msg_fields.push(format!("\"reasoning_content\":{}", json_escape(thinking)));
    }
    if !native_tool_calls.is_empty() {
        msg_fields.push(format!(
            "\"tool_calls\":{}",
            format_tool_calls_json(id, native_tool_calls, false)
        ));
    }
    format!(
        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{{}}},\"finish_reason\":{}}}],\"usage\":{}}}",
        json_escape(id),
        json_escape(model),
        msg_fields.join(","),
        json_escape(finish_reason),
        format_usage_json(usage)
    )
}

/// A streaming chunk that carries the tool calls of the answer (each call whole, in one chunk).
pub fn format_sse_tool_calls_chunk_json(
    id: &str,
    created: u64,
    model: &str,
    calls: &[(String, String)],
) -> String {
    format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}",
        json_escape(id),
        json_escape(model),
        format_tool_calls_json(id, calls, true)
    )
}

/// The last streaming chunk when the client asked for it (`stream_options.include_usage`): usage, no choices.
pub fn format_sse_usage_chunk_json(id: &str, created: u64, model: &str, usage: &CompletionUsage) -> String {
    format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[],\"usage\":{}}}",
        json_escape(id),
        json_escape(model),
        format_usage_json(usage)
    )
}

#[allow(clippy::too_many_arguments)]
pub fn format_sse_chunk_json(
    id: &str,
    created: u64,
    model: &str,
    role: Option<&str>,
    content_delta: Option<&str>,
    reasoning_delta: Option<&str>,
    finish_reason: Option<&str>,
    usage: Option<&CompletionUsage>,
) -> String {
    let mut delta_fields = Vec::new();
    if let Some(r) = role {
        delta_fields.push(format!("\"role\":{}", json_escape(r)));
    }
    if let Some(c) = content_delta {
        delta_fields.push(format!("\"content\":{}", json_escape(c)));
    }
    if let Some(t) = reasoning_delta {
        delta_fields.push(format!("\"reasoning_content\":{}", json_escape(t)));
    }
    let finish_json = match finish_reason {
        Some(f) => json_escape(f),
        None => "null".to_string(),
    };
    let usage_tail = match usage {
        Some(u) => format!(",\"usage\":{}", format_usage_json(u)),
        None => String::new(),
    };
    format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{}}},\"finish_reason\":{finish_json}}}]{usage_tail}}}",
        json_escape(id),
        json_escape(model),
        delta_fields.join(",")
    )
}

// =============================================================================
// HTTP/1.1 Request Framing & Parser (Zero Dependencies, Pure std::io::BufRead)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    #[allow(dead_code)]
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn body_str(&self) -> Result<&str, String> {
        std::str::from_utf8(&self.body).map_err(|_| "HTTP request body is not valid UTF-8".into())
    }
}

pub fn parse_http_request<R: BufRead>(reader: &mut R) -> Result<HttpRequest, String> {
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Err("empty HTTP connection".to_string());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("malformed HTTP request line: {:?}", req_line.trim()));
    }
    let method = parts[0].to_ascii_uppercase();
    let raw_target = parts[1];
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = BTreeMap::new();
    let mut header_count = 0usize;
    loop {
        let mut line = String::new();
        let r = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header line: {e}"))?;
        if r == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > 128 {
            return Err("too many HTTP headers".to_string());
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            let r = reader
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            if r == 0 {
                break;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_sz = usize::from_str_radix(sz_hex, 16)
                .map_err(|_| format!("invalid chunk size '{sz_hex}'"))?;
            if chunk_sz == 0 {
                let mut trail = String::new();
                let _ = reader.read_line(&mut trail);
                break;
            }
            if body.len().saturating_add(chunk_sz) > MAX_HTTP_BODY_BYTES {
                return Err(format!(
                    "HTTP chunked body exceeds {MAX_HTTP_BODY_BYTES} byte limit"
                ));
            }
            let prev = body.len();
            body.resize(prev + chunk_sz, 0);
            reader
                .read_exact(&mut body[prev..])
                .map_err(|e| format!("read chunk payload: {e}"))?;
            // Consume trailing CRLF after chunk payload
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl = cl_str
            .parse::<usize>()
            .map_err(|_| format!("invalid Content-Length '{cl_str}'"))?;
        if cl > MAX_HTTP_BODY_BYTES {
            return Err(format!(
                "HTTP Content-Length {cl} exceeds {MAX_HTTP_BODY_BYTES} byte limit"
            ));
        }
        body.resize(cl, 0);
        if cl > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("read HTTP body ({cl} B): {e}"))?;
        }
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

pub fn write_http_response<W: Write>(
    writer: &mut W,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    writer.write_all(hdr.as_bytes())?;
    if !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}

pub fn write_sse_headers<W: Write>(
    writer: &mut W,
    ikv_hits: usize,
    ikv_tokens: usize,
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Connection: close\r\n\
         X-Accel-Buffering: no\r\n\
         Access-Control-Allow-Origin: *\r\n\
         x-inkling-ikv-hits: {ikv_hits}\r\n\
         x-inkling-ikv-tokens: {ikv_tokens}\r\n\r\n"
    );
    writer.write_all(hdr.as_bytes())?;
    writer.flush()
}

// =============================================================================
// Sub-Millisecond Opaque `.ikv` Auto-Matcher (`WorkspaceMatcher`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct IndexedWorkspaceFile {
    pub rel_path: String,
    pub ikv_path: PathBuf,
    pub tokens: usize,
    pub raw_text: String,
    pub doc_text: String,
    pub file_ends_with_nl: bool,
}

impl IndexedWorkspaceFile {
    pub fn new(rel_path: String, ikv_path: PathBuf, tokens: usize, raw_text: String) -> Self {
        let doc_text = format_file_document(&rel_path, &raw_text);
        let file_ends_with_nl = raw_text.ends_with('\n');
        Self {
            rel_path,
            ikv_path,
            tokens,
            raw_text,
            doc_text,
            file_ends_with_nl,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptSegment {
    RawText(String),
    MountedIkv {
        #[allow(dead_code)]
        rel_path: String,
        ikv_path: PathBuf,
        #[allow(dead_code)]
        tokens: usize,
        matched_text: String,
        #[allow(dead_code)]
        has_doc_header: bool,
    },
    IkvSlice {
        rel_path: String,
        ikv_path: PathBuf,
        byte_start: usize,
        byte_end: usize,
        file_len: usize,
        file_ends_with_nl: bool,
        #[allow(dead_code)]
        est_tokens: usize,
        matched_text: String,
    },
}

impl PromptSegment {
    /// Exact original text slice represented by this segment (enables zero-loss reconstruction checks).
    #[cfg(test)]
    pub fn matched_text(&self) -> &str {
        match self {
            PromptSegment::RawText(s) => s.as_str(),
            PromptSegment::MountedIkv { matched_text, .. } => matched_text.as_str(),
            PromptSegment::IkvSlice { matched_text, .. } => matched_text.as_str(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WholeAnchor {
    file_idx: usize,
    is_doc: bool,
}

#[inline]
const fn pow_u64(mut base: u64, mut exp: usize) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    acc
}

const POW_WHOLE_MINUS_1: u64 = pow_u64(ROLL_BASE, WHOLE_ANCHOR_LEN - 1);
const POW_SLICE_MINUS_1: u64 = pow_u64(ROLL_BASE, SLICE_ANCHOR_LEN - 1);

#[inline]
fn poly_hash(bytes: &[u8]) -> u64 {
    let mut h = 0u64;
    for &b in bytes {
        h = h.wrapping_mul(ROLL_BASE).wrapping_add((b as u64) + 1);
    }
    h
}

#[inline]
fn poly_roll(h: u64, out_b: u8, in_b: u8, pow_w_minus_1: u64) -> u64 {
    h.wrapping_sub(((out_b as u64) + 1).wrapping_mul(pow_w_minus_1))
        .wrapping_mul(ROLL_BASE)
        .wrapping_add((in_b as u64) + 1)
}

pub struct WorkspaceMatcher {
    files: Vec<IndexedWorkspaceFile>,
    whole_anchors: HashMap<u64, Vec<WholeAnchor>>,
    slice_anchors: HashMap<u64, Vec<(usize, usize)>>,
}

impl WorkspaceMatcher {
    pub fn empty() -> Self {
        Self {
            files: Vec::new(),
            whole_anchors: HashMap::new(),
            slice_anchors: HashMap::new(),
        }
    }

    /// Build a live `WorkspaceMatcher` from all **verified-fresh** entries in `ShadowStore`.
    /// Re-verifies each file's live disk hash so stale or externally modified files are NEVER matched!
    pub fn from_shadow_store(store: &ShadowStore) -> Self {
        let mut files = Vec::new();
        for entry in store.entries_snapshot() {
            if entry.status != ShadowState::Fresh || entry.ikv_filename.is_empty() {
                continue;
            }
            let ikv_path = store.shadow_dir().join(&entry.ikv_filename);
            if !ikv_path.is_file() {
                continue;
            }
            let abs = store.workdir().join(&entry.rel_path);
            let Some((raw_text, _size, _mtime, cur_hash)) =
                read_indexable_file(&abs, &entry.rel_path)
            else {
                continue;
            };
            if cur_hash != entry.fnv1a_hash {
                continue;
            }
            files.push(IndexedWorkspaceFile::new(
                entry.rel_path,
                ikv_path,
                entry.tokens,
                raw_text,
            ));
        }
        Self::from_indexed_files(files)
    }

    pub fn from_indexed_files(files: Vec<IndexedWorkspaceFile>) -> Self {
        let mut whole_anchors: HashMap<u64, Vec<WholeAnchor>> = HashMap::new();
        let mut slice_anchors: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();

        for (file_idx, f) in files.iter().enumerate() {
            let db = f.doc_text.as_bytes();
            if db.len() >= WHOLE_ANCHOR_LEN {
                let h = poly_hash(&db[..WHOLE_ANCHOR_LEN]);
                whole_anchors
                    .entry(h)
                    .or_default()
                    .push(WholeAnchor { file_idx, is_doc: true });
            }
            let rb = f.raw_text.as_bytes();
            if rb.len() >= WHOLE_ANCHOR_LEN {
                let h = poly_hash(&rb[..WHOLE_ANCHOR_LEN]);
                whole_anchors.entry(h).or_default().push(WholeAnchor {
                    file_idx,
                    is_doc: false,
                });
            }
            if rb.len() >= MIN_SLICE_MATCH_BYTES {
                let mut off = 0usize;
                while off + SLICE_ANCHOR_LEN <= rb.len() {
                    let h = poly_hash(&rb[off..off + SLICE_ANCHOR_LEN]);
                    slice_anchors.entry(h).or_default().push((file_idx, off));
                    off += SLICE_BLOCK_STRIDE;
                }
            }
        }

        Self {
            files,
            whole_anchors,
            slice_anchors,
        }
    }

    #[cfg(test)]
    pub fn indexed_count(&self) -> usize {
        self.files.len()
    }

    /// Split `text` into an ordered sequence of `RawText`, `MountedIkv`, and `IkvSlice` segments
    /// in a single O(N) rolling-hash scan with guaranteed exact byte-for-byte preservation.
    pub fn match_text(&self, text: &str) -> Vec<PromptSegment> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.files.is_empty() || text.len() < MIN_WHOLE_MATCH_BYTES {
            return vec![PromptSegment::RawText(text.to_string())];
        }

        let bytes = text.as_bytes();
        let n = bytes.len();
        let use_slices = !self.slice_anchors.is_empty() && n >= SLICE_ANCHOR_LEN;

        let mut segments: Vec<PromptSegment> = Vec::new();
        let mut last_emit = 0usize;
        let mut i = 0usize;
        let mut h16 = poly_hash(&bytes[..WHOLE_ANCHOR_LEN]);
        let mut h64 = if use_slices {
            poly_hash(&bytes[..SLICE_ANCHOR_LEN])
        } else {
            0
        };

        while i + WHOLE_ANCHOR_LEN <= n {
            // 1. Check whole-file / `// === FILE: ... ===` anchor hits at `i` (on char boundary).
            let mut best_whole: Option<(usize, usize, bool)> = None; // (file_idx, match_len, is_doc)
            if text.is_char_boundary(i) {
                if let Some(cands) = self.whole_anchors.get(&h16) {
                    let rem = &bytes[i..];
                    for &anc in cands {
                        let f = &self.files[anc.file_idx];
                        let matched_len = if anc.is_doc {
                            let db = f.doc_text.as_bytes();
                            if rem.starts_with(db) {
                                Some(db.len())
                            } else {
                                // Also match `// === FILE: ... ===\n<raw_text>` without extra blank trailing `\n`
                                let trimmed = f.doc_text.trim_end_matches('\n').as_bytes();
                                let with_one_nl_len = (trimmed.len() + 1).min(db.len());
                                if with_one_nl_len >= WHOLE_ANCHOR_LEN
                                    && rem.starts_with(&db[..with_one_nl_len])
                                {
                                    Some(with_one_nl_len)
                                } else if trimmed.len() >= WHOLE_ANCHOR_LEN
                                    && rem.starts_with(trimmed)
                                {
                                    Some(trimmed.len())
                                } else {
                                    None
                                }
                            }
                        } else {
                            let rb = f.raw_text.as_bytes();
                            if rem.starts_with(rb) {
                                Some(rb.len())
                            } else {
                                let trimmed = f.raw_text.trim_end_matches('\n').as_bytes();
                                if trimmed.len() >= MIN_WHOLE_MATCH_BYTES
                                    && rem.starts_with(trimmed)
                                {
                                    Some(trimmed.len())
                                } else {
                                    None
                                }
                            }
                        };

                        if let Some(mlen) = matched_len {
                            let better = match best_whole {
                                None => true,
                                Some((_, best_len, best_doc)) => {
                                    mlen > best_len || (mlen == best_len && anc.is_doc && !best_doc)
                                }
                            };
                            if better {
                                best_whole = Some((anc.file_idx, mlen, anc.is_doc));
                            }
                        }
                    }
                }
            }

            if let Some((file_idx, mlen, is_doc)) = best_whole {
                if i > last_emit {
                    segments.push(PromptSegment::RawText(text[last_emit..i].to_string()));
                }
                let f = &self.files[file_idx];
                segments.push(PromptSegment::MountedIkv {
                    rel_path: f.rel_path.clone(),
                    ikv_path: f.ikv_path.clone(),
                    tokens: f.tokens,
                    matched_text: text[i..i + mlen].to_string(),
                    has_doc_header: is_doc,
                });
                last_emit = i + mlen;
                i = last_emit;
                if i + WHOLE_ANCHOR_LEN <= n {
                    h16 = poly_hash(&bytes[i..i + WHOLE_ANCHOR_LEN]);
                }
                if use_slices && i + SLICE_ANCHOR_LEN <= n {
                    h64 = poly_hash(&bytes[i..i + SLICE_ANCHOR_LEN]);
                }
                continue;
            }

            // 2. Check large contiguous `>= 2 KiB` slice anchor hits at `i`.
            if use_slices && i + SLICE_ANCHOR_LEN <= n {
                if let Some(cands) = self.slice_anchors.get(&h64) {
                    let mut best_slice: Option<(usize, usize, usize, usize, usize)> = None;
                    for &(file_idx, file_off) in cands {
                        let f = &self.files[file_idx];
                        let fb = f.raw_text.as_bytes();
                        if bytes[i..i + SLICE_ANCHOR_LEN] != fb[file_off..file_off + SLICE_ANCHOR_LEN]
                        {
                            continue;
                        }
                        let mut ms = i;
                        let mut fs = file_off;
                        while ms > last_emit && fs > 0 && bytes[ms - 1] == fb[fs - 1] {
                            ms -= 1;
                            fs -= 1;
                        }
                        let mut me = i + SLICE_ANCHOR_LEN;
                        let mut fe = file_off + SLICE_ANCHOR_LEN;
                        while me < n && fe < fb.len() && bytes[me] == fb[fe] {
                            me += 1;
                            fe += 1;
                        }
                        // Snap boundaries inward to UTF-8 char boundaries in both strings.
                        while ms < me && (!text.is_char_boundary(ms) || !f.raw_text.is_char_boundary(fs))
                        {
                            ms += 1;
                            fs += 1;
                        }
                        while me > ms && (!text.is_char_boundary(me) || !f.raw_text.is_char_boundary(fe))
                        {
                            me -= 1;
                            fe -= 1;
                        }
                        let span_len = me.saturating_sub(ms);
                        if span_len >= MIN_SLICE_MATCH_BYTES {
                            let better = match best_slice {
                                None => true,
                                Some((_, bms, bme, _, _)) => span_len > (bme - bms),
                            };
                            if better {
                                best_slice = Some((file_idx, ms, me, fs, fe));
                            }
                        }
                    }

                    if let Some((file_idx, ms, me, fs, fe)) = best_slice {
                        if ms > last_emit {
                            segments.push(PromptSegment::RawText(text[last_emit..ms].to_string()));
                        }
                        let f = &self.files[file_idx];
                        let trimmed_len = f.raw_text.trim_end_matches('\n').len();
                        if fs == 0 && (fe == f.raw_text.len() || fe == trimmed_len) {
                            segments.push(PromptSegment::MountedIkv {
                                rel_path: f.rel_path.clone(),
                                ikv_path: f.ikv_path.clone(),
                                tokens: f.tokens,
                                matched_text: text[ms..me].to_string(),
                                has_doc_header: false,
                            });
                        } else {
                            let est_tokens = ((f.tokens as u128 * (fe - fs) as u128)
                                / f.raw_text.len().max(1) as u128)
                                as usize;
                            segments.push(PromptSegment::IkvSlice {
                                rel_path: f.rel_path.clone(),
                                ikv_path: f.ikv_path.clone(),
                                byte_start: fs,
                                byte_end: fe,
                                file_len: f.raw_text.len(),
                                file_ends_with_nl: f.file_ends_with_nl,
                                est_tokens: est_tokens.max(1),
                                matched_text: text[ms..me].to_string(),
                            });
                        }
                        last_emit = me;
                        i = last_emit;
                        if i + WHOLE_ANCHOR_LEN <= n {
                            h16 = poly_hash(&bytes[i..i + WHOLE_ANCHOR_LEN]);
                        }
                        if use_slices && i + SLICE_ANCHOR_LEN <= n {
                            h64 = poly_hash(&bytes[i..i + SLICE_ANCHOR_LEN]);
                        }
                        continue;
                    }
                }
            }

            // Advance 1 byte with O(1) rolling hash updates.
            if i + WHOLE_ANCHOR_LEN < n {
                h16 = poly_roll(
                    h16,
                    bytes[i],
                    bytes[i + WHOLE_ANCHOR_LEN],
                    POW_WHOLE_MINUS_1,
                );
            }
            if use_slices && i + SLICE_ANCHOR_LEN < n {
                h64 = poly_roll(
                    h64,
                    bytes[i],
                    bytes[i + SLICE_ANCHOR_LEN],
                    POW_SLICE_MINUS_1,
                );
            }
            i += 1;
        }

        if last_emit < n {
            segments.push(PromptSegment::RawText(text[last_emit..].to_string()));
        }
        segments
    }
}

// =============================================================================
// Chat Prompt Plan Builder (OpenAI Messages -> Ordered Inkling Framing + Segments)
// =============================================================================

#[derive(Clone, Debug)]
enum FramedOp {
    SpecialText(String),
    RawText(String),
    MountIkv {
        ikv_path: PathBuf,
        matched_text: String,
    },
    MountSlice {
        rel_path: String,
        ikv_path: PathBuf,
        byte_start: usize,
        byte_end: usize,
        file_len: usize,
        file_ends_with_nl: bool,
        matched_text: String,
    },
}

fn build_framed_ops(req: &ChatCompletionRequest, matcher: &WorkspaceMatcher) -> Vec<FramedOp> {
    let mut ops = Vec::new();
    if let Some(tools_json) = &req.tools_declare_json {
        ops.push(FramedOp::SpecialText(format!(
            "<|message_system|>tool_declare<|content_xml|>{tools_json}<|end_message|>"
        )));
    }
    let eff_s = format_effort(req.effort);
    let mut emitted_effort = false;
    // a tool result names its call by id; the model's own form names the function
    let mut call_names: HashMap<&str, &str> = HashMap::new();
    for msg in &req.messages {
        for tc in &msg.tool_calls {
            call_names.insert(tc.id.as_str(), tc.name.as_str());
        }
    }

    for msg in &req.messages {
        let is_sys = msg.role == "system" || msg.role == "developer";
        if !is_sys && !emitted_effort {
            ops.push(FramedOp::SpecialText(format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"
            )));
            emitted_effort = true;
        }

        match msg.role.as_str() {
            "system" | "developer" => {
                ops.push(FramedOp::SpecialText(
                    "<|message_system|><|content_text|>".to_string(),
                ));
                push_matched_ops(&mut ops, matcher.match_text(&msg.content));
                ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
            }
            "user" => {
                ops.push(FramedOp::SpecialText(
                    "<|message_user|><|content_text|>".to_string(),
                ));
                push_matched_ops(&mut ops, matcher.match_text(&msg.content));
                ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
            }
            "assistant" => {
                // the turn as the model's chat template writes it: thinking (if the client sent it back), text,
                // then one message per tool call:
                // `<|message_model|>{function}<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`
                if !msg.reasoning.is_empty() {
                    ops.push(FramedOp::SpecialText(
                        "<|message_model|><|content_thinking|>".to_string(),
                    ));
                    ops.push(FramedOp::RawText(msg.reasoning.clone()));
                    ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
                }
                if !msg.content.is_empty() || (msg.tool_calls.is_empty() && msg.reasoning.is_empty()) {
                    ops.push(FramedOp::SpecialText(
                        "<|message_model|><|content_text|>".to_string(),
                    ));
                    if !msg.content.is_empty() {
                        ops.push(FramedOp::RawText(msg.content.clone()));
                    }
                    ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
                }
                for tc in &msg.tool_calls {
                    ops.push(FramedOp::SpecialText("<|message_model|>".to_string()));
                    ops.push(FramedOp::RawText(tc.name.clone()));
                    ops.push(FramedOp::SpecialText(
                        "<|content_invoke_tool_json|>".to_string(),
                    ));
                    ops.push(FramedOp::RawText(native_tool_call_payload(&tc.name, &tc.arguments)));
                    ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
                }
                ops.push(FramedOp::SpecialText(
                    "<|content_model_end_sampling|>".to_string(),
                ));
            }
            "tool" => {
                let tool_name = msg
                    .name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        msg.tool_call_id
                            .as_deref()
                            .and_then(|id| call_names.get(id).copied())
                    })
                    .unwrap_or("");
                ops.push(FramedOp::SpecialText("<|message_tool|>".to_string()));
                if !tool_name.is_empty() {
                    ops.push(FramedOp::RawText(tool_name.to_string()));
                }
                ops.push(FramedOp::SpecialText("<|content_text|>".to_string()));
                push_matched_ops(&mut ops, matcher.match_text(&msg.content));
                ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
            }
            _ => {
                ops.push(FramedOp::SpecialText(
                    "<|message_user|><|content_text|>".to_string(),
                ));
                push_matched_ops(&mut ops, matcher.match_text(&msg.content));
                ops.push(FramedOp::SpecialText("<|end_message|>".to_string()));
            }
        }
    }

    if !emitted_effort {
        ops.push(FramedOp::SpecialText(format!(
            "<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"
        )));
    }
    ops
}

fn push_matched_ops(ops: &mut Vec<FramedOp>, segs: Vec<PromptSegment>) {
    for seg in segs {
        match seg {
            PromptSegment::RawText(s) => {
                if !s.is_empty() {
                    ops.push(FramedOp::RawText(s));
                }
            }
            PromptSegment::MountedIkv {
                ikv_path,
                matched_text,
                ..
            } => {
                ops.push(FramedOp::MountIkv {
                    ikv_path,
                    matched_text,
                });
            }
            PromptSegment::IkvSlice {
                rel_path,
                ikv_path,
                byte_start,
                byte_end,
                file_len,
                file_ends_with_nl,
                matched_text,
                ..
            } => {
                ops.push(FramedOp::MountSlice {
                    rel_path,
                    ikv_path,
                    byte_start,
                    byte_end,
                    file_len,
                    file_ends_with_nl,
                    matched_text,
                });
            }
        }
    }
}

// =============================================================================
// Single-GPU Proxy Actor + HTTP/1.1 Server Loop
// =============================================================================

struct SharedProxyInfo {
    backend_label: String,
    max_ctx: usize,
    shadow: Option<Arc<Mutex<ShadowStore>>>,
    ikv_hits_total: AtomicU64,
    ikv_tokens_saved: AtomicU64,
    req_seq: AtomicU64,
    /// size of the model file (what a model list reports)
    model_bytes: u64,
}

enum ProxyStreamEvent {
    PromptReady {
        ikv_hits: usize,
        ikv_tokens_saved: usize,
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Delta {
        thinking: String,
        text: String,
    },
    Done {
        thinking: String,
        text: String,
        native_tool_calls: Vec<(String, String)>,
        finish_reason: String,
        usage: CompletionUsage,
    },
    Error(String),
}

struct ProxyJob {
    req: ChatCompletionRequest,
    reply_tx: Sender<ProxyStreamEvent>,
    /// only count the tokens of the prompt (the answer is a `Done` with `usage.prompt_tokens`)
    count_only: bool,
}

/// The tokens of a prompt as it would be read without cartridges.
fn count_prompt_tokens(tk: &Tokenizer, req: &ChatCompletionRequest) -> usize {
    build_framed_ops(req, &WorkspaceMatcher::empty())
        .iter()
        .map(|op| match op {
            FramedOp::SpecialText(s) => tk.encode(s, true).len(),
            FramedOp::RawText(s) => tk.encode(s, false).len(),
            FramedOp::MountIkv { matched_text, .. } | FramedOp::MountSlice { matched_text, .. } => {
                tk.encode(matched_text, false).len()
            }
        })
        .sum()
}

enum ProxyPrefillFirst {
    Greedy(u32),
    Logits(Vec<f32>),
    DenseEngine(u32),
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn proxy_prefill_tokens(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    pos: &mut usize,
    sparse_calibrated: &mut bool,
    // false: the pool keeps the mean of the keys it has (contexts of other conversations are stored with it)
    recalibrate: bool,
    toks: &[u32],
    logits_end: bool,
    temp: f32,
    top_p: f32,
) -> Result<Option<ProxyPrefillFirst>, String> {
    if toks.is_empty() {
        return Ok(None);
    }
    if let Some(sr) = spec_rt.as_deref_mut() {
        sr.sam.add_static_tokens(toks);
        let mut rng = now_unix_secs() ^ (*pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        if let Some(sb) = sparse.as_deref_mut() {
            let end = *pos + toks.len();
            if end + 4 >= sb.pool.cfg.max_ctx {
                return Err(format!(
                    "prompt ({end} tok) exceeds Kv256k max_ctx={}",
                    sb.pool.cfg.max_ctx
                ));
            }
            if !*sparse_calibrated {
                let bulk_len = if logits_end { toks.len() - 1 } else { toks.len() };
                let init_len = bulk_len.max(1);
                let prev_tail = eng.tail.get();
                eng.tail.set(false);
                eng.reset();
                let chunk_cap = eng.chunk.min(256);
                eng.reserve(init_len.max(64) + 64, false);
                eng.ensure_batch(init_len.min(chunk_cap));
                eng.set_tokens(0, &toks[..init_len]);
                let taps_buf = eng.gpu.buffer(4 * chunk_cap * E * 2);
                sr.dspark.reset();
                let mut p0 = 0usize;
                while p0 < init_len {
                    let t = (init_len - p0).min(chunk_cap);
                    let cb = eng.gpu.cmd();
                    eng.encode_prefill_with_taps(&cb, p0, t, false, false, Some((&taps_buf, t)));
                    cb.commit();
                    cb.waitUntilCompleted();
                    sr.dspark.ingest_context_kv(eng, &taps_buf, t, 0, t, p0, false);
                    p0 += t;
                }
                eng.release_batch();
                eng.tail.set(prev_tail);
                if recalibrate {
                    sb.pool.calibrate_dc_mean_from_engine(init_len);
                }
                sb.pool.load_session_from_engine(&mut sb.sess, init_len, 0)?;
                eng.shrink_kv();
                *sparse_calibrated = true;
                *pos = sb.sess.pos;

                let pt = sb.pool.cfg.page_toks;
                let max_pinned = sparse_max_pinned(&sb.pool);
                sb.sess
                    .pin_pos_range_capped(0, (2 * pt).min(init_len), pt, max_pinned);

                if logits_end {
                    let last_t = toks[toks.len() - 1];
                    let f = sparse_prefill_with_dspark(eng, sb, sr, &[last_t], true, temp, top_p, &mut rng)?;
                    *pos = sb.sess.pos;
                    sr.sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
                    return Ok(f.map(ProxyPrefillFirst::Greedy));
                }
                return Ok(None);
            }
            let f = sparse_prefill_with_dspark(eng, sb, sr, toks, logits_end, temp, top_p, &mut rng)?;
            *pos = sb.sess.pos;
            if logits_end {
                sr.sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
            }
            return Ok(f.map(ProxyPrefillFirst::Greedy));
        }

        // Dense FP16 + DSpark path
        let end = *pos + toks.len();
        if end + 4 >= eng.max_ctx {
            return Err(format!(
                "prompt ({end} tok) exceeds dense max_ctx={}",
                eng.max_ctx
            ));
        }
        let f = dspark::prefill_dense_append_with_dspark(
            eng,
            &mut sr.dspark,
            *pos,
            toks,
            logits_end,
            temp,
            top_p,
            crate::harness::INKLING_DEFAULT_TOP_K,
            &mut rng,
        );
        *pos = end;
        if logits_end {
            sr.sam.prime_cursors(&toks[toks.len().saturating_sub(32)..]);
        }
        return Ok(f.map(ProxyPrefillFirst::Greedy));
    }
    if let Some(sb) = sparse.as_deref_mut() {
        let end = *pos + toks.len();
        if end + 4 >= sb.pool.cfg.max_ctx {
            return Err(format!(
                "prompt ({end} tok) exceeds Kv256k max_ctx={}",
                sb.pool.cfg.max_ctx
            ));
        }
        if !*sparse_calibrated {
            // Fast batched prefill on transient `eng` scratch to calibrate `K_DC_MEAN` & load!
            let bulk_len = if logits_end { toks.len() - 1 } else { toks.len() };
            let init_len = bulk_len.max(1);
            let prev_tail = eng.tail.get();
            eng.tail.set(false);
            eng.reset();
            eng.reserve(init_len.max(64) + 64, false);
            eng.ensure_batch(init_len.min(eng.chunk));
            eng.set_tokens(0, &toks[..init_len]);
            let mut p0 = 0usize;
            while p0 < init_len {
                let t = (init_len - p0).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill(&cb, p0, t, false, false);
                cb.commit();
                cb.waitUntilCompleted();
                p0 += t;
            }
            eng.release_batch();
            eng.tail.set(prev_tail);
            if recalibrate {
                sb.pool.calibrate_dc_mean_from_engine(init_len);
            }
            sb.pool.load_session_from_engine(&mut sb.sess, init_len, 0)?;
            eng.shrink_kv();
            *sparse_calibrated = true;
            *pos = sb.sess.pos;

            let pt = sb.pool.cfg.page_toks;
            let max_pinned = sparse_max_pinned(&sb.pool);
            sb.sess
                .pin_pos_range_capped(0, (2 * pt).min(init_len), pt, max_pinned);

            if logits_end {
                if toks.len() == 1 {
                    // Single-token prompt already loaded into session; need logits for it.
                    let last_t = toks[0];
                    if temp <= 0.0 {
                        let pred = sb.pool.step_one(&mut sb.sess, last_t, true)?;
                        *pos = sb.sess.pos;
                        return Ok(Some(ProxyPrefillFirst::Greedy(pred)));
                    } else {
                        sb.sess.next_tok = last_t;
                        let lg = sb.pool.step_single_logits(&mut sb.sess)?;
                        *pos = sb.sess.pos;
                        return Ok(Some(ProxyPrefillFirst::Logits(lg)));
                    }
                } else {
                    let last_t = toks[toks.len() - 1];
                    if temp <= 0.0 {
                        let pred = sb.pool.step_one(&mut sb.sess, last_t, true)?;
                        *pos = sb.sess.pos;
                        return Ok(Some(ProxyPrefillFirst::Greedy(pred)));
                    } else {
                        sb.sess.next_tok = last_t;
                        let lg = sb.pool.step_single_logits(&mut sb.sess)?;
                        *pos = sb.sess.pos;
                        return Ok(Some(ProxyPrefillFirst::Logits(lg)));
                    }
                }
            }
            return Ok(None);
        }

        let bulk_len = if logits_end { toks.len() - 1 } else { toks.len() };
        if bulk_len > 0 {
            if bulk_len >= 16 && sb.pool.cfg.chunk_cap >= 64 {
                sb.pool
                    .prefill_append_chunked(&mut sb.sess, &toks[..bulk_len], sb.pool.cfg.chunk_cap)?;
            } else {
                for &t in &toks[..bulk_len] {
                    sb.pool.step_one(&mut sb.sess, t, false)?;
                }
            }
        }
        let mut out_first = None;
        if logits_end {
            let last_t = toks[toks.len() - 1];
            if temp <= 0.0 {
                let pred = sb.pool.step_one(&mut sb.sess, last_t, true)?;
                out_first = Some(ProxyPrefillFirst::Greedy(pred));
            } else {
                sb.sess.next_tok = last_t;
                let lg = sb.pool.step_single_logits(&mut sb.sess)?;
                out_first = Some(ProxyPrefillFirst::Logits(lg));
            }
        }
        *pos = sb.sess.pos;
        return Ok(out_first);
    }

    // Dense FP16 path
    let end = *pos + toks.len();
    if end + 4 >= eng.max_ctx {
        return Err(format!(
            "prompt ({end} tok) exceeds dense max_ctx={}",
            eng.max_ctx
        ));
    }
    eng.reserve(end + 64, true);
    eng.set_tokens(*pos, toks);
    let need_argmax = logits_end && temp <= 0.0;
    if toks.len() == 1 {
        eng.step(*pos, logits_end, need_argmax).waitUntilCompleted();
    } else {
        eng.ensure_batch(toks.len().min(eng.chunk));
        let mut p0 = *pos;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            let at_end = p0 + t == end;
            eng.encode_prefill(&cb, p0, t, logits_end && at_end, need_argmax && at_end);
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        if let Some(cb) = last {
            cb.waitUntilCompleted();
        }
    }
    *pos = end;
    if logits_end {
        Ok(Some(ProxyPrefillFirst::DenseEngine(eng.token_at(end))))
    } else {
        Ok(None)
    }
}

// =============================================================================
// The prompt as steps, and the context a request leaves for the next one
// =============================================================================

/// A cartridge, or a range of one, as a step of a prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MountKey {
    path: PathBuf,
    file_len: u64,
    whole: bool,
    t_start: usize,
    t_end: usize,
    load_eof: bool,
}

struct PlanMount {
    cart: MountedIkv,
    key: MountKey,
    /// the tokens of a mounted range (the drafter's index reads them; they are prefilled if the mount fails).
    /// None for a whole cartridge: its tokens are read from the file when they are needed.
    range_toks: Option<Vec<u32>>,
    /// what a whole cartridge stands for, prefilled if the mount fails
    matched_text: String,
}

/// One step of putting a prompt into the context. The last step of a plan is always `Toks`.
enum PlanStep {
    Toks(Vec<u32>),
    Mount(Box<PlanMount>),
}

/// A step as it was carried out (runs of tokens that follow each other are one step).
#[derive(Clone, Debug, PartialEq, Eq)]
enum DoneStep {
    Toks(Vec<u32>),
    Mount(MountKey),
}

fn push_done_toks(done: &mut Vec<DoneStep>, toks: &[u32]) {
    if toks.is_empty() {
        return;
    }
    if let Some(DoneStep::Toks(last)) = done.last_mut() {
        last.extend_from_slice(toks);
    } else {
        done.push(DoneStep::Toks(toks.to_vec()));
    }
}

/// (`DualSamDrafter::add_static_tokens` puts the sentinel u32::MAX between the runs it is given)
fn push_static_run(all: &mut Vec<u32>, toks: &[u32]) {
    if toks.is_empty() {
        return;
    }
    if !all.is_empty() {
        all.push(u32::MAX);
    }
    all.extend_from_slice(toks);
}

/// Turn the framed prompt into steps. Text that a cartridge covers becomes a mount where the cartridge opens and
/// the range maps to its tokens; everything else is tokens. Nothing is put into the context here.
fn plan_prompt(eng: &Engine, tk: &Tokenizer, ops: Vec<FramedOp>) -> Vec<PlanStep> {
    let mut steps: Vec<PlanStep> = Vec::new();
    let mut pending: Vec<u32> = Vec::new();
    fn flush(steps: &mut Vec<PlanStep>, pending: &mut Vec<u32>) {
        if !pending.is_empty() {
            steps.push(PlanStep::Toks(std::mem::take(pending)));
        }
    }
    for op in ops {
        match op {
            FramedOp::SpecialText(s) => pending.extend(tk.encode(&s, true)),
            FramedOp::RawText(s) => pending.extend(tk.encode(&s, false)),
            FramedOp::MountIkv {
                ikv_path,
                matched_text,
            } => {
                let p_str = ikv_path.to_string_lossy().to_string();
                let open_res = MountedIkv::open(&p_str)
                    .and_then(|c| c.validate_for_engine(eng).map(|()| c));
                let Ok(cart) = open_res else {
                    pending.extend(tk.encode(&matched_text, false));
                    continue;
                };
                flush(&mut steps, &mut pending);
                let key = MountKey {
                    file_len: std::fs::metadata(&ikv_path).map(|m| m.len()).unwrap_or(0),
                    path: ikv_path,
                    whole: true,
                    t_start: 0,
                    t_end: cart.n_tokens(),
                    load_eof: true,
                };
                steps.push(PlanStep::Mount(Box::new(PlanMount {
                    cart,
                    key,
                    range_toks: None,
                    matched_text,
                })));
            }
            FramedOp::MountSlice {
                rel_path,
                ikv_path,
                byte_start,
                byte_end,
                file_len,
                file_ends_with_nl,
                matched_text,
            } => {
                let p_str = ikv_path.to_string_lossy().to_string();
                let mapped = (|| -> Option<(MountedIkv, Vec<u32>, usize, usize, Vec<u32>, Vec<u32>)> {
                    let cart = MountedIkv::open(&p_str).ok()?;
                    cart.validate_for_engine(eng).ok()?;
                    let tokens = cart.read_all_tokens().ok()?;
                    let hdr_len = format!("// === FILE: {rel_path} ===\n").len();
                    let m = map_byte_span_to_tokens(
                        &tokens,
                        hdr_len + byte_start,
                        hdr_len + byte_end,
                        &matched_text,
                        |t| tk.decode_bytes(t),
                    )?;
                    if m.t_end <= m.t_start {
                        return None;
                    }
                    let lead = if m.lead_text.is_empty() {
                        Vec::new()
                    } else {
                        tk.encode(&m.lead_text, false)
                    };
                    let trail = if m.trail_text.is_empty() {
                        Vec::new()
                    } else {
                        tk.encode(&m.trail_text, false)
                    };
                    Some((cart, tokens, m.t_start, m.t_end, lead, trail))
                })();

                let Some((cart, tokens, t_start, mut t_end, lead_toks, mut trail_toks)) = mapped
                else {
                    pending.extend(tk.encode(&matched_text, false));
                    continue;
                };

                if byte_end == file_len
                    && file_ends_with_nl
                    && t_end < cart.n_tokens()
                    && cart.n_tokens() - t_end <= 2
                    && tokens[t_end..cart.n_tokens()]
                        .iter()
                        .all(|&t| tk.decode_bytes(t).iter().all(|&b| b == b'\n'))
                    && trail_toks
                        .iter()
                        .all(|&t| tk.decode_bytes(t).iter().all(|&b| b == b'\n'))
                {
                    t_end = cart.n_tokens();
                    trail_toks.clear();
                }

                let s_len = t_end - t_start;
                let slice_plan: Option<(usize, bool)> = if t_end == cart.n_tokens() && s_len >= EXT {
                    Some((t_end, true))
                } else if s_len > EXT + 128 {
                    Some((t_end - EXT, false))
                } else {
                    None
                };

                pending.extend_from_slice(&lead_toks);
                if let Some((stitch_end, load_eof)) = slice_plan {
                    flush(&mut steps, &mut pending);
                    let key = MountKey {
                        file_len: std::fs::metadata(&ikv_path).map(|m| m.len()).unwrap_or(0),
                        path: ikv_path,
                        whole: false,
                        t_start,
                        t_end: stitch_end,
                        load_eof,
                    };
                    steps.push(PlanStep::Mount(Box::new(PlanMount {
                        cart,
                        key,
                        range_toks: Some(tokens[t_start..stitch_end].to_vec()),
                        matched_text: String::new(),
                    })));
                    pending.extend_from_slice(&tokens[stitch_end..t_end]);
                } else {
                    pending.extend_from_slice(&tokens[t_start..t_end]);
                }
                pending.extend_from_slice(&trail_toks);
            }
        }
    }
    if pending.is_empty() {
        pending.extend(tk.encode("<|message_model|>", true));
    }
    flush(&mut steps, &mut pending);
    steps
}

/// Does `plan` begin with everything in `done` (the steps the kept context consists of)? Then the answer is where
/// the plan goes on: (index of the first step with something left, tokens of that step already in the context).
/// The last entry of `done` may be the beginning of a longer run of tokens; every other entry must match a whole
/// step. None also when nothing would be left to do (the kept context never includes a prompt's last token).
fn match_warm(plan: &[PlanStep], done: &[DoneStep]) -> Option<(usize, usize)> {
    match_warm_why(plan, done).ok()
}

/// `match_warm` with the reason when the plan does not begin with the kept context (INK_SERVE_DEBUG prints it).
fn match_warm_why(plan: &[PlanStep], done: &[DoneStep]) -> Result<(usize, usize), String> {
    let mut pi = 0usize;
    let mut at = 0usize; // tokens of the kept context before step `di`
    for (di, d) in done.iter().enumerate() {
        let last = di + 1 == done.len();
        let Some(p) = plan.get(pi) else {
            return Err(format!("the prompt ends after {at} tokens, the kept context goes on"));
        };
        match (d, p) {
            (DoneStep::Mount(k), PlanStep::Mount(m)) if *k == m.key => {
                at += k.t_end - k.t_start;
                pi += 1;
            }
            (DoneStep::Toks(dt), PlanStep::Toks(pt)) => {
                if dt == pt {
                    at += dt.len();
                    pi += 1;
                } else if last && pt.len() > dt.len() && pt[..dt.len()] == dt[..] {
                    return Ok((pi, dt.len()));
                } else {
                    let same = dt.iter().zip(pt.iter()).take_while(|(a, b)| a == b).count();
                    return Err(format!(
                        "the tokens differ {} tokens in (step {di}: kept run of {}, prompt run of {}{})",
                        at + same,
                        dt.len(),
                        pt.len(),
                        if same == dt.len().min(pt.len()) && !last { "; the run ends at a different place" } else { "" }
                    ));
                }
            }
            (DoneStep::Mount(_), PlanStep::Toks(_)) => return Err(format!("after {at} tokens the kept context has a cartridge, the prompt has text")),
            (DoneStep::Toks(_), PlanStep::Mount(_)) => return Err(format!("after {at} tokens the kept context has text, the prompt has a cartridge")),
            (DoneStep::Mount(_), PlanStep::Mount(_)) => return Err(format!("after {at} tokens: a different cartridge or range")),
        }
    }
    if pi < plan.len() {
        Ok((pi, 0))
    } else {
        Err("the prompt is the kept context and nothing more".to_string())
    }
}

/// The state of the context that a request can start from: a fork of the pool's session, or the dense engine's
/// conv state and sliding-window rings (its full-attention K/V below `pos` stays in place).
enum WarmCkpt {
    Sparse(Kv256kSession),
    Dense {
        snap: (Vec<u8>, Vec<u8>),
        swa_len: usize,
        cs_len: usize,
        swa_cap: usize,
    },
}

/// What the last request left: its prompt without the last token, in the context, as a checkpoint.
/// A request whose prompt begins with these steps restores the checkpoint and reads only the rest.
struct WarmPrompt {
    done: Vec<DoneStep>,
    pos: usize,
    prompt_tokens: usize,
    static_toks: Vec<u32>,
    ckpt: WarmCkpt,
}

impl WarmPrompt {
    /// INK_SERVE_REUSE=0: every request starts from an empty context (as upstream's server does).
    fn enabled() -> bool {
        std::env::var("INK_SERVE_REUSE").map_or(true, |v| v != "0")
    }

    #[allow(clippy::too_many_arguments)]
    fn capture(
        eng: &Engine,
        sparse: Option<&mut SparseBackend<'_>>,
        sparse_calibrated: bool,
        pos: usize,
        done: &[DoneStep],
        static_toks: &[u32],
        prompt_tokens: usize,
        id: usize,
    ) -> Option<WarmPrompt> {
        if !Self::enabled() || pos == 0 || done.is_empty() {
            return None;
        }
        let ckpt = match sparse {
            Some(sb) => {
                if !sparse_calibrated || sb.sess.pos != pos {
                    return None;
                }
                match sb.pool.fork_session(&sb.sess, id) {
                    Ok(f) => WarmCkpt::Sparse(f),
                    Err(e) => {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| eprintln!("[serve] the context is not kept between requests: {e}"));
                        return None;
                    }
                }
            }
            None => WarmCkpt::Dense {
                snap: eng.snapshot(),
                swa_len: eng.kv_swa.borrow().length(),
                cs_len: eng.cs.length(),
                swa_cap: eng.swa_cap.get(),
            },
        };
        Some(WarmPrompt {
            done: done.to_vec(),
            pos,
            prompt_tokens,
            static_toks: static_toks.to_vec(),
            ckpt,
        })
    }

    /// The dense checkpoint is a copy of two buffers: it fits only while they have the layout they had.
    fn usable(&self, eng: &Engine, sparse: bool) -> bool {
        match &self.ckpt {
            WarmCkpt::Sparse(_) => sparse,
            WarmCkpt::Dense { swa_len, cs_len, swa_cap, .. } => {
                !sparse
                    && eng.kv_swa.borrow().length() == *swa_len
                    && eng.cs.length() == *cs_len
                    && eng.swa_cap.get() == *swa_cap
            }
        }
    }
}

/// The kept contexts, the most recently used last.
struct WarmSet {
    entries: Vec<WarmPrompt>,
}

impl WarmSet {
    fn new() -> Self {
        WarmSet { entries: Vec::new() }
    }

    /// How many conversations are kept. The pool keeps INK_SERVE_KEEP of them (default 2, at most 4): a harness
    /// sends small requests of its own between the turns of a conversation, and may run two conversations.
    /// The dense engine has one K/V buffer and keeps one.
    fn max_entries(sparse: bool) -> usize {
        if !WarmPrompt::enabled() {
            0
        } else if sparse {
            std::env::var("INK_SERVE_KEEP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).min(4)
        } else {
            1
        }
    }

    /// A prompt shorter than this (INK_SERVE_KEEP_MIN tokens, default 1024) is not kept: reading it again costs
    /// little, and keeping it would push a conversation out.
    fn keep_min() -> usize {
        std::env::var("INK_SERVE_KEEP_MIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024)
    }

    /// The kept context that covers most of `plan`: (entry, step of the plan to go on with, tokens of it done).
    fn best(&self, plan: &[PlanStep], eng: &Engine, sparse: bool) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (ei, w) in self.entries.iter().enumerate() {
            if !w.usable(eng, sparse) {
                continue;
            }
            if let Some((pi, off)) = match_warm(plan, &w.done) {
                if best.map_or(true, |(bi, _, _)| w.prompt_tokens > self.entries[bi].prompt_tokens) {
                    best = Some((ei, pi, off));
                }
            }
        }
        best
    }

    fn release(w: WarmPrompt, sparse: Option<&mut SparseBackend<'_>>) {
        if let (WarmCkpt::Sparse(mut ckpt), Some(sb)) = (w.ckpt, sparse) {
            sb.pool.reset_session(&mut ckpt);
        }
    }

    fn release_all(&mut self, mut sparse: Option<&mut SparseBackend<'_>>) {
        for w in self.entries.drain(..) {
            Self::release(w, sparse.as_deref_mut());
        }
    }

    fn store(&mut self, w: WarmPrompt, mut sparse: Option<&mut SparseBackend<'_>>) {
        let cap = Self::max_entries(sparse.is_some());
        if cap == 0 {
            Self::release(w, sparse);
            return;
        }
        while self.entries.len() >= cap {
            let old = self.entries.remove(0);
            Self::release(old, sparse.as_deref_mut());
        }
        self.entries.push(w);
    }
}

struct PromptOut {
    first: ProxyPrefillFirst,
    pos: usize,
    prefilled_tokens: usize,
    ikv_hits: usize,
    ikv_tokens_saved: usize,
    cached_tokens: usize,
}

/// Put the prompt of `req` into the context and return what the first generated token comes from.
///
/// The prompt is planned as steps first (runs of tokens and cartridge mounts). If it begins with all of a kept
/// context (a client sends the whole conversation again with every turn), that checkpoint is restored and only
/// the rest is read; otherwise the context starts empty. The last token of the prompt is a call of its own:
/// before it, the context is kept as the starting point of the next request.
#[allow(clippy::too_many_arguments)]
fn run_prompt(
    eng: &Engine,
    tk: &Tokenizer,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    warm: &mut WarmSet,
    req: &ChatCompletionRequest,
    matcher: &WorkspaceMatcher,
    temp: f32,
    top_p: f32,
    req_id: usize,
) -> Result<PromptOut, String> {
    let plan = plan_prompt(eng, tk, build_framed_ops(req, matcher));
    let n_steps = plan.len();
    let reuse = warm.best(&plan, eng, sparse.is_some());
    if reuse.is_none() && std::env::var("INK_SERVE_DEBUG").is_ok() {
        // why no kept context fits this prompt
        for (ei, w) in warm.entries.iter().enumerate() {
            if let Err(why) = match_warm_why(&plan, &w.done) {
                eprintln!("[serve] #{req_id} kept context {ei} ({} tok) not used: {why}", w.prompt_tokens);
            }
        }
    }

    let mut pos = 0usize;
    let mut sparse_calibrated = false;
    let mut prefilled_tokens = 0usize;
    let mut ikv_hits = 0usize;
    let mut ikv_tokens_saved = 0usize;
    let mut cached_tokens = 0usize;
    let mut done: Vec<DoneStep> = Vec::new();
    // what the drafter's index of the prompt holds (runs separated by u32::MAX, as the index separates them)
    let mut static_toks: Vec<u32> = Vec::new();
    let (start_idx, start_off) = reuse.map_or((0, 0), |(_, pi, off)| (pi, off));
    if let Some(sr) = spec_rt.as_deref_mut() {
        sr.reset();
    }
    // The pool has one mean of the keys for all its sessions, taken from the first tokens of a request. A kept
    // context was stored with it, so it stays as it is while one is kept.
    let mut recalibrate = false;
    match reuse {
        Some((ei, _, _)) => {
            let w = warm.entries.remove(ei);
            match w.ckpt {
                WarmCkpt::Sparse(ckpt) => {
                    let sb = sparse.as_deref_mut().ok_or("a pool checkpoint without a pool")?;
                    // the tokens the last answer generated go; the checkpoint becomes the session
                    sb.pool.reset_session(&mut sb.sess);
                    sb.sess = ckpt;
                    sparse_calibrated = true;
                    pos = sb.sess.pos;
                }
                WarmCkpt::Dense { snap, .. } => {
                    eng.restore(&snap);
                    pos = w.pos;
                }
            }
            cached_tokens = w.prompt_tokens;
            done = w.done;
            static_toks = w.static_toks;
            if let Some(sr) = spec_rt.as_deref_mut() {
                if !static_toks.is_empty() {
                    sr.sam.add_static_tokens(&static_toks);
                }
            }
        }
        None => {
            if let Some(sb) = sparse.as_deref_mut() {
                sb.pool.reset_session(&mut sb.sess);
                if warm.entries.is_empty() {
                    sb.pool.clear_dc_mean();
                    recalibrate = true;
                }
            } else {
                // the dense engine holds one context, and this prompt is written over it
                warm.entries.clear();
                eng.reset();
            }
        }
    }

    let keep_static = spec_rt.is_some();
    let mut carry: Vec<u32> = Vec::new(); // the tokens of a mount that failed: read with the next run instead
    let mut first: Option<ProxyPrefillFirst> = None;
    let mut tail: Vec<u32> = Vec::new(); // the end of the prompt, for the drafter's cursors
    macro_rules! prefill_run {
        ($toks:expr, $logits:expr) => {{
            let toks: &[u32] = $toks;
            let f = proxy_prefill_tokens(
                eng,
                sparse.as_deref_mut(),
                spec_rt.as_deref_mut(),
                &mut pos,
                &mut sparse_calibrated,
                recalibrate,
                toks,
                $logits,
                temp,
                top_p,
            )?;
            prefilled_tokens += toks.len();
            push_done_toks(&mut done, toks);
            if keep_static {
                push_static_run(&mut static_toks, toks);
            }
            let keep = tail.len().saturating_sub(64);
            tail.drain(..keep);
            tail.extend_from_slice(&toks[toks.len().saturating_sub(32)..]);
            f
        }};
    }
    for (i, step) in plan.into_iter().enumerate() {
        if i < start_idx {
            continue;
        }
        match step {
            PlanStep::Toks(mut toks) => {
                if i == start_idx && start_off > 0 {
                    toks.drain(..start_off);
                }
                if !carry.is_empty() {
                    let mut t = std::mem::take(&mut carry);
                    t.extend_from_slice(&toks);
                    toks = t;
                }
                if i + 1 < n_steps {
                    prefill_run!(&toks, false);
                    continue;
                }
                let (head, last) = toks.split_at(toks.len() - 1);
                if !head.is_empty() {
                    prefill_run!(head, false);
                }
                if pos >= WarmSet::keep_min() {
                    if let Some(w) = WarmPrompt::capture(
                        eng,
                        sparse.as_deref_mut(),
                        sparse_calibrated,
                        pos,
                        &done,
                        &static_toks,
                        cached_tokens + prefilled_tokens + ikv_tokens_saved,
                        req_id,
                    ) {
                        warm.store(w, sparse.as_deref_mut());
                    }
                }
                first = prefill_run!(last, true);
            }
            PlanStep::Mount(m) => {
                if !carry.is_empty() {
                    let t = std::mem::take(&mut carry);
                    prefill_run!(&t, false);
                }
                let PlanMount { cart, key, range_toks, matched_text } = *m;
                let cart_toks_for_sam = if spec_rt.is_some() {
                    range_toks.clone().or_else(|| cart.read_all_tokens().ok())
                } else {
                    None
                };
                // (end position, tokens mounted) or the error
                let stitch_res: Result<(usize, usize), String> = if let Some(sb) = sparse.as_deref_mut() {
                    let start_pos = sb.sess.pos;
                    let res = if key.whole {
                        stitch_ikv_into_kv256k(eng, &mut sb.pool, &mut sb.sess, &cart)
                            .map(|st| (st.end_pos, st.mounted_tokens))
                    } else {
                        stitch_ikv_slice_kv256k(eng, &mut sb.pool, &mut sb.sess, &cart, key.t_start, key.t_end, key.load_eof)
                            .map(|st| (st.end_pos, st.stitched_tokens))
                    };
                    if let Ok((end_pos, _)) = res {
                        let pt = sb.pool.cfg.page_toks;
                        let max_pinned = sparse_max_pinned(&sb.pool);
                        let pin_start = start_pos.saturating_sub(16);
                        let pin_len = (start_pos + 128).min(end_pos).saturating_sub(pin_start);
                        sb.sess
                            .pin_pos_range_capped(pin_start, pin_len, pt, max_pinned);
                    }
                    res
                } else if key.whole {
                    let n_toks = cart.n_tokens();
                    if pos + n_toks + 128 >= eng.max_ctx {
                        Err(format!(
                            "mounting {} ({n_toks} tok) exceeds ctx {}",
                            cart.header.source_name, eng.max_ctx
                        ))
                    } else {
                        eng.reserve(pos + n_toks + 64, true);
                        stitch_mounted_ikvs(eng, &[cart], pos, 0).map(|st| (st.end_pos, st.mounted_tokens))
                    }
                } else {
                    stitch_ikv_slice_dense(eng, &cart, pos, key.t_start, key.t_end, key.load_eof)
                        .map(|st| (st.end_pos, st.stitched_tokens))
                };
                match stitch_res {
                    Ok((end_pos, n_mounted)) => {
                        if let Some(sr) = spec_rt.as_deref_mut() {
                            if let Some(ref ct) = cart_toks_for_sam {
                                sr.sam.add_static_tokens(ct);
                                push_static_run(&mut static_toks, ct);
                            }
                            sr.dspark.reset();
                        }
                        pos = end_pos;
                        ikv_hits += 1;
                        ikv_tokens_saved += n_mounted;
                        done.push(DoneStep::Mount(key));
                    }
                    Err(_) => {
                        carry = match range_toks {
                            Some(t) => t,
                            None => tk.encode(&matched_text, false),
                        };
                    }
                }
            }
        }
    }
    let first = first.ok_or("empty prompt")?;
    if let Some(sr) = spec_rt.as_deref_mut() {
        // (the last call saw one token: give the cursors the end of the prompt)
        sr.sam.prime_cursors(&tail[tail.len().saturating_sub(32)..]);
    }
    Ok(PromptOut {
        first,
        pos,
        prefilled_tokens,
        ikv_hits,
        ikv_tokens_saved,
        cached_tokens,
    })
}

fn execute_proxy_request(
    eng: &Engine,
    tk: &Tokenizer,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    shared: &Arc<SharedProxyInfo>,
    warm: &mut WarmSet,
    req: ChatCompletionRequest,
    reply_tx: &Sender<ProxyStreamEvent>,
) {
    // 1. Refresh ShadowStore & build fresh sub-millisecond WorkspaceMatcher (skipped under --no-ikv)
    let matcher = match shared.shadow.as_ref().and_then(|sh| sh.lock().ok()) {
        Some(mut st) => {
            let _ = st.scan_workspace();
            WorkspaceMatcher::from_shadow_store(&st)
        }
        None => WorkspaceMatcher::empty(),
    };

    let temp = req.temperature.unwrap_or(crate::harness::INKLING_DEFAULT_TEMP);
    let top_p = req.top_p.unwrap_or(crate::harness::INKLING_DEFAULT_TOP_P);
    let t_req = Instant::now();

    // 2.-4. The prompt goes into the context (see run_prompt). If that fails while contexts of other
    // conversations are kept, the pool may be full of them: they are let go and the prompt is read once more.
    let req_id = shared.req_seq.load(Ordering::Relaxed) as usize;
    let mut res = run_prompt(eng, tk, sparse.as_deref_mut(), spec_rt.as_deref_mut(), warm, &req, &matcher, temp, top_p, req_id);
    if res.is_err() && !warm.entries.is_empty() {
        warm.release_all(sparse.as_deref_mut());
        res = run_prompt(eng, tk, sparse.as_deref_mut(), spec_rt.as_deref_mut(), warm, &req, &matcher, temp, top_p, req_id);
    }
    let PromptOut {
        first,
        mut pos,
        prefilled_tokens,
        ikv_hits,
        ikv_tokens_saved,
        cached_tokens,
    } = match res {
        Ok(o) => o,
        Err(e) => {
            let _ = reply_tx.send(ProxyStreamEvent::Error(e));
            return;
        }
    };
    let prompt_ms = t_req.elapsed().as_secs_f64() * 1e3;

    if ikv_hits > 0 {
        shared
            .ikv_hits_total
            .fetch_add(ikv_hits as u64, Ordering::Relaxed);
        shared
            .ikv_tokens_saved
            .fetch_add(ikv_tokens_saved as u64, Ordering::Relaxed);
    }

    let _ = reply_tx.send(ProxyStreamEvent::PromptReady {
        ikv_hits,
        ikv_tokens_saved,
        prompt_tokens: cached_tokens + prefilled_tokens + ikv_tokens_saved,
        cached_tokens,
    });

    // 4. Autoregressive decode loop (streams directly to SSE when `stream: true`)
    let active_max_ctx = sparse
        .as_ref()
        .map(|s| s.pool.cfg.max_ctx)
        .unwrap_or(eng.max_ctx);
    let req_max = req.max_tokens.unwrap_or(4096);
    let max_gen = req_max.min(active_max_ctx.saturating_sub(pos + 4));
    let prompt_tokens = cached_tokens + prefilled_tokens + ikv_tokens_saved;

    if max_gen == 0 {
        let _ = reply_tx.send(ProxyStreamEvent::Done {
            thinking: String::new(),
            text: String::new(),
            native_tool_calls: Vec::new(),
            finish_reason: "length".to_string(),
            usage: CompletionUsage {
                prompt_tokens,
                completion_tokens: 0,
                ikv_hits,
                ikv_tokens_saved,
                prefilled_tokens,
                cached_tokens,
            },
        });
        return;
    }

    if sparse.is_none() && spec_rt.is_none() {
        eng.release_batch();
    }

    let seed = now_unix_secs() ^ (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sampler = Sampler::new(
        temp,
        crate::harness::INKLING_DEFAULT_TOP_K,
        top_p,
        eng.softcap,
        seed,
    );
    let eos = tk.eos;
    let mut dec = StreamDecoder::new();

    let mut tok = match first {
        ProxyPrefillFirst::Greedy(t) => t,
        ProxyPrefillFirst::Logits(lg) => sampler.sample_with_softcap(&lg, eng.effective_decode_softcap()),
        ProxyPrefillFirst::DenseEngine(g) => {
            if sampler.greedy() {
                g
            } else {
                sampler.sample(eng.logits())
            }
        }
    };
    let mut n = 1usize;

    // `stop`: the answer text ends before the first stop string. Text that may be the beginning of one is held
    // back until the next tokens decide.
    let max_stop = req.stop.iter().map(|s| s.len()).max().unwrap_or(0);
    let stop_hold = std::cell::RefCell::new(String::new());
    let stopped = std::cell::Cell::new(false);
    let emit_delta = |t: u32, dec: &mut StreamDecoder| -> bool {
        if t == eos {
            return true;
        }
        let (dt, mut dx) = dec.push(tk, t);
        if max_stop > 0 && !dx.is_empty() {
            let mut hold = stop_hold.borrow_mut();
            hold.push_str(&dx);
            if let Some(cut) = req.stop.iter().filter_map(|s| hold.find(s.as_str())).min() {
                dx = hold[..cut].to_string();
                hold.clear();
                stopped.set(true);
            } else {
                let mut keep_from = hold.len().saturating_sub(max_stop - 1);
                while keep_from < hold.len() && !hold.is_char_boundary(keep_from) {
                    keep_from += 1;
                }
                dx = hold[..keep_from].to_string();
                let rest = hold[keep_from..].to_string();
                *hold = rest;
            }
        }
        let alive = if !dt.is_empty() || !dx.is_empty() {
            reply_tx
                .send(ProxyStreamEvent::Delta {
                    thinking: dt,
                    text: dx,
                })
                .is_ok()
        } else {
            true
        };
        alive && !stopped.get()
    };

    if let Some(sr) = spec_rt.as_deref_mut() {
        let mut rng = seed;
        let on_tok = |t: u32| -> bool {
            if t == eos {
                return false;
            }
            emit_delta(t, &mut dec)
        };
        let res = if let Some(sb) = sparse.as_deref_mut() {
            sb.pool.verify_moe = sr.verify_moe;
            sr.enter_decode(eng);
            let r = if sr.use_tree4 {
                let tr4 = inkling::spec::TreeSpec::width2_t4();
                dspark::generate_spec_sparse_tree(
                    &mut sb.pool,
                    &mut sb.sess,
                    &mut sr.dspark,
                    Some(&mut sr.sam),
                    tok,
                    max_gen,
                    &tr4,
                    temp,
                    top_p,
                    crate::harness::INKLING_DEFAULT_TOP_K,
                    &mut rng,
                    on_tok,
                )
            } else {
                dspark::generate_spec_sparse(
                    &mut sb.pool,
                    &mut sb.sess,
                    &mut sr.dspark,
                    Some(&mut sr.sam),
                    tok,
                    max_gen,
                    sr.spec_k,
                    temp,
                    top_p,
                    crate::harness::INKLING_DEFAULT_TOP_K,
                    &mut rng,
                    on_tok,
                )
            };
            sb.pool.verify_moe = inkling::engine::VerifyMoeOpt::exact();
            sr.leave_decode(eng);
            r
        } else {
            eng.verify_moe.set(sr.verify_moe);
            sr.enter_decode(eng);
            let r = Ok(dspark::generate_spec_dense(
                eng,
                &mut sr.dspark,
                Some(&mut sr.sam),
                pos,
                tok,
                max_gen,
                sr.spec_k,
                temp,
                top_p,
                crate::harness::INKLING_DEFAULT_TOP_K,
                &mut rng,
                on_tok,
            ));
            eng.verify_moe.set(inkling::engine::VerifyMoeOpt::exact());
            sr.leave_decode(eng);
            r
        };
        match res {
            Ok((gen, _st)) => {
                n = gen.len();
                tok = gen.last().copied().unwrap_or(tok);
            }
            Err(e) => {
                let _ = reply_tx.send(ProxyStreamEvent::Error(format!("spec decode error: {e}")));
                return;
            }
        }
    } else {
    let mut client_alive = true;
    if tok != eos {
        client_alive = emit_delta(tok, &mut dec);
    }

    let mut stop = tok == eos || !client_alive || n >= max_gen || pos + 3 >= active_max_ctx;
    while !stop {
        let next_res = if let Some(sb) = sparse.as_deref_mut() {
            let r = if sampler.greedy() {
                sb.pool.step_one(&mut sb.sess, tok, true)
            } else {
                sb.sess.next_tok = tok;
                sb.pool
                    .step_single_logits(&mut sb.sess)
                    .map(|lg| sampler.sample_with_softcap(&lg, eng.effective_decode_softcap()))
            };
            pos = sb.sess.pos;
            r
        } else {
            eng.set_tokens(pos, &[tok]);
            eng.gen_reserve(pos);
            eng.step(pos, true, sampler.greedy()).waitUntilCompleted();
            pos += 1;
            let nxt = if sampler.greedy() {
                eng.token_at(pos)
            } else {
                sampler.sample_with_softcap(eng.logits(), eng.effective_decode_softcap())
            };
            Ok(nxt)
        };

        match next_res {
            Ok(next_tok) => {
                tok = next_tok;
                n += 1;
                if tok != eos {
                    client_alive = emit_delta(tok, &mut dec);
                }
                stop = tok == eos || !client_alive || n >= max_gen || pos + 3 >= active_max_ctx;
            }
            Err(e) => {
                let _ = reply_tx.send(ProxyStreamEvent::Error(format!("decode error: {e}")));
                return;
            }
        }
    }
    }

    dec.finish();
    let mut full_text = dec.full_text.clone();
    if stopped.get() {
        if let Some(cut) = req.stop.iter().filter_map(|s| full_text.find(s.as_str())).min() {
            full_text.truncate(cut);
        }
    } else {
        let held = std::mem::take(&mut *stop_hold.borrow_mut());
        if !held.is_empty() {
            let _ = reply_tx.send(ProxyStreamEvent::Delta {
                thinking: String::new(),
                text: held,
            });
        }
    }
    let finish_reason = if !dec.native_tool_calls.is_empty() {
        "tool_calls"
    } else if stopped.get() {
        "stop"
    } else if tok != eos && n >= max_gen {
        "length"
    } else {
        "stop"
    };
    // one line per request (INK_SERVE_QUIET=1: none): where the prompt came from and what the answer cost
    if std::env::var("INK_SERVE_QUIET").is_err() {
        let gen_s = (t_req.elapsed().as_secs_f64() - prompt_ms / 1e3).max(1e-9);
        eprintln!(
            "[serve] #{req_id} prompt {prompt_tokens} tok: kept {cached_tokens}, read {prefilled_tokens}, mounted {ikv_tokens_saved} ({ikv_hits} cartridges) in {prompt_ms:.0} ms | answer {n} tok at {:.1} tok/s ({finish_reason}) | {} kept contexts",
            n as f64 / gen_s,
            warm.entries.len()
        );
    }
    let _ = reply_tx.send(ProxyStreamEvent::Done {
        thinking: dec.full_thinking.trim().to_string(),
        text: full_text.trim().to_string(),
        native_tool_calls: dec
            .native_tool_calls
            .iter()
            .map(|(hint, payload)| client_tool_call(hint, payload))
            .collect(),
        finish_reason: finish_reason.to_string(),
        usage: CompletionUsage {
            prompt_tokens,
            completion_tokens: n,
            ikv_hits,
            ikv_tokens_saved,
            prefilled_tokens,
            cached_tokens,
        },
    });
}

fn handle_http_connection(
    mut stream: TcpStream,
    shared: Arc<SharedProxyInfo>,
    job_tx: Sender<ProxyJob>,
    req_urgent: Arc<AtomicBool>,
    default_effort: f32,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let req = match parse_http_request(&mut reader) {
        Ok(r) => r,
        Err(e) => {
            let body = format_error_json(&e, "invalid_request_error");
            let _ = write_http_response(
                &mut stream,
                "400 Bad Request",
                "application/json",
                &[],
                body.as_bytes(),
            );
            return;
        }
    };

    // INK_SERVE_DUMP=dir: every request body as a file there (to see what a harness sends)
    if let Ok(dir) = std::env::var("INK_SERVE_DUMP") {
        if req.method == "POST" {
            static DUMP_SEQ: AtomicU64 = AtomicU64::new(0);
            let n = DUMP_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
            let name = req.path.trim_matches('/').replace('/', "_");
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(format!("{dir}/{n:04}-{name}.json"), &req.body);
        }
    }

    // Ollama's API and Anthropic's Messages API (src/harness/proxy/compat.rs)
    if compat::handle(&req, &mut stream, &shared, &job_tx, &req_urgent, default_effort) {
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            let _ = write_http_response(&mut stream, "204 No Content", "text/plain", &[], b"");
        }
        ("GET", "/health") => {
            let (fresh, total) = shared
                .shadow
                .as_ref()
                .and_then(|sh| sh.lock().ok())
                .map(|s| {
                    let st = s.stats();
                    (st.fresh, st.total)
                })
                .unwrap_or((0, 0));
            let body = format_health_json(
                &shared.backend_label,
                shared.max_ctx,
                fresh,
                total,
                shared.ikv_hits_total.load(Ordering::Relaxed),
                shared.ikv_tokens_saved.load(Ordering::Relaxed),
            );
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                body.as_bytes(),
            );
        }
        ("GET", "/v1/models" | "/models") => {
            let body = format_models_json(now_unix_secs());
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                body.as_bytes(),
            );
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
            let body = format_single_model_json(now_unix_secs());
            let _ = write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                body.as_bytes(),
            );
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            let body_str = match req.body_str() {
                Ok(s) => s,
                Err(e) => {
                    let err = format_error_json(&e, "invalid_request_error");
                    let _ = write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &[],
                        err.as_bytes(),
                    );
                    return;
                }
            };
            let chat_req = match parse_chat_completion_request(body_str, default_effort) {
                Ok(r) => r,
                Err(e) => {
                    let err = format_error_json(&e, "invalid_request_error");
                    let _ = write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &[],
                        err.as_bytes(),
                    );
                    return;
                }
            };

            let stream_mode = chat_req.stream;
            let include_usage = chat_req.include_usage;
            let model_resp = chat_req.model.clone();
            let seq = shared.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let created = now_unix_secs();
            let cmpl_id = format!("chatcmpl-ikv-{created}-{seq}");

            let (reply_tx, reply_rx) = mpsc::channel::<ProxyStreamEvent>();
            req_urgent.store(true, Ordering::Release);
            if job_tx
                .send(ProxyJob {
                    req: chat_req,
                    reply_tx,
                    count_only: false,
                })
                .is_err()
            {
                let err = format_error_json("inference worker unavailable", "server_error");
                let _ = write_http_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    &[],
                    err.as_bytes(),
                );
                return;
            }

            if stream_mode {
                let mut headers_sent = false;
                while let Ok(evt) = reply_rx.recv() {
                    match evt {
                        ProxyStreamEvent::PromptReady {
                            ikv_hits,
                            ikv_tokens_saved,
                            ..
                        } => {
                            if write_sse_headers(&mut stream, ikv_hits, ikv_tokens_saved).is_err() {
                                return;
                            }
                            headers_sent = true;
                            let first_chunk = format_sse_chunk_json(
                                &cmpl_id,
                                created,
                                &model_resp,
                                Some("assistant"),
                                Some(""),
                                None,
                                None,
                                None,
                            );
                            if stream
                                .write_all(format!("data: {first_chunk}\n\n").as_bytes())
                                .is_err()
                                || stream.flush().is_err()
                            {
                                return;
                            }
                        }
                        ProxyStreamEvent::Delta { thinking, text } => {
                            if !headers_sent {
                                continue;
                            }
                            let c = if text.is_empty() {
                                None
                            } else {
                                Some(text.as_str())
                            };
                            let r = if thinking.is_empty() {
                                None
                            } else {
                                Some(thinking.as_str())
                            };
                            let chunk = format_sse_chunk_json(
                                &cmpl_id,
                                created,
                                &model_resp,
                                None,
                                c,
                                r,
                                None,
                                None,
                            );
                            if stream
                                .write_all(format!("data: {chunk}\n\n").as_bytes())
                                .is_err()
                                || stream.flush().is_err()
                            {
                                return;
                            }
                        }
                        ProxyStreamEvent::Done {
                            native_tool_calls,
                            finish_reason,
                            usage,
                            ..
                        } => {
                            if !headers_sent {
                                let _ = write_sse_headers(
                                    &mut stream,
                                    usage.ikv_hits,
                                    usage.ikv_tokens_saved,
                                );
                            }
                            if !native_tool_calls.is_empty() {
                                let tc_chunk = format_sse_tool_calls_chunk_json(
                                    &cmpl_id,
                                    created,
                                    &model_resp,
                                    &native_tool_calls,
                                );
                                let _ = stream.write_all(format!("data: {tc_chunk}\n\n").as_bytes());
                            }
                            let fin_chunk = format_sse_chunk_json(
                                &cmpl_id,
                                created,
                                &model_resp,
                                None,
                                None,
                                None,
                                Some(&finish_reason),
                                Some(&usage),
                            );
                            let usage_chunk = if include_usage {
                                format!(
                                    "data: {}\n\n",
                                    format_sse_usage_chunk_json(&cmpl_id, created, &model_resp, &usage)
                                )
                            } else {
                                String::new()
                            };
                            let _ = stream.write_all(
                                format!("data: {fin_chunk}\n\n{usage_chunk}data: [DONE]\n\n").as_bytes(),
                            );
                            let _ = stream.flush();
                            return;
                        }
                        ProxyStreamEvent::Error(e) => {
                            if !headers_sent {
                                let err = format_error_json(&e, "server_error");
                                let _ = write_http_response(
                                    &mut stream,
                                    "500 Internal Server Error",
                                    "application/json",
                                    &[],
                                    err.as_bytes(),
                                );
                            } else {
                                let err = format_error_json(&e, "server_error");
                                let _ = stream
                                    .write_all(format!("data: {err}\n\ndata: [DONE]\n\n").as_bytes());
                                let _ = stream.flush();
                            }
                            return;
                        }
                    }
                }
            } else {
                while let Ok(evt) = reply_rx.recv() {
                    match evt {
                        ProxyStreamEvent::PromptReady { .. } | ProxyStreamEvent::Delta { .. } => {}
                        ProxyStreamEvent::Done {
                            thinking,
                            text,
                            native_tool_calls,
                            finish_reason,
                            usage,
                        } => {
                            let body = format_chat_completion_json(
                                &cmpl_id,
                                created,
                                &model_resp,
                                &text,
                                &thinking,
                                &native_tool_calls,
                                &finish_reason,
                                &usage,
                            );
                            let extra = vec![
                                ("x-inkling-ikv-hits", usage.ikv_hits.to_string()),
                                ("x-inkling-ikv-tokens", usage.ikv_tokens_saved.to_string()),
                            ];
                            let _ = write_http_response(
                                &mut stream,
                                "200 OK",
                                "application/json",
                                &extra,
                                body.as_bytes(),
                            );
                            return;
                        }
                        ProxyStreamEvent::Error(e) => {
                            let err = format_error_json(&e, "server_error");
                            let _ = write_http_response(
                                &mut stream,
                                "500 Internal Server Error",
                                "application/json",
                                &[],
                                err.as_bytes(),
                            );
                            return;
                        }
                    }
                }
            }
        }
        _ => {
            let err = format_error_json(
                &format!("unknown endpoint {} {}", req.method, req.path),
                "not_found_error",
            );
            let _ = write_http_response(
                &mut stream,
                "404 Not Found",
                "application/json",
                &[],
                err.as_bytes(),
            );
        }
    }
}

/// Public entry point for `inkling-ikv serve` (alias `api`).
pub fn run_serve(opts: ServeOpts) {
    let shadow_arc = if opts.no_ikv {
        eprintln!("[serve] .ikv caching & auto-stitching disabled (--no-ikv)");
        None
    } else {
        let wd_path = PathBuf::from(&opts.workdir);
        let wd_canon = match std::fs::canonicalize(&wd_path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[serve] error: cannot resolve --dir {}: {e}", opts.workdir);
                std::process::exit(1);
            }
        };
        let shadow_path = match &opts.shadow_dir {
            Some(s) if !s.trim().is_empty() => PathBuf::from(s),
            _ => wd_canon.join(".shadow-ikv"),
        };

        let mut store = match ShadowStore::open(wd_canon.clone(), shadow_path.clone()) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[serve] shadow store error: {e}");
                std::process::exit(1);
            }
        };
        let st = store.scan_workspace().unwrap_or_else(|e| {
            eprintln!("[serve] workspace scan warning: {e}");
            store.stats()
        });
        eprintln!(
            "[serve] workdir: {} ({}/{} fresh .ikv in {})",
            wd_canon.display(),
            st.fresh,
            st.total,
            shadow_path.display()
        );
        Some(Arc::new(Mutex::new(store)))
    };

    if !std::path::Path::new(&opts.model).is_file() {
        eprintln!("[serve] error: model file not found: {}", opts.model);
        std::process::exit(1);
    }

    let bind_addr = format!("{}:{}", opts.host, opts.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[serve] error: bind {bind_addr}: {e}");
            std::process::exit(1);
        }
    };

    let (job_tx, job_rx) = mpsc::channel::<ProxyJob>();
    let (ready_tx, ready_rx) = mpsc::channel::<(usize, String)>();
    let req_urgent = Arc::new(AtomicBool::new(false));
    let req_urgent_actor = Arc::clone(&req_urgent);
    let shadow_actor = shadow_arc.clone();

    let kv_format = kv_bits_to_format(opts.kv_bits);
    let worker_cfg = WorkerConfig {
        model: opts.model.clone(),
        ctx: opts.ctx,
        ctx_set: opts.ctx_set,
        kv_bits: opts.kv_bits,
        pool_bits: opts.pool_bits,
        effort: opts.effort,
        max_new: 4096,
        temp: crate::harness::INKLING_DEFAULT_TEMP,
        top_p: crate::harness::INKLING_DEFAULT_TOP_P,
        no_shadow: opts.no_shadow || opts.no_ikv,
        no_ikv: opts.no_ikv,
        sparse: opts.sparse,
        top_k_pages: opts.top_k_pages,
        no_tools: false,
        dspark_path: opts.dspark_path.clone(),
        spec_k: opts.spec_k,
        turbo: opts.turbo.clone(),
        ws_patch: opts.ws_patch.clone(),
        n_pass: opts.n_pass,
        loopcd: opts.loopcd,
        think_compress: opts.think_compress,
        think_compress_dir: opts.think_compress_dir.clone(),
        think_compress_coda: opts.think_compress_coda,
        think_exp_bias: opts.think_exp_bias,
        think_exp_bias_path: opts.think_exp_bias_path.clone(),
        system_prompt: String::new(),
    };

    let shared_slot: Arc<Mutex<Option<Arc<SharedProxyInfo>>>> = Arc::new(Mutex::new(None));
    let shared_slot_actor = Arc::clone(&shared_slot);

    // Single-GPU Actor Thread: serializes all completions + runs preemptible idle `.shadow-ikv/` packing.
    std::thread::Builder::new()
        .name("inkling-proxy-gpu".to_string())
        .spawn(move || {
            let eng_ctx = resolve_engine_ctx(worker_cfg.ctx, worker_cfg.sparse);
            if worker_cfg.sparse {
                // a GPU with memory of its own: the engine keeps what the pool needs free of experts
                crate::harness::worker::set_sparse_reserve(
                    crate::harness::worker::resolve_sparse_ctx(worker_cfg.ctx, worker_cfg.ctx_set, worker_cfg.sparse),
                    worker_cfg.pool_bits,
                );
            }
            let eng = Engine::load(&worker_cfg.model, eng_ctx);
            eng.set_loopcd(worker_cfg.loopcd);
            let tk = Tokenizer::load(&eng.g);
            let tc_tag = super::worker::apply_think_compress(
                &eng,
                &tk,
                worker_cfg.think_compress,
                worker_cfg.think_compress_dir.as_deref(),
                worker_cfg.think_compress_coda,
            );

            let (mut sparse, max_ctx, mut backend_label) = if worker_cfg.sparse {
                // (one session slot per kept conversation, and one for the session that generates)
                match init_sparse_backend_slots(&eng, &worker_cfg, WarmSet::max_entries(true) + 1) {
                    Ok((sb, ctx, lbl)) => (Some(sb), ctx, lbl),
                    Err(e) => {
                        eprintln!("[serve] Kv256k-Sparse init failed ({e}); using Dense FP16");
                        (
                            None,
                            eng.max_ctx,
                            format!("DENSE {}", fmt_tok_compact(eng.max_ctx)),
                        )
                    }
                }
            } else {
                (
                    None,
                    eng.max_ctx,
                    format!("DENSE {}", fmt_tok_compact(eng.max_ctx)),
                )
            };

            let mut spec_rt = if let Some(ref ds_path) = worker_cfg.dspark_path {
                match SpecRuntime::load(
                    &eng,
                    ds_path,
                    max_ctx,
                    worker_cfg.spec_k,
                    &worker_cfg.turbo,
                    worker_cfg.ws_patch.as_deref(),
                    worker_cfg.n_pass,
                    worker_cfg.think_exp_bias,
                    worker_cfg.think_exp_bias_path.as_deref(),
                ) {
                    Ok(sr) => {
                        backend_label.push('+');
                        backend_label.push_str(&sr.label);
                        Some(sr)
                    }
                    Err(e) => {
                        eprintln!("[serve] DSpark init failed ({e}); continuing without speculative decoding");
                        None
                    }
                }
            } else {
                None
            };
            if let Some(ref tag) = tc_tag {
                backend_label.push('+');
                backend_label.push_str(tag);
            }
            if worker_cfg.loopcd.is_enabled() {
                backend_label.push('+');
                backend_label.push_str(&worker_cfg.loopcd.tag());
            }

            let shared = Arc::new(SharedProxyInfo {
                backend_label: backend_label.clone(),
                max_ctx,
                shadow: shadow_actor.clone(),
                ikv_hits_total: AtomicU64::new(0),
                ikv_tokens_saved: AtomicU64::new(0),
                req_seq: AtomicU64::new(0),
                model_bytes: std::fs::metadata(&worker_cfg.model).map(|m| m.len()).unwrap_or(0),
            });
            if let Ok(mut slot) = shared_slot_actor.lock() {
                *slot = Some(Arc::clone(&shared));
            }
            let _ = ready_tx.send((max_ctx, backend_label));

            let mut pending_job: Option<ProxyJob> = None;
            // the context the last request left for the next one (see WarmPrompt)
            let mut warm = WarmSet::new();
            loop {
                // Priority 1: Drain incoming OpenAI requests sequentially!
                let mut handled = false;
                while let Some(job) = pending_job.take().or_else(|| job_rx.try_recv().ok()) {
                    handled = true;
                    if job.count_only {
                        let _ = job.reply_tx.send(ProxyStreamEvent::Done {
                            thinking: String::new(),
                            text: String::new(),
                            native_tool_calls: Vec::new(),
                            finish_reason: "stop".to_string(),
                            usage: CompletionUsage {
                                prompt_tokens: count_prompt_tokens(&tk, &job.req),
                                ..Default::default()
                            },
                        });
                        continue;
                    }
                    execute_proxy_request(
                        &eng,
                        &tk,
                        sparse.as_mut(),
                        spec_rt.as_mut(),
                        &shared,
                        &mut warm,
                        job.req,
                        &job.reply_tx,
                    );
                }
                if handled {
                    req_urgent_actor.store(false, Ordering::Release);
                    continue;
                }

                // Priority 2: Preemptible idle `.shadow-ikv/` compilation between requests.
                let Some(ref shadow_lock) = shadow_actor else {
                    match job_rx.recv_timeout(Duration::from_millis(80)) {
                        Ok(j) => pending_job = Some(j),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    continue;
                };
                if worker_cfg.no_shadow {
                    match job_rx.recv_timeout(Duration::from_millis(80)) {
                        Ok(j) => pending_job = Some(j),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    continue;
                }

                let next_target = shadow_lock
                    .lock()
                    .ok()
                    .and_then(|mut s| s.pop_next_compile());
                let Some(entry) = next_target else {
                    match job_rx.recv_timeout(Duration::from_millis(80)) {
                        Ok(j) => pending_job = Some(j),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    continue;
                };

                let was_stale = entry.status == ShadowState::Stale;
                let (abs_path, shadow_dir, prev_ikv_path) = shadow_lock
                    .lock()
                    .map(|s| {
                        (
                            s.workdir().join(&entry.rel_path),
                            s.shadow_dir().to_path_buf(),
                            s.previous_ikv_path(&entry.rel_path),
                        )
                    })
                    .unwrap_or_else(|_| {
                        (
                            PathBuf::from(&entry.rel_path),
                            PathBuf::from(".shadow-ikv"),
                            None,
                        )
                    });
                let Some((text, size, mtime_secs, content_hash)) =
                    read_indexable_file(&abs_path, &entry.rel_path)
                else {
                    if let Ok(mut s) = shadow_lock.lock() {
                        let _ = s.mark_deleted(&entry.rel_path);
                    }
                    continue;
                };
                let doc_text = format_file_document(&entry.rel_path, &text);
                let file_toks = tk.encode(&doc_text, false);
                if file_toks.is_empty() || file_toks.len() + 64 > eng.max_ctx {
                    if let Ok(mut s) = shadow_lock.lock() {
                        let _ = s.mark_error(
                            &entry.rel_path,
                            format!("{} tok > ctx {}", file_toks.len(), eng.max_ctx),
                        );
                    }
                    continue;
                }

                if sparse.is_none() {
                    // the dense engine holds the conversation, and packing writes over it
                    warm.entries.clear();
                }
                let ikv_filename = format!("{content_hash:016x}.ikv");
                let out_path = shadow_dir.join(&ikv_filename);
                let out_path_str = out_path.to_string_lossy().to_string();
                let t0 = Instant::now();
                let outcome = pack_tokens_to_ikv_incremental_preemptible(
                    &eng,
                    &tk,
                    prev_ikv_path.as_deref(),
                    &file_toks,
                    &entry.rel_path,
                    content_hash,
                    &out_path_str,
                    kv_format,
                    true,
                    IDLE_PACK_CHUNK_TOKS,
                    &req_urgent_actor,
                    |_, _| {},
                );
                if sparse.is_some() {
                    eng.shrink_kv();
                }
                match outcome {
                    Ok(PackOutcome::Preempted) => {
                        if let Ok(mut s) = shadow_lock.lock() {
                            s.mark_requeued(&entry.rel_path, was_stale);
                        }
                    }
                    Ok(PackOutcome::Done(m)) => {
                        if let Ok(mut s) = shadow_lock.lock() {
                            let _ = s.mark_fresh(
                                &entry.rel_path,
                                content_hash,
                                size,
                                mtime_secs,
                                ikv_filename,
                                m.n_tokens,
                                m.ikv_file_bytes,
                            );
                        }
                        eprintln!(
                            "[serve] shadow packed {} ({} tok, {:.0} ms)",
                            entry.rel_path,
                            m.n_tokens,
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Err(e) => {
                        if let Ok(mut s) = shadow_lock.lock() {
                            let _ = s.mark_error(&entry.rel_path, e);
                        }
                    }
                }
            }
        })
        .expect("spawn proxy gpu actor");

    let (max_ctx, backend_label) = match ready_rx.recv() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("[serve] GPU worker exited during startup");
            std::process::exit(1);
        }
    };
    let shared = shared_slot
        .lock()
        .ok()
        .and_then(|s| s.clone())
        .expect("shared proxy info initialized");

    eprintln!(
        "[serve] OpenAI API ready on http://{bind_addr}/v1 | model={MODEL_ID} | backend={backend_label} | ctx={max_ctx}"
    );
    eprintln!(
        "[serve] endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (OpenAI) | POST /v1/messages (Anthropic) | POST /api/chat, /api/generate, GET /api/tags (Ollama)"
    );

    for stream_res in listener.incoming() {
        let Ok(stream) = stream_res else {
            continue;
        };
        let sh = Arc::clone(&shared);
        let tx = job_tx.clone();
        let urg = Arc::clone(&req_urgent);
        let eff = opts.effort;
        std::thread::spawn(move || {
            handle_http_connection(stream, sh, tx, urg, eff);
        });
    }
}

// =============================================================================
// CPU-Only Unit Tests (ZERO GGUF Load, ZERO GPU Allocations)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_openai_request_parsing_roles_params_tools_and_errors() {
        let body = r#"{
            "model": "inkling-2-mini",
            "messages": [
                {"role": "system", "content": "You are a helpful Rust assistant."},
                {"role": "user", "content": [{"type": "text", "text": "Inspect "}, {"type": "text", "text": "main.rs"}]},
                {"role": "assistant", "content": "Calling read_file..."},
                {"role": "tool", "name": "read_file", "tool_call_id": "call_1", "content": "fn main() {}"}
            ],
            "max_tokens": 1024,
            "temperature": 0.4,
            "top_p": 0.9,
            "stream": true,
            "reasoning_effort": "medium",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                    }
                }
            ]
        }"#;
        let req = parse_chat_completion_request(body, 0.1).expect("valid OpenAI request");
        assert_eq!(req.model, "inkling-2-mini");
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(req.messages[1].content, "Inspect main.rs");
        assert_eq!(req.messages[2].role, "assistant");
        assert_eq!(req.messages[3].role, "tool");
        assert_eq!(req.messages[3].name.as_deref(), Some("read_file"));
        assert_eq!(req.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(req.max_tokens, Some(1024));
        assert!((req.temperature.unwrap() - 0.4).abs() < 1e-6);
        assert!((req.top_p.unwrap() - 0.9).abs() < 1e-6);
        assert!(req.stream);
        // "medium" is 0.7 in the model's chat template
        assert!((req.effort - 0.7).abs() < 1e-6);
        let tdecl = req.tools_declare_json.as_deref().expect("tools converted");
        let parsed_tools = parse_json(tdecl).expect("valid converted tool_declare JSON");
        match parsed_tools {
            JsonValue::Array(arr) => {
                assert_eq!(arr.len(), 1);
                assert_eq!(arr[0].get("name").and_then(|v| v.as_str()), Some("read_file"));
            }
            other => panic!("expected array, got {other:?}"),
        }

        // Numeric effort override & defaults
        let minimal = r#"{"messages":[{"role":"user","content":"hi"}],"effort":0.25}"#;
        let r2 = parse_chat_completion_request(minimal, 0.1).expect("minimal req");
        assert_eq!(r2.model, MODEL_ID);
        assert!(!r2.stream);
        assert_eq!(r2.max_tokens, None);
        assert!((r2.effort - 0.25).abs() < 1e-6);

        // Missing or empty messages -> clean error
        assert!(parse_chat_completion_request(r#"{"model":"x"}"#, 0.1).is_err());
        assert!(parse_chat_completion_request(r#"{"messages":[]}"#, 0.1).is_err());
        assert!(parse_chat_completion_request("not json", 0.1).is_err());
    }

    #[test]
    fn test_workspace_matcher_multi_file_fences_slices_stale_skip_and_zero_loss() {
        let alpha_raw = "pub fn alpha_compute(x: u64) -> u64 {\n    x.wrapping_mul(0x9E37_79B9) ^ 42\n}\n";
        let beta_raw = "pub struct BetaLedger {\n    pub epoch: u64,\n    pub quorum: usize,\n}\n";
        let mut big_file = String::new();
        for i in 0..120 {
            big_file.push_str(&format!(
                "pub fn kernel_stage_{i:03}(v: u32) -> u32 {{ v.wrapping_add({i} * 17 + 3) }}\n"
            ));
        }
        assert!(big_file.len() > 6000);

        let matcher = WorkspaceMatcher::from_indexed_files(vec![
            IndexedWorkspaceFile::new(
                "src/alpha.rs".into(),
                PathBuf::from("/tmp/alpha.ikv"),
                320,
                alpha_raw.into(),
            ),
            IndexedWorkspaceFile::new(
                "src/beta.rs".into(),
                PathBuf::from("/tmp/beta.ikv"),
                280,
                beta_raw.into(),
            ),
            IndexedWorkspaceFile::new(
                "src/big_kernel.rs".into(),
                PathBuf::from("/tmp/big_kernel.ikv"),
                2400,
                big_file.clone(),
            ),
        ]);
        assert_eq!(matcher.indexed_count(), 3);

        // 1. Prompt embedding TWO workspace files (one in markdown fence, one with // === FILE: header)
        //    plus a modified/stale snippet of alpha that MUST NOT match!
        let stale_alpha = alpha_raw.replace("42", "99");
        let prompt = format!(
            "Please compare these two files:\n```rust\n{}\n```\n\nAnd here is beta:\n// === FILE: src/beta.rs ===\n{}\nAnd an edited draft (must stay raw):\n{}\nSummarize differences.",
            alpha_raw.trim_end_matches('\n'),
            beta_raw,
            stale_alpha
        );

        let segs = matcher.match_text(&prompt);
        // Zero-loss exact reconstruction invariant!
        let reconstructed: String = segs.iter().map(|s| s.matched_text()).collect();
        assert_eq!(reconstructed, prompt, "matcher MUST preserve every single byte verbatim");

        let mounted: Vec<&str> = segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::MountedIkv { rel_path, .. } => Some(rel_path.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            mounted,
            vec!["src/alpha.rs", "src/beta.rs"],
            "expected both alpha.rs and beta.rs matched, and stale alpha skipped"
        );
        // Verify stale alpha remained inside RawText
        let raw_concat: String = segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::RawText(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert!(raw_concat.contains(&stale_alpha));
        assert!(raw_concat.contains("Summarize differences."));

        // 2. Contiguous >= 2 KiB subrange slice from big_kernel.rs embedded inside user prose!
        let slice_start = big_file.find("pub fn kernel_stage_030").unwrap();
        let slice_end = big_file.find("pub fn kernel_stage_085").unwrap();
        let slice_text = &big_file[slice_start..slice_end];
        assert!(slice_text.len() >= MIN_SLICE_MATCH_BYTES);
        let slice_prompt = format!("Look at lines 30..85:\n{slice_text}--- Any overflow bugs?");
        let slice_segs = matcher.match_text(&slice_prompt);
        let slice_recon: String = slice_segs.iter().map(|s| s.matched_text()).collect();
        assert_eq!(slice_recon, slice_prompt, "slice matching MUST preserve every byte");
        let found_slice = slice_segs.iter().find_map(|s| match s {
            PromptSegment::IkvSlice {
                rel_path,
                byte_start,
                byte_end,
                matched_text,
                ..
            } => Some((rel_path.as_str(), *byte_start, *byte_end, matched_text.as_str())),
            _ => None,
        });
        let (s_rel, s_b0, s_b1, s_txt) = found_slice.expect("slice must match src/big_kernel.rs");
        assert_eq!(s_rel, "src/big_kernel.rs");
        assert_eq!(&big_file[s_b0..s_b1], s_txt);
        assert!(s_txt.contains(slice_text));
        assert!(s_b0 <= slice_start && s_b1 >= slice_end);

        // 3. ShadowStore integration: verify stale on-disk files are excluded by from_shadow_store!
        let tmp_dir = std::env::temp_dir().join(format!("inkling_proxy_match_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let ws = tmp_dir.join("ws");
        let shadow_dir = ws.join(".shadow-ikv");
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::write(ws.join("src/live.rs"), alpha_raw).unwrap();
        let wd_canon = std::fs::canonicalize(&ws).unwrap();
        let mut store = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        store.scan_workspace().unwrap();
        let entry = store.entry("src/live.rs").unwrap().clone();
        let ikv_name = format!("{:016x}.ikv", entry.fnv1a_hash);
        std::fs::write(shadow_dir.join(&ikv_name), b"IKV1_TEST").unwrap();
        store
            .mark_fresh(
                "src/live.rs",
                entry.fnv1a_hash,
                entry.size,
                entry.mtime_secs,
                ikv_name,
                250,
                64,
            )
            .unwrap();

        // Fresh file -> indexed & matched!
        let m_fresh = WorkspaceMatcher::from_shadow_store(&store);
        assert_eq!(m_fresh.indexed_count(), 1);
        let segs_live = m_fresh.match_text(&format!("Check:\n{alpha_raw}"));
        assert!(segs_live
            .iter()
            .any(|s| matches!(s, PromptSegment::MountedIkv { rel_path, .. } if rel_path == "src/live.rs")));

        // Modify file on disk WITHOUT recompiling -> from_shadow_store MUST skip stale file!
        std::fs::write(ws.join("src/live.rs"), &stale_alpha).unwrap();
        let m_stale = WorkspaceMatcher::from_shadow_store(&store);
        assert_eq!(m_stale.indexed_count(), 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_openai_json_and_sse_chunk_serialization() {
        let usage = CompletionUsage {
            prompt_tokens: 12_500,
            completion_tokens: 64,
            ikv_hits: 2,
            ikv_tokens_saved: 12_000,
            prefilled_tokens: 500,
            cached_tokens: 0,
        };
        let resp_str = format_chat_completion_json(
            "chatcmpl-1",
            1735689600,
            MODEL_ID,
            "All clear.\nLine 2.",
            "checking \"quotes\"",
            &[],
            "stop",
            &usage,
        );
        let resp = parse_json(&resp_str).expect("valid non-streaming completion JSON");
        assert_eq!(resp.get("id").and_then(|v| v.as_str()), Some("chatcmpl-1"));
        assert_eq!(
            resp.get("object").and_then(|v| v.as_str()),
            Some("chat.completion")
        );
        assert_eq!(
            resp.get("usage")
                .and_then(|u| u.get("total_tokens"))
                .and_then(|v| v.as_usize()),
            Some(12_564)
        );
        assert_eq!(
            resp.get("usage")
                .and_then(|u| u.get("ikv_tokens_saved"))
                .and_then(|v| v.as_usize()),
            Some(12_000)
        );

        let sse_delta = format_sse_chunk_json(
            "chatcmpl-1",
            1735689600,
            MODEL_ID,
            None,
            Some("hello \"world\""),
            None,
            None,
            None,
        );
        let parsed_delta = parse_json(&sse_delta).expect("valid SSE delta JSON");
        assert_eq!(
            parsed_delta.get("object").and_then(|v| v.as_str()),
            Some("chat.completion.chunk")
        );

        let sse_fin = format_sse_chunk_json(
            "chatcmpl-1",
            1735689600,
            MODEL_ID,
            None,
            None,
            None,
            Some("stop"),
            Some(&usage),
        );
        let parsed_fin = parse_json(&sse_fin).expect("valid SSE final JSON");
        assert_eq!(
            parsed_fin
                .get("usage")
                .and_then(|u| u.get("ikv_hits"))
                .and_then(|v| v.as_usize()),
            Some(2)
        );

        let health = format_health_json("SPARSE 256.0K", 262_144, 10, 12, 7, 50_000);
        let parsed_health = parse_json(&health).expect("valid health JSON");
        assert_eq!(
            parsed_health.get("ctx").and_then(|v| v.as_usize()),
            Some(262_144)
        );
        assert_eq!(
            parsed_health
                .get("ikv_tokens_saved")
                .and_then(|v| v.as_usize()),
            Some(50_000)
        );

        let models = format_models_json(1735689600);
        let parsed_models = parse_json(&models).expect("valid models JSON");
        assert_eq!(
            parsed_models.get("object").and_then(|v| v.as_str()),
            Some("list")
        );
    }

    #[test]
    fn test_http_request_parsing_health_models_and_chat_completions() {
        // 1. GET /health?verbose=1
        let raw_get = b"GET /health?verbose=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n";
        let req_get = parse_http_request(&mut Cursor::new(&raw_get[..])).expect("parse GET /health");
        assert_eq!(req_get.method, "GET");
        assert_eq!(req_get.path, "/health");
        assert!(req_get.body.is_empty());

        // 2. GET /v1/models
        let raw_models = b"GET /v1/models HTTP/1.1\r\nHost: localhost:8080\r\n\r\n";
        let req_m = parse_http_request(&mut Cursor::new(&raw_models[..])).expect("parse GET /v1/models");
        assert_eq!(req_m.method, "GET");
        assert_eq!(req_m.path, "/v1/models");

        // 3. POST /v1/chat/completions with Content-Length
        let json_body = r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
        let raw_post = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            json_body.len(),
            json_body
        );
        let req_p =
            parse_http_request(&mut Cursor::new(raw_post.as_bytes())).expect("parse POST chat");
        assert_eq!(req_p.method, "POST");
        assert_eq!(req_p.path, "/v1/chat/completions");
        assert_eq!(req_p.body_str().unwrap(), json_body);
        let parsed = parse_chat_completion_request(req_p.body_str().unwrap(), 0.1).unwrap();
        assert_eq!(parsed.messages[0].content, "hi");

        // 4. Chunked transfer-encoding POST
        let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"a\":\r\n2\r\n1}\r\n0\r\n\r\n";
        let req_c = parse_http_request(&mut Cursor::new(&chunked[..])).expect("parse chunked");
        assert_eq!(req_c.body_str().unwrap(), "{\"a\":1}");

        // 5. Response + SSE header formatting
        let mut resp_buf = Vec::new();
        write_http_response(
            &mut resp_buf,
            "200 OK",
            "application/json",
            &[
                ("x-inkling-ikv-hits", "3".to_string()),
                ("x-inkling-ikv-tokens", "18400".to_string()),
            ],
            b"{\"ok\":true}",
        )
        .unwrap();
        let resp_txt = String::from_utf8(resp_buf).unwrap();
        assert!(resp_txt.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp_txt.contains("x-inkling-ikv-hits: 3\r\n"));
        assert!(resp_txt.contains("x-inkling-ikv-tokens: 18400\r\n"));
        assert!(resp_txt.ends_with("\r\n\r\n{\"ok\":true}"));

        let mut sse_buf = Vec::new();
        write_sse_headers(&mut sse_buf, 1, 4096).unwrap();
        let sse_txt = String::from_utf8(sse_buf).unwrap();
        assert!(sse_txt.contains("Content-Type: text/event-stream\r\n"));
        assert!(sse_txt.contains("x-inkling-ikv-hits: 1\r\n"));
        assert!(sse_txt.contains("x-inkling-ikv-tokens: 4096\r\n"));
    }
}
