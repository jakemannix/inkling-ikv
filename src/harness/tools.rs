//! Zero-dependency JSON parser, `<tool_call>` extractor, agent system prompt, and CPU-side
//! workspace tool implementations (`list_files`, `search_files`, `read_file`, `edit_file`,
//! `write_file`, `delete_file`, `run_command`).

use crate::harness::permissions::ToolAction;
use crate::harness::sandbox::{wrap_shell_command, SandboxConfig};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const MAX_READ_BYTES: usize = 64 * 1024;
const MAX_LIST_ENTRIES: usize = 250;
const MAX_SEARCH_MATCHES: usize = 80;
const MAX_CMD_OUTPUT_BYTES: usize = 16 * 1024;

// =============================================================================
// Minimal Zero-Dependency JSON Parser
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            JsonValue::Number(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize),
            JsonValue::String(s) => s.trim().parse::<usize>().ok(),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    pub fn get_str_any(&self, keys: &[&str]) -> Option<String> {
        for &k in keys {
            if let Some(s) = self.get(k).and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
        }
        None
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| "unexpected EOF in JSON".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected JSON char '{}' at byte {}",
                other as char, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{s}'"))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX".to_string())?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape \\u{s}"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    let cp = 0x10000
                                        + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(u1 as u32) {
                            out.push(ch);
                        }
                    }
                    other => {
                        out.push('\\');
                        out.push(other as char);
                    }
                }
            } else {
                // Decode valid UTF-8 character directly from the underlying slice
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(JsonValue::Array(items));
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{key}' at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(JsonValue::Object(pairs));
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonValue, String> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes in JSON at offset {}", p.pos));
    }
    Ok(val)
}

// =============================================================================
// Tool Call Schema & Extraction
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedToolCall {
    ListFiles {
        path: String,
        max_depth: usize,
    },
    SearchFiles {
        path: String,
        pattern: String,
    },
    ReadFile {
        path: String,
        start_line: Option<usize>,
        end_line: Option<usize>,
    },
    EditFile {
        path: String,
        old_str: String,
        new_str: String,
        replace_all: bool,
    },
    WriteFile {
        path: String,
        content: String,
    },
    DeleteFile {
        path: String,
    },
    RunCommand {
        command: String,
    },
}

impl ParsedToolCall {
    pub fn tool_name(&self) -> &'static str {
        match self {
            ParsedToolCall::ListFiles { .. } => "list_files",
            ParsedToolCall::SearchFiles { .. } => "search_files",
            ParsedToolCall::ReadFile { .. } => "read_file",
            ParsedToolCall::EditFile { .. } => "edit_file",
            ParsedToolCall::WriteFile { .. } => "write_file",
            ParsedToolCall::DeleteFile { .. } => "delete_file",
            ParsedToolCall::RunCommand { .. } => "run_command",
        }
    }

    pub fn to_permission_action(&self) -> ToolAction {
        match self {
            ParsedToolCall::ListFiles { path, .. } => ToolAction::ListFiles { path: path.clone() },
            ParsedToolCall::SearchFiles { path, pattern } => ToolAction::SearchFiles {
                path: path.clone(),
                pattern: pattern.clone(),
            },
            ParsedToolCall::ReadFile { path, .. } => ToolAction::ReadFile { path: path.clone() },
            ParsedToolCall::EditFile {
                path,
                old_str,
                new_str,
                ..
            } => ToolAction::EditFile {
                path: path.clone(),
                old_len: old_str.len(),
                new_len: new_str.len(),
            },
            ParsedToolCall::WriteFile { path, content } => ToolAction::WriteFile {
                path: path.clone(),
                bytes: content.len(),
            },
            ParsedToolCall::DeleteFile { path } => ToolAction::DeleteFile { path: path.clone() },
            ParsedToolCall::RunCommand { command } => ToolAction::RunCommand {
                command: command.clone(),
            },
        }
    }
}

fn parse_tool_json_with_hint(
    raw_block: &str,
    hint_name: Option<&str>,
) -> Result<ParsedToolCall, String> {
    let mut trimmed = raw_block.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        trimmed = rest.trim();
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        trimmed = rest.trim();
    }
    if let Some(rest) = trimmed.strip_suffix("```") {
        trimmed = rest.trim();
    }

    let val = parse_json(trimmed)?;
    let tool = val
        .get_str_any(&["tool", "name"])
        .or_else(|| {
            hint_name
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| "tool_call JSON missing \"name\"/\"tool\" field".to_string())?;

    // Native Inkling tool calls wrap parameters in `{"name":"...","args":{...}}`.
    // Also tolerate `"arguments"` (object or stringified JSON) and flat top-level keys!
    let parsed_str_args: Option<JsonValue> = match val.get("args").or_else(|| val.get("arguments")) {
        Some(JsonValue::String(s)) => parse_json(s.trim()).ok(),
        _ => None,
    };
    let params: &JsonValue = match val.get("args").or_else(|| val.get("arguments")) {
        Some(obj @ JsonValue::Object(_)) => obj,
        _ => parsed_str_args.as_ref().unwrap_or(&val),
    };

    let get_str = |keys: &[&str]| -> Option<String> {
        params.get_str_any(keys).or_else(|| val.get_str_any(keys))
    };
    let get_usize = |key: &str| -> Option<usize> {
        params
            .get(key)
            .and_then(|v| v.as_usize())
            .or_else(|| val.get(key).and_then(|v| v.as_usize()))
    };
    let get_bool = |key: &str| -> Option<bool> {
        params
            .get(key)
            .and_then(|v| v.as_bool())
            .or_else(|| val.get(key).and_then(|v| v.as_bool()))
    };

    match tool.as_str() {
        "list_files" => {
            let path = get_str(&["path", "dir"]).unwrap_or_else(|| ".".to_string());
            let max_depth = get_usize("max_depth").unwrap_or(6);
            Ok(ParsedToolCall::ListFiles { path, max_depth })
        }
        "search_files" => {
            let path = get_str(&["path", "dir"]).unwrap_or_else(|| ".".to_string());
            let pattern = get_str(&["pattern", "query", "text"])
                .ok_or_else(|| "search_files requires \"pattern\"".to_string())?;
            Ok(ParsedToolCall::SearchFiles { path, pattern })
        }
        "read_file" => {
            let path = get_str(&["path", "file"])
                .ok_or_else(|| "read_file requires \"path\"".to_string())?;
            let start_line = get_usize("start_line");
            let end_line = get_usize("end_line");
            Ok(ParsedToolCall::ReadFile {
                path,
                start_line,
                end_line,
            })
        }
        "edit_file" => {
            let path = get_str(&["path", "file"])
                .ok_or_else(|| "edit_file requires \"path\"".to_string())?;
            let old_str = get_str(&["old_str", "old_text", "target", "find"])
                .ok_or_else(|| "edit_file requires \"old_str\"".to_string())?;
            let new_str = get_str(&["new_str", "new_text", "replacement", "replace"])
                .ok_or_else(|| "edit_file requires \"new_str\"".to_string())?;
            let replace_all = get_bool("replace_all").unwrap_or(false);
            Ok(ParsedToolCall::EditFile {
                path,
                old_str,
                new_str,
                replace_all,
            })
        }
        "write_file" => {
            let path = get_str(&["path", "file"])
                .ok_or_else(|| "write_file requires \"path\"".to_string())?;
            let content = get_str(&["content", "text"])
                .ok_or_else(|| "write_file requires \"content\"".to_string())?;
            Ok(ParsedToolCall::WriteFile { path, content })
        }
        "delete_file" => {
            let path = get_str(&["path", "file"])
                .ok_or_else(|| "delete_file requires \"path\"".to_string())?;
            Ok(ParsedToolCall::DeleteFile { path })
        }
        "run_command" => {
            let command = get_str(&["command", "cmd"])
                .ok_or_else(|| "run_command requires \"command\"".to_string())?;
            Ok(ParsedToolCall::RunCommand { command })
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn parse_tool_json_object(raw_block: &str) -> Result<ParsedToolCall, String> {
    parse_tool_json_with_hint(raw_block, None)
}

/// Parse an Inkling-native `<|message_model|>{hint_name}<|content_invoke_tool_json|>{raw_payload}` call.
pub fn parse_native_tool_call(
    hint_name: &str,
    raw_payload: &str,
) -> Result<ParsedToolCall, String> {
    let hint = if hint_name.trim().is_empty() {
        None
    } else {
        Some(hint_name.trim())
    };
    parse_tool_json_with_hint(raw_payload, hint)
}

/// Extract all `<tool_call>...</tool_call>` blocks from visible assistant text.
/// Also handles an unclosed trailing `<tool_call>{...}` if the model hit EOS right after `}`.
pub fn extract_tool_calls(text: &str) -> Vec<Result<ParsedToolCall, String>> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut results = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(OPEN) {
        let content_start = cursor + rel_start + OPEN.len();
        if let Some(rel_end) = text[content_start..].find(CLOSE) {
            let block = &text[content_start..content_start + rel_end];
            results.push(parse_tool_json_object(block));
            cursor = content_start + rel_end + CLOSE.len();
        } else {
            // Fallback: try parsing from first `{` to last `}` if closing tag omitted at EOF
            let tail = text[content_start..].trim();
            if let (Some(lb), Some(rb)) = (tail.find('{'), tail.rfind('}')) {
                if rb > lb {
                    results.push(parse_tool_json_object(&tail[lb..=rb]));
                } else {
                    results.push(Err("unclosed <tool_call> block".to_string()));
                }
            } else {
                results.push(Err("unclosed <tool_call> block (truncated before '}')".to_string()));
            }
            break;
        }
    }
    results
}

/// Strip `<tool_call>...</tool_call>` blocks from assistant text for cleaner prose display.
pub fn strip_tool_call_blocks(text: &str) -> String {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rel_start) = text[cursor..].find(OPEN) {
        out.push_str(&text[cursor..cursor + rel_start]);
        let content_start = cursor + rel_start + OPEN.len();
        if let Some(rel_end) = text[content_start..].find(CLOSE) {
            cursor = content_start + rel_end + CLOSE.len();
        } else {
            cursor = text.len();
            break;
        }
    }
    if cursor < text.len() {
        out.push_str(&text[cursor..]);
    }
    out.trim().to_string()
}

/// Native Inkling 2 `tool_declare` JSON payload matching `tokenizer.chat_template` byte-for-byte
/// (`<|message_system|>tool_declare<|content_xml|>{json}<|end_message|>`).
pub fn build_tool_declare_json() -> &'static str {
    concat!(
        "[",
        "{\"description\":\"Delete a file from disk (requires user approval).\",\"name\":\"delete_file\",\"parameters\":{\"properties\":{\"path\":{\"description\":\"Path to the file to delete\",\"type\":\"string\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Replace exact text in an existing file.\",\"name\":\"edit_file\",\"parameters\":{\"properties\":{\"new_str\":{\"description\":\"Replacement text\",\"type\":\"string\"},\"old_str\":{\"description\":\"Exact unique substring to replace\",\"type\":\"string\"},\"path\":{\"description\":\"Path to the file to edit\",\"type\":\"string\"},\"replace_all\":{\"description\":\"Replace all matches instead of requiring a single match\",\"type\":\"boolean\"}},\"required\":[\"new_str\",\"old_str\",\"path\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"List files and subdirectories in a directory.\",\"name\":\"list_files\",\"parameters\":{\"properties\":{\"max_depth\":{\"description\":\"Maximum recursion depth (default 6)\",\"type\":\"integer\"},\"path\":{\"description\":\"Directory path relative to workspace (default '.')\",\"type\":\"string\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Read a file (prefer whole-file reads; cached .ikv files mount in milliseconds).\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"Optional 1-based inclusive end line\",\"type\":\"integer\"},\"path\":{\"description\":\"File path to read\",\"type\":\"string\"},\"start_line\":{\"description\":\"Optional 1-based inclusive start line\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Run a shell command in the workspace (requires user approval).\",\"name\":\"run_command\",\"parameters\":{\"properties\":{\"command\":{\"description\":\"Shell command to execute\",\"type\":\"string\"}},\"required\":[\"command\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Search files for a text pattern (supports '|' alternation like 'foo|bar').\",\"name\":\"search_files\",\"parameters\":{\"properties\":{\"path\":{\"description\":\"Directory or file path to search (default '.')\",\"type\":\"string\"},\"pattern\":{\"description\":\"Substring or '|'-separated alternation pattern to find\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Create or overwrite a file with the given content.\",\"name\":\"write_file\",\"parameters\":{\"properties\":{\"content\":{\"description\":\"Full file content to write\",\"type\":\"string\"},\"path\":{\"description\":\"Path to the file to write\",\"type\":\"string\"}},\"required\":[\"content\",\"path\"],\"type\":\"object\"},\"type\":\"function\"}",
        "]"
    )
}

pub fn build_system_prompt(workdir_name: &str) -> String {
    format!(
        "You are Inkling, a precise local software engineering agent operating in workspace `{workdir_name}`.\n\
         Rules:\n\
         - Use the declared tools to inspect, create, edit, and test files in the workspace.\n\
         - Prefer `read_file` on whole files without line ranges when possible (cached .ikv files mount directly into KV memory in milliseconds).\n\
         - Use exact, unique `old_str` context in `edit_file`.\n\
         - Always wait for tool results before making claims about file contents or command output.\n\
         - When finished, reply concisely to the user."
    )
}

/// Read-only `tool_declare` JSON payload for `--notools` mode: declares ONLY `list_files` and
/// `read_file` (no search, edit, write, delete, or shell tools).
pub fn build_tool_declare_json_read_only() -> &'static str {
    concat!(
        "[",
        "{\"description\":\"List files and subdirectories in a directory.\",\"name\":\"list_files\",\"parameters\":{\"properties\":{\"max_depth\":{\"description\":\"Maximum recursion depth (default 6)\",\"type\":\"integer\"},\"path\":{\"description\":\"Directory path relative to workspace (default '.')\",\"type\":\"string\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},",
        "{\"description\":\"Read a file (prefer whole-file reads; cached .ikv files mount in milliseconds).\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"Optional 1-based inclusive end line\",\"type\":\"integer\"},\"path\":{\"description\":\"File path to read\",\"type\":\"string\"},\"start_line\":{\"description\":\"Optional 1-based inclusive start line\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"}",
        "]"
    )
}

pub fn build_system_prompt_read_only(workdir_name: &str) -> String {
    format!(
        "You are Inkling, a precise local document assistant operating in read-only mode on `{workdir_name}`.\n\
         Rules:\n\
         - Only `list_files` and `read_file` are available (no search, edit, write, delete, or shell tools).\n\
         - Prefer `read_file` on whole files without line ranges when possible (cached .ikv files mount directly into KV memory in milliseconds).\n\
         - Always wait for tool results before making claims about file contents.\n\
         - When finished, reply concisely to the user."
    )
}

// =============================================================================
// Tool Execution Implementations
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditSummary {
    pub replacements: usize,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub new_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CmdOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub combined_output: String,
    pub elapsed_ms: f64,
}

pub fn exec_list_files(root: &Path, workdir: &Path, max_depth: usize) -> Result<String, String> {
    if !root.exists() {
        return Err(format!("path does not exist: {}", root.display()));
    }
    if root.is_file() {
        let rel = root
            .strip_prefix(workdir)
            .unwrap_or(root)
            .to_string_lossy()
            .replace('\\', "/");
        return Ok(rel);
    }

    let mut lines = Vec::new();
    let mut truncated = false;
    fn walk(
        dir: &Path,
        workdir: &Path,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<String>,
        truncated: &mut bool,
    ) {
        if depth > max_depth || *truncated {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        entries.sort();
        for p in entries {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if matches!(
                name,
                ".git" | "target" | "node_modules" | ".shadow-ikv" | "__pycache__" | ".venv"
            ) {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            let rel = p
                .strip_prefix(workdir)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if out.len() >= MAX_LIST_ENTRIES {
                *truncated = true;
                return;
            }
            if meta.is_dir() && !meta.file_type().is_symlink() {
                out.push(format!("{rel}/"));
                walk(&p, workdir, depth + 1, max_depth, out, truncated);
            } else {
                out.push(rel);
            }
        }
    }
    walk(root, workdir, 0, max_depth, &mut lines, &mut truncated);
    if truncated {
        lines.push(format!("... (truncated at {MAX_LIST_ENTRIES} entries)"));
    }
    if lines.is_empty() {
        Ok("(empty directory)".to_string())
    } else {
        Ok(lines.join("\n"))
    }
}

pub fn exec_search_files(root: &Path, workdir: &Path, pattern: &str) -> Result<String, String> {
    if pattern.is_empty() {
        return Err("search_files pattern must be non-empty".to_string());
    }
    // Support literal substring matching as well as `a|b|c` (and grep-style `a\|b\|c`) alternation.
    let normalized = pattern.replace(r"\|", "|");
    let needles: Vec<&str> = normalized
        .split('|')
        .filter(|s| !s.is_empty())
        .collect();
    if needles.is_empty() {
        return Err("search_files pattern must be non-empty".to_string());
    }
    let mut matches = Vec::new();
    let mut truncated = false;

    fn search_file(
        p: &Path,
        workdir: &Path,
        needles: &[&str],
        matches: &mut Vec<String>,
        truncated: &mut bool,
    ) {
        let Ok(meta) = std::fs::metadata(p) else {
            return;
        };
        if !meta.is_file() || meta.len() > 512 * 1024 {
            return;
        }
        let Ok(bytes) = std::fs::read(p) else {
            return;
        };
        if bytes[..bytes.len().min(4096)].contains(&0) {
            return;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return;
        };
        let rel = p
            .strip_prefix(workdir)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        for (idx, line) in text.lines().enumerate() {
            if needles.iter().any(|n| line.contains(n)) {
                if matches.len() >= MAX_SEARCH_MATCHES {
                    *truncated = true;
                    return;
                }
                let trimmed = if line.len() > 200 {
                    let mut end = 200;
                    while end > 0 && !line.is_char_boundary(end) {
                        end -= 1;
                    }
                    format!("{}...", &line[..end])
                } else {
                    line.to_string()
                };
                matches.push(format!("{rel}:{}: {trimmed}", idx + 1));
            }
        }
    }

    fn walk(
        dir: &Path,
        workdir: &Path,
        needles: &[&str],
        matches: &mut Vec<String>,
        truncated: &mut bool,
    ) {
        if *truncated {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        entries.sort();
        for p in entries {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.')
                || matches!(name, "target" | "node_modules" | "dist" | "build")
            {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                walk(&p, workdir, needles, matches, truncated);
            } else if meta.is_file() {
                search_file(&p, workdir, needles, matches, truncated);
            }
        }
    }

    if root.is_file() {
        search_file(root, workdir, &needles, &mut matches, &mut truncated);
    } else if root.is_dir() {
        walk(root, workdir, &needles, &mut matches, &mut truncated);
    } else {
        return Err(format!("path does not exist: {}", root.display()));
    }

    if truncated {
        matches.push(format!("... (truncated at {MAX_SEARCH_MATCHES} matches)"));
    }
    if matches.is_empty() {
        Ok(format!("(no matches for '{pattern}')"))
    } else {
        Ok(matches.join("\n"))
    }
}

#[allow(dead_code)]
pub fn exec_read_file_text(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    exec_read_file_text_with_cap(path, start_line, end_line, MAX_READ_BYTES)
}

pub fn exec_read_file_text_with_cap(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
    max_bytes: usize,
) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return Err(format!("refusing to read binary file: {}", path.display()));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("file is not valid UTF-8: {}", path.display()))?;

    if start_line.is_some() || end_line.is_some() {
        let lines: Vec<&str> = text.lines().collect();
        let total = lines.len();
        let s = start_line.unwrap_or(1).max(1);
        let e = end_line.unwrap_or(total).min(total);
        if s > total || s > e {
            return Ok(format!("(line range {s}..={e} empty; file has {total} lines)"));
        }
        let mut out = String::new();
        for (i, line) in lines[s - 1..e].iter().enumerate() {
            out.push_str(&format!("{:>5} | {line}\n", s + i));
            if out.len() >= max_bytes {
                out.push_str("... (truncated)\n");
                break;
            }
        }
        Ok(out)
    } else if text.len() > max_bytes {
        let mut cut = max_bytes;
        while cut > 0 && !text.is_char_boundary(cut) {
            cut -= 1;
        }
        Ok(format!(
            "{}\n... (truncated at {} KiB of {} KiB; pass start_line/end_line for more)",
            &text[..cut],
            max_bytes / 1024,
            text.len() / 1024
        ))
    } else {
        Ok(text)
    }
}

pub fn exec_edit_file(
    path: &Path,
    old_str: &str,
    new_str: &str,
    replace_all: bool,
) -> Result<EditSummary, String> {
    if old_str.is_empty() {
        return Err("edit_file old_str must be non-empty".to_string());
    }
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let count = content.matches(old_str).count();
    if count == 0 {
        return Err(format!("old_str not found in {}", path.display()));
    }
    if count > 1 && !replace_all {
        return Err(format!(
            "old_str matched {count} times in {}; provide more context or set replace_all: true",
            path.display()
        ));
    }
    let updated = if replace_all {
        content.replace(old_str, new_str)
    } else {
        content.replacen(old_str, new_str, 1)
    };
    let replacements = if replace_all { count } else { 1 };
    let old_lines = old_str.lines().count().max(1) * replacements;
    let new_lines = new_str.lines().count().max(1) * replacements;

    write_atomic(path, updated.as_bytes())?;
    Ok(EditSummary {
        replacements,
        added_lines: new_lines,
        removed_lines: old_lines,
        new_bytes: updated.len(),
    })
}

pub fn exec_write_file(path: &Path, content: &str) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    write_atomic(path, content.as_bytes())?;
    let lines = content.lines().count();
    Ok(format!("wrote {} bytes ({lines} lines)", content.len()))
}

pub fn exec_delete_file(path: &Path) -> Result<String, String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("stat {}: {e}", path.display()))?;
    if meta.is_dir() {
        return Err(format!("refusing to delete directory: {}", path.display()));
    }
    std::fs::remove_file(path).map_err(|e| format!("delete {}: {e}", path.display()))?;
    Ok(format!("deleted {}", path.display()))
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp = parent.join(format!(".{fname}.inkling.tmp.{}", std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

#[allow(dead_code)]
pub fn exec_run_command(workdir: &Path, command: &str, timeout_secs: u64) -> Result<CmdOutput, String> {
    exec_run_command_with_sandbox(workdir, command, timeout_secs, None)
}

/// Build a child-shell `PATH` that preserves the inherited `PATH` and appends standard local
/// toolchain directories (`~/.cargo/bin`, `~/.rustup/toolchains/.../bin`, `/opt/homebrew/bin`,
/// `/usr/local/bin`) whenever they exist on disk, so non-login `/bin/sh -c` commands find
/// `cargo`, `rustc`, `python3`, etc. immediately without searching the filesystem.
pub fn build_enriched_shell_path() -> String {
    let existing = std::env::var("PATH").unwrap_or_default();
    let mut parts: Vec<String> = existing
        .split(':')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let mut add_if_dir = |dir: PathBuf| {
        if dir.is_dir() {
            let s = dir.to_string_lossy().to_string();
            if !parts.iter().any(|p| p == &s) {
                parts.push(s);
            }
        }
    };
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(&home);
        add_if_dir(h.join(".cargo/bin"));
        // Prefer stable toolchain bin before nightly if multiple exist
        let tc_root = h.join(".rustup/toolchains");
        if let Ok(rd) = std::fs::read_dir(&tc_root) {
            let mut dirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort_by(|a, b| {
                let a_name = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let b_name = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let a_pri = if a_name.starts_with("stable") { 0 } else { 1 };
                let b_pri = if b_name.starts_with("stable") { 0 } else { 1 };
                (a_pri, a_name).cmp(&(b_pri, b_name))
            });
            for d in dirs {
                add_if_dir(d.join("bin"));
            }
        }
        add_if_dir(h.join(".local/bin"));
    }
    add_if_dir(PathBuf::from("/opt/homebrew/bin"));
    add_if_dir(PathBuf::from("/opt/homebrew/opt/rustup/bin"));
    add_if_dir(PathBuf::from("/usr/local/bin"));
    parts.join(":")
}

pub fn exec_run_command_with_sandbox(
    workdir: &Path,
    command: &str,
    timeout_secs: u64,
    sandbox: Option<&SandboxConfig>,
) -> Result<CmdOutput, String> {
    let t0 = Instant::now();
    let docker_container = std::env::var("INK_DOCKER_CONTAINER")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut cmd = if let Some(container) = docker_container {
        let mut c = Command::new("/usr/local/bin/docker");
        if let Ok(ctx) = std::env::var("INK_DOCKER_CONTEXT") {
            if !ctx.trim().is_empty() {
                c.arg("--context").arg(ctx);
            }
        }
        let container_wd = std::env::var("INK_DOCKER_WORKDIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "/testbed".to_string());
        let exec_prefix = std::env::var("INK_DOCKER_EXEC_PREFIX").unwrap_or_default();
        let full_cmd = if exec_prefix.is_empty() {
            command.to_string()
        } else {
            format!("{exec_prefix}{command}")
        };
        c.arg("exec")
            .arg("-w")
            .arg(container_wd)
            .arg(container)
            .arg("/bin/bash")
            .arg("-c")
            .arg(full_cmd);
        c
    } else {
        let mut c = match sandbox {
            Some(cfg) => wrap_shell_command(command, cfg),
            None => {
                let mut c = Command::new("/bin/sh");
                c.arg("-c").arg(command).current_dir(workdir);
                c
            }
        };
        let enriched_path = build_enriched_shell_path();
        if !enriched_path.is_empty() {
            c.env("PATH", enriched_path);
        }
        c
    };
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn command: {e}"))?;

    // Drain stdout and stderr concurrently on small reader threads so pipes never deadlock.
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let h_out = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout {
            let _ = std::io::Read::read_to_end(&mut r, &mut buf);
        }
        buf
    });
    let h_err = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr {
            let _ = std::io::Read::read_to_end(&mut r, &mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("wait command: {e}")),
        }
    };

    let out_bytes = h_out.join().unwrap_or_default();
    let err_bytes = h_err.join().unwrap_or_default();
    let mut combined = String::from_utf8_lossy(&out_bytes).to_string();
    let err_s = String::from_utf8_lossy(&err_bytes);
    if !err_s.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&err_s);
    }
    if combined.len() > MAX_CMD_OUTPUT_BYTES {
        let mut cut = MAX_CMD_OUTPUT_BYTES;
        while cut > 0 && !combined.is_char_boundary(cut) {
            cut -= 1;
        }
        combined.truncate(cut);
        combined.push_str("\n... (command output truncated)");
    }

    Ok(CmdOutput {
        exit_code: status.and_then(|s| s.code()),
        timed_out,
        combined_output: combined,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
