//! Zero-dependency split-pane ANSI TUI (`libc::termios` + `TIOCGWINSZ` + `libc::poll`) and
//! `--plain` line-based REPL fallback for the `inkling-ikv` coding-agent harness.
//!
//! Highlights:
//! - RAII `TerminalGuard` + global panic hook restoring terminal raw mode & alternate screen even
//!   under release `panic = "abort"`.
//! - Non-blocking `libc::poll` stdin (~30 ms tick) -> 60fps typing, scrolling, and permission
//!   modals without ever blocking on the GPU.
//! - Cooperative tool loop: permission modals and child shell commands execute on Thread 1 / a
//!   helper thread while Thread 2 keeps the GPU idle shadow compiler running!

use crate::harness::history::{read_previous_contents, EditHistory, EditRecord};
use crate::harness::permissions::{PermissionDecision, PermissionPolicy, SessionGrantKey};
use crate::harness::shadow::{
    read_indexable_file, ShadowEntry, ShadowState, ShadowStore, MAX_SHADOW_FILE_BYTES,
};
use crate::harness::slice::{
    parse_shell_read_slices, resolve_line_range, ShellSlicePart, SliceSpec,
};
use crate::harness::telemetry::{fmt_bytes_compact, fmt_tok_compact, TokenTelemetry};
use crate::harness::tools::{
    exec_delete_file, exec_edit_file, exec_list_files, exec_read_file_text_with_cap,
    exec_run_command_with_sandbox, exec_search_files, exec_write_file, extract_tool_calls,
    parse_native_tool_call, strip_tool_call_blocks, CmdOutput, ParsedToolCall, MAX_READ_BYTES,
};
use crate::harness::worker::{
    IkvChainSegment, ShadowWorkerStatus, ToolResultItem, WorkerCmd, WorkerEvent, WorkerHandle,
};
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CMD_TIMEOUT_SECS: u64 = 120;

/// Context headroom reserved for assistant replies and tool framing so an `.ikv` mount
/// never overflows `max_ctx` or silently falls back to slow raw-text prefill.
pub const IKV_CTX_RESERVE_TOKS: usize = 4096;

/// Verify that mounting a cached `.ikv` of `file_toks` fits inside `max_ctx` given `used_toks`
/// (current KV position + tokens already queued in the active tool batch).
/// Returns `Err(msg)` with a concise tool error rather than falling back to raw prefill.
pub fn check_ikv_ctx_budget(
    rel_path: &str,
    file_toks: usize,
    used_toks: usize,
    max_ctx: usize,
    already_mounted: bool,
) -> Result<(), String> {
    let free = max_ctx.saturating_sub(used_toks.saturating_add(IKV_CTX_RESERVE_TOKS));
    if file_toks <= free {
        return Ok(());
    }
    if already_mounted {
        Err(format!(
            "Context budget guard: '{rel_path}' ({file_toks} tok) was already read earlier in this session and re-reading it would exceed the remaining context budget ({free} tok free; {used_toks}/{max_ctx} used). Reuse what you already read or write your final response now."
        ))
    } else {
        Err(format!(
            "Context budget guard: '{rel_path}' ({file_toks} tok) exceeds remaining context budget ({free} tok free; {used_toks}/{max_ctx} used). Pass a smaller start_line/end_line range or synthesize your answer from the files already read."
        ))
    }
}

/// Tracks `(rel_path -> (content_hash, tokens))` for every file mounted whole into the
/// current live KV session so unchanged repeat whole-file `read_file` calls return a concise
/// dedup notice instead of mounting a duplicate cartridge into KV context.
#[derive(Clone, Debug, Default)]
pub struct MountedReadTracker {
    mounted: HashMap<String, (u64, usize)>,
}

impl MountedReadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.mounted.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.mounted.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.mounted.is_empty()
    }

    /// Record (or refresh) a whole-file mount in the active session.
    pub fn record_mount(&mut self, rel_path: &str, content_hash: u64, tokens: usize) {
        self.mounted
            .insert(rel_path.to_string(), (content_hash, tokens));
    }

    /// If `rel_path` is already mounted whole in this session with the exact same `current_hash`,
    /// return the crisp short dedup tool result; otherwise return `None` so the caller proceeds
    /// with the fresh read/mount.
    pub fn check_repeat_whole_read(&self, rel_path: &str, current_hash: u64) -> Option<String> {
        let &(mounted_hash, toks) = self.mounted.get(rel_path)?;
        if mounted_hash == current_hash {
            Some(format!(
                "'{rel_path}' ({toks} tok) is already mounted verbatim in your current context and unchanged on disk. Refer directly to the copy already in context (or pass start_line/end_line if you want a specific line-numbered slice)."
            ))
        } else {
            None
        }
    }
}

// =============================================================================
// RAII TerminalGuard + Panic-Safe Restoration (`panic = "abort"` safe!)
// =============================================================================

static ORIG_TERMIOS: Mutex<Option<libc::termios>> = Mutex::new(None);
static IN_ALT_SCREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn restore_terminal_now() {
    if let Ok(mut guard) = ORIG_TERMIOS.lock() {
        if let Some(orig) = guard.take() {
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig);
            }
        }
    }
    if IN_ALT_SCREEN.swap(false, std::sync::atomic::Ordering::SeqCst) {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
    }
}

pub struct TerminalGuard;

impl TerminalGuard {
    pub fn enter() -> Result<Self, String> {
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err("tcgetattr failed on stdin".to_string());
        }

        let mut raw = orig;
        raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
        raw.c_cflag |= libc::CS8;
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;

        if let Ok(mut guard) = ORIG_TERMIOS.lock() {
            *guard = Some(orig);
        }

        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal_now();
            prev_hook(info);
        }));

        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err("tcsetattr(raw) failed on stdin".to_string());
        }

        IN_ALT_SCREEN.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?1049h\x1b[?7l\x1b[2J\x1b[H");
        let _ = out.flush();
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal_now();
    }
}

pub fn is_interactive_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) != 0 && libc::isatty(libc::STDOUT_FILENO) != 0 }
}

fn term_size() -> (usize, usize) {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col >= 40 && ws.ws_row >= 12 {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (100, 30)
    }
}

// =============================================================================
// Non-Blocking `libc::poll` Keyboard Input Decoder
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyEvent {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    AltUp,
    AltDown,
    CtrlC,
    CtrlD,
    CtrlL,
    CtrlU,
    CtrlK,
    CtrlW,
    Esc,
}

fn read_stdin_byte_timeout(timeout_ms: i32) -> Option<u8> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
        return None;
    }
    let mut b = 0u8;
    let n = unsafe { libc::read(libc::STDIN_FILENO, &mut b as *mut u8 as *mut _, 1) };
    if n == 1 { Some(b) } else { None }
}

fn poll_key(timeout_ms: i32) -> Option<KeyEvent> {
    let b0 = read_stdin_byte_timeout(timeout_ms)?;
    match b0 {
        0x03 => Some(KeyEvent::CtrlC),
        0x04 => Some(KeyEvent::CtrlD),
        0x01 => Some(KeyEvent::Home),
        0x05 => Some(KeyEvent::End),
        0x0b => Some(KeyEvent::CtrlK),
        0x0c => Some(KeyEvent::CtrlL),
        0x15 => Some(KeyEvent::CtrlU),
        0x17 => Some(KeyEvent::CtrlW),
        b'\r' | b'\n' => Some(KeyEvent::Enter),
        0x7f | 0x08 => Some(KeyEvent::Backspace),
        0x1b => {
            let Some(b1) = read_stdin_byte_timeout(8) else {
                return Some(KeyEvent::Esc);
            };
            if b1 == b'[' {
                let mut seq = Vec::new();
                while let Some(b) = read_stdin_byte_timeout(8) {
                    seq.push(b);
                    if (0x40..=0x7e).contains(&b) || seq.len() >= 10 {
                        break;
                    }
                }
                match seq.as_slice() {
                    b"A" => Some(KeyEvent::Up),
                    b"B" => Some(KeyEvent::Down),
                    b"C" => Some(KeyEvent::Right),
                    b"D" => Some(KeyEvent::Left),
                    b"H" | b"1~" => Some(KeyEvent::Home),
                    b"F" | b"4~" => Some(KeyEvent::End),
                    b"3~" => Some(KeyEvent::Delete),
                    b"5~" => Some(KeyEvent::PageUp),
                    b"6~" => Some(KeyEvent::PageDown),
                    b"1;3A" | b"1;9A" => Some(KeyEvent::AltUp),
                    b"1;3B" | b"1;9B" => Some(KeyEvent::AltDown),
                    _ => None,
                }
            } else if b1 == 0x1b {
                // macOS Terminal.app Option+Up/Down sends ESC ESC [ A / B
                if read_stdin_byte_timeout(8) == Some(b'[') {
                    match read_stdin_byte_timeout(8) {
                        Some(b'A') => Some(KeyEvent::AltUp),
                        Some(b'B') => Some(KeyEvent::AltDown),
                        _ => Some(KeyEvent::Esc),
                    }
                } else {
                    Some(KeyEvent::Esc)
                }
            } else if b1 == b'O' {
                match read_stdin_byte_timeout(8) {
                    Some(b'H') => Some(KeyEvent::Home),
                    Some(b'F') => Some(KeyEvent::End),
                    _ => None,
                }
            } else {
                Some(KeyEvent::Esc)
            }
        }
        b if b >= 0x20 => {
            // Decode UTF-8 multi-byte character if needed
            let mut bytes = vec![b];
            let need = if b < 0x80 {
                1
            } else if b & 0xE0 == 0xC0 {
                2
            } else if b & 0xF0 == 0xE0 {
                3
            } else if b & 0xF8 == 0xF0 {
                4
            } else {
                1
            };
            for _ in 1..need {
                if let Some(nx) = read_stdin_byte_timeout(5) {
                    bytes.push(nx);
                }
            }
            std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.chars().next())
                .map(KeyEvent::Char)
        }
        _ => None,
    }
}

// =============================================================================
// Transcript, Permission Modal & Agent App State
// =============================================================================

#[derive(Clone, Debug)]
enum LineStyle {
    User,
    Assistant,
    Thinking,
    System,
    Error,
    ToolHeader,
    ToolBody,
    BadgeAllow,
    BadgeSession,
    BadgeDeny,
    IkvHit,
}

#[derive(Clone, Debug)]
struct TranscriptLine {
    style: LineStyle,
    text: String,
}

#[derive(Clone, Debug)]
struct MountedFileRecord {
    rel_path: String,
    tokens: usize,
    stitch_ms: f64,
}

#[derive(Clone, Debug)]
struct PendingPermission {
    call: ParsedToolCall,
    reason: String,
    detail: String,
    session_key: SessionGrantKey,
    resolved_path: Option<PathBuf>,
    for_slash_mount: bool,
}

struct RunningCommand {
    command: String,
    rx: Receiver<Result<CmdOutput, String>>,
    started: Instant,
}

struct TranscriptRecorder {
    path: PathBuf,
    file: std::fs::File,
}

impl TranscriptRecorder {
    #[allow(clippy::too_many_arguments)]
    fn open(
        shadow_dir: &std::path::Path,
        workdir_name: &str,
        model_short: &str,
        kv_mode_label: &str,
        effort: f32,
        temp: f32,
        top_p: f32,
        max_ctx: usize,
    ) -> Option<Self> {
        let dir = shadow_dir.join("transcripts");
        std::fs::create_dir_all(&dir).ok()?;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("session_{ts}.md"));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;
        let sampling = if temp <= 0.0 {
            "greedy (`temp=0`)".to_string()
        } else {
            format!(
                "`temp={temp}`, `top_p={top_p}`, `top_k={}`",
                crate::harness::INKLING_DEFAULT_TOP_K
            )
        };
        let _ = writeln!(
            file,
            "# inkling-ikv Session Transcript\n\n\
             - **Workspace**: `{workdir_name}`\n\
             - **Model**: `{model_short}`\n\
             - **KV Backend**: `{kv_mode_label}` (ctx `{max_ctx}`)\n\
             - **Effort**: `{effort}`\n\
             - **Sampling**: {sampling}\n\
             - **Started (Unix)**: `{ts}`\n\n---\n"
        );
        let _ = file.flush();
        Some(Self { path, file })
    }

    fn record_thinking_full(&mut self, thinking: &str) {
        let _ = writeln!(
            self.file,
            "\n<details><summary>thinking ({} chars)</summary>\n\n{}\n\n</details>\n",
            thinking.len(),
            thinking
        );
        let _ = self.file.flush();
    }

    fn record(&mut self, style: &LineStyle, text: &str) {
        if matches!(style, LineStyle::Thinking) {
            return;
        }
        let line = match style {
            LineStyle::User => format!("\n## User\n\n> {text}\n"),
            LineStyle::Thinking => unreachable!(),
            LineStyle::Assistant => format!("\n{text}\n"),
            LineStyle::ToolHeader => format!("- `{text}`"),
            LineStyle::ToolBody => format!("  - `{text}`"),
            LineStyle::BadgeAllow | LineStyle::BadgeSession | LineStyle::BadgeDeny => {
                format!("- **{text}**")
            }
            LineStyle::IkvHit => format!("- **{text}**"),
            LineStyle::Error => format!("- **ERROR**: `{text}`"),
            LineStyle::System => format!("<!-- {text} -->"),
        };
        let _ = writeln!(self.file, "{line}");
        let _ = self.file.flush();
    }
}

struct AgentApp {
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    temp: f32,
    top_p: f32,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
    recorder: Option<TranscriptRecorder>,

    transcript: Vec<TranscriptLine>,
    scroll_offset: usize, // lines scrolled UP from bottom (0 = pinned to bottom)
    mounted_files: Vec<MountedFileRecord>,
    mounted_reads: MountedReadTracker,
    edit_history: EditHistory,
    telemetry: TokenTelemetry,
    shadow_status: ShadowWorkerStatus,

    // Active generation & agent tool loop state
    generating: bool,
    live_thinking: String,
    live_text: String,
    tool_turns_this_prompt: usize,
    pending_tools: VecDeque<ParsedToolCall>,
    batch_results: Vec<ToolResultItem>,
    batch_planned_toks: usize,
    pending_modal: Option<PendingPermission>,
    running_cmd: Option<RunningCommand>,

    // Input line editor & history
    input: String,
    cursor_char: usize,
    history: Vec<String>,
    history_idx: Option<usize>,

    last_rescan: Instant,
    should_quit: bool,
    plain_mode: bool,
    no_ikv: bool,
    no_slice_ikv: bool,
}

impl AgentApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        workdir_name: String,
        model_short: String,
        kv_mode_label: String,
        effort: f32,
        temp: f32,
        top_p: f32,
        max_ctx: usize,
        no_ikv: bool,
        no_slice_ikv: bool,
        policy: PermissionPolicy,
        shadow: Arc<Mutex<ShadowStore>>,
        worker: WorkerHandle,
        plain_mode: bool,
    ) -> Self {
        let recorder = TranscriptRecorder::open(
            policy.shadow_dir(),
            &workdir_name,
            &model_short,
            &kv_mode_label,
            effort,
            temp,
            top_p,
            max_ctx,
        );
        let transcript_hint = recorder
            .as_ref()
            .map(|r| format!(" · log: {}", r.path.display()))
            .unwrap_or_default();
        let mut app = Self {
            workdir_name,
            model_short,
            kv_mode_label: kv_mode_label.clone(),
            effort,
            temp,
            top_p,
            policy,
            shadow,
            worker,
            recorder,
            transcript: Vec::new(),
            scroll_offset: 0,
            mounted_files: Vec::new(),
            mounted_reads: MountedReadTracker::new(),
            edit_history: EditHistory::new(),
            telemetry: TokenTelemetry::new(max_ctx),
            shadow_status: ShadowWorkerStatus::Idle,
            generating: false,
            live_thinking: String::new(),
            live_text: String::new(),
            tool_turns_this_prompt: 0,
            pending_tools: VecDeque::new(),
            batch_results: Vec::new(),
            batch_planned_toks: 0,
            pending_modal: None,
            running_cmd: None,
            input: String::new(),
            cursor_char: 0,
            history: Vec::new(),
            history_idx: None,
            last_rescan: Instant::now(),
            should_quit: false,
            plain_mode,
            no_ikv,
            no_slice_ikv,
        };
        let sandbox_desc = if app.policy.read_only_tools() {
            "NO-TOOLS (read_file & list_files only)"
        } else if app.policy.sandbox_enabled() {
            "SANDBOX ON (workdir-only, no-net)"
        } else {
            "SANDBOX OFF (shells prompt)"
        };
        let mode_desc = if app.policy.read_only_tools() {
            if app.policy.strict_edits_only() {
                "READ-ONLY + STRICT (only read_file & list_files exist; all reads prompt)"
            } else {
                "READ-ONLY (--notools: ONLY in-workdir read_file & list_files allowed; all other tools blocked)"
            }
        } else {
            match (app.policy.strict_edits_only(), app.policy.sandbox_enabled()) {
                (true, true) => {
                    "STRICT edits-only + SANDBOXED shells (reads, deletes, .git/.shadow-ikv & escapes prompt)"
                }
                (true, false) => "STRICT edits-only (reads + shells + deletes + external writes prompt)",
                (false, true) => {
                    "AUTO-EDIT + AUTO-READ + SANDBOXED shells/deletes in workdir (.git/.shadow-ikv & escapes prompt)"
                }
                (false, false) => {
                    "AUTO-EDIT + AUTO-READ in workdir (shells, deletes, .git/.shadow-ikv & escapes prompt)"
                }
            }
        };
        let temp_lbl = if temp <= 0.0 {
            "greedy".to_string()
        } else {
            format!("temp={temp}")
        };
        let ikv_lbl = if no_ikv { " · IKV OFF (raw prefill)" } else { "" };
        app.push_line(
            LineStyle::System,
            format!("Ready [{kv_mode_label} · {temp_lbl} · {sandbox_desc}{ikv_lbl}] · policy: {mode_desc}{transcript_hint} · type /help"),
        );
        app
    }

    fn push_line(&mut self, style: LineStyle, text: impl Into<String>) {
        let s = text.into();
        if let Some(rec) = self.recorder.as_mut() {
            rec.record(&style, &s);
        }
        if self.plain_mode {
            match style {
                LineStyle::User => println!("\n> {s}"),
                LineStyle::Assistant => println!("{s}"),
                LineStyle::Thinking => println!("  [thinking] {s}"),
                LineStyle::System => println!("[harness] {s}"),
                LineStyle::Error => eprintln!("[error] {s}"),
                LineStyle::ToolHeader => println!("  -- {s}"),
                LineStyle::ToolBody => println!("     {s}"),
                LineStyle::BadgeAllow => println!("  [AUTO-ALLOW] {s}"),
                LineStyle::BadgeSession => println!("  [SESSION-ALLOW] {s}"),
                LineStyle::BadgeDeny => println!("  [DENIED] {s}"),
                LineStyle::IkvHit => println!("  {s}"),
            }
            let _ = io::stdout().flush();
        }
        for line in s.split('\n') {
            self.transcript.push(TranscriptLine {
                style: style.clone(),
                text: line.to_string(),
            });
        }
        if self.transcript.len() > 4000 {
            let drain = self.transcript.len() - 3000;
            self.transcript.drain(..drain);
        }
    }

    fn is_busy(&self) -> bool {
        self.generating
            || self.pending_modal.is_some()
            || self.running_cmd.is_some()
            || !self.pending_tools.is_empty()
    }

    fn drain_worker_events(&mut self) -> bool {
        let mut changed = false;
        while let Ok(evt) = self.worker.evt_rx.try_recv() {
            changed = true;
            match evt {
                WorkerEvent::Ready { .. } => {}
                WorkerEvent::BackendChanged {
                    max_ctx,
                    kv_mode_label,
                } => {
                    self.kv_mode_label = kv_mode_label;
                    self.telemetry = TokenTelemetry::new(max_ctx);
                    self.mounted_files.clear();
                    self.mounted_reads.clear();
                }
                WorkerEvent::InitError(e) => {
                    self.push_line(LineStyle::Error, e);
                }
                WorkerEvent::ShadowStatus(st) => {
                    self.shadow_status = st;
                }
                WorkerEvent::ShadowFilePacked {
                    rel_path,
                    tokens,
                    disk_bytes,
                    ms,
                } => {
                    // Subtle telemetry update in plain mode; in TUI sidebar updates live!
                    if self.plain_mode {
                        self.push_line(
                            LineStyle::System,
                            format!(
                                "shadow packed {rel_path} ({tokens} tok, {}, {:.0} ms)",
                                fmt_bytes_compact(disk_bytes),
                                ms
                            ),
                        );
                    }
                }
                WorkerEvent::Telemetry(t) => {
                    self.telemetry = t;
                }
                WorkerEvent::IkvMounted {
                    rel_path,
                    tokens,
                    stitch_ms,
                    disk_bytes,
                    from_tool,
                } => {
                    if !self.mounted_files.iter().any(|m| m.rel_path == rel_path) {
                        self.mounted_files.push(MountedFileRecord {
                            rel_path: rel_path.clone(),
                            tokens,
                            stitch_ms,
                        });
                    }
                    // Track whole-file mounts (including `/mount`) for repeat-read deduplication.
                    if !from_tool || !rel_path.contains(':') {
                        let abs = self.policy.workdir().join(&rel_path);
                        if let Some((_, _, _, cur_hash)) = read_indexable_file(&abs, &rel_path) {
                            self.mounted_reads.record_mount(&rel_path, cur_hash, tokens);
                        }
                    }
                    let badge = if !from_tool {
                        format!("[/mount: {rel_path}]")
                    } else if rel_path.contains(": ") {
                        format!("[{rel_path}]")
                    } else {
                        format!("[read_file: {rel_path}]")
                    };
                    self.push_line(
                        LineStyle::IkvHit,
                        format!(
                            "⚡ .ikv HIT ({stitch_ms:.1} ms · {tokens} tok · {}) {badge}",
                            fmt_bytes_compact(disk_bytes)
                        ),
                    );
                }
                WorkerEvent::StreamStart => {
                    self.generating = true;
                    self.live_thinking.clear();
                    self.live_text.clear();
                }
                WorkerEvent::StreamDelta { thinking, text } => {
                    if !thinking.is_empty() {
                        self.live_thinking.push_str(&thinking);
                    }
                    if !text.is_empty() {
                        self.live_text.push_str(&text);
                    }
                }
                WorkerEvent::TurnComplete {
                    thinking,
                    text,
                    native_tool_calls,
                    gen_toks,
                    gen_tps,
                    ttft_ms,
                    cancelled,
                    hit_max_new,
                } => {
                    self.generating = false;
                    self.live_thinking.clear();
                    self.live_text.clear();

                    if !thinking.is_empty() {
                        if let Some(rec) = self.recorder.as_mut() {
                            rec.record_thinking_full(&thinking);
                        }
                        let preview = single_line_preview(&thinking, 120);
                        self.push_line(
                            LineStyle::Thinking,
                            format!("thinking ({} chars): {preview}", thinking.len()),
                        );
                    }

                    let mut parsed_calls = Vec::new();
                    if !cancelled {
                        for (hint, payload) in native_tool_calls {
                            parsed_calls.push(parse_native_tool_call(&hint, &payload));
                        }
                        parsed_calls.extend(extract_tool_calls(&text));
                    }

                    let prose = strip_tool_call_blocks(&text);
                    if !prose.is_empty() {
                        self.push_line(LineStyle::Assistant, prose);
                    }

                    let tag = if cancelled {
                        "stopped"
                    } else if hit_max_new {
                        "truncated (hit -n)"
                    } else {
                        "done"
                    };
                    self.push_line(
                        LineStyle::System,
                        format!(
                            "{tag} · TTFT {ttft_ms:.0} ms · {gen_toks} tok @ {gen_tps:.1} tok/s"
                        ),
                    );

                    if !parsed_calls.is_empty() {
                        self.tool_turns_this_prompt += 1;
                        self.batch_results.clear();
                        self.batch_planned_toks = 0;
                        for res in parsed_calls {
                            match res {
                                Ok(call) => self.pending_tools.push_back(call),
                                Err(err) => {
                                    let msg = if hit_max_new {
                                        format!(
                                            "tool_call truncated at {gen_toks}-token output limit before </tool_call> ({err})"
                                        )
                                    } else {
                                        format!("malformed tool_call: {err}")
                                    };
                                    self.push_line(LineStyle::Error, msg.clone());
                                    self.batch_results.push(ToolResultItem::Text {
                                        tool: "parse_error".to_string(),
                                        target: String::new(),
                                        body: if hit_max_new {
                                            format!(
                                                "Output hit the {gen_toks}-token generation limit before closing </tool_call>. Split large writes into smaller files or incremental edit_file steps."
                                            )
                                        } else {
                                            format!("Error parsing tool_call JSON: {err}")
                                        },
                                    });
                                }
                            }
                        }
                        self.advance_tool_queue();
                    }
                }
                WorkerEvent::Info(msg) => {
                    self.push_line(LineStyle::System, msg);
                }
                WorkerEvent::Error(err) => {
                    self.generating = false;
                    self.live_thinking.clear();
                    self.live_text.clear();
                    self.push_line(LineStyle::Error, err);
                }
            }
        }

        // Poll active background shell command (runs while GPU shadow lane stays active!)
        if let Some(rc) = &self.running_cmd {
            if let Ok(res) = rc.rx.try_recv() {
                let cmd_str = rc.command.clone();
                self.running_cmd = None;
                changed = true;
                match res {
                    Ok(out) => {
                        let code_s = if out.timed_out {
                            "TIMEOUT".to_string()
                        } else {
                            out.exit_code
                                .map(|c| format!("exit {c}"))
                                .unwrap_or_else(|| "signaled".to_string())
                        };
                        let preview = single_line_preview(&out.combined_output, 110);
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ {code_s} ({:.0} ms){}",
                                out.elapsed_ms,
                                if preview.is_empty() {
                                    String::new()
                                } else {
                                    format!(" · {preview}")
                                }
                            ),
                        );
                        let body = format!(
                            "[exit: {code_s}, elapsed: {:.0} ms]\n{}",
                            out.elapsed_ms, out.combined_output
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "run_command".to_string(),
                            target: cmd_str,
                            body,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ command error: {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "run_command".to_string(),
                            target: cmd_str,
                            body: format!("Error running command: {e}"),
                        });
                    }
                }
                // Shell command may have touched files -> rescan shadow store!
                if !self.no_ikv {
                    if let Ok(mut st) = self.shadow.lock() {
                        let _ = st.scan_workspace();
                    }
                }
                self.advance_tool_queue();
            }
        }

        // Periodic background workspace rescan every 10s when idle
        if !self.no_ikv && !self.is_busy() && self.last_rescan.elapsed() >= Duration::from_secs(10) {
            self.last_rescan = Instant::now();
            if let Ok(mut st) = self.shadow.lock() {
                let _ = st.scan_workspace();
            }
            changed = true;
        }

        changed
    }

    fn advance_tool_queue(&mut self) {
        if self.pending_modal.is_some() || self.running_cmd.is_some() {
            return;
        }
        while let Some(call) = self.pending_tools.pop_front() {
            let action = call.to_permission_action();
            let eval = self.policy.evaluate(&action);
            match eval {
                Err(e) => {
                    self.push_line(
                        LineStyle::Error,
                        format!("permission path error ({}): {e}", action.tool_name()),
                    );
                    self.batch_results.push(ToolResultItem::Text {
                        tool: action.tool_name().to_string(),
                        target: action.display_target(),
                        body: format!("Error: {e}"),
                    });
                }
                Ok(PermissionDecision::AutoAllow {
                    reason,
                    resolved_path,
                }) => {
                    self.push_line(
                        LineStyle::BadgeAllow,
                        format!(
                            "[AUTO-ALLOW] {} {} ({reason})",
                            action.tool_name(),
                            action.display_target()
                        ),
                    );
                    self.execute_approved_tool(call, resolved_path);
                    if self.running_cmd.is_some() {
                        return;
                    }
                }
                Ok(PermissionDecision::SessionAllow {
                    reason,
                    resolved_path,
                }) => {
                    self.push_line(
                        LineStyle::BadgeSession,
                        format!(
                            "[SESSION-ALLOW] {} {} ({reason})",
                            action.tool_name(),
                            action.display_target()
                        ),
                    );
                    self.execute_approved_tool(call, resolved_path);
                    if self.running_cmd.is_some() {
                        return;
                    }
                }
                Ok(PermissionDecision::RequirePrompt {
                    reason,
                    detail,
                    session_key,
                    resolved_path,
                }) => {
                    self.pending_modal = Some(PendingPermission {
                        call,
                        reason,
                        detail,
                        session_key,
                        resolved_path,
                        for_slash_mount: false,
                    });
                    return;
                }
                Ok(PermissionDecision::Deny { reason }) => {
                    self.push_line(
                        LineStyle::BadgeDeny,
                        format!(
                            "[BLOCKED] {} {} ({reason})",
                            action.tool_name(),
                            action.display_target()
                        ),
                    );
                    self.batch_results.push(ToolResultItem::Text {
                        tool: action.tool_name().to_string(),
                        target: action.display_target(),
                        body: format!("Blocked: {reason}"),
                    });
                }
            }
        }

        // All tool calls in batch finished -> hand batch back to GPU worker!
        if !self.batch_results.is_empty() {
            let items = std::mem::take(&mut self.batch_results);
            self.batch_planned_toks = 0;
            self.generating = true;
            self.worker.send_fg(WorkerCmd::ToolResultsBatch { items });
        }
    }

    fn resolve_modal(&mut self, allow: bool, allow_session: bool) {
        let Some(modal) = self.pending_modal.take() else {
            return;
        };
        let tool_name = modal.call.tool_name();
        let target = modal.call.to_permission_action().display_target();

        if allow {
            if allow_session {
                self.policy.grant_session(modal.session_key);
                self.push_line(
                    LineStyle::BadgeSession,
                    format!("[ALLOW-SESSION] {tool_name} {target}"),
                );
            } else {
                self.push_line(
                    LineStyle::BadgeSession,
                    format!("[ALLOW-ONCE] {tool_name} {target}"),
                );
            }
            if modal.for_slash_mount {
                if let Some(canon) = modal.resolved_path {
                    self.dispatch_slash_mount(canon);
                }
            } else {
                self.execute_approved_tool(modal.call, modal.resolved_path);
                self.advance_tool_queue();
            }
        } else {
            self.push_line(
                LineStyle::BadgeDeny,
                format!("[DENIED] {tool_name} {target}"),
            );
            if !modal.for_slash_mount {
                self.batch_results.push(ToolResultItem::Text {
                    tool: tool_name.to_string(),
                    target,
                    body: "Permission denied by user.".to_string(),
                });
                self.advance_tool_queue();
            }
        }
    }

    fn execute_approved_tool(&mut self, call: ParsedToolCall, resolved_path: Option<PathBuf>) {
        let workdir = self.policy.workdir().to_path_buf();
        match call {
            ParsedToolCall::ListFiles { path, max_depth } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ list_files · {path}"));
                let target = resolved_path.unwrap_or_else(|| workdir.clone());
                match exec_list_files(&target, &workdir, max_depth) {
                    Ok(out) => {
                        let summary = if out.trim() == "(empty directory)" {
                            "╰─ ✓ (empty)".to_string()
                        } else {
                            format!("╰─ ✓ {} entries", out.lines().count())
                        };
                        self.push_line(LineStyle::ToolBody, summary);
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "list_files".to_string(),
                            target: path,
                            body: out,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "list_files".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::SearchFiles { path, pattern } => {
                self.push_line(
                    LineStyle::ToolHeader,
                    format!("╭─ search_files · '{pattern}' in {path}"),
                );
                let target = resolved_path.unwrap_or_else(|| workdir.clone());
                match exec_search_files(&target, &workdir, &pattern) {
                    Ok(out) => {
                        let summary = if out.starts_with("(no matches") {
                            "╰─ ✓ 0 matches".to_string()
                        } else {
                            let count = out.lines().count();
                            format!("╰─ ✓ {count} matches")
                        };
                        self.push_line(LineStyle::ToolBody, summary);
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "search_files".to_string(),
                            target: format!("{path}:{pattern}"),
                            body: out,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "search_files".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::ReadFile {
                path,
                start_line,
                end_line,
            } => {
                let hdr = match (start_line, end_line) {
                    (Some(s), Some(e)) => format!("╭─ read_file · {path} (lines {s}..={e})"),
                    (Some(s), None) => format!("╭─ read_file · {path} (from line {s})"),
                    (None, Some(e)) => format!("╭─ read_file · {path} (lines 1..={e})"),
                    (None, None) => format!("╭─ read_file · {path}"),
                };
                self.push_line(LineStyle::ToolHeader, hdr);
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let rel_opt = self.policy.rel_to_workdir(&canon);

                // Whole-file repeat-read deduplication: if already mounted verbatim in the live
                // session and unchanged on disk (exact same content hash), avoid duplicating a
                // huge cartridge in KV context and return a concise reminder instead!
                let whole_read = start_line.is_none() && end_line.is_none();
                let cur_whole_hash = if whole_read {
                    rel_opt
                        .as_ref()
                        .and_then(|rel| read_indexable_file(&canon, rel).map(|(_, _, _, h)| h))
                } else {
                    None
                };
                if whole_read {
                    if let (Some(rel), Some(cur_hash)) = (rel_opt.as_ref(), cur_whole_hash) {
                        if let Some(dedup_msg) =
                            self.mounted_reads.check_repeat_whole_read(rel, cur_hash)
                        {
                            self.push_line(
                                LineStyle::ToolBody,
                                "╰─ ↺ dedup: already mounted verbatim & unchanged on disk",
                            );
                            self.batch_results.push(ToolResultItem::Text {
                                tool: "read_file".to_string(),
                                target: path,
                                body: dedup_msg,
                            });
                            return;
                        }
                    }
                }

                // Live `.ikv` mount HIT path for whole-file workspace reads (bypassed in `--no-ikv` mode)!
                if !self.no_ikv && whole_read {
                    if let Some(rel) = &rel_opt {
                        let fresh = self
                            .shadow
                            .lock()
                            .ok()
                            .and_then(|mut s| s.fresh_ikv_for(rel));
                        if let Some((ikv_path, toks, _bytes)) = fresh {
                            let used_toks = self
                                .telemetry
                                .naive_tok()
                                .saturating_add(self.batch_planned_toks);
                            let already_mounted =
                                self.mounted_files.iter().any(|m| m.rel_path == *rel);
                            match check_ikv_ctx_budget(
                                rel,
                                toks,
                                used_toks,
                                self.telemetry.max_ctx,
                                already_mounted,
                            ) {
                                Ok(()) => {
                                    self.batch_planned_toks =
                                        self.batch_planned_toks.saturating_add(toks);
                                    if let Some(h) = cur_whole_hash {
                                        self.mounted_reads.record_mount(rel, h, toks);
                                    }
                                    self.push_line(
                                        LineStyle::ToolBody,
                                        format!("╰─ stitching cached .ikv ({toks} tok)..."),
                                    );
                                    self.batch_results.push(ToolResultItem::MountIkv {
                                        tool: "read_file".to_string(),
                                        rel_path: rel.clone(),
                                        ikv_path,
                                    });
                                    return;
                                }
                                Err(msg) => {
                                    // Never silently fall back to slow raw-text prefill when a fresh
                                    // `.ikv` exceeds remaining context! Return a crisp budget error
                                    // so the model can slice or write its final response cleanly.
                                    self.push_line(LineStyle::Error, format!("╰─ ✕ {msg}"));
                                    self.batch_results.push(ToolResultItem::Text {
                                        tool: "read_file".to_string(),
                                        target: path,
                                        body: msg,
                                    });
                                    return;
                                }
                            }
                        }
                    }
                }

                // Hybrid `.ikv` range-slicing path for LARGE ranged workspace reads (> 6 KiB, ~1,500+ tok).
                // Small ranged reads (<= 6 KiB) keep line-numbered formatting for precise `edit_file`.
                if !self.no_ikv
                    && !self.no_slice_ikv
                    && (start_line.is_some() || end_line.is_some())
                {
                    if let Some(rel) = &rel_opt {
                        let fresh = self
                            .shadow
                            .lock()
                            .ok()
                            .and_then(|mut s| s.fresh_ikv_for(rel));
                        if let Some((ikv_path, total_cart_toks, _bytes)) = fresh {
                            if let Ok(raw_bytes) = std::fs::read(&canon) {
                                if !raw_bytes[..raw_bytes.len().min(8192)].contains(&0) {
                                    if let Ok(file_text) = String::from_utf8(raw_bytes) {
                                        let spec = SliceSpec::LineRange {
                                            start: start_line.unwrap_or(1).max(1),
                                            end: end_line,
                                        };
                                        if let Some((s_line, e_line, b_start, b_end)) =
                                            resolve_line_range(&file_text, &spec)
                                        {
                                            let slice_bytes = b_end - b_start;
                                            if slice_bytes > 6 * 1024 {
                                                let est_toks = ((total_cart_toks as u128
                                                    * slice_bytes as u128)
                                                    / file_text.len().max(1) as u128)
                                                    as usize
                                                    + 64;
                                                let used_toks = self
                                                    .telemetry
                                                    .naive_tok()
                                                    .saturating_add(self.batch_planned_toks);
                                                let already_mounted = self
                                                    .mounted_files
                                                    .iter()
                                                    .any(|m| m.rel_path == *rel);
                                                let label = format!("{rel}:{s_line}..={e_line}");
                                                match check_ikv_ctx_budget(
                                                    &label,
                                                    est_toks,
                                                    used_toks,
                                                    self.telemetry.max_ctx,
                                                    already_mounted,
                                                ) {
                                                    Ok(()) => {
                                                        self.batch_planned_toks = self
                                                            .batch_planned_toks
                                                            .saturating_add(est_toks);
                                                        let total_lines = file_text.lines().count();
                                                        let header = format!(
                                                            "[lines {s_line}..={e_line} of {total_lines}]\n"
                                                        );
                                                        self.push_line(
                                                            LineStyle::ToolBody,
                                                            format!(
                                                                "╰─ ⚡ stitching .ikv slice {label} (~{est_toks} tok)..."
                                                            ),
                                                        );
                                                        self.batch_results.push(
                                                            ToolResultItem::MountIkvChain {
                                                                tool: "read_file".to_string(),
                                                                segments: vec![
                                                                    IkvChainSegment::Literal(header),
                                                                    IkvChainSegment::Slice {
                                                                        rel_path: rel.clone(),
                                                                        ikv_path,
                                                                        byte_start: b_start,
                                                                        byte_end: b_end,
                                                                        file_len: file_text.len(),
                                                                        file_ends_with_nl: file_text
                                                                            .ends_with('\n'),
                                                                        label,
                                                                        raw_fallback: file_text
                                                                            [b_start..b_end]
                                                                            .to_string(),
                                                                    },
                                                                ],
                                                            },
                                                        );
                                                        return;
                                                    }
                                                    Err(msg) => {
                                                        self.push_line(
                                                            LineStyle::Error,
                                                            format!("╰─ ✕ {msg}"),
                                                        );
                                                        self.batch_results.push(
                                                            ToolResultItem::Text {
                                                                tool: "read_file".to_string(),
                                                                target: path,
                                                                body: msg,
                                                            },
                                                        );
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Fallback (or `--no-ikv` raw prefill mode): read raw text!
                // In `--no-ikv` mode, match `.ikv`'s 512 KiB whole-file ceiling so A/B speed tests
                // prefill the exact same full files instead of truncating at 64 KiB.
                let read_cap = if self.no_ikv && start_line.is_none() && end_line.is_none() {
                    MAX_SHADOW_FILE_BYTES as usize
                } else {
                    MAX_READ_BYTES
                };
                match exec_read_file_text_with_cap(&canon, start_line, end_line, read_cap) {
                    Ok(text) => {
                        if whole_read && !text.contains("\n... (truncated at ") {
                            if let (Some(rel), Some(h)) = (rel_opt.as_ref(), cur_whole_hash) {
                                let est_toks = (text.len() / 4).max(1);
                                self.mounted_reads.record_mount(rel, h, est_toks);
                            }
                        }
                        let lines = text.lines().count();
                        let bytes = text.len();
                        let suffix = if self.no_ikv {
                            " (raw prefill, --no-ikv)"
                        } else if let Some(rel) = &rel_opt {
                            if let Ok(mut s) = self.shadow.lock() {
                                s.bump_priority(rel);
                            }
                            " (queued for .shadow-ikv)"
                        } else {
                            ""
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ ✓ {lines} lines ({}){suffix}",
                                fmt_bytes_compact(bytes as u64)
                            ),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "read_file".to_string(),
                            target: path,
                            body: text,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "read_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::EditFile {
                path,
                old_str,
                new_str,
                replace_all,
            } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ edit_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let prev = read_previous_contents(&canon);
                match exec_edit_file(&canon, &old_str, &new_str, replace_all) {
                    Ok(sum) => {
                        if let Some(new_text) = read_previous_contents(&canon) {
                            let rel = self
                                .policy
                                .rel_to_workdir(&canon)
                                .unwrap_or_else(|| canon.to_string_lossy().replace('\\', "/"));
                            self.edit_history.push(EditRecord {
                                canonical_path: canon.clone(),
                                relative_path: rel,
                                tool: "edit_file".to_string(),
                                previous: prev,
                                new: new_text,
                            });
                        }
                        if !self.no_ikv {
                            if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                                if let Ok(mut s) = self.shadow.lock() {
                                    let _ = s.mark_modified_and_prioritize(&rel);
                                }
                            }
                        }
                        let stale_note = if self.no_ikv {
                            ""
                        } else {
                            " · marked stale & prioritized"
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ ✓ {} match{} (+{}/-{} lines{stale_note})",
                                sum.replacements,
                                if sum.replacements == 1 { "" } else { "es" },
                                sum.added_lines,
                                sum.removed_lines
                            ),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "edit_file".to_string(),
                            target: path,
                            body: format!(
                                "Replaced {} occurrence(s) (+{}/-{} lines, {} bytes).",
                                sum.replacements, sum.added_lines, sum.removed_lines, sum.new_bytes
                            ),
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "edit_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::WriteFile { path, content } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ write_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let prev = read_previous_contents(&canon);
                match exec_write_file(&canon, &content) {
                    Ok(msg) => {
                        let final_canon =
                            std::fs::canonicalize(&canon).unwrap_or_else(|_| canon.clone());
                        let rel = self
                            .policy
                            .rel_to_workdir(&final_canon)
                            .or_else(|| self.policy.rel_to_workdir(&canon))
                            .unwrap_or_else(|| final_canon.to_string_lossy().replace('\\', "/"));
                        self.edit_history.push(EditRecord {
                            canonical_path: final_canon,
                            relative_path: rel,
                            tool: "write_file".to_string(),
                            previous: prev,
                            new: content,
                        });
                        if !self.no_ikv {
                            if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                                if let Ok(mut s) = self.shadow.lock() {
                                    let _ = s.mark_modified_and_prioritize(&rel);
                                }
                            }
                        }
                        let queue_note = if self.no_ikv {
                            ""
                        } else {
                            " (queued for .shadow-ikv)"
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!("╰─ ✓ {msg}{queue_note}"),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "write_file".to_string(),
                            target: path,
                            body: msg,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "write_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::DeleteFile { path } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ delete_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                match exec_delete_file(&canon) {
                    Ok(msg) => {
                        if !self.no_ikv {
                            if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                                if let Ok(mut s) = self.shadow.lock() {
                                    let _ = s.mark_deleted(&rel);
                                }
                            }
                        }
                        self.push_line(LineStyle::ToolBody, format!("╰─ ✓ {msg}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "delete_file".to_string(),
                            target: path,
                            body: msg,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "delete_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::RunCommand { command } => {
                let sandbox_cfg = self.policy.sandbox_config();
                let hdr = if sandbox_cfg.is_some() {
                    format!("╭─ run_command [sandbox] · {command}")
                } else {
                    format!("╭─ run_command · {command}")
                };
                self.push_line(LineStyle::ToolHeader, hdr);

                // Pure unmodified shell read-slice interception via cached `.ikv` (zero subprocess spawn!)
                if !self.no_ikv && !self.no_slice_ikv {
                    if let Some((segments, summary, est_toks)) =
                        self.try_intercept_shell_read_slice(&command)
                    {
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ ⚡ intercepting shell read-slice via .ikv ({summary}, ~{est_toks} tok)"
                            ),
                        );
                        self.batch_results.push(ToolResultItem::MountIkvChain {
                            tool: "run_command".to_string(),
                            segments,
                        });
                        return;
                    }
                }

                // Execute on a background thread so TUI stays 60fps AND GPU shadow compiler runs!
                let (tx, rx) = mpsc::channel();
                let cmd_clone = command.clone();
                let wd_clone = workdir;
                let cmd_timeout = std::env::var("INK_CMD_TIMEOUT_SECS")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(CMD_TIMEOUT_SECS);
                std::thread::spawn(move || {
                    let res = exec_run_command_with_sandbox(
                        &wd_clone,
                        &cmd_clone,
                        cmd_timeout,
                        sandbox_cfg.as_ref(),
                    );
                    let _ = tx.send(res);
                });
                self.running_cmd = Some(RunningCommand {
                    command,
                    rx,
                    started: Instant::now(),
                });
            }
        }
    }

    /// Attempt to intercept a strictly read-only shell read/slice command (`cat`, `sed -n`,
    /// `head`, `tail`, and `&&`-chained combinations with literal `echo` separators) directly
    /// into a `ToolResultItem::MountIkvChain` backed by verified-fresh `.shadow-ikv/*.ikv`
    /// cartridges. Returns `None` if ANY slice fails containment/freshness/budget checks or if
    /// no slice is large enough to benefit from `.ikv` stitching (falls through cleanly to shell).
    fn try_intercept_shell_read_slice(
        &mut self,
        command: &str,
    ) -> Option<(Vec<IkvChainSegment>, String, usize)> {
        let parts = parse_shell_read_slices(command)?;

        let mut segments = Vec::with_capacity(parts.len() + 1);
        segments.push(IkvChainSegment::Literal(
            "[exit: exit 0, elapsed: 0 ms]\n".to_string(),
        ));

        let mut total_est_toks = 12usize;
        let mut summary_labels: Vec<String> = Vec::new();
        // (is_eof, slice_bytes, est_toks) for each FileSlice in order
        let mut slice_meta: Vec<(bool, usize, usize)> = Vec::new();

        for part in parts {
            match part {
                ShellSlicePart::LiteralText(lit) => {
                    total_est_toks += (lit.len() / 3).max(1);
                    segments.push(IkvChainSegment::Literal(lit));
                }
                ShellSlicePart::FileSlice { path, spec } => {
                    let canon = self.policy.resolve_canonical_path(&path).ok()?;
                    if !self.policy.is_within_workdir(&canon) || !canon.is_file() {
                        return None;
                    }
                    let rel = self.policy.rel_to_workdir(&canon)?;
                    let (ikv_path, total_cart_toks, _disk_bytes) =
                        self.shadow.lock().ok()?.fresh_ikv_for(&rel)?;

                    let raw_bytes = std::fs::read(&canon).ok()?;
                    if raw_bytes[..raw_bytes.len().min(8192)].contains(&0) {
                        return None;
                    }
                    let file_text = String::from_utf8(raw_bytes).ok()?;
                    let (s_line, e_line, b_start, b_end) = resolve_line_range(&file_text, &spec)?;
                    let slice_bytes = b_end - b_start;
                    let est_toks = ((total_cart_toks as u128 * slice_bytes as u128)
                        / file_text.len().max(1) as u128) as usize;
                    let is_eof = b_end == file_text.len();

                    let label = match spec {
                        SliceSpec::WholeFile => format!("cat: {rel}"),
                        SliceSpec::TailLines(_) => format!("tail: {rel}:{s_line}..={e_line}"),
                        SliceSpec::LineRange { .. } => format!("sed: {rel}:{s_line}..={e_line}"),
                    };
                    summary_labels.push(format!("{rel}:{s_line}..={e_line}"));
                    total_est_toks += est_toks;
                    slice_meta.push((is_eof, slice_bytes, est_toks));

                    segments.push(IkvChainSegment::Slice {
                        rel_path: rel,
                        ikv_path,
                        byte_start: b_start,
                        byte_end: b_end,
                        file_len: file_text.len(),
                        file_ends_with_nl: file_text.ends_with('\n'),
                        label,
                        raw_fallback: file_text[b_start..b_end].to_string(),
                    });
                }
            }
        }

        if slice_meta.is_empty() {
            return None;
        }
        if self.telemetry.naive_tok() + total_est_toks + 256 >= self.telemetry.max_ctx {
            return None;
        }

        // Only intercept if at least one slice genuinely benefits from `.ikv` stitching:
        //   - EOF tail / whole `cat` >= ~4 KiB (~1,024+ tok -> 0-prefill Case 2), OR
        //   - Mid-file slice > ~4.5 KiB (~1,152+ tok -> hybrid Case 4), OR
        //   - Chained earlier slice followed by enough tokens to stitch prefix!
        let mut any_benefit = false;
        for (idx, &(is_eof, slice_bytes, est_toks)) in slice_meta.iter().enumerate() {
            let after_est: usize = slice_meta[idx + 1..].iter().map(|x| x.2).sum();
            let need_tail = 1024usize.saturating_sub(after_est);
            if (is_eof && (est_toks >= 1024 || slice_bytes >= 4096))
                || (!is_eof && (est_toks >= 1152 || slice_bytes >= 4608))
                || (after_est >= 1024 && (est_toks >= 128 || slice_bytes >= 512))
                || (after_est > 0 && est_toks > need_tail + 128)
            {
                any_benefit = true;
                break;
            }
        }
        if !any_benefit {
            return None;
        }

        Some((segments, summary_labels.join(" + "), total_est_toks))
    }

    fn dispatch_slash_mount(&mut self, canon: PathBuf) {
        let rel = self
            .policy
            .rel_to_workdir(&canon)
            .unwrap_or_else(|| canon.to_string_lossy().to_string());
        let fresh = self
            .shadow
            .lock()
            .ok()
            .and_then(|mut s| s.fresh_ikv_for(&rel))
            .map(|(p, _, _)| p);
        self.worker.send_fg(WorkerCmd::MountFile {
            rel_path: rel,
            abs_path: canon,
            ikv_path: fresh,
        });
    }

    fn submit_input(&mut self, raw: String) {
        let line = raw.trim().to_string();
        if line.is_empty() {
            return;
        }
        if self.history.last().map(|s| s.as_str()) != Some(line.as_str()) {
            self.history.push(line.clone());
        }
        self.history_idx = None;
        self.scroll_offset = 0;

        if line.starts_with('/') {
            self.handle_slash_command(&line);
            return;
        }

        if self.is_busy() {
            self.push_line(
                LineStyle::Error,
                "agent is busy; wait for completion or press Ctrl+C to stop generation",
            );
            return;
        }

        self.push_line(LineStyle::User, &line);
        self.tool_turns_this_prompt = 0;
        self.generating = true;
        self.worker.send_fg(WorkerCmd::UserMessage { text: line });
    }

    fn handle_slash_command(&mut self, line: &str) {
        let mut parts = line.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();

        match cmd {
            "/help" => {
                let sandbox_str = if self.policy.read_only_tools() {
                    "NO-TOOLS (read_file & list_files only)"
                } else if self.policy.sandbox_enabled() {
                    "SANDBOX ON (workdir-only, no-net)"
                } else {
                    "SANDBOX OFF (shells prompt)"
                };
                let policy_str = if self.policy.read_only_tools() {
                    if self.policy.strict_edits_only() {
                        "READ-ONLY + STRICT (--notools): ONLY read_file & list_files exist; all reads prompt"
                    } else {
                        "READ-ONLY (--notools): ONLY in-workdir read_file & list_files auto-allowed; search/edit/write/delete/shell disabled"
                    }
                } else {
                    match (self.policy.strict_edits_only(), self.policy.sandbox_enabled()) {
                        (true, true) => {
                            "STRICT (--strict-edits-only ON): in-workdir edits & sandboxed shells auto-allowed; reads/deletes/.git/.shadow-ikv/escapes prompt"
                        }
                        (true, false) => {
                            "STRICT (--strict-edits-only ON): in-workdir edits auto-allowed; reads/shells/deletes/.git/.shadow-ikv/escapes prompt"
                        }
                        (false, true) => {
                            "DEFAULT + SANDBOX: in-workdir edits, reads, deletes & sandboxed shells auto-allowed; .git/.shadow-ikv/escapes ALWAYS prompt"
                        }
                        (false, false) => {
                            "DEFAULT (sandbox off): in-workdir edits & reads auto-allowed; shells/deletes/.git/.shadow-ikv/escapes ALWAYS prompt"
                        }
                    }
                };
                for l in [
                    "Commands:",
                    "  /help              show this help & permission policy",
                    "  /tokens            show detailed Dual Token Telemetry (naive vs computed, SWA/Global/48L, Kv256k-Sparse, RAM)",
                    "  /shadow            rescan workspace & list .shadow-ikv/ file status",
                    "  /mount <path>      mount a file's .ikv directly into live KV context (compiles if needed)",
                    "  /pack-now          prioritize & pack all pending/stale workspace files into .shadow-ikv/",
                    "  /sandbox [on|off]  toggle macOS Seatbelt shell sandbox (workdir-only, no-net)",
                    "  /strict            toggle --strict-edits-only permission mode",
                    "  /effort <f>        set thinking effort level (0.0 .. 1.0)",
                    "  /temp <f>          set sampling temperature (default 1.0; 0 = greedy)",
                    "  /backend           toggle KV backend (Kv256k-Sparse 256K <-> Dense FP16) [also /sparse, /dense]",
                    "  /diff              show readable diff (- removed / + added) for the latest edit/write",
                    "  /undo              undo the latest edit/write (restores atomically or removes new file)",
                    "  /transcript        show path to auto-saved session transcript markdown",
                    "  /clear             reset conversation context & transcript",
                    "  /quit              exit harness cleanly",
                    "Keys: PgUp/PgDn or Alt+Up/Down scroll · Up/Down history · Ctrl+C stop/quit",
                    &format!("Sandbox: {sandbox_str}"),
                    &format!("Policy: {policy_str}"),
                    if self.no_ikv {
                        "IKV: OFF (--no-ikv: raw text prefill only, zero .ikv caching/mounting)"
                    } else {
                        "IKV: ON (live .shadow-ikv/ idle packing & instant read_file .ikv mounting)"
                    },
                ] {
                    self.push_line(LineStyle::System, l);
                }
            }
            "/backend" | "/sparse" | "/dense" => {
                if self.is_busy() {
                    self.push_line(
                        LineStyle::Error,
                        "wait for current generation/tool to finish (or Ctrl+C) before switching backend",
                    );
                    return;
                }
                let target = match cmd {
                    "/sparse" => Some(true),
                    "/dense" => Some(false),
                    _ => match arg.to_ascii_lowercase().as_str() {
                        "sparse" => Some(true),
                        "dense" => Some(false),
                        "" => None,
                        _ => {
                            self.push_line(
                                LineStyle::Error,
                                "usage: /backend [sparse|dense]  (or /sparse, /dense)",
                            );
                            return;
                        }
                    },
                };
                self.worker.send_fg(WorkerCmd::SetBackend(target));
            }
            "/transcript" => {
                if let Some(rec) = &self.recorder {
                    self.push_line(
                        LineStyle::System,
                        format!("live transcript: {}", rec.path.display()),
                    );
                } else {
                    self.push_line(LineStyle::Error, "transcript recorder unavailable");
                }
            }
            "/diff" => match self.edit_history.diff_latest() {
                Some(d) => self.push_line(LineStyle::System, d.trim_end()),
                None => self.push_line(
                    LineStyle::System,
                    "no edits recorded yet (run edit_file or write_file first)",
                ),
            },
            "/undo" => {
                let res = if self.no_ikv {
                    self.edit_history.undo_latest(None)
                } else if let Ok(mut st) = self.shadow.lock() {
                    self.edit_history.undo_latest(Some(&mut st))
                } else {
                    self.edit_history.undo_latest(None)
                };
                match res {
                    Ok(Some(msg)) => {
                        self.push_line(LineStyle::System, format!("[UNDO] {msg}"));
                    }
                    Ok(None) => {
                        self.push_line(LineStyle::System, "nothing to undo (edit history is empty)");
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("undo failed: {e}"));
                    }
                }
            }
            "/tokens" => {
                for l in self.telemetry.format_detailed_report() {
                    self.push_line(LineStyle::System, l);
                }
            }
            "/shadow" => {
                if self.no_ikv {
                    self.push_line(
                        LineStyle::System,
                        "Shadow .ikv disabled (--no-ikv mode: raw text prefill only)",
                    );
                    return;
                }
                let res = self.shadow.lock().ok().map(|mut s| {
                    let _ = s.scan_workspace();
                    (s.stats(), s.entries_snapshot(), s.queue_snapshot())
                });
                if let Some((st, entries, queue)) = res {
                    self.push_line(
                        LineStyle::System,
                        format!(
                            "Shadow .ikv: {}/{} fresh | {} stale | {} queued ({} in queue) | {} errors | {} on disk",
                            st.fresh,
                            st.total,
                            st.stale,
                            st.queued,
                            queue.len(),
                            st.errors,
                            fmt_bytes_compact(st.total_ikv_bytes)
                        ),
                    );
                    for e in entries.iter().take(40) {
                        let status_s = match &e.status {
                            ShadowState::Fresh => format!(
                                "fresh  {:>6} tok  {:>8}",
                                e.tokens,
                                fmt_bytes_compact(e.disk_bytes)
                            ),
                            ShadowState::Compiling {
                                done_tok,
                                total_tok,
                            } => {
                                let pct = if *total_tok == 0 {
                                    0
                                } else {
                                    (done_tok * 100 / total_tok).min(100)
                                };
                                format!("packing {pct:>3}% ({done_tok}/{total_tok} tok)")
                            }
                            ShadowState::Stale => "stale  (re-queued)".to_string(),
                            ShadowState::Queued => "queued".to_string(),
                            ShadowState::Error(m) => format!("error: {m}"),
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!("  {} {:<36} {status_s}", e.status.glyph(), e.rel_path),
                        );
                    }
                    if entries.len() > 40 {
                        self.push_line(
                            LineStyle::System,
                            format!("  ... and {} more files", entries.len() - 40),
                        );
                    }
                }
            }
            "/mount" => {
                if self.no_ikv {
                    self.push_line(
                        LineStyle::Error,
                        "/mount disabled in --no-ikv mode (raw text prefill only)",
                    );
                    return;
                }
                if arg.is_empty() {
                    self.push_line(LineStyle::Error, "usage: /mount <path>");
                    return;
                }
                let call = ParsedToolCall::ReadFile {
                    path: arg.to_string(),
                    start_line: None,
                    end_line: None,
                };
                match self.policy.evaluate(&call.to_permission_action()) {
                    Err(e) => self.push_line(LineStyle::Error, format!("/mount error: {e}")),
                    Ok(PermissionDecision::AutoAllow { resolved_path, .. })
                    | Ok(PermissionDecision::SessionAllow { resolved_path, .. }) => {
                        if let Some(canon) = resolved_path {
                            self.dispatch_slash_mount(canon);
                        }
                    }
                    Ok(PermissionDecision::RequirePrompt {
                        reason,
                        detail,
                        session_key,
                        resolved_path,
                    }) => {
                        self.pending_modal = Some(PendingPermission {
                            call,
                            reason,
                            detail,
                            session_key,
                            resolved_path,
                            for_slash_mount: true,
                        });
                    }
                    Ok(PermissionDecision::Deny { reason }) => {
                        self.push_line(LineStyle::BadgeDeny, format!("/mount blocked: {reason}"));
                    }
                }
            }
            "/pack-now" => {
                if self.no_ikv {
                    self.push_line(
                        LineStyle::System,
                        "/pack-now disabled in --no-ikv mode (raw text prefill only)",
                    );
                    return;
                }
                self.worker.send_bg_hint(WorkerCmd::PackNow);
            }
            "/sandbox" => {
                if self.policy.read_only_tools() {
                    self.push_line(
                        LineStyle::System,
                        "NO-TOOLS mode is active: shell commands and writes are completely disabled (only list_files & read_file are allowed)",
                    );
                    return;
                }
                let target = match arg.to_ascii_lowercase().as_str() {
                    "" => !self.policy.sandbox_enabled(),
                    "on" | "1" | "true" | "enable" => true,
                    "off" | "0" | "false" | "disable" => false,
                    _ => {
                        self.push_line(LineStyle::Error, "usage: /sandbox [on|off]");
                        return;
                    }
                };
                match self.policy.set_sandbox(target) {
                    Ok(true) => {
                        self.push_line(
                            LineStyle::System,
                            "SANDBOX ON (workdir-only, no-net): run_command & in-workdir deletes auto-allowed inside macOS Seatbelt jail (.git/.shadow-ikv & escapes prompt)",
                        );
                    }
                    Ok(false) => {
                        self.push_line(
                            LineStyle::System,
                            "SANDBOX OFF (shells prompt): run_command & delete_file now require interactive approval",
                        );
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, e);
                    }
                }
            }
            "/strict" => {
                let on = self.policy.toggle_strict();
                let sbx = self.policy.sandbox_enabled();
                self.push_line(
                    LineStyle::System,
                    match (on, sbx) {
                        (true, true) => {
                            "STRICT mode ON: read_file/list_files/search_files/delete_file now require approval (in-workdir edits & sandboxed shells remain auto-allowed)"
                        }
                        (true, false) => {
                            "STRICT mode ON: read_file/list_files/search_files/delete_file now require approval (in-workdir edits remain auto-allowed)"
                        }
                        (false, true) => {
                            "STRICT mode OFF: in-workdir reads, edits, deletes & sandboxed shells auto-allowed (.git/.shadow-ikv & escapes still prompt)"
                        }
                        (false, false) => {
                            "STRICT mode OFF: in-workdir reads & edits auto-allowed (shells, deletes, .git/.shadow-ikv & escapes still prompt)"
                        }
                    },
                );
            }
            "/effort" => {
                if arg.is_empty() {
                    self.push_line(
                        LineStyle::System,
                        format!("current thinking effort: {:.2} (usage: /effort 0.0..1.0)", self.effort),
                    );
                    return;
                }
                match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() => {
                        self.effort = v.clamp(0.0, 1.0);
                        self.worker.send_fg(WorkerCmd::SetEffort(self.effort));
                    }
                    _ => {
                        self.push_line(LineStyle::Error, "usage: /effort <0.0..1.0>");
                    }
                }
            }
            "/temp" => {
                if arg.is_empty() {
                    let cur = if self.temp <= 0.0 {
                        "greedy (0.0)".to_string()
                    } else {
                        format!(
                            "{:.2} (top_p={:.2}, top_k={})",
                            self.temp,
                            self.top_p,
                            crate::harness::INKLING_DEFAULT_TOP_K
                        )
                    };
                    self.push_line(
                        LineStyle::System,
                        format!("current sampling temp: {cur} (usage: /temp <0.0..2.0>, 0 = greedy)"),
                    );
                    return;
                }
                match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => {
                        self.temp = v.clamp(0.0, 2.0);
                        self.worker.send_fg(WorkerCmd::SetTemp(self.temp));
                    }
                    _ => {
                        self.push_line(LineStyle::Error, "usage: /temp <0.0..2.0> (0 = greedy)");
                    }
                }
            }
            "/clear" => {
                self.transcript.clear();
                self.mounted_files.clear();
                self.mounted_reads.clear();
                self.edit_history.clear();
                self.scroll_offset = 0;
                self.pending_tools.clear();
                self.batch_results.clear();
                self.batch_planned_toks = 0;
                self.pending_modal = None;
                self.worker.send_fg(WorkerCmd::ClearSession);
            }
            "/quit" | "/exit" => {
                self.should_quit = true;
            }
            other => {
                self.push_line(
                    LineStyle::Error,
                    format!("unknown command '{other}' (type /help)"),
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Line Editor Operations
    // -------------------------------------------------------------------------

    fn char_to_byte_idx(&self, char_idx: usize) -> usize {
        self.input
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.input.len())
    }

    fn input_char_len(&self) -> usize {
        self.input.chars().count()
    }

    fn insert_char(&mut self, ch: char) {
        let byte_idx = self.char_to_byte_idx(self.cursor_char);
        self.input.insert(byte_idx, ch);
        self.cursor_char += 1;
    }

    fn backspace(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let end = self.char_to_byte_idx(self.cursor_char);
        let start = self.char_to_byte_idx(self.cursor_char - 1);
        self.input.drain(start..end);
        self.cursor_char -= 1;
    }

    fn delete_at_cursor(&mut self) {
        if self.cursor_char >= self.input_char_len() {
            return;
        }
        let start = self.char_to_byte_idx(self.cursor_char);
        let end = self.char_to_byte_idx(self.cursor_char + 1);
        self.input.drain(start..end);
    }

    fn delete_word_back(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut idx = self.cursor_char;
        while idx > 0 && chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        while idx > 0 && !chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        let start = self.char_to_byte_idx(idx);
        let end = self.char_to_byte_idx(self.cursor_char);
        self.input.drain(start..end);
        self.cursor_char = idx;
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.input = self.history[next_idx].clone();
        self.cursor_char = self.input_char_len();
    }

    fn history_next(&mut self) {
        let Some(cur) = self.history_idx else {
            return;
        };
        if cur + 1 >= self.history.len() {
            self.history_idx = None;
            self.input.clear();
            self.cursor_char = 0;
        } else {
            let next_idx = cur + 1;
            self.history_idx = Some(next_idx);
            self.input = self.history[next_idx].clone();
            self.cursor_char = self.input_char_len();
        }
    }
}

// =============================================================================
// Split-Pane ANSI Renderer
// =============================================================================

fn single_line_preview(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if matches!(c, '\n' | '\r' | '\t') { ' ' } else { c })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, max_chars)
}

fn char_width(ch: char) -> usize {
    match ch {
        // Common emoji / wide symbols we emit in badges
        '\u{26A1}' | '\u{1F300}'..='\u{1FAFF}' => 2,
        c if c.is_control() => 0,
        _ => 1,
    }
}

fn display_width(s: &str) -> usize {
    let mut w = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if ('@'..='~').contains(&nc) {
                    break;
                }
            }
            continue;
        }
        w += char_width(c);
    }
    w
}

fn truncate_chars(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut cols = 0usize;
    for ch in s.chars() {
        let cw = char_width(ch);
        if cols + cw > max_cols {
            if max_cols >= 3 && cols <= max_cols.saturating_sub(1) {
                out.push('…');
            }
            break;
        }
        out.push(ch);
        cols += cw;
    }
    out
}

fn pad_plain(s: &str, width: usize) -> String {
    let clipped = truncate_chars(s, width);
    let w = display_width(&clipped);
    if w < width {
        format!("{clipped}{}", " ".repeat(width - w))
    } else {
        clipped
    }
}

fn wrap_plain(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for ch in text.chars() {
        let cw = char_width(ch);
        if cur_w + cw > width && !cur.is_empty() {
            lines.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

fn style_ansi(style: &LineStyle) -> &'static str {
    match style {
        LineStyle::User => "\x1b[1;96m",
        LineStyle::Assistant => "\x1b[97m",
        LineStyle::Thinking => "\x1b[2;3m",
        LineStyle::System => "\x1b[38;5;245m",
        LineStyle::Error => "\x1b[1;91m",
        LineStyle::ToolHeader => "\x1b[94m",
        LineStyle::ToolBody => "\x1b[38;5;250m",
        LineStyle::BadgeAllow => "\x1b[92m",
        LineStyle::BadgeSession => "\x1b[96m",
        LineStyle::BadgeDeny => "\x1b[91m",
        LineStyle::IkvHit => "\x1b[1;93m",
    }
}

fn shadow_status_label(st: &ShadowWorkerStatus, fresh: usize, total: usize) -> String {
    match st {
        ShadowWorkerStatus::Disabled => "Shadow: OFF".to_string(),
        ShadowWorkerStatus::Idle => format!("Shadow: {fresh}/{total} .ikv · IDLE"),
        ShadowWorkerStatus::PausedGpuActive => {
            format!("Shadow: {fresh}/{total} .ikv · PAUSED (GPU active)")
        }
        ShadowWorkerStatus::PausedCtxCap { fg_pos } => format!(
            "Shadow: {fresh}/{total} .ikv · PAUSED (ctx {} > cap)",
            fmt_tok_compact(*fg_pos)
        ),
        ShadowWorkerStatus::Packing {
            rel_path,
            done_tok,
            total_tok,
        } => {
            let pct = if *total_tok == 0 {
                0
            } else {
                (done_tok * 100 / total_tok).min(100)
            };
            let short = rel_path.rsplit('/').next().unwrap_or(rel_path);
            format!("PACKING {short} {pct}% ({fresh}/{total})")
        }
    }
}

fn render_frame(app: &mut AgentApp) {
    let (w, h) = term_size();
    let split = w >= 100;
    let sidebar_w = if split { (w / 3).clamp(32, 40) } else { 0 };
    let main_w = if split { w - sidebar_w - 1 } else { w };

    // Layout rows (1-indexed):
    // Row 1: Header Bar 1 (brand, workdir, model/ctx, shadow status, strict badge)
    // Row 2: Header Bar 2 (Dual Token Telemetry status line)
    // Rows 3 .. body_end: Main Transcript (+ Right Sidebar when split)
    // If !split: Row h-2 is compact Shadow bottom bar
    // Row h-1: Horizontal divider / activity status
    // Row h  : Input prompt
    let body_top = 3usize;
    let footer_rows = if split { 2usize } else { 3usize };
    let body_h = h.saturating_sub(2 + footer_rows).max(4);

    let (shadow_stats, shadow_entries) = app
        .shadow
        .lock()
        .map(|s| (s.stats(), s.entries_snapshot()))
        .unwrap_or_default();

    let mut frame = String::with_capacity(w * h * 2);
    frame.push_str("\x1b[?25l");

    // -------------------------------------------------------------------------
    // Row 1: Primary Header Bar
    // -------------------------------------------------------------------------
    let shadow_lbl = if app.no_ikv {
        "IKV: OFF (raw prefill)".to_string()
    } else {
        shadow_status_label(&app.shadow_status, shadow_stats.fresh, shadow_stats.total)
    };
    let base_badge = if app.policy.read_only_tools() {
        if app.policy.strict_edits_only() {
            "STRICT|READ-ONLY"
        } else {
            "READ-ONLY"
        }
    } else {
        match (app.policy.strict_edits_only(), app.policy.sandbox_enabled()) {
            (true, true) => "STRICT|SANDBOX",
            (true, false) => "STRICT|NO-SBX",
            (false, true) => "SANDBOX",
            (false, false) => "NO-SBX",
        }
    };
    let mode_badge = if app.no_ikv {
        format!("[{base_badge}|NO-IKV]")
    } else {
        format!("[{base_badge}]")
    };
    let header1_plain = format!(
        " inkling-ikv │ {} │ {} │ {} │ {} │ {}",
        app.workdir_name,
        app.model_short,
        app.kv_mode_label,
        shadow_lbl,
        mode_badge
    );
    frame.push_str("\x1b[1;1H\x1b[48;5;236m\x1b[1;97m");
    frame.push_str(&pad_plain(&header1_plain, w));
    frame.push_str("\x1b[0m");

    // -------------------------------------------------------------------------
    // Row 2: Live Dual Token Telemetry Bar
    // -------------------------------------------------------------------------
    let header2_plain = format!(" {}", app.telemetry.format_status_bar());
    frame.push_str("\x1b[2;1H\x1b[48;5;234m\x1b[38;5;159m");
    frame.push_str(&pad_plain(&header2_plain, w));
    frame.push_str("\x1b[0m");

    // -------------------------------------------------------------------------
    // Build Wrapped Main Transcript Lines (including live streaming buffers)
    // -------------------------------------------------------------------------
    let mut rendered: Vec<(LineStyle, String)> = Vec::new();
    let text_w = main_w.saturating_sub(2).max(10);
    for entry in &app.transcript {
        let prefix = match entry.style {
            LineStyle::User => "› ",
            _ => "  ",
        };
        let wrapped = wrap_plain(&entry.text, text_w);
        for (i, wl) in wrapped.into_iter().enumerate() {
            let lead = if i == 0 { prefix } else { "  " };
            rendered.push((entry.style.clone(), format!("{lead}{wl}")));
        }
    }
    if app.generating {
        if !app.live_thinking.is_empty() {
            let preview = single_line_preview(&app.live_thinking, text_w.saturating_sub(18));
            rendered.push((
                LineStyle::Thinking,
                format!("  thinking ({} ch): {preview}", app.live_thinking.len()),
            ));
        }
        if !app.live_text.is_empty() {
            for raw_l in app.live_text.split('\n') {
                for wl in wrap_plain(raw_l, text_w) {
                    rendered.push((LineStyle::Assistant, format!("  {wl}")));
                }
            }
        } else if app.live_thinking.is_empty() {
            rendered.push((LineStyle::System, "  ... generating ...".to_string()));
        }
    }
    if let Some(rc) = &app.running_cmd {
        let secs = rc.started.elapsed().as_secs_f64();
        rendered.push((
            LineStyle::System,
            format!("  running `{}` ({secs:.1}s) · GPU shadow lane active", rc.command),
        ));
    }

    let total_lines = rendered.len();
    let max_scroll = total_lines.saturating_sub(body_h);
    if app.scroll_offset > max_scroll {
        app.scroll_offset = max_scroll;
    }
    let end_idx = total_lines.saturating_sub(app.scroll_offset);
    let start_idx = end_idx.saturating_sub(body_h);

    // -------------------------------------------------------------------------
    // Build Right Sidebar Lines (when split)
    // -------------------------------------------------------------------------
    let sidebar_lines: Vec<(&'static str, String)> = if split {
        build_sidebar_lines(app, &shadow_stats, &shadow_entries, sidebar_w, body_h)
    } else {
        Vec::new()
    };

    // -------------------------------------------------------------------------
    // Render Body Rows
    // -------------------------------------------------------------------------
    for row_i in 0..body_h {
        let term_row = body_top + row_i;
        frame.push_str(&format!("\x1b[{term_row};1H"));
        if let Some((style, line)) = rendered.get(start_idx + row_i) {
            frame.push_str(style_ansi(style));
            frame.push_str(&pad_plain(line, main_w));
            frame.push_str("\x1b[0m");
        } else {
            frame.push_str(&" ".repeat(main_w));
        }

        if split {
            frame.push_str("\x1b[38;5;239m│\x1b[0m");
            if let Some((ansi, sline)) = sidebar_lines.get(row_i) {
                frame.push_str(ansi);
                frame.push_str(&pad_plain(sline, sidebar_w));
                frame.push_str("\x1b[0m");
            } else {
                frame.push_str(&" ".repeat(sidebar_w));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Compact Shadow Bar (narrow terminal fallback when width < 100)
    // -------------------------------------------------------------------------
    if !split {
        let row = body_top + body_h;
        let mounted_n = app.mounted_files.len();
        let compact = format!(
            " {shadow_lbl} │ Mounted: {mounted_n} file{} │ Disk: {}",
            if mounted_n == 1 { "" } else { "s" },
            fmt_bytes_compact(shadow_stats.total_ikv_bytes)
        );
        frame.push_str(&format!("\x1b[{row};1H\x1b[48;5;235m\x1b[38;5;250m"));
        frame.push_str(&pad_plain(&compact, w));
        frame.push_str("\x1b[0m");
    }

    // -------------------------------------------------------------------------
    // Divider Row (h - 1)
    // -------------------------------------------------------------------------
    let div_row = h - 1;
    let hint = if app.pending_modal.is_some() {
        " PERMISSION MODAL: [Y] Allow once · [A] Allow session · [N] Deny "
    } else if app.generating {
        " Generating... · Ctrl+C stop generation · PgUp/Dn scroll "
    } else if app.scroll_offset > 0 {
        " SCROLLED UP · PgUp/PgDn or Alt+Up/Down scroll · Enter sends prompt "
    } else {
        " /help · /tokens · /shadow · /mount <file> · /sandbox · /strict · /clear · Ctrl+C quit "
    };
    let div_w = w.saturating_sub(display_width(hint));
    let left_dash = "─".repeat(2.min(div_w));
    let right_dash = "─".repeat(div_w.saturating_sub(2));
    frame.push_str(&format!(
        "\x1b[{div_row};1H\x1b[38;5;240m{left_dash}\x1b[38;5;248m{hint}\x1b[38;5;240m{right_dash}\x1b[0m"
    ));

    // -------------------------------------------------------------------------
    // Input Prompt Row (h)
    // -------------------------------------------------------------------------
    let prompt_prefix = "❯ ";
    let max_input_w = w.saturating_sub(3).max(8);
    let chars: Vec<char> = app.input.chars().collect();
    let scroll_x = if app.cursor_char >= max_input_w {
        app.cursor_char - max_input_w + 1
    } else {
        0
    };
    let visible_input: String = chars.iter().skip(scroll_x).take(max_input_w).collect();
    frame.push_str(&format!("\x1b[{h};1H\x1b[1;96m{prompt_prefix}\x1b[0m"));
    frame.push_str(&pad_plain(&visible_input, w.saturating_sub(2)));

    // -------------------------------------------------------------------------
    // Centered Permission Modal Overlay (when awaiting approval!)
    // -------------------------------------------------------------------------
    if let Some(modal) = &app.pending_modal {
        draw_permission_modal(&mut frame, modal, w, h);
    }

    // Position visible cursor at input prompt (hide when modal is open)
    if app.pending_modal.is_none() {
        let cur_col = 3 + app.cursor_char.saturating_sub(scroll_x);
        frame.push_str(&format!("\x1b[{h};{cur_col}H\x1b[?25h"));
    }

    let mut out = io::stdout();
    let _ = out.write_all(frame.as_bytes());
    let _ = out.flush();
}

fn build_sidebar_lines(
    app: &AgentApp,
    stats: &crate::harness::shadow::ShadowStats,
    entries: &[ShadowEntry],
    sidebar_w: usize,
    body_h: usize,
) -> Vec<(&'static str, String)> {
    let mut lines: Vec<(&'static str, String)> = Vec::with_capacity(body_h);
    let t = &app.telemetry;

    // Section 1: Dual Token Telemetry Breakdown
    lines.push(("\x1b[1;96m", " TOKEN TELEMETRY".to_string()));
    lines.push((
        "\x1b[97m",
        format!(
            "  Naive    : {} / {}",
            fmt_tok_compact(t.naive_tok()),
            fmt_tok_compact(t.max_ctx)
        ),
    ));
    lines.push((
        "\x1b[92m",
        format!(
            "  Computed : {} ({:.1}% skip)",
            fmt_tok_compact(t.prefilled_tok()),
            t.skipped_pct()
        ),
    ));
    lines.push((
        "\x1b[38;5;250m",
        format!(
            "  Attn 48L : SWA {} / G {}",
            fmt_tok_compact(t.attn_swa_tok()),
            fmt_tok_compact(t.attn_global_tok())
        ),
    ));
    lines.push((
        "\x1b[38;5;250m",
        format!(
            "  48L avg  : {} · Sp {}",
            fmt_tok_compact(t.attn_48l_avg().round() as usize),
            fmt_tok_compact(t.sparse_equiv_tok())
        ),
    ));
    lines.push((
        "\x1b[38;5;245m",
        format!(
            "  RAM eq   : {:.1}M .ikv / {:.1}M f16",
            t.ikv_equiv_kib() / 1024.0,
            t.fp16_full_kv_kib() / 1024.0
        ),
    ));

    // Section 2: Mounted Files in Live Context
    lines.push(("\x1b[38;5;239m", "─".repeat(sidebar_w)));
    lines.push((
        "\x1b[1;93m",
        format!(" MOUNTED IN CTX ({})", app.mounted_files.len()),
    ));
    if app.no_ikv {
        lines.push(("\x1b[38;5;244m", "  (disabled by --no-ikv)".to_string()));
    } else if app.mounted_files.is_empty() {
        lines.push(("\x1b[38;5;244m", "  (none — use /mount or read)".to_string()));
    } else {
        for m in app.mounted_files.iter().rev().take(4) {
            let meta = format!("{} {:.0}ms", fmt_tok_compact(m.tokens), m.stitch_ms);
            let name_w = sidebar_w.saturating_sub(meta.len() + 7).max(6);
            let short = truncate_chars(&m.rel_path, name_w);
            lines.push(("\x1b[93m", format!("  ⚡ {short} ({meta})")));
        }
    }

    // Section 3: Shadow .ikv Directory List
    lines.push(("\x1b[38;5;239m", "─".repeat(sidebar_w)));
    if app.no_ikv {
        lines.push(("\x1b[1;94m", " SHADOW .IKV (OFF)".to_string()));
        lines.push(("\x1b[38;5;244m", "  raw text prefill only".to_string()));
        return lines;
    }
    lines.push((
        "\x1b[1;94m",
        format!(
            " SHADOW .IKV ({}/{} · {})",
            stats.fresh,
            stats.total,
            fmt_bytes_compact(stats.total_ikv_bytes)
        ),
    ));

    // Prioritize Compiling, Stale, Fresh, Queued, Error for sidebar visibility
    let mut sorted: Vec<&ShadowEntry> = entries.iter().collect();
    sorted.sort_by_key(|e| {
        let rank = match e.status {
            ShadowState::Compiling { .. } => 0,
            ShadowState::Stale => 1,
            ShadowState::Fresh => 2,
            ShadowState::Queued => 3,
            ShadowState::Error(_) => 4,
        };
        (rank, e.rel_path.as_str())
    });

    let avail = body_h.saturating_sub(lines.len());
    for e in sorted.into_iter().take(avail) {
        let (ansi, tag) = match &e.status {
            ShadowState::Fresh => ("\x1b[92m", fmt_tok_compact(e.tokens)),
            ShadowState::Compiling {
                done_tok,
                total_tok,
            } => {
                let pct = if *total_tok == 0 {
                    0
                } else {
                    (done_tok * 100 / total_tok).min(100)
                };
                ("\x1b[96m", format!("{pct}%"))
            }
            ShadowState::Stale => ("\x1b[93m", "stale".to_string()),
            ShadowState::Queued => ("\x1b[38;5;244m", "queue".to_string()),
            ShadowState::Error(_) => ("\x1b[91m", "err".to_string()),
        };
        let name_budget = sidebar_w.saturating_sub(tag.len() + 5).max(8);
        let short = truncate_chars(&e.rel_path, name_budget);
        let pad_len = sidebar_w.saturating_sub(display_width(&short) + tag.len() + 4);
        lines.push((
            ansi,
            format!(" {} {short}{}{tag} ", e.status.glyph(), " ".repeat(pad_len)),
        ));
    }

    lines
}

fn draw_permission_modal(frame: &mut String, modal: &PendingPermission, w: usize, h: usize) {
    let box_w = w.saturating_sub(8).clamp(44, 72);
    let inner_w = box_w - 2;
    let rows = vec![
        format!(" Tool   : {}", modal.call.tool_name()),
        format!(" Target : {}", truncate_chars(&modal.detail, inner_w.saturating_sub(10))),
        format!(" Reason : {}", truncate_chars(&modal.reason, inner_w.saturating_sub(10))),
        String::new(),
        "   [Y] Allow once   [A] Allow session   [N] Deny".to_string(),
        "        (GPU idle shadow lane stays active)".to_string(),
    ];
    let box_h = rows.len() + 2;
    let top = (h.saturating_sub(box_h)) / 2 + 1;
    let left = (w.saturating_sub(box_w)) / 2 + 1;

    let title = " PERMISSION REQUIRED ";
    let side = inner_w.saturating_sub(title.len());
    let l_eq = "═".repeat(side / 2);
    let r_eq = "═".repeat(side - side / 2);

    frame.push_str(&format!(
        "\x1b[{top};{left}H\x1b[48;5;235m\x1b[1;93m╔{l_eq}{title}{r_eq}╗\x1b[0m"
    ));
    for (i, line) in rows.iter().enumerate() {
        let r = top + 1 + i;
        let color = if i == 4 {
            "\x1b[48;5;235m\x1b[1;97m"
        } else if i == 5 {
            "\x1b[48;5;235m\x1b[38;5;246m"
        } else {
            "\x1b[48;5;235m\x1b[97m"
        };
        frame.push_str(&format!(
            "\x1b[{r};{left}H\x1b[48;5;235m\x1b[1;93m║{color}{}\x1b[1;93m║\x1b[0m",
            pad_plain(line, inner_w)
        ));
    }
    let bot = top + box_h - 1;
    frame.push_str(&format!(
        "\x1b[{bot};{left}H\x1b[48;5;235m\x1b[1;93m╚{}╝\x1b[0m",
        "═".repeat(inner_w)
    ));
}

// =============================================================================
// Public TUI & `--plain` Event Loops
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_tui_loop(
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    temp: f32,
    top_p: f32,
    max_ctx: usize,
    no_ikv: bool,
    no_slice_ikv: bool,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
) -> Result<(), String> {
    let _guard = TerminalGuard::enter()?;
    let mut app = AgentApp::new(
        workdir_name,
        model_short,
        kv_mode_label,
        effort,
        temp,
        top_p,
        max_ctx,
        no_ikv,
        no_slice_ikv,
        policy,
        shadow,
        worker,
        false,
    );

    render_frame(&mut app);

    while !app.should_quit {
        let mut dirty = app.drain_worker_events();

        if let Some(key) = poll_key(30) {
            dirty = true;
            if app.pending_modal.is_some() {
                match key {
                    KeyEvent::Char('y') | KeyEvent::Char('Y') => app.resolve_modal(true, false),
                    KeyEvent::Char('a') | KeyEvent::Char('A') => app.resolve_modal(true, true),
                    KeyEvent::Char('n') | KeyEvent::Char('N') | KeyEvent::Esc => {
                        app.resolve_modal(false, false);
                    }
                    KeyEvent::CtrlC => {
                        app.resolve_modal(false, false);
                    }
                    _ => {}
                }
            } else {
                match key {
                    KeyEvent::CtrlC => {
                        if app.generating {
                            app.worker.request_cancel_generation();
                        } else if !app.input.is_empty() {
                            app.input.clear();
                            app.cursor_char = 0;
                        } else {
                            app.should_quit = true;
                        }
                    }
                    KeyEvent::CtrlD => {
                        if app.input.is_empty() {
                            app.should_quit = true;
                        } else {
                            app.delete_at_cursor();
                        }
                    }
                    KeyEvent::Enter => {
                        let line = std::mem::take(&mut app.input);
                        app.cursor_char = 0;
                        app.submit_input(line);
                    }
                    KeyEvent::Backspace => app.backspace(),
                    KeyEvent::Delete => app.delete_at_cursor(),
                    KeyEvent::Left => {
                        app.cursor_char = app.cursor_char.saturating_sub(1);
                    }
                    KeyEvent::Right => {
                        app.cursor_char = (app.cursor_char + 1).min(app.input_char_len());
                    }
                    KeyEvent::Home => app.cursor_char = 0,
                    KeyEvent::End => app.cursor_char = app.input_char_len(),
                    KeyEvent::Up => app.history_prev(),
                    KeyEvent::Down => app.history_next(),
                    KeyEvent::PageUp => {
                        app.scroll_offset = app.scroll_offset.saturating_add(10);
                    }
                    KeyEvent::PageDown => {
                        app.scroll_offset = app.scroll_offset.saturating_sub(10);
                    }
                    KeyEvent::AltUp => {
                        app.scroll_offset = app.scroll_offset.saturating_add(3);
                    }
                    KeyEvent::AltDown => {
                        app.scroll_offset = app.scroll_offset.saturating_sub(3);
                    }
                    KeyEvent::CtrlU => {
                        app.input.clear();
                        app.cursor_char = 0;
                    }
                    KeyEvent::CtrlK => {
                        let b = app.char_to_byte_idx(app.cursor_char);
                        app.input.truncate(b);
                    }
                    KeyEvent::CtrlW => app.delete_word_back(),
                    KeyEvent::CtrlL => {}
                    KeyEvent::Esc => {
                        app.scroll_offset = 0;
                    }
                    KeyEvent::Char(c) => app.insert_char(c),
                }
            }
        } else if app.generating || app.running_cmd.is_some() {
            // Keep smooth timer/spinner updates while busy
            dirty = true;
        }

        if dirty {
            render_frame(&mut app);
        }
    }

    drop(_guard);
    app.worker.shutdown();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_plain_loop(
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    temp: f32,
    top_p: f32,
    max_ctx: usize,
    no_ikv: bool,
    no_slice_ikv: bool,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
) -> Result<(), String> {
    let mut app = AgentApp::new(
        workdir_name,
        model_short,
        kv_mode_label,
        effort,
        temp,
        top_p,
        max_ctx,
        no_ikv,
        no_slice_ikv,
        policy,
        shadow,
        worker,
        true,
    );

    let auto_approve = std::env::var("INK_AUTO_APPROVE").ok().as_deref() == Some("1");
    let prompt_file = std::env::var("INK_PROMPT_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let timeout_secs: Option<u64> = std::env::var("INK_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0);
    let max_tool_turns: Option<usize> = std::env::var("INK_MAX_TOOL_TURNS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0);

    if let Some(pfile) = prompt_file {
        let prompt = std::fs::read_to_string(&pfile)
            .map_err(|e| format!("read INK_PROMPT_FILE {pfile}: {e}"))?;
        let t_start = Instant::now();
        let mut timed_out = false;
        let mut hit_turn_limit = false;
        app.drain_worker_events();
        app.submit_input(prompt);
        while !app.should_quit && app.is_busy() {
            app.drain_worker_events();
            if let Some(limit) = timeout_secs {
                if t_start.elapsed().as_secs() >= limit {
                    timed_out = true;
                    eprintln!("[bench] wall-clock timeout ({limit}s) reached; cancelling generation");
                    app.worker.request_cancel_generation();
                    break;
                }
            }
            if let Some(max_t) = max_tool_turns {
                if app.tool_turns_this_prompt >= max_t && !app.generating {
                    hit_turn_limit = true;
                    eprintln!("[bench] max tool turns ({max_t}) reached; stopping");
                    break;
                }
            }
            if let Some(modal) = app.pending_modal.clone() {
                if auto_approve {
                    println!(
                        "[AUTO-APPROVED] tool={} target={} ({})",
                        modal.call.tool_name(),
                        modal.detail,
                        modal.reason
                    );
                    app.resolve_modal(true, true);
                } else {
                    println!(
                        "[AUTO-DENIED] tool={} target={} ({})",
                        modal.call.tool_name(),
                        modal.detail,
                        modal.reason
                    );
                    app.resolve_modal(false, false);
                }
            } else {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        // Drain any final events briefly
        for _ in 0..10 {
            app.drain_worker_events();
            std::thread::sleep(Duration::from_millis(20));
        }
        let wall_secs = t_start.elapsed().as_secs_f64();
        let t = &app.telemetry;
        let stitch_ms = t.mounted_stitch_ms_tenths as f64 / 10.0;
        println!(
            "\nINK_BENCH_METRICS={{\"wall_secs\":{:.2},\"tool_turns\":{},\"naive_tok\":{},\"prefilled_tok\":{},\"sys_tok\":{},\"mounted_ikv_tok\":{},\"raw_text_tok\":{},\"generated_tok\":{},\"skipped_pct\":{:.2},\"stitch_ms\":{:.1},\"mounted_files\":{},\"timed_out\":{},\"hit_turn_limit\":{}}}",
            wall_secs,
            app.tool_turns_this_prompt,
            t.naive_tok(),
            t.prefilled_tok(),
            t.sys_tok,
            t.mounted_ikv_tok,
            t.raw_text_tok,
            t.generated_tok,
            t.skipped_pct(),
            stitch_ms,
            app.mounted_files.len(),
            timed_out,
            hit_turn_limit,
        );
        let _ = io::stdout().flush();
        app.worker.shutdown();
        return Ok(());
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();

    while !app.should_quit {
        app.drain_worker_events();
        print!("\ninkling> ");
        let _ = io::stdout().flush();

        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                app.submit_input(line);
                // Drive generation, permission prompts, and tool execution to completion
                while !app.should_quit && app.is_busy() {
                    app.drain_worker_events();
                    if let Some(modal) = app.pending_modal.clone() {
                        if auto_approve {
                            app.resolve_modal(true, true);
                            continue;
                        }
                        println!(
                            "\n[PERMISSION REQUIRED] tool={} target={} ({})",
                            modal.call.tool_name(),
                            modal.detail,
                            modal.reason
                        );
                        print!("  [y] Allow once  [a] Allow session  [n] Deny: ");
                        let _ = io::stdout().flush();
                        let mut ans = String::new();
                        if reader.read_line(&mut ans).unwrap_or(0) == 0 {
                            app.resolve_modal(false, false);
                        } else {
                            match ans.trim().to_ascii_lowercase().as_str() {
                                "y" | "yes" => app.resolve_modal(true, false),
                                "a" | "always" | "session" => app.resolve_modal(true, true),
                                _ => app.resolve_modal(false, false),
                            }
                        }
                    } else {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            }
            Err(e) => {
                eprintln!("[harness] stdin error: {e}");
                break;
            }
        }
    }

    app.worker.shutdown();
    Ok(())
}
